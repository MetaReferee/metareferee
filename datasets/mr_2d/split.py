"""Divide MR-2D into cells for training, for tuning and for testing, so that near-copies never stand on both sides.

    python datasets/mr_2d/split.py out/house-plastic-1.npz split.json

Two cells count as similar if their slow waves have nearly the same strength. This measure ignores shifts and mirror
images, which change nothing about the behaviour. Similar cells form a group, and a whole group always goes to one side.
At the end, a training cell that is still too close to a cell of the other two parts is left out. The list "refused"
holds cells that the referee refuses, because they consist only of slanted bands and carry no load.

The order of the cells in the file does not matter. Only the pictures count, so the division can be made before the
first cell is crushed.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

from metareferee.checks.validity import beside
from metareferee.geometry.grids import grid_pieces

SIMILAR = 0.15
"""Cells closer than this belong to the same group. In the first 748 cells, the curves of such pairs differ by a tenth
to a quarter, and those of other neighbours by more than a third."""
TOO_CLOSE = 0.10
WAVES = 8
SEED = 20261225
SHARES = {"test": 0.1, "tune": 0.1}


def pictures(packed: np.ndarray, pixels: int = 96) -> np.ndarray:
    """The cells as true or false: (cells, columns, rows)."""
    return np.unpackbits(packed, axis=1)[:, : pixels**2].reshape(-1, pixels, pixels).astype(bool)


def waves(cells: np.ndarray) -> np.ndarray:
    """Strength of the slow waves of each cell. Shifts and mirror images give the same numbers."""
    n = cells.shape[1]
    near = np.r_[0 : WAVES + 1, -WAVES:0]
    out = []
    for some in np.array_split(cells.astype(float), max(1, len(cells) // 500)):
        power = (np.abs(np.fft.fft2(some)) ** 2 / n**4)[:, near][:, :, near]
        mirrored = power[:, np.r_[0, 2 * WAVES : 0 : -1]]
        out.append(np.concatenate([
            np.sqrt((power + mirrored) / 2).reshape(len(some), -1),
            np.sqrt(np.abs(power - mirrored) / 2).reshape(len(some), -1)], 1))  # fmt: skip
    a = np.concatenate(out)
    a[:, 0] = 0  # the density itself does not count
    return a


def distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance between the waves of two cells, divided by their average strength."""
    square = (a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T
    size = np.sqrt(np.linalg.norm(a, axis=1)[:, None] * np.linalg.norm(b, axis=1)[None])
    return np.sqrt(np.maximum(square, 0)) / np.maximum(size, 1e-300)


def carries(cell: np.ndarray) -> bool:
    """Can the cell carry a load along its second direction? Slanted bands would tilt to the side."""
    loops = [r for r in grid_pieces(cell)[1].loops if len(r)]
    return any(beside(np.array([0.0, 1.0]), r.astype(float)) < 1e-6 for r in loops)


def groups(a: np.ndarray, similar: float = SIMILAR) -> np.ndarray:
    """Each cell joins the first earlier group whose first cell is similar to it, or it begins a new group."""
    first: list[int] = []
    out = np.zeros(len(a), int)
    for i in range(len(a)):
        d = distances(a[i : i + 1], a[first])[0] if first else np.array([np.inf])
        k = int(np.argmin(d))
        if d[k] < similar:
            out[i] = k
        else:
            out[i] = len(first)
            first.append(i)
    return out


def split(cells: np.ndarray, family: np.ndarray, seed: int = SEED) -> np.ndarray:
    """One word for each cell: train, tune, test or out. The families keep the same shares."""
    a = waves(cells)
    group, rng = groups(a), np.random.default_rng(seed)
    side = np.full(len(cells), "train", dtype="<U5")
    order = rng.permutation(group.max() + 1)
    for name in sorted(set(family.tolist())):
        mine = family == name
        for part, share in SHARES.items():
            wanted = share * mine.sum()
            for g in order:
                if (side[mine] == part).sum() >= wanted:
                    break
                members = group == g
                if (side[members] == "train").all() and members[mine].any():
                    side[members] = part
    train, other = np.flatnonzero(side == "train"), np.flatnonzero(side != "train")
    for some in np.array_split(train, max(1, len(train) // 500)):
        side[some[(distances(a[some], a[other]) < TOO_CLOSE).any(1)]] = "out"
    return side


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=pathlib.Path)
    p.add_argument("out", type=pathlib.Path)
    a = p.parse_args()
    with np.load(a.data, allow_pickle=False) as f:
        order = np.lexsort((f["number"], f["family"]))
        cells, family, number = pictures(f["picture"])[order], f["family"][order], f["number"][order]
    good = np.array([carries(c) for c in cells])
    side = np.full(len(cells), "refused", dtype="<U7")
    side[good] = split(cells[good], family[good])
    table = {s: {n: sorted(int(v) for v in number[(side == s) & (family == n)]) for n in sorted(set(family.tolist()))}
             for s in ("train", "tune", "test", "out", "refused")}  # fmt: skip
    a.out.write_text(json.dumps({"seed": SEED, "similar": SIMILAR, "too_close": TOO_CLOSE, **table}), encoding="utf-8")
    for s, families in table.items():
        print(f"{s}: {sum(map(len, families.values()))} cells", {n: len(v) for n, v in families.items()})


if __name__ == "__main__":
    main()
