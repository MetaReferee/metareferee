"""Print the facts about MR-2D that README.md states.

python datasets/mr_2d/describe.py                 the files beside this program
python datasets/mr_2d/describe.py OFFICIAL.json   also compares with curves by the official rules (a set for Track P)
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).parent
UNTIL = 0.4
"""Curves are compared up to this strain, as in the fast guesser."""


def filled(f) -> np.ndarray:
    """Stresses of all cells. Behind the end of a test, the last stress counts."""
    out = f["stress_MPa"].astype(float)
    for row in out:
        end = np.flatnonzero(np.isfinite(row))[-1]
        row[end + 1 :] = row[end]
    return out


def error(guess: np.ndarray, real: np.ndarray) -> np.ndarray:
    return np.sqrt(((guess - real) ** 2).sum(1) / (real**2).sum(1))


def spread(e: np.ndarray) -> str:
    return f"typical {np.median(e):.3f}, nine in ten below {np.quantile(e, 0.9):.3f}, worst {e.max():.2f}"


def main() -> None:
    with np.load(HERE / "house-plastic-1.npz", allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    name, x = data["family"], data["strain"]
    stress, near = filled(data), x <= UNTIL + 1e-9
    energy = np.trapezoid(stress[:, near], x[near], axis=1)
    print(f"{len(name)} cells, {data['seconds'].sum() / 3600:.0f} hours of one processor core")
    print("family, cells, solid share, energy to 40% strain in MJ/m3 (middle half), end before 60%, with a snap")
    for n in sorted(set(name.tolist())):
        k = name == n
        a, b = np.quantile(energy[k], [0.25, 0.75])
        low, high = data["solid_share"][k].min(), data["solid_share"][k].max()
        early, snap = (data["strain_reached"][k] < 0.599).sum(), (data["jumps"][k] > 0).sum()
        print(f"  {n}: {k.sum()}, {low:.0%} to {high:.0%}, {a:.2g} to {b:.2g}, {early}, {snap}")
    bad = np.nan_to_num(data["energy_account_error"], nan=0) > 0.02
    names = [f"{n} {k}" for n, k in zip(name[bad], data["number"][bad])]
    print(f"energy account wrong by more than 2%: {bad.sum()} cells", *names)
    at = {(str(n), int(k)): i for i, (n, k) in enumerate(zip(name, data["number"]))}
    with np.load(HERE / "house-plastic-1-rough.npz", allow_pickle=False) as f:
        there = np.array([at.get((str(n), int(k)), -1) for n, k in zip(f["family"], f["number"])])
        i, j = np.flatnonzero(there >= 0), there[there >= 0]
        e = error(filled(f)[i][:, near], stress[j][:, near])
        print(f"rough against coarse test: {spread(e)}")
        for n in sorted(set(name.tolist())):
            print(f"  {n}: {spread(e[name[j] == n])}")
        print(
            f"  the rough tests took {f['seconds'].sum() / 3600:.0f} hours, typically {np.median(f['seconds']):.0f} s"
        )
    for path in sys.argv[1:]:
        cells = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        known = [c for c in cells["cells"] if (c["family"], c["number"]) in at]
        rows = np.array([np.interp(cells["strain"], x, stress[at[c["family"], c["number"]]]) for c in known])
        real = np.array([c["stress_MPa"] for c in known])
        print(
            f"{len(known)} cells of {cells['name']}, coarse test against the official rules:", spread(error(rows, real))
        )


if __name__ == "__main__":
    main()
