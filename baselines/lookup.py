"""The simplest baseline: look up the known cell whose curve lies closest to the wanted one.

    python baselines/lookup.py DATA.npz SPLIT.json mr-2d-dev out/lookup-1 --tries 1

Every new method should beat this trick. It uses only the training part of MR-2D. With more than one try, it takes the
closest cells of different groups of similar shapes, because ten near-copies would be one try and not ten.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

from metareferee.core.cards_in import TargetSet
from metareferee.core.design import Design, Grid
from metareferee.metrics.curves import curve_error

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "datasets/mr_2d"))
from split import groups, pictures, waves

WIDTH = 10.0
"""Edge length of the cells in millimetres. It does not change the curve."""


def known_cells(data: pathlib.Path, split: pathlib.Path, part: str = "train") -> dict[str, np.ndarray]:
    """Pictures and curves of one part of the data. Behind the end of a test, the last stress counts."""
    allowed = json.loads(split.read_text(encoding="utf-8"))[part]
    with np.load(data, allow_pickle=False) as f:
        keep = np.array([int(k) in set(allowed.get(n, ())) for n, k in zip(f["family"], f["number"])])
        out = {k: f[k][keep] for k in ("picture", "stress_MPa", "family", "number", "solid_share")}
        out["strain"] = f["strain"]
    stress = out["stress_MPa"].astype(float)
    for row in stress:
        end = np.flatnonzero(np.isfinite(row))[-1]
        row[end + 1 :] = row[end]
    return out | {"stress_MPa": stress}


def closest(
    known: dict[str, np.ndarray], group: np.ndarray, strain: np.ndarray, wanted: np.ndarray, tries: int
) -> list[int]:
    """Numbers of the cells with the smallest error, one of each group."""
    own = np.array([np.interp(strain, known["strain"], s) for s in known["stress_MPa"]])
    error, out, seen = np.array([curve_error(o, wanted) for o in own]), [], set()
    for k in np.argsort(error, kind="stable"):
        if group[k] not in seen:
            seen.add(group[k])
            out.append(int(k))
        if len(out) == tries:
            break
    return out


def write(folder: pathlib.Path, about: dict, designs: dict[str, list[Design]]) -> None:
    """A folder that `metareferee submission` can read."""
    (folder / "designs").mkdir(parents=True, exist_ok=True)
    files: dict[str, list[str]] = {}
    for name, some in designs.items():
        files[name] = []
        for k, d in enumerate(some):
            d.save(folder / "designs" / f"{name}.{k}.json")
            files[name].append(f"designs/{name}.{k}.json")
    text = json.dumps({"schema": "metareferee/submission/1", **about, "designs": files}, indent=1)
    (folder / "submission.json").write_text(text, encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=pathlib.Path)
    p.add_argument("split", type=pathlib.Path)
    p.add_argument("targets")
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--tries", type=int, choices=(1, 10, 100), default=1)
    a = p.parse_args()
    known, targets = known_cells(a.data, a.split), TargetSet.load(a.targets)
    cells = pictures(known["picture"])
    group, designs, errors = groups(waves(cells)), {}, []
    for name, wanted in targets.curves.items():
        best = closest(known, group, targets.strain, wanted, a.tries)
        errors.append(curve_error(np.interp(targets.strain, known["strain"], known["stress_MPa"][best[0]]), wanted))
        designs[name] = [
            Design(f"{known['family'][k]} {known['number'][k]}", Grid(cells[k]), np.eye(2) * WIDTH,
                   load_direction=(0.0, 1.0), origin={"method": "MR-2D", "version": "0.1", "licence": "CC-BY-4.0"})
            for k in best]  # fmt: skip
    about = {
        "method": {"name": "Lookup", "summary": "The cell of the public training data whose known curve lies closest.",
                   "code": "https://github.com/MetaReferee/metareferee/blob/main/baselines/lookup.py"},
        "submitted_by": "MetaReferee", "targets": targets.name, "tries": a.tries,
        "training": {"data": "MR-2D 0.1, training part", "simulations": len(cells)},
    }  # fmt: skip
    write(a.out, about, designs)
    print(f"{len(designs)} targets, {a.tries} designs each. In the data, the closest curves have a typical error of "
          f"{np.median(errors):.3f}.")  # fmt: skip


if __name__ == "__main__":
    main()
