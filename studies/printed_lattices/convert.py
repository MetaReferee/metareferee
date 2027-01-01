"""Bring the published measured tables into the form that evaluate.py reads. Nothing is smoothed or shifted here.

    python tools/fetch_open_data.py get 14725395 RAW NAME [NAME ...]        fetch the 90 tables of the plastic lattices
    python studies/printed_lattices/convert.py RAW MEASURED                 one table for each lattice

Each published table holds one test: time, way of the plate, force and stress. The head of the table names the height of
the sample. The strain is the way of the plate divided by this height, and the stress is taken as it is.
"""

from __future__ import annotations

import csv
import pathlib
import re
import sys

import numpy as np

STEP = 0.0005
"""Step of the strain in the new tables."""


def read(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    rows = list(csv.reader(path.read_text(encoding="utf-8-sig").splitlines()))
    first = next(i for i, r in enumerate(rows) if len(r) == 4 and re.fullmatch(r"-?[\d.]+", r[0]))
    if rows[first - 2][1:] != ["Extension", "Primary load measurement", "Compressive stress"]:
        raise SystemExit(f"{path.name} has other columns than expected.")
    height = next(float(r[1]) for r in rows[:first] if r and "Anvil height" in r[0])
    table = np.array(rows[first:], float)
    return np.maximum.accumulate(table[:, 1]) / height, table[:, 3]


def main(raw: pathlib.Path, out: pathlib.Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    groups: dict[str, list[pathlib.Path]] = {}
    for path in sorted(raw.glob("*.csv")):
        kind, side, share, _ = path.stem.split("_")
        groups.setdefault(f"{kind}{side}-{share}", []).append(path)
    for name, paths in groups.items():
        tests = [read(p) for p in paths]
        x = np.arange(0, max(t[0][-1] for t in tests) + STEP, STEP)
        columns = []
        for strain, stress in tests:
            keep = np.append(True, np.diff(strain) > 0)
            y = np.interp(x, strain[keep], stress[keep])
            columns.append([f"{v:.6g}" if e <= strain[-1] else "" for e, v in zip(x, y)])
        with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["strain", *(p.stem for p in paths)])
            w.writerows([f"{e:.5f}", *row] for e, row in zip(x, zip(*columns)))
    print(len(groups), "lattices,", sum(map(len, groups.values())), "tests")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
