"""Do both crushing engines give the same curve under the rules of Track C?

Each cell is squeezed with free sides, friction and contact with its own copies. Both engines get the same mesh.

    python studies/engine_comparison/run.py out_folder --cells 0 1 2 3 --engines native-crush fedoo-crush
    python studies/engine_comparison/run.py out_folder --summary       only compare the stored curves
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.result import RawResult
from metareferee.engines.interface import get_engine
from metareferee.geometry.library import random_cell
from metareferee.tracks.crushing import distance

OPTIONS = {
    "cells": [1, 1],
    "strain": 0.4,
    "outline": "pixels",
    "flaw": {"share_of_wall": 0, "seed": 0},
    "damping": 0.02,
}
"""The damping is that of recipe 0.1. Later versions of the recipe use a stronger one."""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--cells", type=int, nargs="*", default=[0, 1, 2, 3])
    p.add_argument("--engines", nargs="*", default=["native-crush", "fedoo-crush"])
    p.add_argument("--set", nargs="*", default=[], help="changed settings, such as strain=0.2")
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    folder = pathlib.Path(a.out)
    folder.mkdir(parents=True, exist_ok=True)
    recipe, plastic = Recipe.load("crush-cell-2d"), Material.load("house-plastic-1")
    options = OPTIONS | {k: json.loads(v) for k, v in (t.split("=") for t in a.set)}
    for cell in [] if a.summary else a.cells:
        for name in a.engines:
            r = get_engine(name).run(random_cell(cell), recipe, plastic, **options)
            r.save(folder / f"cell{cell}.{name}.json")
            end = r.history["strain"][-1] if len(r.history.get("strain", ())) else 0
            print(cell, name, r.outcome, r.reason, f"strain {end:.3f}, {r.steps} steps, {r.seconds:.0f} s", flush=True)
    rows = []
    for path in sorted(folder.glob("cell*.native-crush.json")):
        other = path.with_name(path.name.replace("native", "fedoo"))
        if not other.exists():
            continue
        first, second = RawResult.load(path), RawResult.load(other)
        row = {"cell": path.name.split(".")[0]}
        for r in (first, second):
            x, y = r.history["strain"], r.history["stress_MPa"]
            row |= {f"{r.engine} reached": round(float(x[-1]), 4), f"{r.engine} seconds": round(r.seconds)}
            for e in (0.02, 0.05, 0.1, 0.2, 0.3, 0.4):
                row[f"{r.engine} stress at {e:.0%}"] = round(float(np.interp(e, x, y)), 3) if x[-1] >= e - 1e-6 else ""
        row["distance"] = round(distance(second, first, recipe.settings["compare_until"]), 4)
        rows.append(row)
        print(row["cell"], "distance between the engines", row["distance"])
    if rows:
        with (folder / "summary.csv").open("w", newline="") as f:
            table = csv.DictWriter(f, list(rows[0]))
            table.writeheader()
            table.writerows(rows)


if __name__ == "__main__":
    main()
