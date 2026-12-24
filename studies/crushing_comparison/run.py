"""Do three separate programs give the same crushing curves?

Four random plastic cells are squeezed by 20% between two plates. Their sides cannot move apart on average, and the
friction is 0.4. The crushing engine of MetaReferee is compared with two sets of stored curves: those of the small trial
program in C (verification/crushing_trial) and those of fedoo, a separate program by other authors that finds the
balance of forces step by step instead of following the motion.

    python studies/crushing_comparison/run.py out_folder                 all cells
    python studies/crushing_comparison/run.py out_folder --cells 0 --set speed=2e-3
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib

import numpy as np

from metareferee.core.cards_in import Material
from metareferee.engines.native.crush import crush
from metareferee.geometry.library import random_cell
from metareferee.geometry.quads import pixel_mesh
from metareferee.metrics.curves import curve_error, grid, resample

CURVES = pathlib.Path(__file__).resolve().parents[2] / "verification/crushing_trial/curves"
SETTINGS = {"strain": 0.2, "side": "fixed", "copies": False, "plate_friction": 0.4, "damping": 0.02}
"""The damping is that of the C program. Recipe 0.2 of Track C uses a stronger one."""


def stored(name: str) -> tuple[np.ndarray, np.ndarray]:
    table = np.genfromtxt(CURVES / f"{name}.csv", delimiter=",", names=True)
    return table["strain"], table["stress_MPa"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("--cells", type=int, nargs="*", default=[0, 1, 2, 3])
    p.add_argument("--set", nargs="*", default=[], help="changed settings, such as speed=2e-3 or copies=true")
    a = p.parse_args()
    changes = {k: json.loads(v) for k, v in (t.split("=") for t in a.set)}
    folder = pathlib.Path(a.out)
    folder.mkdir(parents=True, exist_ok=True)
    plastic, rows = Material.load("house-plastic-1"), []
    for cell in a.cells:
        design = random_cell(cell)
        mesh = pixel_mesh(design.shape.solid, np.ones(2), plates=True)
        r = crush(mesh, plastic, **{**SETTINGS, **changes})
        x, y = np.append(0, r.history["strain"]), np.append(0, r.history["stress_MPa"])
        with (folder / f"cell{cell}.csv").open("w", newline="") as f:
            names = list(r.history)
            table = csv.writer(f)
            table.writerow(names)
            table.writerows(zip(*(r.history[n] for n in names)))
        row = {"cell": cell, "outcome": r.outcome, "reached": round(float(x[-1]), 4), "seconds": round(r.seconds, 1)}
        row["elements"] = len(mesh.quads)
        row |= {f"stress_at_{100 * e:g}": round(float(np.interp(e, x, y)), 3) for e in (0.02, 0.05, 0.1, 0.15, 0.2)}
        for other in ("base", "fedoo"):
            u, v = stored(f"cell{cell}_{other}")
            at = grid(float(min(u[-1], x[-1])))
            row[f"error_{other}"] = round(curve_error(resample(x, y, at), resample(u, v, at)), 4)
        row |= {k: round(float(v), 6) for k, v in r.health.items()}
        rows.append(row)
        print(json.dumps(row), flush=True)
        with (folder / "summary.csv").open("w", newline="") as f:
            table = csv.DictWriter(f, list(rows[0]))
            table.writeheader()
            table.writerows(rows)


if __name__ == "__main__":
    main()
