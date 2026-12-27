"""How many bricks does a thick strut need?

    python verification/thick_part_mesh.py verification/thick_part_mesh.jsonl          some hours on one processor core

One cell of each lattice is crushed by 50% with four meshes: 3, 4, 5 and 6 bricks across the thinnest strut or wall.
Lattices and numbers of bricks can also be given behind the name of the file, for example: kelvin-10 4,6
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.engines.native.bodies import SolidCrushing
from metareferee.geometry.library import textbook
from metareferee.tracks.crushing import run_slow_enough

STRUTS = "body-centred-10,kelvin-10,simple-cubic-10,body-centred-20,kelvin-20,octet-20,simple-cubic-20"
CELLS = STRUTS + ",gyroid-30,primitive-30"
BRICKS = "3,4,5,6"


def main(out: pathlib.Path, cells: str = CELLS, bricks: str = BRICKS) -> None:
    solid, recipe, at = Material.load("house-plastic-1"), Recipe.load("crush-solids-3d"), np.linspace(0, 0.49, 99)
    for name in cells.split(","):
        family, share = name.rsplit("-", 1)
        design = textbook(family, density=int(share) / 100, cell_mm=1.0)
        for across in map(float, bricks.split(",")):
            began = time.perf_counter()
            run, slower = run_slow_enough(SolidCrushing(), design, recipe, solid, cells=[1, 1, 1], bricks=across)
            y = np.interp(at, run.history["strain"], run.history["stress_MPa"])
            row = {"cell": name, "bricks_across": across, "bricks": run.health["bricks"], "outcome": run.outcome,
                   "solid_share": run.health.get("solid_share"), "seconds": round(time.perf_counter() - began),
                   "slower": bool(slower), "recipe": recipe.version, "energy": round(float(np.trapezoid(y, at)), 5),
                   "peak": round(float(y.max()), 4)}  # fmt: skip
            print(row, flush=True)
            curves = {"strain": at.round(4).tolist(), "stress": y.round(5).tolist()}
            print("MESH " + json.dumps(row | curves), flush=True)  # a computer far away may only send its log
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row | curves) + "\n")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), *sys.argv[2:4])
