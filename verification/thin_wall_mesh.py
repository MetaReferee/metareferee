"""How small must the triangles of a thin wall be?

    python verification/thin_wall_mesh.py verification/thin_wall_mesh.jsonl          about 40 minutes

One cell of four lattices is crushed by 50% with four meshes. The triangles are 2.6, 2.0, 1.4 and 1.0 times as large as
the wall is thick. The result decided the mesh of the recipe crush-shells-3d 0.4, see docs/guides/other-solvers.md.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.engines.native.walls import ShellCrushing
from metareferee.geometry.library import textbook
from metareferee.tracks.crushing import run_slow_enough

CELLS = ("diamond-10", "gyroid-10", "primitive-10", "gyroid-20")
SIZES = (2.6, 2.0, 1.4, 1.0)
"""Length of the triangles divided by the thickness of the wall."""


def main(out: pathlib.Path) -> None:
    solid, recipe, at = Material.load("house-plastic-1"), Recipe.load("crush-shells-3d"), np.linspace(0, 0.49, 99)
    for name in CELLS:
        family, share = name.rsplit("-", 1)
        design = textbook(family, density=int(share) / 100, cell_mm=1.0)
        for size in SIZES:
            began = time.perf_counter()
            run, slower = run_slow_enough(ShellCrushing(), design, recipe, solid, cells=[1, 1, 1], coarseness=size)
            y = np.interp(at, run.history["strain"], run.history["stress_MPa"])
            row = {"cell": name, "coarseness": size, "triangles": run.health["triangles"], "outcome": run.outcome,
                   "seconds": round(time.perf_counter() - began), "slower": bool(slower),
                   "energy": round(float(np.trapezoid(y, at)), 5), "peak": round(float(y.max()), 4)}  # fmt: skip
            print(row, flush=True)
            curves = {"strain": at.round(4).tolist(), "stress": y.round(5).tolist()}
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row | curves) + "\n")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
