"""How many cubes does a lattice need, and when are beams good enough?

Eight textbook shapes with three densities are calculated on ever finer grids. The finest grid serves as the
reference. Two ways to make the cubes are compared: a cube is either solid or empty ("full"), or it is
partly filled where the border of the solid cuts through it ("shared"). Beam results are added for struts.

    python studies/stiffness_resolution.py out.csv            all cases, about half an hour on one core
    python studies/stiffness_resolution.py out.csv --quick    coarse grids only, for a test
"""

from __future__ import annotations

import csv
import pathlib
import sys
import time

import numpy as np

from metareferee.core.design import Design, Struts
from metareferee.engines.beams import lattice_stiffness
from metareferee.engines.blocks import block_stiffness
from metareferee.errors import DesignError
from metareferee.geometry.library import STRUTS, textbook
from metareferee.geometry.raster import filling, to_grid

SHAPES = ("simple-cubic", "body-centred", "octet", "kelvin", "diamond-struts", "gyroid", "primitive", "diamond")
DENSITIES = (0.05, 0.10, 0.20)
LEAST_SHARE = 0.2


def shares(design: Design, n: int) -> dict[str, np.ndarray]:
    """Both ways to make the cubes. A grid that is too coarse for the shape gives an empty entry."""
    shared = filling(design, n)
    shared[shared < LEAST_SHARE] = 0
    out = {"shared": shared}
    if n <= 64:
        try:
            out["full"] = to_grid(design, n).solid
        except DesignError:
            out["full"] = np.zeros_like(shared)
    return out


def main(out: str, quick: bool) -> None:
    grids = (16, 24, 32) if quick else (24, 32, 48, 64, 96, 128)
    with pathlib.Path(out).open("w", newline="") as f:
        table = csv.writer(f)
        table.writerow(["shape", "density", "method", "grid", "solid_share", "C11", "C12", "C44", "steps", "seconds"])
        for shape in SHAPES:
            for density in DENSITIES:
                design = textbook(shape, density=density, cell_mm=1.0)
                if shape in STRUTS and isinstance(design.shape, Struts):
                    for beams in ("slender", "shear-flexible"):
                        c = lattice_stiffness(design.shape, design.cell_mm, beams=beams)
                        table.writerow([shape, density, f"beams {beams}", 0, density, c[0, 0], c[0, 1], c[3, 3], 1, 0])
                for n in grids:
                    for kind, share in shares(design, n).items():
                        if not share.any():
                            table.writerow([shape, density, kind, n, 0, "", "", "", 0, 0])
                            continue
                        began = time.perf_counter()
                        c, info = block_stiffness(share, design.cell_mm, tolerance=1e-6, cubic=True)
                        seconds = round(time.perf_counter() - began, 2)
                        size = float(np.mean(share))
                        table.writerow(
                            [shape, density, kind, n, size, c[0, 0], c[0, 1], c[3, 3], max(info["steps"]), seconds]
                        )
                        f.flush()
                print(shape, density, "done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], "--quick" in sys.argv)
