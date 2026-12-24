"""How many cubes does a lattice need, and when are beams good enough?

Textbook shapes with three densities are calculated on finer and finer grids. The finest grid serves as the
reference. Two ways to make the cubes are compared: a cube is either solid or empty ("full"), or it is partly
filled where the border of the solid cuts through it ("shared"). Beam results are added for struts.

    python studies/stiffness_resolution/run.py solid out.csv       eight cells in space, half an hour on one core
    python studies/stiffness_resolution/run.py plane out.csv       four plane cells
    python studies/stiffness_resolution/run.py unseen out.csv      shapes that were not used to choose the rule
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
from metareferee.geometry.library import textbook
from metareferee.geometry.raster import filling, to_grid
from metareferee.metrics.stiffness import matrix_error

PARTS = {
    "solid": (
        ("simple-cubic", "body-centred", "octet", "kelvin", "diamond-struts", "gyroid", "primitive", "diamond"),
        (24, 32, 48, 64, 96, 128),
    ),
    "plane": (("honeycomb", "square", "triangle", "re-entrant"), (64, 96, 128, 192, 256, 384, 768)),
    "unseen": (("body-centred-edges", "iwp", "neovius", "frd"), (48, 64, 96, 128)),
}
DENSITIES = (0.05, 0.10, 0.20)
LEAST_SHARE = 0.2


def shares(design: Design, n: int) -> dict[str, np.ndarray]:
    """Both ways to make the cubes. A grid that is too coarse for the shape gives an empty entry."""
    shared = filling(design, n)
    shared[shared < LEAST_SHARE] = 0
    try:
        full = to_grid(design, n).solid
    except DesignError:
        full = np.zeros_like(shared)
    return {"shared": shared, "full": full}


def thickness(design: Design) -> float:
    return float(2 * np.min(design.shape.radius_mm)) if isinstance(design.shape, Struts) else design.shape.wall_mm


def main(part: str, out: str) -> None:
    shapes, grids = PARTS[part]
    with pathlib.Path(out).open("w", newline="") as f:
        table = csv.writer(f)
        table.writerow("shape density method grid thickness thickness_to_length solid_share C error seconds".split())
        for shape in shapes:
            for density in DENSITIES:
                design = textbook(shape, density=density, cell_mm=1.0)
                side, t, results = np.linalg.norm(design.cell_mm, axis=1).min(), thickness(design), []
                slim = 0.0
                if isinstance(design.shape, Struts):
                    slim = t / float(np.linalg.norm(design.shape.vectors_mm(design.cell_mm), axis=1).min())
                    for beams in ("slender", "shear-flexible"):
                        c = lattice_stiffness(design.shape, design.cell_mm, beams=beams)
                        results.append((f"beams {beams}", 0, density, c, 0.0))
                for n in grids:
                    for kind, share in shares(design, n).items():
                        if share.any() and (kind == "shared" or n <= grids[-2]):
                            began = time.perf_counter()
                            c, _ = block_stiffness(share, design.cell_mm, tolerance=1e-6, cubic=design.dim == 3)
                            results.append((kind, n, float(np.mean(share)), c, time.perf_counter() - began))
                best = next(r[3] for r in reversed(results) if r[0] == "shared")
                for kind, n, share_, c, seconds in results:
                    numbers = " ".join(f"{v:.8g}" for v in c[np.triu_indices(len(c))])
                    error = matrix_error(c, best)
                    row = [shape, density, kind, n, t / side, slim, share_, numbers, error, round(seconds, 2)]
                    table.writerow(row)
                f.flush()
                print(shape, density, "done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
