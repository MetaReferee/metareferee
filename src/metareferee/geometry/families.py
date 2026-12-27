"""Five families of plane cells, made from random numbers. They fill the data set MR-2D and serve as search spaces.

    noise       a smooth random pattern on one quarter of the cell, mirrored twice
    symmetric   a smooth random pattern with one of twelve symmetries that a repeating pattern in the plane can have
    honeycomb   hexagons with varying angles and wall thicknesses
    re-entrant  the same with walls that fold inwards
    voronoi     walls halfway between random points, like a cut through a foam

Every cell is a square picture of 96 x 96 pixels. The same family and number always give the same cell. A cell is only
accepted if it is one piece that repeats and carries load, if its density lies between 15% and 60%, and if no wall is
thinner than 7.5% of the width of the cell. Thinner walls would need very small elements and very long runs. A
connection between two thicker parts may be as narrow as 5%.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import ndimage
from scipy.spatial import Voronoi

from metareferee.checks.printability import thinnest
from metareferee.core.design import Design, Grid, Struts, cube, struts_from_list
from metareferee.errors import DesignError, UnsupportedError
from metareferee.geometry.grids import corner_contacts, grid_pieces
from metareferee.geometry.library import Rows
from metareferee.geometry.raster import to_grid

PIXELS = 96
DENSITY = (0.15, 0.60)
LIGHTEST = {"noise": 0.38}
"""Lighter cells of this family almost never hang together."""
THINNEST = 0.075
"""Thinnest allowed wall as a share of the width of the cell. A gap may be half as wide."""
NECK = 0.05
"""Narrowest allowed connection between two parts of a cell, for example where two round spots touch each other."""
_VERSION = {"noise": "1", "symmetric": "2", "honeycomb": "1", "re-entrant": "1", "voronoi": "1"}
"""In version 1 of the symmetric cells, a few pixels on the border of a hole depended on the processor."""

Operation = tuple[tuple[int, int, int, int], tuple[int, int]]
"""x -> M x + t. M is given row by row, and t in halves of the cell."""

_SAME, _TURN = (1, 0, 0, 1), (-1, 0, 0, -1)
_LEFT, _DOWN = (-1, 0, 0, 1), (1, 0, 0, -1)
_QUARTER, _BACK = (0, -1, 1, 0), (0, 1, -1, 0)
_SWAP, _CROSS = (0, 1, 1, 0), (0, -1, -1, 0)
_O, _X, _Y, _XY = (0, 0), (1, 0), (0, 1), (1, 1)

GROUPS: dict[str, tuple[Operation, ...]] = {
    "p1": ((_SAME, _O),),
    "p2": ((_SAME, _O), (_TURN, _O)),
    "pm": ((_SAME, _O), (_LEFT, _O)),
    "pg": ((_SAME, _O), (_LEFT, _Y)),
    "cm": ((_SAME, _O), (_LEFT, _O), (_SAME, _XY), (_LEFT, _XY)),
    "pmm": ((_SAME, _O), (_TURN, _O), (_LEFT, _O), (_DOWN, _O)),
    "pmg": ((_SAME, _O), (_TURN, _O), (_LEFT, _X), (_DOWN, _X)),
    "pgg": ((_SAME, _O), (_TURN, _O), (_LEFT, _XY), (_DOWN, _XY)),
    "cmm": tuple((m, t) for t in (_O, _XY) for m in (_SAME, _TURN, _LEFT, _DOWN)),
    "p4": ((_SAME, _O), (_TURN, _O), (_QUARTER, _O), (_BACK, _O)),
    "p4m": tuple((m, _O) for m in (_SAME, _TURN, _QUARTER, _BACK, _LEFT, _DOWN, _SWAP, _CROSS)),
    "p4g": (*((m, _O) for m in (_SAME, _TURN, _QUARTER, _BACK)), *((m, _XY) for m in (_LEFT, _DOWN, _SWAP, _CROSS))),
}
"""The twelve symmetries of repeating patterns that fit a square cell, by their usual short names."""


def _noise(n: int, power: float, rng: np.random.Generator) -> np.ndarray:
    """A smooth repeating pattern. The larger the power, the larger its spots."""
    k = np.fft.fftfreq(n, 1 / n)
    size = np.hypot(k[:, None], k[None])
    size[0, 0] = np.inf
    return np.asarray(np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) * size ** (-power / 2)).real)


def symmetrise(field: np.ndarray, group: str) -> np.ndarray:
    """Average of a square picture over all operations of a group."""
    n = len(field)
    i, j = 2 * np.mgrid[:n, :n] + 1  # twice the centres of the pixels, which keeps all numbers whole
    total = np.zeros_like(field)
    for (a, b, c, d), (t, u) in GROUPS[group]:
        total += field[(a * i + b * j + t * n) % (2 * n) // 2, (c * i + d * j + u * n) % (2 * n) // 2]
    return total / len(GROUPS[group])


def _solid_noise(rng: np.random.Generator, density: float) -> tuple[np.ndarray, dict]:
    power = rng.uniform(5, 10)
    half = _noise(PIXELS // 2, power, rng)  # it repeats by itself, but only its mirror images are put next to it
    whole = np.vstack([np.hstack([half, half[:, ::-1]]), np.hstack([half[::-1], half[::-1, ::-1]])])
    return whole > np.quantile(whole, 1 - density), {"smoothness": power}


def _solid_symmetric(rng: np.random.Generator, density: float) -> tuple[np.ndarray, dict]:
    group, power = str(rng.choice(list(GROUPS))), rng.uniform(5, 9)
    field = symmetrise(_noise(PIXELS, power, rng), group)
    field = np.round(field / np.ptp(field), 9)  # so that matching pixels are equal on every processor
    return field > np.quantile(field, 1 - density), {"symmetry": group, "smoothness": power}


def _picture(nodes: np.ndarray, rows: Rows, radius: np.ndarray, extra: dict) -> tuple[np.ndarray, dict]:
    s = struts_from_list(nodes, rows, 1.0)
    shape = Struts(s.nodes_fraction, s.start, s.end, s.shift, radius)
    return to_grid(Design("walls", shape, cube(1.0, 2)), PIXELS).solid, extra


def _solid_hexagons(rng: np.random.Generator, inwards: bool) -> tuple[np.ndarray, dict]:
    """Upright walls and slanted walls. Their lengths follow from the angle, because the cell has to be a square."""
    angle = np.radians(-rng.uniform(5, 45) if inwards else rng.uniform(5, 50))
    columns = 1 if inwards else int(rng.integers(1, 3))
    c, s = np.cos(angle), np.sin(angle)
    upright = columns * c - s  # so that the height 2 (upright + s) equals the width 2 c times the columns
    if upright < 0.25:
        return np.zeros((PIXELS, PIXELS), bool), {}
    side = 2 * columns * c
    nodes: list[list[float]] = []
    rows: Rows = []
    for k in range(columns):
        nodes += [[2 * c * k, 0], [2 * c * k, upright], [2 * c * k + c, upright + s], [2 * c * k + c, 2 * upright + s]]
        a, before, after = 4 * k, 4 * ((k - 1) % columns), 4 * ((k + 1) % columns)
        left, right = -int(k == 0), int(k == columns - 1)
        rows += [(a, a + 1, (0, 0)), (a + 2, a + 3, (0, 0)), (a + 1, a + 2, (0, 0)), (a + 1, before + 2, (left, 0))]
        rows += [(a + 3, a, (0, 1)), (a + 3, after, (right, 1))]
    straight, slanted = rng.uniform(THINNEST, 0.2, 2) / 2
    radius = np.array([straight if j % 6 < 2 else slanted for j in range(len(rows))])
    turned = bool(rng.integers(2))
    solid, extra = _picture(np.array(nodes) / side, rows, radius, {
        "angle_deg": float(np.degrees(angle)), "columns": columns, "upright_wall": float(2 * straight),
        "slanted_wall": float(2 * slanted), "turned": turned})  # fmt: skip
    return (solid.T if turned else solid), extra


def _solid_voronoi(rng: np.random.Generator, density: float) -> tuple[np.ndarray, dict]:
    count, spread, points = int(rng.integers(3, 13)), rng.uniform(0.3, 0.9), np.zeros((0, 2))
    least = spread * np.sqrt(1 / count)  # distance between two points; larger values give a more even foam
    for _ in range(2000):
        p = rng.uniform(size=2)
        if len(points) == 0 or np.linalg.norm((points - p + 0.5) % 1 - 0.5, axis=1).min() > least:
            points = np.vstack([points, p])
        if len(points) == count:
            break
    copies = np.concatenate([points + np.array([i, j]) for i in (0, -1, 1) for j in (0, -1, 1)])
    v = Voronoi(copies)
    nodes: list[np.ndarray] = []
    rows: Rows = []
    known: dict[tuple[float, ...], int] = {}
    for (p, q), (a, b) in zip(v.ridge_points, v.ridge_vertices):
        if min(a, b) < 0 or (p >= count and q >= count):
            continue  # this wall belongs to a copy
        ends = []
        for corner in v.vertices[[a, b]]:
            home = np.floor(np.round(corner, 9))
            key = tuple(np.round(corner - home, 6) % 1)
            if key not in known:
                known[key] = len(nodes)
                nodes.append(corner - home)
            ends.append((known[key], home))
        (i, h), (j, g) = ends
        rows.append((i, j, (int(g[0] - h[0]), int(g[1] - h[1]))))
    wall = rng.uniform(THINNEST, 0.16)
    extra = {"points": len(points), "evenness": float(spread), "wall": float(wall)}
    if any(i == j and s == (0, 0) for i, j, s in rows):
        return np.zeros((PIXELS, PIXELS), bool), extra
    return _picture(np.array(nodes), rows, np.full(len(rows), wall / 2), extra)


FAMILIES: dict[str, Callable[[np.random.Generator, float], tuple[np.ndarray, dict]]] = {
    "noise": _solid_noise,
    "symmetric": _solid_symmetric,
    "honeycomb": lambda rng, density: _solid_hexagons(rng, False),
    "re-entrant": lambda rng, density: _solid_hexagons(rng, True),
    "voronoi": _solid_voronoi,
}


def _usable(solid: np.ndarray) -> bool:
    """One piece that repeats in both directions, neither too light nor too heavy, without thin walls or narrow gaps."""
    if not DENSITY[0] <= solid.mean() <= DENSITY[1] or corner_contacts(solid):
        return False
    _, found = grid_pieces(solid)
    if found.count != 1 or not all(found.endless(0, d) for d in (0, 1)):
        return False
    wide = np.pad(solid, PIXELS // 4, mode="wrap")  # after its surface is worn away, it must still hang together
    left = ndimage.distance_transform_edt(wide)[(slice(PIXELS // 4, -PIXELS // 4),) * 2] > NECK * PIXELS / 2
    if grid_pieces(left)[1].count != 1:
        return False
    size, around = np.full(2, 1 / PIXELS), (True, True)
    return thinnest(solid, size, around) >= THINNEST and thinnest(~solid, size, around) >= THINNEST / 2


def family_cell(family: str, number: int, cell_mm: float = 1.0) -> Design:
    """Cell with a number from one of the families. The load runs along the second direction."""
    if family not in FAMILIES:
        raise UnsupportedError(f"There is no family called '{family}'.", advice=f"Known: {', '.join(FAMILIES)}.")
    rng = np.random.default_rng([list(FAMILIES).index(family), number])
    for tries in range(10000):
        if tries % 1000 == 0:  # light cells are rarer, so the same density is wanted many times
            density = rng.uniform(LIGHTEST.get(family, DENSITY[0]), DENSITY[1])
        try:
            solid, extra = FAMILIES[family](rng, density)
        except DesignError:  # a foam can have a joint that lies far outside, which is no useful cell
            continue
        if _usable(solid):
            origin = {"method": f"family {family}", "version": _VERSION[family], "licence": "CC0-1.0", "seed": number}
            return Design(f"{family} {number}", Grid(solid), cube(cell_mm, 2), load_direction=(0.0, 1.0),
                          origin=origin | {"tries": tries + 1} | extra)  # fmt: skip
    raise UnsupportedError(f"No usable cell was found for the family '{family}' and the number {number}.")
