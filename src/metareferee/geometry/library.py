"""Textbook lattices. They serve as test cases and as the yardstick for energy absorption."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import ndimage

from metareferee.core.design import Design, Grid, Struts, cube, struts_from_list
from metareferee.errors import UnsupportedError
from metareferee.geometry.struts import radius_for_density
from metareferee.readers.surfaces import NAMED, region_design, surface_design

Rows = list[tuple[int, int, tuple[int, ...]]]
Unit = tuple[np.ndarray, Rows, np.ndarray]
"""Node positions as fractions of the cell, struts as (from, to, shift), and the cell with a size of 1."""


def _neighbours(nodes: np.ndarray, cell: np.ndarray, length: float) -> Rows:
    """All pairs of nodes at one distance, each listed once."""
    d, rows = nodes.shape[1], []
    for i in range(len(nodes)):
        for j in range(len(nodes)):
            for k in np.ndindex(*(3,) * d):
                step = tuple(int(c) - 1 for c in k)
                if abs(np.linalg.norm((nodes[j] + step - nodes[i]) @ cell) - length) < 1e-6 * length:
                    if (j, i, tuple(-c for c in step)) not in rows:
                        rows.append((i, j, step))
    return rows


def _simple_cubic() -> Unit:
    return np.zeros((1, 3)), [(0, 0, (1, 0, 0)), (0, 0, (0, 1, 0)), (0, 0, (0, 0, 1))], np.eye(3)


def _body_centred() -> Unit:
    nodes = np.array([[0, 0, 0], [0.5, 0.5, 0.5]])
    return nodes, _neighbours(nodes, np.eye(3), np.sqrt(0.75)), np.eye(3)


def _body_centred_edges() -> Unit:
    nodes, rows, cell = _body_centred()
    return nodes, rows + _simple_cubic()[1], cell


def _face_centred_nodes() -> np.ndarray:
    return np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])


def _octet() -> Unit:
    nodes = _face_centred_nodes()
    return nodes, _neighbours(nodes, np.eye(3), np.sqrt(0.5)), np.eye(3)


def _diamond_struts() -> Unit:
    nodes = np.vstack([_face_centred_nodes(), _face_centred_nodes() + 0.25])
    return nodes, _neighbours(nodes, np.eye(3), np.sqrt(3) / 4), np.eye(3)


def _kelvin() -> Unit:
    """The cell that Lord Kelvin proposed for foams: eight hexagons and six squares."""
    q = np.array([[0.5, 0.25, 0], [0.5, 0.75, 0], [0.25, 0.5, 0], [0.75, 0.5, 0]])
    nodes = np.vstack([q, q[:, [2, 0, 1]], q[:, [1, 2, 0]]])
    return nodes, _neighbours(nodes, np.eye(3), np.sqrt(2) / 4), np.eye(3)


def _hexagons(angle_deg: float, upright: float) -> Unit:
    """Upright walls joined by slanted walls of length 1, which rise (or fall) by the given angle."""
    c, s = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
    size = np.array([2 * c, 2 * (upright + s)])
    nodes = np.array([[0, 0], [0, upright], [c, upright + s], [c, 2 * upright + s]]) / size
    rows: Rows = [(0, 1, (0, 0)), (2, 3, (0, 0)), (1, 2, (0, 0)), (1, 2, (-1, 0)), (3, 0, (0, 1)), (3, 0, (1, 1))]
    return nodes, rows, np.diag(size) / size[0]


def _honeycomb() -> Unit:
    """Regular hexagons. The cell is a rectangle with four nodes, and it is 1.732 wall lengths wide."""
    return _hexagons(30.0, 1.0)


def _re_entrant() -> Unit:
    """Honeycomb with walls that fold inwards, so that it gets narrower when it is squeezed."""
    return _hexagons(-30.0, 2.0)


def _square() -> Unit:
    return np.zeros((1, 2)), [(0, 0, (1, 0)), (0, 0, (0, 1))], np.eye(2)


def _triangle() -> Unit:
    rows: Rows = [(0, 0, (1, 0)), (1, 1, (1, 0)), (0, 1, (0, 0)), (0, 1, (-1, 0)), (1, 0, (0, 1)), (1, 0, (1, 1))]
    return np.array([[0, 0], [0.5, 0.5]]), rows, np.diag([1, np.sqrt(3)])


STRUTS: dict[str, Callable[[], Unit]] = {
    "simple-cubic": _simple_cubic,
    "body-centred": _body_centred,
    "body-centred-edges": _body_centred_edges,
    "octet": _octet,
    "kelvin": _kelvin,
    "diamond-struts": _diamond_struts,
    "honeycomb": _honeycomb,
    "square": _square,
    "triangle": _triangle,
    "re-entrant": _re_entrant,
}

NAMES = (*STRUTS, *NAMED)
"""Lattices that exist at every density."""
FILLED = ("gyroid-filled", "diamond-filled", "iwp-filled", "primitive-filled")
"""One side of a well-known surface, filled with solid. Papers call this a solid network, a skeletal or a strut-based
lattice. Below 2% solid for the gyroid and the I-WP, 8% for the diamond and 21% for the Schwarz P surface, it falls into
pieces."""
SHEETS = ("holes",)
"""Plane sheets whose density has a lower limit."""


def _holes(density: float | None, radius_mm: float | None, cell_mm: float, pixels: int = 400) -> Design:
    """A plane sheet with one round hole in each square cell, as a fine picture.

    In rubber, such a sheet changes its pattern suddenly when it is pressed: the holes turn into flat ovals that lie
    and stand by turns. radius_mm is half the thickness of the wall between two holes.
    """
    least = 1 - np.pi / 4  # the holes touch each other
    if density is not None and not least < density < 1:
        raise UnsupportedError(
            f"A sheet with round holes cannot have a density of {density:g}.",
            advice=f"Below {least:.3f}, the holes would overlap. Choose a value between {least:.3f} and 1.",
        )
    if radius_mm is not None and not 0 < 2 * radius_mm < cell_mm:
        raise UnsupportedError("The wall between two holes must be thinner than the cell.", source="radius_mm")
    hole = np.sqrt((1 - density) / np.pi) if density is not None else 0.5 - (radius_mm or 0) / cell_mm
    x = (np.arange(pixels) + 0.5) / pixels - 0.5
    return Design("holes", Grid(x[:, None] ** 2 + x[None] ** 2 > hole**2), cube(cell_mm, 2), load_direction=(0.0, 1.0))


def textbook(
    name: str, *, density: float | None = None, radius_mm: float | None = None, cell_mm: float = 10.0
) -> Design:
    """One textbook lattice with a wanted density or a wanted strut radius (half the wall thickness in 2D).

    cell_mm is the first edge length of the cell. The density is counted without correcting for overlap at the nodes.
    """
    origin = {"method": "textbook", "version": "1", "licence": "CC0-1.0"}
    if name in NAMED:
        design = surface_design(
            name, cell_mm=cell_mm, density=density, wall_mm=None if radius_mm is None else 2 * radius_mm
        )
        design.origin.update(origin)
        return design
    if name not in (*NAMES, *FILLED, *SHEETS):
        known = ", ".join((*NAMES, *FILLED, *SHEETS))
        raise UnsupportedError(f"There is no textbook lattice called '{name}'.", advice=f"Known names: {known}.")
    if name in FILLED:
        if density is None:
            raise UnsupportedError("A filled lattice needs a density.", advice="For example: density=0.3")
        design = region_design(name.removesuffix("-filled"), cell_mm=cell_mm, density=density, name=name)
        design.origin.update(origin)
        return design
    if (density is None) == (radius_mm is None):
        raise UnsupportedError("Exactly one of density and radius_mm is needed.", advice="For example: density=0.1")
    if name == "holes":
        design = _holes(density, radius_mm, cell_mm)
        design.origin.update(origin)
        return design
    nodes, rows, cell = STRUTS[name]()
    cell = cell * cell_mm
    if radius_mm is None and density is not None:
        radius_mm = radius_for_density(struts_from_list(nodes, rows, 1.0), cell, density)
    assert radius_mm is not None
    load = (0.0,) * (len(cell) - 1) + (1.0,)
    return Design(name, struts_from_list(nodes, rows, radius_mm), cell, load_direction=load, origin=origin)


def _smooth_noise(n: int, power: float, rng: np.random.Generator) -> np.ndarray:
    """A smooth random pattern of n x n values with average 0 and spread 1."""
    k = np.fft.fftshift(np.mgrid[:n, :n] - int((n + 1) / 2))
    size = np.power(k[0] ** 2 + k[1] ** 2 + 1e-10, -power / 4.0)
    size[0, 0] = 0
    g = np.fft.ifft2((rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) * size).real
    return np.asarray((g - g.mean()) / g.std())


def random_cell(seed: int, quarter: int = 48, cell_mm: float = 1.0) -> Design:
    """A random pixel cell: a smooth random pattern on one quarter, mirrored twice.

    The recipe follows the public description and code of the VideoMetamaterials project (MIT licence). The random
    numbers differ, so these cells are not in the published dataset.
    """
    rng = np.random.default_rng(seed)
    threshold, least = rng.uniform() * 0.5, int(quarter * 0.1)
    while True:
        q = _smooth_noise(quarter, 6, rng) > threshold
        if min(q[0].sum(), q[-1].sum(), q[:, 0].sum(), q[:, -1].sum()) >= least and ndimage.label(q)[1] == 1:
            top = np.hstack([q, q[:, ::-1]])
            solid = np.vstack([top, top[::-1]]).T
            origin = {"method": "random pixel cell", "version": "1", "licence": "CC0-1.0", "seed": seed}
            return Design(f"random cell {seed}", Grid(solid), cube(cell_mm, 2), origin=origin)


def unit_struts(name: str, radius: float) -> tuple[Struts, np.ndarray]:
    """A textbook lattice in a cell of size 1, for tests."""
    nodes, rows, cell = STRUTS[name]()
    return struts_from_list(nodes, rows, radius), cell


__all__ = ["NAMES", "SHEETS", "STRUTS", "cube", "random_cell", "textbook", "unit_struts"]
