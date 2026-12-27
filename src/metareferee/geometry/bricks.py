"""Fill a design in space with small bricks whose surface follows the true shape.

First, the cell is divided into equal cubes, and the cubes inside of the material are kept. Such a body has steps like a
staircase. Then every node of the surface slides towards the true surface, as far as the bricks keep a good shape. The
share of solid is the one of the design.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from metareferee.core.design import Design, Struts, Surface
from metareferee.errors import DesignError, UnsupportedError
from metareferee.geometry.raster import _surface_distance, grid_shape, relative_density, strut_distance, to_grid

CORNERS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
"""The corners of a brick, in the order that solids.c expects."""
BESIDE = np.array([[1, 3, 4], [2, 0, 5], [3, 1, 6], [0, 2, 7], [7, 5, 0], [4, 6, 1], [5, 7, 2], [6, 4, 3]])
"""The three neighbours of each corner."""
FACES = {(0, -1): (0, 4, 7, 3), (0, 1): (1, 2, 6, 5), (1, -1): (0, 1, 5, 4), (1, 1): (3, 7, 6, 2),
         (2, -1): (0, 3, 2, 1), (2, 1): (4, 5, 6, 7)}  # fmt: skip
"""The six sides of a brick, seen from outside."""
FLATTEST = 0.3
"""Smallest allowed volume at a corner of a brick, as a share of the one of the cube."""
FARTHEST = 0.45
"""How far a node may slide, as a share of the edge of a cube."""


@dataclass(frozen=True)
class BrickMesh:
    """A solid made of bricks.

    nodes: positions in millimetres. bricks: eight nodes each.
    shift: for each corner, the copy of the block in which this corner lies (three whole numbers).
    cut: for each node and direction, -1 or 1 if the solid ends there at the lower or upper end of the block, or 0.
    skin, skin_shift: triangles that cover the free surface, seen from outside, and the copies of their corners.
    """

    nodes: np.ndarray
    bricks: np.ndarray
    shift: np.ndarray
    size: np.ndarray
    cut: np.ndarray
    skin: np.ndarray
    skin_shift: np.ndarray

    @property
    def corners(self) -> np.ndarray:
        return self.nodes[self.bricks] + self.shift * self.size

    @property
    def openings(self) -> np.ndarray:
        """Volume that the three edges of each corner span. It is positive in every healthy brick."""
        return openings(self.corners)

    @property
    def volumes(self) -> np.ndarray:
        """Exact volume of each brick, from two points in each direction."""
        return np.asarray(determinants(self.corners).sum(1))


def openings(x: np.ndarray) -> np.ndarray:
    side = x[:, BESIDE] - x[:, :, None]
    return np.asarray(np.linalg.det(side))


def point_slopes() -> np.ndarray:
    """Slopes of the eight corner functions at the eight points: point, direction, corner."""
    sign = 2 * CORNERS - 1.0
    at = sign / np.sqrt(3)
    out = np.empty((8, 3, 8))
    for d in range(3):
        rest = [k for k in range(3) if k != d]
        out[:, d] = 0.125 * sign[:, d] * np.prod([1 + np.outer(at[:, k], sign[:, k]) for k in rest], axis=0)
    return out


def determinants(x: np.ndarray) -> np.ndarray:
    """Volume that belongs to each of the eight points of every brick."""
    return np.asarray(np.linalg.det(np.einsum("qda,eai->eqdi", point_slopes(), x)))


def depth(design: Design, shape: tuple[int, ...]) -> np.ndarray:
    """Distance from the centre of each cube to the surface of the solid, below zero inside."""
    s, h = design.shape, float((np.linalg.norm(design.cell_mm, axis=1) / shape).max())
    if isinstance(s, Struts):
        return np.minimum(strut_distance(s, design.cell_mm, shape, 3 * h), 3 * h)
    if isinstance(s, Surface):
        return np.asarray(_surface_distance(s.equation, design.cell_mm, shape) - 0.5 * s.wall_mm)
    solid = to_grid(design, shape).solid
    wide = [(k, k) for k in shape]
    wrapped = np.pad(solid, wide, mode="wrap")
    away = ndimage.distance_transform_edt(~wrapped) - ndimage.distance_transform_edt(wrapped)
    inner = tuple(slice(k, 2 * k) for k in shape)
    return np.asarray((away - 0.5 * np.sign(away))[inner] * h)


def brick_mesh(
    design: Design,
    n: int,
    cells: tuple[int, int, int] = (1, 1, 1),
    cut: tuple[bool, bool, bool] = (False, False, False),
    smooth: bool = True,
) -> BrickMesh:
    """Bricks for a block of several cells. n: cubes along the shortest edge of the cell.

    cut: directions in which the block ends instead of repeating.
    """
    if design.dim != 3 or not np.allclose(design.cell_mm, np.diag(np.diag(design.cell_mm))):
        raise UnsupportedError("Bricks need a cell in space with right angles.", source=design.name)
    shape = grid_shape(design.cell_mm, n)
    edge = np.diag(design.cell_mm) / shape
    field = depth(design, shape)
    if isinstance(design.shape, (Struts, Surface)):
        wanted = relative_density(design, max(96, n))
        level = float(np.quantile(field, wanted))
        # in a symmetric lattice, many cubes have the same distance. Take all or none of them, whichever is closer
        tie = 1e-6 * float(edge.min())
        solid, more = field < level - tie, field <= level + tie
        if not solid.any() or more.mean() / wanted < wanted / solid.mean():
            solid = more
    else:
        solid, level = field < 0, 0.0
        wanted = float(solid.mean())
    if not solid.any():
        raise DesignError("At this size, no brick lies inside the material.", source=design.name)
    whole = np.tile(solid, cells)
    count, ends = np.array(whole.shape), np.asarray(cut, bool)
    place = np.argwhere(whole)
    at = place[:, None] + CORNERS
    shift = np.where(ends, 0, at // count)
    at = at - shift * count
    code = np.ravel_multi_index(tuple(np.moveaxis(at, -1, 0)), tuple(count + 1))
    used, bricks = np.unique(code, return_inverse=True)
    bricks = bricks.reshape(-1, 8)
    grid = np.stack(np.unravel_index(used, tuple(count + 1)), 1)
    ending = np.where(ends, np.where(grid == 0, -1, np.where(grid == count, 1, 0)), 0)
    faces, moved = [], []
    for (axis, way), local in FACES.items():
        other = place.copy()
        other[:, axis] += way
        outside = ends[axis] & ((other[:, axis] < 0) | (other[:, axis] == count[axis]))
        free = ~whole[tuple((other % count).T)] & ~outside
        for three in ((0, 1, 2), (0, 2, 3)):
            pick = [local[k] for k in three]
            faces.append(bricks[free][:, pick])
            moved.append(shift[free][:, pick])
    skin, skin_shift = np.concatenate(faces), np.concatenate(moved)
    size, x = count * edge, grid * edge
    if smooth:
        x = _slide(x, bricks, shift, size, edge, field, level, wanted, np.unique(skin), ending)
    return BrickMesh(x, bricks, shift, size, ending, skin, skin_shift)


def _slide(
    x0: np.ndarray, bricks: np.ndarray, shift: np.ndarray, size: np.ndarray, edge: np.ndarray, field: np.ndarray,
    level: float, wanted: float, surface: np.ndarray, ending: np.ndarray,
) -> np.ndarray:  # fmt: skip
    """Move the nodes of the surface towards the true one, and then the inner nodes between their neighbours."""
    free = (ending == 0).astype(float)

    def value(x: np.ndarray) -> np.ndarray:
        return np.asarray(ndimage.map_coordinates(field, (x / edge - 0.5).T, order=1, mode="grid-wrap"))

    def slid(level: float) -> np.ndarray:
        x = x0.copy()
        for _ in range(4):
            p = x[surface]
            slope = np.stack([value(p + step) - value(p - step) for step in 0.75 * np.diag(edge)], 1) / (1.5 * edge)
            slope *= free[surface]
            way = (value(p) - level)[:, None] * slope / np.maximum((slope**2).sum(1), 0.05)[:, None]
            x[surface] = x0[surface] + np.clip(p - way - x0[surface], -FARTHEST * edge, FARTHEST * edge)
        return x

    def healthy(x: np.ndarray) -> np.ndarray:
        """Take back a part of the movement where a corner of a brick would become too flat."""
        keep, cube = np.ones(len(x)), float(edge.prod())
        for _ in range(60):
            now = x0 + keep[:, None] * (x - x0)
            bad = (openings(now[bricks] + shift * size) < FLATTEST * cube).any(1)
            if not bad.any():
                return now
            keep[np.unique(bricks[bad])] *= 0.8
        return x0

    def share(x: np.ndarray) -> float:
        return float(determinants(x[bricks] + shift * size).sum() / size.prod())

    # the surface keeps small steps, so the level is chosen such that the share of solid is right in the end
    low, high = level - 0.3 * float(edge.mean()), level + 0.3 * float(edge.mean())
    x = healthy(slid(level))
    for _ in range(12):
        off = share(x) - wanted
        if abs(off) < 1e-4 * wanted:
            break
        low, high = (low, level) if off > 0 else (level, high)
        level = 0.5 * (low + high)
        x = healthy(slid(level))
    return _even(x, bricks, shift, size, surface, free, float(edge.prod()))


def _even(
    x: np.ndarray, bricks: np.ndarray, shift: np.ndarray, size: np.ndarray, surface: np.ndarray, free: np.ndarray,
    cube: float,
) -> np.ndarray:  # fmt: skip
    """Inner nodes move halfway to the average of their neighbours, a few times."""
    inner = np.ones(len(x), bool)
    inner[surface] = False
    a = np.repeat(np.arange(8), 3)
    b = BESIDE.ravel()
    start, end = bricks[:, a].ravel(), bricks[:, b].ravel()
    step = (shift[:, b] - shift[:, a]).reshape(-1, 3) * size
    count = np.bincount(start, minlength=len(x))[:, None]
    out = x
    for _ in range(6):
        way = out[end] + step - out[start]
        mean = np.stack([np.bincount(start, way[:, d], len(x)) for d in range(3)], 1) / count
        out = out + 0.5 * mean * free * inner[:, None]
    good = openings(out[bricks] + shift * size).min() > min(FLATTEST * cube, openings(x[bricks] + shift * size).min())
    return out if good else x
