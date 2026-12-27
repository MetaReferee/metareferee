"""Fill a design in space with small bricks whose surface follows the true shape.

First, the cell is divided into equal cubes, and the cubes inside of the material are kept. Such a body has steps like a
staircase. Then all nodes move together until the outer sides of the bricks lie as close as possible to the true
surface. A force that grows without limit keeps every brick in a healthy shape. Nodes that are close to a sharp line
between two struts are pulled onto this line. The share of solid is the one of the design.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import ndimage, sparse

from metareferee.core.design import Design, Region, Struts, Surface
from metareferee.errors import DesignError, UnsupportedError
from metareferee.geometry.equations import Equation
from metareferee.geometry.raster import _surface_distance, grid_shape, region_distance, strut_distance, to_grid

CORNERS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
"""The corners of a brick, in the order that solids.c expects."""
BESIDE = np.array([[1, 3, 4], [2, 0, 5], [3, 1, 6], [0, 2, 7], [7, 5, 0], [4, 6, 1], [5, 7, 2], [6, 4, 3]])
"""The three neighbours of each corner."""
FACES = {(0, -1): (0, 4, 7, 3), (0, 1): (1, 2, 6, 5), (1, -1): (0, 1, 5, 4), (1, 1): (3, 7, 6, 2),
         (2, -1): (0, 3, 2, 1), (2, 1): (4, 5, 6, 7)}  # fmt: skip
"""The six sides of a brick, seen from outside."""
FLATTEST = 0.2
"""Every corner of a brick keeps more than this share of the volume that it has in a cube."""
NARROWEST = 0.1
"""The same for a corner of the empty space. Otherwise, a notch between two struts could close like a mouth."""
FARTHEST = 0.2
"""How far a node may move in one round of the fit, as a share of the edge of a cube."""
CREASE = 0.8
"""A node belongs to a line where two struts meet if it is closer than this, as a share of the edge of a cube."""

Look = Callable[[np.ndarray, float], tuple[np.ndarray, np.ndarray]]
"""Distance of some points to the true surface, moved outwards by a second number, and the direction away from it."""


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
    if isinstance(s, Region):
        return region_distance(s.equation, design.cell_mm, shape)
    solid = to_grid(design, shape).solid
    wide = [(k, k) for k in shape]
    wrapped = np.pad(solid, wide, mode="wrap")
    away = ndimage.distance_transform_edt(~wrapped) - ndimage.distance_transform_edt(wrapped)
    inner = tuple(slice(k, 2 * k) for k in shape)
    return np.asarray((away - 0.5 * np.sign(away))[inner] * h)


def solid_share(design: Design, n: int = 96) -> float:
    """Share of the cell that is solid. Cubes on the surface count in part, so a few parts in a thousand are missing."""
    shape = grid_shape(design.cell_mm, n)
    edge = float((np.linalg.norm(design.cell_mm, axis=1) / shape).max())
    return float(np.clip(0.5 - depth(design, shape) / edge, 0, 1).mean())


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
    if isinstance(design.shape, (Struts, Surface, Region)):
        wanted = solid_share(design, max(96, 2 * n))
        level = float(np.quantile(field, wanted))
        # in a symmetric lattice, many cubes have the same distance. Take all or none of them, whichever is closer
        tie = 1e-6 * float(edge.min())
        solid, more = field < level - tie, field <= level + tie
        if not solid.any() or more.mean() / wanted < wanted / solid.mean():
            solid = more
    else:
        solid = field < 0
        wanted = float(solid.mean())
    if not solid.any():
        raise DesignError("At this size, no brick lies inside the material.", source=design.name)
    ends = np.asarray(cut, bool)
    block = _cubes(np.tile(solid, cells), ends)
    x = block.grid * edge
    if smooth:  # all cells get the same shape
        one = _cubes(solid, np.zeros(3, bool))
        distance = (
            _Struts(design.shape, design.cell_mm) if isinstance(design.shape, Struts)
            else _Wall(design.shape, design.cell_mm) if isinstance(design.shape, (Surface, Region))
            else _Field(field, edge)
        )  # fmt: skip
        moved = np.zeros((*shape, 3))
        moved[tuple(one.grid.T)] = _fit(one, edge, distance, wanted, ~(ends & (one.grid == 0)))
        x = x + moved[tuple((block.grid % shape).T)]
    three = np.array([[0, 1, 2], [0, 2, 3]])
    skin, skin_shift = block.sides[:, three].reshape(-1, 3), block.side_shift[:, three].reshape(-1, 3, 3)
    return BrickMesh(x, block.bricks, block.shift, block.count * edge, block.ending, skin, skin_shift)


@dataclass(frozen=True)
class _Cubes:
    """A body of cubes. grid: whole numbers for the place of each node. sides: the free sides, four nodes each.

    notch: corners of the empty space, given by one node and its three neighbours.
    """

    count: np.ndarray
    grid: np.ndarray
    bricks: np.ndarray
    shift: np.ndarray
    ending: np.ndarray
    sides: np.ndarray
    side_shift: np.ndarray
    notch: np.ndarray
    notch_shift: np.ndarray


def _cubes(whole: np.ndarray, ends: np.ndarray) -> _Cubes:
    count = np.array(whole.shape)
    place = np.argwhere(whole)
    at = place[:, None] + CORNERS
    shift = np.where(ends, 0, at // count)
    at = at - shift * count
    code = np.ravel_multi_index(tuple(np.moveaxis(at, -1, 0)), tuple(count + 1))
    used, bricks = np.unique(code, return_inverse=True)
    bricks = bricks.reshape(-1, 8)
    grid = np.stack(np.unravel_index(used, tuple(count + 1)), 1)
    ending = np.where(ends, np.where(grid == 0, -1, np.where(grid == count, 1, 0)), 0)
    sides, moved = [], []
    for (axis, way), local in FACES.items():
        other = place.copy()
        other[:, axis] += way
        outside = ends[axis] & ((other[:, axis] < 0) | (other[:, axis] == count[axis]))
        free = ~whole[tuple((other % count).T)] & ~outside
        sides.append(bricks[free][:, local])
        moved.append(shift[free][:, local])
    # an empty cube can close like a mouth, so its corners are watched as well
    empty = np.argwhere(~whole & _touched(whole))
    at = empty[:, None] + CORNERS
    away = np.where(ends, 0, at // count)
    code = np.ravel_multi_index(tuple(np.moveaxis(at - away * count, -1, 0)), tuple(count + 1))
    node = np.minimum(np.searchsorted(used, code), len(used) - 1)
    known = used[node] == code
    cube, k = np.nonzero(known & known[:, BESIDE].all(2))
    four = np.column_stack([k, BESIDE[k]])
    notch, notch_shift = node[cube[:, None], four], away[cube[:, None], four]
    return _Cubes(count, grid, bricks, shift, ending, np.concatenate(sides), np.concatenate(moved), notch, notch_shift)


def _touched(whole: np.ndarray) -> np.ndarray:
    """All cubes that share at least a corner with the body, also across the border."""
    out = whole
    for axis in range(3):
        out = out | np.roll(out, 1, axis) | np.roll(out, -1, axis)
    return np.asarray(out)


def _fit(
    b: _Cubes, edge: np.ndarray, distance: _Struts | _Wall | _Field, wanted: float, free: np.ndarray,
    *, stiff: float = 100.0, even: float = 0.1, hold: float = 0.02, rounds: int = 80,
) -> np.ndarray:  # fmt: skip
    """How the nodes of a body of cubes move until its sides lie on the true surface. Lengths are counted in cubes.

    stiff: weight of the distance to the surface, compared with the shape of the bricks. even: weight of their size.
    hold: weight of a force that keeps the corners open.
    """
    if not len(b.sides):
        return np.zeros((len(b.grid), 3))  # a full block
    mean, cells = float(edge.mean()), float(b.count.prod())
    # the three edges at each corner of each brick, as a sparse table that is multiplied with the places of all nodes
    ahead = b.bricks[:, BESIDE].transpose(2, 0, 1).ravel()
    edges = _table(ahead, len(b.grid)) - _table(np.tile(b.bricks.ravel(), 3), len(b.grid))
    step = ((b.shift[:, BESIDE] - b.shift[:, :, None]) * b.count).transpose(2, 0, 1, 3).reshape(-1, 3)
    # each side of a brick is compared with the surface at four points
    u, v = (np.array(k) / np.sqrt(3) for k in ([-1, 1, 1, -1], [-1, -1, 1, 1]))
    share = np.stack([(1 - u) * (1 - v), (1 + u) * (1 - v), (1 + u) * (1 + v), (1 - u) * (1 + v)], 1) / 4
    points = _table(np.repeat(b.sides, 4, axis=0), len(b.grid), np.tile(share, (len(b.sides), 1)))
    beyond = (share @ (b.side_shift * b.count)).reshape(-1, 3)
    back, home = edges.T.tocsr(), points.T.tocsr()
    three = b.notch[:, 1:].T.ravel()
    mouths = _table(three, len(b.grid)) - _table(np.tile(b.notch[:, 0], 3), len(b.grid))
    wide = ((b.notch_shift[:, 1:] - b.notch_shift[:, :1]) * b.count).transpose(1, 0, 2).reshape(-1, 3)
    shut = mouths.T.tocsr()

    y = b.grid.astype(float)
    look, line, crease = distance.near((points @ y + beyond) * edge), np.zeros(0, int), None
    power, level = 2 * (1 - FLATTEST) / 3, 0.0

    def energy(y: np.ndarray) -> tuple[float, np.ndarray]:
        side = (edges @ y + step).reshape(3, -1, 3)
        cof = np.stack([_cross(side[1], side[2]), _cross(side[2], side[0]), _cross(side[0], side[1])])
        room = np.einsum("ij,ij->i", side[0], cof[0])
        if room.min() <= FLATTEST:
            return np.inf, y
        close = (1 - FLATTEST) / (room - FLATTEST)  # it grows without limit while a corner becomes flat
        narrow = close**power / 3
        shape = np.einsum("kij,kij->i", side, side) * narrow
        value = float((shape - 1 + even / 2 * (room - 1) ** 2 + hold * (close - 1) ** 2).sum()) / 8
        pull = even * (room - 1) - close / (1 - FLATTEST) * (power * shape + 2 * hold * (close - 1) * close)
        total = back @ ((2 * narrow[:, None] * side + pull[:, None] * cof).reshape(-1, 3) / 8)
        side = (mouths @ y + wide).reshape(3, -1, 3)
        cof = np.stack([_cross(side[1], side[2]), _cross(side[2], side[0]), _cross(side[0], side[1])])
        room = np.einsum("ij,ij->i", side[0], cof[0])
        if len(room):
            if room.min() <= NARROWEST:
                return np.inf, y
            close = np.maximum((1 - NARROWEST) / (room - NARROWEST), 1)
            value += hold / 8 * float(((close - 1) ** 2).sum())
            pull = -hold / 4 / (1 - NARROWEST) * (close - 1) * close**2
            total += shut @ (pull[:, None] * cof).reshape(-1, 3)
        away, slope = look((points @ y + beyond) * edge, level * mean)
        value += stiff / 8 * float(away @ away) / mean**2
        total += home @ (stiff / 4 / mean**2 * away[:, None] * slope * edge)
        if crease is not None:
            away, slope = crease(y[line] * edge, level * mean)
            value += stiff / 2 * float(away @ away) / mean**2
            total[line] += stiff / mean**2 * away[:, None] * slope * edge
        return value, total * free

    past: list[_Step] = []
    y = _downhill(energy, y, rounds, past)
    if isinstance(distance, _Struts):
        surface = np.unique(b.sides)
        close, crease = distance.creases(y[surface] * edge, CREASE * mean)
        line = surface[close]
        past.clear()
        y = _downhill(energy, y, rounds, past)
    # the outer sides are flat, so the surface is moved a little until the share of solid is right
    for _ in range(8):
        off = float(determinants(y[b.bricks] + b.shift * b.count).sum()) - wanted * cells
        if abs(off) < 1e-3 * wanted * cells:
            break
        level -= off / len(b.sides)
        y = _downhill(energy, y, rounds // 2, past)
    return (y - b.grid) * edge


def _table(node: np.ndarray, nodes: int, value: np.ndarray | None = None) -> sparse.csr_matrix:
    """One row for each result. It adds up some nodes with the given weights."""
    node = node.reshape(len(node), node.size // len(node) if len(node) else 1)  # a flat plate has no corners at all
    weight = np.ones(node.shape) if value is None else value
    begin = np.arange(len(node) + 1) * node.shape[1]
    return sparse.csr_matrix((weight.ravel(), node.ravel(), begin), (len(node), nodes))


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x, y, z = a.T
    u, v, w = b.T
    return np.stack([y * w - z * v, z * u - x * w, x * v - y * u], 1)


_Step = tuple[np.ndarray, np.ndarray, float]


def _downhill(
    energy: Callable[[np.ndarray], tuple[float, np.ndarray]], y: np.ndarray, rounds: int, past: list[_Step]
) -> np.ndarray:
    """Search for the lowest energy. The last steps tell how the slope changes, so that good steps become long.

    past: the last steps. They are changed here and also help in the next search.
    """
    (value, slope), last, idle = energy(y), 1.0, 0
    for _ in range(rounds):
        way, shares = -slope, []
        for s, t, r in reversed(past):
            shares.append(r * float((s * way).sum()))
            way = way - shares[-1] * t
        if past:
            s, t, r = past[-1]
            way = way / (r * float((t * t).sum()))
        for (s, t, r), a in zip(past, reversed(shares)):
            way = way + (a - r * float((t * way).sum())) * s
        down = float((way * slope).sum())
        if down >= 0:
            past.clear()
            way, down = -slope, -float((slope**2).sum())
        length = min(1.0, 2 * last, FARTHEST / max(float(np.abs(way).max()), 1e-12))
        while True:
            new = y + length * way
            found, there = energy(new)
            if found <= value + 1e-4 * length * down:
                break
            length /= 2
            if length < 1e-9:
                return y
        s, t = new - y, there - slope
        if float((s * t).sum()) > 1e-10 * float((t * t).sum()):
            past.append((s, t, 1 / float((s * t).sum())))
            del past[:-12]
        idle = idle + 1 if value - found < 1e-7 * value else 0
        last, y, value, slope = length, new, found, there
        if idle == 3:
            break
    return y


class _Struts:
    """Distance to the round surface of all struts together, exact and at any point."""

    def __init__(self, s: Struts, cell_mm: np.ndarray) -> None:
        self.cell = np.diag(cell_mm)
        first = s.nodes_fraction[s.start]
        way = s.nodes_fraction[s.end] + s.shift - first
        margin = 2 * float(s.radius_mm.max()) / self.cell + 0.1
        low, high = np.minimum(0, way), np.maximum(0, way)
        a, w, r = [], [], []
        for step in np.ndindex(7, 7, 7):
            begin = first + np.array(step) - 3
            near = ((begin + high > -margin) & (begin + low < 1 + margin)).all(1)
            a.append(begin[near])
            w.append(way[near])
            r.append(s.radius_mm[near])
        self.start, self.way = np.concatenate(a) * self.cell, np.concatenate(w) * self.cell
        self.radius = np.concatenate(r)

    def _away(self, p: np.ndarray, which: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Distance to several struts for each point, and the direction away from them."""
        start, way, radius = self.start[None], self.way[None], self.radius[None]
        if which is not None:
            start, way, radius = self.start[which], self.way[which], self.radius[which]
        off = p[:, None] - start
        along = np.einsum("...i,...i->...", off, np.broadcast_to(way, off.shape))
        off -= np.clip(along / np.einsum("...i,...i->...", way, way), 0, 1)[..., None] * way
        length = np.sqrt(np.einsum("...i,...i->...", off, off))
        return length - radius, off / np.maximum(length, 1e-12)[..., None]

    def near(self, points: np.ndarray, count: int = 5) -> Look:
        """A function for these points, which may then move by about one cube."""
        origin = np.floor(points / self.cell) * self.cell
        which = np.concatenate([
            np.argsort(self._away(p)[0], axis=1, kind="stable")[:, :count] for p in _portions(points - origin)
        ])  # fmt: skip
        rows = np.arange(len(points))

        def look(p: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
            away, slope = self._away(p - origin, which)
            k = np.argmin(away, axis=1)
            return away[rows, k] - level, slope[rows, k]

        return look

    def creases(self, points: np.ndarray, reach: float) -> tuple[np.ndarray, Look | None]:
        """Points that are close to a line where the surfaces of two or three struts meet, and the distance to it."""
        origin = np.floor(points / self.cell) * self.cell
        found = [self._meeting(p, reach) for p in _portions(points - origin)]
        which, use = (np.concatenate([f[k] for f in found]) for k in range(2))
        close = use.sum(1) > 1
        if not close.any():
            return close, None
        origin, which, use = origin[close], which[close], use[close]

        def look(p: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
            away, slope = self._away(p - origin, which)
            away = (away - level) * use
            whole = np.sqrt((away**2).sum(1))
            return whole, (away[..., None] * slope).sum(1) / np.maximum(whole, 1e-12)[:, None]

        return close, look

    def _meeting(self, p: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray]:
        away, slope = self._away(p)
        which = np.argsort(np.abs(away), axis=1, kind="stable")[:, :4]
        rows = np.arange(len(p))[:, None]
        away, slope = away[rows, which], slope[rows, which]
        use = np.zeros(which.shape, bool)
        use[:, 0] = True
        for j in range(1, which.shape[1]):  # another strut counts if its surface has another direction there
            alike = np.abs((slope[:, :j] * slope[:, j : j + 1]).sum(-1)) > 0.97
            use[:, j] = (np.abs(away[:, j]) < reach) & ~(alike & use[:, :j]).any(1)
        return which, use


class _Wall:
    """Distance to a wall along a surface that is given by an equation, or to a region that it encloses."""

    def __init__(self, s: Surface | Region, cell_mm: np.ndarray) -> None:
        self.equation, self.cell = Equation.parse(s.equation), np.diag(cell_mm)
        self.half = 0.5 * s.wall_mm if isinstance(s, Surface) else None

    def near(self, points: np.ndarray) -> Look:
        return self._look

    def _look(self, p: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
        angle = list((2 * np.pi * p / self.cell).T)
        value = np.broadcast_to(self.equation.value(*angle), len(p))
        slope = np.stack(np.broadcast_arrays(*self.equation.gradient(*angle), value)[:3], -1) * 2 * np.pi / self.cell
        size = np.maximum(np.sqrt((slope**2).sum(-1)), 1e-12)
        if self.half is None:
            return -value / size - level, -slope / size[:, None]
        return np.abs(value) / size - self.half - level, np.sign(value)[:, None] * slope / size[:, None]


class _Field:
    """Distance between the points of a grid, for all other designs."""

    def __init__(self, field: np.ndarray, edge: np.ndarray) -> None:
        self.field, self.edge = field, edge

    def near(self, points: np.ndarray) -> Look:
        return self._look

    def _look(self, p: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
        def value(x: np.ndarray) -> np.ndarray:
            at = (x / self.edge - 0.5).T
            return np.asarray(ndimage.map_coordinates(self.field, at, order=1, mode="grid-wrap"))

        slope = np.stack([value(p + s) - value(p - s) for s in 0.75 * np.diag(self.edge)], 1) / (1.5 * self.edge)
        return value(p) - level, slope


def _portions(points: np.ndarray, size: int = 4000) -> list[np.ndarray]:
    return [points[i : i + size] for i in range(0, len(points), size)]
