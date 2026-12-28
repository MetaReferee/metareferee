"""Meshes of four-sided elements for flat cells that repeat.

Two kinds are available. The pixel mesh keeps the steps of a pixel picture and serves for comparisons with
published pixel models. The fitted mesh follows the smooth outline of a design and is the standard.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from metareferee.core.design import Design, Grid, Struts
from metareferee.errors import DesignError, UnsupportedError
from metareferee.geometry.grids import grid_pieces, holes

Level = Callable[[np.ndarray, np.ndarray], np.ndarray]
"""A function of x and y in millimetres that is above zero inside the solid."""


@dataclass(frozen=True)
class QuadMesh:
    """Nodes are stored once. A corner of an element may lie in a neighbouring cell, which `shift` tells.

    Without plates the cell repeats in both directions. With plates it repeats sideways only, and the nodes
    in `bottom` and `top` are held by two rigid plates at y = 0 and at y = height.
    """

    nodes: np.ndarray
    quads: np.ndarray
    shift: np.ndarray
    size: np.ndarray
    plates: bool = False

    @property
    def corners(self) -> np.ndarray:
        """Positions of the four corners of every element."""
        return np.asarray(self.nodes[self.quads] + self.shift * self.size)

    @property
    def bottom(self) -> np.ndarray:
        return self.plates & (self.nodes[:, 1] < 1e-9 * self.size[1])

    @property
    def top(self) -> np.ndarray:
        return self.plates & (self.nodes[:, 1] > (1 - 1e-9) * self.size[1])

    @property
    def areas(self) -> np.ndarray:
        x = self.corners
        d1, d2 = x[:, 2] - x[:, 0], x[:, 3] - x[:, 1]
        return np.asarray(0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]))

    @property
    def solid_share(self) -> float:
        return float(self.areas.sum() / self.size.prod())

    def corner_quality(self) -> np.ndarray:
        """Sine of each corner angle. A square has 1 everywhere, and an inverted corner is below zero."""
        x = self.corners
        a, b = np.roll(x, -1, 1) - x, np.roll(x, 1, 1) - x
        cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        return np.asarray(cross / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)))

    def moved(self, move: np.ndarray) -> tuple[QuadMesh, float]:
        """The mesh after its nodes have moved, and how much of the movement was possible (1 means all of it).

        If an element would turn inside out, because its corners go different ways, all nodes move only half as far, or
        a quarter, and so on, until every corner keeps at least a tenth of its former quality.
        """
        before, share = self.corner_quality(), 1.0
        while True:
            mesh = QuadMesh(self.nodes + share * move, self.quads, self.shift, self.size, self.plates)
            after = mesh.corner_quality()
            if (after.min() > 0 and share == 1) or (after > 0.1 * before).all() or share < 1e-3:
                return mesh, share
            share /= 2

    def edges(self) -> tuple[np.ndarray, np.ndarray]:
        """Free edges as pairs of nodes with their shifts. The solid lies to the left when walking along an edge.

        Edges that lie on a plate are left out.
        """
        free = self._free_sides()
        a, b = self.quads.ravel(), np.roll(self.quads, -1, 1).ravel()
        sa, sb = self.shift.reshape(-1, 2), np.roll(self.shift, -1, 1).reshape(-1, 2)
        return np.stack([a[free], b[free]], 1), np.stack([sa[free], sb[free]], 1)

    def _free_sides(self) -> np.ndarray:
        """Numbers (4 x element + side) of the sides that belong to one element only."""
        a, b = self.quads.ravel(), np.roll(self.quads, -1, 1).ravel()
        step = np.roll(self.shift, -1, 1).reshape(-1, 2) - self.shift.reshape(-1, 2)
        swap = (a > b) | ((a == b) & ((step[:, 0] < 0) | ((step[:, 0] == 0) & (step[:, 1] < 0))))
        key = np.stack([np.where(swap, b, a), np.where(swap, a, b), *(np.where(swap[:, None], -step, step).T)], 1)
        _, inverse, uses = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        if uses.max() > 2:
            raise DesignError("An edge belongs to more than two elements.", source="mesh")
        free = uses[inverse.ravel()] == 1
        if self.plates:
            free &= ~(self.bottom[a] & self.bottom[b]) & ~(self.top[a] & self.top[b])
        return np.asarray(np.nonzero(free)[0])

    def edge_neighbours(self) -> np.ndarray:
        """For every free edge, the edge before it and the edge after it along the outline (-1 at a plate).

        Where two parts touch only in one node, the outline turns within the same element.
        """
        side = self._free_sides()
        number = {int(s): k for k, s in enumerate(side)}
        out = np.full((len(side), 2), -1)
        nodes = self.edges()[0]
        starts: dict[int, list[int]] = {}
        for k, a in enumerate(nodes[:, 0].tolist()):
            starts.setdefault(a, []).append(k)
        after = np.full(len(side), -1)
        for k, s in enumerate(side.tolist()):  # the next side of the same element, if it is free as well
            after[k] = number.get(4 * (s // 4) + (s % 4 + 1) % 4, -1)
        taken = set(after[after >= 0].tolist())
        for k, b in enumerate(nodes[:, 1].tolist()):
            if after[k] < 0:
                rest = [j for j in starts.get(b, []) if j not in taken]
                if rest:
                    after[k] = rest[0]
                    taken.add(rest[0])
        out[:, 1] = after
        out[after[after >= 0], 0] = np.nonzero(after >= 0)[0]
        return out

    def tiled(self, columns: int, rows: int) -> QuadMesh:
        """Several copies of the cell side by side, joined to one larger cell."""
        if self.plates and rows > 1:
            raise UnsupportedError("Cells between two plates cannot be stacked.")
        counts, n = np.array([columns, rows]), len(self.nodes)
        nodes, quads, shift = [], [], []
        for i in range(columns):
            for j in range(rows):
                here = np.array([i, j])
                nodes.append(self.nodes + here * self.size)
                there = here + self.shift  # the copy in which each corner lies
                wrapped = there % counts
                quads.append(self.quads + n * (wrapped[..., 0] * rows + wrapped[..., 1]))
                shift.append((there - wrapped) // counts)
        return QuadMesh(
            np.concatenate(nodes), np.concatenate(quads), np.concatenate(shift), self.size * counts, self.plates
        )

    def flawed(self, amplitude_mm: float, seed: int, waves: int = 3) -> QuadMesh:
        """The same mesh with a small, smooth and random shape error. The largest shift equals the amplitude.

        A perfectly symmetric model can miss buckling, because nothing tells it to which side it should fall.
        """
        return QuadMesh(
            self.nodes + amplitude_mm * self.waviness(seed, waves), self.quads, self.shift, self.size, self.plates
        )

    def waviness(self, seed: int, waves: int = 3) -> np.ndarray:
        """Shift of every node in a smooth random wave, which is the same for every mesh. The largest one is 1."""
        rng = np.random.default_rng(seed)
        k = np.stack(np.meshgrid(np.arange(-waves, waves + 1), np.arange(-waves, waves + 1), indexing="ij"), -1)
        k = k.reshape(-1, 2)
        k = k[(k != 0).any(1)]
        phase = 2 * np.pi * (self.nodes / self.size @ k.T)[..., None] + rng.uniform(0, 2 * np.pi, (len(k), 2))
        move = (rng.normal(size=(len(k), 2)) * np.cos(phase)).sum(1)
        if self.plates:  # nothing moves at the plates
            move *= np.sin(np.pi * self.nodes[:, 1] / self.size[1])[:, None]
        largest: float = np.linalg.norm(move, axis=1).max()
        return np.asarray(move / largest)

    def _parts(self) -> tuple[int, np.ndarray]:
        a, b = self.quads.ravel(), np.roll(self.quads, -1, 1).ravel()
        n = len(self.nodes)
        count, part = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (n, n)), directed=False)
        return int(count), part

    def pieces(self) -> int:
        """Number of separate parts, counted without the plates."""
        return self._parts()[0]

    def loose(self) -> int:
        """Number of parts that nothing holds: neither a plate nor, in an endless sheet, the first part."""
        count, part = self._parts()
        return count - len(np.unique(part[self.bottom | self.top])) if self.plates else count - 1


def elements_around(mesh: QuadMesh, count: np.ndarray) -> np.ndarray:
    """The number of elements that lie around each of count[0] x count[1] evenly spread points of the cell."""
    x, step = mesh.corners, mesh.size / count
    hits = np.zeros(tuple(count), np.int32)
    # the points lie a little off the regular places, so that none of them sits exactly on an edge
    first = np.ceil(x.min(1) / step - 0.4142).astype(int)
    reach = np.floor(x.max(1) / step - 0.4142).astype(int) - first + 1
    order = np.argsort(reach.max(1))  # elements of similar size are treated together
    for group in np.array_split(order, max(1, len(order) // 2000)):
        i, j = np.meshgrid(*(np.arange(max(1, r)) for r in reach[group].max(0)), indexing="ij")
        at = first[group][:, None] + np.stack([i.ravel(), j.ravel()], 1)
        p, inside = (at + 0.4142) * step, np.ones(at.shape[:2], bool)
        for k in range(4):  # inside means to the left of all four sides
            side, away = (x[group, (k + 1) % 4] - x[group, k])[:, None], p - x[group, k][:, None]
            inside &= side[..., 0] * away[..., 1] > side[..., 1] * away[..., 0]
        found = at[inside]
        np.add.at(hits, (found[:, 0] % count[0], found[:, 1] % count[1]), 1)
    return hits


def overlap_share(mesh: QuadMesh) -> float:
    """Share of the solid that lies on top of other solid, in the cell or in one of its neighbours.

    Walls can touch, but they can never pass through each other. The cell is covered with points, about eight along
    each side of an element, and the elements around every point are counted. The answer is exactly zero when
    nothing overlaps.

    Where two walls press hard against each other, a few single points can lie in both, although no wall has passed
    through the other one. So a spot only counts if a coin with a width of half an element fits into it somewhere. The
    owner of the project approved this rule on 27 December 2026.
    """
    hits = elements_around(mesh, np.maximum(np.round(8 * mesh.size / np.sqrt(np.median(mesh.areas))), 1).astype(int))
    coin = np.hypot(*np.mgrid[-2:3, -2:3]) < 2.3
    twice = np.pad(hits > 1, [(n // 2, n // 2) for n in hits.shape], mode="wrap")
    counts = ndimage.binary_propagation(ndimage.binary_erosion(twice, coin), mask=twice)
    counts = counts[tuple(slice(n // 2, n // 2 + n) for n in hits.shape)]
    return float(((hits - 1) * counts).sum() / max(hits.sum(), 1))


def differences(mesh: QuadMesh, solid: np.ndarray) -> tuple[int, int]:
    """How the mesh of a cell differs from its picture: the number of walls with a gap, and of gaps that were closed.

    A wall has holes on both of its sides. If one hole of the mesh lies over two holes of the picture, the wall between
    them has a gap. If one hole of the picture lies under two holes of the mesh, a narrow gap was filled with solid.
    """
    around = (True, not mesh.plates)
    empty = elements_around(mesh, np.array(solid.shape)) == 0
    copies = (2, 1) if mesh.plates else (2, 2)  # two copies side by side show whether a hole opens towards its own copy
    empty, solid = np.tile(empty, copies), np.tile(solid, copies)
    # the picture is read strictly in both ways: where squares touch at a corner only, nobody can say what is right
    loose, tight = holes(solid, around), grid_pieces(~solid, around)[0]
    return _merged(grid_pieces(empty, around)[0], loose), _merged(tight, holes(~empty, around))


def _merged(ours: np.ndarray, theirs: np.ndarray) -> int:
    """How many holes of the second numbering lie in a hole of the first one together with another hole."""
    both = (ours >= 0) & (theirs >= 0)
    if not both.any():
        return 0
    pairs, points = np.unique(np.column_stack([ours[both], theirs[both]]), axis=0, return_counts=True)
    whole = np.bincount(theirs[theirs >= 0])
    pairs = pairs[points > 0.2 * whole[pairs[:, 1]]]  # the edge of a hole may touch a tiny part of the next one
    return int(np.maximum(np.bincount(pairs[:, 0]) - 1, 0).sum()) if len(pairs) else 0


def pixel_mesh(solid: np.ndarray, size: np.ndarray, *, refine: int = 1, plates: bool = False) -> QuadMesh:
    """One square element per pixel, or refine x refine elements."""
    s = np.kron(solid, np.ones((refine, refine), bool)).astype(bool)
    n = np.array(s.shape)
    cells = np.argwhere(s)
    corner = cells[:, None, :] + np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    shift = np.zeros_like(corner)
    shift[..., 0] = corner[..., 0] // n[0]
    if not plates:
        shift[..., 1] = corner[..., 1] // n[1]
    corner = corner - shift * n
    number = corner[..., 0] * (n[1] + 1) + corner[..., 1]
    used, quads = np.unique(number.ravel(), return_inverse=True)
    nodes = np.stack([used // (n[1] + 1), used % (n[1] + 1)], 1) / n * np.asarray(size, float)
    return QuadMesh(nodes, quads.reshape(-1, 4), shift, np.asarray(size, float), plates)


# ---- the outline of a design --------------------------------------------


def outline(design: Design, smooth: float = 0.7, corner_mm: float = 0.0) -> Level:
    """A function that is above zero inside a flat design and changes sign on its outline.

    smooth:    the steps of a pixel design are rounded with a soft filter whose width is this many pixels.
    corner_mm: radius of the roundings where the walls of a strut design meet. Printed joints are never sharp, and
               perfectly sharp corners would need an endlessly fine mesh.
    """
    if design.dim != 2 or not np.allclose(design.cell_mm, np.diag(np.diag(design.cell_mm))):
        raise UnsupportedError("Crushing needs a flat design in a cell with right angles.", source=design.name)
    size = np.diag(design.cell_mm)
    shape = design.shape
    if isinstance(shape, Grid):
        pixels = shape.solid
        if min(pixels.shape) < 64:  # finer pixels make the filter and the interpolation more exact
            k = -(-64 // min(pixels.shape))
            pixels, smooth = np.kron(pixels, np.ones((k, k), bool)), smooth * k
        soft = ndimage.gaussian_filter(pixels.astype(float), smooth, mode="wrap") - 0.5
        n = np.array(soft.shape)

        def from_pixels(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            at = np.stack([np.ravel(x) / size[0] * n[0] - 0.5, np.ravel(y) / size[1] * n[1] - 0.5])
            return np.asarray(ndimage.map_coordinates(soft, at, order=1, mode="grid-wrap")).reshape(np.shape(x))

        return from_pixels
    if isinstance(shape, Struts):
        start = shape.nodes_fraction[shape.start] @ design.cell_mm
        vector, radius = shape.vectors_mm(design.cell_mm), shape.radius_mm
        reach = 1 + int(np.abs(shape.shift).max(initial=0))
        steps = np.stack(np.meshgrid(*[np.arange(-reach, reach + 1)] * 2, indexing="ij"), -1).reshape(-1, 2) * size

        # copies of the struts that come near the cell
        begin = (start[:, None] + steps).reshape(-1, 2)
        run, thick = np.repeat(vector, len(steps), 0), np.repeat(radius, len(steps))
        low, high = np.minimum(begin, begin + run), np.maximum(begin, begin + run)
        near = ((low < 1.5 * size) & (high > -0.5 * size)).all(1)

        def from_struts(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            p = np.stack([np.mod(np.ravel(x), size[0]), np.mod(np.ravel(y), size[1])], 1)
            best = np.full(len(p), -np.inf)
            for s, v, r in zip(begin[near], run[near], thick[near]):
                d = p - s
                t = np.clip(d @ v / (v @ v), 0, 1)
                best = np.maximum(best, r - np.sqrt(((d - t[:, None] * v) ** 2).sum(1)))
            return best.reshape(np.shape(x))

        return _rounded(from_struts, size, corner_mm) if corner_mm > 0 else from_struts
    raise UnsupportedError("Crushing in 2D needs a pixel design or a strut design.", source=design.name)


def _rounded(distance: Level, size: np.ndarray, radius: float) -> Level:
    """Fill every inner corner with a rounding: a disc of this radius can then touch the outline everywhere.

    distance: outside of the solid, this function must return minus the distance to the solid.
    """
    n = np.ceil(size / (radius / 10)).astype(int)
    h = size / n
    at = np.stack(np.meshgrid(*[np.arange(k) * step for k, step in zip(n, h)], indexing="ij"), -1)
    free = distance(at[..., 0], at[..., 1]) <= -radius  # places where the middle of the disc may lie
    pad = np.minimum(np.ceil(3 * radius / h).astype(int) + 2, n)
    wide = np.pad(free, [(p, p) for p in pad], mode="wrap")
    away = np.asarray(ndimage.distance_transform_edt(~wide, sampling=h))[pad[0] : pad[0] + n[0], pad[1] : pad[1] + n[1]]
    filled = away - radius - h.max()  # one grid step less, so that straight walls keep their exact thickness

    def rounded(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        where = np.stack([np.ravel(x) / h[0], np.ravel(y) / h[1]])
        corner = ndimage.map_coordinates(filled, where, order=1, mode="grid-wrap").reshape(np.shape(x))
        return np.asarray(np.maximum(distance(x, y), corner))

    return rounded


# ---- the fitted mesh ----------------------------------------------------


def fitted_mesh(
    level: Level, size: np.ndarray, element_mm: float, *, plates: bool = False, snap: float = 0.3
) -> QuadMesh:
    """Follow the outline with four-sided elements of roughly the given size.

    A square grid with twice the element size is laid over the cell. Grid points close to the outline are moved
    onto it, the outline cuts the remaining squares into polygons, and each polygon with k corners is divided
    into k four-sided elements. All corners stay well away from 0 and 180 degrees this way.
    """
    size = np.asarray(size, float)
    n = np.maximum(2, np.rint(size / (2 * element_mm))).astype(int)
    h = size / n
    rows = n[1] + 1 if plates else n[1]
    at = np.stack(np.meshgrid(np.arange(n[0]) * h[0], np.arange(rows) * h[1], indexing="ij"), -1).astype(float)
    value = level(at[..., 0], at[..., 1])
    inside = value > 0

    # where the outline crosses the grid lines: position along each line between two neighbouring grid points
    cut = np.full((n[0], rows, 2), np.nan)
    for axis in range(2):
        other = np.roll(inside, -1, axis)
        crosses = inside != other
        if axis == 1 and plates:
            crosses[:, -1] = False
        i, j = np.nonzero(crosses)
        low, high = np.zeros(len(i)), np.ones(len(i))
        sign = np.where(inside[i, j], 1.0, -1.0)
        for _ in range(30):
            middle = 0.5 * (low + high)
            p = at[i, j].copy()
            p[:, axis] += middle * h[axis]
            same = level(p[:, 0], p[:, 1]) * sign > 0
            low, high = np.where(same, middle, low), np.where(same, high, middle)
        cut[i, j, axis] = 0.5 * (low + high)

    # move grid points that are close to the outline onto it
    state = np.where(inside, 1, -1)
    moved = at.copy()
    nearest = np.full(state.shape, np.inf)
    for axis in range(2):
        for back in (False, True):
            t = np.roll(cut[..., axis], 1, axis) if back else cut[..., axis]
            distance = 1 - t if back else t
            if plates and axis == 1:
                distance = distance.copy()
                distance[:, [0, -1]] = np.nan  # points on a plate stay on it
            closer = (distance < snap) & (distance < nearest)
            nearest[closer] = distance[closer]
            moved[closer] = at[closer]
            moved[closer, axis] += (-distance[closer] if back else distance[closer]) * h[axis]
    state[np.isfinite(nearest)] = 0
    for axis in range(2):  # a line with an end on the outline has no crossing any more
        cut[..., axis][(state == 0) | (np.roll(state, -1, axis) == 0)] = np.nan

    builder = _Builder(moved, cut, state, h, n, plates, level)
    mesh = builder.build()
    if mesh.corner_quality().min() <= 0.05:
        raise DesignError("The mesh contains a bad element.", source="mesh", advice="Use a smaller element size.")
    return mesh


class _Builder:
    """Collects polygons and divides them into four-sided elements. A point is (number, shift x, shift y)."""

    def __init__(
        self,
        at: np.ndarray,
        cut: np.ndarray,
        state: np.ndarray,
        h: np.ndarray,
        n: np.ndarray,
        plates: bool,
        level: Level,
    ) -> None:
        self.at, self.cut, self.state, self.h, self.n, self.plates, self.level = at, cut, state, h, n, plates, level
        self.size = h * n
        self.place: list[np.ndarray] = []
        self.on_outline: list[bool] = []
        self.known: dict[tuple[int, ...], int] = {}

    def _new(self, position: np.ndarray, on_outline: bool) -> int:
        self.place.append(np.asarray(position, float))
        self.on_outline.append(on_outline)
        return len(self.place) - 1

    def _wrap(self, i: int, j: int) -> tuple[int, int, int, int]:
        sx, sy = i // self.n[0], 0 if self.plates else j // self.n[1]
        return i - sx * self.n[0], j - sy * self.n[1], sx, sy

    def grid_point(self, i: int, j: int) -> tuple[int, int, int]:
        i, j, sx, sy = self._wrap(i, j)
        key = (0, i, j)
        if key not in self.known:
            self.known[key] = self._new(self.at[i, j], self.state[i, j] == 0)
        return self.known[key], sx, sy

    def crossing(self, i: int, j: int, axis: int) -> tuple[int, int, int]:
        i, j, sx, sy = self._wrap(i, j)
        key = (1 + axis, i, j)
        if key not in self.known:
            position = np.array([i, j]) * self.h
            position[axis] += self.cut[i, j, axis] * self.h[axis]
            self.known[key] = self._new(position, True)
        return self.known[key], sx, sy

    def position(self, p: tuple[int, int, int]) -> np.ndarray:
        return self.place[p[0]] + np.array(p[1:]) * self.size

    def middle(self, p: tuple[int, int, int], q: tuple[int, int, int]) -> tuple[int, int, int]:
        # the grid has at least two squares in each direction, so an edge never joins a node with its own copy
        first, last = (p, q) if p <= q else (q, p)
        key = (3, first[0], last[0], last[1] - first[1], last[2] - first[2])
        if key not in self.known:
            home = np.array(first[1:]) * self.size
            self.known[key] = self._new(0.5 * (self.position(first) + self.position(last)) - home, False)
        return self.known[key], first[1], first[2]

    def polygons(self) -> list[list[tuple[int, int, int]]]:
        out = []
        for i in range(self.n[0]):
            for j in range(self.n[1]):
                corner = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                s = [int(self.state[self._wrap(*c)[:2]]) for c in corner]
                if max(s) <= 0 and (s != [0, 0, 0, 0] or not self._centre_inside(corner)):
                    continue
                lines = [(i, j, 0), (i + 1, j, 1), (i, j + 1, 0), (i, j, 1)]
                points: list[list[tuple[int, int, int]]] = [[]]
                for k in range(4):
                    if s[k] >= 0:
                        points[-1].append(self.grid_point(*corner[k]))
                    if s[k] * s[(k + 1) % 4] == -1:
                        points[-1].append(self.crossing(*lines[k]))
                        if s[k] == 1:
                            points.append([])
                parts = [p for p in points if p]
                if len(parts) > 1 and s[0] >= 0:
                    parts = [parts[-1] + parts[0], *parts[1:-1]] if parts[-1] is not parts[0] else parts
                opposite = s[0] == s[2] == -s[1] == -s[3]
                if opposite and not self._centre_inside(corner):
                    out += parts
                else:
                    out.append([p for part in points for p in part])
        return [p for p in out if len(p) >= 3]

    def _centre_inside(self, corner: list[tuple[int, int]]) -> bool:
        c = np.mean([self.position(self.grid_point(*k)) for k in corner], axis=0)
        return bool(self.level(np.array([c[0]]), np.array([c[1]]))[0] > 0)

    def _mostly_solid(self, polygons: list[list[tuple[int, int, int]]]) -> list[list[tuple[int, int, int]]]:
        """Leave out polygons that lie mostly outside of the solid.

        They appear in inner corners, where the outline turns within one square. Kept, they would fill the corner.
        """
        inner = np.array([[4, 1, 1], [1, 4, 1], [1, 1, 4], [2, 2, 2]]) / 6
        edge = [any(self.on_outline[p[0]] for p in polygon) for polygon in polygons]
        points, weights, owner = [], [], []
        for k in np.flatnonzero(edge):
            x = np.array([self.position(p) for p in polygons[k]])
            y, c = np.roll(x, -1, 0), x.mean(0)
            area = np.abs((x - c)[:, 0] * (y - c)[:, 1] - (x - c)[:, 1] * (y - c)[:, 0])
            points.append(np.einsum("st,ktd->ksd", inner, np.stack([x, y, np.broadcast_to(c, x.shape)], 1)))
            weights.append(np.repeat(area, len(inner)))
            owner.append(np.full(weights[-1].shape, k))
        if not points:
            return polygons
        at, w, o = np.concatenate([p.reshape(-1, 2) for p in points]), np.concatenate(weights), np.concatenate(owner)
        solid = np.bincount(o, w * (self.level(at[:, 0], at[:, 1]) > 0), len(polygons))
        full = np.bincount(o, w, len(polygons))
        return [p for k, p in enumerate(polygons) if not edge[k] or solid[k] >= 0.5 * full[k]]

    def build(self) -> QuadMesh:
        quads = []
        for polygon in self._mostly_solid(self.polygons()):
            x = np.array([self.position(p) for p in polygon])
            y = np.roll(x, -1, 0)
            cross = x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]
            if cross.sum() <= 1e-9 * self.h.prod():
                continue
            c = ((x + y) * cross[:, None]).sum(0) / (3 * cross.sum())
            centre = (self._new(c, False), 0, 0)
            sides = [self.middle(p, q) for p, q in zip(polygon, polygon[1:] + polygon[:1])]
            quads += [[centre, sides[k - 1], polygon[k], sides[k]] for k in range(len(polygon))]
        if not quads:
            raise DesignError("The design holds no solid at this element size.", source="mesh")
        table = np.array(quads)
        used, number = np.unique(table[..., 0].ravel(), return_inverse=True)
        mesh = QuadMesh(np.array(self.place)[used], number.reshape(-1, 4), table[..., 1:], self.size, self.plates)
        return _polish(mesh, np.array(self.on_outline)[used], self.level)


def _polish(mesh: QuadMesh, on_outline: np.ndarray, level: Level) -> QuadMesh:
    """Put the middle points of outline edges onto the outline, and even out the inner nodes."""
    edge, shift = mesh.edges()
    held = mesh.bottom | mesh.top
    fixed = held.copy()
    fixed[edge] = True
    # the two outline neighbours of every node on a free edge
    before = {int(b): (int(a), sa - sb) for (a, b), (sa, sb) in zip(edge, shift)}
    after = {int(a): (int(b), sb - sa) for (a, b), (sa, sb) in zip(edge, shift)}
    middles = np.array(
        [k for k in np.unique(edge) if not on_outline[k] and k in before and k in after and not held[k]], int
    )
    plain = _even(mesh, mesh.nodes, fixed)
    if not len(middles):
        return plain
    a = np.array([mesh.nodes[before[k][0]] + before[k][1] * mesh.size for k in middles])
    b = np.array([mesh.nodes[after[k][0]] + after[k][1] * mesh.size for k in middles])
    x, along = mesh.nodes[middles], b - a
    normal = np.stack([along[:, 1], -along[:, 0]], 1)  # points out of the solid
    low, high = np.full(len(x), -0.4), np.full(len(x), 0.4)
    f = lambda t: level(*(x + t[:, None] * normal).T)  # noqa: E731
    good = (f(low) > 0) & (f(high) < 0)
    for _ in range(25):
        t = 0.5 * (low + high)
        solid = f(t) > 0
        low, high = np.where(solid, t, low), np.where(solid, high, t)
    nodes, middles = mesh.nodes.copy(), middles[good]
    nodes[middles] = (x + 0.5 * (low + high)[:, None] * normal)[good]
    limit = np.minimum(0.4, plain.corner_quality().min(1))
    for _ in range(8):  # take back every move that spoils an element
        best = _even(mesh, nodes, fixed)
        spoiled = np.intersect1d(mesh.quads[best.corner_quality().min(1) < limit], middles)
        if not len(spoiled):
            return best
        nodes[spoiled], middles = mesh.nodes[spoiled], np.setdiff1d(middles, spoiled)
    return plain


def _even(mesh: QuadMesh, nodes: np.ndarray, fixed: np.ndarray) -> QuadMesh:
    """The same mesh with new node positions. Inner nodes move towards the average of their neighbours."""
    a, b = mesh.quads.ravel(), np.roll(mesh.quads, -1, 1).ravel()
    step = (np.roll(mesh.shift, -1, 1) - mesh.shift).reshape(-1, 2) * mesh.size
    best = QuadMesh(nodes, mesh.quads, mesh.shift, mesh.size, mesh.plates)
    for _ in range(5):
        total, count = np.zeros_like(nodes), np.zeros(len(nodes))
        for p, q, s in ((a, b, step), (b, a, -step)):
            np.add.at(total, p, best.nodes[q] + s)
            np.add.at(count, p, 1)
        new = np.where(fixed[:, None], best.nodes, total / count[:, None])
        trial = QuadMesh(new, mesh.quads, mesh.shift, mesh.size, mesh.plates)
        if trial.corner_quality().min() < min(0.4, best.corner_quality().min()):
            break
        best = trial
    return best
