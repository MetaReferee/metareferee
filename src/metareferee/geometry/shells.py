"""Meshes of triangles for smooth walls that follow a surface equation and repeat in space."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from metareferee.errors import DesignError
from metareferee.geometry.equations import Equation


@dataclass(frozen=True)
class ShellMesh:
    """The middle surface of a thin wall.

    nodes: positions in millimetres.
    triangles: three nodes each. All triangles of one connected surface turn the same way round.
    shift: for each corner, the copy of the cell in which this corner lies (three whole numbers).
    beside: for each corner, the corner beyond the opposite side, as 3 x triangle + corner, or -1 at an edge.
    cut: for each node and direction, -1 or 1 if the wall ends there, at the lower or upper end of the block, or 0.
    """

    nodes: np.ndarray
    triangles: np.ndarray
    shift: np.ndarray
    size: np.ndarray
    beside: np.ndarray
    cut: np.ndarray

    @property
    def corners(self) -> np.ndarray:
        """Positions of the corners of every triangle, side by side even at the border of the cell."""
        return self.nodes[self.triangles] + self.shift * self.size

    @property
    def areas(self) -> np.ndarray:
        x = self.corners
        return np.asarray(0.5 * np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1))

    def tiled(self, counts: tuple[int, int, int]) -> ShellMesh:
        """Several copies of the cell side by side, joined to one larger cell. Only a wall without edges can do this."""
        if self.cut.any():
            raise DesignError("A wall that is cut cannot be repeated.", advice="Ask `surface_mesh` for more cells.")
        c, n = np.array(counts), len(self.nodes)
        places = np.stack(np.meshgrid(*(np.arange(k) for k in counts), indexing="ij"), -1).reshape(-1, 3)
        nodes, triangles, shift = [], [], []
        for here in places:
            there = here + self.shift
            wrapped = there % c
            number = (wrapped[..., 0] * c[1] + wrapped[..., 1]) * c[2] + wrapped[..., 2]
            nodes.append(self.nodes + here * self.size)
            triangles.append(self.triangles + n * number)
            shift.append((there - wrapped) // c)
        return joined(np.concatenate(nodes), np.concatenate(triangles), np.concatenate(shift), self.size * c)


def joined(
    nodes: np.ndarray, triangles: np.ndarray, shift: np.ndarray, size: np.ndarray, cut: np.ndarray | None = None
) -> ShellMesh:
    """Find the neighbour of every triangle. The wall must not have branches, and edges only where it is cut."""
    cut = np.zeros((len(nodes), 3), int) if cut is None else cut
    side = np.arange(3 * len(triangles))
    t, k = np.divmod(side, 3)
    a, b = triangles[t, (k + 1) % 3], triangles[t, (k + 2) % 3]
    step = shift[t, (k + 2) % 3] - shift[t, (k + 1) % 3]
    turn = a > b
    turn |= (a == b) & (step @ np.array([4, 2, 1]) < 0)
    key = np.column_stack([np.where(turn, b, a), np.where(turn, a, b), np.where(turn[:, None], -step, step)])
    order = np.lexsort(key.T)
    new = np.append(True, (key[order[1:]] != key[order[:-1]]).any(1))
    first = np.flatnonzero(new)  # sides that belong together stand next to each other
    count = np.diff(np.append(first, len(side)))
    edge = order[first[count == 1]]
    if (count > 2).any() or not ((cut[a[edge]] == cut[b[edge]]) & (cut[a[edge]] != 0)).any(1).all():
        raise DesignError("The wall has an open edge or a branch.", source="surface")
    one, two = order[first[count == 2]], order[first[count == 2] + 1]
    beside = np.full(len(side), -1)
    beside[one], beside[two] = two, one
    if (turn[one] == turn[two]).any():
        raise DesignError("The wall has only one side, like a Moebius strip.", source="surface")
    return ShellMesh(nodes, triangles, shift, np.asarray(size, float), beside.reshape(-1, 3), cut)


def surface_mesh(
    equation: str,
    size: np.ndarray,
    element_mm: float,
    rounds: int = 12,
    cells: tuple[int, int, int] = (1, 1, 1),
    cut: tuple[bool, bool, bool] = (False, False, False),
) -> ShellMesh:
    """Cover the surface where the equation is zero with triangles of roughly this size.

    A grid of cubes is laid over the cell. Every cube that the surface crosses gets one node, and every edge of the
    grid that the surface crosses gets a square between the four cubes around it. Afterwards, the nodes slide along the
    surface until the triangles are even.

    size: edges of one cell. cells: how many cells the block has in each direction.
    cut: directions in which the block ends. There, the wall has an edge. In the other directions, the block repeats.
    If the wall only touches the plane of a cut in some places, the surface is moved by up to 2% of a cell.
    """
    e, one, cells_ = Equation.parse(equation), np.asarray(size, float), np.asarray(cells)
    size, ends = one * cells_, np.asarray(cut, bool)
    n = np.maximum(np.rint(size / element_mm), 4 * cells_).astype(int)
    # Two sheets in the same cube, or a sheet exactly through a grid point, confuse the method. Then the grid is moved
    # a little, and if this does not help, it becomes finer. The triangles at an edge can be narrow, which makes a
    # calculation slow. A wall with edges therefore gets the best of several grids.
    problem = None
    for finer in range(5):
        found: list[tuple[float, ShellMesh]] = []
        for k in range(6):
            begin = np.where(ends, 0, np.array([0.37, 0.23, 0.29]) * (k + 1) % 1)
            moved = np.where(ends, 0.004 * k, 0)
            try:
                mesh = _cover(e, size, n + finer, begin, rounds, cells_, ends, moved)
            except DesignError as fault:
                problem = fault
                if "does not exist" in fault.problem:
                    raise
                continue
            if not ends.any():
                return mesh
            x = mesh.corners
            longest = np.linalg.norm(x - np.roll(x, 1, 1), axis=2).max(1)
            found.append((float((mesh.areas / longest).min()), mesh))
        if found:
            return max(found, key=lambda pair: pair[0])[1]
    assert problem is not None
    raise problem


def _cover(
    e: Equation, size: np.ndarray, n: np.ndarray, begin: np.ndarray, rounds: int, cells: np.ndarray, ends: np.ndarray,
    moved: np.ndarray,
) -> ShellMesh:  # fmt: skip
    # a direction in which the block ends has one more layer of grid points, and half cubes without depth on both sides
    points = n + ends
    at = np.stack(np.meshgrid(*((np.arange(p) + b) / k for p, k, b in zip(points, n, begin)), indexing="ij"), -1)
    value = np.broadcast_to(e.value(*np.moveaxis(2 * np.pi * (at * cells + moved), -1, 0)), tuple(points)).copy()
    value[value == 0] = 1e-12
    inside, boxes = value > 0, n + 2 * ends
    total, count = np.zeros((*boxes, 3)), np.zeros(tuple(boxes), int)
    squares = []
    for axis in range(3):
        other = np.roll(value, -1, axis)
        change = inside != (other > 0)
        if ends[axis]:
            change[(slice(None),) * axis + (-1,)] = False
        crossed = np.argwhere(change)
        i = tuple(crossed.T)
        point = crossed.astype(float)
        point[:, axis] += value[i] / (value[i] - other[i])
        u, w = (axis + 1) % 3, (axis + 2) % 3
        ring = []
        for du, dw in ((0, 0), (1, 0), (1, 1), (0, 1)):  # the four cubes around the edge
            cube = crossed + ends
            cube[:, u] -= du
            cube[:, w] -= dw
            wrapped = cube % boxes
            np.add.at(total, tuple(wrapped.T), point - (cube - wrapped))
            np.add.at(count, tuple(wrapped.T), 1)
            ring.append(cube)
        square = np.stack(ring, 1)
        back = inside[i]  # the wall looks in the direction in which the value falls
        square[back] = square[back][:, ::-1]
        squares.append(square)
    cubes = np.concatenate(squares)
    wrapped = cubes % boxes
    number = np.full(tuple(boxes), -1)
    used = count > 0
    number[used] = np.arange(used.sum())
    nodes = (total[used] / count[used][:, None] + begin) / n * size
    place = np.argwhere(used)
    cut = np.where(ends, (place == boxes - 1).astype(int) - (place == 0), 0)
    square, shift = number[tuple(np.moveaxis(wrapped, -1, 0))], (cubes - wrapped) // boxes
    if not len(square):
        raise DesignError("The surface does not exist in this cell.", source="equation")
    nodes = _slide(e, nodes, square, shift, size, rounds, cells, cut, moved)
    x = nodes[square] + shift * size
    short = np.linalg.norm(x[:, 0] - x[:, 2], axis=1) <= np.linalg.norm(x[:, 1] - x[:, 3], axis=1)
    pick = np.where(
        short[:, None, None], np.array([[0, 1, 2], [0, 2, 3]])[None], np.array([[0, 1, 3], [1, 2, 3]])[None]
    )
    rows = np.arange(len(square))[:, None, None]
    return joined(nodes, square[rows, pick].reshape(-1, 3), shift[rows, pick].reshape(-1, 3, 3), size, cut)


def _slide(
    e: Equation, nodes: np.ndarray, square: np.ndarray, shift: np.ndarray, size: np.ndarray, rounds: int,
    cells: np.ndarray, cut: np.ndarray, moved: np.ndarray,
) -> np.ndarray:  # fmt: skip
    """Move every node towards the middle of its neighbours and then back onto the surface, several times.

    A node at an edge stays in the plane of the cut, and only its neighbours at the same edge pull at it.
    """
    a, b = square.ravel(), np.roll(square, -1, 1).ravel()
    step = (np.roll(shift, -1, 1) - shift).reshape(-1, 3) * size
    same = cut[a] == cut[b]
    ab, ba = ((same | (cut[end] == 0)).all(1).astype(float) for end in (a, b))  # does b pull at a, and a at b?
    count = np.bincount(a, ab, len(nodes)) + np.bincount(b, ba, len(nodes))
    turn, free = 2 * np.pi * cells / size, cut == 0
    for _ in range(rounds):
        pull = np.zeros_like(nodes)
        np.add.at(pull, a, ab[:, None] * (nodes[b] + step - nodes[a]))
        np.add.at(pull, b, ba[:, None] * (nodes[a] - step - nodes[b]))
        nodes = nodes + 0.6 * free * pull / np.maximum(count, 1)[:, None]
        for _ in range(2):
            angle = (nodes * turn + 2 * np.pi * moved).T
            slope = np.stack(np.broadcast_arrays(*e.gradient(*angle)), -1) * turn * free
            steep = np.maximum((slope**2).sum(1), 1e-300)
            nodes = nodes - (np.broadcast_to(e.value(*angle), len(nodes)) / steep)[:, None] * slope
    return nodes
