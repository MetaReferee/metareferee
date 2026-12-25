"""Tools for strut lattices that repeat in space.

The same lattice can be written down in many ways: nodes in another order, struts listed once or in
both directions, or nodes repeated on opposite faces of the cell. `normalise` turns all of them into
one form, so that the way a lattice is written never changes a verdict.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from metareferee.core.design import Struts
from metareferee.errors import DesignError

TOLERANCE = 1e-6
"""Two nodes closer than this fraction of the cell are the same node."""


def normalise(s: Struts, tolerance: float = TOLERANCE) -> Struts:
    """Move nodes into the cell, join nodes that coincide, and list every strut exactly once."""
    d = s.dim
    x = np.asarray(s.nodes_fraction, float)
    floor = np.floor(x + tolerance).astype(int)
    x = x - floor
    # a strut that ended in the moved node now ends in another cell
    shift = s.shift + floor[s.end] - floor[s.start]
    start, end = s.start.copy(), s.end.copy()

    # join nodes that coincide, also across a cell face
    representative, offset = np.arange(len(x)), np.zeros((len(x), d), int)
    order = np.lexsort(np.round(x, 5).T[::-1])
    kept: list[int] = []
    kept_x = np.zeros((0, d))
    for i in order:
        if len(kept):
            gap = x[i] - kept_x
            whole = np.rint(gap)
            close = np.abs(gap - whole).max(axis=1) < tolerance
            if close.any():
                k = int(np.argmax(close))
                representative[i], offset[i] = kept[k], whole[k].astype(int)
                continue
        kept.append(int(i))
        kept_x = np.vstack([kept_x, x[i]])
    # node i = representative + offset
    shift = shift + offset[end] - offset[start]
    start, end = representative[start], representative[end]

    # leave out nodes that no strut uses, and count nodes in a fixed order
    used = np.unique(np.concatenate([start, end]))
    used = used[np.lexsort(np.round(x[used], 6).T[::-1])]
    number = np.full(len(x), -1)
    number[used] = np.arange(len(used))
    start, end = number[start], number[end]

    # drop struts without length, choose one direction for each strut and remove repeats
    keep = (start != end) | shift.any(axis=1)
    start, end, shift, radius = start[keep], end[keep], shift[keep], s.radius_mm[keep]
    if len(start) == 0:
        raise DesignError("After joining equal nodes, no strut with a length is left.", source="struts")
    rows: dict[tuple[int, ...], float] = {}
    for a, b, k, r in zip(start, end, shift, radius):
        forward = (int(a), int(b), *(int(c) for c in k))
        backward = (int(b), int(a), *(-int(c) for c in k))
        key = min(forward, backward)
        rows[key] = max(rows.get(key, 0.0), float(r))
    keys = sorted(rows)
    table = np.array(keys, int)
    return Struts(x[used], table[:, 0], table[:, 1], table[:, 2:], np.array([rows[k] for k in keys]))


@dataclass(frozen=True)
class Pieces:
    """The separate pieces of a structure that repeats in space.

    label[i] is the piece of node i. For piece k, `rank[k]` counts the independent directions in which it
    goes on without end, `index[k]` counts how many separate copies interlock, and `loops[k]` holds the
    repeat steps after which the piece meets itself again.
    """

    label: np.ndarray
    rank: np.ndarray
    index: np.ndarray
    loops: tuple[np.ndarray, ...]

    @property
    def count(self) -> int:
        return len(self.rank)

    def endless(self, piece: int, direction: int) -> bool:
        """Does this piece go on without end along one repeat direction?"""
        loops = self.loops[piece]
        return bool(len(loops) and np.abs(loops[:, direction]).max() > 0)


def _reduce(rows: np.ndarray, d: int) -> np.ndarray:
    """Whole-number row reduction (Hermite form). The rows that remain span the same set of steps."""
    a = [list(map(int, r)) for r in rows if any(r)]
    done: list[list[int]] = []
    for column in range(d):
        while True:
            a.sort(key=lambda r: (r[column] == 0, abs(r[column])))
            if not a or a[0][column] == 0:
                break
            pivot, rest = a[0], a[1:]
            changed = False
            for r in rest:
                q = r[column] // pivot[column]
                if q:
                    changed = True
                    for c in range(d):
                        r[c] -= q * pivot[c]
            a = [pivot] + [r for r in rest if any(r)]
            if not changed or all(r[column] == 0 for r in a[1:]):
                done.append(a.pop(0))
                break
    return np.array(done, int).reshape(-1, d)


def pieces(count: int, start: np.ndarray, end: np.ndarray, shift: np.ndarray) -> Pieces:
    """Find the separate pieces of an endless repeating network.

    Works for strut lattices and for the solid parts of a grid. The idea: walk through the network and
    note in which cell each node is met. Every extra connection closes a loop, and a loop that ends in
    another cell shows a direction in which the piece goes on without end.
    """
    d = shift.shape[1]
    neighbours: list[list[tuple[int, int, int]]] = [[] for _ in range(count)]
    for e, (a, b) in enumerate(zip(start.tolist(), end.tolist())):
        neighbours[a].append((b, e, 1))
        neighbours[b].append((a, e, -1))
    label, place = np.full(count, -1), np.zeros((count, d), int)
    rank: list[int] = []
    index: list[int] = []
    loops: list[np.ndarray] = []
    for root in range(count):
        if label[root] >= 0:
            continue
        k = len(rank)
        label[root] = k
        stack, found = [root], set()
        while stack:
            a = stack.pop()
            for b, e, sign in neighbours[a]:
                there = place[a] + sign * shift[e]
                if label[b] < 0:
                    label[b], place[b] = k, there
                    stack.append(b)
                else:
                    step = tuple((there - place[b]).tolist())
                    if any(step):
                        found.add(max(step, tuple(-c for c in step)))
        reduced = _reduce(np.array(sorted(found), int).reshape(-1, d), d)
        rank.append(len(reduced))
        index.append(round(abs(np.linalg.det(reduced))) if len(reduced) == d else 0)
        loops.append(reduced)
    return Pieces(label, np.array(rank), np.array(index), tuple(loops))


def strut_pieces(s: Struts) -> Pieces:
    return pieces(len(s.nodes_fraction), s.start, s.end, s.shift)


def degrees(s: Struts) -> np.ndarray:
    """Number of struts that meet at each node. A strut to the node's own copy counts twice."""
    return np.bincount(s.start, minlength=len(s.nodes_fraction)) + np.bincount(s.end, minlength=len(s.nodes_fraction))


def relative_density(s: Struts, cell_mm: np.ndarray) -> float:
    """Share of the cell that is solid. Material shared by several struts at a node is counted more than once."""
    length = np.linalg.norm(s.vectors_mm(cell_mm), axis=1)
    section = np.pi * s.radius_mm**2 if s.dim == 3 else 2 * s.radius_mm
    return float((section * length).sum() / abs(np.linalg.det(cell_mm)))


def radius_for_density(s: Struts, cell_mm: np.ndarray, density: float) -> float:
    """One radius for all struts that gives the wanted density, counted without correcting for overlap at nodes."""
    if not 0 < density < 1:
        raise DesignError("The relative density must lie between 0 and 1.", source="density")
    length = np.linalg.norm(s.vectors_mm(cell_mm), axis=1).sum()
    volume = abs(np.linalg.det(cell_mm))
    return float(np.sqrt(density * volume / (np.pi * length)) if s.dim == 3 else density * volume / (2 * length))


def _near(
    s: Struts, cell_mm: np.ndarray, reach_mm: float, tolerance: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """All pairs of struts whose centre lines come closer than reach_mm, copies in neighbouring cells included.

    Returns the numbers of both struts, the distance of their centre lines, and whether they share a joint.
    """
    v, d = s.vectors_mm(cell_mm), s.dim
    p = s.nodes_fraction[s.start] @ cell_mm
    size = np.linalg.norm(cell_mm, axis=1).max()
    steps = 1 + int(np.abs(s.shift).max(initial=0))
    cells = np.stack(np.meshgrid(*[np.arange(-steps, steps + 1)] * d, indexing="ij"), -1).reshape(-1, d)
    offset, half, middle = cells @ cell_mm, 0.5 * np.linalg.norm(v, axis=1), p + 0.5 * v
    # two struts can only be close when their middles are not further apart than half their lengths plus the reach
    copies = cKDTree((middle[:, None] + offset).reshape(-1, d))
    found = cKDTree(middle).query_ball_tree(copies, 2 * half.max() + reach_mm)
    i = np.repeat(np.arange(len(v)), [len(f) for f in found])
    number = np.array([k for f in found for k in f], int)
    j, cell = number // len(cells), number % len(cells)
    keep = (j >= i) & ~((i == j) & (cells[cell] == 0).all(1))
    keep &= np.linalg.norm(middle[j] + offset[cell] - middle[i], axis=1) <= half[i] + half[j] + reach_mm
    i, j, cell = i[keep], j[keep], cell[keep]
    a, b, vi, vj = p[i], p[j] + offset[cell], v[i], v[j]

    def to_segment(point: np.ndarray, start: np.ndarray, vector: np.ndarray) -> np.ndarray:
        t = np.clip(((point - start) * vector).sum(1) / (vector * vector).sum(1), 0, 1)
        return np.asarray(np.linalg.norm(point - start - t[:, None] * vector, axis=1))

    shared = np.zeros(len(i), bool)
    for x in (a, a + vi):
        for y in (b, b + vj):
            shared |= np.linalg.norm(x - y, axis=1) < tolerance * size
    distance = np.minimum(to_segment(a, b, vj), to_segment(a + vi, b, vj))
    distance = np.minimum(distance, np.minimum(to_segment(b, a, vi), to_segment(b + vj, a, vi)))
    # two lines that are not parallel may come closest somewhere between their ends
    r = a - b
    aa, ab, bb, e, f = ((x * y).sum(1) for x, y in ((vi, vi), (vj, vi), (vj, vj), (r, vi), (r, vj)))
    det = aa * bb - ab * ab
    skew = det > 1e-9 * aa * bb
    safe = np.where(skew, det, 1.0)
    t, u = (ab * f - bb * e) / safe, (aa * f - ab * e) / safe
    between = skew & (t > 0) & (t < 1) & (u > 0) & (u < 1)
    gap = np.linalg.norm(r + t[:, None] * vi - u[:, None] * vj, axis=1)
    distance = np.where(between, np.minimum(distance, gap), distance)
    close = distance <= reach_mm
    return i[close], j[close], distance[close], shared[close]


def crossings(s: Struts, cell_mm: np.ndarray, tolerance: float = TOLERANCE) -> int:
    """Count pairs of struts that touch although they share no joint there.

    In a real part they would be joined, while a beam model lets them pass through each other.
    """
    reach = float(tolerance * np.linalg.norm(cell_mm, axis=1).max())
    return int((~_near(s, cell_mm, reach, tolerance)[3]).sum())


def clearance(s: Struts, cell_mm: np.ndarray, tolerance: float = TOLERANCE) -> float:
    """Smallest gap between the surfaces of two struts that share no joint. Below zero when they overlap."""
    size, thickest = float(np.linalg.norm(cell_mm, axis=1).max()), float(2 * np.max(s.radius_mm))
    reach = thickest + 0.1 * size
    while True:
        i, j, distance, shared = _near(s, cell_mm, reach, tolerance)
        gap = (distance - s.radius_mm[i] - s.radius_mm[j])[~shared]
        # a pair beyond the reach has a gap of at least the reach minus the thickest strut
        if len(gap) and gap.min() <= reach - thickest:
            return float(gap.min())
        if reach > 2 * size + thickest:
            return float(gap.min()) if len(gap) else float("inf")
        reach *= 2


def cut_block(s: Struts, cells: tuple[int, int, int], cut: tuple[bool, bool, bool]) -> Struts:
    """A block of several cells whose lattice ends in the given directions. In the others, the block still repeats.

    s: one cell of a lattice in space, as `normalise` returns it. Struts that leave the block are cut off at its border.
    A strut that lies in a border plane across the last direction is left out, because it belongs to the plate there.
    Positions count as shares of the block.
    """
    n, ends = np.asarray(cells), np.asarray(cut, bool)
    steps = [np.arange(-2, k + 3) if e else np.arange(k) for k, e in zip(n, ends)]
    copies = np.stack(np.meshgrid(*steps, indexing="ij"), -1).reshape(-1, 3)
    begin = (s.nodes_fraction[s.start] + copies[:, None]).reshape(-1, 3)
    way = np.tile(s.nodes_fraction[s.end] + s.shift - s.nodes_fraction[s.start], (len(copies), 1))
    radius, first, last = np.tile(s.radius_mm, len(copies)), np.zeros(len(way)), np.ones(len(way))
    inside = np.ones(len(way), bool)
    for d in np.flatnonzero(ends):
        a, w = begin[:, d], way[:, d]
        flat = np.abs(w) < TOLERANCE
        on_border = (np.abs(a) < TOLERANCE) | (np.abs(a - n[d]) < TOLERANCE)
        inside &= ~flat | ((a > -TOLERANCE) & (a < n[d] + TOLERANCE) & ~(on_border & (d == 2)))
        safe = np.where(flat, 1, w)
        low, high = np.sort(np.stack([-a / safe, (n[d] - a) / safe]), axis=0)
        first, last = np.where(flat, first, np.maximum(first, low)), np.where(flat, last, np.minimum(last, high))
    inside &= last - first > TOLERANCE
    begin, way, radius, first, last = (v[inside] for v in (begin, way, radius, first, last))
    if not len(begin):
        raise DesignError("No strut is left inside of this block.")
    points = np.concatenate([begin + first[:, None] * way, begin + last[:, None] * way]) / n
    turn = np.where(ends, 0, np.floor(points + TOLERANCE)).astype(int)
    _, kept, number = np.unique(np.round(points - turn, 5) + 0.0, axis=0, return_index=True, return_inverse=True)
    number = number.reshape(-1)
    start, end, half = number[: len(begin)], number[len(begin) :], len(begin)
    shift = turn[half:] - turn[:half]
    swap = (start > end) | ((start == end) & (shift @ [4, 2, 1] < 0))
    start, end = np.where(swap, end, start), np.where(swap, start, end)
    shift = np.where(swap[:, None], -shift, shift)
    _, once = np.unique(np.column_stack([start, end, shift]), axis=0, return_index=True)
    return Struts((points - turn)[kept], start[once], end[once], shift[once], radius[once])


def share_inside_others(shape: dict[str, np.ndarray], *, depth: float = 0.2, points: int = 3) -> float:
    """Share of the length of all struts that lies inside of other struts, although it did not at the start.

    Two elements that begin at the same joint never count, because the struts of a joint are one piece there.

    shape: the final shape of an engine for struts, with the names used in engines/native/struts.py.
    depth: struts may be pressed into each other by this share of the sum of their radii, because every calculation of
           contact allows a little of it.
    points: every element is looked at in so many places.
    """
    a, b = shape["elements"].T
    share = (np.arange(points) + 0.5) / points
    radius, strut = np.repeat(shape["radius_mm"], points), np.repeat(shape["element_strut"], points)

    def places(nodes: np.ndarray, size: np.ndarray) -> np.ndarray:
        step = nodes[b] - nodes[a] + shape["element_shift"] * size
        return np.asarray((nodes[a][:, None] + share[:, None] * step[:, None]).reshape(-1, len(size)))

    size, old_size = shape["size_mm"], shape["size_at_start_mm"]
    now, before = places(shape["nodes_mm"], size), places(shape["nodes_at_start_mm"], old_size)
    length = np.linalg.norm(now[points - 1 :: points] - now[::points], axis=1) if points > 1 else np.ones(len(a))
    ends = shape.get("ends", np.zeros(len(size), bool))  # directions in which nothing repeats
    copies = np.stack(np.meshgrid(*[(0,) if e else (-1, 0, 1) for e in ends], indexing="ij"), -1).reshape(-1, len(size))
    tree, inside = cKDTree(now), np.zeros(len(now), bool)
    for m in copies:
        close = tree.sparse_distance_matrix(
            cKDTree(now + m * size), 2 * float(radius.max()) * (1 - depth), output_type="coo_matrix"
        )
        i, j, away = close.row, close.col, close.data
        reach = radius[i] + radius[j]
        apart = np.linalg.norm(before[i] - before[j] - m * old_size, axis=1) > reach
        other = (strut[i] != strut[j]) | m.any()
        e, h, moved = i // points, j // points, shape["element_shift"]
        for p, ps in ((a[e], 0 * moved[e]), (b[e], moved[e])):  # do they share a node of the same copy of the block?
            for q, qs in ((a[h], m), (b[h], moved[h] + m)):
                other &= (p != q) | (np.abs(ps - qs) > 0.5).any(1)
        inside[i[(away < (1 - depth) * reach) & apart & other]] = True
    weight = np.repeat(length, points)
    return float(weight[inside].sum() / weight.sum())
