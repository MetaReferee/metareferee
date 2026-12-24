"""Tools for strut lattices that repeat in space.

The same lattice can be written down in many ways: nodes in another order, struts listed once or in
both directions, or nodes repeated on opposite faces of the cell. `normalise` turns all of them into
one form, so that the way a lattice is written never changes a verdict.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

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


def _pairs(s: Struts, cell_mm: np.ndarray, tolerance: float) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """For every strut: how far its centre line is from all later struts and their copies, and do they share a joint?

    The arrays have one row per later strut (the strut itself comes first) and one column per neighbouring cell.
    """
    v = s.vectors_mm(cell_mm)
    p = s.nodes_fraction[s.start] @ cell_mm
    size = np.linalg.norm(cell_mm, axis=1).max()
    d, m = s.dim, len(v)
    reach = 1 + int(np.abs(s.shift).max(initial=0))
    steps = np.stack(np.meshgrid(*[np.arange(-reach, reach + 1)] * d, indexing="ij"), -1).reshape(-1, d)
    offsets = steps @ cell_mm

    def to_segment(point: np.ndarray, start: np.ndarray, vector: np.ndarray) -> np.ndarray:
        t = np.clip(((point - start) * vector).sum(-1) / (vector * vector).sum(-1), 0, 1)
        return np.asarray(np.linalg.norm(point - start - t[..., None] * vector, axis=-1))

    for i in range(m):
        q = p[i:, None, :] + offsets[None]  # start points of the later struts and their copies
        w = np.broadcast_to(v[i:, None, :], q.shape)
        ends_i, ends_j = (p[i], p[i] + v[i]), (q, q + w)
        shared = np.zeros(q.shape[:2], bool)
        for x in ends_i:
            for y in ends_j:
                shared |= np.linalg.norm(x - y, axis=-1) < tolerance * size
        distance = np.minimum(to_segment(ends_i[0], q, w), to_segment(ends_i[1], q, w))
        for y in ends_j:
            distance = np.minimum(distance, to_segment(y, p[i], v[i]))
        # two lines that are not parallel may come closest somewhere between their ends
        a, b, c, r = v[i] @ v[i], w @ v[i], (w * w).sum(-1), p[i] - q
        e, f = r @ v[i], (r * w).sum(-1)
        det = a * c - b * b
        skew = det > 1e-9 * a * c
        safe = np.where(skew, det, 1.0)
        t, u = (b * f - c * e) / safe, (a * f - b * e) / safe
        between = skew & (t > 0) & (t < 1) & (u > 0) & (u < 1)
        gap = np.linalg.norm(r + t[..., None] * v[i] - u[..., None] * w, axis=-1)
        distance = np.where(between, np.minimum(distance, gap), distance)
        distance[0, (steps == 0).all(1)] = np.inf  # the strut itself
        yield i, distance, shared


def crossings(s: Struts, cell_mm: np.ndarray, tolerance: float = TOLERANCE) -> int:
    """Count pairs of struts that touch although they share no joint there.

    In a real part they would be joined, while a beam model lets them pass through each other.
    """
    size = np.linalg.norm(cell_mm, axis=1).max()
    return sum(int(((d < tolerance * size) & ~shared).sum()) for _, d, shared in _pairs(s, cell_mm, tolerance))


def clearance(s: Struts, cell_mm: np.ndarray, tolerance: float = TOLERANCE) -> float:
    """Smallest gap between the surfaces of two struts that share no joint. Below zero when they overlap."""
    best = float("inf")
    for i, distance, shared in _pairs(s, cell_mm, tolerance):
        gap = distance - s.radius_mm[i] - s.radius_mm[i:, None]
        best = min(best, float(np.where(shared, np.inf, gap).min()))
    return best
