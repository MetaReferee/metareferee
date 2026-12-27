# SPDX-License-Identifier: GPL-3.0-or-later
"""Which points of a repeating cell and of its neighbours can touch the outline of the cell? Needs only NumPy."""

from __future__ import annotations

import numpy as np


def outline_points(
    edges: np.ndarray, shift: np.ndarray, copies: bool, plates: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Node and cell of every point, and the edges of the outline as pairs of such points.

    A point is a node plus a whole number of cells to the right and upwards. Each edge appears once and starts in the
    home cell. With copies, every node of the outline appears in the home cell and in all eight cells around it, so
    each node meets each edge from every side, and no contact is missed or counted twice. Between two plates, a cell
    has only the neighbours on its left and on its right.
    """
    edges, shift = np.asarray(edges, int), np.asarray(shift, int)
    ends = np.stack([np.zeros_like(shift[:, 0]), shift[:, 1] - shift[:, 0]], 1)
    around = [(i, j) for i in (-1, 0, 1) for j in ((0,) if plates else (-1, 0, 1))] if copies else [(0, 0)]
    nodes = np.unique(edges)
    every = np.concatenate([np.column_stack([nodes, np.tile(c, (len(nodes), 1))]) for c in around])
    used = np.column_stack([edges.reshape(-1), ends.reshape(-1, 2)])
    points, number = np.unique(np.concatenate([used, every]), axis=0, return_inverse=True)
    return points[:, 0], points[:, 1:], number.reshape(-1)[: 2 * len(edges)].reshape(-1, 2)


def _order(cell: np.ndarray) -> np.ndarray:
    """A number for each cell. It is positive for one half of all neighbours, negative for the other, and 0 at home."""
    return np.asarray(cell @ np.array([9, 3, 1]))


def skin_points(
    triangles: np.ndarray, shift: np.ndarray, copies: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Node and cell of every point, the edges and triangles of the surface, and the number of points at home.

    A point is a node plus a whole number of blocks in each direction. The points at home come first. Every pair of
    surfaces that can meet must appear exactly once:

    - Each triangle appears once. It begins at home, and all its corners lie at home or in the half of the neighbours
      that counts as "ahead". Every node of the surface appears at home and in all 26 neighbours. So each node meets
      each triangle from every side once.
    - Each edge begins at home too, and it also appears in the 13 neighbours ahead. Two edges then meet once: as an
      edge at home and a copy ahead. Two points that are both not at home must not meet, because their originals do.
    """
    triangles, shift = np.asarray(triangles, int), np.asarray(shift, int)
    first = np.argmin(_order(shift), axis=1)
    shift = shift - shift[np.arange(len(shift)), first][:, None]
    a, b = triangles[:, [0, 1, 2]].ravel(), triangles[:, [1, 2, 0]].ravel()
    p, q = shift[:, [0, 1, 2]].reshape(-1, 3), shift[:, [1, 2, 0]].reshape(-1, 3)
    turn = (_order(q) < _order(p)) | ((_order(q) == _order(p)) & (b < a))
    a, b = np.where(turn, b, a), np.where(turn, a, b)
    step = np.where(turn[:, None], p - q, q - p)
    sides = np.unique(np.column_stack([a, b, step]), axis=0)
    around = np.stack(np.meshgrid(*[(-1, 0, 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    ahead = around[_order(around) > 0] if copies else np.zeros((0, 3), int)
    near = np.concatenate([np.zeros((1, 3), int), ahead])
    ends = np.concatenate([
        np.stack([np.column_stack([sides[:, 0], np.tile(c, (len(sides), 1))]),
                  np.column_stack([sides[:, 1], sides[:, 2:] + c])], 1)
        for c in near
    ])  # fmt: skip
    corners = np.concatenate([triangles[..., None], shift], 2)
    nodes = np.unique(triangles)
    every = np.concatenate(
        [np.column_stack([nodes, np.tile(c, (len(nodes), 1))]) for c in (around if copies else near)]
    )
    points, number = np.unique(np.concatenate([ends.reshape(-1, 4), corners.reshape(-1, 4), every]), axis=0,
                               return_inverse=True)  # fmt: skip
    away = points[:, 1:].any(1)
    order = np.argsort(away, kind="stable")
    place = np.empty(len(points), int)
    place[order] = np.arange(len(points))
    number = place[number.ravel()]
    edges = number[: 2 * len(ends)].reshape(-1, 2)
    faces = number[2 * len(ends) : 2 * len(ends) + 3 * len(triangles)].reshape(-1, 3)
    return points[order, 0], points[order, 1:], edges, faces, int((~away).sum())
