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
