"""Separate pieces of a design that is made of squares or cubes and repeats in space."""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from metareferee.geometry.struts import Pieces, pieces


def grid_pieces(filled: np.ndarray, periodic: tuple[bool, ...] | None = None) -> tuple[np.ndarray, Pieces]:
    """Number the pieces of the filled cells, also across the faces of the repeating cell.

    Two cubes belong together when they share a whole face. Touching along an edge or at a corner does not
    count, because such a contact carries no load. Returns the piece of every cube (-1 for empty ones).
    """
    d = filled.ndim
    periodic = periodic or (True,) * d
    label, count = ndimage.label(filled)
    start, end, shift = [], [], []
    for axis in range(d):
        if not periodic[axis]:
            continue
        first, last = np.take(label, 0, axis).ravel(), np.take(label, -1, axis).ravel()
        touch = (first > 0) & (last > 0)
        pairs = np.unique(np.stack([last[touch], first[touch]], 1), axis=0) - 1
        start += pairs[:, 0].tolist()
        end += pairs[:, 1].tolist()
        shift += [[int(a == axis) for a in range(d)]] * len(pairs)
    found = pieces(count, np.array(start, int), np.array(end, int), np.array(shift, int).reshape(-1, d))
    table = np.concatenate([[-1], found.label])
    return table[label], found


def holes(filled: np.ndarray, periodic: tuple[bool, bool] = (True, True)) -> np.ndarray:
    """Number the holes of a plane picture that repeats. Solid points get -1.

    Two empty squares that touch at a corner belong to the same hole, because the solid beside them does not hold
    together there.
    """
    label, count = ndimage.label(~filled, structure=np.ones((3, 3)))
    joined = [np.zeros((0, 2), int)]
    for axis in range(2):
        if not periodic[axis]:
            continue
        first, last = np.take(label, 0, axis), np.take(label, -1, axis)
        for step in (-1, 0, 1):
            other = np.roll(first, step)
            if step and not periodic[1 - axis]:  # the line of points has two ends
                other[0 if step > 0 else -1] = 0
            joined.append(np.column_stack([last, other])[(last > 0) & (other > 0)] - 1)
    a, b = np.concatenate(joined).T
    _, part = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (count, count)), directed=False)
    return np.concatenate([[-1], part])[label]


def corner_contacts(filled: np.ndarray) -> int:
    """Places where two filled squares or cubes touch only at a corner or along an edge.

    A real print is either joined or separated there, and nobody can say which.
    """
    found = 0
    for a in range(filled.ndim):
        for b in range(a + 1, filled.ndim):
            x, y = filled, np.roll(filled, -1, a)
            z, w = np.roll(filled, -1, b), np.roll(np.roll(filled, -1, a), -1, b)
            found += int((x & w & ~y & ~z).sum() + (y & z & ~x & ~w).sum())
    return found
