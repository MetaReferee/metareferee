"""The outline of a pixel picture as a set of smooth curves, as some published tests draw it.

The edge of a pixel picture is a staircase. A usual way to smooth it, and the one of the test that the recipe replica-r1
repeats, is to draw one curve through the middle of every straight piece of the staircase. At the border of the cell
the curves start and end exactly at the corners of the picture.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import ndimage
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from metareferee.core.design import Design, Grid
from metareferee.errors import UnsupportedError

Point = tuple[int, int]


def staircases(solid: np.ndarray) -> list[np.ndarray]:
    """All closed outlines of a picture (solid[column, row]), as lists of their corners, counted in pixels.

    The solid lies on the left. Two solid pixels that only touch at a corner stay separate.
    """
    wide = np.pad(np.asarray(solid, bool), 1)
    following: dict[Point, list[Point]] = {}
    # each solid pixel has an edge wherever its neighbour is empty; the four sides, one after the other, turn left
    for (dx, dy), (ax, ay), (bx, by) in (
        ((0, -1), (0, 0), (1, 0)),
        ((1, 0), (1, 0), (1, 1)),
        ((0, 1), (1, 1), (0, 1)),
        ((-1, 0), (0, 1), (0, 0)),
    ):
        free = wide & ~np.roll(wide, (-dx, -dy), (0, 1))
        for i, k in np.argwhere(free) - 1:
            following.setdefault((int(i + ax), int(k + ay)), []).append((int(i + bx), int(k + by)))
    found = []
    while following:
        first = next(iter(following))
        path, here = [first], first
        while True:
            ways = following[here]
            if len(ways) > 1 and len(path) > 1:  # two pixels touch here: turn left, along the same pixel
                step = (here[0] - path[-2][0], here[1] - path[-2][1])
                left = (here[0] - step[1], here[1] + step[0])
                way = left if left in ways else ways[0]
            else:
                way = ways[0]
            ways.remove(way)
            if not ways:
                del following[here]
            if way == first:
                break
            path.append(way)
            here = way
        p = np.array(path)
        before, after = p - np.roll(p, 1, 0), np.roll(p, -1, 0) - p
        found.append(p[(before != after).any(1)])
    return found


def _curve(points: list[np.ndarray], closed: bool, spacing: float) -> np.ndarray:
    """Points on a smooth curve through the given points."""
    p = np.array(points, float)
    if closed:
        p = np.vstack([p, p[:1]])
    if len(p) < 3:
        return p
    along = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    curve = CubicSpline(along, p, bc_type="periodic" if closed else "natural")
    return np.asarray(curve(np.linspace(0, along[-1], int(np.ceil(along[-1] / spacing)) + 1)))


def smooth_outlines(solid: np.ndarray, spacing: float = 0.1) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Closed outlines around the solid, and those pieces of them that do not lie on the border of the cell."""
    size = np.array(solid.shape)
    whole, free = [], []
    for corners in staircases(solid):
        n = len(corners)
        border = ((corners == 0) | (corners == size)).any(1)
        if not border.any():
            curve = _curve([(corners[j] + corners[(j + 1) % n]) / 2 for j in range(n)], True, spacing)
            whole.append(curve)
            free.append(curve)
            continue
        start = int(np.argmax(border))
        path: list[np.ndarray] = []
        points: list[np.ndarray] = []
        for j in range(start, start + n):
            a, b = j % n, (j + 1) % n
            here, there = corners[a].astype(float), corners[b].astype(float)
            if border[a] and border[b]:  # a straight line from border to border
                along = [here, there]
                if not any(here[k] == there[k] and here[k] in (0, size[k]) for k in range(2)):
                    free.append(np.linspace(here, there, int(np.ceil(np.abs(there - here).max() / spacing)) + 1))
                path += along
                continue
            points.append(here if border[a] else there if border[b] else (here + there) / 2)
            if border[b]:
                curve = _curve(points, False, spacing)
                path += list(curve)
                free.append(curve)
                points = []
        whole.append(np.array(path))
    return whole, free


def _inside(outlines: list[np.ndarray], x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Which points of a table of columns x and rows y lie inside: an odd number of edges on their left."""
    inside = np.zeros((len(x), len(y)), bool)
    a = np.vstack(outlines)
    b = np.vstack([np.roll(p, -1, 0) for p in outlines])
    for k, level in enumerate(y):
        crossed = (a[:, 1] <= level) != (b[:, 1] <= level)
        p, q = a[crossed], b[crossed]
        at = np.sort(p[:, 0] + (level - p[:, 1]) / (q[:, 1] - p[:, 1]) * (q[:, 0] - p[:, 0]))
        inside[:, k] = np.searchsorted(at, x) % 2 == 1
    return inside


def curved_outline(design: Design, fine: int = 4) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """A function that is above zero inside a pixel design and changes sign on its smooth curves (in pixels).

    The cell repeats sideways. Its lower and its upper border are the places of the plates.
    fine: points of the inner table for each pixel.
    """
    if not isinstance(design.shape, Grid) or design.dim != 2:
        raise UnsupportedError("Curves can only be drawn around a pixel design in the plane.", source=design.name)
    solid, size = design.shape.solid, np.diag(design.cell_mm)
    n = np.array(solid.shape)
    whole, free = smooth_outlines(solid)
    if not free:
        return lambda x, y: np.ones(np.shape(x))
    x, y = np.arange(n[0] * fine + 1) / fine, np.arange(n[1] * fine + 1) / fine
    nudge = 1e-6  # points exactly on the border of the cell belong to the cell
    inside = _inside(whole, np.clip(x, nudge, n[0] - nudge), np.clip(y, nudge, n[1] - nudge))
    a = np.vstack([p[:-1] for p in free])
    b = np.vstack([p[1:] for p in free])
    beside = np.array([[-n[0], 0.0], [0.0, 0.0], [n[0], 0.0]])
    a, b = (a + beside[:, None]).reshape(-1, 2), (b + beside[:, None]).reshape(-1, 2)
    at = np.stack(np.meshgrid(x, y, indexing="ij"), -1).reshape(-1, 2)
    nearest = cKDTree((a + b) / 2).query(at, k=2)[1]
    p, step = a[nearest], (b - a)[nearest]
    length = np.maximum((step**2).sum(-1), 1e-300)
    share = np.clip(((at[:, None] - p) * step).sum(-1) / length, 0, 1)
    away = np.sqrt(((at[:, None] - p - share[..., None] * step) ** 2).sum(-1)).min(1).reshape(inside.shape)
    table = np.where(inside, away, -away)

    def level(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        column = np.mod(np.ravel(x) / size[0], 1.0) * n[0] * fine
        row = np.clip(np.ravel(y) / size[1], 0.0, 1.0) * n[1] * fine
        return np.asarray(ndimage.map_coordinates(table, np.stack([column, row]), order=1)).reshape(np.shape(x))

    return level
