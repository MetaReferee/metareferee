"""Turn any design into a grid of filled and empty squares or cubes.

A cube counts as solid when its centre lies inside the material. The grid follows the cell, so the cubes
of a slanted cell are slanted too.
"""

from __future__ import annotations

import numpy as np

from metareferee.core.design import Design, Grid, Mesh, Region, Struts, Surface
from metareferee.errors import DesignError, UnsupportedError
from metareferee.geometry.equations import Equation

MAX_CELLS = 400**3


def centres(shape: tuple[int, ...]) -> list[np.ndarray]:
    """Centres of the grid cells as fractions, one array per direction, ready to broadcast."""
    out = []
    for axis, n in enumerate(shape):
        out.append(((np.arange(n) + 0.5) / n).reshape([-1 if a == axis else 1 for a in range(len(shape))]))
    return out


def grid_shape(cell_mm: np.ndarray, n: int) -> tuple[int, ...]:
    """Use n cubes along the shortest side and proportionally more along longer sides."""
    length = np.linalg.norm(cell_mm, axis=1)
    return tuple(int(v) for v in np.maximum(1, np.rint(n * length / length.min())))


def to_grid(design: Design, n: int | tuple[int, ...]) -> Grid:
    shape = grid_shape(design.cell_mm, n) if isinstance(n, int) else tuple(n)
    if len(shape) != design.dim:
        raise DesignError(f"A {design.dim}D design needs {design.dim} grid sizes.", source="grid")
    if np.prod(shape, dtype=float) > MAX_CELLS:
        raise UnsupportedError(
            f"A grid of {shape} is larger than the limit of {MAX_CELLS:,} cubes.", advice="Choose a coarser grid."
        )
    s = design.shape
    if isinstance(s, Struts):
        solid = _struts(s, design.cell_mm, shape)
    elif isinstance(s, Grid):
        solid = _resample(s.solid, shape)
    elif isinstance(s, Surface):
        solid = _surface(s, design.cell_mm, shape)
    elif isinstance(s, Region):
        solid = region_distance(s.equation, design.cell_mm, shape) < 0
    else:
        solid = _mesh(s, design.cell_mm, shape)
    if not solid.any():
        raise DesignError(
            "At this grid size no cube lies inside the material.",
            source=design.name,
            advice="Use a finer grid or thicker struts and walls.",
        )
    return Grid(solid)


def strut_distance(s: Struts, cell: np.ndarray, shape: tuple[int, ...], reach_mm: float) -> np.ndarray:
    """Distance from every cube centre to the surface of the nearest strut, below zero inside the material.

    Values are exact up to `reach_mm` outside a strut and infinite further away.
    """
    out = np.full(shape, np.inf)
    n = np.array(shape)
    # how far one millimetre reaches in fractions of the cell, for each repeat direction
    per_mm = np.linalg.norm(np.linalg.inv(cell), axis=0)
    first = s.nodes_fraction[s.start]
    last = s.nodes_fraction[s.end] + s.shift
    for a, b, r in zip(first, last, s.radius_mm):
        low = np.floor((np.minimum(a, b) - (r + reach_mm) * per_mm) * n - 0.5).astype(int)
        high = np.ceil((np.maximum(a, b) + (r + reach_mm) * per_mm) * n - 0.5).astype(int)
        index = [np.arange(lo, hi + 1) for lo, hi in zip(low, high)]
        fractions = np.stack(np.meshgrid(*[(i + 0.5) / k for i, k in zip(index, n)], indexing="ij"), -1)
        p = (fractions - a) @ cell
        v = (b - a) @ cell
        t = np.clip(p @ v / (v @ v), 0, 1)[..., None]
        distance = np.sqrt(((p - t * v) ** 2).sum(-1)) - r
        near = np.nonzero(distance <= reach_mm)
        np.minimum.at(out, tuple(i[w] % k for i, w, k in zip(index, near, shape)), distance[near])
    return out


def _struts(s: Struts, cell: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    return np.asarray(strut_distance(s, cell, shape, 0.0) <= 0)


def _resample(solid: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    if solid.shape == shape:
        return solid.copy()
    index = [np.minimum(((np.arange(m) + 0.5) / m * k).astype(int), k - 1) for m, k in zip(shape, solid.shape)]
    return solid[np.ix_(*index)]


def _surface_distance(equation: str, cell: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Distance from every cube centre to the zero surface, estimated from the value and its slope there."""
    e = Equation.parse(equation)
    angle = [2 * np.pi * c for c in centres(shape)]
    slope = np.stack(np.broadcast_arrays(*e.gradient(*angle)), -1) * 2 * np.pi @ np.linalg.inv(cell).T
    distance = np.abs(e.value(*angle)) / np.maximum(np.sqrt((slope**2).sum(-1)), 1e-12)
    return np.broadcast_to(distance, shape)


def region_distance(equation: str, cell: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """The same with a sign: below zero where the equation is above zero, which is inside of a filled region."""
    value = Equation.parse(equation).value(*[2 * np.pi * c for c in centres(shape)])
    return np.asarray(-np.sign(np.broadcast_to(value, shape)) * _surface_distance(equation, cell, shape))


def _surface(s: Surface, cell: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    return np.asarray(_surface_distance(s.equation, cell, shape) <= 0.5 * s.wall_mm)


def filling(design: Design, n: int) -> np.ndarray:
    """Share of each cube that is solid, between 0 and 1.

    This changes much less than `to_grid` when a shape moves by a fraction of a cube, so it suits comparisons.
    """
    s, shape = design.shape, grid_shape(design.cell_mm, n)
    size = float(np.linalg.norm(design.cell_mm, axis=1).max() / max(shape))
    if isinstance(s, Grid):
        return s.solid.astype(float)
    if isinstance(s, Struts):
        return np.clip(0.5 - strut_distance(s, design.cell_mm, shape, size) / size, 0, 1)
    if isinstance(s, Surface):
        return np.clip(0.5 - (_surface_distance(s.equation, design.cell_mm, shape) - 0.5 * s.wall_mm) / size, 0, 1)
    if isinstance(s, Region):
        return np.clip(0.5 - region_distance(s.equation, design.cell_mm, shape) / size, 0, 1)
    fine = _mesh(s, design.cell_mm, tuple(2 * k for k in shape)).astype(float)
    return fine.reshape([v for k in shape for v in (k, 2)]).mean(axis=(1, 3, 5))


def wall_for_density(equation: str, cell_mm: np.ndarray, density: float, n: int = 64) -> float:
    """Wall thickness in millimetres that gives a surface design the wanted relative density."""
    if not 0 < density < 1:
        raise DesignError("The relative density must lie between 0 and 1.", source="density")
    distance = _surface_distance(equation, cell_mm, grid_shape(cell_mm, n))
    return float(2 * np.quantile(distance, density))


def region_for_density(equation: str, cell_mm: np.ndarray, density: float, n: int = 64) -> str:
    """The same equation minus a number, so that it is above zero in the wanted share of the cell."""
    if not 0 < density < 1:
        raise DesignError("The relative density must lie between 0 and 1.", source="density")
    shape = grid_shape(cell_mm, n)
    value = np.broadcast_to(Equation.parse(equation).value(*[2 * np.pi * c for c in centres(shape)]), shape)
    level = float(np.quantile(value, 1 - density))
    return f"{equation} {'-' if level >= 0 else '+'} {abs(level):.6g}"


def _mesh(m: Mesh, cell: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Fill a closed mesh by counting how often a line along the third direction crosses its surface."""
    corners = (m.vertices_mm @ np.linalg.inv(cell))[m.triangles]
    if corners.min() < -1e-6 or corners.max() > 1 + 1e-6:
        raise DesignError(
            "The mesh sticks out of its cell.",
            source="vertices_mm",
            advice="Cut the part at the cell faces, or enlarge the cell.",
        )
    nx, ny, nz = shape
    crossings = np.zeros((nx, ny, nz + 1), int)
    # a tiny shift keeps the lines away from edges and corners of the triangles
    x, y = (np.arange(nx) + 0.5) / nx + 1.234e-9, (np.arange(ny) + 0.5) / ny + 2.345e-9
    for a, b, c in corners:
        area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(area) < 1e-18:
            continue
        i0, i1 = np.searchsorted(x, [min(a[0], b[0], c[0]), max(a[0], b[0], c[0])])
        j0, j1 = np.searchsorted(y, [min(a[1], b[1], c[1]), max(a[1], b[1], c[1])])
        if i0 == i1 or j0 == j1:
            continue
        px, py = x[i0:i1, None], y[None, j0:j1]
        u = ((px - a[0]) * (c[1] - a[1]) - (py - a[1]) * (c[0] - a[0])) / area
        v = ((b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0])) / area
        hit = (u >= 0) & (v >= 0) & (u + v <= 1)
        z = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2])
        k = np.clip(np.ceil(z * nz - 0.5).astype(int), 0, nz)
        i, j = np.nonzero(hit)
        np.add.at(crossings, (i + i0, j + j0, k[i, j]), 1)
    return np.cumsum(crossings, axis=2)[:, :, :nz] % 2 == 1


def relative_density(design: Design, n: int = 64) -> float:
    """Share of the cell that is solid, with overlaps at strut nodes counted only once."""
    return float(to_grid(design, n).solid.mean())
