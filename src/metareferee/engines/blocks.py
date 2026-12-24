"""Average stiffness of any shape, built from small squares (2D) or cubes (3D).

The solid cubes are linked at their corners, and the cell is linked to its own copies on all sides. For
each kind of average strain, the program finds the corner movements that bring all forces into balance.

The large system of equations is solved step by step (conjugate gradients). Each step is guided by the
answer for a completely filled cell, which fast Fourier transforms give at once. This keeps the number of
steps low even for fine grids.
"""

from __future__ import annotations

import itertools
import time
from typing import Any

import numpy as np
from scipy import fft

from metareferee import __version__
from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Grid
from metareferee.core.result import RawResult
from metareferee.engines.beams import PAIRS, unit_strains
from metareferee.engines.interface import Budget, CaseResult, Support
from metareferee.errors import RefereeError
from metareferee.geometry.raster import to_grid


def _corners(d: int) -> np.ndarray:
    return np.array(list(itertools.product((0, 1), repeat=d)))


def elastic_matrix(youngs: float, poisson: float, d: int) -> np.ndarray:
    """Stiffness of the solid itself. In 2D the block is long in the third direction (plane strain)."""
    la = youngs * poisson / ((1 + poisson) * (1 - 2 * poisson))
    mu = youngs / (2 * (1 + poisson))
    n = len(PAIRS[d])
    c = np.zeros((n, n))
    c[:d, :d] = la
    c[range(d), range(d)] += 2 * mu
    c[range(d, n), range(d, n)] = mu
    return c


def element_matrix(edge_mm: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stiffness matrix of one cube, corner positions, and corner movements for each unit strain.

    edge_mm holds the edge vectors of the cube as rows, so slanted cells work as well.
    """
    d = len(edge_mm)
    corners = _corners(d)
    inverse, volume = np.linalg.inv(edge_mm), abs(np.linalg.det(edge_mm))
    k = np.zeros((d * 2**d, d * 2**d))
    for point in itertools.product((0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3)), repeat=d):
        weight = np.where(corners == 1, point, 1 - np.array(point))
        slope = np.zeros((2**d, d))
        for a in range(d):
            others = np.prod(np.delete(weight, a, axis=1), axis=1)
            slope[:, a] = np.where(corners[:, a] == 1, 1.0, -1.0) * others
        slope = slope @ inverse.T  # change per millimetre
        b = np.zeros((len(PAIRS[d]), d * 2**d))
        for row, (i, j) in enumerate(PAIRS[d]):
            b[row, i::d] += slope[:, j]
            if i != j:
                b[row, j::d] += slope[:, i]
        k += b.T @ c @ b * volume / 2**d
    position = corners @ edge_mm
    movement = np.einsum("kij,nj->kni", unit_strains(d), position).reshape(len(PAIRS[d]), -1)
    return k, position, movement


class _Cell:
    """The linked cubes of one cell, with fast ways to apply the stiffness and the guide."""

    def __init__(self, solid: np.ndarray, k: np.ndarray) -> None:
        self.d, self.shape, self.k = solid.ndim, solid.shape, k
        d, corners = self.d, _corners(solid.ndim)
        cubes = np.argwhere(solid)
        nodes = (cubes[:, None, :] + corners[None]) % np.array(self.shape)
        flat = np.ravel_multi_index(tuple(np.moveaxis(nodes, -1, 0)), self.shape)
        self.used, inverse = np.unique(flat.ravel(), return_inverse=True)
        self.count = d * len(self.used)
        self.dof = (d * inverse.reshape(flat.shape)[..., None] + np.arange(d)).reshape(len(cubes), -1)
        self._guide = self._filled_cell(corners)

    def _filled_cell(self, corners: np.ndarray) -> np.ndarray:
        """For every wave, the inverse stiffness of a cell without holes."""
        d = self.d
        waves = [2 * np.pi * fft.fftfreq(n) for n in self.shape[:-1]] + [2 * np.pi * fft.rfftfreq(self.shape[-1])]
        grid = np.stack(np.meshgrid(*waves, indexing="ij"), -1)
        turn = np.exp(1j * grid @ corners.T)  # (..., corners)
        blocks = self.k.reshape(2**d, d, 2**d, d)
        symbol = np.einsum("...a,aibj,...b->...ij", turn.conj(), blocks, turn, optimize=True)
        zero = (0,) * d
        symbol[zero] = np.eye(d)
        out = np.linalg.inv(symbol)
        out[zero] = 0  # a shift of the whole cell costs nothing
        return out

    def apply(self, u: np.ndarray) -> np.ndarray:
        return np.bincount(self.dof.ravel(), weights=(u[self.dof] @ self.k).ravel(), minlength=self.count)

    def guide(self, r: np.ndarray) -> np.ndarray:
        d = self.d
        full = np.zeros((int(np.prod(self.shape)), d))
        full[self.used] = r.reshape(-1, d)
        axes = tuple(range(d))
        hat = fft.rfftn(full.reshape(*self.shape, d), axes=axes)
        hat = np.einsum("...ij,...j->...i", self._guide, hat)
        back = fft.irfftn(hat, s=self.shape, axes=axes).reshape(-1, d)
        out: np.ndarray = back[self.used].ravel()
        return out


def _balance(cell: _Cell, b: np.ndarray, scale: float, tolerance: float, limit: int) -> tuple[np.ndarray, int]:
    """Conjugate gradients with the filled cell as a guide.

    `scale` is the size of the forces inside the cubes. Remaining forces that are only rounding errors of
    that size mean that everything is already in balance, as in a cell without holes.
    """
    u = np.zeros_like(b)
    r = b.copy()
    size = np.linalg.norm(b)
    if size <= 1e-12 * scale:
        return u, 0
    z = cell.guide(r)
    p, rz = z.copy(), r @ z
    for step in range(1, limit + 1):
        kp = cell.apply(p)
        pkp = p @ kp
        if pkp <= 0:  # only a free shift is left, so the balance is reached
            return u, step
        a = rz / pkp
        u += a * p
        r -= a * kp
        if np.linalg.norm(r) < tolerance * size:
            return u, step
        z = cell.guide(r)
        rz, old = r @ z, rz
        p = z + rz / old * p
    raise RefereeError(
        f"The stiffness calculation did not settle within {limit} steps.",
        advice="Check that the solid is connected, or choose another grid size.",
    )


def block_stiffness(
    solid: np.ndarray,
    cell_mm: np.ndarray,
    youngs: float = 1.0,
    poisson: float = 0.3,
    *,
    tolerance: float = 1e-8,
    limit: int = 5000,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Average stiffness matrix of a cell made of squares or cubes, and the number of steps it took."""
    d = solid.ndim
    edge = np.asarray(cell_mm, float) / np.array(solid.shape)[:, None]
    c = elastic_matrix(youngs, poisson, d)
    k, _, movement = element_matrix(edge, c)
    cell = _Cell(solid, k)
    steps, response = [], []
    for u0 in movement:
        inside = k @ u0
        force = np.bincount(cell.dof.ravel(), weights=np.tile(inside, len(cell.dof)), minlength=cell.count)
        u, used = _balance(cell, -force, float(np.linalg.norm(inside)) * len(cell.dof) ** 0.5, tolerance, limit)
        steps.append(used)
        response.append(u[cell.dof] + u0)
    n = len(movement)
    out = np.zeros((n, n))
    pushed = [w @ k for w in response]
    for i in range(n):
        for j in range(i, n):
            out[i, j] = out[j, i] = float((pushed[i] * response[j]).sum())
    return out / abs(np.linalg.det(cell_mm)), {"steps": steps, "cubes": int(solid.sum()), "unknowns": cell.count}


class BlockStiffness:
    """Track L, method 2: any shape, built from cubes."""

    name = "block-stiffness"
    version = __version__

    def supports(self, design: Design, recipe: Recipe) -> Support:
        if recipe.test != "stiffness":
            return Support(False, "This engine only calculates stiffness for small deformation.")
        if not all(design.periodic):
            return Support(False, "This engine needs a cell that repeats in every direction.")
        return Support(True)

    def run(
        self, design: Design, recipe: Recipe, material: Material, budget: Budget | None = None, **options: Any
    ) -> RawResult:
        from metareferee.core.fingerprint import exact_fingerprint

        began = time.perf_counter()
        result = RawResult(
            exact_fingerprint(design),
            recipe.fingerprint,
            self.name,
            self.version,
            "unsupported",
            material=material.name,
        )
        support = self.supports(design, recipe)
        if not support.ok:
            result.reason = support.reason
            return result
        settings: dict[str, Any] = {}
        settings |= {
            "grid": recipe.settings.get("grid", {}).get("standard", 40),
            "tolerance": recipe.settings.get("grid", {}).get("tolerance", 1e-8),
        } | options
        grid = (
            design.shape
            if isinstance(design.shape, Grid) and "grid" not in options
            else to_grid(design, settings["grid"])
        )
        settings["grid"] = list(grid.solid.shape)
        result.settings = settings
        youngs, poisson = material.small_strain
        try:
            c, info = block_stiffness(grid.solid, design.cell_mm, youngs, poisson, tolerance=settings["tolerance"])
        except RefereeError as problem:
            result.outcome, result.reason = "failed", problem.problem
            return result
        result.outcome, result.stiffness_MPa = "completed", c
        result.health = {"solid_share": float(grid.solid.mean()), **info}
        result.steps, result.seconds = int(sum(info["steps"])), time.perf_counter() - began
        return result

    def self_test(self) -> list[CaseResult]:
        """Reference cases of Appendix A1 and A2 that cubes can answer."""
        out: list[CaseResult] = []
        c, _ = block_stiffness(np.ones((3, 3, 3), bool), np.eye(3))
        for name, value, right in (
            ("C11", c[0, 0], 1.3461538462),
            ("C12", c[0, 1], 0.5769230769),
            ("C44", c[3, 3], 0.3846153846),
        ):
            out.append(CaseResult(f"solid block: {name}", float(value), right, 1e-8))
        x = (np.arange(20) + 0.5) / 20 - 0.5
        a, b, e = np.meshgrid(x**2, x**2, x**2, indexing="ij")
        solid = (b + e <= 0.0225) | (a + e <= 0.0225) | (a + b <= 0.0225)
        c, _ = block_stiffness(solid, np.eye(3))
        for name, value, right in (
            ("C11", c[0, 0], 0.09010711),
            ("C12", c[0, 1], 0.00816346),
            ("C44", c[3, 3], 0.00517149),
        ):
            out.append(CaseResult(f"three crossing cylinders, 20 cubes: {name}", float(value), right, 2e-6))
        return out
