"""Read useful numbers from a stiffness matrix, and compare them with the limits that theory allows.

Matrices use the order 11, 22, 33, 23, 13, 12 (3D) or 11, 22, 12 (2D), with shear as the full change of angle.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from metareferee.errors import RefereeError


def upper_limits(density: float, youngs: float, poisson: float) -> tuple[float, float, float]:
    """Highest possible bulk, shear and Young's stiffness of an isotropic porous solid.

    Z. Hashin and S. Shtrikman, "A variational approach to the theory of the elastic behaviour of multiphase
    materials", Journal of the Mechanics and Physics of Solids 11 (1963) 127-140, for pores without stiffness.
    """
    if not 0 <= density <= 1:
        raise RefereeError("The relative density must lie between 0 and 1.", source="density")
    k, g, r = youngs / (3 * (1 - 2 * poisson)), youngs / (2 * (1 + poisson)), density
    bulk = 4 * g * k * r / (4 * g + 3 * k * (1 - r))
    shear = g * r * (9 * k + 8 * g) / (20 * g + 15 * k - 6 * (k + 2 * g) * r)
    return bulk, shear, 9 * bulk * shear / (3 * bulk + shear) if r else 0.0


def full_tensor(c: np.ndarray) -> np.ndarray:
    """The matrix written as a tensor with four indices."""
    d = {3: 2, 6: 3}[len(c)]
    pairs = {2: [(0, 0), (1, 1), (0, 1)], 3: [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]}[d]
    t = np.zeros((d,) * 4)
    for a, (i, j) in enumerate(pairs):
        for b, (k, m) in enumerate(pairs):
            for p, q in {(i, j), (j, i)}:
                for r, s in {(k, m), (m, k)}:
                    t[p, q, r, s] = c[a, b]
    return t


def turned(c: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """The stiffness matrix of the same material after turning it."""
    t = np.einsum("ia,jb,kc,ld,abcd->ijkl", rotation, rotation, rotation, rotation, full_tensor(c), optimize=True)
    pairs = {3: [(0, 0), (1, 1), (0, 1)], 6: [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]}[len(c)]
    return np.array([[t[i, j, k, m] for k, m in pairs] for i, j in pairs])


def along(c: np.ndarray, direction: np.ndarray) -> float:
    """Young's stiffness for a pull along one direction while all sides move freely."""
    n = np.asarray(direction, float)
    n = n / np.linalg.norm(n)
    s = np.linalg.inv(c)
    v = (
        np.array([n[0] ** 2, n[1] ** 2, n[0] * n[1]])
        if len(n) == 2
        else np.array([*(n**2), n[1] * n[2], n[0] * n[2], n[0] * n[1]])
    )
    return float(1 / (v @ s @ v))


def ball_directions(count: int = 2000) -> np.ndarray:
    """Evenly spread directions on half a ball (a spiral with the golden angle)."""
    i = np.arange(count) + 0.5
    z, turn = i / count, np.pi * (1 + 5**0.5) * i
    r = np.sqrt(1 - z**2)
    return np.stack([r * np.cos(turn), r * np.sin(turn), z], 1)


@dataclass(frozen=True)
class StiffnessFigures:
    """All stiffness values in MPa."""

    youngs_MPa: tuple[float, ...]
    shear_MPa: tuple[float, ...]
    poisson: dict[str, float]
    lowest_MPa: float
    highest_MPa: float
    average_youngs_MPa: float
    average_bulk_MPa: float
    average_shear_MPa: float
    anisotropy: float
    limit_share: float | None = None


def stiffness_figures(
    c: np.ndarray, density: float | None = None, youngs: float | None = None, poisson: float | None = None
) -> StiffnessFigures:
    """Directional and average stiffness. The averages are the mean of the Voigt and Reuss estimates (Hill).

    limit_share divides the average stiffness by the theoretical limit at the same density. Values above 1 are not
    possible for a design with equal stiffness in all directions, while single directions may exceed the limit.
    """
    c = np.asarray(c, float)
    s = np.linalg.inv(c)
    d = {3: 2, 6: 3}[len(c)]
    pairs = {2: [(0, 1)], 3: [(1, 2), (0, 2), (0, 1)]}[d]
    ratio = {f"{i + 1}{j + 1}": float(-s[i, j] / s[i, i]) for i in range(d) for j in range(d) if i != j}
    if d == 2:
        t = np.linspace(0, np.pi, 721)
        n = np.stack([np.cos(t), np.sin(t)], 1)
        v = np.stack([n[:, 0] ** 2, n[:, 1] ** 2, n[:, 0] * n[:, 1]], 1)
        kv, kr = c[:2, :2].sum() / 4, 1 / s[:2, :2].sum()
        gv = (c[0, 0] + c[1, 1] - 2 * c[0, 1]) / 8 + c[2, 2] / 2
        gr = 1 / ((s[0, 0] + s[1, 1] - 2 * s[0, 1]) / 2 + s[2, 2] / 2)
        k, g = (kv + kr) / 2, (gv + gr) / 2
        average = 4 * k * g / (k + g)
        spread = kv / kr + 2 * gv / gr - 3
    else:
        n = np.vstack([np.eye(3), ball_directions(), [[1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]]])
        n = n / np.linalg.norm(n, axis=1)[:, None]
        v = np.concatenate([n**2, n[:, [1]] * n[:, [2]], n[:, [0]] * n[:, [2]], n[:, [0]] * n[:, [1]]], 1)
        kv, kr = c[:3, :3].sum() / 9, 1 / s[:3, :3].sum()
        own, mixed = np.trace(c[:3, :3]), c[0, 1] + c[0, 2] + c[1, 2]
        gv = (own - mixed) / 15 + np.trace(c[3:, 3:]) / 5
        gr = 15 / (4 * np.trace(s[:3, :3]) - 4 * (s[0, 1] + s[0, 2] + s[1, 2]) + 3 * np.trace(s[3:, 3:]))
        k, g = (kv + kr) / 2, (gv + gr) / 2
        average = 9 * k * g / (3 * k + g)
        spread = kv / kr + 5 * gv / gr - 6  # universal anisotropy index, 0 for equal directions
    stiff = 1 / np.einsum("ni,ij,nj->n", v, s, v)
    share = None
    if d == 3 and density is not None and youngs is not None and poisson is not None:
        share = float(average / upper_limits(density, youngs, poisson)[2])
    return StiffnessFigures(
        tuple(float(1 / s[i, i]) for i in range(d)),
        tuple(float(1 / s[d + i, d + i]) for i in range(len(pairs))),
        ratio,
        float(stiff.min()),
        float(stiff.max()),
        float(average),
        float(k),
        float(g),
        float(spread),
        share,
    )


def matrix_error(c: np.ndarray, target: np.ndarray) -> float:
    """Distance between two stiffness tensors relative to the target: 0 is perfect, 1 is as bad as no stiffness.

    All 81 tensor entries count (16 in 2D), so turning both materials together does not change the value.
    """
    a, b = full_tensor(np.asarray(c, float)), full_tensor(np.asarray(target, float))
    return float(np.sqrt(((a - b) ** 2).sum() / (b**2).sum()))
