"""Numbers that describe a plane cell and take only a moment: its shape, its stiffness and when its walls bend or yield.

The fast guesser gets them together with the picture of the cell. They help it with cells that differ from all cells of
its training, because the laws of mechanics hold there as well.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy import ndimage

from metareferee.core.cards_in import Material
from metareferee.engines.modes import _Squeezed
from metareferee.geometry.quads import pixel_mesh

SHAPE = (
    "solid share",
    *(f"thickness of the walls, {q}" for q in ("half of the solid is thinner", "nine tenths are thinner", "thickest")),
    *(f"width of the holes, {q}" for q in ("half of the space is narrower", "nine tenths are narrower", "widest")),
    "solid share of the emptiest layer across the load",
    "difference between these layers",
    "solid share of the fullest column along the load",
    "difference between these columns",
    *(f"strength of the slow wave {k}" for k in ("1 0", "0 1", "1 1", "2 0", "0 2", "2 1", "1 2", "2 2")),
    "longest straight run along the load",
    "share of the columns that run straight through",
    "run of the best tenth of the columns",
    "longest straight run across the load",
    "share of the layers that run straight through",
    "surface across the load",
    "surface along the load",
)
WAVES = ((0, 0), (1, 0), (0, 1), (1, 1))
"""Buckling patterns that are tried, in halves of a swing from one cell to the next, sideways and along the load."""
SHARES = (0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
LOAD = (
    "stiffness along the load",
    *(f"buckling stress of the pattern {a} {b}" for a, b in WAVES),
    *(f"stress in the walls that {q:.0%} of the solid stay below" for q in SHARES),
)
FEWEST = 0.05
"""Squares with less solid than this count as empty in the quick calculation."""


def _runs(solid: np.ndarray) -> np.ndarray:
    """Longest unbroken run of solid in each row of a picture that repeats, as a share of the cell."""
    n = solid.shape[1]
    twice = np.concatenate([solid, solid], axis=1)
    now, best = np.zeros(len(solid)), np.zeros(len(solid))
    for k in range(2 * n):
        now = np.where(twice[:, k], now + 1, 0)
        best = np.maximum(best, now)
    return np.asarray(np.minimum(best, n) / n)


def shape_numbers(solid: np.ndarray) -> np.ndarray:
    """One value for each entry of SHAPE. The picture repeats, and the load runs along its second direction."""
    n = len(solid)
    wide, middle = np.pad(solid, n // 2, mode="wrap"), (slice(n // 2, -(n // 2)),) * 2
    inside = ndimage.distance_transform_edt(wide)[middle] / n
    outside = ndimage.distance_transform_edt(~wide)[middle] / n
    layers, columns = solid.mean(0), solid.mean(1)
    power = np.abs(np.fft.fft2(solid - solid.mean())) ** 2 / solid.size**2
    slow = [power[1, 0], power[0, 1], power[1, 1] + power[1, -1], power[2, 0], power[0, 2],
            power[2, 1] + power[2, -1], power[1, 2] + power[1, -2], power[2, 2] + power[2, -2]]  # fmt: skip
    along, across = _runs(solid), _runs(solid.T)
    parts = [
        solid.mean(), *np.quantile(inside[solid], [0.5, 0.9, 1]), *np.quantile(outside[~solid], [0.5, 0.9, 1]),
        layers.min(), layers.std(), columns.max(), columns.std(), *np.sqrt(slow),
        along.max(), (along > 0.9).mean(), np.quantile(along, 0.9), across.max(), (across > 0.9).mean(),
        (solid ^ np.roll(solid, 1, 0)).mean(), (solid ^ np.roll(solid, 1, 1)).mean(),
    ]  # fmt: skip
    return np.array(parts, float)


def load_numbers(solid: np.ndarray, material: Material, pixels: int = 96) -> np.ndarray:
    """One value for each entry of LOAD, all in MPa except for the last ones, which are shares of the average stress.

    The cell becomes a mesh of `pixels` x `pixels` squares. If only a part of a square is solid, it counts as a thinner
    sheet. Larger squares are quicker, but they can close a narrow gap, and then a soft cell seems to be 17 times as
    stiff as it is. So the guesser uses every pixel of its pictures.
    """
    step = len(solid) // pixels
    share = solid[: step * pixels, : step * pixels].reshape(pixels, step, pixels, step).mean((1, 3))
    there = share > FEWEST
    mesh = pixel_mesh(there, np.ones(2))
    cell = _Squeezed(mesh, material.lame_MPa, material.shear_MPa, True, 0.95, share[there])
    out = [cell.stress]
    for a, b in WAVES:
        out.append(cell.wave((Fraction(a, 2), Fraction(b, 2)), exact=0.01) * cell.stress)
    stress = cell.mises.mean(1)
    order = np.argsort(stress)
    passed = np.cumsum(share[there][order]) / share[there].sum()
    return np.array(out + list(np.interp(SHARES, passed, stress[order]) / cell.stress), float)


def for_network(shape: np.ndarray, load: np.ndarray) -> np.ndarray:
    """The numbers in the form in which the network gets them. Stresses count by their order of magnitude."""
    k = 1 + len(WAVES)
    return np.concatenate([
        shape, np.log(np.clip(load[:k], 1e-3, 1e4)), np.log(np.clip(np.abs(load[k:]), 0, 1e3) + 0.02)])  # fmt: skip
