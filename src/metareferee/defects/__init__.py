"""Imperfect copies of a design, because no real part is as perfect as its drawing."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from metareferee.core.design import Design, Struts
from metareferee.errors import DesignError
from metareferee.geometry.quads import Level

THINNEST = 0.2
"""No strut becomes thinner than this share of its planned thickness."""


@dataclass(frozen=True)
class Flaws:
    """How imperfect the copies are. All values are shares, so they fit every size.

    thickness: spread (standard deviation) of the thickness, divided by the mean thickness
    joints:    spread of the position of each joint along every axis, divided by the mean strut length
    missing:   chance of each strut to be missing
    """

    thickness: float = 0.0
    joints: float = 0.0
    missing: float = 0.0

    def __post_init__(self) -> None:
        if not (0 <= self.thickness <= 0.5 and 0 <= self.joints <= 0.3 and 0 <= self.missing <= 0.5):
            raise DesignError("The flaws are negative or too large.", source="flaws")


def tiled(design: Design, copies: tuple[int, ...]) -> Design:
    """Several copies of a strut cell side by side, as one larger repeating cell."""
    s = design.shape
    if not isinstance(s, Struts):
        raise DesignError("Only strut designs can be put together this way.", source=design.name)
    n = np.array(copies)
    if len(n) != s.dim or n.min() < 1:
        raise DesignError(f"One whole number per direction is needed, not {copies}.", source="copies")
    cells = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, s.dim)
    place = np.concatenate([[1], np.cumprod(n[::-1])[:-1]])[::-1]  # number of the cell with a given position
    count = len(s.nodes_fraction)
    there = cells[:, None] + s.shift[None]
    inside = there % n
    shape = Struts(
        ((s.nodes_fraction[None] + cells[:, None]) / n).reshape(-1, s.dim),
        (s.start[None] + count * np.arange(len(cells))[:, None]).ravel(),
        (s.end[None] + count * (inside @ place)).ravel(),
        ((there - inside) // n).reshape(-1, s.dim),
        np.tile(s.radius_mm, len(cells)),
    )
    return replace(design, shape=shape, cell_mm=design.cell_mm * n[:, None])


def flawed_struts(design: Design, flaws: Flaws, seed: int) -> Design:
    """A copy with struts of uneven thickness, with joints out of place and with missing struts."""
    s, rng = design.shape, np.random.default_rng(seed)
    if not isinstance(s, Struts):
        raise DesignError("This kind of flaw needs a design made of struts.", source=design.name)
    # all random numbers are always drawn, so that two sizes of flaws give the same pattern with another strength
    thicker = rng.normal(size=len(s.start))
    moved = rng.normal(size=s.nodes_fraction.shape)
    order = rng.random(len(s.start))
    radius = s.radius_mm * np.maximum(1 + flaws.thickness * thicker, THINNEST)
    length = float(np.linalg.norm(s.vectors_mm(design.cell_mm), axis=1).mean())
    nodes = s.nodes_fraction + flaws.joints * length * moved @ np.linalg.inv(design.cell_mm)
    # each strut has its own chance, so small lattices lose the same share as large ones on average
    keep = order >= flaws.missing
    keep[np.argmax(order)] = True  # a design needs at least one strut
    return design.with_shape(Struts(nodes, s.start[keep], s.end[keep], s.shift[keep], radius[keep]))


def flawed_outline(level: Level, size: np.ndarray, spread_mm: float, length_mm: float, seed: int) -> Level:
    """Move the outline of a plane cell in and out by a smooth random distance.

    spread_mm: standard deviation of the distance. A wall has two sides, so its thickness changes by about 1.4 times
               this value.
    length_mm: distance along the outline over which the shift changes.
    """
    size = np.asarray(size, float)
    rng = np.random.default_rng(seed)
    most = np.maximum(1, np.ceil(3 * size / (2 * np.pi * length_mm))).astype(int)
    k = np.stack(np.meshgrid(np.arange(-most[0], most[0] + 1), np.arange(-most[1], most[1] + 1), indexing="ij"), -1)
    k = k.reshape(-1, 2)
    k = k[(k[:, 0] > 0) | ((k[:, 0] == 0) & (k[:, 1] > 0))]  # one of each pair of opposite waves
    waves = 2 * np.pi * k / size
    weight = np.exp(-0.25 * (length_mm**2) * (waves**2).sum(1))
    part = rng.normal(size=(2, len(k))) * weight
    part *= spread_mm / np.sqrt((weight**2).sum())
    tiny = 1e-4 * float(size.min())

    def moved(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        phase = np.ravel(x)[:, None] * waves[:, 0] + np.ravel(y)[:, None] * waves[:, 1]
        shift = (part[0] * np.cos(phase) + part[1] * np.sin(phase)).sum(1).reshape(np.shape(x))
        steep = np.hypot(level(x + tiny, y) - level(x - tiny, y), level(x, y + tiny) - level(x, y - tiny)) / (2 * tiny)
        return np.asarray(level(x, y) + shift * np.maximum(steep, 1e-12))

    return moved
