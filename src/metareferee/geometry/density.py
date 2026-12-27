"""The same design with more or less material: all walls grow or shrink evenly until the density is right."""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.optimize import brentq

from metareferee.core.design import Design, Grid, Region, Struts, Surface
from metareferee.errors import DesignError, UnsupportedError
from metareferee.geometry.raster import filling, region_for_density, wall_for_density

FINE = {2: 256, 3: 96}
"""Pixels or cubes along the shorter side with which the density is counted."""


def _scaled(design: Design, factor: float) -> Design:
    s = design.shape
    assert isinstance(s, Struts)
    return design.with_shape(Struts(s.nodes_fraction, s.start, s.end, s.shift, s.radius_mm * factor))


def _distance(solid: np.ndarray, periodic: tuple[bool, ...]) -> np.ndarray:
    """Distance to the surface in pixels: above zero inside of the solid, below zero outside."""
    pad = [(n // 2 if p else 0,) * 2 for n, p in zip(solid.shape, periodic)]
    big = np.pad(solid, pad, mode="wrap")
    if big.all() or not big.any():
        raise DesignError("The picture is completely full or completely empty.", source="solid")
    d = ndimage.distance_transform_edt(big) - ndimage.distance_transform_edt(~big)
    return np.asarray(d[tuple(slice(a, a + n) for (a, _), n in zip(pad, solid.shape))])


def at_density(design: Design, density: float) -> Design:
    """A copy whose solid fills the given share of the cell.

    Struts change their radius by one common factor, surfaces their wall thickness, and filled regions the number at the
    end of their equation. In pictures, every surface moves
    by the same distance, on a finer grid of pixels. Thin walls of a picture can vanish when it gets lighter, so check
    the new design. Joints are counted only once.
    """
    if not 0 < density < 1:
        raise DesignError("The relative density must lie between 0 and 1.", source="density")
    s, n = design.shape, FINE[design.dim]
    if isinstance(s, Struts):
        share = lambda factor: float(filling(_scaled(design, factor), n).mean()) - density  # noqa: E731
        low, high = 1.0, 1.0
        while share(low) > 0:
            low /= 2
        while share(high) < 0:
            high *= 2
        return _scaled(design, float(brentq(share, low, high, xtol=1e-5)))
    if isinstance(s, Surface):
        return design.with_shape(Surface(s.equation, wall_for_density(s.equation, design.cell_mm, density, n)))
    if isinstance(s, Region):
        return design.with_shape(Region(region_for_density(s.equation, design.cell_mm, density, n)))
    if isinstance(s, Grid):
        solid = s.solid
        for axis in range(solid.ndim):
            solid = solid.repeat(max(1, -(-n // min(s.solid.shape))), axis)
        distance = _distance(solid, design.periodic)
        level = np.partition(distance.ravel(), -round(density * distance.size))[-round(density * distance.size)]
        return design.with_shape(Grid(distance >= level))
    raise UnsupportedError("The density of a triangle mesh cannot be changed.", source=design.name)
