"""Can a chosen printer make the part at its real size?

Struts are judged by their exact thickness. All other shapes, and all gaps, are measured on a grid by
rolling a ball through the solid or through the empty space: parts that the ball cannot reach are thinner
than the ball. Short necks are found in another way, by shaving the solid until something breaks.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from metareferee.checks.report import FAIL, PASS, SKIP, WARN, Report
from metareferee.core.cards_in import Printer
from metareferee.core.design import Design, Grid, Struts, Surface
from metareferee.geometry.grids import euler_number, grid_pieces, touching_pieces
from metareferee.geometry.raster import to_grid
from metareferee.geometry.struts import clearance, normalise


def _wrap(a: np.ndarray, pad: int, periodic: tuple[bool, ...], outside: float | bool) -> np.ndarray:
    """Add a border taken from the neighbouring cells, or a fixed value where the cell does not repeat."""
    for axis in range(a.ndim):
        width = [(pad, pad) if k == axis else (0, 0) for k in range(a.ndim)]
        a = np.pad(a, width, mode="wrap") if periodic[axis] else np.pad(a, width, constant_values=outside)
    return a


def thinnest(filled: np.ndarray, size_mm: np.ndarray, periodic: tuple[bool, ...], limit: float = float("inf")) -> float:
    """Thickness of the thinnest part of a shape made of cubes. Infinite when nothing is empty, or when everything is.

    Think of a ball that just fits at some place. In a sharp corner it can grow quickly when it rolls a short
    way inwards. In a thin wall, a thin strut or a narrow neck it cannot grow, wherever it rolls nearby. The
    smallest ball that cannot grow gives the thinnest part. Wedges with an opening below about 25 degrees
    count as thin as well.

    The result is right to about one and a half cubes, and a smooth original can be a little thicker than its
    stand-in made of cubes. A neck that is shorter than about four cubes can be missed.
    Nothing thicker than `limit` is searched for, which saves time: a result equal to `limit` means "at least".
    """
    if filled.all() or not filled.any():
        return float("inf")
    n, step = np.array(filled.shape), float(size_mm.max())
    pad = int(min(n.max() // 2 + 1, limit / float(size_mm.min()) + 6))
    core = tuple(slice(pad, pad + k) for k in n)
    # the border of the solid lies half a cube before the centre of the next empty cube
    inner = (
        np.asarray(ndimage.distance_transform_edt(_wrap(filled, pad, periodic, False), sampling=size_mm))[core]
        - step / 2
    )
    radius = _wrap(inner, pad, periodic, -step)

    def near(places: np.ndarray, distance: float) -> np.ndarray:
        if not places.any():
            return np.zeros_like(places)
        return np.asarray(ndimage.distance_transform_edt(~places, sampling=size_mm) <= distance)

    for r in np.arange(step / 2, min(float(inner.max()), limit / 2) + step / 2, step / 2):
        roll = max(4 * step, r / 2)  # how far the ball may roll
        growth = 0.5 * step + 0.1 * roll
        stuck = (radius >= r) & (radius < r + step / 2)
        if stuck.any():
            stuck &= ~near(radius >= r + growth, roll)
        if stuck[core].any():
            only = np.zeros_like(stuck)
            only[core] = stuck[core]
            return float(min(2 * radius[near(only, growth + step / 2)].max(), limit))
    return float(min(2 * inner.max(), limit))


def narrowest_neck(
    filled: np.ndarray, size_mm: np.ndarray, periodic: tuple[bool, ...], limit: float = float("inf")
) -> float:
    """Width of the narrowest place that holds a shape together. Infinite if the shape has no such place.

    Think of shaving the shape evenly from all sides. For a while it only gets thinner. The first time that a piece
    falls into two, that a closed ring opens or that a wall gets a hole, the shape breaks at its narrowest place. This
    place can be as short as a single cube, and `thinnest` can miss it, because larger balls touch it from both sides.
    A loose end, such as a fin, holds nothing together and does not count here.

    Two parts that touch only at a corner count as joined, with the width zero. The result is right to about one cube.
    Nothing wider than `limit` is searched for, which saves time: a result equal to `limit` means "at least".
    """
    if filled.all() or not filled.any():
        return float("inf")
    fine = filled  # with two small cubes in the place of each cube, the middle of a wall always lies on a border
    for axis in range(filled.ndim):
        fine = np.repeat(fine, 2, axis)
    size, step = size_mm / 2, float(size_mm.max()) / 2
    n = np.array(fine.shape)
    pad = int(min(n.max() // 2 + 1, limit / float(size.min()) + 6))
    core = tuple(slice(pad, pad + k) for k in n)
    wide = ndimage.distance_transform_edt(_wrap(fine, pad, periodic, False), sampling=size)
    radius = np.asarray(wide)[core] - step / 2
    label, count = touching_pieces(fine, periodic)
    euler = euler_number(fine, periodic)
    for r in np.arange(step / 2, min(limit / 2, float(radius.max())) + step, step / 2):
        rest = radius >= r - 1e-9 * step
        new, now = touching_pieces(rest, periodic)
        family = np.unique(np.stack([label[rest], new[rest]]), axis=1)  # which new piece comes from which old one?
        gone = count - len(np.unique(family[0]))
        euler_now = euler_number(rest, periodic)
        # a piece without any ring that vanishes takes one away from the Euler number, and nothing else may change
        if now > count - gone or euler_now != euler - gone:
            return float(min(2 * (r - step / 2) + step, limit))
        if not now:
            return float("inf")
        label, count, euler = new, now, euler_now
    return float(limit)


def overhang(
    solid: np.ndarray, size_mm: float, axis: int, limit_deg: float, *, plate: bool = False
) -> tuple[float, float, int]:
    """Layer by layer from the bottom: which new places have nothing below them?

    plate: the lowest layer stands on the build plate. Otherwise it stands on the top of the next cell below.
    Returns the unsupported share of the solid, the longest bridge in millimetres and the number of islands
    that begin in mid-air. A place counts as supported when solid lies below it within the allowed slope.
    """
    a = np.moveaxis(solid, axis, -1)
    jump = 3  # compare layers that are three cubes apart
    r = jump * np.tan(np.radians(limit_deg))
    unsupported, longest, islands = 0, 0.0, 0
    for k in range(a.shape[-1]):
        here, below = a[..., k], a[..., k - jump] | (a[..., k - 1] & a[..., k - 2])
        if not here.any() or (plate and k < jump):
            continue
        wide = [np.pad(x, [(m, m) for m in x.shape], mode="wrap") for x in (here, below, a[..., k - 1])]
        near = ndimage.distance_transform_edt(~wide[1]) <= r + 1e-9 if wide[1].any() else np.zeros_like(wide[0])
        held, loose = wide[0] & near, wide[0] & ~near
        middle = tuple(slice(m, 2 * m) for m in here.shape)
        if not loose[middle].any():
            continue
        unsupported += int(loose[middle].sum())
        label, _ = ndimage.label(wide[0])
        attached = np.unique(label[held])
        begun = np.unique(label[wide[0] & wide[2]])  # these pieces already exist in the layer below
        first = np.setdiff1d(np.unique(label[middle][here]), np.append(attached, begun))
        islands += grid_pieces(np.isin(label[middle], first) & here)[1].count
        if held.any():
            straight = wide[0] & wide[1]
            gap = ndimage.distance_transform_edt(~(straight if straight.any() else held))
            free = loose & np.isin(label, attached)
            if free[middle].any():
                longest = max(longest, 2 * float(gap[middle][free[middle]].max()) * size_mm)
    return unsupported / max(int(solid.sum()), 1), longest, islands


def check_printability(design: Design, printer: Printer, *, grid: int = 64) -> Report:
    report = Report()
    source = "assumed, not measured" if printer.assumed else f"measured, {printer.source}"
    straight = np.allclose(design.cell_mm, np.diag(np.diag(design.cell_mm)))
    shape = design.shape
    solid = shape.solid if isinstance(shape, Grid) else to_grid(design, grid).solid
    size = np.linalg.norm(design.cell_mm, axis=1) / np.array(solid.shape)
    factors = [1.0]  # how much larger the cell must be made

    def compare(check: str, what: str, value: float, least: float, doubt: float = 0.0) -> None:
        """`doubt` is how much thicker the part may be than the measured value."""
        factors.append(least / value if value > 0 else float("inf"))
        verdict = PASS if value >= least else FAIL if value + doubt < least else WARN
        more = "at least " if doubt and value >= 2 * least else ""
        text = (
            f"The thinnest {what} is {more}{value:.3g} mm, and the printer '{printer.name}' "
            f"needs {least:.3g} mm ({source})."
        )
        if doubt:
            text += f" It was measured with cubes of {size.max():.3g} mm and may be up to {doubt:.2g} mm more."
        report.add(check, verdict, text, value, "mm")

    doubt = float(size.max()) * (1 if isinstance(shape, Grid) else 3)
    if isinstance(shape, Struts):
        compare("thinnest strut", "strut", 2 * float(shape.radius_mm.min()), printer.smallest_strut_mm)
    elif isinstance(shape, Surface):
        compare("thinnest wall", "wall", shape.wall_mm, printer.smallest_wall_mm)
    elif straight:
        least = printer.smallest_wall_mm
        wall = thinnest(solid, size, design.periodic, 2 * least)
        neck = narrowest_neck(solid, size, design.periodic, 2 * least)
        if np.isfinite(wall):
            compare("thinnest wall", "wall", wall, least, doubt)
            if neck < wall - size.max():
                compare("narrowest neck", "place that holds the part together", neck, least, doubt)
        else:
            report.add("thinnest wall", PASS, "The design has no holes, so it has no thin walls.")
    least = printer.smallest_gap_mm
    if isinstance(shape, Struts):
        gap = clearance(normalise(shape), design.cell_mm)
        if gap <= 0:
            report.add(
                "smallest gap",
                WARN,
                "Struts that share no joint overlap, so they will be joined in a print.",
                gap,
                "mm",
            )
        elif np.isfinite(gap):
            compare("smallest gap", "gap between two struts", gap, least)
    elif straight:
        gap = thinnest(~solid, size, design.periodic, 2 * least)
        if np.isfinite(gap):
            compare("smallest gap", "gap", gap, least, doubt)
    else:
        report.add("smallest gap", SKIP, "Gaps are only measured in cells with right angles.")

    if design.dim == 3:
        closed = int((grid_pieces(~solid, design.periodic)[1].rank == 0).sum())
        verdict = FAIL if closed and printer.needs_open_pockets else WARN if closed else PASS
        message = "Loose material can leave all hollow spaces."
        if closed:
            message = f"{closed} hollow spaces are closed on all sides, so loose resin or powder stays inside."
        report.add("open pockets", verdict, message, closed)
        _overhang(design, printer, solid, size, straight, report)
    factor = max(factors)
    if np.isfinite(factor):
        cell = float(np.linalg.norm(design.cell_mm, axis=1).min())
        message = "The design is thick enough at its present size."
        if factor > 1:
            message = f"The shortest cell edge must grow from {cell:.3g} mm to at least {cell * factor:.3g} mm."
        report.add("smallest cell", PASS if factor <= 1 else WARN, message, cell * factor, "mm")
    return report


def _overhang(
    design: Design, printer: Printer, solid: np.ndarray, size: np.ndarray, straight: bool, report: Report
) -> None:
    build = np.abs(np.array(printer.build_direction)) / np.linalg.norm(printer.build_direction)
    axis = int(np.argmax(build))
    if not straight or build[axis] < 1 - 1e-6 or size.max() > 1.02 * size.min():
        report.add("overhang", SKIP, "Overhangs are only measured in cells with right angles, built along one edge.")
        return
    plate = not design.periodic[axis]
    _, bridge, islands = overhang(solid, float(size.max()), axis, printer.steepest_overhang_deg, plate=plate)
    limit = printer.longest_bridge_mm
    if islands:
        message = f"{islands} parts begin in mid-air when the cell is built upwards. They need supports."
        report.add("overhang", WARN, message, islands)
    elif limit is not None and bridge > limit:
        message = f"The longest unsupported bridge is {bridge:.3g} mm and the printer spans {limit:.3g} mm."
        report.add("overhang", WARN, message, bridge, "mm")
    else:
        message = f"No part begins in mid-air. The longest unsupported bridge is {bridge:.3g} mm."
        report.add("overhang", PASS, message, bridge, "mm")
