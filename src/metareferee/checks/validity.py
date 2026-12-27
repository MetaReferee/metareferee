"""Does a design make sense as one solid part that repeats in space?

The same lattice can be written down in many ways. None of these checks depends on the order of the
nodes, on the direction of a strut, on struts that are listed twice, or on where the cell begins.
"""

from __future__ import annotations

import numpy as np

from metareferee.checks.report import FAIL, PASS, WARN, Report
from metareferee.core.design import Design, Grid, Mesh, Region, Struts, Surface
from metareferee.geometry.equations import Equation
from metareferee.geometry.grids import corner_contacts, grid_pieces
from metareferee.geometry.raster import to_grid
from metareferee.geometry.struts import Pieces, crossings, degrees, normalise, relative_density, strut_pieces

DENSITY_LIMIT = 0.02
"""Largest accepted difference between the stated and the calculated relative density."""


def check_validity(design: Design, *, grid: int = 64) -> Report:
    report = Report()
    shape = design.shape
    if isinstance(shape, Mesh) and not _closed(shape, report):
        return report
    if isinstance(shape, (Surface, Region)):
        ok = Equation.parse(shape.equation).repeats()
        report.add(
            "repeats",
            PASS if ok else FAIL,
            "The equation gives the same surface in the next cell."
            if ok
            else "The equation gives another surface in the next cell, so the cells do not fit together.",
        )
    if isinstance(shape, Struts):
        s = normalise(shape)
        _pieces(strut_pieces(s), design, report, "struts")
        loose = int((degrees(s) == 1).sum())
        report.add(
            "loose ends",
            WARN if loose else PASS,
            f"{loose} strut ends touch nothing. Such struts carry no load."
            if loose
            else "Every strut is held at both ends.",
            loose,
        )
        crossing = crossings(s, design.cell_mm)
        report.add(
            "clean shape",
            WARN if crossing else PASS,
            f"{crossing} pairs of struts cross without a joint in the "
            "file. A real part is joined there, so only the calculation with cubes is valid."
            if crossing
            else "Struts meet only at their joints.",
            crossing,
        )
        density, note = relative_density(s, design.cell_mm), " Overlap at the joints is not corrected."
    else:
        solid = shape.solid if isinstance(shape, Grid) else to_grid(design, grid).solid
        _, found = grid_pieces(solid, design.periodic)
        _pieces(found, design, report, "solid parts")
        _faces(solid, design, report)
        if isinstance(shape, Grid):
            touching = corner_contacts(solid)
            report.add(
                "clean shape",
                WARN if touching else PASS,
                f"The solid touches itself only at a corner in {touching} "
                "places. A print is either joined or separated there."
                if touching
                else "No parts touch only at a corner.",
                touching,
            )
        density, note = float(solid.mean()), ""
    _density(design, density, note, report)
    return report


def _pieces(found: Pieces, design: Design, report: Report, what: str) -> None:
    """One single piece after the cell is repeated, and a load path through it."""
    copies = max((int(i) for i, r in zip(found.index, found.rank) if r == design.dim), default=1)
    if found.count > 1:
        message = f"The {what} fall apart into {found.count} separate pieces."
    elif copies > 1:
        message = (
            f"The repeated cell forms {copies} networks that pass through each other without touching, "
            "although one single cell looks connected."
        )
    elif found.rank.min(initial=design.dim) < sum(design.periodic):
        message = "The cell is one single piece, but it does not hang together with all of its neighbours."
    else:
        message = "Everything is one single piece when the cell is repeated."
    ok = found.count == 1 and copies <= 1
    report.add("connected", PASS if ok else FAIL, message, found.count if found.count > 1 else copies)

    load = np.array(design.load_direction) / np.linalg.norm(design.load_direction)
    runs = [loops @ design.cell_mm for loops in found.loops if len(loops)]
    carries = any(beside(load, r) < 1e-6 for r in runs)
    if carries:
        message = "The solid runs through the cell along the load."
    elif any(np.abs(r @ load).max() > 1e-9 * np.linalg.norm(design.cell_mm) for r in runs):
        message = "The solid only runs at an angle to the load, so it tilts to the side and carries nothing."
    else:
        message = "No part of the solid runs through the cell along the load, so it carries nothing."
    report.add("carries load", PASS if carries else FAIL, message)
    blind = [
        a + 1
        for a in range(design.dim)
        if design.periodic[a] and not any(found.endless(k, a) for k in range(found.count))
    ]
    if blind and carries:
        report.add(
            "load paths",
            WARN,
            f"Nothing runs through the cell along direction {' and '.join(map(str, blind))}. "
            "The part falls apart when it is pulled that way.",
            len(blind),
        )
    elif carries and np.linalg.matrix_rank(np.vstack(runs)) < sum(design.periodic):
        report.add("load paths", WARN, "The solid consists of bands that nothing holds together sideways.", 1)


def beside(direction: np.ndarray, runs: np.ndarray) -> float:
    """Length of the part of a direction that lies outside of the directions in which a piece goes on without end.

    A bar that runs at an angle to the load has no resistance: it turns, and the sides of the part move freely. So the
    load must lie within the directions of one piece. A piece that goes on in all directions always fulfils this.
    """
    q = np.linalg.qr(runs.T)[0]
    return float(np.linalg.norm(direction - q @ (q.T @ direction)))


def carries_load(solid: np.ndarray) -> bool:
    """Quick check for a square picture that repeats: can it carry a load along its second direction?"""
    loops = [r for r in grid_pieces(solid)[1].loops if len(r)]
    return any(beside(np.array([0.0, 1.0]), r.astype(float)) < 1e-6 for r in loops)


def _faces(solid: np.ndarray, design: Design, report: Report) -> None:
    """How much solid on one face of the cell meets a hole on the opposite face?

    A flat wall that ends exactly at the border is no fault. Then the same jump from solid to hole also appears at the
    other side of the wall, inside the cell. So only a jump that is larger than all jumps inside is suspicious.
    """
    worst, odd = 0.0, False
    for a in range(solid.ndim):
        if design.periodic[a]:
            layers = np.moveaxis(solid, a, 0).reshape(solid.shape[a], -1)
            after = np.roll(layers, -1, 0)  # the layer that follows; behind the last one comes the first one again
            either = (layers | after).sum(1)
            jump = np.divide((layers ^ after).sum(1), either, out=np.zeros(len(layers)), where=either > 0)
            worst = max(worst, float(jump[-1]))
            odd |= bool(jump[-1] > 0.5 and jump[-1] > 1.1 * jump[:-1].max(initial=0))
    report.add(
        "faces match",
        WARN if odd else PASS,
        f"On opposite faces, {worst:.0%} of the solid area meets a hole "
        "at the worst pair of faces." + (" The cells probably do not fit together." if odd else ""),
        worst,
    )


def _density(design: Design, density: float, note: str, report: Report) -> None:
    stated = design.stated.get("relative_density")
    if stated is None:
        report.add("density", PASS, f"The calculated relative density is {density:.4f}.{note}", density)
        return
    off = abs(density - stated) / max(abs(stated), 1e-12)
    text = f"The calculated relative density is {density:.4f} and the file states {stated:.4f}.{note}"
    if off > DENSITY_LIMIT:
        report.add("density", WARN, f"{text} The difference is {off:.1%}, so the calculated value is used.", density)
    else:
        report.add("density", PASS, text, density)


def _closed(mesh: Mesh, report: Report) -> bool:
    """Every edge of a closed surface belongs to exactly two triangles that run through it in opposite directions."""
    t = mesh.triangles
    edges = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    key = edges[:, 0] * (int(t.max()) + 1) + edges[:, 1]
    back = edges[:, 1] * (int(t.max()) + 1) + edges[:, 0]
    once = len(np.unique(key)) == len(key)
    ok = once and np.isin(back, key).all()
    if not ok:
        open_edges = int((~np.isin(back, key)).sum())
        report.add(
            "closed surface",
            FAIL,
            f"The surface has holes or triangles that point the wrong way ({open_edges} edges "
            "have no partner), so inside and outside cannot be told apart.",
            open_edges,
        )
        return False
    report.add("closed surface", PASS, "The surface is closed.")
    return True
