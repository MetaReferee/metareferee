"""Lattices from equations: thin walls along the surface where an equation equals zero, or one filled side of it."""

from __future__ import annotations

import pathlib

import numpy as np

from metareferee.core.design import Design, Region, Surface
from metareferee.errors import DesignError, FileError
from metareferee.geometry.equations import Equation
from metareferee.geometry.raster import region_for_density, wall_for_density

NAMED = {
    "primitive": "cos(x) + cos(y) + cos(z)",
    "gyroid": "sin(x)*cos(y) + sin(y)*cos(z) + sin(z)*cos(x)",
    "diamond": "cos(x)*cos(y)*cos(z) - sin(x)*sin(y)*sin(z)",
    "iwp": "2*(cos(x)*cos(y) + cos(y)*cos(z) + cos(z)*cos(x)) - (cos(2*x) + cos(2*y) + cos(2*z))",
    "neovius": "3*(cos(x) + cos(y) + cos(z)) + 4*cos(x)*cos(y)*cos(z)",
    "frd": "4*cos(x)*cos(y)*cos(z) - (cos(2*x)*cos(2*y) + cos(2*y)*cos(2*z) + cos(2*z)*cos(2*x))",
}
"""Well-known surfaces, written as sums of waves. One cell is one full turn of x, y and z."""


def region_design(equation: str, *, cell_mm: float = 10.0, density: float | None = None, name: str = "") -> Design:
    """The filled space where a named surface or an equation is above zero.

    With a density, a number is taken away from the equation until the wanted share of the cell is solid. To fill the
    other side of a surface, put a minus in front of the equation.
    """
    text = NAMED.get(equation.strip().lower(), equation)
    parsed, cell = _repeating(text), np.eye(3) * float(cell_mm)
    text = parsed.text if density is None else region_for_density(parsed.text, cell, density)
    return Design(name or equation.strip()[:60], Region(text), cell)


def _repeating(text: str) -> Equation:
    parsed = Equation.parse(text)
    if not parsed.repeats():
        raise DesignError(
            "The surface does not repeat after one cell.",
            source="equation",
            advice="Use x, y and z only inside sin and cos, with whole numbers in front of them.",
        )
    return parsed


def surface_design(
    equation: str, *, cell_mm: float = 10.0, density: float | None = None, wall_mm: float | None = None, name: str = ""
) -> Design:
    """A wall around a named surface or around the zero surface of an equation.

    Give either the wall thickness or the wanted density. DiffuMeta designs use a density of 0.1.
    """
    if (density is None) == (wall_mm is None):
        raise DesignError(
            "Exactly one of density and wall_mm is needed.", source="equation", advice="For example: --density 0.1"
        )
    text = NAMED.get(equation.strip().lower(), equation)
    parsed = _repeating(text)
    cell = np.eye(3) * float(cell_mm)
    wall = wall_for_density(text, cell, density) if wall_mm is None and density is not None else float(wall_mm or 0)
    return Design(name or equation.strip()[:60], Surface(parsed.text, wall), cell)


def read_equation_file(
    path: str | pathlib.Path,
    *,
    line: int = 0,
    cell_mm: float = 10.0,
    density: float | None = None,
    wall_mm: float | None = None,
    filled: bool = False,
) -> Design:
    """Read one equation from a text file with one equation per line. filled: a solid side instead of a thin wall."""
    path = pathlib.Path(path)
    try:
        if path.stat().st_size > 50_000_000:
            raise FileError("The text file is too large.", source=str(path))
        lines = [t for t in path.read_text(encoding="utf-8").splitlines() if t.strip()]
    except (OSError, UnicodeDecodeError) as problem:
        raise FileError(f"The file cannot be read: {problem}.", source=str(path)) from None
    if not 0 <= line < len(lines):
        raise FileError(
            f"The file has {len(lines)} equations and no line {line}. Lines are counted from 0.", source=str(path)
        )
    text, title = lines[line], f"{path.stem} line {line}"
    if filled and wall_mm is not None:
        raise DesignError("A filled side has no wall thickness.", source=str(path), advice="Use a density instead.")
    if filled:
        design = region_design(text, cell_mm=cell_mm, density=density, name=title)
    else:
        design = surface_design(text, cell_mm=cell_mm, density=density, wall_mm=wall_mm, name=title)
    design.origin["file"] = path.name
    return design
