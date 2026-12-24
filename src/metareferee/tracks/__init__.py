"""The virtual tests. Each track has a recipe file in metareferee/data/recipes and a module here."""

from __future__ import annotations

from metareferee.cards.card import Card
from metareferee.checks import Library
from metareferee.core.cards_in import Printer, Recipe
from metareferee.core.design import Design
from metareferee.core.result import RawResult
from metareferee.errors import UnsupportedError


def run_track(
    track: str,
    design: Design,
    *,
    recipe: Recipe | None = None,
    printer: Printer | None = None,
    library: Library | None = None,
    material: str | None = None,
    quick: bool = False,
) -> tuple[Card, list[RawResult]]:
    """Test one design in one track. Returns the card and the raw results of every engine run."""
    if track == "L":
        from metareferee.tracks.stiffness import run_stiffness

        return run_stiffness(design, recipe, printer, library, quick=quick)
    if track == "C":
        from metareferee.tracks.crushing import run_crushing

        return run_crushing(design, recipe, printer, library, material=material, quick=quick)
    if track == "D":
        from metareferee.tracks.tolerance import run_tolerance

        return run_tolerance(design, recipe, printer, library, quick=quick)
    raise UnsupportedError(
        f"Track {track} does not exist yet.",
        advice="Available: L (stiffness), C (crushing of plane cells) and D (stiffness of imperfect copies).",
    )
