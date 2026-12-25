"""The virtual tests. Each track has a recipe file in metareferee/data/recipes and a module here."""

from __future__ import annotations

from metareferee.cards.card import Card
from metareferee.checks import Library
from metareferee.core.cards_in import Printer, Recipe
from metareferee.core.design import Design
from metareferee.core.result import RawResult
from metareferee.errors import UnsupportedError

TRACKS = {
    "L (stiffness)": "L",
    "B (buckling)": "B",
    "C (crushing)": "C",
    "D (stiffness of imperfect copies)": "D",
    "E (energy of plane cells)": "E",
    "F (first cracks)": "F",
    "G (graded parts)": "G",
    "R (reuse after crushing)": "R",
    "S (cells that a real block needs)": "S",
    "W (blocked vibrations)": "W",
}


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
    if track == "B":
        from metareferee.tracks.stability import run_stability

        return run_stability(design, recipe, printer, library, material=material, quick=quick)
    if track == "E":
        from metareferee.tracks.energy import run_energy

        return run_energy(design, recipe, printer, library, material=material, quick=quick)
    if track == "F":
        from metareferee.tracks.cracks import run_cracks

        return run_cracks(design, recipe, printer, library, material=material, quick=quick)
    if track == "G":
        from metareferee.tracks.graded import run_graded

        return run_graded(design, recipe, printer, library, material=material, quick=quick)
    if track == "R":
        from metareferee.tracks.reuse import run_reuse

        return run_reuse(design, recipe, printer, library, material=material, quick=quick)
    if track == "S":
        from metareferee.tracks.size import run_size

        return run_size(design, recipe, printer, library, material=material, quick=quick)
    if track == "W":
        from metareferee.tracks.waves import run_waves

        return run_waves(design, recipe, printer, library, material=material, quick=quick)
    raise UnsupportedError(f"Track {track} does not exist yet.", advice=f"Available: {', '.join(TRACKS)}.")
