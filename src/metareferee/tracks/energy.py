"""Track E: how much energy does a cell take in, compared with the best textbook lattice of the same weight?

The test is the crushing test of Track C. The energy is counted up to the strain at which the cell works most
efficiently, because behind this point the stress rises steeply and hurts what the cell should protect. If its holes are
still open when the test ends, the whole test counts.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from metareferee.cards.card import Card
from metareferee.checks import Library
from metareferee.core.cards_in import Printer, Recipe
from metareferee.core.design import Design
from metareferee.core.result import RawResult
from metareferee.errors import RefereeError
from metareferee.tracks.crushing import run_crushing
from metareferee.tracks.references import best_textbook

FIGURE = "useful_energy_MPa"


def run_energy(
    design: Design,
    recipe: Recipe | None = None,
    printer: Printer | None = None,
    library: Library | None = None,
    *,
    material: str | None = None,
    quick: bool = False,
) -> tuple[Card, list[RawResult]]:
    """Crush one design as in Track C, and compare its energy with the textbook lattices."""
    recipe = recipe or Recipe.load("energy-cell-2d")
    wanted = recipe.settings["crushing"]
    test = Recipe.load(wanted["recipe"])
    if test.version != wanted["version"]:
        raise RefereeError(
            f"Track E needs version {wanted['version']} of the recipe {test.name}, but version {test.version} is here."
        )
    card, raw = run_crushing(design, test, printer, library, material=material, quick=quick)
    card.recipe = {
        "name": recipe.name, "track": recipe.track, "version": recipe.version, "status": recipe.status,
        "fingerprint": recipe.fingerprint,
    }  # fmt: skip
    card.notes = [t.replace("Track C is experimental", "Track E is experimental") for t in card.notes]
    if card.results:
        judge(card, recipe, test.name)
    return card, raw


def energy_of_the_whole_test(results: dict[str, Any], until: float) -> float | None:
    """The area below the curve up to the strain at which every test ends, if the curve comes so far."""
    x, y = (np.asarray(results.get(k, ()), float) for k in ("strain", "stress_MPa"))
    if not len(x) or x[-1] < until - 1e-3:
        return None
    end = min(until, float(x[-1]))
    keep = x < end
    return float(np.trapezoid(np.append(y[keep], np.interp(end, x, y)), np.append(x[keep], end)))


def judge(card: Card, recipe: Recipe, test: str) -> None:
    """Add the comparison with the textbook lattices to a card with crushing results."""
    density, energy = card.results["relative_density"], card.results.get(FIGURE)
    if energy is None:
        until = recipe.settings["count_until"]
        energy = energy_of_the_whole_test(card.results, until)
        if energy is None:
            card.verdict = "unresolved" if card.verdict == "scored" else card.verdict
            card.reasons.append("The test stopped before the holes closed, so the energy is not known.")
            return
        card.results[FIGURE] = energy
        card.notes.append(
            f"The holes are still open at a strain of {until:.0%}, where the test ends. All of its energy counts."
        )
    near = min(recipe.settings["densities"], key=lambda d: abs(d - density))
    if abs(density / near - 1) > recipe.settings["density_tolerance"]:
        allowed = ", ".join(f"{100 * d:g}%" for d in recipe.settings["densities"])
        card.notes.append(
            f"The relative density is {100 * density:.1f}%. A ranking only takes designs with {allowed}. The command "
            "'metareferee density' makes the walls of a design thinner or thicker."
        )
    if card.uncertainty.get("numerical", 0) > recipe.quality_limits["numerical"] and card.verdict == "scored":
        card.verdict = "unresolved"
        card.reasons.append("The numerical uncertainty is larger than the recipe allows.")
    best = best_textbook(test, card.material, FIGURE, density, plane=True)
    if best is None:
        card.notes.append("No textbook lattice was calculated near this density, so there is no comparison.")
        return
    card.results |= {"best_textbook": best.lattice, "energy_of_best_textbook_MPa": best.value,
                     "energy_share": energy / best.value}  # fmt: skip
