"""Track W: which vibrations does a lattice block, and how strongly?"""

from __future__ import annotations

import numpy as np

from metareferee.cards.card import Card
from metareferee.checks import Library, check_design
from metareferee.core.cards_in import Material, Printer, Recipe
from metareferee.core.design import Design
from metareferee.core.progress import tell
from metareferee.core.result import RawResult
from metareferee.engines.waves import BeamWaves, SheetWaves
from metareferee.errors import UnsupportedError

SLENDER = 5.0
"""Beams only count as a second opinion for struts that are at least so many diameters long."""


def run_waves(
    design: Design,
    recipe: Recipe | None = None,
    printer: Printer | None = None,
    library: Library | None = None,
    *,
    material: str | None = None,
    quick: bool = False,
) -> tuple[Card, list[RawResult]]:
    """Check one design, look for blocked frequencies with every suitable method, and fill in a card.

    quick: only the coarser mesh. Such a card is never valid for a ranking.
    """
    recipe = recipe or Recipe.load("waves")
    chosen = material or recipe.materials[0]
    if chosen not in recipe.materials:
        raise UnsupportedError(
            f"The recipe does not use the material '{chosen}'.", advice=f"Choose from: {', '.join(recipe.materials)}."
        )
    solid = Material.load(chosen)
    report = check_design(design, printer, library)
    card = Card.begin(design, recipe, solid, report, printer)
    if not report.ok:
        return card, []
    raw: list[RawResult] = []
    sheets, beams = SheetWaves(), BeamWaves()
    if sheets.supports(design, recipe).ok:
        for across in recipe.settings["elements_across_wall"][: 1 if quick else None]:
            tell(f"Looking for blocked frequencies, with {across} elements across the thinnest wall.")
            raw.insert(0, sheets.run(design, recipe, solid, across=across))
    if beams.supports(design, recipe).ok:
        tell("Looking for blocked frequencies, with every strut as a slender beam.")
        raw.append(beams.run(design, recipe, solid))
    if not raw:
        card.verdict = "failed"
        card.reasons = [beams.supports(design, recipe).reason or sheets.supports(design, recipe).reason]
        return card, []
    for r in raw:
        card.add_engine(r)
    _judge(card, raw, recipe)
    if quick:
        card.notes.append("Quick run on a coarse mesh. It is not valid for a ranking.")
    return card, raw


def width(gap: list[float]) -> float:
    """Width of a range of frequencies, divided by its middle."""
    return 2 * (gap[1] - gap[0]) / (gap[1] + gap[0])


def missed(gap: list[float], others: list[list[float]]) -> float:
    """Largest distance between the ends of a range and those of the most similar one in another run, over its middle.

    Without any similar range, the whole width of the range is in doubt.
    """
    middle = 0.5 * (gap[0] + gap[1])
    away = [max(abs(gap[0] - o[0]), abs(gap[1] - o[1])) / middle for o in others]
    return min([*away, width(gap)])


def _judge(card: Card, raw: list[RawResult], recipe: Recipe) -> None:
    good = [r for r in raw if r.ok]
    if not good:
        card.verdict, card.reasons = "failed", [r.reason for r in raw if r.reason]
        return
    main, h = good[0], good[0].health
    others = {r.engine: r.health for r in reversed(good[1:])}  # the finest of the other runs
    gaps, top = h["blocked"], h["highest_frequency"]
    card.results = {
        "method": "walls of small elements" if main.engine == "sheet-waves" else "slender beams",
        "relative_density": h.get("solid_share", card.design["relative_density"]),
        "blocked_width": width(gaps[0]) if gaps else 0.0,
        "blocked_from": gaps[0][0] if gaps else None,
        "blocked_to": gaps[0][1] if gaps else None,
        "blocked_ranges": gaps,
        "blocked_along_load": h["blocked_along_load"],
        "searched_up_to": top,
        "line": main.history["line"][:, -1],
        "line_frequency": main.history["line_frequency"],
    }
    if gaps:
        card.results["weakening_dB"] = float(-20 * np.log10(max(h["decay_per_cell"], 1e-15)))
    doubt = card.uncertainty
    if main.engine == "sheet-waves":
        if "sheet-waves" in others:
            doubt["mesh_difference"] = _difference(gaps, others["sheet-waves"]["blocked"])
            doubt["numerical"] = doubt["mesh_difference"]
        slim = others.get("beam-waves")
        if slim is not None and slim["smallest_length_over_diameter"] >= SLENDER:
            doubt["method_difference"] = _difference(gaps, slim["blocked"])
    else:
        doubt["numerical"] = recipe.settings["expected_error"] / h["smallest_length_over_diameter"]
        card.notes.append(
            "The struts count as slender beams without solid joints. Real joints are stiff and heavy, which moves the "
            "blocked range."
        )
    if doubt.get("numerical", 0) > recipe.quality_limits["numerical"]:
        card.verdict = "unresolved"
        coarse = "A coarser mesh changes the blocked range by more than the recipe allows."
        thick = "The struts are too thick for the theory of slender beams."
        card.reasons.append(coarse if main.engine == "sheet-waves" else thick)
    if not gaps:
        card.notes.append(
            f"No frequency up to {top:.3g} is blocked in every direction. The search ends there, because only the "
            f"{main.settings['bands']} slowest vibrations of each wave are calculated."
        )
    elif gaps[0][1] > top:
        card.notes.append("The blocked range could end earlier, because it reaches the end of the search.")


def _difference(mine: list[list[float]], theirs: list[list[float]]) -> float:
    """How much the widest blocked range of one run differs from that of another run."""
    if mine:
        return missed(mine[0], theirs)
    return width(theirs[0]) if theirs else 0.0
