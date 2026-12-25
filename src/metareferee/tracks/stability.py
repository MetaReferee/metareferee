"""Track B: when does a lattice lose its stability, and does it buckle or yield first?"""

from __future__ import annotations

from typing import Any

from metareferee.cards.card import Card
from metareferee.checks import Library, check_design
from metareferee.core.cards_in import Material, Printer, Recipe
from metareferee.core.design import Design
from metareferee.core.progress import tell
from metareferee.core.result import RawResult
from metareferee.engines.stability import BeamStability, SheetStability
from metareferee.errors import UnsupportedError
from metareferee.tracks.references import best_textbook

SLENDER = 5.0
"""Beam theory only counts as a second opinion for struts that are at least so many diameters long."""


def run_stability(
    design: Design,
    recipe: Recipe | None = None,
    printer: Printer | None = None,
    library: Library | None = None,
    *,
    material: str | None = None,
    quick: bool = False,
) -> tuple[Card, list[RawResult]]:
    """Check one design, look for its first buckling pattern with every suitable method, and fill in a card.

    quick: only the coarser mesh. Such a card is never valid for a ranking.
    """
    recipe = recipe or Recipe.load("stability")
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
    sheets, beams = SheetStability(), BeamStability()
    if sheets.supports(design, recipe).ok:
        for across in recipe.settings["elements_across_wall"][: 1 if quick else None]:
            tell(f"Looking for the first pattern, with {across} elements across the thinnest wall.")
            raw.insert(0, sheets.run(design, recipe, solid, across=across))
    if beams.supports(design, recipe).ok:
        tell("Looking for the first pattern, with every strut as a slender beam.")
        raw.append(beams.run(design, recipe, solid))
    if not raw:
        card.verdict = "failed"
        card.reasons = [beams.supports(design, recipe).reason or sheets.supports(design, recipe).reason]
        return card, []
    for r in raw:
        card.add_engine(r)
    _judge(card, raw, recipe, solid)
    if quick:
        card.notes.append("Quick run on a coarse mesh. It is not valid for a ranking.")
    return card, raw


def _judge(card: Card, raw: list[RawResult], recipe: Recipe, solid: Material) -> None:
    good = [r for r in raw if r.ok]
    if not good:
        card.verdict, card.reasons = "failed", [r.reason for r in raw if r.reason]
        return
    main, h = good[0], good[0].health
    others = {r.engine: r for r in reversed(good[1:])}  # the finest of the other runs
    density = h.get("solid_share", card.design["relative_density"])
    strength, first = h["buckling_MPa"], "buckling"
    card.results = {
        "method": "walls of small elements" if main.engine == "sheet-stability" else "slender beams",
        "relative_density": density,
        **{k: h[k] for k in ("buckling_strain", "buckling_MPa", "pattern_cells", "block_cells", "block_buckling_MPa")},
    }
    if "yield_strain" in h:
        card.results |= {"yield_strain": h["yield_strain"], "yield_MPa": h["yield_strain"] * h["stiffness_MPa"]}
        if h["yield_strain"] < h["buckling_strain"]:
            strength, first = h["yield_strain"] * h["stiffness_MPa"], "yielding"
    card.results |= {"strength_MPa": strength, "first": first}
    doubt = card.uncertainty
    if main.engine == "sheet-stability":
        if "sheet-stability" in others:
            doubt["mesh_difference"] = abs(others["sheet-stability"].health["buckling_MPa"] / h["buckling_MPa"] - 1)
            doubt["numerical"] = doubt["mesh_difference"]
        slim = others.get("beam-stability")
        if slim is not None and slim.health["smallest_length_over_diameter"] >= SLENDER:
            doubt["method_difference"] = abs(slim.health["buckling_MPa"] / h["buckling_MPa"] - 1)
    else:
        doubt["numerical"] = recipe.settings["expected_error"] / h["smallest_length_over_diameter"]
        card.notes.append(
            "The struts count as slender beams without solid joints. Real joints have a size, which makes the struts "
            "shorter and a little stronger."
        )
    if doubt.get("numerical", 0) > recipe.quality_limits["numerical"]:
        card.verdict = "unresolved"
        thick = "The struts are too thick for the theory of slender beams."
        coarse = "A coarser mesh changes the result by more than the recipe allows."
        card.reasons.append(coarse if main.engine == "sheet-stability" else thick)
    _explain(card, h, first)
    best = best_textbook("stability", solid.name, "strength_MPa", density, plane=main.engine == "sheet-stability")
    if best is not None:
        card.results |= {"best_textbook": best.lattice, "share_of_best_textbook": strength / best.value}


def _explain(card: Card, h: dict[str, Any], first: str) -> None:
    """What the numbers mean, in words."""
    if first == "yielding":
        card.notes.append(
            f"The solid begins to bend for good at {100 * h['yield_strain']:.2g}% strain, before the walls could "
            f"buckle at {100 * h['buckling_strain']:.2g}%. The buckling stress is then only a number for comparison."
        )
    if h["buckling_strain"] > 0.1:
        card.notes.append(
            "The theory treats all movement before buckling as small. Above a strain of 10%, it is only a guide."
        )
    blocks = dict(zip(h["block_cells"], h["block_buckling_MPa"]))
    if 1 in blocks and h["buckling_MPa"] < 0.95 * blocks[1]:
        card.notes.append(
            f"A test of a single cell would miss this pattern: one cell buckles only at {blocks[1]:.3g} MPa, which is "
            f"{blocks[1] / h['buckling_MPa']:.1f} times as much."
        )
