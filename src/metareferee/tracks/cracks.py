"""Track F: at which compression could the solid begin to crack?

The crushing test treats the solid as endlessly tough. A real plastic breaks when it is stretched too far. This track
watches how far each place of the solid is stretched for good, and says when a certain amount of it has passed a limit.
The limit is the elongation at break, which the maker of a plastic states. The card lists several limits, so nobody has
to trust a value that we would have to invent.

This is a warning and no simulation of fracture. From the first cracks on, the real curve lies below the calculated one.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from metareferee.cards.card import Card
from metareferee.checks import Library, check_design
from metareferee.core.cards_in import Material, Printer, Recipe
from metareferee.core.design import Design
from metareferee.core.progress import tell
from metareferee.core.result import RawResult
from metareferee.engines.interface import get_engine
from metareferee.errors import UnsupportedError
from metareferee.metrics.curves import curve_error, grid, resample
from metareferee.tracks.crushing import curve, look_for_overlap


def run_cracks(
    design: Design,
    recipe: Recipe | None = None,
    printer: Printer | None = None,
    library: Library | None = None,
    *,
    material: str | None = None,
    quick: bool = False,
) -> tuple[Card, list[RawResult]]:
    """Crush a plane cell, watch how far its solid is stretched, and fill in a card.

    quick: only the coarser mesh. Such a card is never valid for a ranking.
    """
    recipe = recipe or Recipe.load("crack-cell-2d")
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
    if design.dim != 2:
        card.verdict, card.reasons = "failed", ["This track only knows plane cells so far."]
        return card, []
    engine = get_engine("native-crush")
    raw: list[RawResult] = []
    for across in recipe.settings["elements_across_wall"][: 1 if quick else None]:
        tell(f"Test {len(raw) + 1} of {design.name}: {across} elements across the thinnest wall.")
        raw.insert(0, engine.run(design, recipe, solid, across=across))
        if raw[0].outcome == "unsupported":
            break
    for r in raw:
        look_for_overlap(r)
        card.add_engine(r)
    judge(card, raw, recipe)
    if quick:
        card.notes.append("Quick run on a coarse mesh. It is not valid for a ranking.")
    return card, raw


def begins(r: RawResult, limit: float, share: float) -> float | None:
    """Compression at which this share of the solid has been stretched by more than the limit, or nothing."""
    stretched = r.history[f"stretched_{limit:g}"]
    over = np.flatnonzero(stretched > share)
    return float(r.history["strain"][over[0]]) if len(over) else None


def judge(card: Card, raw: list[RawResult], recipe: Recipe) -> None:
    rules, limits, main = recipe.settings, recipe.quality_limits, raw[0]
    if len(main.history.get("strain", ())) < 3:
        card.verdict, card.reasons = "failed", [main.reason or "The engine gave no curve."]
        return
    x, y = curve(main)
    end, share, main_limit = float(x[-1]), rules["cracked_share"], rules["main_limit"]
    found = [begins(main, limit, share) for limit in rules["watch"]]
    energy = [
        float(np.trapezoid(resample(x, y, grid(at)), grid(at))) if at else None
        for at in (v if v is not None else end for v in found)
    ]
    first = begins(main, main_limit, share)
    at = np.linspace(0, end, recipe.sampling_points)
    results: dict[str, Any] = {
        "relative_density": main.health["solid_share"],
        "crack_strain": first if first is not None else end,
        "break_strains": list(rules["watch"]),
        "cracks_from": found,
        "energy_until_cracks_MPa": energy,
        "strain_reached": end,
        "strain": at,
        "stress_MPa": resample(x, y, at),
    }
    card.results = results
    if first is None:
        card.notes.append(
            f"A solid that stretches by {main_limit:.0%} before it breaks would not crack in this test, which ended at "
            f"{end:.0%} strain."
        )
    card.notes.append(
        "This is a warning and no simulation of fracture. From the first cracks on, the real stress lies below the "
        "calculated curve. Look up the elongation at break of your own material, and remember that printed parts often "
        "break earlier than the solid material."
    )
    if len(raw) > 1 and len(raw[1].history.get("strain", ())) > 2:
        u, v = curve(raw[1])
        common = grid(min(end, float(u[-1])))
        distance = float(curve_error(resample(u, v, common), resample(x, y, common)))
        theirs = begins(raw[1], main_limit, share)
        gap = abs((theirs if theirs is not None else float(u[-1])) - results["crack_strain"])
        card.uncertainty = {"mesh_difference": distance, "numerical": distance, "crack_strain_difference": gap}
        if gap > limits["crack_strain_difference"]:
            card.reasons.append(f"With a coarser mesh, the first cracks come {gap:.0%} of the height earlier or later.")
        if distance > limits["mesh_difference"]:
            card.reasons.append("The curve still depends on the mesh by more than the recipe allows.")
    for name, text in (
        ("energy_account_error", "The energy account of the run does not close."),
        ("overlap_share", "Walls passed through each other."),
    ):
        if main.health.get(name, 0) > limits[name]:
            card.reasons.append(text)
    if main.outcome != "completed":
        card.reasons.append(f"The run ended early. {main.reason}")
    if card.reasons:
        card.verdict = "unresolved"
