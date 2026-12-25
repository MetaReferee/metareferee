"""Track G: does a part whose layers have different densities take in more energy than an even part of the same weight?

A packaging designer allows a certain stress, for example the one that a fragile object can bear. The better part takes
in more energy before this stress is exceeded. An even part is best for one stress only. A graded part collapses layer
by layer, so it is useful over a wider range.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from metareferee.cards.card import Card
from metareferee.checks import Library, check_design
from metareferee.core.cards_in import Material, Printer, Recipe
from metareferee.core.design import Design, Grid
from metareferee.core.progress import tell
from metareferee.core.result import RawResult
from metareferee.engines.interface import get_engine
from metareferee.engines.native.engine import upright, wall_thickness
from metareferee.errors import DesignError, UnsupportedError
from metareferee.geometry.density import at_density
from metareferee.geometry.raster import filling, to_grid
from metareferee.metrics.curves import grid, resample
from metareferee.metrics.energy import energy_figures
from metareferee.tracks.crushing import curve, look_for_overlap


def layered(design: Design, shares: list[float], columns: int, pixels: int) -> Design:
    """A part made of layers of the same cell. Each layer has its own density, as a share of that of the design.

    The first number belongs to the lowest layer. Sideways, the part goes on without end.
    """
    cell = upright(design)
    average, layers = float(filling(cell, 256).mean()), []
    for share in shares:
        if not 0 < share * average < 1:
            raise DesignError(f"A layer cannot have {share * average:.0%} of solid.", source="layers")
        layers.append(to_grid(cell if share == 1 else at_density(cell, share * average), pixels).solid)
    solid = np.tile(np.concatenate(layers, axis=1), (columns, 1))
    size = np.diag(cell.cell_mm) * [columns, len(shares)]
    return Design(f"{design.name}, {len(shares)} layers", Grid(solid), np.diag(size), load_direction=(0.0, 1.0))


def run_graded(
    design: Design,
    recipe: Recipe | None = None,
    printer: Printer | None = None,
    library: Library | None = None,
    *,
    material: str | None = None,
    quick: bool = False,
) -> tuple[Card, list[RawResult]]:
    """Crush an even part and a graded part of the same weight between two plates, and compare their energy.

    quick: with half as many layers. Such a card is never valid for a ranking.
    """
    recipe = recipe or Recipe.load("graded-cell-2d")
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
    rules, engine = recipe.settings, get_engine("native-crush")
    shares = list(rules["layers"])
    if quick:
        shares = shares[:: max(1, len(shares) - 1)]  # the lightest and the heaviest layer
    if abs(np.mean(shares) - 1) > 1e-6:
        raise UnsupportedError("The shares of the layers must have an average of 1, or the weight changes.")
    raw: list[RawResult] = []
    thin = min(shares) * wall_thickness(upright(design))  # elements that fit into the thinnest layer, for both parts
    for name, layers in (("even", [1.0] * len(shares)), ("graded", shares)):
        try:
            part = layered(design, layers, rules["columns"], rules["pixels"])
        except (DesignError, UnsupportedError) as problem:
            card.verdict, card.reasons = "failed", [f"The {name} part cannot be made: {problem}"]
            return card, raw
        tell(f"Test {len(raw) + 1} of 2 of {design.name}: the {name} part with {len(shares)} layers.")
        side, own = float(np.diag(part.cell_mm).min()), float(np.diag(design.cell_mm).min())
        element = max(thin / rules["elements_across_wall"][0], rules["smallest_element"] * own) / side
        raw.append(engine.run(part, recipe, solid, cells=[1, 1], element_share=element, smallest_element=element))
        raw[-1].settings["shown_as"] = f"{name} part"
        look_for_overlap(raw[-1])
        card.add_engine(raw[-1])
    judge(card, raw, shares, recipe)
    if quick:
        card.notes.append("Quick run with two layers only. It is not valid for a ranking.")
    return card, raw


def energy_below(x: np.ndarray, y: np.ndarray, limit: float) -> float:
    """Work per volume that the part takes up before the stress exceeds the limit for the first time."""
    over = np.flatnonzero(y > limit)
    if not len(over):
        return float(np.trapezoid(y, x))
    k = int(over[0])
    if k == 0:
        return 0.0
    end = x[k - 1] + (limit - y[k - 1]) / (y[k] - y[k - 1]) * (x[k] - x[k - 1])
    return float(np.trapezoid(np.append(y[:k], limit), np.append(x[:k], end)))


def judge(card: Card, raw: list[RawResult], shares: list[float], recipe: Recipe) -> None:
    even, graded = raw
    for name, r in (("even", even), ("graded", graded)):
        if len(r.history.get("strain", ())) < 3:
            card.verdict, card.reasons = "failed", [r.reason or f"The engine gave no curve for the {name} part."]
            return
    (x, y), (u, v) = curve(even), curve(graded)
    end = min(float(x[-1]), float(u[-1]))
    at = grid(end)
    y, v = resample(x, y, at), resample(u, v, at)
    weights = even.health["solid_share"], graded.health["solid_share"]
    v_same = v * weights[0] / weights[1]  # the pictures of both parts differ by a pixel here and there
    figures = energy_figures(at, y)
    height = figures.plateau_MPa or float(np.trapezoid(y, at) / end)
    needed = 1.05 * max(figures.first_peak_MPa or 0.0, height)
    """With this allowed stress, the even part collapses completely. It is the best case for the even part."""
    limits = [round(f, 2) for f in recipe.settings["allowed_stresses"]]
    gains: list[float | None] = []
    for f in limits:
        a, b = energy_below(at, y, f * height), energy_below(at, v_same, f * height)
        gains.append(b / a if a > 0 else None)
    results: dict[str, Any] = {
        "relative_density": weights[0],
        "layers": shares,
        "gain_fair": energy_below(at, v_same, needed) / energy_below(at, y, needed),
        "allowed_MPa": needed,
        "gain_total": float(np.trapezoid(v_same, at) / np.trapezoid(y, at)),
        "allowed_stresses": limits,
        "gains": gains,
        "even_height_MPa": height,
        "compared_until": end,
        "strain": at,
        "stress_MPa": v,
        "even_stress_MPa": y,
    }
    card.results = results
    better = [f for f, g in zip(limits, gains) if g and g > 1.05]
    card.notes.append(
        f"The graded part takes in more energy than the even one for {len(better)} of {len(limits)} allowed stresses. "
        "Each stress is given as a multiple of the average stress of the even part between 20% and 40% strain."
    )
    card.notes.append(
        "Both parts stand between two plates to which their ends are glued, and go on sideways without end."
    )
    limit = recipe.quality_limits["energy_account_error"]
    for name, r in (("even", even), ("graded", graded)):
        if r.health.get("energy_account_error", 0) > limit:
            card.reasons.append(f"The energy account of the {name} part does not close.")
        if r.outcome != "completed" and end < 0.4:
            card.reasons.append(f"The test of the {name} part ended early. {r.reason}")
    if abs(weights[1] / weights[0] - 1) > 0.03:
        card.reasons.append(f"The two parts differ by {weights[1] / weights[0] - 1:+.0%} in weight.")
    if card.reasons:
        card.verdict = "unresolved"
