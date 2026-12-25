"""Track T: how close does a design come to a wanted stress-strain curve?

The test is the crushing test of Track C. This module only compares the result with the wanted curve.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from metareferee.cards.card import Card
from metareferee.checks import Library
from metareferee.core.cards_in import Printer, Recipe, TargetSet
from metareferee.core.design import Design
from metareferee.core.result import RawResult
from metareferee.errors import RefereeError
from metareferee.metrics.curves import curve_error, mean_absolute, shape_error
from metareferee.tracks.crushing import curve, run_crushing


def run_target(
    design: Design,
    targets: TargetSet,
    name: str,
    printer: Printer | None = None,
    library: Library | None = None,
    *,
    quick: bool = False,
) -> tuple[Card, list[RawResult]]:
    """Crush one design with the recipe of a target set, and compare its curve with one of the wanted curves."""
    if name not in targets.curves:
        raise RefereeError(f"The set {targets.name} has no target called '{name}'.", source=name)
    recipe = Recipe.load(targets.recipe)
    if recipe.version != targets.recipe_version:
        raise RefereeError(
            f"The targets were made with version {targets.recipe_version} of the recipe {recipe.name}, but version "
            f"{recipe.version} is installed."
        )
    card, raw = run_crushing(design, recipe, printer, library, material=targets.material, quick=quick)
    card.recipe = {**card.recipe, "track": "T"}
    card.notes = [t.replace("Track C is experimental", "Track T is experimental") for t in card.notes]
    if card.results:
        strain, stress = curve(raw[0])  # the card holds fewer points, which would round off a sharp corner
        card.results |= {"target": f"{targets.name}/{name}", **compare(strain, stress, targets, name)}
    return card, raw


def compare(strain: np.ndarray, stress: np.ndarray, targets: TargetSet, name: str) -> dict[str, Any]:
    """The errors of a simulated curve.

    If the test ended before the last strain of the target, because all holes were closed, the last stress counts for
    the rest. The stress is then already far above that of any reasonable target.
    """
    wanted, own = targets.curves[name], np.interp(targets.strain, strain, stress)
    shape, scale = shape_error(own, wanted)
    return {
        "curve_error": curve_error(own, wanted),
        "shape_error": shape,
        "best_scale": scale,
        "average_distance_MPa": mean_absolute(own, wanted),
        "compared_until": float(targets.strain[-1]),
    }
