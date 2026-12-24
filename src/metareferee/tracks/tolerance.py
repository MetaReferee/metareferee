"""Track D: how much of its stiffness does a lattice keep when it is printed imperfectly?"""

from __future__ import annotations

import time

import numpy as np

from metareferee.cards.card import Card
from metareferee.checks import Library, check_design
from metareferee.core.cards_in import Material, Printer, Recipe
from metareferee.core.design import Design, Struts
from metareferee.core.fingerprint import exact_fingerprint
from metareferee.core.result import RawResult
from metareferee.defects import Flaws, flawed_struts, tiled
from metareferee.engines.beams import BeamStiffness, lattice_stiffness
from metareferee.errors import UnsupportedError
from metareferee.metrics.stiffness import stiffness_figures


def run_tolerance(
    design: Design,
    recipe: Recipe | None = None,
    printer: Printer | None = None,
    library: Library | None = None,
    *,
    quick: bool = False,
) -> tuple[Card, list[RawResult]]:
    """Calculate the stiffness of many imperfect copies of a strut lattice with beams."""
    recipe = recipe or Recipe.load("tolerance-stiffness")
    if not isinstance(design.shape, Struts):
        raise UnsupportedError("Track D needs a design made of struts so far.", source=design.name)
    material = Material.load(recipe.materials[0])
    report = check_design(design, printer, library)
    card = Card.begin(design, recipe, material, report, printer)
    if not report.ok:
        return card, []
    began, rules = time.perf_counter(), recipe.settings
    block = tiled(design, (rules["cells"],) * design.dim)
    flaws, number = Flaws(**rules["flaws"]), rules["quick_copies" if quick else "copies"]

    def average(d: Design) -> float:
        assert isinstance(d.shape, Struts)
        c = lattice_stiffness(d.shape, d.cell_mm, *material.small_strain, beams=rules["struts"]["beams"])
        try:
            return stiffness_figures(0.5 * (c + c.T)).average_youngs_MPa
        except np.linalg.LinAlgError:
            return 0.0

    perfect = average(block)
    values = np.array([average(flawed_struts(block, flaws, rules["seed"] + k)) for k in range(number)])
    raw = RawResult(
        exact_fingerprint(design), recipe.fingerprint, BeamStiffness.name, BeamStiffness.version, "completed",
        material=material.name, history={"average_youngs_MPa": values}, settings={"copies": number, **rules["flaws"]},
        steps=number, seconds=time.perf_counter() - began,
    )  # fmt: skip
    card.add_engine(raw)
    _judge(card, perfect, values, recipe)
    if quick:
        card.notes.append("Quick run with few copies. It is not valid for a ranking.")
    card.notes.append("The size of the flaws is partly assumed and does not describe a certain printer.")
    return card, [raw]


def _judge(card: Card, perfect: float, values: np.ndarray, recipe: Recipe) -> None:
    good = np.isfinite(values) & (values > 1e-9 * perfect)
    kept = np.where(good, values, 0.0) / perfect
    low, middle, high = (float(np.quantile(kept, q)) for q in (0.1, 0.5, 0.9))
    draws = np.random.default_rng(recipe.settings["seed"]).integers(0, len(kept), (2000, len(kept)))
    span = np.quantile(np.quantile(kept[draws], 0.1, axis=1), [0.025, 0.975])
    card.results = {
        "method": "beams",
        "relative_density": card.design["relative_density"],
        "average_youngs_MPa": perfect,
        "retention": low,
        "retention_median": middle,
        "retention_high": high,
        "copies": len(values),
        "failed_share": float((~good).mean()),
    }
    card.uncertainty = {"sampling": float(span[1] - span[0]) / 2}
    if card.uncertainty["sampling"] > recipe.quality_limits["sampling"]:
        card.verdict = "unresolved"
        card.reasons.append("Too few copies were calculated for a certain result.")
