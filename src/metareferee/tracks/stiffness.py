"""Track L: how stiff is a lattice for its weight?"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np

from metareferee.cards.card import Card
from metareferee.checks import Library, check_design
from metareferee.checks.printability import thinnest
from metareferee.core.cards_in import Material, Printer, Recipe
from metareferee.core.design import Design, Grid, Struts, Surface
from metareferee.core.result import RawResult
from metareferee.engines.beams import BeamStiffness
from metareferee.engines.blocks import BlockStiffness
from metareferee.geometry.raster import to_grid
from metareferee.geometry.struts import crossings, normalise
from metareferee.metrics.stiffness import matrix_error, stiffness_figures


def run_stiffness(
    design: Design,
    recipe: Recipe | None = None,
    printer: Printer | None = None,
    library: Library | None = None,
    *,
    quick: bool = False,
) -> tuple[Card, list[RawResult]]:
    """Check one design, calculate its stiffness with every suitable method and fill in a card.

    quick: use one coarse grid only. Such a card is never valid for a ranking.
    """
    recipe = recipe or Recipe.load("stiffness")
    material = Material.load(recipe.materials[0])
    report = check_design(design, printer, library)
    card = Card.begin(design, recipe, material, report, printer)
    if not report.ok:
        return card, []
    raw = []
    if isinstance(design.shape, Struts) and not crossings(normalise(design.shape), design.cell_mm):
        raw.append(BeamStiffness().run(design, recipe, material))
    cubes, numerical = _run_grids(design, recipe, material, quick)
    raw += cubes
    for r in raw:
        card.add_engine(r)
    _judge(card, raw, numerical, recipe, material)
    if quick:
        card.notes.append("Quick run on a coarse grid. It is not valid for a ranking.")
    return card, raw


def _run_grids(
    design: Design, recipe: Recipe, material: Material, quick: bool
) -> tuple[list[RawResult], dict[str, float]]:
    """Run the cube method on finer and finer grids. Returns the results and the numerical uncertainty."""
    blocks, rules = BlockStiffness(), recipe.settings["grid"]
    sizes = rules["plane" if design.dim == 2 else "solid"]
    raw: list[RawResult] = []
    doubt: dict[str, float] = {}

    def run(d: Design, **options: Any) -> None:
        raw.append(blocks.run(d, recipe, material, **options))
        old, new = raw[-2].stiffness_MPa if len(raw) > 1 else None, raw[-1].stiffness_MPa
        if old is not None and new is not None:
            doubt["mesh_difference"] = matrix_error(old, new)

    if isinstance(design.shape, Grid):  # the cubes of the design itself, then the same shape made of smaller cubes
        solid = design.shape.solid
        run(design)
        while max(solid.shape) <= sizes["finest"] // 2 and not quick:
            for axis in range(solid.ndim):
                solid = solid.repeat(2, axis)
            run(design.with_shape(Grid(solid)))
            if doubt.get("mesh_difference", 1) <= rules["finest_above"]:
                break
        doubt["numerical"] = doubt.get("mesh_difference", float("nan"))
        return raw, doubt
    thickness, side = _thickness(design), float(np.linalg.norm(design.cell_mm, axis=1).min())
    for name in ("quick",) if quick else ("check", "standard", "finest"):
        if name == "finest" and doubt["numerical"] <= rules["finest_above"]:
            break
        run(design, grid=sizes[name])
        rule = rules["expected_error"].get(design.kind, max(rules["expected_error"].values()))
        doubt["expected_error"] = rule * side / sizes[name] / thickness
        doubt["numerical"] = max(doubt["expected_error"], doubt.get("mesh_difference", 0))
    return raw, doubt


def _thickness(design: Design) -> float:
    """Thickness of the thinnest strut or wall in millimetres."""
    s = design.shape
    if isinstance(s, Struts):
        return float(2 * np.min(s.radius_mm))
    if isinstance(s, Surface):
        return float(s.wall_mm)
    solid = to_grid(design, 64).solid
    return thinnest(solid, np.linalg.norm(design.cell_mm, axis=1) / solid.shape, design.periodic)


def _judge(card: Card, raw: list[RawResult], doubt: dict[str, float], recipe: Recipe, material: Material) -> None:
    """Take the method with the smaller stated uncertainty, and see whether both methods agree."""
    limits = recipe.quality_limits
    beams = next((r for r in raw if r.engine == "beam-stiffness" and r.ok), None)
    cubes = next((r for r in reversed(raw) if r.engine == "block-stiffness" and r.ok), None)
    stated: dict[str, float] = {}
    if cubes:
        stated["cubes"] = doubt["numerical"]
        card.uncertainty |= {k: v for k, v in doubt.items() if k != "numerical"}
    if beams:  # beams ignore the solid joints, which matter more for short and thick struts
        rule = recipe.settings["struts"]["expected_error"]
        stated["beams"] = rule / beams.health["smallest_length_over_diameter"]
        card.uncertainty["expected_error_of_beams"] = stated["beams"]
    if not stated:
        card.verdict, card.reasons = "failed", [r.reason for r in raw if r.reason] or ["No method gave a result."]
        return
    method = min(stated, key=lambda k: stated[k] if stated[k] == stated[k] else float("inf"))
    main = beams if method == "beams" else cubes
    assert main is not None and main.stiffness_MPa is not None
    card.uncertainty["numerical"] = stated[method]
    if beams and cubes and beams.stiffness_MPa is not None and cubes.stiffness_MPa is not None:
        between = matrix_error(beams.stiffness_MPa, cubes.stiffness_MPa)
        card.uncertainty["method_difference"] = between
        if between > stated["beams"] + stated["cubes"]:
            card.verdict = "unresolved"
            card.reasons.append("Beams and cubes differ by more than their uncertainties explain.")
    if stated[method] > limits["numerical"]:
        card.verdict = "unresolved"
        card.reasons.append("Even the finest grid of the recipe is too coarse for the thinnest part.")
    density = main.health.get("solid_share", card.design["relative_density"])
    youngs, poisson = material.small_strain
    try:
        figures: dict[str, Any] = asdict(stiffness_figures(main.stiffness_MPa, density, youngs, poisson))
    except np.linalg.LinAlgError:
        figures = {}
        card.notes.append("The lattice gives way without any resistance in some direction, so averages do not exist.")
    card.results = {"method": method, "relative_density": density, "stiffness_MPa": main.stiffness_MPa, **figures}
