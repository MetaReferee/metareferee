"""Track S: how many cells does a real block need before the result of an endless pattern holds?"""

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
from metareferee.errors import UnsupportedError
from metareferee.geometry.raster import to_grid
from metareferee.metrics.curves import curve_error, grid, resample
from metareferee.tracks.crushing import curve, look_for_overlap


def block_of(design: Design, cells: int, pixels: int) -> tuple[Design, float]:
    """A block of cells with empty space on its left and right, and the share of the width that the block fills.

    The block is cut along the borders of the cells, so walls on a border keep only one half of their thickness there.
    """
    cell = upright(design)
    solid = to_grid(cell, pixels).solid
    many = np.tile(solid, (cells, cells))
    space = np.zeros((max(2, solid.shape[0] // 8), many.shape[1]), bool)
    wide = np.concatenate([space, many, space])
    size = np.diag(cell.cell_mm) * [cells * wide.shape[0] / many.shape[0], cells]
    name = f"{design.name}, {cells} x {cells} cells"
    return Design(name, Grid(wide), np.diag(size), load_direction=(0.0, 1.0)), many.shape[0] / wide.shape[0]


def run_size(
    design: Design,
    recipe: Recipe | None = None,
    printer: Printer | None = None,
    library: Library | None = None,
    *,
    material: str | None = None,
    quick: bool = False,
) -> tuple[Card, list[RawResult]]:
    """Crush an endless pattern and blocks of growing size, and compare their curves.

    quick: only the two smallest blocks. Such a card is never valid for a ranking.
    """
    recipe = recipe or Recipe.load("size-cell-2d")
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
    engine, rules = get_engine("native-crush"), recipe.settings
    tell(f"Test 1 of {design.name}: the endless pattern.")
    raw = [engine.run(design, recipe, solid)]
    wall, shares, sizes = wall_thickness(upright(design)), [1.0], rules["sizes"][: 2 if quick else None]
    for n in sizes:
        block, share = block_of(design, n, rules["pixels"])
        tell(f"Test {len(raw) + 1} of {design.name}: a block of {n} × {n} cells between two plates.")
        # elements as large as in the endless pattern, whatever the size of the block
        side = float(np.diag(block.cell_mm).min())
        element = raw[0].health.get("element_mm", wall / rules["elements_across_wall"][0]) / side
        raw.append(
            engine.run(
                block, recipe, solid, **rules["block"], cells=[1, 1], element_share=element, smallest_element=element
            )
        )
        shares.append(share)
    names = ["endless pattern", *(f"block of {n} × {n} cells" for n in sizes)]
    for r, share, name in zip(raw, shares, names):
        r.settings["shown_as"] = name
        if "stress_MPa" in r.history:
            r.history["stress_MPa"] = (
                r.history["stress_MPa"] / share
            )  # the force belongs to the block and not to the space
        look_for_overlap(r)
        card.add_engine(r)
    judge(card, raw, sizes, recipe)
    if quick:
        card.notes.append("Quick run with small blocks only. It is not valid for a ranking.")
    return card, raw


def _energy(x: np.ndarray, y: np.ndarray, end: float) -> float:
    at = grid(end)
    return float(np.trapezoid(resample(x, y, at), at))


def judge(card: Card, raw: list[RawResult], sizes: list[int], recipe: Recipe) -> None:
    endless, blocks = raw[0], raw[1:]
    if len(endless.history.get("strain", ())) < 3:
        card.verdict, card.reasons = "failed", [endless.reason or "The engine gave no curve for the endless pattern."]
        return
    x, y = curve(endless)
    good = [(n, *curve(r)) for n, r in zip(sizes, blocks) if len(r.history.get("strain", ())) > 2]
    if not good:
        card.verdict, card.reasons = "failed", ["No block gave a curve."]
        return
    end = min([float(x[-1]), *(float(u[-1]) for _, u, _ in good)])
    whole = _energy(x, y, end)
    energy = {n: _energy(u, v, end) / whole for n, u, v in good}
    at = grid(end)
    errors = {n: float(curve_error(resample(u, v, at), resample(x, y, at))) for n, u, v in good}
    enough = [n for n in energy if all(abs(energy[m] - 1) < recipe.settings["close"] for m in energy if m >= n)]
    results: dict[str, Any] = {
        "relative_density": endless.health["solid_share"],
        "compared_until": end,
        "energy_endless_MPa": whole,
        "block_sizes": list(energy),
        "block_energy": list(energy.values()),
        "block_error": list(errors.values()),
        "cells_needed": min(enough) if enough else None,
    }
    card.results = results
    largest = max(energy)
    if not enough:
        card.notes.append(
            f"Even a block of {largest} × {largest} cells takes in {energy[largest]:.0%} of the energy of an endless "
            "pattern. A test of a small sample would therefore not show the strength of a large part."
        )
    card.notes.append(
        "The plates hold the ends of the walls, and the sides are free. Both effects fade as the block grows."
    )
    limits = recipe.quality_limits
    for name, r in (
        ("the endless pattern", endless),
        *((f"the block of {n} × {n} cells", b) for n, b in zip(sizes, blocks)),
    ):
        if r.health.get("energy_account_error", 0) > limits["energy_account_error"]:
            card.reasons.append(f"The energy account of {name} does not close.")
        if r.outcome != "completed":
            card.reasons.append(f"The test of {name} ended early. {r.reason}")
    if end < 0.2:
        card.reasons.append(f"The curves can only be compared up to a strain of {end:.0%}.")
    if card.reasons:
        card.verdict = "unresolved"
