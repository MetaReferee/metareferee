"""Track R: how much of its shape and of its strength does a cell keep when it is squeezed again and again?"""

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
from metareferee.tracks.crushing import jumps, look_for_overlap


def run_reuse(
    design: Design,
    recipe: Recipe | None = None,
    printer: Printer | None = None,
    library: Library | None = None,
    *,
    material: str | None = None,
    quick: bool = False,
) -> tuple[Card, list[RawResult]]:
    """Check one design, squeeze and relieve it until nothing changes any more, and fill in a card.

    quick: only the coarser mesh. Such a card is never valid for a ranking.
    """
    recipe = recipe or Recipe.load("reuse-cell-2d")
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
    engine = get_engine("native-crush")
    raw: list[RawResult] = []
    for across in recipe.settings["elements_across_wall"][: 1 if quick else None]:
        tell(f"Test {len(raw) + 1} of {design.name}: several cycles, {across} elements across the thinnest wall.")
        raw.insert(0, engine.run(design, recipe, solid, across=across))
        if raw[0].outcome == "unsupported":
            break
    for r in raw:
        look_for_overlap(r)
        card.add_engine(r)
    judge(card, raw, recipe)
    card.notes.append(
        "The solid itself never tires here. Real rubber loses some strength in the first cycles, and it swallows "
        "energy even in a full block. Both would come on top of what this card says."
    )
    if quick:
        card.notes.append("Quick run on a coarse mesh. It is not valid for a ranking.")
    return card, raw


def cycles(r: RawResult, strain: float) -> list[dict[str, float]]:
    """Figures of each complete cycle.

    work_MPa:  energy per volume that is needed to squeeze the cell.
    back_MPa:  the part of it that the cell gives back on the way up.
    left:      strain at which the relieved cell stops pushing.
    """
    h, out = r.history, []
    if "leg" not in h:
        return []
    x, y, leg = h["strain"], h["stress_MPa"], h["leg"].astype(int)
    begin = 0.0
    for k in range(0, int(leg.max()), 2):
        up, down = leg == k, leg == k + 1
        if x[up].max(initial=0) < 0.98 * strain or down.sum() < 2:
            break
        out.append({
            "work_MPa": float(np.trapezoid(y[up], x[up])),
            "back_MPa": float(-np.trapezoid(y[down], x[down])),
            "highest_MPa": float(y[up].max()),
            "from": begin,
            "left": float(max(x[down][-1], 0.0)),
        })  # fmt: skip
        begin = out[-1]["left"]
    return out


def figures(done: list[dict[str, float]], strain: float) -> dict[str, float]:
    """The numbers of the card, from the first and from the last cycle."""
    first, last = done[0], done[-1]
    return {
        "recovered_height": 1 - last["left"] / strain,
        "recovered_height_first": 1 - first["left"] / strain,
        "energy_lost_share": 1 - last["back_MPa"] / last["work_MPa"],
        "energy_lost_share_first": 1 - first["back_MPa"] / first["work_MPa"],
        "work_kept": last["work_MPa"] / first["work_MPa"],
        "peak_kept": last["highest_MPa"] / first["highest_MPa"],
        "work_first_MPa": first["work_MPa"],
    }


def judge(card: Card, raw: list[RawResult], recipe: Recipe) -> None:
    limits, main, goal = recipe.quality_limits, raw[0], recipe.settings["strain"]
    done = cycles(main, goal)
    if not done:
        reached = float(main.history["strain"].max()) if len(main.history.get("strain", ())) else 0.0
        card.verdict = "failed" if not reached else "unresolved"
        card.reasons = [main.reason or "The engine finished no complete cycle."]
        if reached:
            card.reasons.append(f"The cell was squeezed by {reached:.1%}, and the test asks for {goal:.0%}.")
        return
    numbers: dict[str, Any] = figures(done, goal)
    card.results = {"relative_density": main.health["solid_share"], "cycles": len(done), **numbers}
    steady = "same as the one before" in main.reason
    if not steady and len(done) > 1:
        card.notes.append(f"The cell still changed a little in the last of {len(done)} cycles.")
    if numbers["recovered_height"] < 0.98 and not Material.load(card.material).hardening:
        card.notes.append(
            "The solid itself returns completely, but the cell does not. Some walls stay in their new shape, held by "
            "friction or snapped over like a bent ruler."
        )
    if len(raw) > 1:
        other = cycles(raw[1], goal)
        if other:
            theirs = figures(other, goal)
            doubt = card.uncertainty
            first = [_first_loading(r) for r in raw[:2]]
            at = grid(min(x[-1] for x, _ in first))
            (x, y), (u, v) = first
            doubt["mesh_difference"] = float(curve_error(resample(u, v, at), resample(x, y, at)))
            doubt["numerical"] = doubt["mesh_difference"]
            for name in ("recovered_height", "energy_lost_share", "work_kept"):
                doubt[f"{name}_difference"] = abs(theirs[name] - numbers[name])
        else:
            card.notes.append(f"The coarser mesh finished no complete cycle: {raw[1].reason}")
    if main.health.get("motion_energy_share", 0) > limits["motion_energy_share"]:
        first_leg = RawResult(**{**main.__dict__, "history": _only_first_leg(main)})
        begins, share = jumps(first_leg, limits["motion_energy_share"])
        if begins and share < limits["jump_share"]:
            card.results["jump_strains"] = begins
        elif begins:
            card.reasons.append("The cell was in fast motion for a large part of the first loading.")
        else:
            card.notes.append(
                "The cell snapped back during a relief. The stress then depends on the speed of the test."
            )
    for name, value, text in (
        (
            "mesh_difference",
            card.uncertainty,
            "A coarser mesh changes the first loading by more than the recipe allows.",
        ),
        ("energy_account_error", main.health, "The energy account of the run does not close."),
        ("overlap_share", main.health, "Walls passed through each other."),
    ):
        if value.get(name, 0) > limits[name]:
            card.reasons.append(text)
    if main.outcome != "completed":
        card.reasons.append(f"The run ended early. {main.reason}")
    if card.reasons:
        card.verdict = "unresolved"


def _only_first_leg(r: RawResult) -> dict[str, np.ndarray]:
    first = r.history["leg"] == 0
    return {k: v[first] for k, v in r.history.items() if np.shape(v) == first.shape}


def _first_loading(r: RawResult) -> tuple[np.ndarray, np.ndarray]:
    h = _only_first_leg(r)
    x, y = np.maximum.accumulate(h["strain"]), h["stress_MPa"]
    keep = np.concatenate([[True], np.diff(x) > 0])
    return np.append(0.0, x[keep][x[keep] > 0]), np.append(0.0, y[keep][x[keep] > 0])
