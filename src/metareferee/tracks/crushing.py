"""Track C: how does a cell collapse? Tracks T and E use the same virtual test and add a score."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np

from metareferee.cards.card import Card
from metareferee.checks import Library, check_design
from metareferee.core.cards_in import Material, Printer, Recipe
from metareferee.core.design import Design, Struts, Surface
from metareferee.core.progress import tell
from metareferee.core.result import RawResult
from metareferee.engines.interface import Engine, get_engine
from metareferee.engines.modes import first_pattern
from metareferee.engines.native.bodies import share_inside_bricks
from metareferee.engines.native.engine import cell_mesh, upright
from metareferee.engines.native.lattice import standing
from metareferee.engines.native.shells import share_too_close
from metareferee.errors import DesignError, UnsupportedError
from metareferee.geometry.quads import QuadMesh, overlap_share
from metareferee.geometry.struts import share_inside_others
from metareferee.metrics.curves import curve_error, grid, resample
from metareferee.metrics.energy import energy_figures

FIRST, SECOND = "native-crush", "fedoo-crush"
WEAKER = 0.95
"""The card says so if a large part buckles below this share of the stress at which the tested block buckles."""


MESHES = (
    ("elements_across_wall", "across", "at least {} elements across the thinnest wall"),
    ("elements_along_strut", "along", "at least {} elements along the shortest strut"),
    ("triangle_over_thickness", "coarseness", "triangles that are about {} times as long as the wall is thick"),
    ("bricks_across_wall", "bricks", "at least {} bricks across the thinnest part"),
)
"""The rule of a recipe that sets the size of the elements, the option of the engine for it, and words for the user."""
REPEATS = 2
"""A test is slowed down at most so many times."""


def run_crushing(
    design: Design,
    recipe: Recipe | None = None,
    printer: Printer | None = None,
    library: Library | None = None,
    *,
    material: str | None = None,
    quick: bool = False,
) -> tuple[Card, list[RawResult]]:
    """Check one design, crush it with every engine that is installed, and fill in a card.

    material: one of the materials of the recipe. The first one is the default.
    quick:    only the coarser mesh and one engine. Such a card is never valid for a ranking.
    """
    if recipe is None:
        in_space = {Surface: "crush-shells-3d", Struts: "crush-struts-3d"}.get(type(design.shape), "crush-solids-3d")
        recipe = Recipe.load("crush-cell-2d" if design.dim == 2 else in_space)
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
    engine = get_engine(recipe.settings.get("engine", FIRST))
    rule, option, words = next(m for m in MESHES if m[0] in recipe.settings)
    small = option == "across"  # small elements across each wall of a plane cell
    second = _second_engine() if small and not quick else None
    raw: list[RawResult] = []
    slower: dict[str, Any] = {}
    for fine in recipe.settings[rule][: 1 if quick else None]:
        # from coarse to fine
        if raw and raw[0].health.get("elements_across_wall", np.inf) < 0.99 * raw[0].settings.get("across", 0):
            break  # the smallest element that the recipe allows is reached, so a finer mesh is not possible
        tell(f"Test {len(raw) + 1} of {design.name}: own engine, {words.format(fine)}.")
        if raw:
            raw.insert(0, engine.run(design, recipe, solid, **{option: fine}, **slower))
        else:
            first, slower = run_slow_enough(engine, design, recipe, solid, **{option: fine})
            raw.append(first)
        if raw[0].outcome == "unsupported" or (len(raw) > 1 and not mesh_matters(raw, recipe)):
            break  # a mesh that is too coarse to hold together is followed by a finer one
    if second is not None and _has_curve(raw[0]):
        tell(f"Test {len(raw) + 1} of {design.name}: second engine, same mesh. It reports nothing until it ends.")
        raw.append(second.run(design, recipe, solid, across=raw[0].settings["across"]))
    for r in raw:
        look_for_overlap(r)
        if "lost_by_speed" in recipe.settings and (share := lost_by_speed(r, recipe)) is not None:
            r.health["lost_by_speed"] = share
        card.add_engine(r)
    judge(card, raw, recipe)
    if slower and card.results:
        card.notes.append(
            "The normal speed of the test was too high for this cell: its stress would have been too high, or it moved "
            f"too fast. The whole test was repeated {recipe.settings['speed'] / slower['speed']:.2g} times more slowly."
        )
    if card.results and small:
        look_for_longer_patterns(card, design, recipe, solid)
    elif card.results and isinstance(design.shape, Struts):
        look_for_longer_waves(card, design, recipe, solid)
    if quick:
        card.notes.append("Quick run on a coarse mesh. It is not valid for a ranking.")
    elif not small:
        card.notes.append(
            "No second engine has confirmed this result, because the test of a lattice in space uses only one so far."
        )
    elif second is None:
        card.notes.append("Only one engine was installed, so no second opinion exists for this result.")
    return card, raw


def run_slow_enough(
    engine: Engine, design: Design, recipe: Recipe, solid: Material, **options: Any
) -> tuple[RawResult, dict[str, Any]]:
    """Crush a design. If the normal speed is too high for it, do it again more slowly. Also returns the new speed."""
    slower: dict[str, Any] = {}
    r = engine.run(design, recipe, solid, **options)
    for _ in range(REPEATS):
        speed = slow_enough(r, recipe, slower.get("speed", options.get("speed", recipe.settings.get("speed", 0.0))))
        if speed is None:
            break
        times = recipe.settings["speed"] / speed
        tell(f"The normal speed is too high for this cell. The test begins again, {times:.2g} times more slowly.")
        slower = {"speed": speed}
        r = engine.run(design, recipe, solid, **options | slower)
    return r, slower


def look_for_overlap(r: RawResult) -> None:
    """Measure how much solid lies on top of other solid at the end. The referee does this itself for every engine."""
    s = r.final_shape
    if r.outcome == "failed":
        return  # its last shape has no meaning
    if all(name in s for name in ("nodes_mm", "quads", "shift", "size_mm")):
        r.health["overlap_share"] = overlap_share(QuadMesh(s["nodes_mm"], s["quads"], s["shift"], s["size_mm"]))
    elif "element_strut" in s:
        r.health["overlap_share"] = share_inside_others(s)
    elif "bricks" in s:
        r.health["overlap_share"] = share_inside_bricks(s)
    elif "triangles" in s:
        r.health["overlap_share"] = share_too_close(s)


def look_for_longer_patterns(card: Card, design: Design, recipe: Recipe, solid: Material) -> None:
    """Ask whether a large part would buckle earlier than the tested block.

    A repeating block can only fold in patterns that fit into it. The first pattern of an endless sheet may be longer,
    and then a large part is weaker than the block. A quick calculation with a single cell finds this pattern.
    """
    rules, mesh = recipe.settings, None
    if rules.get("support", "periodic") == "plates":
        return
    for across in rules["elements_across_wall"]:
        try:
            mesh = cell_mesh(upright(design), {**rules, "cells": [1, 1]}, across)[0]
            break
        except DesignError:  # this mesh falls into separate parts, so the next finer one is tried
            continue
    if mesh is None:
        return
    tell("Looking for the pattern in which a large part would buckle first.")
    (columns, rows), free = rules["cells"], rules.get("side", "free") == "free"
    first = first_pattern(mesh, solid.lame_MPa, solid.shear_MPa, block=(columns, rows), free_sides=free)
    if np.isfinite(first.stress):
        _add_pattern(card, first.stress, first.block_stress, first.cells, (columns, rows))


def look_for_longer_waves(card: Card, design: Design, recipe: Recipe, solid: Material) -> None:
    """The same question for a lattice of struts, which the calculation of Track B answers with beams."""
    lattice, rules = standing(design), Recipe.load("stability")
    tell("Looking for the pattern in which a large part would buckle first.")
    h = get_engine("beam-stability").run(lattice, rules, solid).health
    block = tuple(recipe.settings["cells"])
    fits = dict(zip(h.get("block_cells", ()), h.get("block_buckling_MPa", ()))).get(max(block))
    if fits is not None and np.isfinite(h["buckling_MPa"]):
        _add_pattern(card, h["buckling_MPa"], fits, tuple(h["pattern_cells"]), block)


def _add_pattern(card: Card, stress: float, in_block: float, cells: tuple[int, ...], block: tuple[int, ...]) -> None:
    """Write down in which pattern an endless part buckles first, and warn if the tested block cannot show it."""
    card.results |= {"buckling_MPa": stress, "buckling_in_block_MPa": in_block, "pattern_cells": list(cells)}
    if stress < WEAKER * in_block:
        card.notes.append(
            f"A large part may be weaker than this card says. Its walls would begin to buckle at {stress:.3g} "
            f"MPa, in a pattern that repeats only after {' × '.join(map(str, cells))} cells or more (sideways × "
            f"along the load). The tested block of {' × '.join(map(str, block))} cells cannot show this pattern and "
            f"begins to buckle at {in_block:.3g} MPa."
        )


def _has_curve(r: RawResult) -> bool:
    return len(r.history.get("strain", ())) > 2


def same_mesh(a: RawResult, b: RawResult) -> bool:
    """Do two runs of one engine use the same mesh? Then their agreement says nothing about the influence of the mesh.

    This can happen although the recipe asks for two sizes. In a cell with a narrow gap, for example, the coarser mesh
    becomes finer until it shows the gap, and then it can be as fine as the other one.
    """
    return a.engine == b.engine and a.health.get("elements", -1) == b.health.get("elements", -2)


def mesh_matters(raw: list[RawResult], recipe: Recipe) -> bool:
    """Is a still finer mesh needed? The finest curve must stay close to the one before, which needs another mesh."""
    if not _has_curve(raw[0]) or not _has_curve(raw[1]) or same_mesh(raw[0], raw[1]):
        return True
    return distance(raw[1], raw[0], recipe.settings["compare_until"]) > recipe.quality_limits["mesh_difference"]


def _second_engine() -> Engine | None:
    try:
        return get_engine(SECOND)
    except UnsupportedError:
        return None


def curve(r: RawResult) -> tuple[np.ndarray, np.ndarray]:
    """Strain and stress of a run. The strain never falls, and the curve begins at zero."""
    strain, stress = r.history.get("strain", np.zeros(0)), r.history.get("stress_MPa", np.zeros(0))
    rises = np.concatenate([[True], np.diff(np.maximum.accumulate(strain)) > 0]) if len(strain) else np.zeros(0, bool)
    x, y = strain[rises], stress[rises]
    return (x, y) if len(x) and x[0] == 0 else (np.append(0.0, x), np.append(0.0, y))


def distance(a: RawResult, b: RawResult, ratio: float) -> float:
    """Curve error of a against b. The steep end, where the holes are closed, is left out.

    There, a tiny shift in strain gives a huge difference in stress. The comparison therefore ends when the stress
    of b exceeds `ratio` times its average up to the second plateau end. An early peak of the same height does not end
    it, because it lies before that point.
    """
    (x, y), (u, v) = curve(a), curve(b)
    figures = energy_figures(u, v)
    end = float(min(x[-1], u[-1]))
    if figures.second_end is not None and figures.second_average_MPa is not None:
        steep = (u > figures.second_end) & (v > ratio * figures.second_average_MPa)
        if steep.any():
            end = min(end, float(u[np.argmax(steep)]))
    at = grid(end)
    return float(curve_error(resample(x, y, at), resample(u, v, at)))


SHORTCUTS = {"strut-crush": ("beams", "struts as beams"), "shell-crush": ("walls", "every wall by its middle alone")}
"""What the quick engines leave out. No finer mesh can remove the error that comes from this."""


def error_left(difference: float, fine: RawResult, coarse: RawResult, power: float) -> float:
    """The error that is left in the finer of two meshes, if the error falls with a power of the size of the bricks.

    With four and five bricks across a strut and the power 2, it is 1.8 times the difference between both curves.
    """
    ratio = coarse.health["brick_mm"] / fine.health["brick_mm"]
    return float(difference / (ratio**power - 1))


def jumps(r: RawResult, limit: float) -> tuple[list[float], float]:
    """Strains at which the cell jumps to a new shape, and the share of the tested strain with fast movement.

    A jump begins where the energy of motion exceeds `limit` times the work done so far. It ends when the cell has
    calmed down. Jumps that are less than 1% of strain apart count as one.
    """
    h = r.history
    if "motion" not in h or "work" not in h:
        return [], 1.0
    strain, share = h["strain"], (h["motion"] + h.get("side_motion", 0)) / np.maximum(h["work"], 1e-300)
    fast = (share > limit) & (strain > 0.01)
    if not fast.any():
        return [], 0.0
    x = strain[fast]
    begins = np.concatenate([[True], np.diff(x) > 0.01])
    return [float(v) for v in x[begins]], float(np.gradient(strain)[fast].sum() / strain[-1])


def lost_by_speed(r: RawResult, recipe: Recipe) -> float | None:
    """Largest share of the work that the weak resistance against movement took away, except during jumps.

    An endlessly slow test loses nothing to this resistance, unless the cell snaps to a new shape and sets energy free.
    So this share tells by how much the stress is too high because the test has a speed. Halving the speed halves it.
    """
    h = r.history
    if not {"work", "motion", "damped"} <= set(h) or len(h["strain"]) < 3:
        return None
    strain, work = h["strain"], np.maximum(np.maximum.accumulate(h["work"]), 1e-300)
    lost = h["damped"] + h.get("viscous", 0) + h.get("side_lost", 0)
    fast = (h["motion"] + h.get("side_motion", 0)) / work > recipe.quality_limits["motion_energy_share"]
    fast &= strain > 0.01
    in_jumps = np.concatenate([[0.0], np.cumsum(np.diff(lost) * (fast[1:] | fast[:-1]))])
    late = strain > 0.01
    return float(((lost - in_jumps) / work)[late].max()) if late.any() else 0.0


def slow_enough(r: RawResult, recipe: Recipe, speed: float) -> float | None:
    """Nothing if a test at this speed was slow enough, or the lower speed at which it must be repeated."""
    rules, limits = recipe.settings, recipe.quality_limits
    share = lost_by_speed(r, recipe) if "lost_by_speed" in rules else None
    if share is None:
        return None
    factor = rules["lost_by_speed"] / share if share > rules["lost_by_speed"] else 1.0
    quiet = limits["motion_energy_share"]
    fast = jumps(r, quiet)[1]
    if fast >= limits["jump_share"]:  # the cell moves fast for too long, because of the speed or because of a jump
        motion = (r.history["motion"] + r.history.get("side_motion", 0)) / np.maximum(r.history["work"], 1e-300)
        typical = float(np.median(motion[(motion > quiet) & (r.history["strain"] > 0.01)]))
        factor = min(factor, 0.8 * max(limits["jump_share"] / fast, float(np.sqrt(quiet / typical))))
    slower = max(speed * factor, rules["speed"] * rules["slowest"])
    return float(slower) if slower < 0.99 * speed else None


def _too_much_motion(r: RawResult, limit: float) -> str:
    """Say whether the whole test was too fast, or whether the cell snapped to a new shape at one point."""
    at, share = jumps(r, limit)
    if not at or share > 0.5:
        return "The cell was squeezed too fast for a slow test."
    return (
        f"The cell snapped to a new shape at a strain of about {at[0]:.0%}, and it stayed in fast motion for "
        f"{share:.0%} of the test. Meanwhile, the stress depends on the speed of the test and has no fixed value."
    )


def _listing(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _compare_figures(card: Card, other: RawResult) -> dict[str, float]:
    """Two curves can differ at one point and still agree on the numbers that matter most."""
    theirs, out = energy_figures(*curve(other)), {}
    for name, key in (("plateau_MPa", "plateau_difference"), ("first_peak_MPa", "first_peak_difference")):
        mine, second = card.results.get(name), getattr(theirs, name)
        if mine and second:
            out[key] = abs(second / mine - 1)
    if out.get("first_peak_difference", 0) > 0.05:
        card.notes.append(
            f"The first peak is {card.results['first_peak_MPa']:.3g} MPa in the main engine and "
            f"{theirs.first_peak_MPa:.3g} MPa in the other one. The peak of thin walls depends on tiny flaws and on "
            "the speed of the test, so do not rely on it."
        )
    return out


def judge(card: Card, raw: list[RawResult], recipe: Recipe) -> None:
    """The first run gives the result. The others show how much of it depends on the mesh and on the engine."""
    limits, main = recipe.quality_limits, raw[0]
    if not _has_curve(main):
        card.verdict, card.reasons = "failed", [main.reason or "The engine gave no curve."]
        return
    x, y = curve(main)
    at = np.linspace(0, x[-1], recipe.sampling_points)
    figures: dict[str, Any] = asdict(energy_figures(x, y))
    card.notes += figures.pop("flags")
    card.results = {
        "relative_density": main.health["solid_share"],
        "strain_reached": float(x[-1]),
        **figures,
        "strain": at,
        "stress_MPa": resample(x, y, at),
    }
    doubt: dict[str, float] = {}
    figure_doubt: dict[str, float] = {}
    for r in raw[1:]:
        kind = "mesh_difference" if r.engine == main.engine else "engine_difference"
        if not _has_curve(r):
            card.notes.append(f"The engine {r.engine} gave no curve: {r.reason}")
        elif kind not in doubt and not same_mesh(r, main):  # the next coarser mesh counts, not the coarsest one
            doubt[kind] = distance(r, main, recipe.settings["compare_until"])
            reached = curve(r)[0][-1]
            if kind == "engine_difference":
                figure_doubt = _compare_figures(card, r)
            elif "error_power" in recipe.settings:
                left = doubt["expected_error"] = error_left(doubt[kind], main, r, recipe.settings["error_power"])
                card.notes.append(
                    "Even the finer mesh is not perfect: small bricks make a solid a little too strong. From the "
                    f"difference between both meshes, we expect that the curve is still about {left:.1%} away from a "
                    "calculation with endlessly small bricks."
                )
            if kind == "engine_difference" and reached < 0.99 * x[-1]:
                card.notes.append(
                    f"The engine {r.engine} came only to a strain of {reached:.1%}. "
                    "From there on, no second engine confirms the curve."
                )
    if "expected_error" in recipe.settings:  # known from a study, and no finer mesh can remove it
        kind, shortcut = SHORTCUTS[recipe.settings["engine"]]
        doubt[f"expected_error_of_{kind}"] = share = recipe.settings["expected_error"]
        card.notes.append(
            f"This quick test describes {shortcut}. In our comparison with small bricks, nine of ten of its curves "
            f"were less than {share:.0%} away. So it cannot decide between two lattices that are close to each other."
        )
    if doubt:
        card.uncertainty = {**doubt, "numerical": max(doubt.values()), **figure_doubt}
    if "mesh_difference" not in doubt:
        card.notes.append("Only one mesh was calculated, so nobody knows how much the result depends on the mesh.")
    card.notes += dict.fromkeys(f"Remark of the engine {r.engine}: {text}" for r in raw for text in r.log)
    peak, theory = figures["first_peak_MPa"], main.health.get("buckling_MPa", float("inf"))
    if peak is not None and peak > 1.25 * theory:
        card.notes.append(
            f"The first peak of {peak:.3g} MPa is {peak / theory:.1f} times as high as the stress at which the walls "
            f"of a perfect elastic cell begin to buckle ({theory:.3g} MPa). Either the walls carry more after they "
            "buckle, or the test was too fast for them, or this estimate is too low. It treats the beginning of the "
            "test as a straight line, which fits thin walls best."
        )
    if main.health.get("motion_energy_share", 0) > limits["motion_energy_share"]:
        begins, share = jumps(main, limits["motion_energy_share"])
        if begins and share < limits.get("jump_share", 0):
            card.results["jump_strains"] = begins
            card.notes.append(
                f"The cell snaps to a new shape at {_listing([f'{v:.1%}' for v in begins])} strain, like a bent ruler "
                f"that flips over. It is in fast motion for {share:.1%} of the test. Meanwhile, the stress depends on "
                "the speed of the test."
            )
        else:
            card.reasons.append(_too_much_motion(main, limits["motion_energy_share"]))
    for name, value, text in (
        ("lost_by_speed", main.health, "The cell was squeezed too fast for a slow test, although it was slowed down."),
        ("mesh_difference", doubt, "A coarser mesh changes the curve by more than the recipe allows."),
        ("engine_difference", doubt, "The two engines disagree by more than the recipe allows."),
        ("energy_account_error", main.health, "The energy account of the run does not close."),
    ):
        if value.get(name, 0) > limits.get(name, np.inf):
            card.reasons.append(text)
    if recipe.settings["copies"]:  # without copies, a cell may grow into its neighbours
        for name in dict.fromkeys(r.engine for r in raw if r.health.get("overlap_share", 0) > limits["overlap_share"]):
            card.reasons.append(f"In a run of the engine {name}, walls passed through each other.")
    slender, needed = main.health.get("length_over_diameter", np.inf), limits.get("least_length_over_diameter", 0)
    if slender < needed:
        card.reasons.append(
            f"The shortest strut is only {slender:.1f} times as long as it is thick. This test treats struts as beams, "
            f"which needs a length of at least {needed:g} diameters."
        )
    least = recipe.settings.get("elements_across_wall", [0])[0]
    if main.health.get("elements_across_wall", np.inf) < 0.99 * least:
        card.reasons.append(
            f"The thinnest wall is only {main.health['elements_across_wall']:.1f} elements thick instead of {least}, "
            "because the recipe limits how small an element may be."
        )
    if main.outcome != "completed":
        card.reasons.append(f"The run ended at a strain of {x[-1]:.1%}. {main.reason}")
    if card.reasons:
        card.verdict = "unresolved"
