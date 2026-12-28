"""The crushing engine behind the common door of all engines: design and recipe in, raw result out."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.optimize import brentq

from metareferee import __version__
from metareferee.checks.printability import thinnest
from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Grid, Struts
from metareferee.core.result import RawResult
from metareferee.engines.interface import Budget, CaseResult, Support
from metareferee.engines.modes import buckling
from metareferee.errors import DesignError, RefereeError, UnsupportedError
from metareferee.geometry.curves import curved_outline
from metareferee.geometry.quads import QuadMesh, differences, fitted_mesh, outline, pixel_mesh
from metareferee.geometry.raster import filling


def upright(design: Design) -> Design:
    """The same plane cell, turned so that the load runs along the second repeat direction."""
    direction = np.abs(np.asarray(design.load_direction, float))
    if direction[0] < 1e-9:
        return design
    if direction[1] > 1e-9:
        raise UnsupportedError("The load must run along an edge of the cell.", source=design.name)
    s, cell = design.shape, design.cell_mm[::-1, ::-1]
    if isinstance(s, Grid):
        shape: Grid | Struts = Grid(s.solid.T)
    elif isinstance(s, Struts):
        shape = Struts(s.nodes_fraction[:, ::-1], s.start, s.end, s.shift[:, ::-1], s.radius_mm)
    else:
        raise UnsupportedError("This kind of design cannot be crushed in the plane.", source=design.name)
    return Design(design.name, shape, cell, design.periodic[::-1], (0.0, 1.0), design.stated, design.origin)


def wall_thickness(design: Design) -> float:
    """Thickness of the thinnest wall of a plane cell in millimetres."""
    if isinstance(design.shape, Struts):
        return float(2 * np.min(design.shape.radius_mm))
    assert isinstance(design.shape, Grid)
    solid, size = design.shape.solid, np.diag(design.cell_mm)
    return min(thinnest(solid, size / solid.shape, design.periodic), float(size.min()))  # a solid block has no wall


def cell_mesh(
    design: Design, rules: dict[str, Any], across: float, material: Material | None = None
) -> tuple[QuadMesh, dict[str, float]]:
    """Mesh of all cells of the recipe, with the starting flaw, and some facts about it.

    across: elements across the thinnest wall. The recipe also asks for a number of elements along the cell
    (elements_along_cell), because thick walls can enclose narrow holes. It is meant for the standard mesh, which is the
    second one in elements_across_wall, and grows with `across`.
    A recipe can instead fix the element size as a share of the cell (element_share), which replicas of published tests
    need. It can also put the cell between two rigid plates (support: plates).
    material: if given, the first buckling pattern is calculated, and the starting flaw also has a share of its shape.
    """
    size = np.diag(design.cell_mm)
    wall, plates, side = wall_thickness(design), rules.get("support", "periodic") == "plates", float(size.min())
    wanted = rules["element_share"] * side if "element_share" in rules else wall / across
    if "elements_along_cell" in rules and "element_share" not in rules:
        wanted = min(wanted, side / rules["elements_along_cell"] * rules["elements_across_wall"][1] / across)
    element = max(wanted, rules["smallest_element"] * side)
    if rules["outline"] == "pixels":  # one element per pixel, with all steps of the picture
        if not isinstance(design.shape, Grid):
            raise UnsupportedError("Only a pixel design can keep its pixels as elements.", source=design.name)
        mesh = pixel_mesh(design.shape.solid, size, plates=plates)
        element = float((size / design.shape.solid.shape).max())
    else:
        curves = rules["outline"] == "curves"
        level = curved_outline(design) if curves else outline(design, corner_mm=rules["corner_radius"] * wall)
        if "element_share" in rules:  # a replica keeps the element size of the published test, whatever happens
            mesh = fitted_mesh(level, size, element, plates=plates)
        else:
            mesh, element = _faithful(
                design, level, element, min(element, rules["smallest_element"] * side), wall, plates
            )
        if mesh.loose():
            raise DesignError(
                f"With elements of {element:.4g} mm, the mesh falls into {mesh.pieces()} separate parts.",
                source=design.name,
                advice="Some connection is thinner than an element. A finer mesh may help.",
            )
    columns, rows = rules["cells"]
    block = mesh.tiled(columns, rows)
    if block.loose():  # for example two sets of slanted bands, although a single cell only holds one of them
        raise DesignError(
            f"A block of {columns} x {rows} cells consists of parts that can slide past each other.",
            source=design.name,
            advice="Connect the parts, so that the cell carries load.",
        )
    mesh, facts = with_flaw(block, rules, wall, material)
    return mesh, {"wall_mm": wall, "element_mm": element, "elements_across_wall": wall / element, **facts}


FINER = (1.0, 1.5, 2.0, 3.0, 4.0)
"""If a mesh does not show every wall and every gap, its elements become so many times smaller, one step after the other."""


def _faithful(
    design: Design, level: Any, element: float, finest: float, wall: float, plates: bool
) -> tuple[QuadMesh, float]:
    """A mesh with the same walls and the same gaps as the design, and the size of its elements."""
    size = np.diag(design.cell_mm)
    if isinstance(design.shape, Grid):
        again = max(1, -(-96 // min(design.shape.solid.shape)))
        solid = np.kron(design.shape.solid, np.ones((again, again), bool)).astype(bool)
    else:
        solid = filling(design, int(np.clip(3 * size.min() / wall, 96, 400))) >= 0.5
    tried: list[float] = []
    faulty: DesignError | None = None
    for finer in FINER:
        tried.append(max(element / finer, finest))
        try:
            mesh = fitted_mesh(level, size, tried[-1], plates=plates)
        except DesignError as problem:  # an element with a bad shape, which another size often avoids
            faulty = problem
        else:
            faulty = None
            cut, closed = differences(mesh, solid)
            if not (mesh.loose() or cut or closed):
                return mesh, tried[-1]
        if tried[-1] == finest:
            break
    if faulty:
        raise faulty
    if cut:
        raise DesignError(
            f"Even with elements of {tried[-1]:.4g} mm, some walls of the mesh have gaps.",
            source=design.name,
            advice="Some connection is thinner than an element. Make it thicker, or use a recipe with a finer mesh.",
        )
    return mesh, tried[-1]  # only gaps are closed that are thinner than the finest element


def with_flaw(
    mesh: QuadMesh, rules: dict[str, Any], wall: float, material: Material | None = None
) -> tuple[QuadMesh, dict[str, float]]:
    """The mesh with the starting flaw of the recipe. The facts also tell when the cell begins to buckle.

    wall: thickness of the thinnest wall in millimetres, which sets the size of the flaw.
    """
    flaw = rules["flaw"]
    if flaw["share_of_wall"] > 0:
        mesh = mesh.flawed(flaw["share_of_wall"] * wall, flaw["seed"])
    facts: dict[str, float] = {"elements": len(mesh.quads), "solid_share": mesh.solid_share}
    if material is not None:
        free = rules.get("side", "free") == "free"
        b = buckling(mesh, material.lame_MPa, material.shear_MPa, free_sides=free, seed=flaw["seed"])
        if np.isfinite(b.strain):
            mesh, share = mesh.moved(flaw.get("buckling_share_of_wall", 0) * wall * b.shape)
            facts |= {"buckling_strain": b.strain, "buckling_MPa": b.stress, "buckling_period": b.period}
            if share < 1:  # in a very fine mesh, the flaw of a tiny neck can be larger than an element
                facts["smaller_flaw"] = share
    return mesh, facts


def slow_start(facts: dict[str, float], rules: dict[str, Any]) -> tuple[float, float] | None:
    """Strain up to which a cell with thin walls is squeezed slowly, and the speed divided by that of sound.

    A wall that starts to buckle needs time to bend sideways. The recipe asks for a number of free swings of the
    buckling pattern before the buckling strain is reached (swings_before_buckling). Most cells need no slow start,
    because the normal loading curve begins slowly enough for them. If parts of a cell only hang together by narrow
    necks, they swing extremely slowly. The start then gets a longest time (longest_slow_start), counted in normal tests.
    """
    strain, swings = facts.get("buckling_strain", float("inf")), rules.get("swings_before_buckling", 0)
    if not swings or strain >= rules["strain"]:
        return None
    normal = 1.875 * rules["strain"] / rules["speed"]  # times are counted in passages of sound along the cell
    needed = min(swings * facts["buckling_period"], rules.get("longest_slow_start", np.inf) * normal)
    share = brentq(lambda t: t**3 * (10 - 15 * t + 6 * t**2) - strain / rules["strain"], 0, 1)
    if share * normal >= needed:
        return None
    return 1.5 * strain, strain / needed


def as_reported(
    history: dict[str, np.ndarray], *, earlier_share: float, every: float, first_from: float
) -> dict[str, np.ndarray]:
    """The curve as the implicit solver of a published test reports it. Only replicas of published tests need this.

    Such a solver takes a few long time steps. To stay calm, it balances a mixture of the forces at the end and at the
    beginning of each step, and it also reports this mixture. The curve then lags behind a little, which matters most
    at its steep start.

    earlier_share: share of the force at the beginning of the step.
    every:         the solver stops at multiples of this strain, with a single step between two stops.
    first_from:    strain at the beginning of the step that ends at the first stop.
    """
    strain = np.maximum.accumulate(history["strain"])
    stops = np.arange(int(strain[-1] / every * (1 + 1e-9)) + 1) * every
    if len(stops) < 2:
        return history
    out = {k: np.interp(stops, strain, v) for k, v in history.items() if np.shape(v) == strain.shape}
    now = out["stress_MPa"]
    before = np.concatenate([now[:1], [np.interp(first_from, strain, history["stress_MPa"])], now[1:-1]])
    return {**out, "strain": stops, "stress_MPa": now + earlier_share * (before - now), "stress_now_MPa": now}


def pace(material: Material, rules: dict[str, Any]) -> float:
    """Factor for loading speed and damping, which the recipe gives as shares of the speed of sound in the solid.

    What matters is how fast a wall can bend, and this follows from the stiffness. Sound also depends on how strongly
    the solid resists a change of its volume. In rubber, it is 4.3 times faster than a wave in a thin bar, and in the
    hard plastic only 1.3 times. Without this factor, rubber would be tested 3.4 times too fast.
    """
    if "sound_poisson" not in rules:
        return 1.0
    nu = rules["sound_poisson"]
    restrained = material.small_strain[0] * (1 - nu) / ((1 + nu) * (1 - 2 * nu))
    factor = float(np.sqrt(restrained / material.side_restrained_MPa))
    return 1.0 if abs(factor - 1) < 1e-9 else factor


def expected_seconds(design: Design, recipe: Recipe, material: Material, across: float) -> float:
    """A rough guess of the time for one run, from the size of the mesh and of its shortest element.

    Cells with very thin walls need up to twice as long, because their test begins slowly.
    """
    from metareferee.engines.native import fast

    rules = {**recipe.settings, "flaw": {"share_of_wall": 0, "seed": 0}}
    mesh, _ = cell_mesh(upright(design), rules, across)
    x = mesh.corners
    d1, d2 = x[:, 2] - x[:, 0], x[:, 3] - x[:, 1]
    long = np.maximum((d1**2).sum(1), (d2**2).sum(1)) ** 0.5
    shortest = float((mesh.areas / long).min())  # about the length that sound must not cross in one step
    passages = 1.875 * rules["strain"] / (rules["speed"] * pace(material, rules))
    steps = passages * float(mesh.size[1]) / (0.62 * 0.86 * shortest)
    each = 40e-9 / fast.threads_for(len(mesh.quads)) ** 0.7 if fast.library() is not None else 350e-9
    return steps * (len(mesh.quads) * each + 50e-6)


class NativeCrush:
    """Track C for plane cells: plastic or rubber-like walls that bend, fold, touch and rub."""

    name = "native-crush"
    version = __version__

    def supports(self, design: Design, recipe: Recipe) -> Support:
        if recipe.test != "crushing":
            return Support(False, "This engine only crushes cells.")
        if design.dim != 2:
            return Support(False, "This engine can only crush plane cells.")
        if not all(design.periodic):
            return Support(False, "This engine needs a cell that repeats in every direction.")
        if not np.allclose(design.cell_mm, np.diag(np.diag(design.cell_mm))):
            return Support(False, "This engine needs a cell with right angles.")
        return Support(True)

    def run(
        self, design: Design, recipe: Recipe, material: Material, budget: Budget | None = None, **options: Any
    ) -> RawResult:
        """Options replace single settings of the recipe, for example across=9 for a finer mesh."""
        from metareferee.core.fingerprint import exact_fingerprint
        from metareferee.engines.native.crush import Crush, CrushSettings

        began = time.perf_counter()
        code = exact_fingerprint(design)
        result = RawResult(code, recipe.fingerprint, self.name, self.version, "unsupported", material=material.name)
        support = self.supports(design, recipe)
        if not support.ok:
            result.reason = support.reason
            return result
        rules = {**recipe.settings, **options}
        factor = pace(material, rules)
        rules |= {k: factor * rules[k] for k in ("speed", "damping") if k in rules}
        across = rules.pop("across", rules["elements_across_wall"][-1])
        names = ("strain", "friction", "plate_friction", "contact_stiffness", "copies", "side")
        names += ("speed", "damping", "stop_ratio", "stop_filled", "device", "reduced", "hourglass", "material_damping")
        names += ("cycles", "steady", "watch")
        settings = CrushSettings(**{k: tuple(rules[k]) if k == "watch" else rules[k] for k in names if k in rules})
        kept = (*names, "support", "element_share", "elements_along_cell", "cells", "flaw", "outline", "corner_radius")
        kept += ("swings_before_buckling", "reported_force")
        result.settings = {k: rules[k] for k in kept if k in rules} | {"across": across}
        try:
            mesh, facts = cell_mesh(upright(design), rules, across, material)
            slow = slow_start(facts, rules)
            r = Crush([mesh], material, settings, slow=[slow]).run(budget.seconds if budget else None)[0]
        except RefereeError as problem:
            result.outcome, result.reason = "failed", problem.problem
            return result
        result.outcome, result.reason, result.history, result.log = r.outcome, r.reason, r.history, r.log
        if "smaller_flaw" in facts:
            result.log.append(
                f"The starting flaw is only {facts['smaller_flaw']:.1%} as large as planned. The planned one would turn "
                "an element of the mesh inside out."
            )
        if "reported_force" in rules and len(r.history.get("strain", ())):
            result.history = as_reported(r.history, **rules["reported_force"])
        result.health = {**facts, **r.health}
        result.final_shape = {
            "nodes_mm": r.nodes,
            "quads": mesh.quads,
            "shift": mesh.shift,
            "size_mm": r.size,
            "plastic_strain": r.plastic,
        }
        result.steps, result.seconds = r.steps, time.perf_counter() - began
        result.settings["program"] = r.program
        return result

    def self_test(self) -> list[CaseResult]:
        """Solid blocks with free sides, for which the exact answer is known (Appendix A3)."""
        from metareferee.engines.native import kernels
        from metareferee.engines.native.crush import Crush, CrushSettings

        block, out = pixel_mesh(np.ones((2, 2), bool), np.ones(2)), []
        settings = CrushSettings(strain=0.42, contact=False, speed=5e-4)
        mu, la = 1 / 2.6, 0.3 / (1.3 * 0.4)
        law = kernels.Law()
        law.c1, law.log_term, law.average = mu / 2, la, settings.average
        law.viscosity, law.guard, law.guard_start = settings.viscosity * np.sqrt(la + 2 * mu), 0.05, 0.2
        unit = Material("test", "elastic", "test", youngs_MPa=1.0, poisson=0.3)
        h = Crush([block], unit, settings, law=law).run()[0].history
        for strain, stress, stretch in (
            (0.05, 0.0574395, 1.021947),
            (0.20, 0.2686315, 1.094876),
            (0.40, 0.7146352, 1.214426),
        ):
            found = float(np.interp(strain, h["strain"], h["stress_MPa"]))
            out.append(CaseResult(f"rubber block, {strain:.0%} squeezed: stress", found, stress, 2e-4))
            found = 1 + float(np.interp(strain, h["strain"], h["side_strain"]))
            out.append(CaseResult(f"rubber block, {strain:.0%} squeezed: width", found, stretch, 2e-4))
        h = Crush([block], Material.load("house-plastic-1"), settings).run()[0].history
        # from an independent solution of the same equations, see tests/test_crushing_engine.py
        for strain, stress in ((0.02, 51.40347), (0.05, 80.43505), (0.10, 97.89359), (0.20, 117.58159)):
            found = float(np.interp(strain, h["strain"], h["stress_MPa"]))
            out.append(CaseResult(f"plastic block, {strain:.0%} squeezed: stress", found, stress, 1e-3))
        return out
