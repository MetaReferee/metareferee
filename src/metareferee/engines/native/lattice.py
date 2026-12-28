"""Track C for lattices made of struts in space: from the recipe to the beam elements in struts.py, and back."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from metareferee import __version__
from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Struts
from metareferee.core.result import RawResult
from metareferee.engines.frames import Pattern, first_pattern
from metareferee.engines.interface import Budget, CaseResult, Support
from metareferee.engines.native.engine import slow_start
from metareferee.engines.native.struts import StrutCrush, StrutSettings
from metareferee.errors import RefereeError, UnsupportedError
from metareferee.geometry.struts import crossings, cut_block, normalise, relative_density

OLDER_JOINTS: dict[str, Any] = {"rigid_joints": 0.55, "root": 0.0, "twist": False, "corner": 0.0}
"""How struts met in a joint up to version 0.4 of the recipe crush-struts-3d. Older cards and studies need these rules."""


def standing(design: Design) -> Design:
    """The same lattice, turned so that the load runs along the last repeat direction."""
    load = np.abs(np.asarray(design.load_direction, float))
    axis, d, s = int(np.argmax(load)), design.dim, design.shape
    if np.delete(load, axis).max() > 1e-9 * load[axis]:
        raise UnsupportedError("The load must run along an edge of the cell.", source=design.name)
    if axis == d - 1:
        return design
    assert isinstance(s, Struts)
    order = np.roll(np.arange(d), d - 1 - axis)  # a turn, not a mirror image, in space
    cell = design.cell_mm[order][:, order]
    shape = Struts(s.nodes_fraction[:, order], s.start, s.end, s.shift[:, order], s.radius_mm)
    periodic = tuple(design.periodic[k] for k in order)
    return Design(design.name, shape, cell, periodic, tuple(np.eye(d)[-1]), design.stated, design.origin)


class StrutCrushing:
    """Lattices of slender struts with plastic or rubber-like material, joints, self-contact and friction."""

    name = "strut-crush"
    version = __version__

    def supports(self, design: Design, recipe: Recipe) -> Support:
        if recipe.test != "crushing":
            return Support(False, "This engine only crushes cells.")
        if not isinstance(design.shape, Struts):
            return Support(False, "In space, only lattices of struts can be crushed so far.")
        if not all(design.periodic):
            return Support(False, "This engine needs a cell that repeats in every direction.")
        if not np.allclose(design.cell_mm, np.diag(np.diag(design.cell_mm))):
            return Support(False, "This engine needs a cell with right angles.")
        if crossings(normalise(design.shape), design.cell_mm):
            return Support(False, "Some struts cross without a common joint, so their ends are unknown.")
        if recipe.settings.get("support", "periodic") == "plates":
            if design.dim == 2:
                return Support(False, "This engine puts only lattices in space between two plates.")
            if recipe.settings.get("plates", "glued") == "touching":
                return Support(False, "In this engine, struts are always fixed to the plates.")
        elif recipe.settings.get("sides", "repeat") == "open":
            return Support(False, "A block with open sides needs two plates.")
        return Support(True)

    def run(
        self, design: Design, recipe: Recipe, material: Material, budget: Budget | None = None, **options: Any
    ) -> RawResult:
        """Options replace single settings of the recipe, for example along=12 for more elements in each strut."""
        from metareferee.core.fingerprint import exact_fingerprint

        began, code = time.perf_counter(), exact_fingerprint(design)
        result = RawResult(code, recipe.fingerprint, self.name, self.version, "unsupported", material=material.name)
        support = self.supports(design, recipe)
        if not support.ok:
            result.reason = support.reason
            return result
        rules = {**recipe.settings, **options}
        along = rules.pop("along", rules["elements_along_strut"][-1])
        flaw = rules["flaw"]
        plates = rules.get("support", "periodic") == "plates"
        settings = StrutSettings(
            strain=rules["strain"], speed=rules["speed"], friction=rules["friction"], damping=rules["damping"],
            plates=rules.get("plates", "glued"), side="fixed" if plates else rules.get("side", "free"), seed=flaw["seed"], bow=flaw["share_of_wall"], rigid=rules.get("rigid_joints", StrutSettings.rigid),
            pattern=flaw.get("buckling_share_of_wall", 0.0), fewest=along, most=4 * along, longest=7.5 / along,
            corner=rules.get("corner", 0.0), root=rules.get("root", 0.0), firm=rules.get("firm", 0.8), fold=rules.get("fold", np.inf), twist=rules.get("twist", False),
        )  # fmt: skip
        kept = (
            "cells",
            "strain",
            "speed",
            "friction",
            "damping",
            "side",
            "flaw",
            "rigid_joints",
            "root",
            "firm",
            "fold",
            "corner",
            "twist",
            "swings_before_buckling",
            "support",
            "sides",
            "plates",
        )
        result.settings = {k: rules[k] for k in kept if k in rules} | {"along": along, "program": "struts.c"}
        try:
            cell, block, pattern, found = first_buckling(
                design, rules["cells"], material, free_sides=settings.side == "free", seed=flaw["seed"]
            )
            assert isinstance(cell.shape, Struts) and isinstance(block.shape, Struts)
            shape, size = cell.shape, np.diag(block.cell_mm)
            length = np.linalg.norm(shape.vectors_mm(cell.cell_mm), axis=1)
            facts = {
                "solid_share": relative_density(shape, cell.cell_mm),
                "length_over_diameter": float((length / (2 * shape.radius_mm)).min()),
                "elements_along_strut": along,
                **found,
            }
            slow = slow_start(facts, rules)
            if plates:  # the endless lattice only tells how slowly the test must begin
                ends = (rules.get("sides", "repeat") == "open",) * 2 + (True,)
                piece = cut_block(shape, tuple(rules["cells"]), ends)
                crush = StrutCrush(piece, size, material, settings, slow, ends=ends)
            else:
                crush = StrutCrush(block.shape, size, material, settings, slow, pattern)
            r = crush.run(budget.seconds if budget else None)
        except (RefereeError, np.linalg.LinAlgError, RuntimeError) as problem:
            result.outcome, result.reason = "failed", getattr(problem, "problem", str(problem))
            return result
        result.outcome, result.reason, result.history = r.outcome, r.reason, r.history
        result.health = {**facts, **r.health}
        result.final_shape = r.shape
        result.steps, result.seconds = r.steps, time.perf_counter() - began
        return result

    def self_test(self) -> list[CaseResult]:
        """Bent, squeezed and yielding struts with exact answers (Appendix A3 of the plan)."""
        return [*bent_column(), *yielding_block()]


def first_buckling(
    design: Design, cells: Sequence[int], material: Material, *, free_sides: bool, seed: int
) -> tuple[Design, Design, Pattern, dict[str, float]]:
    """How a block of struts would buckle first, if it stayed elastic. The struts count as beams.

    Returns the cell with the load along its last direction, the block, the pattern, and its strain, stress and period.
    The period is given in passages of sound along the block. There are no such numbers if the block never buckles.
    """
    from metareferee.defects import tiled

    cell = standing(design)
    assert isinstance(cell.shape, Struts)
    cell = cell.with_shape(normalise(cell.shape))
    block = tiled(cell, tuple(cells))
    assert isinstance(block.shape, Struts)
    size, (young, poisson) = np.diag(block.cell_mm), material.small_strain
    stiff = young / (1 - poisson**2) if design.dim == 2 else young
    pattern = first_pattern(block.shape, size, stiff, poisson, free_sides=free_sides, seed=seed)
    if not np.isfinite(pattern.strain):
        return cell, block, pattern, {}
    period = pattern.period * float(np.sqrt(stiff)) / float(size[-1])
    found = {"buckling_strain": pattern.strain, "buckling_MPa": pattern.stress, "buckling_period": period}
    return cell, block, pattern, found


def ready_to_buckle(
    design: Design, cells: Sequence[int], points: np.ndarray, *, below: float, free_sides: bool, seed: int
) -> np.ndarray:
    """How points inside of the struts move when the block begins to buckle. The largest movement has the length 1.

    Every point moves like the closest strut. The points are given for the block with the load along its last direction.
    below: a lattice that would only buckle behind this strain gets no such movement. The shape hardly depends on the
    material, so all materials get the same one.
    """
    solid = Material.load("house-plastic-1")
    _, block, pattern, found = first_buckling(design, cells, solid, free_sides=free_sides, seed=seed)
    out, s = np.zeros_like(points), block.shape
    if found.get("buckling_strain", np.inf) >= below:
        return out
    assert isinstance(s, Struts)
    size, way = np.diag(block.cell_mm), s.vectors_mm(block.cell_mm)
    middle = s.nodes_fraction[s.start] * size + 0.5 * way
    long = (way**2).sum(1)
    for first in range(0, len(points), 4000):
        rows = np.arange(first, min(first + 4000, len(points)))
        away = points[rows, None] - middle
        away -= np.rint(away / size) * size  # the closest copy of each strut
        along = np.clip((away * way).sum(2) / long, -0.5, 0.5)
        strut = np.argmin(((away - along[..., None] * way) ** 2).sum(2), axis=1)
        share = along[np.arange(len(rows)), strut] + 0.5
        for k in np.unique(strut):
            some = strut == k
            out[rows[some]] = pattern.along(int(k), share[some])
    return out


def bent_column() -> list[CaseResult]:
    """A slender elastic column that is clamped at its foot and bends far to the side under a weight."""
    from metareferee.core.design import struts_from_list

    r, size, elastic = 0.01, np.full(3, 2.0), Material("test", "elastic", "test", youngs_MPa=1.0, poisson=0.3)
    column = struts_from_list([[0.5, 0.5, 0.0], [0.5, 0.5, 0.5]], [(0, 1, (0, 0, 0))], r)
    out = []
    for angle, load, side in ((60, 1.151720, 0.593208), (90, 1.393204, 0.762760)):
        settings = StrutSettings(contact=False, bow=0.2, longest=5, fewest=20)
        crush = StrutCrush(column, size, elastic, settings)
        tip = crush.settle(
            clamped=[0], loads={1: (0, 0, -load * np.pi**2 * np.pi * r**4 / 16)}, swing=np.pi / 2 * r / 2
        )
        moved = float(np.hypot(*(tip[1] - tip[0])[:2]))
        out.append(
            CaseResult(f"column whose top leans over by {angle} degrees: movement to the side", moved, side, 0.01)
        )
    return out


def yielding_block() -> list[CaseResult]:
    """Straight struts along the load that only become shorter and thicker, and the plastic collapse of an octet."""
    from metareferee.engines.native.struts import crush_struts
    from metareferee.geometry.library import textbook

    limit = (
        10.0  # a solid that yields at this stress, whatever its strain, and is so stiff that no strut buckles before
    )
    hard = Material("test", "plastic", "test", youngs_MPa=1e4, poisson=0.3, hardening=((limit, 0.0), (limit, 1.0)))
    out, options = [], {"bow": 0.0, "contact": False, "rigid": 0.0, "speed": 1e-3}
    d = textbook("simple-cubic", density=0.05, cell_mm=1.0)
    assert isinstance(d.shape, Struts)
    h = crush_struts(d.shape, np.ones(3), hard, strain=0.06, **options).history
    found = float(np.interp(0.05, h["strain"], h["stress_MPa"]))
    # the solid keeps its volume, so a shorter strut is thicker
    force = limit * np.pi * float(d.shape.radius_mm[0]) ** 2 / (1 - 0.05)
    out.append(CaseResult("cubic lattice squeezed by 5%: stress", found, force, 2e-3))
    d = textbook("octet", density=0.05, cell_mm=1.0)
    assert isinstance(d.shape, Struts)
    h = crush_struts(d.shape, np.ones(3), hard, strain=0.008, **options).history
    share = float(d.shape.radius_mm[0]) / np.sqrt(0.5)  # radius over length of its struts
    ideal = 2 * np.sqrt(2) * np.pi * share**2 * limit  # Deshpande, Fleck and Ashby 2001, with hinges in all joints
    out.append(CaseResult("octet lattice: stress at which it collapses", float(h["stress_MPa"].max()), ideal, 0.01))
    return out
