"""Track C for lattices made of thin smooth walls in space: from the recipe to the triangles in shells.py, and back."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from metareferee import __version__
from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Surface
from metareferee.core.result import RawResult
from metareferee.engines.interface import Budget, CaseResult, Support
from metareferee.engines.native.shells import ShellCrush, ShellSettings, crush_shells
from metareferee.errors import RefereeError, UnsupportedError
from metareferee.geometry.shells import ShellMesh, joined, surface_mesh

THICKEST = 0.6
"""Largest wall thickness, as a share of the smallest radius of the wall, for which the theory of thin walls is good."""


def wall_mesh(design: Design, coarseness: float, rules: dict[str, Any]) -> ShellMesh:
    """The middle surface of all cells of the test, turned so that the load runs along the third direction.

    coarseness: size of the triangles divided by the thickness of the wall. The recipe also limits their number along the
    cell. These limits are meant for the standard mesh, the last one of the recipe, and other meshes get them in
    proportion. The recipe can also put the block between two plates (support: plates), and let it end at the sides, like
    a printed sample (sides: open).
    """
    assert isinstance(design.shape, Surface)
    size, load = np.diag(design.cell_mm), np.abs(np.asarray(design.load_direction, float))
    axis, thick = int(np.argmax(load)), design.shape.wall_mm
    if np.delete(load, axis).max() > 1e-9 * load[axis]:
        raise UnsupportedError("The load must run along an edge of the cell.", source=design.name)
    share = rules["triangle_over_thickness"][-1] / coarseness
    fewest, most = (share * k for k in rules["triangles_along_cell"])
    side = float(size.min())
    element = float(np.clip(coarseness * thick, side / most, side / fewest))
    order = np.roll(np.arange(3), 2 - axis)  # a turn, not a mirror image
    if between_plates(rules):
        cells, cut = np.ones(3, int), np.zeros(3, bool)
        cells[order], cut[order] = rules["cells"], [open_sides(rules)] * 2 + [True]
        m = surface_mesh(design.shape.equation, size, element, cells=tuple(cells.tolist()), cut=tuple(cut.tolist()))
    else:
        m = surface_mesh(design.shape.equation, size, element)
        cells = np.ones(3, int)
        cells[order] = rules["cells"]
        m = m.tiled(tuple(cells.tolist()))
    return joined(m.nodes[:, order], m.triangles, m.shift[..., order], m.size[order], m.cut[:, order])


def between_plates(rules: dict[str, Any]) -> bool:
    return bool(rules.get("support", "periodic") == "plates")


def open_sides(rules: dict[str, Any]) -> bool:
    return bool(rules.get("sides", "repeat") == "open")


class ShellCrushing:
    """Thin walls along a surface equation, with plastic or rubber-like material, self-contact and friction."""

    name = "shell-crush"
    version = __version__

    def supports(self, design: Design, recipe: Recipe) -> Support:
        if recipe.test != "crushing":
            return Support(False, "This engine only crushes cells.")
        if not isinstance(design.shape, Surface):
            return Support(False, "This engine needs a wall that follows a surface equation.")
        if not all(design.periodic):
            return Support(False, "This engine needs a cell that repeats in every direction.")
        if not np.allclose(design.cell_mm, np.diag(np.diag(design.cell_mm))):
            return Support(False, "This engine needs a cell with right angles.")
        if open_sides(recipe.settings) and not between_plates(recipe.settings):
            return Support(False, "A block with open sides needs two plates.")
        return Support(True)

    def run(
        self, design: Design, recipe: Recipe, material: Material, budget: Budget | None = None, **options: Any
    ) -> RawResult:
        """Options replace single settings of the recipe, for example coarseness=1.5 for smaller triangles."""
        from metareferee.core.fingerprint import exact_fingerprint

        began, code = time.perf_counter(), exact_fingerprint(design)
        result = RawResult(code, recipe.fingerprint, self.name, self.version, "unsupported", material=material.name)
        support = self.supports(design, recipe)
        if not support.ok:
            result.reason = support.reason
            return result
        rules = {**recipe.settings, **options}
        coarseness, flaw = rules.pop("coarseness", rules["triangle_over_thickness"][-1]), rules["flaw"]
        ends = rules.get("plates", "glued")
        still = between_plates(rules) and (ends != "touching" or open_sides(rules))  # the block keeps its width
        settings = ShellSettings(
            strain=rules["strain"], speed=rules["speed"], friction=rules["friction"], damping=rules["damping"],
            side="fixed" if still else rules.get("side", "free"), seed=flaw["seed"],
            wave=flaw["share_of_wall"], plates=ends, plate_friction=rules.get("plate_friction", rules["friction"]),
            thins=bool(rules.get("thins", False)), fold=rules.get("fold", ShellSettings.fold),
        )  # fmt: skip
        kept = ("cells", "strain", "speed", "friction", "damping", "side", "flaw", "triangles_along_cell",
                "support", "sides", "plates", "plate_friction", "thins", "fold")  # fmt: skip
        result.settings = {k: rules[k] for k in kept if k in rules} | {"coarseness": coarseness, "program": "shells.c"}
        assert isinstance(design.shape, Surface)
        thick = design.shape.wall_mm
        try:
            block = wall_mesh(design, coarseness, rules)
            crush = ShellCrush(block, thick, material, settings)
            bent = crush.parts["curved"]
            radius = 1 / float(np.abs(np.linalg.eigvalsh(bent[:, [[0, 2], [2, 1]]])).max())
            facts = {
                "solid_share": float(block.areas.sum() * thick / block.size.prod()),
                "thickness_over_radius": thick / radius,
                "triangles": len(block.triangles),
                "triangle_mm": float(np.sqrt(4 / np.sqrt(3) * np.median(block.areas))),
            }
            if facts["thickness_over_radius"] > THICKEST:
                raise UnsupportedError(
                    "The wall is too thick for this engine, compared with the radius in which it is bent.",
                    source=design.name,
                    advice="Choose a thinner wall. This engine is meant for lattices with up to about 25% solid.",
                )
            r = crush.run(budget.seconds if budget else None)
        except (RefereeError, np.linalg.LinAlgError) as problem:
            result.outcome, result.reason = "failed", getattr(problem, "problem", str(problem))
            return result
        result.outcome, result.reason, result.history = r.outcome, r.reason, r.history
        result.health = {**facts, **r.health}
        result.final_shape = r.shape
        result.steps, result.seconds = r.steps, time.perf_counter() - began
        return result

    def self_test(self) -> list[CaseResult]:
        """A flat wall that buckles, and the stiffness of a gyroid."""
        from metareferee.geometry.library import textbook

        young, poisson = 1000.0, 0.3
        elastic = Material("test", "elastic", "test", youngs_MPa=young, poisson=poisson)
        thick, wall = 0.03, surface_mesh("cos(x)*cos(y) - sin(x)*sin(y)", np.ones(3), 1 / 12)
        h = crush_shells(wall, thick, elastic, strain=0.02, speed=1e-4, contact=False, wave=0.02).history
        # two walls at 45 degrees to the edges of the cell; each one buckles in one wave over the height
        exact = 2 * np.sqrt(2) * young / (1 - poisson**2) * (2 * np.pi) ** 2 * thick**3 / 12
        out = [CaseResult("slender walls: stress behind the first buckling",
                          float(np.interp(0.018, h["strain"], h["stress_MPa"])), 1.01 * exact, 0.03)]  # fmt: skip
        d = textbook("gyroid", density=0.1)
        assert isinstance(d.shape, Surface)
        mesh = surface_mesh(d.shape.equation, np.full(3, 10.0), 0.5)
        h = crush_shells(mesh, d.shape.wall_mm, elastic, strain=0.004, contact=False, wave=0.0).history
        found = float((h["strain"] @ h["stress_MPa"]) / (h["strain"] @ h["strain"]) / young)
        out.append(CaseResult("gyroid with 10% solid: stiffness, from cubes", found, 0.0311, 0.025))
        return out
