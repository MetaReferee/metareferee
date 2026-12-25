"""Two ways to find the stress at which a perfect lattice buckles.

`sheet-stability` fills the walls of a plane cell with small elements (see modes.py). It is right for thick walls, too.
`beam-stability` replaces every strut by a slender beam (see frames.py). It also works in space, but it knows nothing
about the solid joints, so a real lattice with thick struts buckles later than it says.

Both look at an endless lattice and try patterns that repeat after 1, 2, 3 and more cells. The material counts as
elastic and all movement before buckling as small.
"""

from __future__ import annotations

import time
from fractions import Fraction
from typing import Any

import numpy as np

from metareferee import __version__
from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Struts
from metareferee.core.fingerprint import exact_fingerprint
from metareferee.core.result import RawResult
from metareferee.engines.frames import Frame
from metareferee.engines.interface import Budget, CaseResult, Support
from metareferee.engines.modes import _Squeezed
from metareferee.engines.native.engine import cell_mesh, upright
from metareferee.errors import DesignError, UnsupportedError
from metareferee.geometry.struts import crossings, normalise

Wave = tuple[Fraction, ...]


def waves(repeats: list[int], dim: int, longest: int) -> list[Wave]:
    """All waves that repeat after one of these numbers of cells. A wave and its opposite are the same pattern.

    longest: length of a few very long waves, in cells. In them, whole regions of the lattice sway or bulge together.
    """
    found: dict[Wave, None] = {}
    for n in sorted(repeats):
        for place in np.ndindex(*(n,) * dim):
            q = tuple(Fraction(i, n) for i in place)
            if tuple(-x % 1 for x in q) not in found:
                found[q] = None
    for steps in np.ndindex(*(3,) * dim):  # along the edges and along all diagonals of the cell
        q = tuple(Fraction(int(i) - 1, longest) for i in steps)
        if any(q) and tuple(-x for x in q) not in found:
            found[q] = None
    return list(found)


def summary(strains: dict[Wave, float], stress: float, repeats: list[int]) -> dict[str, Any]:
    """The first pattern, and the stress at which blocks of different size buckle.

    strains: strain at which each wave appears. stress: average stress for the strain 1.
    """
    first = min(strains, key=lambda q: round(strains[q], 9))
    blocks = {n: min(v for q, v in strains.items() if all(n % x.denominator == 0 for x in q)) * stress for n in repeats}
    return {
        "buckling_strain": strains[first],
        "buckling_MPa": strains[first] * stress,
        "pattern_cells": [x.denominator for x in first],
        "block_cells": list(blocks),
        "block_buckling_MPa": list(blocks.values()),
        "stiffness_MPa": stress,
    }


class SheetStability:
    """Plane cells with walls of any thickness."""

    name = "sheet-stability"
    version = __version__

    def supports(self, design: Design, recipe: Recipe) -> Support:
        if recipe.test != "stability":
            return Support(False, "This engine only looks for buckling.")
        if design.dim != 2:
            return Support(False, "This engine only knows plane cells.")
        if not all(design.periodic) or not np.allclose(design.cell_mm, np.diag(np.diag(design.cell_mm))):
            return Support(False, "This engine needs a cell with right angles that repeats in every direction.")
        return Support(True)

    def run(
        self, design: Design, recipe: Recipe, material: Material, budget: Budget | None = None, **options: Any
    ) -> RawResult:
        """Option `across`: elements across the thinnest wall."""
        began, rules = time.perf_counter(), recipe.settings
        r = RawResult(exact_fingerprint(design), recipe.fingerprint, self.name, self.version, "unsupported")
        r.material = material.name
        support = self.supports(design, recipe)
        if not support.ok:
            r.reason = support.reason
            return r
        across, repeats = options.get("across", rules["elements_across_wall"][-1]), rules["repeats"]["plane"]
        r.settings = {
            "across": across,
            "repeats": repeats,
            "longest_wave": rules["longest_wave"],
            "side": rules["side"],
        }
        try:
            mesh, facts = cell_mesh(upright(design), {**rules, "cells": [1, 1]}, across)
        except (DesignError, UnsupportedError) as problem:
            r.outcome, r.reason = "failed", problem.problem
            return r
        cell = _Squeezed(mesh, material.lame_MPa, material.shear_MPa, rules["side"] == "free", rules["average"])
        strains = {q: cell.wave((q[0], q[1])) for q in waves(repeats, 2, rules["longest_wave"])}
        r.outcome, r.health = "completed", {**facts, **summary(strains, cell.stress, repeats)}
        if material.hardening:
            r.health["yield_strain"] = cell.first_yield(material.hardening[0][0], rules["yield_share"])
        r.seconds = time.perf_counter() - began
        return r

    def self_test(self) -> list[CaseResult]:
        """A square grid with thin walls. Solid joints and the coarse mesh make it a little stronger than beams."""
        from metareferee.geometry.library import textbook

        recipe, solid = Recipe.load("stability"), Material.load("unit-elastic")
        wall, e = 0.02, 1 / (1 - 0.3**2)
        got = self.run(textbook("square", radius_mm=wall / 2, cell_mm=1.0), recipe, solid, across=4).health
        return [CaseResult("square grid with thin walls: stress", got["buckling_MPa"],
                           5.687832 * e * wall**3 / 12, 0.10)]  # fmt: skip


class BeamStability:
    """Lattices of slender struts in the plane and in space."""

    name = "beam-stability"
    version = __version__

    def supports(self, design: Design, recipe: Recipe) -> Support:
        if recipe.test != "stability":
            return Support(False, "This engine only looks for buckling.")
        if not isinstance(design.shape, Struts):
            return Support(False, "This engine needs a list of struts.")
        if crossings(normalise(design.shape), design.cell_mm):
            return Support(False, "Some struts cross without a common joint, so their ends are unknown.")
        return Support(True)

    def run(
        self, design: Design, recipe: Recipe, material: Material, budget: Budget | None = None, **options: Any
    ) -> RawResult:
        began, rules = time.perf_counter(), recipe.settings
        r = RawResult(exact_fingerprint(design), recipe.fingerprint, self.name, self.version, "unsupported")
        r.material = material.name
        support = self.supports(design, recipe)
        if not support.ok:
            r.reason = support.reason
            return r
        assert isinstance(design.shape, Struts)
        shape, plane = normalise(design.shape), design.dim == 2
        youngs, poisson = material.small_strain
        stiff = youngs / (1 - poisson**2) if plane else youngs  # a plane wall cannot become wider
        parts, repeats = rules["parts_per_strut"], rules["repeats"]["plane" if plane else "space"]
        frame = Frame(shape, design.cell_mm, stiff, poisson, parts=parts)
        load = np.asarray(design.load_direction, float)
        load = load / np.linalg.norm(load)
        strain, stress = frame.squeezed(load)
        length = np.linalg.norm(shape.vectors_mm(design.cell_mm), axis=1)
        r.settings = {"parts_per_strut": parts, "repeats": repeats, "longest_wave": rules["longest_wave"]}
        r.health = {"smallest_length_over_diameter": float((length / (2 * shape.radius_mm)).min())}
        if stress < 1e-9 * stiff:
            r.outcome, r.reason = "failed", "The lattice gives way without any resistance."
            return r
        forces = frame.forces(strain)
        strains = {
            q: frame.buckling(forces, np.array(q, float)) for q in waves(repeats, design.dim, rules["longest_wave"])
        }
        r.outcome = "completed"
        r.health |= summary(strains, stress, repeats)
        if material.hardening:
            r.health["yield_strain"] = material.hardening[0][0] / frame.highest_stress(strain)
        r.seconds = time.perf_counter() - began
        return r

    def self_test(self) -> list[CaseResult]:
        """The sway of a square grid in the plane and of a cubic grid in space (Appendix A3 of the plan)."""
        from metareferee.geometry.library import textbook

        recipe, solid, out = Recipe.load("stability"), Material.load("unit-elastic"), []
        r = 0.01
        for name, bend in (("square", (2 * r) ** 3 / 12 / (1 - 0.3**2)), ("simple-cubic", np.pi * r**4 / 4)):
            got = self.run(textbook(name, radius_mm=r, cell_mm=1.0), recipe, solid).health
            out.append(CaseResult(f"{name} grid: stress", got["buckling_MPa"], 5.687832 * bend, 3e-3))
        return out
