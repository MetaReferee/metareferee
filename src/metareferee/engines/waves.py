"""Track W: which vibrations can travel through an endless lattice, and which ones are blocked?

A wave in a repeating lattice is described by its wave vector q, the share of a full swing by which each cell lags
behind its neighbour in each direction. For every q, only certain frequencies are possible. If no q allows a frequency,
waves of this frequency cannot travel, and the lattice blocks them. Such a range is called a band gap.

There are two methods: small elements for plane cells with walls of any thickness, and beams for slender struts in the
plane and in space. All frequencies are given as a share of c / a, where c is the speed of sound in a thin bar of the
solid, and a is the edge length of a square or cube with the same volume as the cell. Such a number does not depend on
the size of the cell, nor on the stiffness of the solid.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.linalg import eig
from scipy.sparse import csc_matrix, identity
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh, splu

from metareferee import __version__
from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Struts
from metareferee.core.fingerprint import exact_fingerprint
from metareferee.core.result import RawResult
from metareferee.engines.frames import Frame
from metareferee.engines.interface import Budget, CaseResult, Support
from metareferee.engines.modes import _CORNERS, _POINTS, _Squeezed
from metareferee.engines.native.engine import cell_mesh, upright
from metareferee.errors import DesignError, UnsupportedError
from metareferee.geometry.struts import crossings, normalise

Vibration = Callable[[np.ndarray], np.ndarray]
"""A function that gives the lowest frequencies of all waves with one wave vector."""


def wave_vectors(dim: int, steps: int) -> np.ndarray:
    """An even grid of wave vectors from 0 to 1 in every direction. A wave and its opposite count once."""
    grid = np.stack(np.meshgrid(*[np.arange(steps)] * dim, indexing="ij"), -1).reshape(-1, dim)
    seen: dict[tuple[int, ...], None] = {}
    for q in map(tuple, grid.tolist()):
        if tuple(-x % steps for x in q) not in seen:
            seen[q] = None
    return np.array(list(seen)) / steps


def blocked(q: np.ndarray, frequency: np.ndarray, least: float) -> list[tuple[float, float, int]]:
    """Ranges without any wave: (lower end, upper end, number of bands below).

    frequency: one line per wave vector, with the frequencies in rising order.
    least: ranges narrower than this share of their middle are left out, because the grid could just have missed a wave.
    """
    top, bottom = frequency[:, :-1].max(0), frequency[:, 1:].min(0)
    wide = 2 * (bottom - top) > least * (bottom + top)
    return [(float(top[k]), float(bottom[k]), int(k) + 1) for k in np.flatnonzero(wide)]


def sharpen(
    solve: Vibration, q: np.ndarray, frequency: np.ndarray, gap: tuple[float, float, int], step: float, rounds: int
) -> tuple[float, float]:
    """Move from the best points of the grid to the true ends of a blocked range, in ever smaller steps."""
    ends = []
    for band, sign in ((gap[2] - 1, 1.0), (gap[2], -1.0)):  # highest point of the band below, lowest of the one above
        k = int(np.argmax(sign * frequency[:, band]))
        here, best, size = q[k].copy(), sign * frequency[k, band], step
        for _ in range(rounds):
            size /= 2
            for axis in range(q.shape[1]):
                for way in (size, -size):
                    other = here.copy()
                    other[axis] += way
                    value = sign * solve(other)[band]
                    if value > best * (1 + sign * 1e-9):
                        here, best = other, value
        ends.append(sign * best)
    return float(ends[0]), float(ends[1])


def weakest_decay(inside: np.ndarray, onward: np.ndarray) -> float:
    """By which factor the least damped wave of one frequency shrinks from cell to cell along the load.

    inside, onward: stiffness minus mass times frequency squared, within a cell and from a cell to the next one. A wave
    z^n fulfils (onward z + inside + onward^H / z) u = 0. Solutions come in pairs z and 1/z. If a wave can travel, the
    answer is 1.
    """
    linked = np.abs(onward) > 1e-12 * np.abs(inside).max()
    here, there = np.flatnonzero(linked.any(1)), np.flatnonzero(linked.any(0))
    border = np.union1d(here, there)
    rest = np.setdiff1d(np.arange(len(inside)), border)
    if len(rest):  # all other places follow the border
        inside = inside[np.ix_(border, border)] - inside[np.ix_(border, rest)] @ np.linalg.solve(
            inside[np.ix_(rest, rest)], inside[np.ix_(rest, border)]
        )
        onward = onward[np.ix_(border, border)]
    n, one = len(border), np.eye(len(border))
    nothing = np.zeros((n, n))
    z = eig(
        np.block([[nothing, one], [-onward.conj().T, -inside]]),
        np.block([[one, nothing], [nothing, onward]]),
        right=False,
    )
    size = np.abs(z[np.isfinite(z)])
    size = size[(size > 1e-12) & (size <= 1 + 1e-7)]
    return float(min(size.max(initial=0.0), 1.0))


def summary(
    solve: Vibration,
    decay: Callable[[float], float],
    dim: int,
    rules: dict[str, Any],
    unit: float,
    tell: Callable[[str], None] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The bands on a grid of wave vectors, the blocked ranges, and how strongly the widest one weakens a wave.

    unit: one frequency unit of the solver, divided by c / a.
    """
    steps = rules["wave_steps"]["plane" if dim == 2 else "space"]
    q = wave_vectors(dim, steps)
    frequency = np.array([solve(v) for v in q])
    gaps = blocked(q, frequency, rules["narrowest"])
    widest = sorted(gaps, key=lambda g: (g[0] - g[1]) / (g[0] + g[1]))[: rules["ranges"]]
    ranges = []
    for g in widest:
        low, high = sharpen(solve, q, frequency, g, 1 / steps, rules["rounds"])
        if 2 * (high - low) > rules["narrowest"] * (high + low):
            ranges.append((low, high, g[2]))
    ranges.sort(key=lambda g: (g[0] - g[1]) / (g[0] + g[1]))
    axis = np.zeros((rules["steps_along_load"], dim))
    axis[:, -1] = np.linspace(0, 0.5, len(axis))
    straight = np.array([solve(v) for v in axis])
    along = sorted(blocked(axis, straight, rules["narrowest"]), key=lambda g: (g[0] - g[1]) / (g[0] + g[1]))
    h: dict[str, Any] = {
        "blocked": [[g[0] * unit, g[1] * unit] for g in ranges],
        "bands_below": [g[2] for g in ranges],
        "blocked_along_load": [[g[0] * unit, g[1] * unit] for g in along[: rules["ranges"]]],
        "highest_frequency": float(frequency[:, -1].min() * unit),
    }
    if ranges:
        h["decay_per_cell"] = decay(0.5 * (ranges[0][0] + ranges[0][1]))
    return {"wave_vector": q, "frequency": frequency * unit, "line": axis, "line_frequency": straight * unit}, h


class SheetWaves:
    """Plane cells with walls of any thickness, made of small elements. Movement stays in the plane."""

    name = "sheet-waves"
    version = __version__

    def supports(self, design: Design, recipe: Recipe) -> Support:
        if recipe.test != "waves":
            return Support(False, "This engine only calculates waves.")
        if design.dim != 2:
            return Support(False, "This engine only knows plane cells.")
        if not all(design.periodic) or not np.allclose(design.cell_mm, np.diag(np.diag(design.cell_mm))):
            return Support(False, "This engine needs a cell with right angles that repeats in every direction.")
        return Support(True)

    def run(
        self, design: Design, recipe: Recipe, material: Material, budget: Budget | None = None, **options: Any
    ) -> RawResult:
        """Option `across`: elements across the thinnest wall."""
        began, rules = time.perf_counter(), {**recipe.settings, **options}
        r = RawResult(exact_fingerprint(design), recipe.fingerprint, self.name, self.version, "unsupported")
        r.material = material.name
        support = self.supports(design, recipe)
        if not support.ok:
            r.reason = support.reason
            return r
        across, count = rules.get("across", rules["elements_across_wall"][-1]), rules["bands"]["plane"]
        r.settings = {"across": across, "bands": count, "wave_steps": rules["wave_steps"]["plane"]}
        try:
            mesh, facts = cell_mesh(upright(design), {**rules, "cells": [1, 1]}, across)
        except (DesignError, UnsupportedError) as problem:
            r.outcome, r.reason = "failed", problem.problem
            return r
        cell = _Squeezed(mesh, material.lame_MPa, material.shear_MPa, True, rules["average"])
        corner = np.array([(0.25 * (1 + _CORNERS @ np.diag(p)).prod(1)) for p in _POINTS])  # points, corners
        even = np.einsum("qn,qm,eq->enm", corner, corner, cell.area)
        lumped = np.zeros_like(even)
        lumped[:, range(4), range(4)] = even.sum(2)
        weight = 0.5 * (even + lumped)  # the errors of both ways to spread the mass nearly cancel each other
        mass = np.einsum("enm,ab->enamb", weight, np.eye(2)).reshape(len(even), 8, 8)
        every = np.arange(2 * len(mesh.nodes))
        young, _ = material.small_strain
        side = float(np.sqrt(mesh.size.prod()))
        slow = -1e-3 * young / side**2  # a little below zero, so that the matrix can always be solved
        start = np.random.default_rng(1).normal(size=len(every)).astype(complex)

        def solve(q: np.ndarray) -> np.ndarray:
            turn = np.repeat(np.exp(2j * np.pi * (mesh.shift @ np.asarray(q, float))), 2, axis=1)
            both = turn.conj()[:, :, None] * turn[:, None, :]
            k, m = cell.assemble(cell.k * both, every), cell.assemble(mass * both, every)
            inverse = splu((k - slow * m).tocsc())
            back = LinearOperator(k.shape, inverse.solve, dtype=complex)
            try:
                w = eigsh(k, count, m, sigma=slow, OPinv=back, v0=start, tol=1e-8, return_eigenvectors=False)
            except ArpackNoConvergence as stuck:
                raise UnsupportedError("The search for frequencies did not end.", source=design.name) from stuck
            return np.asarray(np.sqrt(np.maximum(np.sort(w.real), 0)))

        def decay(w: float) -> float:
            step = (
                mesh.shift[:, None, :, 1] - mesh.shift[:, :, None, 1]
            )  # cells between the two corners, along the load
            step = np.repeat(np.repeat(step, 2, 1), 2, 2)
            d = cell.k - w**2 * mass
            return _condensed(cell.assemble(d * (step == 0), every), cell.assemble(d * (step == 1), every))

        try:
            r.history, health = summary(solve, decay, 2, rules, side / (2 * np.pi * np.sqrt(young)))
        except UnsupportedError as problem:
            r.outcome, r.reason = "failed", problem.problem
            return r
        r.outcome, r.health, r.seconds = "completed", {**facts, **health}, time.perf_counter() - began
        return r

    def self_test(self) -> list[CaseResult]:
        """Sound in a solid block: a push travels with the speed of a restrained bar, and a shake with that of shear."""
        from metareferee.core.design import Grid

        solid = Material.load("unit-elastic")
        block = Design("block", Grid(np.ones((8, 8), bool)), np.eye(2))
        r = self.run(block, Recipe.load("waves"), solid, outline="pixels", wave_steps={"plane": 8, "space": 4})
        young = solid.small_strain[0]
        at = 1  # the second wave along the load
        q, f = r.history["line"][at, 1], r.history["line_frequency"][at]
        return [
            CaseResult("solid block: slow wave", f[0], q * np.sqrt(solid.shear_MPa / young), 2e-3),
            CaseResult("solid block: fast wave", f[1], q * np.sqrt(solid.side_restrained_MPa / young), 2e-3),
        ]


def _condensed(inside: csc_matrix, onward: csc_matrix) -> float:
    """weakest_decay for large sparse matrices: first, everything that has no neighbour in another cell is left out."""
    linked = abs(onward)
    border = np.union1d(np.flatnonzero(linked.sum(1).A1 if hasattr(linked.sum(1), "A1") else np.ravel(linked.sum(1))),
                        np.flatnonzero(np.ravel(linked.sum(0))))  # fmt: skip
    rest = np.setdiff1d(np.arange(inside.shape[0]), border)
    middle = inside[rest][:, rest] + 0 * identity(len(rest), format="csc")
    across = inside[rest][:, border].toarray()
    small = inside[border][:, border].toarray() - inside[border][:, rest] @ splu(middle.tocsc()).solve(across)
    return weakest_decay(np.asarray(small), onward[border][:, border].toarray())


class BeamWaves:
    """Lattices of slender struts in the plane and in space."""

    name = "beam-waves"
    version = __version__

    def supports(self, design: Design, recipe: Recipe) -> Support:
        if recipe.test != "waves":
            return Support(False, "This engine only calculates waves.")
        if not isinstance(design.shape, Struts):
            return Support(False, "This engine needs a list of struts.")
        if not all(design.periodic):
            return Support(False, "This engine needs a cell that repeats in every direction.")
        if crossings(normalise(design.shape), design.cell_mm):
            return Support(False, "Some struts cross without a common joint, so their ends are unknown.")
        return Support(True)

    def run(
        self, design: Design, recipe: Recipe, material: Material, budget: Budget | None = None, **options: Any
    ) -> RawResult:
        began, rules = time.perf_counter(), {**recipe.settings, **options}
        r = RawResult(exact_fingerprint(design), recipe.fingerprint, self.name, self.version, "unsupported")
        r.material = material.name
        support = self.supports(design, recipe)
        if not support.ok:
            r.reason = support.reason
            return r
        from metareferee.engines.native.lattice import standing

        lattice, plane = standing(design), design.dim == 2
        assert isinstance(lattice.shape, Struts)
        shape, (young, poisson) = normalise(lattice.shape), material.small_strain
        # a wall that cannot become wider is stiffer than a bar
        frame = Frame(
            shape, lattice.cell_mm, young / (1 - poisson**2) if plane else young, poisson, 1.0, rules["parts_per_strut"]
        )
        count = min(rules["bands"]["plane" if plane else "space"], frame.size)
        side = float(abs(np.linalg.det(lattice.cell_mm)) ** (1 / design.dim))
        length = np.linalg.norm(shape.vectors_mm(lattice.cell_mm), axis=1)
        r.settings = {"parts_per_strut": rules["parts_per_strut"], "bands": count,
                      "wave_steps": rules["wave_steps"]["plane" if plane else "space"]}  # fmt: skip

        def decay(w: float) -> float:
            step = frame.shift[:, None, :, -1] - frame.shift[:, :, None, -1]
            d, out = frame.k - w**2 * frame.m, []
            for part in (step == 0, step == 1):
                whole = np.zeros((frame.size, frame.size))
                np.add.at(whole, (frame.dof[:, :, None], frame.dof[:, None, :]), d * part)
                out.append(whole)
            return weakest_decay(*out)

        r.history, health = summary(
            lambda q: frame.frequencies(q, count), decay, design.dim, rules, side / (2 * np.pi * np.sqrt(young))
        )
        r.health = {"smallest_length_over_diameter": float((length / (2 * shape.radius_mm)).min()), **health}
        r.outcome, r.seconds = "completed", time.perf_counter() - began
        return r

    def self_test(self) -> list[CaseResult]:
        """A straight bar that repeats: its waves are those of a thin bar and of a slender beam."""
        from metareferee.core.design import struts_from_list

        radius, solid = 0.02, Material.load("unit-elastic")
        bar = Design("bar", struts_from_list([[0.5, 0.5, 0.0]], [(0, 0, (0, 0, 1))], radius), np.eye(3))
        r = self.run(bar, Recipe.load("waves"), solid, wave_steps={"plane": 4, "space": 2})
        q, f = float(r.history["line"][2, 2]), r.history["line_frequency"][2]
        bend = 2 * np.pi * q**2 * radius / 2  # frequency of bending, in units of the speed in a bar over the length
        push = q
        return [
            CaseResult("straight bar: bending wave", float(f[np.argmin(abs(f - bend))]), bend, 2e-3),
            CaseResult("straight bar: stretching wave", float(f[np.argmin(abs(f - push))]), push, 2e-3),
        ]
