# SPDX-License-Identifier: GPL-3.0-or-later
"""The second engine in space: exact answers, the bookkeeping of the contact, and the engine of the main package."""

import itertools

import metareferee_engine_fedoo as plug_in
import numpy as np
import pytest
from metareferee_engine_fedoo import FedooCrush
from metareferee_engine_fedoo.copies import skin_points
from scipy.optimize import brentq

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Grid, cube
from metareferee.engines.native.bodies import SolidCrushing
from metareferee.geometry.bricks import brick_mesh
from metareferee.geometry.library import textbook

PLASTIC, RUBBER, RECIPE = (
    Material.load("house-plastic-1"),
    Material.load("house-rubber-1"),
    Recipe.load("crush-solids-3d"),
)
BLOCK = Design("block", Grid(np.ones((3, 3, 3), bool)), cube(1.0, 3))
SMALL = {"cells": [1, 1, 1], "flaw": {"share_of_wall": 0.0, "seed": 1}}


def test_a_block_of_plastic_becomes_exactly_as_strong_as_its_law_says():
    r = FedooCrush().run(BLOCK, RECIPE, PLASTIC, **SMALL, bricks_along_cell=[2, 2], strain=0.2)
    assert r.outcome == "completed" and r.health["bricks"] == 8
    h, table = r.history, np.array(PLASTIC.hardening)
    assert h["side_strain"] == pytest.approx(h["side_strain_2"], abs=1e-9)
    true, bent = h["stress_MPa"] / (1 + h["side_strain"]) ** 2, -np.log(1 - h["strain"])
    for at in (0.05, 0.1, 0.2):
        found = float(np.interp(at, bent, true))
        exact = np.interp(at - found / PLASTIC.small_strain[0], table[:, 1], table[:, 0])
        assert found == pytest.approx(exact, rel=5e-4)


@pytest.mark.parametrize("side", ["free", "fixed"])
def test_a_block_of_rubber_follows_its_stored_energy(side):
    c1, c2, bulk, high = RUBBER.c1_MPa, RUBBER.c2_MPa, RUBBER.bulk_MPa, 0.7 if side == "free" else 0.95

    def pull(a: float, b: float, c: float) -> float:
        """Force along the side with the stretch a. The other sides have the stretches b and c."""
        volume = a * b * c
        return 2 * a * (c1 + 2 * c2 * (a * a + b * b + c * c - 3)) - 2 * c1 / a + bulk * (volume - 1) * b * c

    width = brentq(lambda w: pull(w, w, high), 0.9, 2) if side == "free" else 1.0
    r = FedooCrush().run(BLOCK, RECIPE, RUBBER, **SMALL, bricks_along_cell=[2, 2], strain=1 - high, side=side)
    assert r.outcome == "completed", r.reason
    assert r.history["stress_MPa"][-1] == pytest.approx(-pull(high, width, width), rel=1e-3)
    assert 1 + r.history["side_strain"][-1] == pytest.approx(width, rel=1e-4)


@pytest.mark.parametrize("copies", [True, False])
def test_every_pair_of_surfaces_meets_exactly_once(copies):
    m = brick_mesh(textbook("body-centred", density=0.3, cell_mm=1.0), 8)
    node, cell, edges, faces, home = skin_points(m.skin, m.skin_shift, copies)
    points = np.column_stack([node, cell])
    assert len(np.unique(points, axis=0)) == len(points)
    assert not cell[:home].any() and cell[home:].any(1).all()  # the points at home come first
    # every triangle keeps its shape, and one of its corners lies at home
    assert (node[faces] == m.skin).all()
    step = m.skin_shift - m.skin_shift[:, :1]
    assert (cell[faces] - cell[faces[:, :1]] == step).all()
    assert (cell[faces] == 0).all(2).any(1).all()
    # the surface is closed, so each side belongs to two triangles, and every edge at home appears once
    names = [tuple(sorted(e)) for e in edges.tolist()]
    assert len(set(names)) == len(names)
    if copies:  # the contact library needs all sides of all triangles
        assert {tuple(sorted(f[[a, b]].tolist())) for f in faces for a, b in ((0, 1), (1, 2), (2, 0))} <= set(names)
    first = int(1.5 * len(faces) + 0.5)  # a closed surface has three edges for every two triangles
    assert len(edges) == first * (14 if copies else 1)
    if not copies:
        return
    around = [np.array(c) for c in itertools.product((-1, 0, 1), repeat=3)]
    assert {tuple(p) for p in points.tolist()} >= {(n, *c.tolist()) for n in np.unique(m.skin) for c in around}
    # two edges with a given distance between their cells: either the first or the second one is the copy, never both
    begins = cell[edges[::first, 0]]  # the cell in which each set of copies begins
    assert len(begins) == 14 and not begins[0].any()
    half = {tuple(c) for c in begins[1:].tolist()}
    assert all((tuple(c) in half) != (tuple(-c) in half) for c in around if c.any())
    assert not (cell[edges[first:]] == 0).all(2).any()  # no copy of an edge touches a point at home


def stacked_plates() -> Design:
    """Thick plates on short pillars. The gap lies at the border of the cell, so a plate meets the copy of another."""
    filled = np.ones((6, 6, 6), bool)
    filled[:, :, 0] = False
    filled[:2, :2, 0] = True
    return Design("plates", Grid(filled), cube(1.0, 3))


def test_both_engines_agree_until_a_gap_closes_and_behind_it(monkeypatch):
    """The gap is as narrow as one brick. An older version of our own engine let such plates pass through each other."""
    monkeypatch.setattr(plug_in, "STEPS", (0.002, 0.002))
    rules = SMALL | {"strain": 0.24, "bricks_along_cell": [6, 6]}
    own, second = (e().run(stacked_plates(), RECIPE, PLASTIC, **rules) for e in (SolidCrushing, FedooCrush))
    assert own.outcome == second.outcome == "completed", second.reason
    a, b = (lambda e, r=r: np.interp(e, r.history["strain"], r.history["stress_MPa"]) for r in (own, second))
    assert b(0.12) == pytest.approx(a(0.12), rel=0.01)
    assert a(0.23) > 2.5 * a(0.12) and b(0.23) == pytest.approx(a(0.23), rel=0.01)
    assert own.health["smallest_gap"] < 1 and second.health["smallest_gap"] < 1


@pytest.mark.parametrize("material, end, near", [("plastic", 0.08, 0.004), ("rubber", 0.04, 0.012)])
def test_both_engines_agree_for_a_lattice(material, end, near):
    """The bricks of both engines are not the same, so the mesh must not be too coarse: four bricks across a strut."""
    rules = {"cells": [1, 1, 1], "strain": end, "bricks_along_cell": [14, 14]}
    lattice, solid = textbook("body-centred", density=0.3, cell_mm=1.0), Material.load(f"house-{material}-1")
    own, second = (e().run(lattice, RECIPE, solid, **rules) for e in (SolidCrushing, FedooCrush))
    at = np.linspace(0.005, end, 16)
    for name, limit in (("stress_MPa", near), ("side_strain", 0.02), ("side_strain_2", 0.02)):
        a, b = (np.interp(at, r.history["strain"], r.history[name]) for r in (own, second))
        assert np.abs(a - b).max() < limit * np.abs(a).max()


def test_what_the_engine_refuses_in_space():
    plates = Recipe.from_dict(
        {"schema": "metareferee/recipe/1"}
        | {k: getattr(RECIPE, k) for k in ("name", "track", "version", "status", "test", "summary")}
        | {"materials": list(RECIPE.materials), "settings": RECIPE.settings | {"support": "plates"}}
    )
    assert "repeats in every direction" in FedooCrush().supports(BLOCK, plates).reason
    assert FedooCrush().supports(BLOCK, RECIPE).ok
