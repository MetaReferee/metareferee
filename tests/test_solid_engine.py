"""The engine for solids in space, against formulas, against itself, and from a design to a card."""

from __future__ import annotations

import ctypes
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import brentq

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Grid, cube
from metareferee.engines.native import solids
from metareferee.engines.native.bodies import SolidCrushing, body_mesh, share_inside_bricks
from metareferee.engines.native.shells import to_triangles
from metareferee.engines.native.solids import SolidCrush, SolidSettings, crush_solid
from metareferee.geometry import bricks
from metareferee.geometry.bricks import FLATTEST, BrickMesh, brick_mesh, solid_share
from metareferee.geometry.library import textbook
from metareferee.tracks.crushing import run_crushing

pytestmark = pytest.mark.skipif(solids.library() is None, reason="this computer has no C compiler")
PLASTIC, RUBBER = Material.load("house-plastic-1"), Material.load("house-rubber-1")
ELASTIC = Material("test", "elastic", "test", youngs_MPa=1000.0, poisson=0.3)


def blocks(filled: np.ndarray, size: tuple[float, float, float], cut=(False, False, False)) -> BrickMesh:
    """Plain cubes without any smoothing."""
    return brick_mesh(
        Design("blocks", Grid(filled), np.diag(size).astype(float)), min(filled.shape), cut=cut, smooth=False
    )


def quick_recipe(**changes) -> Recipe:
    r = Recipe.load("crush-solids-3d")
    return replace(r, settings={**r.settings, "cells": [1, 1, 1], "bricks_along_cell": [8, 12], **changes})


# ---- the mesh -----------------------------------------------------------


@pytest.mark.parametrize(
    "name, density, n, exact",
    [("body-centred", 0.2, 24, 0.16548), ("octet", 0.2, 24, 0.16450), ("gyroid", 0.3, 24, None),
     ("simple-cubic", 0.2, 12, 0.16503)],
)  # fmt: skip
def test_the_bricks_hold_the_right_amount_of_solid(name, density, n, exact):
    """The exact shares come from a computer drawing of the struts (verification/strut_stiffness.py)."""
    d = textbook(name, density=density, cell_mm=10.0)
    m = brick_mesh(d, n)
    assert m.volumes.sum() / m.size.prod() == pytest.approx(exact or solid_share(d, 200), rel=5e-3)
    assert m.openings.min() > FLATTEST * (10 / n) ** 3  # no brick is squashed
    # the skin is closed: every side of a triangle belongs to exactly two of them, in opposite directions
    x = np.round((m.nodes[m.skin] + m.skin_shift * m.size) % m.size, 6) % m.size
    sides = {}
    for t in x:
        for k in range(3):
            a, b = tuple(t[k]), tuple(t[(k + 1) % 3])
            sides[a, b] = sides.get((a, b), 0) + 1
    assert all(sides.get((b, a), 0) == n for (a, b), n in sides.items())


@pytest.mark.parametrize("name, n", [("body-centred", 16), ("body-centred", 21), ("octet", 24), ("kelvin", 24)])
def test_nothing_touches_in_the_sharp_corners_between_struts(name, n):
    """There, the bricks are narrow, and nodes of two struts lie very close to each other from the start."""
    d = textbook(name, density=0.2, cell_mm=1.0)
    r = crush_solid(brick_mesh(d, n), 0.1, PLASTIC, strain=2e-3, speed=8e-3, flaw=0.0)
    assert r.history["contact"].max() == 0


def test_the_slope_of_the_fit_is_right():
    """The search for the best places of the nodes only works if it knows how its energy changes."""
    design, found = textbook("octet", density=0.2, cell_mm=1.0), []

    def keep(energy, y, rounds, past):
        found.append((energy, y))
        return y

    with pytest.MonkeyPatch.context() as change:
        change.setattr(bricks, "_downhill", keep)
        brick_mesh(design, 12)
    rng = np.random.default_rng(1)
    energy, y = found[1]  # the second search also knows the sharp lines between the struts
    y = y + 0.05 * rng.normal(size=y.shape)
    way = rng.normal(size=y.shape)
    slope = (energy(y + 1e-6 * way)[0] - energy(y - 1e-6 * way)[0]) / 2e-6
    assert float((energy(y)[1] * way).sum()) == pytest.approx(slope, rel=1e-5)


def test_empty_corners_between_struts_stay_open():
    """Otherwise, two sides of a sharp corner could lie exactly on top of each other, and the second program stops."""
    m = brick_mesh(textbook("body-centred", density=0.2, cell_mm=1.0), 16)
    x, skin = m.nodes, m.nodes[m.skin] + m.skin_shift * m.size
    for node in np.unique(m.skin):
        apart = skin - np.rint((skin.mean(1) - x[node]) / m.size)[:, None] * m.size
        others = (m.skin != node).all(1) & (np.linalg.norm(apart.mean(1) - x[node], axis=1) < 0.1)
        assert to_triangles(np.repeat(x[node][None], others.sum(), 0), apart[others]).min() > 0.15 / 16


def test_the_skin_looks_outwards():
    m = blocks(np.pad(np.ones((2, 2, 2), bool), 1), (4, 4, 4))
    x = m.nodes[m.skin] + m.skin_shift * m.size
    volume = np.einsum("ti,ti->t", x[:, 0], np.cross(x[:, 1], x[:, 2])).sum() / 6
    assert volume == pytest.approx(8) and len(m.skin) == 48


def test_a_block_that_ends_has_no_skin_at_the_plates():
    m = blocks(np.ones((3, 3, 3), bool), (3, 3, 3), cut=(False, False, True))
    assert len(m.skin) == 0 and (m.cut[:, 2] != 0).sum() == 18 and not m.shift[..., 2].any()
    m = blocks(np.ones((3, 3, 3), bool), (3, 3, 3), cut=(True, True, True))
    assert len(m.skin) == 0 and len(m.nodes) == 64 and not m.shift.any()


# ---- a brick against formulas -------------------------------------------


def test_the_engine_passes_its_own_reference_cases():
    assert all(c.ok for c in SolidCrushing().self_test())


def test_an_elastic_block_with_free_sides():
    r = crush_solid(blocks(np.ones((3, 3, 3), bool), (1, 1, 1)), 0.1, ELASTIC, strain=0.3, flaw=0.0)
    e = np.array([0.1, 0.2, 0.28])
    bent = -np.log(1 - e)
    # true stress times the area, which grows with the sideways strain
    assert np.interp(e, r.history["strain"], r.history["stress_MPa"]) == pytest.approx(
        1000 * bent * np.exp(0.6 * bent), rel=1e-3
    )
    assert abs(r.history["side_stress_MPa"]).max() < 0.1 and r.health["energy_account_error"] < 1e-6


@pytest.mark.parametrize("material, exact", [(ELASTIC, 0.0060513), (RUBBER, 0.0067105)], ids=["elastic", "rubber"])
def test_a_lattice_is_as_stiff_as_an_exact_drawing_of_it(material, exact):
    """The struts are round and meet in sharp corners. verification/exact_struts.py fills an exact drawing of them with
    curved tetrahedra. Rubber hardly changes its volume, and simple bricks would lock: an older version was 30% off."""
    m = brick_mesh(textbook("body-centred", density=0.2, cell_mm=1.0), 21)
    r = crush_solid(m, 0.19, material, strain=0.012, speed=1e-3, flaw=0.0, contact=False)
    start = np.interp(0.006, r.history["strain"], r.history["stress_MPa"]) / 0.006 / material.small_strain[0]
    assert start == pytest.approx(exact, rel=0.04)


def test_a_lattice_that_could_buckle_gets_this_shape_as_a_flaw():
    """Otherwise, its struts stay straight for too long, and the peak of the stress depends on the speed of the test."""
    design, rules = textbook("octet", density=0.1, cell_mm=1.0), Recipe.load("crush-solids-3d").settings
    rules = rules | {"cells": [1, 1, 1], "bricks_along_cell": [24, 24]}
    bent, straight = (body_mesh(design, 4, rules | {"flaw": rules["flaw"] | change}).nodes
                      for change in ({}, {"buckling_share_of_wall": 0}))  # fmt: skip
    away = np.linalg.norm(bent - straight, axis=1)
    thick = 2 * design.shape.radius_mm.min()
    assert 0.03 * thick < away.max() < 0.051 * thick
    # joints hardly move, and the middle of a strut moves most
    joint = np.linalg.norm(straight - np.round(2 * straight) / 2, axis=1) < 0.5 * thick
    assert away[joint].max() < 0.5 * away.max()
    # a body-centred lattice only bends and never buckles
    other = textbook("body-centred", density=0.2, cell_mm=1.0)
    a, b = (body_mesh(other, 4, rules | {"flaw": rules["flaw"] | change}).nodes
            for change in ({}, {"buckling_share_of_wall": 0}))  # fmt: skip
    assert np.array_equal(a, b)


def test_a_wall_between_plates_buckles_at_the_right_stress():
    """A wall of four bricks, ten times as high as thick, glued to both plates and endless along its width."""
    filled = np.zeros((40, 1, 40), bool)
    filled[18:22] = True
    m = blocks(filled, (40, 1, 40), cut=(False, False, True))
    r = crush_solid(m, 4.0, ELASTIC, strain=0.06, side="fixed", speed=2e-4, flaw=0.02, contact=False)
    strong = 1000 / (1 - 0.3**2)
    bend = 4 * np.pi**2 * strong * 4**3 / 12 / 40**2  # force per width at which a clamped wall bends sideways
    shear = 5 / 6 * 4 * ELASTIC.shear_MPa
    exact = bend / (1 + bend / shear) / 40
    # until then the wall has become shorter by this share, and thicker as well
    exact *= 1 + exact * 10 / strong * (2 + 3 * 0.3 / 0.7)
    # before it buckles, a fast wall overshoots a little; behind this point its stress hardly rises
    assert np.interp(0.055, r.history["strain"], r.history["stress_MPa"]) == pytest.approx(exact, rel=0.05)


def stressed(material: Material, seed: int = 0) -> SolidCrush:
    """A few bricks in a distorted shape."""
    m = blocks(np.pad(np.ones((2, 2, 2), bool), 1), (4, 4, 4))
    c = SolidCrush(m, 0.1, material, SolidSettings(flaw=0.0, friction=0.0))
    c.kept["x"][:] += 0.08 * np.random.default_rng(seed).uniform(-1, 1, c.kept["x"].size)
    return c


def energy_and_force(c: SolidCrush) -> tuple[float, np.ndarray]:
    c.kept["f"][:], c.cell.contact, c.cell.stored = 0, 0, 0
    c.forces(ctypes.byref(c.cell))
    return c.cell.stored + c.cell.contact, c.kept["f"].copy()


def test_the_forces_of_rubber_are_the_slope_of_its_energy():
    c = stressed(RUBBER)
    c.cell.viscosity = 0
    _, force = energy_and_force(c)
    x, tiny = c.kept["x"], 1e-5
    for k in np.random.default_rng(1).choice(len(x), 12, replace=False):
        there = []
        for sign in (1, -1):
            x[k] += sign * tiny
            there.append(energy_and_force(c)[0])
            x[k] -= sign * tiny
        assert (there[1] - there[0]) / (2 * tiny) == pytest.approx(force[k], rel=1e-5, abs=1e-6)


def test_the_guard_against_flat_corners_follows_an_energy():
    c = stressed(ELASTIC)
    c.kept["xo"][:] = c.kept["x"]  # nothing moves, so only the guard pushes
    c.cell.guard_start, c.kept["watch"][:] = 1.5, 1
    _, force = energy_and_force(c)
    x, tiny = c.kept["x"], 1e-5
    assert np.abs(force).max() > 1
    for k in np.random.default_rng(1).choice(len(x), 12, replace=False):
        there = []
        for sign in (1, -1):
            x[k] += sign * tiny
            c.kept["xo"][:] = x
            there.append(energy_and_force(c)[0])
            x[k] -= sign * tiny
        assert (there[1] - there[0]) / (2 * tiny) == pytest.approx(force[k], rel=1e-5, abs=1e-6)


def test_a_turned_brick_carries_its_stress_along():
    """A stressed block that turns as a whole keeps its stress, and its forces turn too."""
    c = stressed(ELASTIC)
    c.cell.viscosity = 0
    _, before = energy_and_force(c)
    a = np.radians(3)
    turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    middle = np.full(3, 2.0)
    for _ in range(30):  # a quarter turn
        x = c.kept["x"].reshape(-1, 3)
        c.kept["xo"][:] = x.ravel()
        x[:] = (x - middle) @ turn.T + middle
        _, force = energy_and_force(c)
    whole = np.linalg.matrix_power(turn, 30)
    assert force.reshape(-1, 3) == pytest.approx(before.reshape(-1, 3) @ whole.T, abs=2e-3 * np.abs(before).max())


# ---- contact ------------------------------------------------------------


def slit(gap: float) -> tuple[SolidCrush, int]:
    """Two blocks on top of each other with a narrow gap between them."""
    filled = np.zeros((6, 6, 12), bool)
    filled[1:5, 1:5, 1:5] = filled[2:4, 2:4, 7:11] = True
    m = blocks(filled, (6, 6, 12))
    x = m.nodes.copy()
    upper = x[:, 2] > 6
    x[upper] += [0.13, 0.21, gap - 2]
    c = SolidCrush(replace(m, nodes=x), 0.1, ELASTIC, SolidSettings(flaw=0.0, friction=0.0))
    c._pairs()
    return c, int(upper.sum())


def test_two_blocks_push_along_the_slope_of_an_energy():
    c, _ = slit(0.05)
    # the gap was wide at the start, so the surfaces are partners
    c.x0 = c.x0 + np.where(c.x0[:, 2:] > 5.02, [[0, 0, 2.0]], 0)
    c._pairs()
    assert c.cell.pairs > 0
    _, force = energy_and_force(c)
    assert np.abs(force).max() > 1 and np.allclose(force.reshape(-1, 3).sum(0), 0, atol=1e-6)
    x, tiny = c.kept["x"], 1e-6
    for k in np.flatnonzero(np.abs(force) > 0.01 * np.abs(force).max())[::7]:
        there = []
        for sign in (1, -1):
            x[k] += sign * tiny
            c.kept["xo"][:] = x
            there.append(energy_and_force(c)[0])
            x[k] -= sign * tiny
        assert (there[1] - there[0]) / (2 * tiny) == pytest.approx(force[k], rel=1e-3)


@pytest.mark.parametrize("layers", [1, 2])
def test_a_gap_closes_and_then_carries_load(layers):
    """A slit through the whole block closes after 25% strain. It is one or two bricks wide."""
    height = 4 * layers
    filled = np.ones((3, 3, height), bool)
    filled[:, :, height // 2 - 1 : height // 2 - 1 + layers] = False
    r = crush_solid(blocks(filled, (3, 3, height)), 0.1, ELASTIC, strain=0.29, side="fixed", flaw=0.0, speed=2e-3)
    h = r.history
    assert abs(np.interp(0.2, h["strain"], h["stress_MPa"])) < 0.05
    # each node of both surfaces pushes with k (d - gap) d / gap, and the solid is as strong as its strain says
    stiff, d = ELASTIC.side_restrained_MPa, 0.1
    solid = lambda gap: stiff * np.log(0.75 * height / (0.72 * height - gap))  # noqa: E731
    gap = brentq(lambda g: 2 * stiff * (d - g) * d / g - solid(g), 0.03, 0.0999)
    assert np.interp(0.28, h["strain"], h["stress_MPa"]) == pytest.approx(solid(gap), rel=0.01)
    assert r.health["energy_account_error"] < 0.01 and 0 < r.health["smallest_gap"] < 1


def test_solid_inside_of_solid_is_found():
    """Two cubes of three layers each. The upper one sinks by the gap of one layer, and then by one layer more."""
    filled = np.zeros((5, 5, 9), bool)
    filled[1:4, 1:4, 1:4] = filled[1:4, 1:4, 5:8] = True
    c = SolidCrush(blocks(filled, (5, 5, 9)), 0.1, ELASTIC, SolidSettings(flaw=0.0))
    s = c._shape()
    assert share_inside_bricks(s) == 0
    upper = s["nodes_mm"][:, 2:] > 4.5
    assert share_inside_bricks(s | {"nodes_mm": s["nodes_mm"] - upper * [0, 0, 0.99]}) == 0
    # now the lowest layer of the upper cube fills the same space as the highest layer of the lower one
    assert share_inside_bricks(s | {"nodes_mm": s["nodes_mm"] - upper * [0.01, 0, 1.99]}) == pytest.approx(1 / 3)


# ---- whole tests --------------------------------------------------------


def test_the_number_of_threads_does_not_matter():
    d = textbook("body-centred", density=0.3, cell_mm=1.0)
    m, s = brick_mesh(d, 10), SolidSettings(strain=0.05, speed=4e-3)
    one, two = (SolidCrush(m, 0.2, PLASTIC, s, threads=n).run().history["stress_MPa"] for n in (1, 2))
    assert one == pytest.approx(two, rel=1e-6, abs=1e-9)


def test_the_load_direction_turns_the_cell():
    filled = np.zeros((8, 8, 8), bool)
    filled[:3, :, :] = filled[:, :3, 2:5] = True
    curves = []
    for axis in (2, 0):
        order = np.roll(np.arange(3), -(2 - axis) % 3)
        turned = Design("turned", Grid(np.moveaxis(filled, (0, 1, 2), tuple(np.argsort(order)))), cube(1.0, 3),
                        load_direction=tuple(np.eye(3)[axis]))  # fmt: skip
        m = body_mesh(turned, 4, quick_recipe().settings | {"bricks_along_cell": [8, 8]})
        curves.append(np.sort(m.nodes[:, 2]).sum())
        assert m.volumes.min() > 0
    assert curves[0] == pytest.approx(curves[1], rel=0.05)


def test_from_voxels_to_a_card(monkeypatch):
    """A block of voxels gets the recipe for solids by itself."""
    seen = {}
    quick = quick_recipe(strain=0.1, speed=8e-3, bricks_across_wall=[2, 3])
    monkeypatch.setattr(Recipe, "load", lambda name, *a, _old=Recipe.load: seen.setdefault(name, quick)
                        if name == "crush-solids-3d" else _old(name, *a))  # fmt: skip
    filled = np.ones((8, 8, 8), bool)
    filled[2:6, :, 2:6] = filled[:, 2:6, 2:6] = filled[2:6, 2:6, :] = False
    card, raw = run_crushing(Design("frame", Grid(filled), cube(10.0, 3)))
    assert "crush-solids-3d" in seen and [r.engine for r in raw] == ["solid-crush"] * 2
    assert raw[0].outcome == "completed" and raw[0].health["energy_account_error"] < 0.01
    assert raw[0].health["overlap_share"] == 0
    assert card.results["relative_density"] == pytest.approx(filled.mean(), rel=1e-3)  # the edges become a little round
    assert any("No second engine" in n for n in card.notes)


def test_the_engine_refuses_what_it_cannot_do():
    engine, recipe = SolidCrushing(), quick_recipe()
    assert not engine.supports(textbook("square", density=0.3), recipe).ok
    d = textbook("octet", density=0.3)
    assert engine.supports(d, recipe).ok and not engine.supports(d, Recipe.load("stiffness")).ok
    assert not engine.supports(d, quick_recipe(sides="open")).ok
    assert not engine.supports(d, quick_recipe(support="plates", plates="hinged")).ok
    r = engine.run(d, quick_recipe(strain=0.03, support="plates", sides="open", speed=8e-3), PLASTIC)
    assert r.outcome == "completed" and r.history["stress_MPa"][-1] > 0 and not r.final_shape["brick_shift"].any()


@pytest.mark.parametrize("name, density", [("gyroid", 0.03), ("gyroid", 0.2), ("simple-cubic", 0.4), ("octet", 0.05)])
def test_the_check_mesh_is_always_coarser_than_the_standard_mesh(name, density):
    """The limits for the number of elements along a cell must not make both meshes the same."""
    from metareferee.engines.native.walls import wall_mesh

    design = textbook(name, density=density, cell_mm=1.0)
    if name == "gyroid":
        rules = Recipe.load("crush-shells-3d").settings
        coarse, fine = (len(wall_mesh(design, c, rules).triangles) for c in rules["triangle_over_thickness"])
    else:
        rules = Recipe.load("crush-solids-3d").settings
        coarse, fine = (len(body_mesh(design, b, rules).bricks) for b in rules["bricks_across_wall"])
    assert fine > 1.3 * coarse
