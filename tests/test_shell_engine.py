"""Thin smooth walls in space: the mesh, the forces, and tests with exact answers."""

import ctypes

import numpy as np
import pytest

from metareferee.cards.page import card_page
from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Surface
from metareferee.engines.native.shells import (
    ShellCrush,
    ShellSettings,
    crush_shells,
    distances,
    library,
    near_triangles,
    share_too_close,
    to_triangles,
    waviness,
)
from metareferee.engines.native.walls import ShellCrushing
from metareferee.errors import DesignError, FileError, UnsupportedError
from metareferee.geometry.library import textbook
from metareferee.geometry.shells import joined, surface_mesh
from metareferee.tracks import run_track

E, NU = 1000.0, 0.3
ELASTIC = Material("test", "elastic", "test", youngs_MPa=E, poisson=NU)
PLASTIC = Material.load("house-plastic-1")
STILL = {"contact": False, "wave": 0.0}
pytestmark = pytest.mark.skipif(library() is None, reason="needs a C compiler")


def wall(n, uneven=0.0, size=1.0, seed=0):
    """One flat wall that stands upright in the cell, with an uneven mesh."""
    rng = np.random.default_rng(seed)
    g = np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), -1).reshape(-1, 2) / n
    g = g + uneven / n * rng.uniform(-0.5, 0.5, g.shape)
    nodes = np.column_stack([np.full(n * n, 0.5), g]) * size
    triangles, shift = [], []
    for i in range(n):
        for j in range(n):
            q = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            for t in ((0, 1, 2), (0, 2, 3)) if rng.random() < 0.5 else ((0, 1, 3), (1, 2, 3)):
                triangles.append([(q[a][0] % n) * n + q[a][1] % n for a in t])
                shift.append([[0, q[a][0] // n, q[a][1] // n] for a in t])
    return joined(nodes, np.array(triangles), np.array(shift), np.full(3, size))


def energy(crush, move, steps=4):
    """Energy that is stored when all nodes move by this vector, and the work of the forces on this way."""
    c, x, f = crush.c, crush.kept["x"], crush.kept["f"]
    start, work, last = x.copy(), 0.0, 0.0
    f[:] = 0
    crush.forces(ctypes.byref(c))
    c.stored = 0
    for k in range(1, steps + 1):
        x[:], f[:] = start + move.ravel() * k / steps, 0
        crush.forces(ctypes.byref(c))
        work -= 0.5 * (f + last) @ move.ravel() / steps
        last = f.copy()
    return c.stored, work


# ---- the mesh ------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "holes", "area"),
    [("primitive", -4, 2.345), ("gyroid", -8, 3.092), ("diamond", -16, 3.838), ("iwp", -12, 3.46)],
)
def test_the_mesh_covers_the_whole_surface(name, holes, area):
    """The number of holes of these surfaces is known, and so is the area of the minimal surface that each one follows."""
    equation = textbook(name, density=0.1).shape.equation
    for n in (16, 24):
        m = surface_mesh(equation, np.full(3, 2.0), 2 / n)
        assert len(m.nodes) - len(m.triangles) / 2 == holes
        assert m.areas.sum() / 4 == pytest.approx(area, rel=0.035)
        assert (m.beside[tuple(np.divmod(m.beside, 3))] == np.arange(3 * len(m.triangles)).reshape(-1, 3)).all()
        sides = np.linalg.norm(np.roll(m.corners, -1, 1) - m.corners, axis=2)
        assert (2 * m.areas / sides.max(1)).min() > 0.12 * 2 / n  # no needles


def test_tiles_fit_together():
    m = surface_mesh("cos(x) + cos(y) + cos(z)", np.array([1.0, 2.0, 1.5]), 0.12)
    block = m.tiled((2, 1, 3))
    assert len(block.triangles) == 6 * len(m.triangles) and block.size.tolist() == [2.0, 2.0, 4.5]
    assert block.areas.sum() == pytest.approx(6 * m.areas.sum())
    assert np.sort(block.areas)[::6] == pytest.approx(np.sort(m.areas))


def test_surfaces_that_cannot_be_covered():
    with pytest.raises(DesignError, match="does not exist"):
        surface_mesh("cos(x) + 3", np.ones(3), 0.1)
    with pytest.raises(FileError):
        surface_mesh("exp(x)", np.ones(3), 0.1)
    m = wall(4)
    with pytest.raises(DesignError, match="open edge"):
        joined(m.nodes, m.triangles[1:], m.shift[1:], m.size)


# ---- forces and energies -------------------------------------------------


@pytest.mark.parametrize("thins", [False, True])
def test_forces_are_the_slope_of_the_energy(thins):
    """The walls are bent and stretched strongly, so every term of the forces counts."""
    d = textbook("gyroid", density=0.1)
    mesh = surface_mesh(d.shape.equation, np.full(3, 10.0), 1.0)
    for material in (ELASTIC, Material.load("house-rubber-1")):
        crush = ShellCrush(mesh, d.shape.wall_mm, material, ShellSettings(**STILL, thins=thins))
        move = 0.8 * waviness(crush.x0, crush.size0, 3) + np.random.default_rng(0).normal(size=crush.x0.shape) * 0.02
        crush.forces(ctypes.byref(crush.c))
        assert np.abs(crush.kept["f"]).max() < 1e-9 * E  # the start is free of stress
        stored, work = energy(crush, move, 400)
        assert stored > 0 and work == pytest.approx(stored, rel=1e-5)


@pytest.mark.parametrize("uneven", [0.0, 0.6])
def test_stretching_and_shearing_of_a_flat_wall(uneven):
    """The nodes move in the plane of the wall, in waves over one cell. The exact energies come from the theory."""
    thick, a, k = 0.05, 1e-4, 2 * np.pi
    mesh, plane = wall(20, uneven), E * thick / (1 - NU**2)
    for axis, stiff in ((2, plane), (1, plane * (1 - NU) / 2)):
        move = np.zeros_like(mesh.nodes)
        move[:, axis] = a * np.sin(k * mesh.nodes[:, 2] + 0.3)
        stored = energy(ShellCrush(mesh, thick, ELASTIC, ShellSettings(**STILL)), move)[0]
        assert stored == pytest.approx(0.5 * stiff * k**2 * a**2 / 2, rel=0.035)


@pytest.mark.parametrize("s", [0.8, 1.25])
def test_a_stretched_wall_becomes_thinner(s):
    """A wall grows by the factor s in both directions, and then small waves bend it.

    If the solid keeps its volume, the wall is now 1/s^2 as thick, and the layers lie closer to the middle by this factor.
    Without the option, they stay where they were. The difference of both energies follows from the theory.
    """
    thick, a, k, stored = 0.05, 1e-4, 2 * np.pi, []
    mesh = wall(20)
    for thins in (False, True):
        crush = ShellCrush(mesh, thick, ELASTIC, ShellSettings(**STILL, thins=thins))
        crush.c.new_y = crush.c.new_z = s
        x = crush.kept["x"].reshape(-1, 3)
        x[:, 1:] *= s
        move = np.zeros_like(mesh.nodes)
        move[:, 0] = a * np.sin(k * mesh.nodes[:, 2] + 0.3)
        stored.append(energy(crush, move)[0])
    bend = E * thick**3 / (24 * (1 - NU**2)) * (1 - (1 + NU) * np.log(s)) * (a * k**2) ** 2 / 2 / s**4
    assert stored[1] - stored[0] == pytest.approx(bend * (s**-4 - 1), rel=0.04)


def buckled(mesh, thick, strain, way=(1.0, 0, 0)):
    """Load of a wall that is bent sideways in one wave and has come to rest, for a cell with a fixed size."""
    bending, k = E * thick**3 / 12, 2 * np.pi
    loose = Material("test", "elastic", "test", youngs_MPa=E, poisson=0.0)
    s = ShellCrush(mesh, thick, loose, ShellSettings(**STILL))
    c, x = s.c, s.x0.copy()
    x[:, 2] *= 1 - strain
    aside = np.sqrt(4 * (strain - bending * k**2 / E / thick)) / k * np.sin(k * s.x0[:, 2])
    s.kept["x"][:] = (x + np.array(way) / np.linalg.norm(way) * aside[:, None]).ravel()
    c.new_z = c.old_z = 1 - strain
    c.strain_max = c.slow_strain = strain
    c.duration, c.slow_speed, c.side_mass, c.dt = 1e-9, 0, 0, s.dt
    c.damping = 0.3 * k**2 * np.sqrt(bending / thick)
    s.forces(ctypes.byref(c))
    s.steps(ctypes.byref(c), int(50 / (c.damping * s.dt)))
    return c.last_out / (bending * k**2)


@pytest.mark.parametrize(("uneven", "off"), [(0.0, 0.03), (0.5, 0.04)])
def test_a_bent_wall_at_rest_pushes_back_with_the_known_force(uneven, off):
    """The wall finds its shape by itself. This is a sharper test than the energy of a given shape, see `_patches`."""
    exact = (
        1.011  # times the first buckling load: the exact curve rises slowly behind it, and the wall is a bit thicker
    )
    assert buckled(wall(12, uneven), 0.03, 0.01) == pytest.approx(exact, rel=off)


def test_bent_walls_of_the_mesh_generator():
    slanted = surface_mesh("cos(x)*cos(y) - sin(x)*sin(y)", np.ones(3), 1 / 12)  # two walls at x + y = 1/4 and 3/4
    assert buckled(slanted, 0.03, 0.01, (1, 1, 0)) / (2 * np.sqrt(2)) == pytest.approx(1.011, rel=0.01)


def test_six_nodes_on_one_ellipse_do_not_slow_the_test_down():
    """There, no single parabola fits the wall. Before, one such triangle made the time steps forty times shorter."""
    text = "-5.4*sin(y)*sin(z)+5.3*sin(x)*cos(z)-1.2*cos(z)*cos(z)+4.1"
    mesh = surface_mesh(text, np.full(3, 10.0), 10 / 14, cut=(False, False, True))
    crush = ShellCrush(mesh, 0.374, ELASTIC, ShellSettings(side="fixed", wave=0.0))
    assert crush.dt * crush.sound > 0.1
    turn = np.abs(crush.parts["turn"]).max((1, 2))
    assert turn.max() < 10 * np.median(turn)


def test_a_closed_surface_that_turns_or_grows():
    """Turning costs nothing, however far. When a bubble becomes 10% larger, its wall stretches evenly in both ways."""
    mesh = surface_mesh("cos(x) + cos(y) + cos(z) - 2.2", np.ones(3), 0.05)
    x = mesh.corners.mean(1) % 1  # the bubble lies around the corner of the cell
    assert len(x) and len(mesh.nodes) - len(mesh.triangles) / 2 == 2  # one closed surface
    thick = 0.01
    crush = ShellCrush(mesh, thick, ELASTIC, ShellSettings(**STILL))
    place = crush.x0 - np.rint(crush.x0)  # around the origin; the copies of the corners move with their nodes
    angle = 2.0
    turn = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    crush.kept["offset"][:] = 0  # the bubble no longer crosses the border
    crush.kept["x"][:] = (place @ turn.T).ravel()
    crush.kept["f"][:] = 0
    crush.forces(ctypes.byref(crush.c))
    assert abs(crush.c.stored) < 1e-9 * E * thick and np.abs(crush.kept["f"]).max() < 1e-6 * E * thick
    crush = ShellCrush(mesh, thick, ELASTIC, ShellSettings(**STILL))
    crush.kept["offset"][:] = 0
    crush.kept["x"][:] = place.ravel()
    stored = energy(crush, 0.1 * place, 200)[0]
    exact = E * thick / (1 - NU) * np.log(1.1) ** 2 * mesh.areas.sum()
    assert stored == pytest.approx(exact, rel=0.01)


# ---- complete tests ------------------------------------------------------


def test_a_yielding_wall_follows_the_table():
    """A straight wall becomes shorter and thicker and keeps its volume, so the force follows from the table."""
    r = crush_shells(wall(6), 0.04, PLASTIC, strain=0.10, speed=2e-3, **STILL)
    strain = r.history["strain"]
    for at in (0.05, 0.09):
        longer = -np.log(1 - at)  # the logarithmic strain
        table = np.array(PLASTIC.hardening)
        stress = 80.0
        for _ in range(50):
            stress = np.interp(longer - stress / PLASTIC.youngs_MPa, table[:, 1], table[:, 0])
        # width and thickness grow, and the solid keeps its volume when it yields
        force = stress * 0.04 / (1 - at)
        assert np.interp(at, strain, r.history["stress_MPa"]) == pytest.approx(force, rel=0.01)
    assert r.health["energy_account_error"] < 1e-3 and r.outcome == "completed"


def test_a_slender_wall_buckles_at_the_known_stress():
    """The wall is endless sideways. It buckles in a full wave over the height of the cell (theory of thin plates)."""
    thick = 0.03
    r = crush_shells(wall(16), thick, ELASTIC, strain=0.02, speed=1e-4, contact=False, wave=0.02)
    exact = E / (1 - NU**2) * (2 * np.pi) ** 2 * thick**3 / 12
    behind = np.interp(0.018, r.history["strain"], r.history["stress_MPa"])
    assert behind == pytest.approx(1.01 * exact, rel=0.03)
    assert r.health["motion_energy_share"] < 0.01


def test_stiffness_of_the_gyroid():
    """The engine with cubes gives 0.0311 on its finest grid of 128 cubes (block-stiffness, version 0.1.0.dev3)."""
    d = textbook("gyroid", density=0.1)
    mesh = surface_mesh(d.shape.equation, np.full(3, 10.0), 10 / 20)
    h = crush_shells(mesh, d.shape.wall_mm, ELASTIC, strain=0.004, **STILL).history
    assert (h["strain"] @ h["stress_MPa"]) / (h["strain"] @ h["strain"]) / E == pytest.approx(0.0311, rel=0.025)


@pytest.mark.parametrize("apart", [1.0, 0.6])
def test_two_floors_stop_each_other(apart):
    """Two flat walls lie across the load. They feel nothing until the gap between them is closed. A replica of another
    program can ask for a smaller distance than one thickness."""
    thick, mesh = 0.1, surface_mesh("cos(z)", np.ones(3), 0.125)
    close = 1 - 2 * apart * thick  # two gaps for a height of 1
    r = crush_shells(mesh, thick, ELASTIC, strain=close + 0.003, speed=4e-3, wave=0.0, side="fixed", apart=apart)
    strain, stress = r.history["strain"], r.history["stress_MPa"]
    assert np.abs(stress[strain < close - 0.01]).max() < 1e-3 * E
    assert stress[-1] > 5e-3 * E and r.history["gap"][-1] < 0.9
    middle = r.shape["nodes_mm"][:, 2]
    upper = middle > middle.mean()
    assert middle[upper].mean() - middle[~upper].mean() == pytest.approx(apart * thick, rel=0.06)


@pytest.mark.parametrize("fold, held", [(1.6, True), (4.5, True), (5.5, False)])
def test_places_that_were_close_from_the_start_never_touch(fold, held):
    """The two floors begin five thicknesses apart. If this counts as "the same fold", they pass through each other."""
    thick, mesh = 0.1, surface_mesh("cos(z)", np.ones(3), 0.125)
    r = crush_shells(mesh, thick, ELASTIC, strain=0.803, speed=4e-3, wave=0.0, side="fixed", fold=fold)
    assert (np.abs(r.history["stress_MPa"][-1]) > 5e-3 * E) == held


def test_friction_holds_until_its_share_of_the_push():
    """Two floors lie on each other. The upper one is pushed sideways: first friction holds like a spring, then it slides."""
    thick, mesh = 0.1, surface_mesh("cos(z)", np.ones(3), 0.125)
    crush = ShellCrush(mesh, thick, ELASTIC, ShellSettings(wave=0.0, side="fixed", friction=0.4))
    x, before, f = (crush.kept[k].reshape(-1, 3) for k in ("x", "xo", "f"))
    upper = x[:, 2] > 0.5
    x[upper, 2] -= 0.5 - 0.95 * thick
    crush._pairs()

    def push(way):
        """Sideways and upward force on the upper floor after it has moved by this distance."""
        before[:] = x
        x[upper, 0] += way
        f[:] = 0
        crush.forces(ctypes.byref(crush.c))
        return f[upper].sum(0)[[0, 2]]

    start, load = push(0.0)
    spring, tiny = crush.c.k * len(x), 1e-5
    assert abs(start) < 1e-9 and load > 0  # every node of both floors touches the other floor
    assert push(tiny)[0] == pytest.approx(-spring * tiny) and push(tiny)[0] == pytest.approx(-2 * spring * tiny)
    assert push(-2 * tiny)[0] == pytest.approx(0, abs=1e-9 * load) and crush.c.rubbed == 0
    longest = 0.4 * load / spring
    assert push(3 * longest)[0] == pytest.approx(-0.4 * load) and crush.c.rubbed == pytest.approx(0.8 * load * longest)
    # the way back: friction first lets go, and then it holds in the other direction, also on other triangles
    assert push(-longest)[0] == pytest.approx(0, abs=1e-6 * load)
    assert push(-0.02)[0] == pytest.approx(0.4 * load) and push(0.5 * longest)[0] == pytest.approx(0.2 * load)


# ---- two plates -----------------------------------------------------------


@pytest.mark.parametrize("name", ["gyroid", "primitive", "diamond"])
def test_a_wall_that_is_cut_ends_in_the_plane_of_the_cut(name):
    d = textbook(name, density=0.1)
    whole = surface_mesh(d.shape.equation, np.full(3, 10.0), 0.8).areas.sum()
    for cells, cut in (((1, 1, 1), (False, False, True)), ((1, 2, 1), (True, True, True))):
        m = surface_mesh(d.shape.equation, np.full(3, 10.0), 0.8, cells=cells, cut=cut)
        assert m.areas.sum() == pytest.approx(whole * np.prod(cells), rel=4e-3)
        assert m.size == pytest.approx(10 * np.array(cells)) and (m.cut.any(0) == cut).all()
        for k in range(3):
            assert (m.nodes[m.cut[:, k] == -1, k] == 0).all()
            assert m.nodes[m.cut[:, k] == 1, k] == pytest.approx(m.size[k])
        assert not (m.shift[..., np.array(cut)]).any()  # nothing repeats where the block ends
        side = np.linalg.norm(m.corners - np.roll(m.corners, 1, 1), axis=2)
        assert side.min() > 0.1 and (m.beside < 0).any()
    with pytest.raises(DesignError, match="cannot be repeated"):
        m.tiled((2, 1, 1))


@pytest.mark.parametrize(("plates", "waves"), [("glued", 4), ("hinged", 1), ("touching", 1)])
def test_a_wall_between_two_plates_buckles_at_the_known_load(plates, waves):
    """A glued wall cannot turn at its ends, and buckles in a full wave. The others turn, and buckle in half a wave."""
    thick, mesh = 0.03, surface_mesh("cos(x)", np.ones(3), 1 / 12, cut=(False, False, True))  # two upright walls
    h = crush_shells(mesh, thick, ELASTIC, strain=0.02, speed=1e-4, wave=0.02, side="fixed", plates=plates).history
    plane = E * thick / (1 - NU**2)
    one, late = 2 * np.pi**2 * plane * thick**2 / 12, h["strain"] > 0.012
    assert h["stress_MPa"][late].mean() / one == pytest.approx(1.01 * waves, rel=0.03)
    first = (h["strain"] > 3e-4) & (h["strain"] < 7e-4)
    slope = np.polyfit(h["strain"][first], h["stress_MPa"][first], 1)[0]
    assert slope == pytest.approx(2 * plane, rel=0.02)  # the edges do not sink into the plates


@pytest.mark.parametrize(("friction", "holds"), [(1.2, True), (0.6, False)])
def test_a_leaning_wall_slips_if_friction_is_too_small(friction, holds):
    """The walls lean by 45 degrees, so they need a friction of 1 to stand."""
    mesh = surface_mesh("cos(x)*cos(z) - sin(x)*sin(z)", np.ones(3), 1 / 12, cut=(False, False, True))
    rules = {"wave": 0.0, "side": "fixed", "plates": "touching", "plate_friction": friction}
    r = crush_shells(mesh, 0.05, ELASTIC, strain=0.02, speed=2e-4, **rules)
    exact = (
        2 * E * 0.05 / (1 - NU**2) * 0.5**1.5
    )  # two walls; each one is longer, and only a part of its force is upright
    ratio = np.interp(0.01, r.history["strain"], r.history["stress_MPa"]) / 0.01 / exact
    assert ratio == pytest.approx(1, rel=0.05) if holds else abs(ratio) < 0.02
    assert r.health["energy_account_error"] < 1e-3


def test_a_single_block_between_two_plates():
    """The sides are open, like those of a printed sample. The wall ends at the plates and stays there."""
    d = textbook("primitive", density=0.12)
    mesh = surface_mesh(d.shape.equation, np.full(3, 10.0), 1.0, cells=(1, 1, 1), cut=(True, True, True))
    r = crush_shells(mesh, d.shape.wall_mm, PLASTIC, strain=0.3, speed=2e-3, side="fixed", wave=0.02)
    assert r.outcome == "completed" and r.health["energy_account_error"] < 1e-3
    x, height = r.shape["nodes_mm"], r.shape["size_mm"][2]
    assert height == pytest.approx(7, rel=1e-3)
    assert x[mesh.cut[:, 2] == 1, 2] == pytest.approx(height) and x[mesh.cut[:, 2] == -1, 2] == pytest.approx(0)
    assert x[:, 2].min() > -1e-9 and x[:, 2].max() < height + 1e-9  # nothing passes through a plate
    assert x[:, 0].min() < -0.05  # but the wall may bulge out at the sides
    with pytest.raises(UnsupportedError, match="keep their width"):
        crush_shells(mesh, d.shape.wall_mm, PLASTIC, strain=0.1)
    sideways = surface_mesh(d.shape.equation, np.full(3, 10.0), 1.0, cut=(True, False, False))
    with pytest.raises(UnsupportedError, match="needs two plates"):
        crush_shells(sideways, d.shape.wall_mm, PLASTIC, strain=0.1, side="fixed")


def test_a_gyroid_folds_and_touches_itself():
    d = textbook("gyroid", density=0.1)
    mesh = surface_mesh(d.shape.equation, np.full(3, 10.0), 1.0)
    r = crush_shells(mesh, d.shape.wall_mm, PLASTIC, strain=0.5, speed=2e-3)
    assert r.outcome == "completed" and r.history["contact"][-1] > 0
    assert r.health["energy_account_error"] < 1e-4 and r.health["motion_energy_share"] < 0.01
    assert r.health["smallest_gap"] > 0 and r.shape["plastic_strain"].max() > 0.1
    again = crush_shells(mesh, d.shape.wall_mm, PLASTIC, strain=0.02, speed=2e-3)
    assert again.history["stress_MPa"][-1] > 1


def test_distance_from_a_triangle():
    x = np.tile(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float), (5, 1, 1))
    p = np.array([[0.2, 0.2, 0.3], [2, 0, 0], [-1, -1, 0], [1, 1, 0], [0.5, -0.5, 1.2]], float)
    assert to_triangles(p, x) == pytest.approx([0.3, 1, np.sqrt(2), np.sqrt(0.5), 1.3])


def test_a_wrong_side_is_refused():
    with pytest.raises(Exception, match="side must be"):
        crush_shells(wall(4), 0.05, ELASTIC, side="open")


# ---- from a design to its card -------------------------------------------


def quick_recipe(**changes):
    r = Recipe.load("crush-shells-3d")
    small = {
        "cells": [1, 1, 1],
        "strain": 0.12,
        "speed": 6e-3,
        "triangle_over_thickness": [4.5, 3.6],
        "triangles_along_cell": [8, 24],
    }
    return Recipe(**{**r.__dict__, "settings": {**r.settings, **small, **changes}})


def test_from_a_gyroid_to_its_card():
    design = textbook("gyroid", density=0.1)
    card, raw = run_track("C", design, recipe=quick_recipe())
    assert card.recipe["name"] == "crush-shells-3d" and [r.engine for r in raw] == ["shell-crush"] * 2
    assert [r.settings["coarseness"] for r in raw] == [3.6, 4.5] and raw[0].health["triangles"] > raw[1].health[
        "triangles"
    ]
    assert card.verdict in ("scored", "unresolved") and card.results["first_peak_MPa"] > 2
    assert any("No second engine has confirmed" in n for n in card.notes)
    assert card.uncertainty["expected_error_of_walls"] == 0.1 <= card.uncertainty["numerical"]
    assert any("every wall by its middle alone" in n and "less than 10% away" in n for n in card.notes)
    assert raw[0].health["overlap_share"] == 0 and raw[0].health["solid_share"] == pytest.approx(0.1, abs=0.004)
    assert "<svg" in card_page(card, raw, design)


def test_the_right_recipe_is_found_for_every_design(monkeypatch):
    seen = []
    monkeypatch.setattr("metareferee.tracks.crushing.get_engine", lambda name: seen.append(name) or stop())

    def stop():
        raise UnsupportedError("enough")

    for design in (textbook("gyroid", density=0.1), textbook("octet", density=0.05), textbook("square", density=0.2)):
        with pytest.raises(UnsupportedError, match="enough"):
            run_track("C", design)
    assert seen == ["shell-crush", "strut-crush", "native-crush"]


def test_the_load_can_run_along_every_edge():
    """The surface is longer in one direction. Pressing it along another edge must give another curve."""
    text, wall_mm = "cos(x) + cos(y) + cos(z)", 0.05
    cell, found = np.diag([1.0, 1.0, 1.6]), {}
    for load in ((0, 0, 1.0), (1.0, 0, 0), (0, 1.0, 0)):
        d = Design("stretched", Surface(text, wall_mm), cell, load_direction=load)
        r = ShellCrushing().run(d, quick_recipe(strain=0.05), PLASTIC)
        assert r.outcome == "completed", r.reason
        found[load] = float(np.interp(0.04, r.history["strain"], r.history["stress_MPa"]))
    assert found[1.0, 0, 0] == pytest.approx(found[0, 1.0, 0], rel=0.05)
    assert abs(found[0, 0, 1.0] / found[1.0, 0, 0] - 1) > 0.15


def test_a_recipe_can_ask_for_plates():
    """A block between plates is softer or stiffer than an endless lattice, depending on its edges and on its sides."""
    gyroid, found = textbook("gyroid", density=0.1), {}
    turned = Design("turned", gyroid.shape, gyroid.cell_mm, load_direction=(1.0, 0, 0))
    for name, rules in {
        "endless": {},
        "glued": {"support": "plates"},
        "loose": {"support": "plates", "plates": "touching", "plate_friction": 0.6},
        "sample": {"support": "plates", "sides": "open"},
    }.items():
        r = ShellCrushing().run(turned, quick_recipe(strain=0.05, cells=[1, 1, 1], **rules), PLASTIC)
        assert r.outcome == "completed", r.reason
        found[name] = float(np.interp(0.01, r.history["strain"], r.history["stress_MPa"]))
        assert all(r.settings[k] == v for k, v in rules.items())
        assert (np.abs(r.history["side_strain"]).max() > 1e-3) == (name == "endless" or name == "loose")
    assert found["glued"] > 1.3 * found["endless"] and found["loose"] < found["glued"]
    assert found["sample"] < 0.9 * found["endless"]  # one cell with open sides


def test_what_the_engine_refuses():
    engine, recipe = ShellCrushing(), quick_recipe()
    gyroid = textbook("gyroid", density=0.1)
    assert "surface equation" in engine.run(textbook("octet", density=0.1), recipe, PLASTIC).reason
    assert "only crushes" in engine.run(gyroid, Recipe.load("stiffness"), PLASTIC).reason
    assert "needs two plates" in engine.run(gyroid, quick_recipe(sides="open"), PLASTIC).reason
    slanted = Design("x", gyroid.shape, gyroid.cell_mm, load_direction=(1.0, 0, 1.0))
    assert "along an edge" in engine.run(slanted, recipe, PLASTIC).reason
    thick = engine.run(textbook("gyroid", density=0.45), recipe, PLASTIC)
    assert thick.outcome == "failed" and "too thick" in thick.reason
    alone = Design("x", gyroid.shape, gyroid.cell_mm, periodic=(True, True, False))
    assert "every direction" in engine.run(alone, recipe, PLASTIC).reason


def test_walls_inside_of_each_other_are_noticed():
    mesh = surface_mesh("cos(z)", np.ones(3), 0.2)  # two floors with a gap of 0.4 between them
    shape = ShellCrush(mesh, 0.1, ELASTIC, ShellSettings(wave=0.0))._shape()
    assert share_too_close(shape) == 0
    upper = shape["nodes_mm"][:, 2] > shape["nodes_mm"][:, 2].mean()
    shape["nodes_mm"][upper, 2] -= 0.46  # now only 0.04 lie between the middles of two walls that are 0.1 thick
    assert share_too_close(shape) == pytest.approx((0.9 - 0.4) / 2, rel=1e-6)


def test_the_self_test_of_the_engine():
    assert all(c.ok for c in ShellCrushing().self_test())


def test_the_search_for_neighbours_finds_every_pair():
    """Random points and triangles, some of them very large, in blocks that repeat or end. Every pair is tried by hand."""
    rng = np.random.default_rng(3)
    for far, ends in ((0.05, (False, False, False)), (0.3, (False, True, False)), (0.5, (True, True, True))):
        size, ends = np.array([1.0, 1.7, 0.6]), np.array(ends)
        p = rng.uniform(-0.3, 1.3, (30, 3)) * size
        middle = rng.uniform(-0.2, 1.2, (40, 1, 3)) * size
        corners = middle + rng.normal(size=(40, 3, 3)) * rng.choice([0.05, 0.5], (40, 1, 1))
        steps = np.stack(np.meshgrid(*[np.arange(-7, 8)] * 3, indexing="ij"), -1).reshape(-1, 3)
        steps = steps[(steps[:, ends] == 0).all(1)]
        node, triangle, copy = (a.ravel() for a in np.meshgrid(np.arange(30), np.arange(40), np.arange(len(steps))))
        away = to_triangles(p[node], corners[triangle] + steps[copy][:, None] * size)
        ok = away < far
        true = dict(zip(zip(node[ok], triangle[ok], *steps[copy[ok]].T), away[ok]))
        node, triangle, copy, distance = near_triangles(p, corners, size, far, ends)
        found = dict(zip(zip(node, triangle, *copy.astype(int).T), distance))
        assert len(distance) == len(found) == len(true) > 0 and found == pytest.approx(true)
        assert (np.diff(node) >= 0).all()
        assert distances(node, triangle, copy, p, corners, size) == pytest.approx(distance)
    corners[7, 1] = 1e9
    with pytest.raises(OverflowError):
        near_triangles(p, corners, size, 0.05, np.zeros(3, bool))
    corners[7, 1] = np.nan
    with pytest.raises(OverflowError):
        near_triangles(p, corners, size, 0.05, np.zeros(3, bool))


def test_a_lattice_that_flies_apart_is_reported():
    """Somebody pulls one node far away. The run must end with a clear answer, and not with an endless search."""
    d = textbook("primitive", density=0.1)
    mesh = surface_mesh(d.shape.equation, np.full(3, 10.0), 1.5)
    crush = ShellCrush(mesh, d.shape.wall_mm, PLASTIC, ShellSettings(strain=0.02))
    crush.kept["x"][5] = 1e12
    r = crush.run()
    assert r.outcome == "failed" and "unstable" in r.reason
