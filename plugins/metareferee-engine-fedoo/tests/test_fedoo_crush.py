# SPDX-License-Identifier: GPL-3.0-or-later
"""The second engine against an exact answer, and against the engine of the main package."""

from types import SimpleNamespace

import numpy as np
import pytest
from metareferee_engine_fedoo import FedooCrush, joined, make_job, run_job
from metareferee_engine_fedoo.copies import outline_points
from scipy.optimize import brentq

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Grid, cube
from metareferee.engines.interface import get_engine
from metareferee.engines.native.engine import cell_mesh
from metareferee.errors import UnsupportedError
from metareferee.geometry.library import random_cell, textbook
from metareferee.geometry.quads import QuadMesh, overlap_share, pixel_mesh
from metareferee.tracks.crushing import distance

PLASTIC, RECIPE = Material.load("house-plastic-1"), Recipe.load("crush-cell-2d")
RUBBER = Material.load("house-rubber-1")
SMALL = {"cells": [1, 1], "outline": "pixels", "flaw": {"share_of_wall": 0, "seed": 0}, "strain": 0.12}


def test_the_plug_in_is_found_and_passes_its_reference_cases():
    engine = get_engine("fedoo-crush")
    assert isinstance(engine, FedooCrush)
    assert [c.name for c in engine.self_test() if not c.ok] == []


def rubber_block(strain: float, free: bool) -> tuple[float, float]:
    """Stress and width of a rubber block without strain in depth, from the stored energy of the law."""
    c1, c2, bulk, high = RUBBER.c1_MPa, RUBBER.c2_MPa, RUBBER.bulk_MPa, 1 - strain

    def pull(a: float, b: float) -> float:
        """Force along the side with the stretch a, if the other side has the stretch b."""
        return 2 * a * (c1 + 2 * c2 * (a * a + b * b - 2)) + b * (bulk * (a * b - 1) - 2 * c1 / (a * b))

    width = brentq(lambda a: pull(a, high), 0.9, 3) if free else 1.0
    return -pull(high, width), width


@pytest.mark.parametrize("side, end", [("free", 0.3), ("fixed", 0.05)])
def test_a_rubber_block_gives_the_exact_answer(side, end):
    rules = {"copies": False, "strain": end, "friction": 0.0, "side": side, "stop_ratio": 1e9}
    job = make_job(pixel_mesh(np.ones((2, 2), bool), np.ones(2)), RUBBER, rules)
    r = run_job(job | {"tolerance": 1e-6, "first_step": 0.005, "largest_step": 0.005})
    for strain in (0.2 * end, end):
        stress, width = rubber_block(strain, side == "free")
        assert np.interp(strain, r["strain"], r["stress_MPa"]) == pytest.approx(stress, rel=2e-4)
        assert 1 + np.interp(strain, r["strain"], r["side_strain"]) == pytest.approx(width, rel=1e-4)


def test_the_slope_of_the_rubber_law_fits_its_stress():
    """A wrong slope would not change any result, but the search for balance would become slow or fail."""
    pytest.importorskip("fedoo")
    from metareferee_engine_fedoo.solver import rubber

    law, noise = rubber(0.55, 0.3, 55.0), np.random.default_rng(1).normal(size=(3, 3, 5))
    f = np.eye(3)[..., None] + 0.15 * noise
    volume = lambda g: np.linalg.det(g.transpose(2, 0, 1))  # noqa: E731
    respond = lambda g: law.umat(None, None, None, g, None, None, None, None, 0, 0, None, None)  # noqa: E731
    slope = respond(f)[3]
    for n, (k, l) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
        small = np.zeros((3, 3))
        small[k, l] += 0.5e-6
        small[l, k] += 0.5e-6
        ahead, behind = (np.einsum("ij,jkp->ikp", np.eye(3) + sign * small, f) for sign in (1, -1))
        found = (respond(ahead)[0] * volume(ahead) - respond(behind)[0] * volume(behind)) / 2e-6
        assert np.abs(found - slope[:, n]).max() < 1e-6 * np.abs(slope).max()


def leaning_column(pixels: int = 48) -> Design:
    """A slightly bent column with free space on both sides."""
    y = (np.arange(pixels) + 0.5) / pixels
    solid = np.array([[abs(a - 0.5 - 0.06 * np.sin(np.pi * b)) < 0.16 for b in y] for a in y])
    return Design("column", Grid(solid), np.eye(2))


BETWEEN_PLATES = SMALL | {"outline": "smooth", "support": "plates", "side": "fixed", "elements_along_cell": 24}


@pytest.mark.parametrize("material, limit", [(PLASTIC, 0.005), (RUBBER, 0.02)], ids=["plastic", "rubber"])
def test_both_engines_agree_between_two_plates(material, limit):
    """Rubber hardly changes its volume. The engines treat this differently, which a coarse mesh shows."""
    rules = BETWEEN_PLATES | {"strain": 0.06, "elements_along_cell": 36, "across": 4 if material is RUBBER else 2}
    own, second = (
        get_engine(name).run(leaning_column(), RECIPE, material, **rules) for name in ("native-crush", "fedoo-crush")
    )
    assert own.outcome == second.outcome == "completed", second.reason
    for strain in (0.02, 0.04, 0.06):
        a, b = (np.interp(strain, r.history["strain"], r.history["stress_MPa"]) for r in (own, second))
        assert b == pytest.approx(a, rel=limit)


def test_a_wall_that_reaches_a_plate_ends_the_run():
    """The second engine does not know the contact with a plate, so it must stop there and say so."""
    rules = {**RECIPE.settings, **BETWEEN_PLATES, "strain": 0.05}
    job = make_job(cell_mesh(leaning_column(), rules, 2, PLASTIC)[0], PLASTIC, rules)
    r = run_job(job | {"contact_distance": 0.5, "edges": job["edges"], "copies": False})
    assert r["outcome"] == "stopped_early" and "touches one of the plates" in r["reason"] and len(r["strain"]) == 2


def test_a_cell_between_plates_has_neighbours_on_two_sides_only():
    edges, shift = np.array([[0, 1], [1, 0]]), np.zeros((2, 2, 2), int)
    cells = {plates: outline_points(edges, shift, True, plates)[1] for plates in (True, False)}
    assert set(map(tuple, cells[True])) == {(-1, 0), (0, 0), (1, 0)} and len(set(map(tuple, cells[False]))) == 9


@pytest.mark.parametrize("damping", [1e-4, 1e-3])
def test_damping_does_not_touch_a_block_that_deforms_evenly(damping):
    """An earlier version made such a block 0.2% to 2% too strong."""
    rules = {"copies": False, "strain": 0.05, "friction": 0.0, "side": "free", "stop_ratio": 1e9}
    r = run_job(make_job(pixel_mesh(np.ones((3, 3), bool), np.ones(2)), PLASTIC, rules) | {"damping": damping})
    assert np.interp(0.05, r["strain"], r["stress_MPa"]) == pytest.approx(80.43505, rel=5e-4)
    assert abs(r["damped"][-1]) < 1e-6  # megajoule per cubic metre; the work on the block is 3.2


def test_the_stress_stays_level_in_strong_shear():
    """One element is sheared by 100%, far beyond the end of the table. The answer is known exactly, see below.

    With the preset rule of fedoo, the shear stress falls, and the stress sideways becomes twice as high as it should.
    """
    fd = pytest.importorskip("fedoo")  # this test needs fedoo in the same environment
    from metareferee_engine_fedoo.solver import TrueStressPlasticity, solid_form

    fd.ModelingSpace("2D")
    mesh = fd.Mesh(np.array([[0.0, 0], [1, 0], [1, 1], [0, 1]]), np.array([[0, 1, 2, 3]]), "quad4")
    law = TrueStressPlasticity(PLASTIC.youngs_MPa, PLASTIC.poisson, *np.array(PLASTIC.hardening).T)
    solid = fd.Assembly.create(solid_form(law), mesh)
    pb = fd.problem.NonLinear(solid)
    for nodes, name, value in (([0, 1], "DispX", 0), ([2, 3], "DispX", 1.0), ([0, 1, 2, 3], "DispY", 0)):
        pb.bc.add("Dirichlet", nodes, name, value)
    pb.set_nr_criterion("Force", tol=5e-4, max_subiter=25)
    pb.nlsolve(dt=1 / 400, dt_max=1 / 400, dt_min=1e-7, tmax=1.0, update_dt=True, print_info=0)
    stress = np.asarray(solid.sv["Stress"].asarray()).mean(1)
    level = PLASTIC.hardening[-1][0] / np.sqrt(3)
    side = level**2 / PLASTIC.shear_MPa  # the point where turning and plastic flow balance each other
    assert stress[3] == pytest.approx(np.sqrt(level**2 - side**2), rel=1e-3)
    assert stress[0] == pytest.approx(side, rel=0.03) and stress[1] == pytest.approx(-side, rel=0.03)


@pytest.mark.parametrize("copies", [False, True])
def test_every_node_meets_every_edge_from_all_sides_exactly_once(copies):
    """An earlier version left out some neighbours of the edges near the border of the cell, so walls passed through."""
    mesh = cell_mesh(random_cell(102), {**RECIPE.settings, "cells": [1, 1]}, 4)[0]
    edges, shift = mesh.edges()
    node, cell, used = outline_points(edges, shift, copies)
    points = {(int(n), int(i), int(j)) for n, (i, j) in zip(node, cell)}
    assert len(points) == len(node) and len(used) == len(edges)  # no point and no edge appears twice
    assert (node[used] == edges).all() and (cell[used[:, 0]] == 0).all()
    assert (cell[used[:, 1]] == shift[:, 1] - shift[:, 0]).all()  # the edge keeps its length and direction
    around = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)] if copies else [(0, 0)]
    assert points >= {(int(n), i, j) for n in np.unique(edges) for i, j in around}


def cell_with_a_slit() -> Design:
    """A flat hole that closes early, so that both edges press and rub on each other."""
    solid = np.ones((16, 16), bool)
    solid[3:13, 7:8] = False
    solid[1:4, 2:4] = False
    return Design("slit", Grid(solid), cube(1.0, 2))


def test_both_engines_agree_on_a_small_cell_with_contact():
    design = cell_with_a_slit()
    first = get_engine("native-crush").run(design, RECIPE, PLASTIC, across=4, speed=2e-3, **SMALL)
    second = FedooCrush().run(design, RECIPE, PLASTIC, across=4, **SMALL)
    assert first.outcome == "completed" and second.history["strain"][-1] > 0.05
    # the elements are large here, and both engines keep a small distance between touching edges, but not the same one
    assert distance(second, first, RECIPE.settings["compare_until"]) < 0.06
    assert second.health["damping_share"] < 0.02
    assert first.health["smallest_gap"] < 1 and second.health["smallest_gap"] < 1  # the slit has closed
    end = second.history["strain"][-1]
    wide = [float(np.interp(end, r.history["strain"], r.history["side_strain"])) for r in (first, second)]
    assert wide[0] == pytest.approx(wide[1], abs=0.01)


def test_the_result_does_not_depend_on_where_the_cell_is_cut_out():
    """The same endless pattern, but the slit now lies on the border of the cell, and its sides belong to two cells."""
    rules = {"copies": True, "strain": 0.12, "friction": 0.4, "side": "free", "stop_ratio": 1e9}
    at, found = np.array([0.02, 0.06, 0.10, 0.12]), []
    for move in ((0, 0), (9, 8)):
        solid = np.roll(cell_with_a_slit().shape.solid, move, (0, 1))
        mesh = pixel_mesh(solid, np.ones(2), refine=1)
        r = run_job(make_job(mesh, PLASTIC, rules))
        assert r["strain"][-1] == pytest.approx(0.12) and r["gap"].min() < 1
        assert overlap_share(QuadMesh(r["nodes"], mesh.quads, mesh.shift, r["size"])) == 0
        found.append(np.interp(at, r["strain"], r["stress_MPa"]))
    assert found[1] == pytest.approx(found[0], rel=6e-3)


def test_two_tips_do_not_pass_through_each_other_at_the_border():
    """In this cell, two walls meet tip on tip at the border. An earlier version did not see this contact at all."""
    r = FedooCrush().run(random_cell(102), RECIPE, PLASTIC, across=4, cells=[1, 1], strain=0.1)
    s = r.final_shape
    assert r.outcome == "completed" and r.health["smallest_gap"] < 1
    assert overlap_share(QuadMesh(s["nodes_mm"], s["quads"], s["shift"], s["size_mm"])) == 0  # it was 0.0003
    assert r.history["stress_MPa"][-1] == pytest.approx(19.23, rel=0.015)  # the own engine; it was 18.35


def test_a_run_ends_early_only_when_the_holes_are_closed():
    """The stress reaches the made-up limit at once, but the holes of the cell are still open."""
    solid = np.ones((4, 4), bool)
    solid[1:3, 1:3] = False
    rules = {"copies": False, "strain": 0.1, "friction": 0.0, "side": "free", "stop_ratio": 0.5}
    job = make_job(pixel_mesh(solid, np.ones(2)), PLASTIC, rules)
    reached = [run_job(job | {"stop_filled": filled})["strain"][-1] for filled in (0.5, 0.9)]
    assert 0.05 < reached[0] < 0.09 and reached[1] == pytest.approx(0.1)


def test_a_thin_walled_cell_buckles_at_the_stress_of_classical_theory():
    """Damping would delay the buckling. An earlier version of this plug-in gave a first peak three times too high.

    After buckling, the walls of this cell carry a nearly constant stress. The theory is only for perfect elastic walls.
    """
    design = textbook("re-entrant", density=0.15, cell_mm=1.0)
    r = FedooCrush().run(design, RECIPE, PLASTIC, cells=[1, 1], strain=0.05, elements_along_cell=20)
    assert r.outcome == "completed" and "joint_strain" not in r.health
    assert np.interp(0.05, r.history["strain"], r.history["stress_MPa"]) == pytest.approx(
        r.health["buckling_MPa"], rel=0.05
    )


def _run(strain, stress, **more):
    strain, stress = np.asarray(strain, float), np.asarray(stress, float)
    rest = {k: np.zeros(len(strain)) for k in ("side_strain", "side_stress_MPa", "gap", "guard")}
    return {"strain": strain, "stress_MPa": stress, "damped": 0.1 * strain, "steps": len(strain), **rest, **more}


def test_a_second_run_with_damping_only_adds_the_end_of_the_curve():
    first = _run([0.1, 0.2], [1.0, 2.0], outcome="stopped", reason="No balance")
    second = _run([0.1, 0.15, 0.25, 0.4], [1.5, 1.55, 2.45, 3.0], outcome="completed", reason="")
    r = joined(first, second)
    assert r["strain"].tolist() == [0.1, 0.2, 0.25, 0.4] and r["stress_MPa"].tolist() == [1.0, 2.0, 2.45, 3.0]
    assert r["outcome"] == "completed" and r["steps"] == 4
    assert r["joint_strain"] == 0.2 and r["joint_jump"] == pytest.approx(0.0, abs=1e-12)
    assert r["damped"].tolist() == pytest.approx([0.01, 0.02, 0.025, 0.04])  # the lost energy keeps growing


def test_two_runs_that_do_not_fit_together_are_not_joined():
    first = _run([0.1, 0.2], [1.0, 2.0])
    assert joined(first, _run([0.1, 0.4], [3.0, 3.0])) is None  # another stress at the joint
    assert joined(first, _run([0.1, 0.15], [1.0, 1.5])) is None  # the second run came less far


@pytest.fixture
def folded_square():
    """One square element whose third corner is pushed almost onto the diagonal, and the barrier that acts on it."""
    fd = pytest.importorskip("fedoo")  # this test needs fedoo in the same environment
    from metareferee_engine_fedoo.solver import CornerGuard

    space = fd.ModelingSpace("2D")
    for name in ("DispX", "DispY"):
        space.new_variable(name)
    space.new_vector("Disp", ("DispX", "DispY"))
    start, quad = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]]), np.array([[0, 1, 2, 3]])
    guard = CornerGuard(fd.Mesh(start, quad, "quad4"), quad, start, 3.0, 0.2)
    guard.initialize(SimpleNamespace(n_global_dof=0, add_line_search=lambda *a, **k: None))
    return guard, start, np.array([[0.004, 0.009], [0.993, 0.009], [0.546, 0.499], [0.006, 0.998]])


def test_the_barrier_pushes_along_the_slope_of_its_energy(folded_square):
    guard, _, x = folded_square

    def slope(v):
        guard._assemble(v.reshape(2, 4).T)
        return -guard.global_vector

    def energy(v):
        slope(v)
        return guard.energy

    v, steps = x.T.ravel(), 1e-6 * np.eye(8)
    assert energy(v) > 0
    assert slope(v) == pytest.approx([(energy(v + h) - energy(v - h)) / 2e-6 for h in steps], abs=1e-6)
    slope(v)
    used = guard.global_matrix.toarray()
    value, shape = np.linalg.eigh([(slope(v + h) - slope(v - h)) / 2e-6 for h in steps])
    assert value.min() < -1  # along some directions the barrier becomes weaker, and these are left out
    assert np.allclose(used, (shape * np.maximum(value, 0)) @ shape.T, atol=1e-4)
    guard._assemble(np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]]))
    assert guard.energy == 0 and guard.global_matrix.nnz == 0  # an ordinary element feels nothing


def test_no_step_turns_an_element_inside_out(folded_square):
    guard, start, x = folded_square
    pb = SimpleNamespace(get_disp=lambda: (x - start).T)
    step = np.zeros((4, 2))
    step[2] = -0.2  # the full step would push the corner through the diagonal
    assert guard._areas(x + step).min() < 0 < guard._areas(x).min()
    share = guard._longest_step(pb, step.T.ravel())
    assert 0 < share < 1 and guard._areas(x + share * step).min() > 0.1 * guard._areas(x).min()
    assert guard._longest_step(pb, -step.T.ravel()) == 1


def test_jobs_that_are_not_possible_are_refused_with_a_reason():
    engine = FedooCrush()
    assert "bricks" in engine.supports(textbook("octet", density=0.1), RECIPE).reason
    assert "plane" in engine.supports(textbook("square", density=0.2), Recipe.load("crush-solids-3d")).reason
    assert engine.supports(random_cell(0, 8), Recipe.load("replica-r1")).ok
    assert "crushes" in engine.supports(random_cell(0, 8), Recipe.load("stiffness")).reason
    r = engine.run(random_cell(0, 8), RECIPE, Material.load("unit-elastic"))
    assert r.outcome == "unsupported" and "elastic" in r.reason


def test_a_missing_solver_gives_advice(monkeypatch):
    monkeypatch.setenv("METAREFEREE_FEDOO_PYTHON", "/usr/bin/false")
    with pytest.raises(UnsupportedError, match="fedoo could not run"):
        run_job({"nodes": np.zeros((1, 2))})
