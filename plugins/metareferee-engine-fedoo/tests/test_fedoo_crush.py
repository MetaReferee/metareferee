# SPDX-License-Identifier: GPL-3.0-or-later
"""The second engine against an exact answer, and against the engine of the main package."""

import numpy as np
import pytest
from metareferee_engine_fedoo import FedooCrush, joined, make_job, run_job

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Grid, cube
from metareferee.engines.interface import get_engine
from metareferee.errors import UnsupportedError
from metareferee.geometry.library import random_cell, textbook
from metareferee.geometry.quads import pixel_mesh
from metareferee.tracks.crushing import distance

PLASTIC, RECIPE = Material.load("house-plastic-1"), Recipe.load("crush-cell-2d")
SMALL = {"cells": [1, 1], "outline": "pixels", "flaw": {"share_of_wall": 0, "seed": 0}, "strain": 0.12}


def test_the_plug_in_is_found_and_passes_its_reference_cases():
    engine = get_engine("fedoo-crush")
    assert isinstance(engine, FedooCrush)
    assert [c.name for c in engine.self_test() if not c.ok] == []


@pytest.mark.parametrize("damping", [1e-4, 1e-3])
def test_damping_does_not_touch_a_block_that_deforms_evenly(damping):
    """An earlier version made such a block 0.2% to 2% too strong."""
    rules = {"copies": False, "strain": 0.05, "friction": 0.0, "side": "free", "stop_ratio": 1e9}
    r = run_job(make_job(pixel_mesh(np.ones((3, 3), bool), np.ones(2)), PLASTIC, rules) | {"damping": damping})
    assert np.interp(0.05, r["strain"], r["stress_MPa"]) == pytest.approx(80.43505, rel=5e-4)
    assert abs(r["damped"][-1]) < 1e-6  # megajoule per cubic metre; the work on the block is 3.2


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
    rest = {k: np.zeros(len(strain)) for k in ("side_strain", "side_stress_MPa", "gap")}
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


def test_jobs_that_are_not_possible_are_refused_with_a_reason():
    engine = FedooCrush()
    assert "plane" in engine.supports(textbook("octet", density=0.1), RECIPE).reason
    assert "plates" in engine.supports(random_cell(0, 8), Recipe.load("replica-r1")).reason
    assert "crushes" in engine.supports(random_cell(0, 8), Recipe.load("stiffness")).reason
    r = engine.run(random_cell(0, 8), RECIPE, Material.load("house-rubber-1"))
    assert r.outcome == "unsupported" and "plastic" in r.reason


def test_a_missing_solver_gives_advice(monkeypatch):
    monkeypatch.setenv("METAREFEREE_FEDOO_PYTHON", "/usr/bin/false")
    with pytest.raises(UnsupportedError, match="fedoo could not run"):
        run_job({"nodes": np.zeros((1, 2))})
