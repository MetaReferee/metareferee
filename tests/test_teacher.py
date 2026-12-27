"""The teacher for programs that learn to propose cells."""

from types import SimpleNamespace

import numpy as np
import pytest

import metareferee.teacher as module
from metareferee.core.cards_in import TargetSet
from metareferee.errors import RefereeError
from metareferee.teacher import Teacher

STRAIN = np.linspace(0, 0.4, 41)


@pytest.fixture
def targets():
    curves = {"level": np.minimum(STRAIN * 50, 2.0), "steep": STRAIN * 30}
    return TargetSet("small", True, "crush-cell-2d", "0.9", "house-plastic-1", STRAIN, curves, {"level": "wish", "steep": "wish"})  # fmt: skip


@pytest.fixture
def grid_cell():
    solid = np.zeros((96, 96), bool)
    solid[:12] = solid[:, :12] = True
    return solid


def answers(monkeypatch, stress, seen):
    def guess(design, level):
        seen.append(level)
        return SimpleNamespace(strain=STRAIN, stress_MPa=stress)

    monkeypatch.setattr(module, "guess", guess)


def test_the_reward_falls_with_the_distance_from_the_wanted_curve(monkeypatch, targets, grid_cell):
    seen, wanted = [], targets.curves["level"]
    teacher = Teacher(targets)
    for factor, reward in ((1.0, 1.0), (1.2, 0.8), (0.7, 0.7), (3.0, 0.0)):
        answers(monkeypatch, factor * wanted, seen)
        lesson = teacher.judge("level", grid_cell)
        assert lesson.reward == pytest.approx(reward, abs=1e-9) and lesson.error == pytest.approx(abs(factor - 1))
    answers(monkeypatch, np.zeros(41), seen)
    assert teacher.judge("steep", grid_cell, "rough").error == pytest.approx(1)
    assert seen == ["instant"] * 4 + ["rough"]
    assert teacher.spent == {"instant": 4, "rough": 1, "official": 0} and teacher.seconds > 0
    assert teacher.names == ["level", "steep"] and np.array_equal(teacher.wanted("steep")[1], STRAIN * 30)


def test_a_broken_cell_gets_no_reward_and_a_reason(monkeypatch, targets):
    seen = []
    answers(monkeypatch, targets.curves["level"], seen)
    islands = np.zeros((96, 96), bool)
    islands[10:30, 10:30] = True
    lesson = Teacher(targets).judge("level", islands)
    assert lesson.reward == 0 and lesson.error is None and lesson.reason and not seen
    assert Teacher(targets).judge("level", np.zeros((96, 96), bool)).reward == 0


def test_the_official_level_asks_the_referee(monkeypatch, targets, grid_cell):
    def run_target(design, some, name):
        assert some is targets and name == "level" and np.array_equal(design.shape.solid, grid_cell)
        return SimpleNamespace(results={"curve_error": 0.25, "strain": [0, 0.4], "stress_MPa": [0, 1]}, reasons=[]), []

    monkeypatch.setattr(module, "run_target", run_target)
    assert Teacher(targets, "official").judge("level", grid_cell).reward == 0.75
    monkeypatch.setattr(module, "run_target", lambda *a: (SimpleNamespace(results={}, reasons=["It broke."]), []))
    lesson = Teacher(targets, "official").judge("level", grid_cell)
    assert lesson.reward == 0 and lesson.reason == "It broke."


def test_wrong_names(targets, grid_cell):
    with pytest.raises(RefereeError, match="no level"):
        Teacher(targets, "perfect")
    with pytest.raises(RefereeError, match="no wanted curve"):
        Teacher(targets).judge("round", grid_cell)
