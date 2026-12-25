"""Track R: a cell is squeezed and relieved several times."""

import numpy as np
import pytest

from metareferee.cards.page import card_page
from metareferee.core.cards_in import Recipe
from metareferee.core.design import Design, Grid
from metareferee.core.result import RawResult
from metareferee.tracks import run_track
from metareferee.tracks.reuse import cycles, figures


@pytest.fixture(scope="module")
def recipe():
    """The official recipe with one cell, small squeezes, coarse meshes and fast tests."""
    r = Recipe.load("reuse-cell-2d")
    changes = {"cells": [1, 1], "strain": 0.1, "cycles": 3, "steady": 0.03, "elements_across_wall": [3, 4], "speed": 4e-3,
               "smallest_element": 0.03, "elements_along_cell": 16, "swings_before_buckling": 1}  # fmt: skip
    return Recipe(**{**r.__dict__, "settings": {**r.settings, **changes}})


def frame():
    return Design("frame", Grid(np.pad(np.zeros((16, 16), bool), 4, constant_values=True)), np.eye(2))


def made_up(ways, reason=""):
    """A run whose stress follows straight lines between the given points of each way."""
    strain, stress, leg = [], [], []
    for k, points in enumerate(ways):
        x, y = np.array(points, float).T
        t = np.linspace(0, len(x) - 1, 50)
        strain.append(np.interp(t, np.arange(len(x)), x))
        stress.append(np.interp(t, np.arange(len(x)), y))
        leg.append(np.full(50, float(k)))
    history = {n: np.concatenate(v) for n, v in (("strain", strain), ("stress_MPa", stress), ("leg", leg))}
    r = RawResult("d", "r", "native-crush", "1", "completed", reason)
    r.history = history
    return r


def test_figures_of_two_simple_cycles():
    up, back = [(0, 0), (0.4, 2)], [(0.4, 2), (0.2, 0), (0.1, 0)]
    again, last = [(0.1, 0), (0.4, 1.5)], [(0.4, 1.5), (0.1, 0)]
    done = cycles(made_up([up, back, again, last]), 0.4)
    assert len(done) == 2
    assert done[0]["work_MPa"] == pytest.approx(0.4) and done[0]["back_MPa"] == pytest.approx(0.2, rel=0.01)
    numbers = figures(done, 0.4)
    assert numbers["recovered_height"] == numbers["recovered_height_first"] == pytest.approx(0.75)
    assert numbers["energy_lost_share_first"] == pytest.approx(0.5, abs=0.01)
    assert numbers["energy_lost_share"] == pytest.approx(0, abs=1e-6)
    assert numbers["work_kept"] == pytest.approx(0.5 * 0.3 * 1.5 / 0.4) and numbers["peak_kept"] == pytest.approx(0.75)


def test_a_cycle_counts_only_if_it_is_complete():
    up, back = [(0, 0), (0.4, 2)], [(0.4, 2), (0.0, 0)]
    assert len(cycles(made_up([up, back, up]), 0.4)) == 1
    assert cycles(made_up([up]), 0.4) == [] and cycles(made_up([[(0, 0), (0.3, 2)], back]), 0.4) == []


def test_rubber_comes_back_and_plastic_does_not(recipe):
    rubber, raw = run_track("R", frame(), recipe=recipe)
    assert rubber.verdict == "scored", rubber.reasons
    assert rubber.results["cycles"] == 2 and rubber.results["recovered_height"] > 0.97
    assert abs(rubber.results["energy_lost_share"]) < 0.05 and rubber.results["work_kept"] == pytest.approx(1, abs=0.03)
    assert rubber.uncertainty["mesh_difference"] < 0.1 and len(raw) == 2
    plastic, raw = run_track("R", frame(), recipe=recipe, material="house-plastic-1", quick=True)
    assert plastic.results["recovered_height"] < 0.7 and plastic.results["energy_lost_share_first"] > 0.5
    page = card_page(plastic, raw, frame())
    assert "Height that comes back" in page and "never tires" in page


def test_a_run_without_a_complete_cycle_is_no_result(recipe):
    short = Recipe(**{**recipe.__dict__, "settings": {**recipe.settings, "stop_ratio": 0.5, "stop_filled": 0.0}})
    card, _ = run_track("R", frame(), recipe=short, quick=True)
    assert card.verdict == "unresolved" and any("asks for" in t for t in card.reasons)
