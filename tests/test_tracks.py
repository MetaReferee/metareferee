"""Track L from the design to the card."""

import numpy as np
import pytest

from metareferee.cards.page import DOUBTS, FIGURES
from metareferee.core.cards_in import Recipe
from metareferee.core.design import Design, Grid, Mesh, Struts
from metareferee.errors import UnsupportedError
from metareferee.geometry.library import textbook
from metareferee.tracks import run_track


def small(**grid):
    """The recipe of the track with coarse grids, so that tests stay quick."""
    r = Recipe.load("stiffness")
    settings = {**r.settings, "grid": {**r.settings["grid"], **grid}}
    return Recipe(**{**r.__dict__, "settings": settings})


def test_grids_get_finer_until_the_doubt_is_small():
    recipe = small(plane={"quick": 32, "check": 48, "standard": 64, "finest": 96})
    thick, raw = run_track("L", textbook("square", density=0.6), recipe=recipe)
    assert [r.settings.get("grid") for r in raw] == [None, [48, 48], [64, 64]]
    thin, raw = run_track("L", textbook("square", density=0.2), recipe=recipe)
    assert raw[-1].settings["grid"] == [96, 96]
    assert thick.verdict == "scored" and thick.uncertainty["numerical"] < 0.05 < thin.uncertainty["numerical"]


def test_the_stated_error_counts_the_cubes_along_the_shortest_edge():
    """A cell that is three times as high as wide gets three times as many cubes along its height."""
    cross = Struts(np.zeros((1, 2)), np.zeros(2, int), np.zeros(2, int), np.eye(2, dtype=int), np.full(2, 0.1))
    recipe = small(plane={"quick": 40})
    card, raw = run_track("L", Design("high", cross, np.diag([1.0, 3.0])), recipe=recipe, quick=True)
    assert raw[-1].settings["grid"] == [40, 120]
    rule = recipe.settings["grid"]["expected_error"]["struts"]
    assert card.uncertainty["expected_error"] == pytest.approx(rule * (1.0 / 40) / 0.2)


def test_beams_are_used_when_struts_are_too_thin_for_cubes():
    recipe = small(solid={"quick": 12, "check": 12, "standard": 16, "finest": 20})
    card, raw = run_track("L", textbook("simple-cubic", density=0.004), recipe=recipe)
    assert card.verdict == "scored" and card.results["method"] == "beams"
    assert card.results["youngs_MPa"][2] == pytest.approx(0.004 / 3, rel=0.01)
    assert {r.engine for r in raw} == {"beam-stiffness", "block-stiffness"}


def test_a_shape_that_is_too_thin_for_every_grid_is_unresolved():
    recipe = small(solid={"quick": 12, "check": 12, "standard": 16, "finest": 20})
    card, _ = run_track("L", textbook("gyroid", density=0.05), recipe=recipe)
    assert card.verdict == "unresolved" and "too coarse" in card.reasons[0]


def test_voxels_are_judged_by_splitting_them():
    x = (np.arange(12) + 0.5) / 12 - 0.5
    a, b, c = np.meshgrid(x**2, x**2, x**2, indexing="ij")
    solid = (b + c <= 0.06) | (a + c <= 0.06) | (a + b <= 0.06)
    card, raw = run_track("L", Design("cross", Grid(solid), 10 * np.eye(3)))
    assert len(raw) >= 2 and raw[1].settings["grid"] == [24, 24, 24]
    # cubes are too stiff when they are coarse, so finer cubes must give a smaller value
    assert raw[0].stiffness_MPa[0, 0] > raw[1].stiffness_MPa[0, 0]
    assert card.uncertainty["numerical"] == card.uncertainty["mesh_difference"]


def test_disagreeing_methods_give_no_score():
    recipe = small(plane={"quick": 64, "check": 64, "standard": 96, "finest": 128})
    recipe.settings["struts"] = {**recipe.settings["struts"], "expected_error": 1e-6}
    card, _ = run_track("L", textbook("honeycomb", density=0.3), recipe=recipe)
    assert card.verdict == "unresolved" and "differ by more" in card.reasons[0]


def test_unknown_tracks_are_refused():
    with pytest.raises(UnsupportedError, match="does not exist"):
        run_track("X", textbook("octet", density=0.1))


def test_the_thinnest_strut_sets_the_uncertainty():
    d = textbook("square", density=0.5, cell_mm=10.0)
    s = d.shape
    uneven = d.with_shape(Struts(s.nodes_fraction, s.start, s.end, s.shift, s.radius_mm * np.array([1.0, 0.5])))
    recipe = small(plane={"quick": 32, "check": 32, "standard": 40, "finest": 48})
    card, raw = run_track("L", uneven, recipe=recipe)
    cubes = raw[-1].settings["grid"][0]
    thin = 2 * 0.5 * s.radius_mm[0]
    assert card.uncertainty["expected_error"] == pytest.approx(0.5 * 10 / cubes / thin)


@pytest.mark.parametrize("track", ["L", "D"])
def test_every_figure_of_a_card_has_a_name_and_an_explanation(track):
    card, _ = run_track(track, textbook("octet", density=0.05, cell_mm=10.0), quick=track == "L")
    assert set(card.results) - set(FIGURES) <= {"stiffness_MPa"}
    assert set(card.uncertainty) <= set(DOUBTS)
    assert sum("counts as 1 MPa" in t for t in card.notes) == 1


def test_a_quick_run_is_marked():
    recipe = small(plane={"quick": 32, "check": 48, "standard": 64, "finest": 96})
    card, raw = run_track("L", textbook("square", density=0.5), recipe=recipe, quick=True)
    assert len(raw) == 2 and any("not valid for a ranking" in t for t in card.notes)


def test_the_wall_of_a_mesh_is_measured():
    """A solid plate, 4 mm thick, given as a closed mesh."""
    v = np.array([[x, y, z] for x in (0, 10) for y in (0, 10) for z in (3, 7)], float)
    t = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4]]
    plate = Design("plate", Mesh(v, np.array([*t, [1, 5, 7], [1, 7, 3]])), 10 * np.eye(3), load_direction=(1, 0, 0))
    recipe = small(solid={"quick": 16, "check": 16, "standard": 20, "finest": 24})
    card, raw = run_track("L", plate, recipe=recipe, quick=True)
    assert card.uncertainty["expected_error"] == pytest.approx(0.5 * 10 / 16 / 4, rel=0.15)
    assert 0 < raw[-1].seconds < 100
