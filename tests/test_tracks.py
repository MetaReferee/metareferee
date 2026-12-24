"""Track L from the design to the card."""

import numpy as np
import pytest

from metareferee.core.cards_in import Recipe
from metareferee.core.design import Design, Grid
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
