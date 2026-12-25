"""Track S: blocks of growing size against an endless pattern."""

import numpy as np
import pytest

from metareferee.cards.card import Card
from metareferee.cards.page import card_page
from metareferee.checks import check_design
from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Grid
from metareferee.core.result import RawResult
from metareferee.geometry.library import textbook
from metareferee.geometry.raster import to_grid
from metareferee.tracks import run_track
from metareferee.tracks.size import block_of, judge


@pytest.fixture(scope="module")
def recipe():
    """The official recipe with two small blocks, small squeezes, coarse meshes and fast tests."""
    r = Recipe.load("size-cell-2d")
    changes = {"sizes": [1, 2], "pixels": 32, "cells": [1, 1], "strain": 0.24, "elements_across_wall": [3, 3], "speed": 6e-3,
               "smallest_element": 0.03, "elements_along_cell": 14, "swings_before_buckling": 0}  # fmt: skip
    return Recipe(**{**r.__dict__, "settings": {**r.settings, **changes}})


def frame():
    return Design("frame", Grid(np.pad(np.zeros((16, 16), bool), 4, constant_values=True)), np.diag([2.0, 2.0]))


def test_a_block_holds_the_same_solid_as_its_cells():
    d = textbook("honeycomb", density=0.2, cell_mm=3.0)
    block, share = block_of(d, 3, 64)
    cell = np.diag(d.cell_mm)
    assert np.diag(block.cell_mm)[1] == pytest.approx(3 * cell[1])
    assert np.diag(block.cell_mm)[0] * share == pytest.approx(3 * cell[0])
    assert block.shape.solid.mean() / share == pytest.approx(to_grid(d, 64).solid.mean())
    assert not block.shape.solid[[0, -1]].any()  # empty space on both sides
    assert block.shape.solid[:, [0, -1]].any()  # and none below the plates


def made_up(factor, strain=0.5, outcome="completed"):
    r = RawResult("d", "r", "native-crush", "1", outcome, "")
    x = np.linspace(0, strain, 101)
    r.history, r.health = {"strain": x, "stress_MPa": factor * np.minimum(20 * x, 1.0)}, {"solid_share": 0.2}
    return r


@pytest.mark.parametrize(
    ("factors", "needed"), [((0.5, 0.95, 0.97), 2), ((0.95, 0.5, 0.93), 4), ((0.5, 0.6, 0.7), None)]
)
def test_the_size_from_which_on_a_block_is_large_enough(factors, needed):
    d, recipe = frame(), Recipe.load("size-cell-2d")
    card = Card.begin(d, recipe, Material.load("house-plastic-1"), check_design(d), None)
    judge(card, [made_up(1.0), *map(made_up, factors)], [1, 2, 4], recipe)
    assert card.results["cells_needed"] == needed and card.results["block_energy"] == pytest.approx(factors)
    assert card.verdict == "scored" and any("takes in 70%" in n for n in card.notes) == (needed is None)


def test_blocks_that_end_early_leave_the_answer_open():
    d, recipe = frame(), Recipe.load("size-cell-2d")
    card = Card.begin(d, recipe, Material.load("house-plastic-1"), check_design(d), None)
    judge(card, [made_up(1.0), made_up(0.9, 0.1, "stopped_early")], [1], recipe)
    assert card.verdict == "unresolved" and card.results["compared_until"] == pytest.approx(0.1)


def test_from_a_cell_to_its_card(recipe):
    card, raw = run_track("S", frame(), recipe=recipe)
    assert len(raw) == 3 and card.results["block_sizes"] == [1, 2], card.reasons
    # one frame between two glued plates cannot lean to one side as easily as a pattern without end
    assert all(0.3 < v < 3 for v in card.results["block_energy"])
    assert raw[1].settings["support"] == "plates" and raw[1].settings["copies"] is False
    assert raw[1].health["element_mm"] == pytest.approx(raw[0].health["element_mm"], rel=0.05)
    assert "Cells that a block needs" in card_page(card, raw, frame())


def test_lattices_in_space_are_refused(recipe):
    card, raw = run_track("S", textbook("octet", density=0.1), recipe=recipe)
    assert card.verdict == "failed" and raw == [] and "plane cells" in card.reasons[0]
