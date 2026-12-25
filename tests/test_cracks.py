"""Track F: how far the solid is stretched, and when it could begin to crack."""

import numpy as np
import pytest

from metareferee.cards.card import Card
from metareferee.cards.page import card_page
from metareferee.checks import check_design
from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Grid
from metareferee.core.result import RawResult
from metareferee.engines.native.crush import Crush, CrushSettings
from metareferee.errors import UnsupportedError
from metareferee.geometry.library import textbook
from metareferee.geometry.quads import pixel_mesh
from metareferee.tracks import run_track
from metareferee.tracks.cracks import begins, judge

PLASTIC = Material.load("house-plastic-1")


def bricks():
    """Flat layers on short columns that stand in the gaps of the layer below, like in a brick wall. The layers bend."""
    solid = np.zeros((24, 24), bool)
    solid[:, :3] = solid[:, 12:15] = True
    solid[:3, 3:12] = solid[12:15, 15:] = True
    return solid


def cell():
    return Design("bricks", Grid(bricks()), np.diag([2.0, 2.0]))


@pytest.mark.parametrize("fast", [True, False])
def test_a_pressed_block_is_never_stretched_under_tension(fast):
    """The whole block yields, but it is only pressed together. So nothing counts, although the strain is large."""
    block = pixel_mesh(np.ones((3, 3), bool), np.ones(2))
    settings = CrushSettings(strain=0.2, contact=False, speed=2e-3, watch=(0.01, 0.1), fast=fast)
    r = Crush([block], PLASTIC, settings).run()[0]
    assert r.plastic.max() > 0.15 and (r.history["stretched_0.01"] == 0).all()


@pytest.mark.parametrize("fast", [True, False])
def test_a_bent_wall_is_stretched_on_one_side_only(fast):
    """The layers bend. A part of the solid is stretched there, and larger limits are passed later."""
    settings = CrushSettings(strain=0.3, speed=6e-3, watch=(0.02, 0.1, 0.3), fast=fast)
    r = Crush([pixel_mesh(bricks(), np.ones(2))], PLASTIC, settings).run()[0]
    shares = np.array([r.history[f"stretched_{v:g}"] for v in settings.watch])
    assert (np.diff(shares, axis=1) >= -1e-12).all() and (np.diff(shares, axis=0) <= 1e-12).all()
    # plastic strain at the end, wherever it came from, is an upper limit
    assert 0.03 < shares[0, -1] < (r.plastic > 0.015).mean() and shares[1, -1] > 0


def test_both_versions_of_the_engine_see_the_same():
    settings = {"strain": 0.2, "speed": 6e-3, "watch": (0.05, 0.1)}
    a, b = (Crush([pixel_mesh(bricks(), np.ones(2))], PLASTIC, CrushSettings(**settings, fast=f)).run()[0]
            for f in (True, False))  # fmt: skip
    for name in ("stretched_0.05", "stretched_0.1"):
        assert a.history[name] == pytest.approx(b.history[name], abs=2e-3)


def made_up(at, strain=0.6, outcome="completed", scale=1.0):
    """The share of stretched solid passes 1% at the given strains, one for each limit of the recipe."""
    r, x = RawResult("d", "r", "native-crush", "1", outcome, ""), np.linspace(0, strain, 601)
    r.history = {"strain": x, "stress_MPa": scale * np.minimum(20 * x, 1.0)}
    for limit, begin in zip(Recipe.load("crack-cell-2d").settings["watch"], at):
        r.history[f"stretched_{limit:g}"] = np.where(x > begin, 0.02, 0.0)
    r.health = {"solid_share": 0.2}
    return r


def judged(*raw):
    d, recipe = cell(), Recipe.load("crack-cell-2d")
    card = Card.begin(d, recipe, PLASTIC, check_design(d), None)
    judge(card, list(raw), recipe)
    return card


def test_the_figures_of_a_card():
    card = judged(made_up((0.1, 0.2, 0.3, 0.5, 0.9)), made_up((0.1, 0.2, 0.33, 0.5, 0.9)))
    r = card.results
    assert card.verdict == "scored" and r["crack_strain"] == pytest.approx(0.3, abs=2e-3)
    assert r["cracks_from"][:4] == pytest.approx([0.1, 0.2, 0.3, 0.5], abs=2e-3) and r["cracks_from"][4] is None
    # the stress rises to 1 within 5% strain, so the energy up to the strain e is e - 0.025
    assert r["energy_until_cracks_MPa"] == pytest.approx([0.075, 0.175, 0.275, 0.475, 0.575], abs=3e-3)
    assert card.uncertainty["crack_strain_difference"] == pytest.approx(0.03, abs=2e-3)


def test_what_leaves_the_answer_open():
    early = judged(made_up((0.1, 0.2, 0.3, 0.5, 0.9)), made_up((0.1, 0.2, 0.4, 0.5, 0.9)))
    assert early.verdict == "unresolved" and "earlier or later" in early.reasons[0]
    other = judged(made_up((0.1, 0.2, 0.3, 0.5, 0.9)), made_up((0.1, 0.2, 0.3, 0.5, 0.9), scale=1.3))
    assert any("depends on the mesh" in t for t in other.reasons)
    never = judged(made_up((9, 9, 9, 9, 9)))
    assert never.results["crack_strain"] == pytest.approx(0.6) and any("would not crack" in n for n in never.notes)
    assert begins(made_up((0.1, 0.2, 0.3, 0.5, 0.9)), 0.1, 0.05) is None


def test_from_a_cell_to_its_card():
    r = Recipe.load("crack-cell-2d")
    changes = {"cells": [1, 1], "strain": 0.3, "elements_across_wall": [3, 4], "speed": 6e-3, "smallest_element": 0.03,
               "elements_along_cell": 16, "swings_before_buckling": 0}  # fmt: skip
    recipe = Recipe(**{**r.__dict__, "settings": {**r.settings, **changes}})
    card, raw = run_track("F", cell(), recipe=recipe)
    assert len(raw) == 2 and len(card.results["cracks_from"]) == 5, card.reasons
    known = [v for v in card.results["cracks_from"] if v is not None]
    assert known and known == sorted(known)
    assert "First cracks" in card_page(card, raw, cell())
    assert run_track("F", textbook("octet", density=0.1))[0].verdict == "failed"
    with pytest.raises(UnsupportedError, match="does not use the material"):
        run_track("F", cell(), material="house-rubber-1")
