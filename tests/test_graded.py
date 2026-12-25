"""Track G: layers of different density against an even part of the same weight."""

import numpy as np
import pytest

from metareferee.cards.card import Card
from metareferee.cards.page import card_page
from metareferee.checks import check_design
from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Grid
from metareferee.core.result import RawResult
from metareferee.errors import DesignError, UnsupportedError
from metareferee.geometry.library import textbook
from metareferee.tracks import run_track
from metareferee.tracks.graded import energy_below, judge, layered

PLASTIC = Material.load("house-plastic-1")


def frame():
    return Design("frame", Grid(np.pad(np.zeros((16, 16), bool), 4, constant_values=True)), np.diag([2.0, 2.0]))


def changed(**changes):
    r = Recipe.load("graded-cell-2d")
    return Recipe(**{**r.__dict__, "settings": {**r.settings, **changes}})


def test_a_part_has_layers_with_the_wanted_densities():
    d = textbook("honeycomb", density=0.2, cell_mm=3.0)
    part = layered(d, [0.7, 0.9, 1.1, 1.3], 2, 192)
    cell = np.diag(d.cell_mm)
    assert np.diag(part.cell_mm) == pytest.approx([2 * cell[0], 4 * cell[1]])
    whole = part.shape.solid.mean()
    each = [layer.mean() / whole for layer in np.split(part.shape.solid, 4, axis=1)]
    assert each == pytest.approx([0.7, 0.9, 1.1, 1.3], abs=0.02)
    assert whole == pytest.approx(layered(d, [1.0] * 4, 2, 192).shape.solid.mean(), rel=0.01)
    turned = Design("turned", d.shape, d.cell_mm, load_direction=(1.0, 0.0))
    assert np.diag(layered(turned, [1.0, 1.0], 1, 64).cell_mm) == pytest.approx([cell[1], 2 * cell[0]])
    with pytest.raises(DesignError, match="cannot have"):
        layered(textbook("square", density=0.6), [2.0, 0.0], 1, 64)


def test_energy_before_a_stress_is_exceeded():
    x = np.linspace(0, 0.5, 501)
    rising = 10 * x  # reaches the stress 2 at a strain of 0.2
    assert energy_below(x, rising, 2.0) == pytest.approx(0.2, rel=1e-6)
    assert energy_below(x, rising, 99.0) == pytest.approx(1.25, rel=1e-6)
    peak = np.where(x < 0.1, 30 * x, 1.0)  # a peak of 3, then a level stress of 1
    assert energy_below(x, peak, 1.5) == pytest.approx(0.5 * 0.05 * 1.5, rel=1e-3)
    assert energy_below(x, 5 + x, 1.0) == 0


def made_up(x, y, share=0.2, outcome="completed", account=0.0):
    r = RawResult("d", "r", "native-crush", "1", outcome, "It was stopped." if outcome != "completed" else "")
    r.history = {"strain": x, "stress_MPa": y}
    r.health = {"solid_share": share, "energy_account_error": account}
    return r


def judged(even, graded):
    d, recipe = frame(), Recipe.load("graded-cell-2d")
    card = Card.begin(d, recipe, PLASTIC, check_design(d), None)
    judge(card, [even, graded], [0.7, 0.9, 1.1, 1.3], recipe)
    return card


def test_a_graded_part_wins_for_low_stresses_and_loses_for_others():
    """The even part has a level stress of 1. The stress of the graded part rises evenly from 0.5 to 1.5."""
    x = np.linspace(0, 0.6, 601)
    even, graded = np.minimum(1000 * x, 1.0), np.minimum(1000 * x, 0.5 + x / 0.6)
    card = judged(made_up(x, even), made_up(x, graded))
    r = card.results
    assert card.verdict == "scored" and r["even_height_MPa"] == pytest.approx(1.0)
    assert r["gain_total"] == pytest.approx(1.0, abs=5e-3) and r["allowed_MPa"] == pytest.approx(1.05)
    gains = dict(zip(r["allowed_stresses"], r["gains"]))
    assert gains[0.75] > 50  # below its level, the even part only bends a little
    assert r["gain_fair"] == pytest.approx(
        (0.5 * 0.33 + 0.33**2 / 1.2) / 0.6, rel=5e-3
    )  # until the stress reaches 1.05
    assert gains[2.0] == pytest.approx(1.0, abs=5e-3) and any("for 2 of 6 allowed" in n for n in card.notes)


def test_what_leaves_the_answer_open():
    x = np.linspace(0, 0.6, 61)
    y = np.minimum(50 * x, 1.0)
    assert any("weight" in t for t in judged(made_up(x, y), made_up(x, y, share=0.22)).reasons)
    assert any("account" in t for t in judged(made_up(x, y), made_up(x, y, account=0.03)).reasons)
    early = judged(made_up(x, y), made_up(x[:20], y[:20], outcome="stopped_early"))
    assert early.verdict == "unresolved" and any("ended early. It was stopped." in t for t in early.reasons)
    assert judged(made_up(x, y), made_up(x[:2], y[:2])).verdict == "failed"


def test_from_a_cell_to_its_card():
    recipe = changed(layers=[0.8, 1.2], columns=1, pixels=48, strain=0.45, elements_across_wall=[3, 3], speed=6e-3,
                     smallest_element=0.03, swings_before_buckling=0)  # fmt: skip
    card, raw = run_track("G", frame(), recipe=recipe)
    assert len(raw) == 2 and card.results["layers"] == [0.8, 1.2], card.reasons
    assert raw[0].settings["support"] == "plates" and raw[0].health["elements"] == pytest.approx(raw[1].health["elements"], rel=0.15)  # fmt: skip
    assert 0.5 < card.results["gain_total"] < 1.5
    page = card_page(card, raw, frame())
    assert "graded part" in page and "even part" in page and "coarser mesh</text>" not in page
    with pytest.raises(UnsupportedError, match="average of 1"):
        run_track("G", frame(), recipe=changed(layers=[1.0, 1.2]))
    assert run_track("G", textbook("octet", density=0.1))[0].verdict == "failed"
