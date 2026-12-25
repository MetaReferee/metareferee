"""Track W: waves in endless lattices, and the frequencies that are blocked."""

import json

import numpy as np
import pytest

from metareferee.cards.page import card_page
from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Grid
from metareferee.defects import tiled
from metareferee.engines.frames import Frame
from metareferee.engines.waves import BeamWaves, SheetWaves, blocked, sharpen, wave_vectors, weakest_decay
from metareferee.geometry.library import textbook
from metareferee.geometry.struts import normalise
from metareferee.tracks import run_track
from metareferee.tracks.waves import missed, width

PLASTIC = Material.load("house-plastic-1")


@pytest.fixture(scope="module")
def recipe():
    """The official recipe with fewer waves and coarser meshes."""
    r = Recipe.load("waves")
    changes = {"wave_steps": {"plane": 6, "space": 4}, "elements_across_wall": [2, 3], "elements_along_cell": 24, "rounds": 2,
               "steps_along_load": 5, "bands": {"plane": 14, "space": 14}}  # fmt: skip
    return Recipe(**{**r.__dict__, "settings": {**r.settings, **changes}})


@pytest.mark.parametrize("engine", [SheetWaves(), BeamWaves()])
def test_waves_with_known_speed(engine):
    for case in engine.self_test():
        assert case.ok, case


def test_every_wave_counts_once():
    q = wave_vectors(2, 6)
    assert len(q) == (36 - 4) / 2 + 4  # only four waves are their own opposite
    assert len(np.unique(np.minimum((q @ [36, 6]) % 1e9, ((-q % 1) @ [36, 6]) % 1e9).round(6))) == len(q)
    assert len(wave_vectors(3, 4)) == (64 - 8) / 2 + 8


def test_blocked_ranges_lie_between_the_bands():
    q = np.array([[0.0], [0.25], [0.5]])
    f = np.array([[0.0, 2.0, 3.0], [0.6, 1.9, 2.05], [1.0, 1.5, 2.4]])
    assert blocked(q, f, 0.01) == [(1.0, 1.5, 1), (2.0, 2.05, 2)]
    assert blocked(q, f, 0.1) == [(1.0, 1.5, 1)]


def test_the_ends_of_a_range_are_found_between_the_points_of_the_grid():
    def solve(q):
        return np.array([1 - (q[0] - 0.31) ** 2 - (q[1] - 0.2) ** 2, 2 + (q[0] - 0.12) ** 2 + (q[1] - 0.41) ** 2])

    q = wave_vectors(2, 5)
    f = np.array([solve(v) for v in q])
    low, high = sharpen(solve, q, f, blocked(q, f, 0.01)[0], 0.2, 8)
    assert (low, high) == pytest.approx((1, 2), abs=1e-5)


def test_a_chain_of_masses_weakens_fast_vibrations():
    """Springs of stiffness 1 between masses of 1: above the frequency 2, z + 1/z = 2 - w^2."""
    for w in (2.1, 3.0):
        z = weakest_decay(np.array([[2 - w**2]]), np.array([[-1.0]]))
        b = w**2 - 2
        assert z == pytest.approx((b - np.sqrt(b**2 - 4)) / 2)
    assert weakest_decay(np.array([[2 - 1.5**2]]), np.array([[-1.0]])) == pytest.approx(1)


def test_a_vibration_dies_out_in_a_long_block_as_predicted():
    """A ring of 14 cells, shaken in the first one with a blocked frequency."""
    d = textbook("honeycomb", density=0.06, cell_mm=1.0)
    r = BeamWaves().run(d, Recipe.load("waves"), PLASTIC)
    low, high = r.health["blocked"][0]
    young, poisson = PLASTIC.small_strain
    stiff = young / (1 - poisson**2)
    side = np.sqrt(np.linalg.det(d.cell_mm))
    w = np.pi * (low + high) * np.sqrt(young) / side
    ring = tiled(d.with_shape(normalise(d.shape)), (1, 14))
    f = Frame(ring.shape, ring.cell_mm, stiff, poisson, 1.0, parts=4)
    zero = np.zeros(2)
    shaken = f._matrix(f.k, zero).real - w**2 * f._matrix(f.m, zero).real
    push = np.zeros(f.size)
    push[:2] = 1, 0.7
    joints = normalise(ring.shape).nodes_fraction
    move = np.linalg.solve(shaken, push).reshape(-1, 3)[: len(joints), :2]
    cell = np.floor(14 * joints[:, 1] + 1e-9)
    size = [np.linalg.norm(move[cell == k]) for k in range(6)]
    assert (size[5] / size[2]) ** (1 / 3) == pytest.approx(r.health["decay_per_cell"], rel=0.03)


def test_both_methods_agree_for_thin_walls(recipe):
    d = textbook("honeycomb", density=0.06)
    a = SheetWaves().run(d, recipe, PLASTIC).health
    b = BeamWaves().run(d, recipe, PLASTIC).health
    assert a["blocked"][0] == pytest.approx(b["blocked"][0], rel=0.05)
    assert a["bands_below"][0] == b["bands_below"][0] == 12


def test_size_and_stiffness_do_not_matter(recipe):
    small, large = textbook("honeycomb", density=0.1, cell_mm=2.0), textbook("honeycomb", density=0.1, cell_mm=50.0)
    a = BeamWaves().run(small, recipe, PLASTIC).health["blocked"][0]
    assert BeamWaves().run(large, recipe, PLASTIC).health["blocked"][0] == pytest.approx(a, rel=1e-6)
    softer = Material("soft", "elastic", "test", youngs_MPa=3.0, poisson=PLASTIC.poisson)
    assert SheetWaves().run(small, recipe, softer).health["blocked"][0] == pytest.approx(
        SheetWaves().run(large, recipe, PLASTIC).health["blocked"][0], rel=1e-3
    )


def test_the_distance_between_two_answers():
    assert width([1.0, 1.5]) == pytest.approx(0.4)
    assert missed([1.0, 1.5], [[3.0, 4.0], [1.0, 1.375]]) == pytest.approx(0.1)
    assert missed([1.0, 1.5], []) == pytest.approx(0.4)


def test_from_a_honeycomb_to_its_card(recipe):
    d = textbook("honeycomb", density=0.1)
    card, raw = run_track("W", d, recipe=recipe)
    assert card.verdict == "scored" and [r.engine for r in raw] == ["sheet-waves", "sheet-waves", "beam-waves"]
    assert card.results["blocked_width"] == pytest.approx(0.21, abs=0.03) and card.results["weakening_dB"] > 20
    assert card.uncertainty["mesh_difference"] < 0.1 and card.uncertainty["method_difference"] < 0.1
    json.dumps(card.to_dict())
    page = card_page(card, raw, d)
    assert ">blocked</text>" in page and page.count("<polyline") >= 10


def test_a_card_without_a_blocked_range(recipe):
    card, _ = run_track("W", textbook("octet", density=0.05), recipe=recipe)
    assert card.verdict == "scored" and card.results["blocked_width"] == 0 and card.results["blocked_from"] is None
    assert any("is blocked in every direction" in n for n in card.notes)
    thick, _ = run_track("W", textbook("diamond-struts", density=0.1), recipe=recipe)
    assert thick.verdict == "unresolved" and "slender beams" in thick.reasons[0]


def test_what_cannot_be_calculated(recipe):
    voxels = Design("voxels", Grid(np.ones((4, 4, 4), bool)), np.eye(3))
    card, raw = run_track("W", voxels, recipe=recipe)
    assert card.verdict == "failed" and raw == []
    assert not SheetWaves().supports(textbook("octet", density=0.1), recipe).ok
    assert not SheetWaves().supports(textbook("square", density=0.1), Recipe.load("stiffness")).ok
    assert BeamWaves().run(voxels, recipe, PLASTIC).outcome == "unsupported"
