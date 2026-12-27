"""The fast guesser. Its accuracy is measured in training/fast_guesser, and these tests check that it is used rightly."""

import json
import pathlib

import numpy as np
import pytest

import metareferee.guess as module
from metareferee.cli import main
from metareferee.core.cards_in import Material
from metareferee.core.design import Design, Grid
from metareferee.errors import RefereeError, UnsupportedError
from metareferee.geometry.library import textbook
from metareferee.geometry.trusses import truss_cell
from metareferee.guess import LEVELS, about, guess
from metareferee.guess.network import bend, filtered, network, smaller
from metareferee.guess.numbers import LOAD, SHAPE, load_numbers, shape_numbers
from metareferee.prediction import PredictionSet

PLASTIC = Material.load("house-plastic-1")
ROOT = pathlib.Path(__file__).parents[1]


def picture(packed):
    return np.unpackbits(packed)[: 96 * 96].reshape(96, 96).astype(bool)


def square_cell(solid, load=(0.0, 1.0)):
    return Design("cell", Grid(solid), np.eye(2) * 10.0, load_direction=load)


@pytest.fixture(scope="module")
def cells():
    """Three cells that the training program kept, with the answers that it calculated with another library."""
    try:
        m = module._model("instant")
    except UnsupportedError:
        pytest.skip("the guesser is being trained")
    return [picture(p) for p in m["check_pictures"]], m["check_answers"], float(m["floor"])


# ---------------------------------------------------------------------------------------------------------- the numbers
def test_the_numbers_of_a_simple_shape():
    """Two upright walls and one flat layer: every number can be counted by hand."""
    solid = np.zeros((96, 96), bool)
    solid[:12], solid[48:60], solid[:, 40:48] = True, True, True
    n = dict(zip(SHAPE, shape_numbers(solid)))
    assert n["solid share"] == pytest.approx(0.25 + 0.75 / 12)
    assert n["solid share of the emptiest layer across the load"] == 0.25
    assert n["solid share of the fullest column along the load"] == 1
    assert n["longest straight run along the load"] == 1 and n["longest straight run across the load"] == 1
    assert n["share of the columns that run straight through"] == 0.25
    assert n["share of the layers that run straight through"] == pytest.approx(8 / 96)
    assert n["surface along the load"] == pytest.approx(0.75 * 2 / 96)
    assert n["width of the holes, widest"] == pytest.approx(18 / 96, abs=0.01)


def test_the_numbers_of_a_loaded_cell():
    """Straight walls along the load carry it alone, so the stress in them is the average stress times four."""
    solid = np.zeros((96, 96), bool)
    solid[:12], solid[48:60] = True, True
    n = dict(zip(LOAD, load_numbers(solid, PLASTIC)))
    young, nu = PLASTIC.small_strain
    assert n["stiffness along the load"] == pytest.approx(0.25 * young / (1 - nu**2), rel=0.02)
    in_wall = 4 * np.sqrt(1 - nu + nu**2)  # von Mises stress of a sheet that keeps its thickness
    assert n["stress in the walls that 50% of the solid stay below"] == pytest.approx(in_wall, rel=0.02)
    # walls of the width t between endless copies buckle as free columns over two cells
    slender = np.pi**2 / 12 * (0.125 / 2) ** 2 * 0.25 * young / (1 - nu**2) * 4 / 4
    assert n["buckling stress of the pattern 0 1"] == pytest.approx(slender * 4, rel=0.6)


def test_a_gap_of_a_single_pixel_stays_open():
    """Larger squares would close the two slits, and the cell would seem to be nearly as stiff as a solid block."""
    solid = np.ones((96, 96), bool)
    solid[:88, 24], solid[np.arange(48, 136) % 96, 72] = False, False
    material = Material.load("house-plastic-1")
    fine, rough = (load_numbers(solid, material, n)[0] for n in (96, 48))
    assert fine < 0.5 * rough


def test_partly_solid_squares_count_as_thinner_sheets():
    fine = np.zeros((96, 96), bool)
    fine[:12] = fine[:, :12] = True
    coarse, same = load_numbers(fine, PLASTIC, 48), load_numbers(np.roll(fine, (1, 1), (0, 1)), PLASTIC, 48)
    assert same[0] == pytest.approx(coarse[0], rel=0.03)  # moved by half a square


# ---------------------------------------------------------------------------------------------------------- the network
def test_a_filter_sees_the_other_side_of_the_border():
    rng = np.random.default_rng(1)
    h, w = rng.normal(size=(6, 6, 2)), rng.normal(size=(3, 3, 2, 4))
    out = filtered(h, w, np.arange(4.0), 1)
    want = sum(h[(5 + a) % 6, (0 + b) % 6] @ w[a + 1, b + 1] for a in (-1, 0, 1) for b in (-1, 0, 1)) + np.arange(4.0)
    assert out.shape == (6, 6, 4) and np.allclose(out[5, 0], want)
    assert np.allclose(filtered(h, w, np.arange(4.0), 2), out[::2, ::2])
    assert bend(np.array([0.0, 10.0, -10.0])) == pytest.approx([0, 10, 0], abs=1e-9)


def test_a_network_without_filters_ignores_the_picture():
    rng = np.random.default_rng(1)
    w = {"d0": rng.normal(size=(3, 5)), "e0": np.zeros(5), "d1": rng.normal(size=(5, 5)), "e1": np.zeros(5),
         "d2": rng.normal(size=(5, 2)), "e2": np.ones(2)}  # fmt: skip
    a, b = (network(w, np.full((48, 48), v), np.ones(3)) for v in (0.0, 1.0))
    assert a.shape == (2,) and np.array_equal(a, b)
    assert smaller(np.ones((96, 96), bool)).shape == (48, 48)


def test_numpy_gives_the_answers_of_the_training_program(cells):
    solids, answers, floor = cells
    for solid, want in zip(solids, answers):
        g = guess(square_cell(solid))
        assert g.stress_MPa[1:] == pytest.approx(np.maximum(np.exp(want) - floor, 0), rel=5e-3, abs=2e-3)


# ------------------------------------------------------------------------------------------------------------ the guess
def test_shifted_turned_and_mirrored_cells_get_nearly_the_same_guess(cells):
    solid = cells[0][0]
    g = guess(square_cell(solid))
    for other in (np.roll(solid, (17, 40), (0, 1)), solid[::-1]):
        assert guess(square_cell(other)).level_MPa == pytest.approx(g.level_MPa, rel=0.15)
    turned = guess(square_cell(solid.T, load=(1.0, 0.0)))
    assert np.array_equal(turned.stress_MPa, g.stress_MPa) or turned.level_MPa == pytest.approx(g.level_MPa, rel=0.15)


def test_a_guess_has_a_range(cells):
    g = guess(square_cell(cells[0][1]))
    assert g.strain[0] == 0 and g.strain[-1] == pytest.approx(0.4) and g.stress_MPa[0] == 0
    assert (g.low_MPa <= g.stress_MPa).all() and (g.high_MPa >= g.stress_MPa).all()
    assert g.high_MPa[20] > g.low_MPa[20] and 0 < g.energy_MPa < 40
    assert g.level == "instant" and g.seconds > 0


def test_lattices_of_struts_in_space():
    """The finished network gives the answers of the training program, which used another library."""
    try:
        m = module._model("struts")
    except UnsupportedError:
        pytest.skip("the guesser for lattices in space is being trained")
    for family, number, want in zip(m["check_family"], m["check_number"], m["check_answers"]):
        g = guess(truss_cell(str(family), int(number)))
        assert g.stress_MPa[1:] == pytest.approx(np.maximum(np.exp(want) - float(m["floor"]), 0), rel=5e-3, abs=1e-4)
        assert (g.low_MPa <= g.stress_MPa).all() and (g.high_MPa >= g.stress_MPa).all() and not g.notes
    with pytest.raises(UnsupportedError, match="only the level 'instant'"):
        guess(textbook("octet", density=0.1), level="rough")
    with pytest.raises(UnsupportedError, match="cubic cells"):
        d = textbook("octet", density=0.1)
        guess(Design("long", d.shape, d.cell_mm * [[1], [1], [2]]))
    assert "only knows lattices" in guess(textbook("octet", density=0.02)).notes[0]


def test_what_the_guesser_does_not_know(cells):
    with pytest.raises(UnsupportedError, match="plane cells"):
        guess(textbook("gyroid", density=0.1))
    with pytest.raises(UnsupportedError, match="square cells"):
        guess(textbook("honeycomb", density=0.3))
    with pytest.raises(UnsupportedError, match="no guesser of the kind"):
        guess(square_cell(cells[0][0]), level="perfect")
    bands = np.zeros((96, 96), bool)
    bands[:, 10:30] = True
    with pytest.raises(RefereeError, match="it carries no load"):
        guess(square_cell(bands))
    heavy = np.ones((96, 96), bool)
    heavy[30:50, 30:50] = False
    assert any("solid" in n for n in guess(square_cell(heavy)).notes)


def test_every_model_says_how_good_it_is():
    for level in LEVELS:
        try:
            facts = about(level)
        except UnsupportedError:
            continue
        assert facts["level"] == level and facts["training_cells"] > 0 and not facts["shuffled"]
        assert 0 < facts["test"]["median_error"] < 1 and facts["range"]["official"]["cells"] >= 80


def test_the_command(tmp_path, capsys, cells):
    square_cell(cells[0][0]).save(tmp_path / "c.json")
    assert main(["guess", str(tmp_path / "c.json"), "--out", str(tmp_path / "g.json")]) == 0
    said = capsys.readouterr().out
    assert "This is a guess and not a score" in said
    data = json.loads((tmp_path / "g.json").read_text())
    assert len(data["guesses"]) == 1 and len(data["guesses"][0]["stress_MPa"]) == len(data["strain"])


# ------------------------------------------------------------------------------------------- what we say about it is right
@pytest.mark.parametrize("level", LEVELS)
def test_the_scored_guesses_came_from_these_networks(level):
    """The results in Track P belong to the networks that a user gets, and not to an older version of them."""
    cells = PredictionSet.load("predict-2d-test")
    name = next(n for n, family in cells.families.items() if family == "honeycomb")
    g = guess(square_cell(cells.pictures[name]), level)
    stored = json.loads((ROOT / f"submissions/fast-guesser-{level}-2d-test/predictions.json").read_text())["curves"]
    for column in ("stress_MPa", "low_MPa", "high_MPa"):
        kept = np.array(stored[name][column])
        np.testing.assert_allclose(np.interp(cells.strain, g.strain, getattr(g, column)), kept, atol=0.02 * kept.max())


def test_the_tables_of_the_model_card_are_up_to_date(monkeypatch):
    """`python training/fast_guesser/report.py` writes them."""
    monkeypatch.syspath_prepend(str(ROOT / "training/fast_guesser"))
    import report

    text = report.PAGE.read_text(encoding="utf-8")
    assert report.filled(text) == text
    assert "**No.**" in report.requirements(), "the card also says what was not reached"
