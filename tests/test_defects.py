"""Imperfect copies of designs, and the track that uses them."""

import numpy as np
import pytest

from metareferee.core.cards_in import Recipe
from metareferee.core.fingerprint import exact_fingerprint
from metareferee.defects import Flaws, flawed_outline, flawed_struts, tiled
from metareferee.engines.beams import lattice_stiffness
from metareferee.errors import DesignError, UnsupportedError
from metareferee.geometry.library import textbook
from metareferee.geometry.quads import fitted_mesh, outline
from metareferee.geometry.struts import relative_density, strut_pieces
from metareferee.tracks import run_track


@pytest.mark.parametrize("name, copies", [("octet", (2, 2, 2)), ("kelvin", (1, 2, 3)), ("honeycomb", (3, 2))])
def test_several_cells_are_the_same_material_as_one(name, copies):
    a = textbook(name, density=0.1)
    b = tiled(a, copies)
    assert len(b.shape.start) == len(a.shape.start) * np.prod(copies)
    assert np.allclose(np.linalg.norm(b.cell_mm, axis=1), np.linalg.norm(a.cell_mm, axis=1) * copies)
    assert relative_density(b.shape, b.cell_mm) == pytest.approx(relative_density(a.shape, a.cell_mm))
    ca, cb = (lattice_stiffness(d.shape, d.cell_mm) for d in (a, b))
    assert np.allclose(ca, cb, atol=1e-9 * np.abs(ca).max())
    assert strut_pieces(b.shape).count == strut_pieces(a.shape).count == 1


def test_no_flaws_change_nothing_and_seeds_repeat():
    d = textbook("octet", density=0.1)
    assert exact_fingerprint(flawed_struts(d, Flaws(), 1)) == exact_fingerprint(d)
    f = Flaws(thickness=0.1, joints=0.02, missing=0.05)
    codes = [exact_fingerprint(flawed_struts(d, f, seed)) for seed in (1, 1, 2)]
    assert codes[0] == codes[1] != codes[2]


def test_flaws_have_the_stated_size():
    d = tiled(textbook("kelvin", density=0.1), (5, 5, 5))
    f = flawed_struts(d, Flaws(thickness=0.1, joints=0.03, missing=0.1), 3).shape
    count = len(d.shape.start)
    assert abs(len(f.start) - 0.9 * count) < 4 * np.sqrt(count * 0.1 * 0.9)
    assert np.std(f.radius_mm) / d.shape.radius_mm[0] == pytest.approx(0.1, rel=0.1)
    moved = (f.nodes_fraction - d.shape.nodes_fraction) @ d.cell_mm
    length = np.linalg.norm(d.shape.vectors_mm(d.cell_mm), axis=1).mean()
    assert np.std(moved) / length == pytest.approx(0.03, rel=0.1)
    for bad in ({"thickness": -0.1}, {"missing": 0.9}, {"joints": 1.0}):
        with pytest.raises(DesignError, match="negative or too large"):
            Flaws(**bad)


def test_small_lattices_lose_the_same_share_of_struts_on_average():
    """Nine cells of a square grid have 18 struts. With a chance of 1%, 0.18 of them are missing on average."""
    d = tiled(textbook("square", density=0.1), (3, 3))
    left = [len(flawed_struts(d, Flaws(missing=0.01), seed).shape.start) for seed in range(3000)]
    assert 18 - np.mean(left) == pytest.approx(0.18, abs=4 * np.sqrt(0.18 / 3000))
    assert len(flawed_struts(textbook("square", density=0.1), Flaws(missing=0.5), 3).shape.start) >= 1


def test_the_same_seed_gives_the_same_pattern_with_another_strength():
    d = tiled(textbook("honeycomb", density=0.1), (3, 3))
    a, b = (flawed_struts(d, Flaws(thickness=t), 5).shape.radius_mm / d.shape.radius_mm - 1 for t in (0.05, 0.1))
    assert np.allclose(2 * a, b)


def test_an_uneven_outline_moves_by_the_stated_distance():
    d = textbook("square", density=0.3, cell_mm=1.0)
    level, size = outline(d), np.ones(2)
    rough = flawed_outline(level, size, 0.01, 0.1, 4)
    y = np.linspace(0.3, 0.7, 400)  # along one straight wall, away from the joints
    x = np.full(400, 0.075)
    shift = rough(x, y) - level(x, y)
    assert abs(level(x, y)).max() < 1e-9 and 0.004 < np.std(shift) < 0.02
    assert rough(np.array([0.2]), np.array([0.4])) == pytest.approx(rough(np.array([1.2]), np.array([-0.6])))
    assert fitted_mesh(rough, size, 0.02).solid_share == pytest.approx(
        fitted_mesh(level, size, 0.02).solid_share, rel=0.1
    )


def test_track_d_ranks_a_stiff_and_a_soft_lattice():
    octet, _ = run_track("D", textbook("octet", density=0.05), quick=True)
    honey, raw = run_track("D", textbook("honeycomb", density=0.05), quick=True)
    assert 0.5 < honey.results["retention"] < octet.results["retention"] < 1
    assert honey.results["retention"] <= honey.results["retention_median"] <= honey.results["retention_high"]
    assert len(raw[0].history["average_youngs_MPa"]) == honey.results["copies"] == 20
    assert any("assumed" in t for t in honey.notes)
    with pytest.raises(UnsupportedError, match="made of struts"):
        run_track("D", textbook("gyroid", density=0.1))


def test_a_lattice_without_flaws_keeps_everything():
    r = Recipe.load("tolerance-stiffness")
    perfect = Recipe(**{**r.__dict__, "settings": {**r.settings, "flaws": {"thickness": 0, "joints": 0, "missing": 0}}})
    card, _ = run_track("D", textbook("kelvin", density=0.05), recipe=perfect, quick=True)
    assert card.results["retention"] == pytest.approx(1.0, rel=1e-9) and card.uncertainty["sampling"] < 1e-9


def test_an_uneven_outline_moves_flat_and_upright_walls_alike():
    """The shift is a distance, however fast the function changes and whatever way the wall runs."""
    x = (np.arange(400) + 0.5) / 400
    for steep in (0.5, 4.0):
        for wall in (lambda x, y, s=steep: s * (0.5 - x), lambda x, y, s=steep: s * (0.5 - y)):
            moved = flawed_outline(wall, np.ones(2), 0.01, 0.2, seed=3)
            along_x, along_y = (moved(x, np.full(400, 0.31)), moved(np.full(400, 0.31), x))
            across = along_x if abs(wall(0.0, 0.31) - wall(1.0, 0.31)) > 0 else along_y
            level = flawed_outline(lambda x, y: x - x, np.ones(2), 0.01, 0.2, seed=3)
            assert np.all(level(x, x) == pytest.approx(0, abs=1e-12))
            plain = steep * (0.5 - x)
            assert 0.001 < np.abs((across - plain) / steep).max() < 0.05


def test_the_uneven_outline_also_varies_from_bottom_to_top():
    """Averaged over each level, the shift must still change with the height."""
    n = 64
    x, y = np.meshgrid(*[(np.arange(n) + 0.5) / n] * 2, indexing="ij")
    shift = flawed_outline(lambda x, y: x, np.ones(2), 0.01, 0.2, seed=5)(x, y) - x
    assert shift.std() == pytest.approx(0.01, rel=0.5)
    assert np.abs(shift.mean(0)).max() > 0.001 and np.abs(shift.mean(1)).max() > 0.001


def test_no_strut_becomes_thinner_than_a_fifth():
    d = tiled(textbook("octet", density=0.1), (5, 5, 5))
    r = flawed_struts(d, Flaws(thickness=0.5), 1).shape.radius_mm / d.shape.radius_mm[0]
    assert r.min() == pytest.approx(0.2) and (r < 0.2001).mean() > 0.02


def test_copies_without_any_stiffness_count_as_zero(monkeypatch):
    """The first calculation is the perfect lattice. All flawed copies have fallen apart here."""
    real, seen = lattice_stiffness, []

    def only_the_first(*a, **more):
        seen.append(1)
        return real(*a, **more) if len(seen) == 1 else np.zeros((6, 6))

    monkeypatch.setattr("metareferee.tracks.tolerance.lattice_stiffness", only_the_first)
    card, raw = run_track("D", textbook("octet", density=0.05), quick=True)
    assert card.results["retention"] == card.results["retention_high"] == 0 and card.results["failed_share"] == 1
    assert (raw[0].history["average_youngs_MPa"] == 0).all()


def test_the_doubt_of_the_retention_is_half_of_the_95_percent_range(monkeypatch):
    """Copies whose stiffness is spread evenly between 50% and 100%.

    The value that nine in ten of 400 copies exceed then has a standard error of sqrt(0.1 * 0.9 / 400) / 2 = 0.0075.
    Half of the 95% range is 1.96 times as large.
    """
    real, share, seen = lattice_stiffness, np.random.default_rng(1).permutation(np.linspace(0.5, 1, 400)), []

    def spread(*a, **more):
        seen.append(real(*a, **more) if not seen else seen[0] * share[len(seen) - 1])
        return seen[-1]

    monkeypatch.setattr("metareferee.tracks.tolerance.lattice_stiffness", spread)
    r = Recipe.load("tolerance-stiffness")
    many = Recipe(**{**r.__dict__, "settings": {**r.settings, "copies": 400, "cells": 1}})
    card, _ = run_track("D", textbook("octet", density=0.05), recipe=many)
    assert card.results["retention"] == pytest.approx(0.55, abs=0.002)
    assert card.uncertainty["sampling"] == pytest.approx(1.96 * 0.0075, rel=0.15)


def test_every_copy_can_be_drawn_when_the_doubt_is_estimated(monkeypatch):
    """Only the first of ten copies is weak. Without it, there would be no doubt at all."""
    real, seen = lattice_stiffness, []

    def first_is_weak(*a, **more):
        seen.append(real(*a, **more) if not seen else seen[0] * (0.5 if len(seen) == 1 else 1.0))
        return seen[-1]

    monkeypatch.setattr("metareferee.tracks.tolerance.lattice_stiffness", first_is_weak)
    r = Recipe.load("tolerance-stiffness")
    few = Recipe(**{**r.__dict__, "settings": {**r.settings, "copies": 10, "cells": 1}})
    card, _ = run_track("D", textbook("octet", density=0.05), recipe=few)
    assert card.uncertainty["sampling"] > 0.05
