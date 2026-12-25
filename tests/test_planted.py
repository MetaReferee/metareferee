"""Tests for errors that nobody noticed at first.

`tools/plant_errors.py` changes one small thing in the code and looks whether a test fails. Each test below closes a gap
that was found in this way.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from metareferee.checks.printability import check_printability, overhang
from metareferee.checks.report import FAIL, WARN
from metareferee.checks.validity import check_validity
from metareferee.core.cards_in import Material, Printer, Recipe
from metareferee.core.design import Design, Grid, Mesh, Struts, Surface, cube, struts_from_list
from metareferee.core.encoding import pack_array, unpack_array
from metareferee.core.fingerprint import exact_fingerprint
from metareferee.defects import flawed_outline
from metareferee.engines import beams
from metareferee.engines.modes import _Squeezed
from metareferee.engines.native.engine import cell_mesh, wall_thickness
from metareferee.errors import DesignError, FileError, RefereeError
from metareferee.geometry.grids import corner_contacts
from metareferee.geometry.library import textbook
from metareferee.geometry.quads import fitted_mesh, outline
from metareferee.geometry.struts import TOLERANCE, normalise, radius_for_density
from metareferee.metrics.energy import energy_figures
from metareferee.metrics.testdata import read_test
from metareferee.readers.meshes import read_mesh
from metareferee.readers.strut_graphs import read_strut_npz, save_strut_npz
from metareferee.readers.surfaces import surface_design
from metareferee.stats.compare import targets_needed
from metareferee.tracks import stiffness, tolerance

PLASTIC = Material.load("house-plastic-1")


# ------------------------------------------------------------------------------------------------------------- checks
@pytest.mark.parametrize("needed, verdict", [(0.55, WARN), (0.65, FAIL)])
def test_a_wall_may_be_one_pixel_thicker_than_measured(needed, verdict):
    """The wall is 5 pixels of 0.1 mm thick. With one more pixel it would have 0.6 mm."""
    solid = np.zeros((40, 40), bool)
    solid[:5] = solid[:, :20] = True
    printer = dataclasses.replace(Printer.load("none"), smallest_wall_mm=needed)
    report = check_printability(Design("wall", Grid(solid), np.eye(2) * 4.0), printer)
    found = next(f for f in report.findings if f.check == "thinnest wall")
    assert found.value == pytest.approx(0.5) and found.verdict == verdict


def test_a_new_layer_above_a_narrow_gap_is_not_held_by_the_layer_below_the_gap():
    solid = np.zeros((12, 12, 20), bool)
    solid[..., 10] = True  # a plate, one empty layer, and a small block above it
    solid[4:8, 4:8, 12:] = True
    share, _, islands = overhang(solid, 1.0, 2, 45.0)
    assert islands == 2 and share == pytest.approx((144 + 16) / solid.sum())


def test_two_separate_pieces_are_counted():
    parts = np.zeros((20, 20), bool)
    parts[:4], parts[10:14] = True, True
    report = check_validity(Design("two bars", Grid(parts), np.eye(2)))
    assert next(f for f in report.findings if f.check == "connected").value == 2


def test_two_squares_that_touch_at_one_corner():
    flat = np.zeros((9, 9), bool)
    flat[1:4, 1:4] = flat[4:7, 4:7] = True
    assert corner_contacts(flat) == corner_contacts(flat[::-1]) == 1
    flat = np.zeros((9, 9), bool)
    flat[4, 3] = flat[3, 4] = True  # two single squares
    assert corner_contacts(flat) == corner_contacts(flat[::-1]) == 1
    blocks = np.zeros((9, 9, 9), bool)
    blocks[1:4, 1:4, 2:7] = blocks[4:7, 4:7, 2:7] = True  # two bars that share one edge of five cubes
    assert corner_contacts(blocks) == 5


# ------------------------------------------------------------------------------------------- designs and their notation
def test_a_strut_that_starts_at_a_copy_of_a_node_keeps_its_direction():
    for first, copy in ((0.0, 1.0), (0.0, 1 - 1e-8), (-0.5 * TOLERANCE, 1 - 1.2 * TOLERANCE)):
        nodes = [[first, 0.0], [copy, 0.0], [0.5, 0.4]]
        written = struts_from_list(nodes, [(1, 2, (0, 0)), (2, 0, (0, 1)), (0, 2, (0, 0))], 0.05)
        found = normalise(written).vectors_mm(np.eye(2))
        for v in ([-0.5, 0.4], [-0.5, 0.6], [0.5, 0.4]):
            assert min(np.abs(found - v).sum(1).min(), np.abs(found + v).sum(1).min()) < 3 * TOLERANCE
        assert len(found) == 3


@pytest.mark.parametrize("density", [0.0, 1.0, 1.5, -0.2])
def test_a_density_must_lie_between_nothing_and_solid(density):
    s = textbook("octet", density=0.1).shape
    with pytest.raises(DesignError):
        radius_for_density(s, cube(1), density)


def test_minus_zero_is_zero():
    def lattice(x: float) -> Design:
        nodes = np.array([[x, 0.0, 0.0], [0.5, 0.5, 0.5]])
        rows = [(1, 0, (a, b, c)) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
        return Design("body-centred", struts_from_list(nodes, rows, 0.5), cube(10) + x, load_direction=(x, 0.0, 1.0))

    assert exact_fingerprint(lattice(-0.0)) == exact_fingerprint(lattice(0.0))


@pytest.mark.parametrize("wall", [0.0, -1.0, float("nan"), float("inf")])
def test_a_wall_needs_a_real_thickness(wall):
    with pytest.raises(DesignError):
        Surface("cos(x)", wall)


def test_standard_values_that_the_guides_promise():
    assert np.array_equal(surface_design("cos(x) + cos(y) + cos(z)", density=0.2).cell_mm, cube(10.0))
    printer = Printer("mine", "resin", True, "", 0.1, 0.1, 0.1, 45.0, True)
    assert printer.build_direction == (0.0, 0.0, 1.0)


@pytest.mark.parametrize("shape", ["23", [2.5, 2], [-2, -3], {"a": 1}])
def test_a_stored_array_needs_a_list_of_whole_numbers(shape):
    good = pack_array(np.ones((2, 3)))
    with pytest.raises(FileError, match="whole numbers"):
        unpack_array(good | {"shape": shape})


# ------------------------------------------------------------------------------------------------------------ readers
def test_a_slanted_strut_cell_there_and_back(tmp_path):
    cell = np.array([[4.0, 0.0, 0.0], [1.0, 5.0, 0.0], [0.7, -1.2, 6.0]])
    rows = [(0, 0, (1, 0, 0)), (0, 0, (0, 1, 0)), (0, 0, (0, 0, 1)), (0, 0, (1, 1, 0))]
    save_strut_npz(Design("slanted", struts_from_list([[0.0, 0.0, 0.0]], rows, 0.2), cell), tmp_path / "a.npz")
    back = read_strut_npz(tmp_path / "a.npz", radius_mm=0.2)
    assert np.allclose(back.cell_mm @ back.cell_mm.T, cell @ cell.T)  # the same lengths and angles, maybe turned


def _text_stl(corners: list) -> str:
    lines = ["solid test"]
    for k in range(0, len(corners), 3):
        lines += ["facet normal 0 0 0", "outer loop"]
        lines += ["vertex " + " ".join(map(str, c)) for c in corners[k : k + 3]] + ["endloop", "endfacet"]
    return "\n".join([*lines, "endsolid test"])


def test_a_text_file_with_six_triangles(tmp_path):
    ring, tips = [(1, 0, 0), (-1, 1, 0), (-1, -1, 0)], [(0, 0, 1), (0, 0, -1)]
    corners = []
    for k in range(3):
        a, b = ring[k], ring[(k + 1) % 3]
        corners += [a, b, tips[0], b, a, tips[1]]
    path = tmp_path / "double_pyramid.stl"
    path.write_text(_text_stl(corners))
    mesh = read_mesh(path)
    shape = mesh.shape
    assert isinstance(shape, Mesh) and len(shape.triangles) == 6 and len(shape.vertices_mm) == 5
    path.write_text(_text_stl(corners[:16]))
    with pytest.raises(FileError, match="multiple of three"):
        read_mesh(path)


def test_a_very_small_sample_is_allowed(tmp_path):
    path = tmp_path / "small.csv"
    path.write_text("displacement_mm,force_N\n0,0\n0.1,1\n0.2,2\n")
    strain, stress = read_test(path, height_mm=0.8, area_mm2=0.5)[:2]
    assert strain[-1] == pytest.approx(0.25) and stress[-1] == pytest.approx(4.0)
    for size in ({"height_mm": 0.0, "area_mm2": 1.0}, {"height_mm": 1.0, "area_mm2": -1.0}, {"height_mm": 1.0}):
        with pytest.raises(RefereeError, match="height and area"):
            read_test(path, **size)


# ------------------------------------------------------------------------------------------------ measures and statistics
def test_a_curve_that_starts_late_begins_at_zero():
    """The missing first piece is a straight line from zero strain and zero stress."""
    x = np.linspace(0.2, 0.4, 21)
    late, whole = energy_figures(x, 3 * x), energy_figures(np.linspace(0, 0.4, 41), 3 * np.linspace(0, 0.4, 41))
    for name, value in dataclasses.asdict(whole).items():
        if isinstance(value, float):
            assert getattr(late, name) == pytest.approx(value, rel=1e-6), name


def test_a_single_step_back_is_refused():
    with pytest.raises(RefereeError, match="never fall"):
        energy_figures(np.array([0.0, 0.1, 0.09, 0.3]), np.ones(4))


@pytest.mark.parametrize("spread, difference", [(0.0, 0.1), (0.1, 0.0), (-1.0, 0.1), (0.1, -1.0)])
def test_the_number_of_targets_needs_a_spread_and_a_difference(spread, difference):
    with pytest.raises(RefereeError):
        targets_needed(spread, difference)


# ------------------------------------------------------------------------------------------------- flaws of the outline
def test_the_outline_moves_smoothly_over_the_stated_distance():
    """At the distance `length_mm`, the shifts of two places have a correlation of exp(-1/2)."""
    size, long = np.array([10.0, 10.0]), 1.0
    rng = np.random.default_rng(3)
    x, y = rng.uniform(0, 10, (2, 400))
    products, squares = [], []
    for seed in range(40):
        moved = flawed_outline(lambda a, b: np.asarray(b, float), size, 0.1, long, seed)
        here, there = moved(x, y) - y, moved(x + long, y) - y
        products.append((here * there).mean())
        squares.append((here**2).mean())
    assert np.sqrt(np.mean(squares)) == pytest.approx(0.1, rel=0.05)
    assert np.mean(products) / np.mean(squares) == pytest.approx(np.exp(-0.5), abs=0.05)


# ------------------------------------------------------------------------------------------------------------- engines
def test_the_thinnest_strut_sets_the_size_of_the_elements():
    s = textbook("square", density=0.2).shape
    assert isinstance(s, Struts)
    uneven = dataclasses.replace(s, radius_mm=s.radius_mm * np.where(np.arange(len(s.start)) == 0, 0.5, 1.0))
    design = Design("uneven", uneven, textbook("square", density=0.2).cell_mm)
    assert wall_thickness(design) == pytest.approx(float(s.radius_mm.min()))


def test_very_thin_walls_do_not_make_endlessly_many_elements():
    rules = dict(Recipe.load("crush-cell-2d").settings) | {"cells": [1, 1]}
    rules.pop("elements_along_cell", None)
    design = textbook("square", density=0.1)  # the walls are 5% of the cell thick
    free, limited = (cell_mesh(design, rules | {"smallest_element": e}, 8)[0] for e in (0.004, 0.02))
    side = [
        np.median(np.linalg.norm(np.diff(m.nodes[m.quads[:, :2]], axis=1), axis=2)) / m.size[0] for m in (free, limited)
    ]
    assert side[0] == pytest.approx(0.05 / 8, rel=0.3) and side[1] == pytest.approx(0.02, rel=0.4)


def test_the_stress_of_a_solid_block_for_the_first_strain():
    """With free sides, a wide sheet that keeps its thickness has the stiffness E / (1 - nu^2)."""
    young, nu = PLASTIC.small_strain
    lame, shear = PLASTIC.lame_MPa, PLASTIC.shear_MPa
    design = Design("block", Grid(np.ones((64, 64), bool)), np.eye(2) * 10.0)
    mesh = fitted_mesh(outline(design), np.array([10.0, 10.0]), 2.5)
    free, held = (_Squeezed(mesh, lame, shear, sides, 0.95).stress for sides in (True, False))
    assert free == pytest.approx(young / (1 - nu**2), rel=1e-6)
    assert held == pytest.approx(lame + 2 * shear, rel=1e-6)


def test_the_nodes_on_a_plate_stay_on_the_plate():
    """A wall ends just above the lower plate, so the outline passes close to the nodes that lie on it."""
    size = np.array([10.0, 10.0])

    def roof(x: np.ndarray, y: np.ndarray) -> np.ndarray:  # solid above a line that rises slowly from the plate
        return np.minimum(y + 0.05 - 0.1 * np.abs(x - 5.0), 4.0 - np.abs(x - 5.0))

    mesh = fitted_mesh(roof, size, 0.8, plates=True)
    assert mesh.bottom.sum() > 1 and np.allclose(mesh.nodes[mesh.bottom][:, 1], 0)
    assert mesh.top.any() and np.allclose(mesh.nodes[mesh.top][:, 1], 10)


def test_an_uneven_stiffness_matrix_is_reported(monkeypatch):
    c = np.diag([2.0, 2.0, 2.0, 1.0, 1.0, 1.0])
    c[0, 1], c[1, 0] = 0.5, 0.3
    monkeypatch.setattr(beams, "lattice_stiffness", lambda *a, **k: c)
    design = textbook("octet", density=0.05)
    result = beams.BeamStiffness().run(design, Recipe.load("stiffness"), Material.load("unit-elastic"))
    assert result.health["asymmetry"] == pytest.approx(0.1)


# -------------------------------------------------------------------------------------------------------------- tracks
def test_two_grids_already_give_a_difference(monkeypatch):
    """The second grid is compared with the first one, and a single grid has only the expected error."""
    recipe, material = Recipe.load("stiffness"), Material.load("unit-elastic")
    design = textbook("square", density=0.5)
    raw, doubt = stiffness._run_grids(design, recipe, material, quick=True)
    assert len(raw) == 1 and doubt["numerical"] == doubt["expected_error"] < 0.5
    rules = json.loads(json.dumps(recipe.settings)) | {}
    rules["grid"]["finest_above"] = 1.0
    raw, doubt = stiffness._run_grids(design, dataclasses.replace(recipe, settings=rules), material, quick=False)
    assert len(raw) == 2 and 0 < doubt["mesh_difference"] < 0.5


def test_the_range_of_the_weak_tenth_is_drawn_again_and_again():
    recipe = Recipe.load("tolerance-stiffness")
    values = np.random.default_rng(1).uniform(0.5, 1.0, 60)
    card, _ = tolerance.run_tolerance(textbook("square", density=0.05), recipe, quick=True)
    tolerance._judge(card, 1.0, values, recipe)
    draws = np.random.default_rng(recipe.settings["seed"]).integers(0, 60, (2000, 60))
    low, high = np.quantile([np.quantile(values[d], 0.1) for d in draws], [0.025, 0.975])
    assert card.uncertainty["sampling"] == pytest.approx((high - low) / 2, rel=1e-9)
