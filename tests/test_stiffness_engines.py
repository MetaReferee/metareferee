"""The two stiffness methods against exact answers and against each other.

The expected numbers come from verification/reference_values.json. They were calculated by a separate script that
uses other formulas, and the exact cases follow from textbook theory.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from test_metrics import rotation

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Grid, Struts, cube
from metareferee.engines.beams import BeamStiffness, lattice_stiffness
from metareferee.engines.blocks import BlockStiffness, _is_cubic, block_stiffness, elastic_matrix, element_matrix
from metareferee.engines.interface import Engine, get_engine
from metareferee.geometry.library import STRUTS, textbook, unit_struts
from metareferee.geometry.raster import to_grid
from metareferee.geometry.struts import radius_for_density, relative_density
from metareferee.metrics.stiffness import turned, upper_limits


@pytest.mark.parametrize("engine", [BeamStiffness(), BlockStiffness()], ids=lambda e: e.name)
def test_every_engine_passes_its_own_reference_cases(engine):
    assert isinstance(engine, Engine)
    cases = engine.self_test()
    assert len(cases) >= 6
    for case in cases:
        assert case.ok, f"{case.name}: {case.value} instead of {case.expected}"


# ---- exact cases --------------------------------------------------------


def test_layered_block():
    """Two layers of equal thickness. Exact averages for layers stacked along direction 3 (G. W. Milton, 2002)."""
    e, nu, soft = 1.0, 0.3, 0.1
    c1, c2 = elastic_matrix(e, nu, 3), elastic_matrix(soft * e, nu, 3)
    mean = lambda f: 0.5 * (f(c1) + f(c2))  # noqa: E731
    c33 = 1 / mean(lambda c: 1 / c[2, 2])
    c13 = c33 * mean(lambda c: c[0, 2] / c[2, 2])
    c11 = mean(lambda c: c[0, 0] - c[0, 2] ** 2 / c[2, 2]) + c33 * mean(lambda c: c[0, 2] / c[2, 2]) ** 2
    assert (c11, c13, c33) == pytest.approx((0.6493506, 0.1048951, 0.2447552), rel=1e-6)
    # the block method knows one solid only, so a layer of ten times softer solid is compared through its limit
    solid = np.zeros((4, 4, 8), bool)
    solid[:, :, :4] = True
    c, _ = block_stiffness(solid, np.eye(3))
    plate = 0.5 * (c1[0, 0] - c1[0, 2] ** 2 / c1[2, 2])  # an empty second layer leaves free plates
    assert (
        c[0, 0] == pytest.approx(plate, rel=1e-7)
        and abs(c[2, 2]) < 1e-9
        and c[5, 5] == pytest.approx(0.5 / 2.6, rel=1e-7)
    )


CUBES = {  # rule and number of cubes per side: C11, C12 and C44, from a separate program (verification/reference_checks.py)
    ("cylinders", 20): (0.09010711, 0.00816346, 0.00517149),
    ("cylinders", 40): (0.07769511, 0.00655273, 0.00375272),
    ("cylinders", 80): (0.07735483, 0.00652998, 0.00366756),
    ("primitive", 20): (0.08737776, 0.05447590, 0.04118930),
    ("primitive", 40): (0.10330096, 0.06218392, 0.04683022),
    ("primitive", 80): (0.09921680, 0.06104920, 0.04592259),
    ("gyroid", 20): (0.09188203, 0.04279876, 0.02811483),
    ("gyroid", 40): (0.09190472, 0.04339321, 0.02732360),
    ("gyroid", 80): (0.09585588, 0.04485223, 0.02814143),
}


@pytest.mark.parametrize(
    ("rule", "n"), [pytest.param(*c, marks=pytest.mark.slow) if c[1] == 80 else c for c in CUBES], ids=str
)
def test_cells_made_of_cubes(rule, n):
    """Appendix A2 of the written specification: every printed digit must be right."""
    x = (np.arange(n) + 0.5) / n
    a, b, c = np.meshgrid(x, x, x, indexing="ij")
    sin, cos = (lambda v: np.sin(2 * np.pi * v)), (lambda v: np.cos(2 * np.pi * v))
    p, q, r = ((v - 0.5) ** 2 for v in (a, b, c))
    solid = {
        "cylinders": (q + r <= 0.0225) | (p + r <= 0.0225) | (p + q <= 0.0225),
        "primitive": np.abs(cos(a) + cos(b) + cos(c)) <= 0.4,
        "gyroid": np.abs(sin(a) * cos(b) + sin(b) * cos(c) + sin(c) * cos(a)) <= 0.3,
    }[rule]
    found, _ = block_stiffness(solid, np.eye(3))
    assert (found[0, 0], found[0, 1], found[3, 3]) == pytest.approx(CUBES[rule, n], abs=1.5e-8)


def test_octet_with_pinned_joints():
    struts, cell = unit_struts("octet", 0.02)
    density = relative_density(struts, cell)
    assert density == pytest.approx(0.0213258, rel=1e-5)
    c = lattice_stiffness(struts, cell, pinned=True)
    assert (c[0, 0], c[0, 1], c[3, 3]) == pytest.approx((density / 6, density / 12, density / 12), rel=1e-6)


@pytest.mark.parametrize("t, expected, limit", [(0.1, 2.242137, 1e-6), (0.01, 2.308708, 1e-6)])
def test_honeycomb_grows_with_the_cube_of_its_thickness(t, expected, limit):
    struts, cell = unit_struts("honeycomb", t / 2)
    s = np.linalg.inv(lattice_stiffness(struts, cell * np.sqrt(3), beams="slender", plane="stress"))
    assert 1 / s[0, 0] / t**3 == pytest.approx(expected, rel=limit)
    assert 1 / s[1, 1] / t**3 == pytest.approx(expected, rel=limit)


@pytest.mark.parametrize(
    "beams, first, second, ratio", [("slender", 0.000228670, 0.00664698, 29.07), ("shear-flexible", None, None, 29.8)]
)
def test_same_nodes_but_29_times_stiffer(beams, first, second, ratio):
    """The example on the front page. Both lattices have the same nodes and the same weight."""
    out = {}
    for name in ("body-centred", "body-centred-edges"):
        struts, cell = unit_struts(name, 1.0)
        r = radius_for_density(struts, cell, 0.05)
        struts = Struts(struts.nodes_fraction, struts.start, struts.end, struts.shift, np.full(len(struts.start), r))
        out[name] = r, 1 / np.linalg.inv(lattice_stiffness(struts, cell, beams=beams))[0, 0]
    assert (out["body-centred"][0], out["body-centred-edges"][0]) == pytest.approx((0.04793, 0.04004), abs=1e-5)
    if first:
        assert (out["body-centred"][1], out["body-centred-edges"][1]) == pytest.approx((first, second), rel=1e-5)
    assert out["body-centred-edges"][1] / out["body-centred"][1] == pytest.approx(ratio, abs=0.1)


# ---- rules that must always hold ----------------------------------------


@given(st.integers(0, 2**32 - 1))
@settings(max_examples=15)
def test_turning_a_lattice_turns_its_stiffness(seed):
    rng = np.random.default_rng(seed)
    struts, cell = unit_struts(rng.choice(["octet", "kelvin", "body-centred-edges"]), 0.05)
    c, r = lattice_stiffness(struts, cell), rotation(rng)
    assert np.allclose(lattice_stiffness(struts, cell @ r.T), turned(c, r), atol=1e-12)


@given(st.integers(0, 2**32 - 1))
@settings(max_examples=15)
def test_the_way_a_lattice_is_written_does_not_change_its_stiffness(seed):
    rng = np.random.default_rng(seed)
    struts, cell = unit_struts("kelvin", 0.04)
    c = lattice_stiffness(struts, cell)
    whole = rng.integers(-1, 2, struts.nodes_fraction.shape)
    moved = Struts(
        struts.nodes_fraction + whole + rng.random(3),
        struts.start,
        struts.end,
        struts.shift + whole[struts.start] - whole[struts.end],
        struts.radius_mm,
    )
    assert np.allclose(lattice_stiffness(moved, cell), c, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("name", [n for n in STRUTS if unit_struts(n, 0.1)[0].dim == 3])
def test_beams_stay_below_the_theoretical_limit(name):
    struts, cell = unit_struts(name, 0.02)
    c = lattice_stiffness(struts, cell)
    bulk = c[:3, :3].sum() / 9
    assert np.linalg.eigvalsh(c).min() > 0
    assert bulk <= upper_limits(relative_density(struts, cell), 1.0, 0.3)[0] * (1 + 1e-9)


@given(st.integers(0, 2**32 - 1))
@settings(max_examples=10)
def test_blocks_do_not_care_where_the_cell_begins(seed):
    rng = np.random.default_rng(seed)
    solid = to_grid(textbook("kelvin", density=0.3), 12).solid
    a, _ = block_stiffness(solid, np.eye(3))
    b, _ = block_stiffness(np.roll(solid, tuple(rng.integers(0, 12, 3)), (0, 1, 2)), np.eye(3))
    assert np.allclose(a, b, atol=1e-8)
    turned_cell, _ = block_stiffness(np.rot90(solid, 1, (0, 1)), np.eye(3))
    r = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    assert np.allclose(turned_cell, turned(a, r), atol=1e-8)


def test_a_cube_resists_no_free_motion():
    k, position, movement = element_matrix(
        np.array([[1.0, 0, 0], [0.2, 0.9, 0], [0.1, 0.3, 1.1]]), elastic_matrix(1, 0.3, 3)
    )
    turn = np.array([[0, -0.3, 0.2], [0.3, 0, -0.5], [-0.2, 0.5, 0]])
    free = np.vstack([np.tile(np.eye(3), 8).reshape(3, -1), (position @ turn.T).reshape(1, -1)])
    assert np.abs(free @ k).max() < 1e-14
    volume = abs(np.linalg.det([[1.0, 0, 0], [0.2, 0.9, 0], [0.1, 0.3, 1.1]]))
    assert np.allclose(movement @ k @ movement.T, volume * elastic_matrix(1, 0.3, 3))
    assert (np.linalg.eigvalsh(k) > 1e-9).sum() == 18


def test_flat_cells_match_their_long_blocks():
    """A 2D cell in plane strain equals a 3D cell that is one cube deep."""
    flat = to_grid(textbook("honeycomb", density=0.4), 16).solid
    cell = np.diag([1.0, flat.shape[1] / flat.shape[0]])
    a, _ = block_stiffness(flat, cell)
    b, _ = block_stiffness(flat[:, :, None], np.diag([cell[0, 0], cell[1, 1], 1 / 16]))
    assert np.allclose(a, b[np.ix_([0, 1, 5], [0, 1, 5])], atol=1e-8)


# ---- the two methods against each other ---------------------------------


def test_both_methods_agree_on_a_slender_lattice():
    """Struts ten times longer than thick. The joints make the block model stiffer, so only 10% is asked for."""
    design = textbook("simple-cubic", radius_mm=0.05, cell_mm=1)
    beams = lattice_stiffness(design.shape, design.cell_mm)
    blocks, _ = block_stiffness(to_grid(design, 80).solid, design.cell_mm)
    assert blocks[0, 0] == pytest.approx(beams[0, 0], rel=0.1)
    assert blocks[0, 0] > beams[0, 0] * 0.99


# ---- running through the common door ------------------------------------


def test_engines_answer_through_the_same_door():
    recipe, material = Recipe.load("stiffness"), Material.load("unit-elastic")
    design = textbook("octet", density=0.1)
    r = get_engine("beam-stiffness").run(design, recipe, material)
    assert r.ok and r.stiffness_MPa.shape == (6, 6) and r.health["asymmetry"] < 1e-9 and 0 < r.seconds < 100
    b = get_engine("block-stiffness").run(design, recipe, material, grid=16)
    assert b.ok and b.settings["grid"] == [16, 16, 16]
    voxels = Design("v", Grid(to_grid(design, 12).solid), cube(10))
    assert get_engine("beam-stiffness").run(voxels, recipe, material).outcome == "unsupported"
    assert get_engine("block-stiffness").run(voxels, recipe, material).settings["grid"] == [12, 12, 12]
    with pytest.raises(Exception, match="no engine"):
        get_engine("magic")


def test_results_there_and_back(tmp_path):
    from metareferee.core.result import RawResult

    recipe, material = Recipe.load("stiffness"), Material.load("unit-elastic")
    r = BeamStiffness().run(textbook("kelvin", density=0.1), recipe, material)
    r.history["strain"] = np.linspace(0, 1, 5)
    r.save(tmp_path / "r.json")
    again = RawResult.load(tmp_path / "r.json")
    assert np.allclose(again.stiffness_MPa, r.stiffness_MPa) and (again.history["strain"] == r.history["strain"]).all()
    assert again.environment["metareferee"] and again.to_dict() == r.to_dict()


def test_the_engines_refuse_what_they_cannot_do():
    stiffness, unit = Recipe.load("stiffness"), Material.load("unit-elastic")
    octet, voxels = textbook("octet", density=0.1), Design("v", to_grid(textbook("gyroid", density=0.3), 12), cube(10))
    for engine in (BeamStiffness(), BlockStiffness()):
        assert "small deformation" in engine.supports(octet, Recipe.load("crush-cell-2d")).reason
        for axis in range(3):
            periodic = tuple(a != axis for a in range(3))
            open_cell = Design("open", octet.shape, octet.cell_mm, periodic=periodic)
            assert "repeats in every direction" in engine.supports(open_cell, stiffness).reason
        assert engine.run(open_cell, stiffness, unit).outcome == "unsupported"
    assert not BeamStiffness().supports(voxels, stiffness).ok and BlockStiffness().supports(voxels, stiffness).ok


def test_the_cube_method_needs_few_rounds():
    """The solver for the cubes is only useful if its clever starting guess works in every direction."""
    for d in (textbook("octet", density=0.2), textbook("honeycomb", density=0.3)):
        r = BlockStiffness().run(d, Recipe.load("stiffness"), Material.load("unit-elastic"), grid=24)
        assert r.outcome == "completed" and 0 < r.seconds < 100 and max(r.health["steps"]) < 70


def test_a_grid_of_thick_walls_sways_as_the_formula_says():
    """Walls of length 1 that bend and shear: G = 6 E I / (1 + phi) with phi = 12 E I / (5/6 G t), in plane stress."""
    t, nu = 0.3, 0.3
    s, cell = unit_struts("square", t / 2)
    bending, shear = t**3 / 12, 1 / (2 * (1 + nu))
    exact = 6 * bending / (1 + 12 * bending / (5 / 6 * shear * t))
    found = lattice_stiffness(s, cell, 1.0, nu, beams="shear-flexible", plane="stress")
    assert found[2, 2] == pytest.approx(exact, rel=1e-9)
    assert lattice_stiffness(s, cell, 1.0, nu, beams="slender", plane="stress")[2, 2] == pytest.approx(6 * bending)


def test_the_short_cut_for_equal_directions_changes_nothing():
    """Two load cases instead of six give the same full matrix. A stretched cell must never use the short cut."""
    share = to_grid(textbook("simple-cubic", density=0.2, cell_mm=1.0), 12).solid
    assert _is_cubic(share, np.eye(3)) and not _is_cubic(share, np.diag([1.0, 1.0, 2.0]))
    full, _ = block_stiffness(share, np.eye(3))
    quick, _ = block_stiffness(share, np.eye(3), cubic=True)
    assert np.allclose(quick, full, atol=1e-7 * np.abs(full).max())


def test_two_separate_nets_add_up():
    """Two copies of a simple cubic lattice that never touch carry the load side by side."""
    rows = [(0, 0, tuple(row)) for row in np.eye(3, dtype=int)]
    one = Struts(np.zeros((1, 3)), np.zeros(3, int), np.zeros(3, int), np.eye(3, dtype=int), np.full(3, 0.05))
    both = Struts(
        np.array([[0.0, 0, 0], [0.5, 0.5, 0.5]]),
        np.repeat([0, 1], 3),
        np.repeat([0, 1], 3),
        np.vstack([np.eye(3, dtype=int)] * 2),
        np.full(6, 0.05),
    )
    a, b = (lattice_stiffness(s, cube(1.0), 1.0, 0.3) for s in (one, both))
    assert len(rows) == 3 and np.allclose(b, 2 * a, rtol=1e-9, atol=1e-12)
