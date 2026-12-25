"""First buckling of plane cells: against beam theory, and in both ways of using it in the crushing test."""

import inspect
import pathlib
from fractions import Fraction

import numpy as np
import pytest
from scipy.spatial import cKDTree

from metareferee.core.cards_in import Material, Recipe
from metareferee.engines.frames import Frame
from metareferee.engines.modes import _waves, buckling, first_pattern
from metareferee.engines.native.engine import cell_mesh, slow_start, upright
from metareferee.geometry.library import random_cell, textbook, unit_struts
from metareferee.geometry.quads import pixel_mesh

PLASTIC = Material.load("house-plastic-1")
E, NU = PLASTIC.small_strain
RULES = {**Recipe.load("crush-cell-2d").settings, "corner_radius": 0.0, "flaw": {"share_of_wall": 0, "seed": 0}}


def theory(name: str, wall: float, waves) -> float:
    """Stress at first buckling for walls of unit depth, from exact beam theory. The smallest value of all waves counts."""
    struts, cell = unit_struts(name, wall / 2)
    f = Frame(struts, cell, E / (1 - NU**2), NU, parts=8)
    squeezed = np.where(np.abs(f.along[:, 1]) > 0.5, -1.0, 0.0)  # a square grid under a stress of 1
    return min(f.buckling(squeezed, np.array(q)) for q in waves)


def test_a_block_of_cells_buckles_earlier_than_one_cell():
    """In a block of 2 x 2 cells of a square grid, neighbouring columns can sway in opposite ways. A single cell cannot.

    Beam theory gives pi^2 E I / L^2 for the block and four times as much for the single cell. The mesh has solid joints,
    which make the walls a little shorter and therefore stronger.
    """
    wall = 0.04
    design = textbook("square", radius_mm=wall / 2, cell_mm=1.0)
    rules = {**RULES, "elements_along_cell": 10}
    one, four = (
        buckling(cell_mesh(design, {**rules, "cells": [n, n]}, 4)[0], PLASTIC.lame_MPa, PLASTIC.shear_MPa)
        for n in (1, 2)
    )
    exact = theory("square", wall, [(0.5, 0), (0, 0.5), (0.5, 0.5)])
    assert exact == pytest.approx(np.pi**2 * E / (1 - NU**2) * wall**3 / 12, rel=1e-4)
    assert exact < four.stress < 1.05 * exact
    assert one.stress == pytest.approx(4 * four.stress, rel=0.03)
    assert four.strain == pytest.approx(four.stress / (E / (1 - NU**2) * wall), rel=0.05)


def test_every_wave_is_tried_exactly_once():
    """A wave and its opposite are the same pattern. Four numbers of cells in each direction give 10 patterns, not 16."""
    assert [len(_waves([n])) for n in (1, 2, 3, 4, 8)] == [1, 4, 5, 10, 34]
    assert len(_waves([1, 2, 4, 8])) == 34 and len(_waves([4, 3])) == 14
    tried = inspect.signature(first_pattern).parameters["repeats"].default
    words = ", ".join(map(str, tried[:-1])) + f" or {tried[-1]} cells"
    text = (pathlib.Path(__file__).parents[1] / "docs/design.md").read_text(encoding="utf-8")
    assert f"that repeat after {words}" in text  # the design document tells the truth about the program
    found = set(_waves([4]))
    for i in range(4):
        for j in range(4):
            q = (Fraction(i, 4), Fraction(j, 4))
            opposite = (Fraction(-i % 4, 4), Fraction(-j % 4, 4))
            assert len({q, opposite} & found) == 1


@pytest.mark.parametrize("name", ["square", "honeycomb", "random", "holes"])
def test_waves_in_one_cell_find_the_same_as_a_block_of_cells(name):
    """A block of 4 x 4 cells holds all patterns that repeat after one, two or four cells, and no others.

    The sheet with holes is made of rubber, which hardly changes its volume. This needs special care in both methods.
    """
    material = Material.load("house-rubber-1") if name == "holes" else PLASTIC
    density = 0.45 if name == "holes" else 0.2
    design = upright(random_cell(2, 16) if name == "random" else textbook(name, density=density, cell_mm=1.0))
    rules = {**RULES, "elements_along_cell": 10}
    one, four, sixteen = (cell_mesh(design, {**rules, "cells": [n, n]}, 3)[0] for n in (1, 2, 4))
    for n, block in ((2, four), (4, sixteen)):
        found = first_pattern(one, material.lame_MPa, material.shear_MPa, block=(n, n), repeats=(8,))
        direct = buckling(block, material.lame_MPa, material.shear_MPa)
        assert found.block_stress == pytest.approx(direct.stress, rel=1e-3)
        assert found.stress <= found.block_stress


def test_a_long_wave_agrees_with_beam_theory():
    """In an endless square grid, whole columns lean to and fro in a long wave. The longer it is, the less it needs."""
    wall = 0.04
    mesh, _ = cell_mesh(textbook("square", radius_mm=wall / 2, cell_mm=1.0), {**RULES, "cells": [1, 1]}, 4)
    for n in (4, 8):
        found = first_pattern(mesh, PLASTIC.lame_MPa, PLASTIC.shear_MPa, repeats=(n,))
        exact = theory("square", wall, [(0, 1 / n)])
        assert found.cells == (1, n)
        assert exact < found.stress < 1.05 * exact
        assert found.strain == pytest.approx(found.stress / (E / (1 - NU**2) * wall), rel=0.05)


def test_columns_that_do_not_touch_each_other():
    """Nothing holds the columns together, so they can slide past each other. Each one then buckles alone."""
    solid = np.zeros((30, 30), bool)
    solid[12:18] = True
    size = np.ones(2)
    found = first_pattern(pixel_mesh(solid, size), PLASTIC.lame_MPa, PLASTIC.shear_MPa, repeats=(1, 2, 4))
    column = pixel_mesh(np.tile(solid, (1, 4)), size * [1, 4])
    alone = buckling(column, PLASTIC.lame_MPa, PLASTIC.shear_MPa)
    assert found.cells == (1, 4)
    assert found.stress == pytest.approx(alone.stress, rel=1e-3)


def test_a_honeycomb_needs_no_longer_pattern():
    mesh, _ = cell_mesh(upright(textbook("honeycomb", density=0.15, cell_mm=1.0)), {**RULES, "cells": [1, 1]}, 4)
    found = first_pattern(mesh, PLASTIC.lame_MPa, PLASTIC.shear_MPa)
    assert found.cells == (1, 1) and found.stress == pytest.approx(found.block_stress)


def test_a_column_between_two_plates():
    """The plates clamp both ends, so Euler's theory gives four times the load of a column with hinges.

    A short column also gives way by shearing, which lowers its load a little (Engesser's formula). The column bends in
    the shape 1 - cos(2 pi y / L), and the plates do not move sideways.
    """
    pixels, thick = 80, 4
    solid = np.zeros((40, pixels), bool)
    solid[18 : 18 + thick] = True
    wall, size = thick / pixels, np.array([0.5, 1.0])
    mesh = pixel_mesh(solid, size, plates=True)
    b = buckling(mesh, PLASTIC.lame_MPa, PLASTIC.shear_MPa)
    euler = 4 * np.pi**2 * E / (1 - NU**2) * wall**2 / 12
    exact = euler / (1 + 1.2 * euler / PLASTIC.shear_MPa)
    assert b.stress * size[0] / wall == pytest.approx(exact, rel=0.03)  # stress in the column, not in the whole cell
    middle = np.isclose(mesh.nodes[:, 0], (18 + thick / 2) / pixels)
    y, sideways = mesh.nodes[middle, 1], b.shape[middle, 0]
    assert np.abs(np.abs(sideways) - (1 - np.cos(2 * np.pi * y)) / 2).max() < 0.02
    assert not b.shape[mesh.bottom | mesh.top].any()


def test_the_flaw_between_plates_follows_the_first_pattern():
    """Many short walls between plates. The smooth random wave alone would hardly contain their pattern."""
    solid = np.ones((60, 60), bool)
    for i in range(4):
        for j in range(4):
            solid[15 * i + 2 : 15 * i + 13, 15 * j + 2 : 15 * j + 13] = False
    mesh = pixel_mesh(solid, np.array([4.0, 4.0]), plates=True)
    shapes = [buckling(mesh, PLASTIC.lame_MPa, PLASTIC.shear_MPa, seed=s).shape for s in (1, 2)]
    a, b = (s / np.linalg.norm(s) for s in shapes)
    assert abs((a * b).sum()) > 0.99  # the same pattern for every random wave


def test_thinner_walls_buckle_earlier_and_swing_more_slowly():
    """Buckling strain and stress of the walls fall with the square of the thickness, the period grows with 1 / thickness."""
    found = []
    for wall in (0.04, 0.02):
        mesh, _ = cell_mesh(textbook("square", radius_mm=wall / 2, cell_mm=1.0), {**RULES, "cells": [1, 1]}, 4)
        found.append(buckling(mesh, PLASTIC.lame_MPa, PLASTIC.shear_MPa))
    thick, thin = found
    assert thick.strain / thin.strain == pytest.approx(4, rel=0.08)
    assert thick.stress / thin.stress == pytest.approx(8, rel=0.08)
    assert thin.period / thick.period == pytest.approx(2, rel=0.08)


@pytest.mark.parametrize("cells", [1, 2])
@pytest.mark.parametrize("name", ["triangle", "re-entrant", "honeycomb"])
def test_the_flaw_has_the_same_shape_in_every_mesh(name, cells):
    """Several patterns can need the same stress. The mixture and its sign must not depend on the mesh or on chance."""
    rules = {**Recipe.load("crush-cell-2d").settings, "cells": [cells, cells], "elements_along_cell": 10}
    design, found = upright(textbook(name, density=0.25, cell_mm=1.0)), []
    for across in (4, 6):
        mesh, _ = cell_mesh(design, {**rules, "flaw": {"share_of_wall": 0, "seed": 0}}, across)
        found.append((mesh.nodes, buckling(mesh, PLASTIC.lame_MPa, PLASTIC.shear_MPa, seed=20260101).shape))
    (a, coarse), (b, fine) = found
    assert np.linalg.norm(coarse, axis=1).max() == pytest.approx(1)
    distance, near = cKDTree(b).query(a)
    same = distance < 0.3 * np.median(distance)
    assert same.sum() > 50
    difference = np.linalg.norm(coarse[same] - fine[near[same]]) / np.linalg.norm(coarse[same])
    assert difference < 0.1


def test_the_flaw_grows_in_the_first_pattern():
    """The walls of a square cell bend in a cosine wave, all others in another shape. This follows from beam theory."""
    wall = 0.03
    design = textbook("square", radius_mm=wall / 2, cell_mm=1.0)
    rules = {**RULES, "elements_along_cell": 10, "cells": [2, 2]}
    mesh, _ = cell_mesh(design, rules, 4)
    shape = buckling(mesh, PLASTIC.lame_MPa, PLASTIC.shear_MPa).shape
    upright_walls = np.abs((mesh.nodes[:, 0] + 0.25) % 0.5 - 0.25) < 1e-6
    x, y = mesh.nodes[upright_walls].T
    sideways = shape[upright_walls, 0]
    row = np.abs(x - x[0]) < 0.1
    wave = np.stack([np.cos(np.pi * y[row]), np.sin(np.pi * y[row]), np.ones(row.sum())], 1)
    fit, *_ = np.linalg.lstsq(wave, sideways[row], rcond=None)
    assert np.linalg.norm(wave @ fit - sideways[row]) < 0.05 * np.linalg.norm(sideways[row])


def test_the_size_of_the_cell_does_not_matter():
    a, b = (
        buckling(pixel_mesh(random_cell(0, 16).shape.solid, np.full(2, s)), PLASTIC.lame_MPa, PLASTIC.shear_MPa)
        for s in (1.0, 20.0)
    )
    assert a.strain == pytest.approx(b.strain, rel=1e-6) and a.period == pytest.approx(b.period, rel=1e-6)


def test_only_thin_walls_get_a_slow_start():
    """The time until the buckling strain is reached must last for the wanted number of free swings."""
    rules = {**Recipe.load("crush-cell-2d").settings, "cells": [1, 1], "swings_before_buckling": 5}
    thick, thin = (textbook("re-entrant", density=d, cell_mm=1.0) for d in (0.4, 0.1))
    _, facts = cell_mesh(upright(thick), rules, 4, PLASTIC)
    assert slow_start(facts, rules) is None
    _, facts = cell_mesh(upright(thin), rules, 4, PLASTIC)
    until, speed = slow_start(facts, rules)
    assert until == pytest.approx(1.5 * facts["buckling_strain"])
    assert facts["buckling_strain"] / speed == pytest.approx(5 * facts["buckling_period"])
    assert slow_start(facts, {**rules, "swings_before_buckling": 0}) is None
    slow = facts | {"buckling_period": 1e6}  # two parts that only hang together by a narrow neck
    until, speed = slow_start(slow, {**rules, "longest_slow_start": 10})
    assert facts["buckling_strain"] / speed == pytest.approx(10 * 1.875 * rules["strain"] / rules["speed"])
