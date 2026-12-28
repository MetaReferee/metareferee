"""Meshes for flat cells: right area, matching sides, good elements and correct free edges."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from metareferee.core.cards_in import Recipe
from metareferee.core.design import Design, Grid, Struts, cube
from metareferee.engines.native.engine import cell_mesh
from metareferee.errors import DesignError, UnsupportedError
from metareferee.geometry.library import random_cell, textbook
from metareferee.geometry.quads import QuadMesh, differences, fitted_mesh, outline, overlap_share, pixel_mesh
from metareferee.geometry.raster import filling


def edge_length(mesh: QuadMesh) -> float:
    (nodes, shift) = mesh.edges()
    a, b = (mesh.nodes[nodes[:, k]] + shift[:, k] * mesh.size for k in (0, 1))
    return float(np.linalg.norm(b - a, axis=1).sum())


def test_a_full_cell_has_no_free_edge():
    m = pixel_mesh(np.ones((3, 4), bool), np.array([3.0, 4.0]))
    assert len(m.nodes) == 12 and len(m.edges()[0]) == 0 and m.solid_share == pytest.approx(1)
    p = pixel_mesh(np.ones((3, 4), bool), np.array([3.0, 4.0]), plates=True)
    assert len(p.nodes) == 15 and p.bottom.sum() == p.top.sum() == 3 and len(p.edges()[0]) == 0


def test_pixel_mesh_of_a_hole(rng):
    a = np.ones((8, 8), bool)
    a[2:5, 3:7] = False
    m = pixel_mesh(a, np.array([8.0, 8.0]), refine=2)
    assert m.solid_share == pytest.approx(a.mean()) and edge_length(m) == pytest.approx(14)
    moved = pixel_mesh(np.roll(a, (5, 4), (0, 1)), np.array([8.0, 8.0]), refine=2)
    assert edge_length(moved) == pytest.approx(14) and moved.pieces() == 1


def test_free_edges_have_the_solid_on_their_left():
    a = np.zeros((6, 6), bool)
    a[1:4, 2:5] = True
    m = pixel_mesh(a, np.array([6.0, 6.0]))
    nodes, shift = m.edges()
    x, y = (m.nodes[nodes[:, k]] + shift[:, k] * m.size for k in (0, 1))
    assert 0.5 * (x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]).sum() == pytest.approx(9)  # counter-clockwise means positive


@pytest.mark.parametrize("name", ["honeycomb", "square", "triangle", "re-entrant"])
@pytest.mark.parametrize("plates", [False, True])
def test_fitted_mesh_follows_the_outline(name, plates):
    d = textbook(name, density=0.25)
    assert isinstance(d.shape, Struts)
    wall = 2 * float(d.shape.radius_mm[0])
    coarse, fine = (fitted_mesh(outline(d), np.diag(d.cell_mm), wall / k, plates=plates) for k in (3, 8))
    assert coarse.corner_quality().min() > 0.25 and fine.corner_quality().min() > 0.25
    assert coarse.solid_share == pytest.approx(fine.solid_share, rel=0.05)
    assert plates or fine.pieces() == 1  # plates may cut off slivers that hang on them
    if name == "square":  # two crossing walls count their joint only once
        assert fine.solid_share == pytest.approx(2 * wall / 10 - (wall / 10) ** 2, rel=0.01)
        assert plates or edge_length(fine) == pytest.approx(4 * (10 - wall), rel=0.03)


def test_mesh_of_a_ring_has_the_exact_area():
    """An outline with a known area: a ring with radii 2 and 4 in a cell of 10 x 10."""
    level = lambda x, y: 1 - np.abs(np.hypot(np.mod(x, 10) - 5, np.mod(y, 10) - 5) - 3)  # noqa: E731
    for size, limit in ((0.5, 0.02), (0.2, 0.004)):
        m = fitted_mesh(level, np.array([10.0, 10.0]), size)
        assert m.areas.sum() == pytest.approx(np.pi * 12, rel=limit)
        assert edge_length(m) == pytest.approx(np.pi * 12, rel=limit)


def test_pixel_designs_keep_their_area_and_shift():
    rng = np.random.default_rng(3)
    from scipy.ndimage import gaussian_filter

    a = gaussian_filter(rng.normal(size=(64, 64)), 5, mode="wrap") > 0
    d = Design("random", Grid(a), cube(8, 2))
    m = fitted_mesh(outline(d), np.diag(d.cell_mm), 8 / 64)
    assert m.solid_share == pytest.approx(a.mean(), abs=0.01) and m.corner_quality().min() > 0.25
    b = Design("moved", Grid(np.roll(a, 16, 0)), cube(8, 2))
    assert fitted_mesh(outline(b), np.diag(b.cell_mm), 8 / 64).solid_share == pytest.approx(m.solid_share, rel=1e-6)


def test_tiles_and_flaws(rng):
    d = textbook("re-entrant", density=0.2)
    m = fitted_mesh(outline(d), np.diag(d.cell_mm), 0.3)
    t = m.tiled(2, 3)
    assert len(t.quads) == 6 * len(m.quads) and t.solid_share == pytest.approx(m.solid_share) and t.pieces() == 1
    assert edge_length(t) == pytest.approx(6 * edge_length(m)) and np.allclose(t.areas.sum(), 6 * m.areas.sum())
    f = t.flawed(0.01, seed=5)
    move = np.linalg.norm(f.nodes - t.nodes, axis=1)
    assert move.max() == pytest.approx(0.01) and f.corner_quality().min() > 0.2
    assert (f.nodes == t.flawed(0.01, seed=5).nodes).all() and (f.nodes != t.flawed(0.01, seed=6).nodes).any()
    p = fitted_mesh(outline(d), np.diag(d.cell_mm), 0.3, plates=True).flawed(0.01, 1)
    assert np.allclose(p.nodes[p.bottom | p.top, 1] % d.cell_mm[1, 1], 0) or p.nodes[p.top, 1].std() < 1e-12


def test_only_flat_designs_can_be_crushed():
    with pytest.raises(UnsupportedError):
        outline(textbook("octet", density=0.1))


@pytest.mark.parametrize("name", ["honeycomb", "square", "triangle", "re-entrant"])
def test_a_coarse_mesh_does_not_fill_the_corners(name):
    """The solid area must be right even with four elements across a thick wall."""
    d = textbook(name, density=0.3, cell_mm=1.0)
    wall = 2 * d.shape.radius_mm.min()
    level, size = outline(d, corner_mm=0.25 * wall), np.diag(d.cell_mm)
    n = 500
    x, y = np.meshgrid(*[(np.arange(n) + 0.5) / n * s for s in size], indexing="ij")
    exact = float((level(x, y) > 0).mean())
    assert fitted_mesh(level, size, wall / 4).solid_share == pytest.approx(exact, rel=0.015)
    assert fitted_mesh(level, size, wall / 6).solid_share == pytest.approx(exact, rel=0.006)


def test_a_block_of_two_by_two_elements_has_no_free_edge():
    """Two nodes are joined by two different edges here: one inside the cell and one across its border."""
    m = pixel_mesh(np.ones((2, 2), bool), np.ones(2))
    assert len(m.nodes) == 4 and len(m.edges()[0]) == 0
    wall = pixel_mesh(np.array([[1, 1], [0, 0]], bool), np.ones(2))
    assert len(wall.edges()[0]) == 4 and edge_length(wall) == pytest.approx(2)


@pytest.mark.parametrize(
    "squares, expected",
    [([(1, 3, 1, 3), (3, 5, 3, 5), (6, 8, 1, 4)], [8, 8, 10]), ([(0, 1, 0, 1), (8, 9, 8, 9)], [4, 4])],
    ids=["inside the cell", "across the border of the cell"],
)
def test_neighbours_of_edges_run_around_each_part(squares, expected):
    """The first two squares touch in one corner. The outline of one must never jump to the other one."""
    a = np.zeros((9, 9), bool)
    for x0, x1, y0, y1 in squares:
        a[x0:x1, y0:y1] = True
    m = pixel_mesh(a, np.array([9.0, 9.0]))
    (nodes, _), beside = m.edges(), m.edge_neighbours()
    assert (beside >= 0).all() and (nodes[beside[:, 1], 0] == nodes[:, 1]).all()
    assert (beside[beside[:, 1], 0] == np.arange(len(nodes))).all()
    lengths, seen = [], set()
    for begin in range(len(nodes)):
        k, count = begin, 0
        while k not in seen:
            seen.add(k)
            k, count = int(beside[k, 1]), count + 1
        lengths += [count] if count else []
    assert sorted(lengths) == expected


@pytest.mark.parametrize("name", ["honeycomb", "triangle"])
def test_the_edge_of_the_mesh_lies_on_the_outline(name):
    d = textbook(name, density=0.25, cell_mm=1.0)
    wall = 2 * d.shape.radius_mm.min()
    level = outline(d, corner_mm=0.25 * wall)
    m = fitted_mesh(level, np.diag(d.cell_mm), wall / 6)
    away = np.abs(level(*m.nodes[np.unique(m.edges()[0])].T)) / wall
    assert np.quantile(away, 0.9) < 0.003 and away.max() < 0.15


@pytest.mark.parametrize("element", [1 / 22, 1 / 10])
@pytest.mark.parametrize("bridge, pieces", [(0.05, 1), (-0.05, 2)])
def test_a_narrow_bridge_between_two_corners(bridge, pieces, element):
    """Two round parts nearly touch in the middle of a square of the grid. The mesh must know whether they do."""
    level = lambda x, y: np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y) + bridge  # noqa: E731
    m = fitted_mesh(level, np.ones(2), element)  # an odd number of squares, so the narrow place lies inside one
    assert m.pieces() == pieces and m.corner_quality().min() > 0.1


def test_a_mesh_with_a_bad_element_is_refused(monkeypatch):
    def quality(self):
        out = np.full((len(self.quads), 4), 0.9)
        out[0, 0] = 0.01
        return out

    monkeypatch.setattr(QuadMesh, "corner_quality", quality)
    with pytest.raises(DesignError, match="bad element"):
        fitted_mesh(outline(textbook("square", density=0.3, cell_mm=1.0)), np.ones(2), 0.05)


@pytest.mark.parametrize("name", ["honeycomb", "triangle"])
def test_rounded_corners_are_as_symmetric_as_the_cell(name):
    """These cells look the same from the left and from the right, and after a shift by half a cell in both directions."""
    d = textbook(name, density=0.2, cell_mm=1.0)
    level, size = outline(d, corner_mm=0.03), np.diag(d.cell_mm)
    x, y = np.random.default_rng(1).random((2, 4000)) * size[:, None]
    assert np.abs(level(x, y) - level(size[0] - x, y)).max() < 2e-3
    assert np.abs(level(x, y) - level(x + size[0] / 2, y + size[1] / 2)).max() < 2e-3


FROZEN = [
    [74, 52, 0.37851269466, 65.6200862439, 38.8910963783],
    [310, 270, 0.443001945079, 295.349427886, 189.734968245],
    [404, 352, 0.488385629047, 383.021652207, 231.841826776],
    [422, 360, 0.279563749087, 586.996005503, 604.197085952],
]


def test_meshes_never_change_by_accident():
    """Number of nodes and elements, area, and two sums over all node positions. The numbers came from this program.

    A changed mesh changes every result a little. A wanted change needs new numbers and an entry in
    project/DECISIONS.md.
    """
    narrow = lambda x, y: np.sin(2 * np.pi * x) * np.sin(2 * np.pi * y) - 0.05  # noqa: E731
    meshes = [fitted_mesh(narrow, np.ones(2), element) for element in (0.1, 1 / 22)]
    meshes.append(fitted_mesh(outline(random_cell(1, 12)), np.ones(2), 0.04))
    d = textbook("honeycomb", density=0.3, cell_mm=1.0)  # a cell with two different edges and rounded joints
    meshes.append(fitted_mesh(outline(d, corner_mm=0.04), np.diag(d.cell_mm), 0.04))
    found = [[len(m.nodes), len(m.quads), m.solid_share, np.abs(m.nodes).sum(), (m.nodes**2).sum()] for m in meshes]
    assert np.allclose(found, FROZEN, rtol=1e-9)


def test_overlapping_walls_are_measured():
    """Walls cannot pass through each other. An engine that misses a contact is caught by this number."""
    square = np.array([[0.0, 0.0], [1, 0], [1, 1], [0, 1]])

    def pair(away: float) -> QuadMesh:
        nodes = np.concatenate([square, square + np.array([away, 0])])
        return QuadMesh(nodes, np.arange(8).reshape(2, 4), np.zeros((2, 4, 2), int), np.array([4.0, 4]))

    assert overlap_share(pair(0.25)) == pytest.approx(0.375, abs=0.02)  # 75% of one square lies on the other one
    assert overlap_share(pair(1.001)) == 0
    wide = QuadMesh(square * [1.9, 0.9] + [0.4, 0.05], np.array([[0, 1, 2, 3]]), np.zeros((1, 4, 2), int), np.ones(2))
    assert overlap_share(wide) == pytest.approx(0.9 / 1.9, abs=0.05)  # it reaches into its own copy to the right


@pytest.mark.parametrize(("depth", "counts"), [(0.1, False), (0.3, False), (0.45, False), (0.8, True), (1.5, True)])
def test_only_overlaps_of_half_an_element_or_more_count(depth, counts):
    """Two blocks of 6 x 6 elements press against each other. A few points in both are no wall that passed through."""
    nodes, n = np.array([[i, j] for i in range(7) for j in range(7)], float), 49
    quads = np.array([[7 * i + j, 7 * i + j + 7, 7 * i + j + 8, 7 * i + j + 1] for i in range(6) for j in range(6)])
    for angle in (0.0, 0.7):
        turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        both = np.concatenate([nodes, nodes + np.array([6 - depth, 0])]) @ turn.T + 5
        mesh = QuadMesh(both, np.concatenate([quads, quads + n]), np.zeros((72, 4, 2), int), np.full(2, 30.0))
        share = overlap_share(mesh)
        assert share == (pytest.approx(6 * depth / 72, rel=0.25) if counts else 0)


@pytest.mark.parametrize("number", [102, 105])
def test_a_mesh_without_contact_has_no_overlap(number):
    mesh = cell_mesh(random_cell(number), {**Recipe.load("crush-cell-2d").settings, "cells": [1, 1]}, 4)[0]
    assert overlap_share(mesh) == 0
    moved = QuadMesh(mesh.nodes + 0.37, mesh.quads, mesh.shift, mesh.size)
    assert overlap_share(moved) == 0  # also when the outline crosses the border at other places


@pytest.mark.parametrize("number", [0, 4, 21, 30])
def test_a_mesh_has_no_cracks_inside(number):
    """Two free edges at the same place are a crack. It would split the solid there, for example at the cell border."""
    m = fitted_mesh(outline(random_cell(number, 48)), np.ones(2), 0.05)
    nodes, shift = m.edges()
    middle = np.round((m.nodes[nodes] + shift * m.size).mean(1) % 1, 7)
    assert len(np.unique(middle, axis=0)) == len(middle)


@pytest.mark.parametrize("number", [24, 33, 36])
def test_both_plates_touch_the_same_length_of_solid(number):
    """The picture repeats upwards, so the lower and the upper plate meet the same pattern."""
    m = fitted_mesh(outline(random_cell(number, 48)), np.ones(2), 0.05, plates=True)
    a, b, touching = m.corners, np.roll(m.corners, -1, 1), []
    for on in (m.bottom, m.top):
        side = on[m.quads] & on[np.roll(m.quads, -1, 1)]
        touching.append(np.linalg.norm(a - b, axis=-1)[side].sum())
    assert touching[0] == pytest.approx(touching[1], abs=1e-9) and touching[0] > 0.1


def test_a_long_picture_is_refined_along_its_short_side(rng):
    """Such a picture has enough pixels along one side only. Both sides must be fine enough for a smooth outline."""
    solid = ndimage.gaussian_filter(rng.random((16, 80)), 1.5, mode="wrap") > 0.5
    size = np.diag([1.0, 5.0])
    fine = Design("fine", Grid(np.kron(solid, np.ones((4, 4), bool))), size)
    x, y = rng.random(500), 5 * rng.random(500)
    level = outline(Design("long", Grid(solid), size))(x, y)
    assert np.allclose(level, outline(fine, smooth=4 * 0.7)(x, y), atol=1e-12)


def test_parts_that_nothing_holds():
    """Between plates, a part may stand alone if it touches a plate. A floating part would fly away."""
    solid = np.zeros((6, 6), bool)
    solid[0:2], solid[3:4, 2:4] = True, True  # a column from plate to plate, and an island
    between, endless = pixel_mesh(solid, np.ones(2), plates=True), pixel_mesh(solid, np.ones(2))
    assert between.pieces() == endless.pieces() == 2 and between.loose() == endless.loose() == 1
    solid[3:4, 0:2] = True  # now the island stands on the lower plate
    assert pixel_mesh(solid, np.ones(2), plates=True).loose() == 0 and pixel_mesh(solid, np.ones(2)).loose() == 1


# ---- does a mesh show the same walls and gaps as the design? ----


def ladder(wall=4, n=96):
    """Walls along the border and one across the middle, which separate two holes."""
    solid = np.zeros((n, n), bool)
    solid[:wall], solid[:, :wall], solid[:, n // 2 : n // 2 + wall] = True, True, True
    return solid


def test_a_mesh_with_the_right_walls_and_gaps_has_no_differences():
    solid = ladder()
    assert differences(pixel_mesh(solid, np.ones(2)), solid) == (0, 0)


def test_a_wall_with_a_gap_is_found():
    solid, broken = ladder(), ladder()
    broken[40:44, 48:52] = False  # the wall in the middle
    assert differences(pixel_mesh(broken, np.ones(2)), solid)[0] > 0
    broken = ladder()
    broken[40:44, 48:52], broken[60:64, :4] = False, False  # each hole now opens towards its own copy as well
    assert differences(pixel_mesh(broken, np.ones(2)), solid)[0] > 0


def test_a_hole_that_opens_towards_its_own_copy_is_found():
    solid = np.ones((96, 96), bool)
    solid[10:90, 10:90] = False
    broken = solid.copy()
    broken[:10, 40:44], broken[90:, 40:44] = False, False
    assert differences(pixel_mesh(broken, np.ones(2)), solid)[0] > 0


def test_a_closed_gap_is_found():
    solid = np.ones((96, 96), bool)
    solid[10:86, 10:40], solid[10:86, 56:86], solid[40:80, 40:56] = False, False, False
    solid[40:80, 44:52] = True
    solid[45:47, 40:56] = False  # two holes that are joined by a narrow gap
    closed = solid.copy()
    closed[:, 40:56] = True
    cut, filled = differences(pixel_mesh(closed, np.ones(2)), solid)
    assert cut == 0 and filled > 0


def test_a_contact_at_a_corner_counts_neither_as_wall_nor_as_gap():
    solid = np.zeros((96, 96), bool)
    solid[:48, :48], solid[48:, 48:] = True, True
    joined, apart = solid.copy(), solid.copy()
    joined[47:49, 47:49] = True
    apart[46:50, 46:50] = False
    assert differences(pixel_mesh(joined, np.ones(2)), solid) == (0, 0)
    assert differences(pixel_mesh(apart, np.ones(2)), solid)[0] == 0


def test_a_mesh_becomes_finer_until_no_wall_is_cut():
    """Two elements across the walls of this honeycomb used to leave gaps, and it collapsed without any resistance."""
    rules = {**Recipe.load("crush-cell-2d-rough").settings, "cells": [1, 1]}
    cell = textbook("honeycomb", density=0.15)
    mesh, facts = cell_mesh(cell, rules, 2)
    level = outline(cell, corner_mm=0.25 * facts["wall_mm"])
    coarse = fitted_mesh(level, mesh.size, facts["wall_mm"] / 2)
    picture = filling(cell, 128) >= 0.5
    assert differences(coarse, picture)[0] > 0 and differences(mesh, picture) == (0, 0)
    assert facts["elements_across_wall"] > 2


def test_a_movement_never_turns_an_element_inside_out():
    """One node wants to jump over its element. It may go only as far as the corners stay healthy."""
    m = pixel_mesh(np.ones((4, 4), bool), np.ones(2))
    small, large = np.zeros_like(m.nodes), np.zeros_like(m.nodes)
    small[5], large[5] = (0.05, 0.02), (0.6, 0.1)  # an element is 0.25 wide
    same, share = m.moved(small)
    assert share == 1 and (same.nodes == m.nodes + small).all()
    assert QuadMesh(m.nodes + large, m.quads, m.shift, m.size).corner_quality().min() < 0
    less, share = m.moved(large)
    assert share in (0.25, 0.125) and less.corner_quality().min() > 0.1
    assert np.allclose(less.nodes, m.nodes + share * large)
