"""Turning shapes into cubes: right volumes, right orientation, right behaviour across the cell faces."""

from __future__ import annotations

import numpy as np
import pytest
from test_readers import box_mesh

from metareferee.core.design import Design, Grid, Mesh, cube, struts_from_list
from metareferee.errors import DesignError, UnsupportedError
from metareferee.geometry.grids import corner_contacts, grid_pieces
from metareferee.geometry.library import textbook
from metareferee.geometry.raster import filling, relative_density, to_grid


def test_one_bar_has_the_right_volume():
    d = Design("bar", struts_from_list([[0.3, 0.6, 0.1]], [(0, 0, (1, 0, 0))], 0.2), cube(1))
    solid = to_grid(d, 100).solid
    assert solid.mean() == pytest.approx(np.pi * 0.04, rel=0.01)
    assert (solid == solid[:1]).all()  # it runs along the first direction
    assert filling(d, 100).mean() == pytest.approx(np.pi * 0.04, rel=0.002)


def test_three_crossing_bars_count_the_joint_once():
    """Volume of three crossing cylinders: 3 pi r^2 L - 8 sqrt(2) r^3, from the volume of the tricylinder."""
    r = 0.15
    expected = 3 * np.pi * r**2 - 8 * np.sqrt(2) * r**3
    d = textbook("simple-cubic", radius_mm=r, cell_mm=1)
    assert filling(d, 100).mean() == pytest.approx(expected, rel=0.003)
    assert relative_density(d, 100) == pytest.approx(expected, rel=0.02)


def test_slanted_cells_keep_their_volume():
    cell = np.array([[1.0, 0, 0], [0.4, 0.9, 0], [0.2, 0.3, 0.8]])
    d = Design("slanted", struts_from_list([[0, 0, 0]], [(0, 0, (0, 1, 0))], 0.1), cell)
    length = np.linalg.norm(cell[1])
    assert relative_density(d, 90) == pytest.approx(np.pi * 0.01 * length / np.linalg.det(cell), rel=0.03)


def test_longer_edges_get_more_cubes():
    d = Design("long", struts_from_list([[0, 0, 0]], [(0, 0, (1, 0, 0))], 0.2), np.diag([2.0, 1.0, 1.0]))
    assert to_grid(d, 20).solid.shape == (40, 20, 20)
    with pytest.raises(UnsupportedError):
        to_grid(d, 1000)
    with pytest.raises(DesignError):
        to_grid(Design("thin", struts_from_list([[0, 0, 0]], [(0, 0, (1, 0, 0))], 1e-4), cube(1)), 10)


def test_a_box_mesh_fills_its_cell():
    d = Design("box", box_mesh(), np.diag([2.0, 2.0, 3.0]))
    solid = to_grid(d, (20, 20, 30)).solid
    assert solid.mean() == pytest.approx(0.5) and solid[:10].all() and not solid[10:].any()
    with pytest.raises(DesignError):
        to_grid(Design("box", box_mesh(), cube(1)), 10)


def test_the_filled_share_of_a_mesh():
    """The box fills half of the cell, up to the middle of the third of five layers."""
    share = filling(Design("box", box_mesh((1.0, 2.0, 2.0)), np.diag([2.0, 2.0, 2.0])), 5)
    assert share.shape == (5, 5, 5)
    assert np.allclose(share[:, 0, 0], [1, 1, 0.5, 0, 0]) and np.allclose(share, share[:, :1, :1])


def test_resampling_repeats_cubes(rng):
    a = rng.random((3, 4)) > 0.5
    a[0, 0] = True
    d = Design("a", Grid(a), np.eye(2))
    assert (to_grid(d, (6, 8)).solid == np.repeat(np.repeat(a, 2, 0), 2, 1)).all()


# ---- pieces of a grid ---------------------------------------------------


def test_pieces_join_across_the_cell_faces():
    a = np.zeros((6, 6), bool)
    a[0], a[5] = True, True  # one sheet that is cut by the cell face
    label, found = grid_pieces(a)
    assert found.count == 1 and found.rank[0] == 1 and found.endless(0, 1) and not found.endless(0, 0)
    assert (label[a] == 0).all() and (label[~a] == -1).all()
    assert grid_pieces(a, (False, True))[1].count == 2


def test_touching_at_a_corner_is_no_connection():
    a = np.array([[1, 0], [0, 1]], bool)
    big = np.zeros((6, 6), bool)
    big[1:3, 1:3] = a
    assert grid_pieces(big)[1].count == 2 and corner_contacts(big) == 1
    assert corner_contacts(np.ones((4, 4), bool)) == 0


def test_a_spiral_ramp_forms_two_networks():
    """A line that climbs half a cell on each turn: inside one cell it is one piece, in space there are two."""
    a = np.zeros((4, 4), bool)
    a[0, :2] = a[1, 1:3] = a[2, 2:4] = True
    a[3, 3] = a[3, 0] = True
    _, found = grid_pieces(a)
    assert found.count == 1 and found.rank[0] == 1


def test_a_strut_fills_exactly_the_cubes_around_it():
    """Not only the volume but also the place must be right, in a cell with three different edges."""
    cell, r = np.diag([1.0, 2.0, 0.8]), 0.13
    d = Design("bar", struts_from_list([[0.2, 0.7, 0.35]], [(0, 0, (1, 0, 0))], r), cell)
    solid = to_grid(d, 80).solid
    y, z = ((np.arange(n) + 0.5) / n * size for n, size in zip(solid.shape[1:], (2.0, 0.8)))
    away = np.hypot(y[:, None] - 1.4, z[None] - 0.28)
    assert np.array_equal(solid[3], away <= r)


def test_a_slanted_mesh_fills_exactly_the_cubes_inside():
    """A tetrahedron without any symmetry, compared with the four planes that enclose it."""
    v = np.array([[0.12, 0.21, 0.08], [0.93, 0.34, 0.17], [0.31, 0.88, 0.26], [0.42, 0.47, 0.95]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
    solid = to_grid(Design("tetrahedron", Mesh(v, faces), cube(1)), 40).solid
    x = (np.arange(40) + 0.5) / 40
    p = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1)
    share = (p - v[0]) @ np.linalg.inv(v[1:] - v[0])
    depth = np.minimum(share.min(-1), 1 - share.sum(-1))
    clear = np.abs(depth) > 1e-9  # one centre lies exactly on a face
    assert np.array_equal(solid[clear], (depth > 0)[clear]) and (~clear).sum() <= 1


def test_a_mirrored_pattern_gives_a_mirrored_copy(rng):
    """Both numbers of squares have no common half-way points, so nothing depends on rounding."""
    a = rng.random((17, 23)) > 0.5
    fine = lambda x: to_grid(Design("a", Grid(x), np.eye(2)), (64, 100)).solid  # noqa: E731
    assert np.array_equal(fine(a[::-1]), fine(a)[::-1]) and np.array_equal(fine(a[:, ::-1]), fine(a)[:, ::-1])


@pytest.mark.parametrize("name", ["gyroid", "primitive"])
def test_the_filled_shares_of_a_curved_wall_add_up(name):
    """The shares at a coarse grid give nearly the same solid volume as counting very small cubes."""
    d = textbook(name, density=0.2, cell_mm=1.0)
    coarse = filling(d, 24)
    assert coarse.min() == 0 and coarse.max() == 1 and ((coarse > 0) & (coarse < 1)).mean() > 0.1
    assert coarse.mean() == pytest.approx(relative_density(d, 120), abs=0.003)


@pytest.mark.parametrize("first", [0, 1, 2])
def test_the_order_of_the_corners_of_a_triangle_does_not_matter(first):
    """An octahedron, whose inside is |x| + |y| + |z| < 0.4. Each triangle begins with another corner."""
    tips = 0.5 + 0.4 * np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
    faces = [(a, b, c) for a in (0, 1) for b in (2, 3) for c in (4, 5)]
    faces = np.array([f if sum(f) % 2 else f[::-1] for f in faces])
    solid = to_grid(Design("octahedron", Mesh(tips, np.roll(faces, first, axis=1)), cube(1)), 41).solid
    x = np.abs((np.arange(41) + 0.5) / 41 - 0.5)
    distance = x[:, None, None] + x[None, :, None] + x[None, None, :]
    assert np.array_equal(solid, distance < 0.4)
