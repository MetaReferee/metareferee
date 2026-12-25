"""Smooth outlines through the middles of the edges of a pixel picture."""

import numpy as np
import pytest

from metareferee.core.design import Design, Grid
from metareferee.errors import UnsupportedError
from metareferee.geometry.curves import curved_outline, smooth_outlines, staircases
from metareferee.geometry.library import random_cell, textbook
from metareferee.geometry.quads import fitted_mesh


def cell(solid):
    return Design("picture", Grid(np.asarray(solid, bool)), np.eye(2))


def disc(n, middle, radius):
    x, y = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5, indexing="ij")
    return np.hypot(x - middle[0], y - middle[1]) <= radius


def area(p):
    return 0.5 * float((p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum())


def test_staircases_have_the_solid_on_their_left():
    solid = np.ones((8, 8), bool)
    solid[3:5, 2:6] = False
    outer, hole = sorted(staircases(solid), key=lambda p: -abs(area(p.astype(float))))
    assert (len(outer), area(outer.astype(float))) == (4, 64)
    assert (len(hole), area(hole.astype(float))) == (4, -8)


def test_pixels_that_only_touch_at_a_corner_stay_separate():
    solid = np.zeros((6, 6), bool)
    solid[1:3, 1:3] = solid[3:5, 3:5] = True
    assert [len(p) for p in staircases(solid)] == [4, 4]
    assert len(staircases(~solid)) == 2  # and two holes that touch at a corner are one hole


def test_every_random_picture_is_followed_completely(rng):
    for _ in range(20):
        solid = rng.random((9, 7)) < 0.6
        assert sum(area(p.astype(float)) for p in staircases(solid)) == pytest.approx(solid.sum())


def test_a_straight_wall_keeps_its_exact_place():
    solid = np.zeros((16, 12), bool)
    solid[5:9] = True
    level = curved_outline(cell(solid))
    x = np.linspace(0, 1, 41)
    expected = 2 - np.abs(16 * x - 7)  # distance to the nearest edge in pixels
    assert level(x, np.full(41, 0.3))[8:28] == pytest.approx(expected[8:28], abs=1e-9)
    _, free = smooth_outlines(solid)
    assert len(free) == 2


def test_a_wall_along_the_side_has_no_edge_there():
    solid = np.zeros((16, 16), bool)
    solid[:3] = solid[-3:] = True
    level = curved_outline(cell(solid))
    assert level(np.array([0.0, 1.0, 0.999, 0.001]), np.full(4, 0.5)) == pytest.approx([3, 3, 3, 3], abs=0.02)


@pytest.mark.parametrize("inside", [True, False])
def test_a_disc_gets_a_smooth_edge(inside):
    picture = disc(48, (24.0, 24.0), 15.3)
    solid = picture if inside else ~picture
    curve = smooth_outlines(solid)[1][0]
    radius = np.hypot(*(curve - 24).T)
    assert np.abs(radius - np.sqrt(picture.sum() / np.pi)).max() < 0.45  # in pixels; the steps reach 0.7
    turns = np.diff(np.unwrap(np.arctan2(*np.diff(curve, axis=0).T[::-1])))
    assert np.abs(turns).max() < 0.2  # no corner is left
    level = curved_outline(cell(solid))
    assert (level(np.array([0.5]), np.array([0.5])) > 0) == inside
    mesh = fitted_mesh(level, np.ones(2), 0.02)
    assert mesh.solid_share == pytest.approx(solid.mean(), abs=0.004)


def test_the_picture_and_its_mirror_image_have_mirrored_curves(rng):
    solid = random_cell(3).shape.solid
    x, y = rng.random((2, 300))
    one, other = curved_outline(cell(solid)), curved_outline(cell(solid[::-1]))
    assert one(x, y) == pytest.approx(other(1 - x, y), abs=0.05)


def test_the_curves_repeat_sideways_and_end_at_the_plates():
    solid = np.zeros((20, 20), bool)
    solid[:4, :] = True
    solid[:, 8:12] = True
    level = curved_outline(cell(solid))
    y = np.linspace(0, 1, 50)
    assert level(np.zeros(50), y) == pytest.approx(level(np.ones(50), y))
    assert level(np.full(3, 0.1), np.array([0.0, 0.5, 1.0])).min() > 0
    assert level(np.array([0.5]), np.array([0.0]))[0] < 0


def test_a_full_cell_is_solid_everywhere():
    assert (curved_outline(cell(np.ones((8, 8))))(np.zeros(3), np.zeros(3)) > 0).all()


def test_struts_have_no_pixels():
    with pytest.raises(UnsupportedError):
        curved_outline(textbook("square", density=0.2))
