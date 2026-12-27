"""Random cells of the five families, and designs with a new density."""

import numpy as np
import pytest

from metareferee.checks import check_design
from metareferee.checks.printability import thinnest
from metareferee.core.design import Design, Grid, Struts, cube, struts_from_list
from metareferee.core.fingerprint import exact_fingerprint
from metareferee.errors import DesignError, UnsupportedError
from metareferee.geometry.density import at_density
from metareferee.geometry.families import FAMILIES, GROUPS, THINNEST, _noise, _usable, family_cell, symmetrise
from metareferee.geometry.library import textbook
from metareferee.geometry.raster import filling, relative_density


@pytest.mark.parametrize("family", list(FAMILIES))
def test_every_cell_can_be_tested(family):
    codes = set()
    for number in range(6):
        d = family_cell(family, number)
        assert check_design(d).ok and d.shape.solid.shape == (96, 96) and d.load_direction == (0, 1)
        assert 0.15 <= d.shape.solid.mean() <= 0.6
        assert thinnest(d.shape.solid, np.full(2, 1 / 96), (True, True)) >= THINNEST
        assert d.origin["seed"] == number and family in d.origin["method"]
        codes.add(exact_fingerprint(d))
    assert len(codes) == 6
    again = family_cell(family, 3, cell_mm=2.0)
    assert np.array_equal(again.shape.solid, family_cell(family, 3).shape.solid) and again.cell_mm[0, 0] == 2


def test_narrow_necks_are_refused():
    """Two round spots that touch each other. No wall is thin there, but the connection between them is weak."""
    x, y = np.mgrid[:96, :96] + 0.5
    for apart, usable in ((20.4, False), (18.0, True)):  # half the distance between the centres of the spots
        solid = (np.hypot(x - 48, y - 48 + apart) < 20) | (np.hypot(x - 48, y - 48 - apart) < 20)
        solid[38:58, :28], solid[38:58, 68:], solid[:, :6], solid[:, 90:] = True, True, True, True
        assert thinnest(solid, np.full(2, 1 / 96), (True, True)) >= THINNEST
        assert _usable(solid) == usable


def test_an_unknown_family():
    with pytest.raises(UnsupportedError, match="no family"):
        family_cell("unknown", 1)


@pytest.mark.parametrize("group", list(GROUPS))
def test_every_group_is_complete(group):
    """Two operations of a group after each other are again an operation of the group, and pictures have the symmetry."""
    ops = {((a, b), (c, d), (t % 2, u % 2)) for (a, b, c, d), (t, u) in GROUPS[group]}
    assert len(ops) == len(GROUPS[group])
    for p in ops:
        for q in ops:
            m, n = np.array(p[:2]), np.array(q[:2])
            both, shift = m @ n, (m @ np.array(q[2]) + p[2]) % 2
            assert (tuple(both[0]), tuple(both[1]), tuple(shift)) in ops
    f = symmetrise(_noise(12, 3, np.random.default_rng(1)), group)
    assert symmetrise(f, group) == pytest.approx(f, abs=1e-12) and f.std() > 0


def test_symmetric_cells_do_not_depend_on_the_last_digits(monkeypatch):
    """Processors round differently. Then a few matching pixels on the border of a hole were solid and others not."""
    before = [family_cell("symmetric", k).shape.solid for k in range(6)]
    shake = np.random.default_rng(5)
    monkeypatch.setattr(
        "metareferee.geometry.families._noise", lambda *a: _noise(*a) * (1 + 1e-14 * shake.normal(size=(a[0], a[0])))
    )
    assert all(np.array_equal(b, family_cell("symmetric", k).shape.solid) for k, b in enumerate(before))


def test_symmetries_that_everybody_can_see():
    f = _noise(16, 3, np.random.default_rng(2))
    turned, mirrored = symmetrise(f, "p4"), symmetrise(f, "pm")
    assert np.rot90(turned) == pytest.approx(turned) and mirrored[::-1] == pytest.approx(mirrored)
    glided = symmetrise(f, "pg")
    assert np.roll(glided[::-1], 8, axis=1) == pytest.approx(glided) and glided[::-1] != pytest.approx(glided)


@pytest.mark.parametrize("name", ["honeycomb", "triangle", "octet", "gyroid", "holes"])
@pytest.mark.parametrize("density", [0.25, 0.4])
def test_a_design_with_a_new_density(name, density):
    d = textbook(name, density=0.3)
    e = at_density(d, density)
    n = 256 if d.dim == 2 else 96
    assert filling(e, n).mean() == pytest.approx(density, abs=0.004) and e.name == d.name
    assert relative_density(e, n) == pytest.approx(density, abs=0.01)


def test_all_struts_change_by_the_same_factor():
    s = struts_from_list([[0, 0]], [(0, 0, (1, 0)), (0, 0, (0, 1))], 1.0)
    shape = Struts(s.nodes_fraction, s.start, s.end, s.shift, np.array([0.02, 0.04]))
    e = at_density(Design("two", shape, cube(1.0, 2)), 0.3)
    r = e.shape.radius_mm
    assert r[1] / r[0] == pytest.approx(2) and 1 - (1 - 2 * r[0]) * (1 - 2 * r[1]) == pytest.approx(0.3, abs=0.003)


def test_walls_of_a_picture_grow_evenly_across_the_border():
    solid = np.zeros((20, 20), bool)
    solid[:2], solid[-2:], solid[:, 9:11] = True, True, True  # a wall of 4 pixels across the border and one of 2
    e = at_density(Design("cross", Grid(solid), cube(1.0, 2)), 0.5).shape.solid
    n = len(e)
    upright, level = e[n // 2].sum() / n, e[:, n // 4].sum() / n
    assert upright - 0.1 == pytest.approx(level - 0.2, abs=2.1 / n) and e.mean() == pytest.approx(0.5, abs=0.01)
    assert e[0, 0] and e[-1, -1]


def test_a_density_that_does_not_exist():
    d = textbook("honeycomb", density=0.2)
    for wrong in (0.0, 1.0, -1):
        with pytest.raises(DesignError, match="between 0 and 1"):
            at_density(d, wrong)
    with pytest.raises(DesignError, match="completely"):
        at_density(Design("full", Grid(np.ones((4, 4), bool)), cube(1.0, 2)), 0.5)


def test_a_foam_with_a_joint_far_outside_is_drawn_again():
    d = family_cell("voronoi", 5551)
    assert d.origin["tries"] > 1 and _usable(d.shape.solid)
