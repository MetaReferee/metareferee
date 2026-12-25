"""Tools for strut lattices: joining nodes, separate pieces, crossings and density."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import body_centred_rows
from hypothesis import given
from hypothesis import strategies as st
from scipy.spatial import cKDTree

from metareferee.core.design import Struts, cube, struts_from_list
from metareferee.errors import DesignError
from metareferee.geometry.library import STRUTS, unit_struts
from metareferee.geometry.struts import (
    _near,
    _reduce,
    clearance,
    crossings,
    degrees,
    normalise,
    radius_for_density,
    relative_density,
    strut_pieces,
)


def test_nodes_repeated_on_opposite_faces_are_joined():
    """The nine-node way to write a body-centred cell becomes the two-node way."""
    corners = [[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    nine = struts_from_list([*corners, [0.5, 0.5, 0.5]], [(8, i, (0, 0, 0)) for i in range(8)], 0.1)
    two = struts_from_list([[0, 0, 0], [0.5, 0.5, 0.5]], body_centred_rows(), 0.1)
    a, b = normalise(nine), normalise(two)
    assert len(a.nodes_fraction) == 2 and len(a.start) == 8
    for x, y in ((a.nodes_fraction, b.nodes_fraction), (a.start, b.start), (a.end, b.end), (a.shift, b.shift)):
        assert np.allclose(x, y)


def test_struts_listed_twice_count_once_and_the_thicker_one_wins():
    s = normalise(struts_from_list([[0, 0, 0]], [(0, 0, (1, 0, 0)), (0, 0, (-1, 0, 0))], [0.1, 0.2]))
    assert len(s.start) == 1 and s.radius_mm[0] == 0.2


def test_struts_without_length_disappear():
    with pytest.raises(DesignError):
        normalise(struts_from_list([[0, 0, 0], [1, 0, 0]], [(0, 1, (-1, 0, 0))], 0.1))


def test_the_four_lattices_that_confuse_other_checkers():
    """The table in the validity section of docs/design.md."""
    nodes = [[0, 0, 0], [0.5, 0.5, 0.5]]
    once = body_centred_rows()
    both = once + [(b, a, tuple(-c for c in k)) for a, b, k in once]
    loose = [*both, (0, 2, (0, 0, 0)), (2, 0, (0, 0, 0))]
    cubic = [(0, 0, (1, 0, 0)), (0, 0, (0, 1, 0)), (0, 0, (0, 0, 1))]
    for rows, more, loose_ends in ((once, [], 0), (both, [], 0), (loose, [[0.2, 0.1, 0.3]], 1), (cubic, None, 0)):
        s = normalise(struts_from_list([[0, 0, 0]] if more is None else nodes + more, rows, 0.05))
        p = strut_pieces(s)
        assert p.count == 1 and p.rank[0] == 3 and p.index[0] == 1
        assert (degrees(s) == 1).sum() == loose_ends


def test_networks_that_pass_through_each_other_are_found():
    """One node joined to its second-next copies: one cell looks connected, but eight networks interlock."""
    rows = [(0, 0, (2, 0, 0)), (0, 0, (0, 2, 0)), (0, 0, (0, 0, 2))]
    p = strut_pieces(struts_from_list([[0, 0, 0]], rows, 0.05))
    assert p.count == 1 and p.rank[0] == 3 and p.index[0] == 8


def test_a_sheet_does_not_run_upwards():
    p = strut_pieces(struts_from_list([[0, 0, 0]], [(0, 0, (1, 0, 0)), (0, 0, (0, 1, 0))], 0.05))
    assert p.rank[0] == 2 and p.endless(0, 0) and p.endless(0, 1) and not p.endless(0, 2)


@given(st.lists(st.lists(st.integers(-6, 6), min_size=3, max_size=3), min_size=1, max_size=6))
def test_whole_number_reduction_keeps_the_volume(rows):
    """The volume of the reduced steps equals the largest common divisor of all 3 x 3 determinants."""
    import itertools

    a = np.array(rows)
    r = _reduce(a, 3)
    assert np.linalg.matrix_rank(a) == len(r)
    if len(r) == 3:
        dets = [round(abs(np.linalg.det(a[list(c)]))) for c in itertools.combinations(range(len(a)), 3)]
        assert round(abs(np.linalg.det(r))) == np.gcd.reduce(dets)


@pytest.mark.parametrize("name", list(STRUTS))
def test_textbook_lattices_are_sound(name):
    s, cell = unit_struts(name, 0.02)
    p = strut_pieces(s)
    assert p.count == 1 and p.rank[0] == s.dim and p.index[0] == 1
    assert degrees(s).min() >= 3 and crossings(s, cell) == 0
    r = radius_for_density(s, cell, 0.07)
    again = Struts(s.nodes_fraction, s.start, s.end, s.shift, np.full(len(s.start), r))
    assert relative_density(again, cell) == pytest.approx(0.07, rel=1e-12)


def test_crossing_struts_are_counted():
    diagonals = struts_from_list(
        [[0.1, 0.1], [0.9, 0.9], [0.1, 0.9], [0.9, 0.1]], [(0, 1, (0, 0)), (2, 3, (0, 0))], 0.01
    )
    assert crossings(diagonals, np.eye(2)) == 1
    apart = struts_from_list(
        [[0.1, 0.1, 0.2], [0.9, 0.9, 0.2], [0.1, 0.9, 0.3], [0.9, 0.1, 0.3]],
        [(0, 1, (0, 0, 0)), (2, 3, (0, 0, 0))],
        0.01,
    )
    assert crossings(apart, cube(1)) == 0


def test_a_strut_may_cross_a_copy_of_another_strut():
    """The first strut leaves the cell and meets the copy of the second one there."""
    s = struts_from_list([[0.8, 0.5], [0.3, 0.5], [0.05, 0.2], [0.05, 0.8]], [(0, 1, (1, 0)), (2, 3, (0, 0))], 0.01)
    assert crossings(s, np.eye(2)) == 1


@pytest.mark.parametrize("seed", range(6))
def test_the_search_for_close_struts_misses_nothing(seed):
    """Random struts in a large, uneven cell, compared with a slow search through dense points on all copies."""
    rng = np.random.default_rng(seed)
    cell = np.diag([10.0, 4.0, 25.0]) + rng.uniform(-1, 1, (3, 3))
    nodes, rows = rng.random((4, 3)), [(0, 1, (0, 0, 0)), (2, 3, tuple(rng.integers(-2, 3, 3))), (1, 1, (0, 1, 0))]
    s = struts_from_list(nodes, rows, [0.1, 0.2, 0.15])
    start, vector, t = nodes[s.start] @ cell, s.vectors_mm(cell), np.linspace(0, 1, 401)
    steps = np.stack(np.meshgrid(*[np.arange(-4, 5)] * 3, indexing="ij"), -1).reshape(-1, 3)
    best = np.inf
    for i in range(3):
        a = start[i] + t[:, None] * vector[i]
        for j in range(i, 3):
            b = start[j] + t[:, None] * vector[j]
            ends = lambda k: (start[k], start[k] + vector[k])  # noqa: E731
            for step in steps:
                move = step @ cell
                joint = any(np.linalg.norm(p - q - move) < 1e-9 for p in ends(i) for q in ends(j))
                if joint or (i == j and not step.any()):
                    continue
                low = np.maximum(a.min(0), (b + move).min(0)) - np.minimum(a.max(0), (b + move).max(0))
                if np.linalg.norm(np.maximum(low, 0)) - s.radius_mm[i] - s.radius_mm[j] < best:
                    near = cKDTree(b + move).query(a)[0].min()
                    best = min(best, float(near) - s.radius_mm[i] - s.radius_mm[j])
    found = clearance(s, cell)
    assert best - 0.02 <= found <= best + 1e-9


def test_a_strut_keeps_its_distance_to_its_own_copies():
    cell = np.diag([10.0, 3.0, 40.0])
    one = struts_from_list([[0, 0, 0]], [(0, 0, (1, 0, 0))], 0.5)
    assert clearance(one, cell) == pytest.approx(2.0) and crossings(one, cell) == 0


def test_short_struts_are_found_over_a_long_distance():
    """The search reaches further than the struts are long."""
    s = struts_from_list([[0.1, 0.1], [0.15, 0.1], [0.1, 0.4], [0.15, 0.4]], [(0, 1, (0, 0)), (2, 3, (0, 0))], 0.001)
    i, j, distance, joined = _near(s, np.eye(2), 0.35, 1e-9)
    k = np.flatnonzero((i != j) & (np.abs(distance - 0.3) < 1e-9))
    assert len(k) == 1 and not joined[k].any()


def test_two_thick_struts_further_apart_can_have_the_smaller_gap():
    """The first look finds two thin struts that lie 0.39 apart. Two thick ones lie 0.5 apart, but their gap is smaller."""
    rows = [(k, k, (1, 0, 0)) for k in range(4)]
    s = struts_from_list([[0, 0, 0], [0, 0.39, 0], [0, 0.1, 0.5], [0, 0.6, 0.5]], rows, [0.01, 0.01, 0.15, 0.15])
    assert clearance(s, cube(1)) == pytest.approx(0.2, abs=1e-9)


@pytest.mark.parametrize("size", [0.01, 1.0, 100.0])
def test_struts_that_miss_each_other_by_a_rounding_error_still_cross(size):
    """The allowed distance grows with the cell, because rounding errors do so as well."""
    for miss, count in ((0.5e-6, 1), (3e-6, 0)):
        s = struts_from_list(
            [[0.1, 0.5, 0.5], [0.9, 0.5, 0.5], [0.5, 0.1, 0.5 + miss], [0.5, 0.9, 0.5 + miss]],
            [(0, 1, (0, 0, 0)), (2, 3, (0, 0, 0))],
            0.01 * size,
        )
        assert crossings(s, cube(size), tolerance=1e-6) == count
