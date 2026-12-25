"""Vibration and buckling waves against exact answers (Appendix A3 and A4 of the project plan)."""

import numpy as np
import pytest
from numpy.polynomial import Polynomial

from metareferee.core.design import struts_from_list
from metareferee.engines import frames
from metareferee.engines.beams import lattice_stiffness, unit_strains
from metareferee.engines.frames import Frame, assemble, own_frequencies
from metareferee.geometry.library import unit_struts
from metareferee.geometry.struts import relative_density

WALL = 0.01
"""Thickness of a very slender wall of length 1. Its bending stiffness is WALL^3 / 12."""
EI = WALL**3 / 12


def line(parts=8):
    """Straight struts of length 1 in one endless line."""
    return Frame(struts_from_list([[0, 0]], [(0, 0, (1, 0))], WALL / 2), np.eye(2), parts=parts)


def square(wall, **options):
    return Frame(struts_from_list([[0, 0]], [(0, 0, (1, 0)), (0, 0, (0, 1))], wall / 2), np.eye(2), **options)


@pytest.mark.parametrize(
    ("q", "load"),
    [(0.5, 9.869604), (0.25, 2.467401)],
    ids=["half a wave per strut, as with pinned ends", "a quarter wave, as with one free end"],
)
def test_a_straight_strut_buckles_at_the_textbook_load(q, load):
    f = line(parts=16)
    assert f.buckling(-np.ones(16) * EI, [q, 0]) == pytest.approx(load, rel=1e-5)


def test_a_small_sideways_force_bends_a_clamped_strut():
    f = Frame(struts_from_list([[0, 0], [0.5, 0]], [(0, 1, (0, 0))], WALL / 2), 2 * np.eye(2), parts=1)
    k = f._matrix(f.k, np.zeros(2)).real[3:, 3:]  # the first joint cannot move or turn
    assert np.linalg.solve(k, [0, 1, 0])[1] * EI == pytest.approx(1 / 3, rel=1e-5)


def test_a_square_grid_sways_before_it_folds():
    f = square(WALL, parts=8)
    squeezed = np.where(np.abs(f.along[:, 0]) > 0.5, -EI, 0.0)
    assert f.buckling(squeezed, [0.002, 0]) == pytest.approx(5.687832, rel=1e-3)
    assert f.buckling(squeezed, [0.5, 0.5]) == pytest.approx(16.4636, rel=1e-3)
    assert f.buckling(-squeezed, [0.5, 0.5]) > 1e3  # pulling does not make it buckle
    # when every cell moves alike and the grid cannot shear, the joints stay in place: four times the chequerboard value
    # would need straight joints, so the walls bend between fixed joints instead
    assert (
        f.buckling(squeezed, [0, 1]) == pytest.approx(f.buckling(squeezed, [1e-9, 1]), rel=1)
        and f.buckling(squeezed, [0, 0]) > 16
    )


def test_a_chain_of_two_masses_blocks_a_range():
    spring = np.array([[[1.0, -1], [-1, 1]]] * 2)
    k = assemble(spring, np.array([[0, 1], [1, 0]]), np.array([[[0], [0]], [[0], [1]]]), [0.5], 2)
    assert np.allclose(own_frequencies(k, np.diag([1.0, 2.0])), [1, 2**0.5], rtol=1e-9)


def test_a_layered_rod_blocks_two_ranges():
    """Two layers of length 0.5 with stiffness 1 and 0.25. Many short pieces stand in for the smooth rod."""
    n = 300
    h, stiff = 0.5 / n, np.repeat([1.0, 0.25], n)
    k = stiff[:, None, None] / h * np.array([[1, -1], [-1, 1]])
    m = np.ones((2 * n, 1, 1)) * h / 6 * np.array([[2, 1], [1, 2]])
    dof = np.stack([np.arange(2 * n), (np.arange(2 * n) + 1) % (2 * n)], 1)
    shift = np.zeros((2 * n, 2, 1))
    shift[-1, 1] = 1
    found = [
        own_frequencies(assemble(k, dof, shift, [q], 2 * n), assemble(m, dof, shift, [q], 2 * n), 4) for q in (0.5, 0)
    ]
    assert np.allclose(found[0][:2], [1.682137, 2.461919], rtol=1e-5)
    edges = np.sort(np.concatenate(found))
    assert np.abs(edges - 3.821266).min() < 4e-5 and np.abs(edges - 4.601048).min() < 5e-5


@pytest.mark.parametrize(
    ("q", "expected"), [((0.5, 0), (0.575257, 1.562195, 2.227515)), ((0.5, 0.5), (1.000001, 2.266900, 5.899358))]
)
def test_vibration_of_a_square_grid(q, expected):
    wall = 12**0.5 / 50  # length divided by the radius of gyration is 50
    first = np.pi**2 * (wall**2 / 12) ** 0.5
    assert np.allclose(square(wall, parts=10).frequencies(q, 3) / first, expected, rtol=1e-3)


@pytest.mark.parametrize("name", ["octet", "kelvin", "body-centred-edges"])
def test_the_energy_agrees_with_the_stiffness_method(name):
    """Three formulas for the same lattice: this one uses complete beam matrices, the other one end rotations."""
    struts, cell = unit_struts(name, 0.03)
    f, c = Frame(struts, cell, parts=2), lattice_stiffness(struts, cell, beams="slender")
    for i, strain in enumerate(unit_strains(3)):
        assert 2 * f.energy(strain) == pytest.approx(c[i, i], rel=1e-6)


@pytest.mark.parametrize("name", ["simple-cubic", "octet"])
def test_long_waves_travel_at_the_speed_of_sound(name):
    """Vibration and stiffness are calculated separately, but long waves must connect them."""
    struts, cell = unit_struts(name, 0.03)
    c, mass = lattice_stiffness(struts, cell, beams="slender"), relative_density(struts, cell)
    q = 1e-3
    speeds = Frame(struts, cell, parts=2).frequencies([q, 0, 0], 3) / (2 * np.pi * q)
    assert np.allclose(speeds**2 * mass, [c[3, 3], c[3, 3], c[0, 0]], rtol=1e-3)


def test_the_matrices_of_one_strut_are_exact_integrals():
    """The sideways shape of a strut is a sum of four curves of third order. Integrate them exactly."""
    shapes = [Polynomial(c) for c in ([1, 0, -3, 2], [0, 1, -2, 1], [0, 0, 3, -2], [0, 0, -1, 1])]
    for order, matrix in ((0, frames._MASS), (1, frames._PULL), (2, frames._BEND)):
        parts = [p.deriv(order) if order else p for p in shapes]
        exact = [[(a * b).integ()(1.0) for b in parts] for a in parts]
        assert np.allclose(matrix, exact, atol=1e-12)


def test_a_twisting_wave_runs_with_the_speed_of_shear():
    """A straight round bar without end: a wave of length 4 swings with w = 2 pi / 4 * sqrt(G / density)."""
    f = Frame(struts_from_list([[0, 0, 0]], [(0, 0, (1, 0, 0))], 0.01), np.eye(3), density=2.0, parts=40)
    k, m = (f._matrix(x, np.array([0.25, 0, 0])) for x in (f.k, f.m))
    twist = np.arange(3, len(k), 6)  # turning around the axis of the bar
    found = own_frequencies(k[np.ix_(twist, twist)], m[np.ix_(twist, twist)], 1)[0]
    assert found == pytest.approx(np.pi / 2 * np.sqrt(1 / 2.6 / 2.0), rel=2e-4)
