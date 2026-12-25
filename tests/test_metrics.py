"""Curve errors, energy figures and stiffness figures against answers worked out by hand."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from metareferee.engines.blocks import elastic_matrix
from metareferee.errors import RefereeError
from metareferee.metrics.curves import curve_error, grid, mean_absolute, overlap, resample, shape_error, summarise
from metareferee.metrics.energy import _first_crossing, energy_figures, first_peak
from metareferee.metrics.stiffness import (
    along,
    ball_directions,
    full_tensor,
    matrix_error,
    stiffness_figures,
    turned,
    upper_limits,
)

# ---- curves -------------------------------------------------------------


def test_curve_error_of_a_scaled_curve():
    target = np.sin(np.linspace(0, 3, 101))
    assert curve_error(1.1 * target, target) == pytest.approx(0.1, rel=1e-12)
    error, scale = shape_error(1.1 * target, target)
    assert error == pytest.approx(0, abs=1e-12) and scale == pytest.approx(1 / 1.1)
    assert curve_error(0 * target, target) == 1 and curve_error(target, target) == 0
    assert overlap(2 * abs(target), abs(target)) == pytest.approx(0.5)
    assert mean_absolute(target + 0.5, target) == pytest.approx(0.5)
    with pytest.raises(RefereeError):
        curve_error(target, 0 * target)


@given(st.integers(0, 2**32 - 1), st.floats(0.01, 100))
def test_curve_errors_do_not_depend_on_the_unit(seed, unit):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=(2, 101))
    assert curve_error(unit * a, unit * b) == pytest.approx(curve_error(a, b), rel=1e-9)
    best, scale = shape_error(a, b)
    assert best <= curve_error(a, b) + 1e-12
    for factor in (0.9 * scale, 1.1 * scale):
        assert best <= curve_error(factor * a, b) + 1e-12


def test_resampling_refuses_to_guess_missing_parts():
    x = np.array([0, 0.1, 0.2])
    assert resample(x, 10 * x, grid(0.2, 5)) == pytest.approx([0, 0.5, 1, 1.5, 2])
    with pytest.raises(RefereeError, match="covers strains"):
        resample(x, x, grid(0.3))
    with pytest.raises(RefereeError):
        resample(x[::-1], x, grid(0.1))


def test_silence_does_not_improve_a_score():
    s = summarise([0.05, 0.2, None, 3.0, float("nan")])
    assert s.capped == pytest.approx((0.05 + 0.2 + 3) / 5) and s.failed == 2 and s.targets == 5
    assert s.median == 1.0 and s.share_below_10_percent == pytest.approx(0.2)


# ---- energy -------------------------------------------------------------


def test_energy_figures_of_the_reference_curve():
    """Appendix A5 of the brief: rise to 1 at 5% strain, level until 50%, then a slope of 10."""
    x = np.array([0, 0.05, 0.5, 0.6])
    f = energy_figures(x, np.array([0, 1, 1, 2.0]))
    assert f.plateau_MPa == pytest.approx(1.0, abs=1e-12)
    assert f.plateau_end == pytest.approx(0.53, abs=1e-12)
    assert f.energy_MPa == pytest.approx(0.5095, abs=1e-12)
    assert f.efficiency == pytest.approx(0.7395, abs=5e-5)
    assert f.energy_to_50_MPa == pytest.approx(0.475, abs=1e-12)
    assert f.second_end == pytest.approx(0.5, abs=1e-9) and f.second_average_MPa == pytest.approx(0.95, abs=1e-9)
    assert f.flatness == pytest.approx(0, abs=1e-9) and f.first_peak_MPa is None and not f.flags


def test_curves_without_a_plateau_are_flagged_and_not_forced():
    x = np.linspace(0, 0.6, 200)
    rising = energy_figures(x, x**3)
    assert any("no real plateau" in t for t in rising.flags)
    short = energy_figures(x[:60], np.ones(60))
    assert short.plateau_MPa is None and any("before the end" in t for t in short.flags)
    level = energy_figures(x, np.minimum(1, 20 * x))
    assert level.plateau_end is None and level.second_end is None and len(level.flags) == 2


def test_holes_that_close_early_are_flagged():
    x = np.array([0, 0.02, 0.22, 0.6])
    f = energy_figures(x, np.array([0, 1, 1, 30.0]))
    assert f.second_end == pytest.approx(0.22, abs=1e-3)
    assert any("second plateau end" in t for t in f.flags)


def test_a_high_first_peak_lowers_the_efficiency():
    """The efficiency divides by the highest stress so far, which is the first peak here and not the end of the level."""
    x = np.array([0, 0.02, 0.06, 0.5, 0.6])
    f = energy_figures(x, np.array([0, 3.0, 1, 1, 2]))
    assert f.first_peak_MPa == 3 and f.plateau_end == pytest.approx(0.53)
    energy = 0.03 + 0.08 + 0.44 + 0.03 * 1.15
    assert f.energy_MPa == pytest.approx(energy) and f.efficiency == pytest.approx(energy / (3 * 0.53))


@pytest.mark.parametrize(
    "x, y, after, level, answer",
    [
        ([0, 0.1, 0.4, 0.5, 0.6], [0, 1, 1, 2, 4], 0.2, 3, 0.55),  # two points further on
        ([0, 0.1, 0.3, 0.5], [0, 1, 1, 2], 0.2, 1.5, 0.4),  # the line begins behind the start of the search
        ([0, 0.1, 0.6], [0, 1, 2], 0.35, 1.75, 0.475),  # the search starts in the middle of the line
        ([0, 0.1, 0.6], [0, 1, 2], 0.35, 1.2, 0.35),  # the level is already reached there
        ([0, 0.1, 0.6], [0, 1, 2], 0.35, 2.1, None),
    ],
)
def test_where_a_curve_reaches_a_level(x, y, after, level, answer):
    found = _first_crossing(np.array(x), np.array(y, float), level, after)
    assert found == (None if answer is None else pytest.approx(answer, abs=1e-12))


def test_first_peak_needs_a_real_drop():
    x = np.arange(6) / 10
    assert first_peak(x, np.array([0, 2, 1.99, 2.5, 1.0, 3])) == (0.3, 2.5)
    assert first_peak(x, np.array([0, 1, 2, 3, 4, 5.0])) is None


def test_a_drop_after_the_holes_have_closed_is_no_first_peak():
    """A rubber sheet once got a "first peak" at 47% strain, 15 times as high as the stress at which its walls buckle."""
    x = np.array([0, 0.02, 0.45, 0.50, 0.51, 0.6])
    late = energy_figures(x, np.array([0, 1, 1, 6, 5, 9.0]))
    assert late.plateau_end == pytest.approx(0.453)
    assert late.first_peak_MPa is None and late.first_peak_strain is None and late.peak_ratio is None
    early = energy_figures(np.insert(x, 2, 0.03), np.array([0, 1, 0.9, 1, 6, 5, 9.0]))
    assert early.first_peak_MPa == 1 and early.peak_ratio == pytest.approx(1 / early.plateau_MPa)


@given(st.integers(0, 2**32 - 1), st.floats(0.01, 100))
def test_energy_figures_scale_with_the_stress(seed, unit):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 0.6, 61)
    y = np.minimum(1, 25 * x) + 0.1 * rng.random(61) + np.maximum(0, 12 * (x - 0.45))
    y[0] = 0
    a, b = energy_figures(x, y), energy_figures(x, unit * y)
    assert b.plateau_MPa == pytest.approx(unit * a.plateau_MPa) and b.energy_MPa == pytest.approx(unit * a.energy_MPa)
    assert b.plateau_end == pytest.approx(a.plateau_end) and b.efficiency == pytest.approx(a.efficiency)


# ---- stiffness ----------------------------------------------------------


def rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    return q * np.sign(np.linalg.det(q))


def random_stiffness(rng):
    a = rng.normal(size=(6, 6))
    return a @ a.T + 3 * np.eye(6)


def test_upper_limits_at_ten_percent():
    assert upper_limits(0.1, 1.0, 0.3) == pytest.approx((0.03384095, 0.02115385, 0.05251850), rel=1e-6)
    assert upper_limits(1.0, 2.0, 0.25) == pytest.approx((2 / 1.5, 0.8, 2.0))
    assert upper_limits(0.0, 1.0, 0.3)[2] == 0


def test_equal_directions():
    f = stiffness_figures(elastic_matrix(2.0, 0.3, 3), density=1.0, youngs=2.0, poisson=0.3)
    assert f.youngs_MPa == pytest.approx((2, 2, 2)) and f.lowest_MPa == pytest.approx(f.highest_MPa)
    assert f.shear_MPa == pytest.approx((2 / 2.6,) * 3) and f.poisson["12"] == pytest.approx(0.3)
    assert f.average_youngs_MPa == pytest.approx(2) and f.anisotropy == pytest.approx(0, abs=1e-12)
    assert f.average_bulk_MPa == pytest.approx(2 / 1.2) and f.limit_share == pytest.approx(1)
    flat = stiffness_figures(elastic_matrix(1.0, 0.3, 2))
    assert flat.youngs_MPa == pytest.approx((1 / 0.91,) * 2) and flat.anisotropy == pytest.approx(0, abs=1e-12)
    assert flat.average_youngs_MPa == pytest.approx(1 / 0.91)


@given(st.integers(0, 2**32 - 1))
def test_turning_the_material(seed):
    rng = np.random.default_rng(seed)
    c, r = random_stiffness(rng), rotation(rng)
    d = turned(c, r)
    n = rng.normal(size=3)
    assert along(d, r @ n) == pytest.approx(along(c, n), rel=1e-9)
    assert np.allclose(turned(d, r.T), c)
    a, b = stiffness_figures(c), stiffness_figures(d)
    assert b.anisotropy == pytest.approx(a.anisotropy, rel=1e-8) and b.average_youngs_MPa == pytest.approx(
        a.average_youngs_MPa
    )
    e = random_stiffness(rng)
    assert matrix_error(turned(e, r), d) == pytest.approx(matrix_error(e, c), rel=1e-9)


def test_energy_of_the_tensor_and_the_matrix_agree(rng):
    """Half of strain times stress must not depend on the notation, which fixes the factor 2 in the shear terms."""
    c = random_stiffness(rng)
    e = rng.normal(size=(3, 3))
    e = 0.5 * (e + e.T)
    v = np.array([e[0, 0], e[1, 1], e[2, 2], 2 * e[1, 2], 2 * e[0, 2], 2 * e[0, 1]])
    assert np.einsum("ij,ijkl,kl", e, full_tensor(c), e) == pytest.approx(v @ c @ v)
    assert matrix_error(1.1 * c, c) == pytest.approx(0.1) and matrix_error(0 * c, c) == 1


def test_turning_a_plane_material(rng):
    """The stiffness along a turned direction is the old stiffness along the direction turned back."""
    a = rng.normal(size=(3, 3))
    c, angle = a @ a.T + 3 * np.eye(3), 0.7
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    for direction in ([1, 0], [0, 1], [0.6, -0.8]):
        assert along(turned(c, turn), direction) == pytest.approx(along(c, turn.T @ direction), rel=1e-12)
    figures = stiffness_figures(np.diag([4.0, 2.0, 0.5]))
    assert figures.youngs_MPa == (4.0, 2.0) and figures.shear_MPa == (0.5,)


def test_directions_are_spread_evenly():
    n = ball_directions(2000)
    assert np.allclose(np.linalg.norm(n, axis=1), 1) and np.allclose(n.T @ n / len(n), np.eye(3) / 3, atol=1e-3)
    probe = np.random.default_rng(0).normal(size=(500, 3))
    probe /= np.linalg.norm(probe, axis=1)[:, None]
    assert np.degrees(np.arccos(np.abs(probe @ n.T).max(1))).max() < 4


@pytest.mark.parametrize("stiff", [[1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
def test_the_stiffest_direction_is_found_exactly(stiff):
    """A material with fibres along an edge or a diagonal of the cell is stiffest exactly there."""
    n = np.array(stiff) / np.linalg.norm(stiff)
    v = np.array([*(n**2), n[1] * n[2], n[0] * n[2], n[0] * n[1]])
    la, g = 0.3 / (1.3 * 0.4), 1 / 2.6
    c = np.diag([2 * g] * 3 + [g] * 3) + 50 * np.outer(v, v)
    c[:3, :3] += la
    assert stiffness_figures(c).highest_MPa == pytest.approx(along(c, n), rel=1e-12)


def test_curves_with_missing_numbers_are_refused():
    x = np.linspace(0, 0.5, 50)
    for bad in (np.nan, np.inf):
        y = np.ones(50)
        y[20] = bad
        with pytest.raises(RefereeError):
            energy_figures(x, y)


def test_the_softest_direction_of_a_cubic_material():
    """1/E = s11 - 2 (s11 - s12 - s44/2) (a^2 b^2 + b^2 c^2 + a^2 c^2) for the direction (a, b, c)."""
    c = np.diag([0.3] * 3) + 0.1
    c = np.block([[c, np.zeros((3, 3))], [np.zeros((3, 3)), 0.05 * np.eye(3)]])
    s = np.linalg.inv(c)
    edge, diagonal = 1 / s[0, 0], 1 / (s[0, 0] - 2 / 3 * (s[0, 0] - s[0, 1] - s[3, 3] / 2))
    figures = stiffness_figures(c)
    assert diagonal < 0.5 * edge
    assert figures.lowest_MPa == pytest.approx(diagonal, rel=1e-12)
    assert figures.highest_MPa == pytest.approx(edge, rel=1e-12)


def test_a_curve_may_end_exactly_where_the_plateau_window_ends():
    x = np.linspace(0, 0.4, 41)
    assert energy_figures(x, np.minimum(1, 50 * x)).plateau_MPa == pytest.approx(1.0)


def test_turning_a_plane_material_does_not_change_its_figures(rng):
    """The average, lowest and highest stiffness belong to the material and not to the directions of the paper."""
    c = np.array([[4.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 0.5]])
    angle = 0.7
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    a, b = stiffness_figures(c), stiffness_figures(turned(c, turn))
    names = ("average_youngs_MPa", "average_bulk_MPa", "average_shear_MPa", "anisotropy")
    for name in names:
        assert getattr(b, name) == pytest.approx(getattr(a, name), rel=1e-9)
    # the search looks at 721 directions, which are not the same ones after the turn
    assert b.lowest_MPa == pytest.approx(a.lowest_MPa, rel=1e-4)
    assert b.highest_MPa == pytest.approx(a.highest_MPa, rel=1e-4)


def test_the_energy_up_to_half_needs_a_curve_that_reaches_half():
    for end, there in ((0.5, True), (0.499, False), (0.52, True)):
        x = np.linspace(0, end, 251)
        energy = energy_figures(x, np.minimum(x / 0.02, 1.0)).energy_to_50_MPa
        assert (energy is not None) == there
        if there:
            assert energy == pytest.approx(0.49, rel=1e-3)  # a triangle up to 2% and a flat part
