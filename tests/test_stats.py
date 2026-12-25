"""Ranges and rankings: they must hold their promised rates on simulated data."""

from __future__ import annotations

import numpy as np
import pytest

from metareferee.errors import RefereeError
from metareferee.stats.compare import _draws, holm, mean_range, paired_difference, rank_methods, targets_needed


def test_ranges_cover_the_truth_as_often_as_promised():
    rng = np.random.default_rng(1)
    inside = 0
    for k in range(300):
        low, high = mean_range(rng.gamma(2, 0.1, 100), samples=1000, seed=k)
        inside += low <= 0.2 <= high
    assert 0.90 <= inside / 300 <= 0.98


def test_equal_methods_are_usually_tied():
    rng = np.random.default_rng(2)
    wrong = 0
    for k in range(300):
        shared = rng.random(100)
        wrong += not paired_difference(
            shared + rng.normal(0, 0.1, 100), shared + rng.normal(0, 0.1, 100), samples=1000, seed=k
        ).tied
    assert wrong / 300 <= 0.09


def test_pairing_finds_a_small_difference_that_is_hidden_otherwise():
    rng = np.random.default_rng(3)
    hard = rng.random(200)  # some targets are hard for everybody
    a, b = hard, hard + 0.03 + rng.normal(0, 0.05, 200)
    d = paired_difference(a, b)
    assert not d.tied and d.value == pytest.approx(-0.03, abs=0.01) and d.high < 0
    highest_a, lowest_b = mean_range(a)[1], mean_range(b)[0]
    assert highest_a > lowest_b  # the separate ranges overlap


def test_two_hundred_targets_resolve_about_two_percent():
    rng = np.random.default_rng(4)
    d = paired_difference(rng.normal(0, 0.15, 200), np.zeros(200))
    assert (d.high - d.low) / 2 == pytest.approx(0.0208, abs=0.004)
    assert 400 < targets_needed(0.15, 0.02) < 480


def test_holm_worked_example():
    assert holm(np.array([0.01, 0.04, 0.03, 0.005])).tolist() == [True, False, False, True]
    assert not holm(np.array([0.02, 0.03, 0.9])).any()
    assert holm(np.array([0.05])).all() and not holm(np.array([0.052])).any()  # the usual limit is 5%


def test_ranks_show_ties():
    rng = np.random.default_rng(5)
    base = rng.random(150)
    errors = {"good": base, "same": base + rng.normal(0, 0.05, 150), "bad": base + 0.3 + rng.normal(0, 0.05, 150)}
    ranks = {r.method: (r.best_rank, r.worst_rank) for r in rank_methods(errors, samples=2000)}
    assert ranks == {"good": (1, 2), "same": (1, 2), "bad": (3, 3)}
    assert rank_methods({"only": base})[0].worst_rank == 1


def test_different_targets_cannot_be_compared():
    with pytest.raises(RefereeError):
        paired_difference(np.zeros(3), np.zeros(4))
    with pytest.raises(RefereeError):
        mean_range(np.zeros(1))


def test_a_chance_finding_among_many_pairs_is_no_lead():
    """One pair looks different on its own, but not after the correction for the number of pairs."""
    rng = np.random.default_rng(11)
    noise = rng.normal(size=60)
    noise = (noise - noise.mean()) / noise.std()
    base = rng.random(60) * 0.2 + 0.3
    errors = {"first": base, "second": base + 0.1 * (noise + 0.29)}
    errors |= {f"other {k}": base + 0.05 + rng.normal(0, 0.3, 60) for k in range(3)}
    alone = paired_difference(errors["first"], errors["second"])
    assert not alone.tied and 0.005 < alone.p < 0.05
    ranks = {r.method: r for r in rank_methods(errors)}
    assert ranks["second"].best_rank == 1


def test_two_targets_are_enough():
    assert paired_difference(np.array([1.0, 2.0]), np.array([2.0, 4.0])).value == -1.5
    assert mean_range(np.array([1.0, 2.0])) == (1.0, 2.0)
    for wrong in (np.array([1.0]), np.zeros((2, 2))):
        with pytest.raises(RefereeError):
            paired_difference(wrong, wrong)


def test_every_target_is_drawn_equally_often():
    drawn = np.bincount(_draws(5, 20_000, 1).ravel())
    assert len(drawn) == 5 and np.allclose(drawn / drawn.sum(), 0.2, atol=0.01)
