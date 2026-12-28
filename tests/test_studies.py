"""The programs of some studies, tested with made-up data whose answer is known."""

import argparse
import importlib.util
import json
import pathlib

import numpy as np
from scipy.stats import kendalltau

HOME = pathlib.Path(__file__).parents[1]


def program(folder):
    spec = importlib.util.spec_from_file_location(folder, HOME / "studies" / folder / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pairs_and_the_best_tenth():
    run, rng = program("stiffness_and_crushing"), np.random.default_rng(0)
    a, noise = rng.normal(size=300), rng.normal(size=300)
    assert run.pairs(a, 3 * a + 1) == 1 and run.pairs(a, -a) == 0 and run.pairs(a, np.zeros(300)) == 0.5
    assert np.isclose(run.pairs(a, a + noise), (1 + kendalltau(a, a + noise).statistic) / 2)
    assert run.best_tenth(a, a) == 1 and run.best_tenth(a, -a) == 0


def test_weight_does_not_count_inside_the_groups():
    """Energy depends on the weight and on luck. Then the weight is a perfect guide overall and none inside a group."""
    run, rng = program("stiffness_and_crushing"), np.random.default_rng(0)
    weight = np.repeat(np.arange(20.0), 250) + rng.uniform(0, 1e-3, 5000)
    real, guess = np.floor(weight) * 10 + rng.normal(size=5000), np.floor(weight) + rng.normal(0, 1e-3, 5000)
    inside, overall = run.compare(guess, real, weight, 20, 50), run.pairs(guess, real)
    assert abs(inside["pairs"] - 0.5) < 0.01 and overall > 0.97
    assert inside["pairs_low"] < inside["pairs"] < inside["pairs_high"]
    assert 0.05 < inside["best_tenth"] < 0.15


def test_the_best_of_some_draws():
    """The exact average of the best draw equals the average over many real draws, and over all draws by hand."""
    run, rng = program("best_of_many"), np.random.default_rng(0)
    e = np.sort(rng.uniform(size=(3, 40)), axis=1)
    assert np.allclose(run.best_of(e, 1), e.mean(1)) and np.allclose(run.best_of(e, 40), e[:, 0])
    assert np.allclose(run.best_of(np.array([[1.0, 2.0, 3.0]]), 2), (1 + 1 + 2) / 3)  # pairs 12, 13 and 23
    drawn = np.array([e[:, rng.choice(40, 5, replace=False)].min(1) for _ in range(20000)])
    assert np.allclose(run.best_of(e, 5), drawn.mean(0), atol=0.003)


def test_errors_between_curves():
    run, y = program("best_of_many"), np.linspace(1, 2, 41)
    assert np.allclose(run.errors(np.array([y]), np.array([1.1 * y, y, 0.7 * y])), [[0, 0.1, 0.3]], atol=1e-6)


def test_winners_against_ordinary_cells():
    run, rng = program("fragile_winners"), np.random.default_rng(0)
    kind = np.array(["winner"] * 40 + ["ordinary"] * 40)
    change = np.concatenate([rng.normal(-0.10, 0.02, 40), rng.normal(-0.02, 0.02, 40)])
    found = run.typical(change, kind)
    assert -0.10 < found["difference"] < -0.06 and found["low"] < found["difference"] < found["high"] < 0
    same = run.typical(rng.normal(size=80), kind)
    assert same["low"] < 0 < same["high"]


def test_the_energy_of_a_test_that_ends_early():
    run = program("fragile_winners")
    whole = {"stress_MPa": [2.0] * 81, "strain_reached": 0.4}
    assert np.isclose(run.energy_of(whole), 0.8)
    assert np.isclose(run.energy_of({"stress_MPa": [2.0] * 60, "strain_reached": 0.295}), 0.8)
    assert np.isnan(run.energy_of({"stress_MPa": [2.0] * 20, "strain_reached": 0.1}))


def test_where_ever_smaller_bricks_would_end():
    """The error of made-up bricks falls with the square of their size, so the estimate must hit the true curve."""
    run, strain = program("random_struts"), np.linspace(0, 0.5, 101)
    true = {number: number * (strain + strain**2) for number in (1, 2, 3)}

    def row(which, number, bricks, end=101):
        stress = true[number] * (1 + 2 / bricks**2)
        return {"set": which, "family": "cubic", "number": number, "method": f"{bricks} bricks", "strain_reached": 0.5,
                "stress_MPa": stress[:end].tolist()}  # fmt: skip

    # the second lattice stops early with small bricks, and the third one has none
    rows = [row("A", 1, 5), row("A", 1, 8), row("A", 2, 5), row("A", 2, 8, 61), row("A", 3, 5), row("B", 3, 8)]
    found = run.fine_curves(rows, "A", "estimate")
    assert {key[2]: len(y) for key, y in found.items()} == {1: 101, 2: 61, 3: 101}
    assert all(np.allclose(y, true[key[2]][: len(y)]) for key, y in found.items())
    plain = run.fine_curves(rows, "A", "bricks")
    assert np.allclose(plain["A", "cubic", 1], 1.08 * true[1]) and not run.fine_curves(rows, "B", "bricks")


def test_how_fast_the_error_of_bricks_falls(tmp_path, capsys):
    """The error of made-up bricks falls with the power 1.5 of their size."""
    run, strain = program("random_struts"), np.linspace(0, 0.5, 101)
    true = strain + strain**2
    rows = [
        {"set": "A", "family": "cubic", "number": 7, "method": f"{n:g} bricks", "strain_reached": 0.5,
         "stress_MPa": (true * (1 + 2 / n**1.5)).tolist()}
        for n in (4, 5, 6.4, 8, 10)
    ]  # fmt: skip
    lines = tmp_path / "lines.txt"
    lines.write_text("".join(f"RESULT {json.dumps(r)}\n" for r in rows), encoding="utf-8")
    run.order(argparse.Namespace(lines=str(lines)))
    assert "middle power of 1 lattices: 1.50, used: 1.50" in capsys.readouterr().out
    assert np.allclose(run.fine_curves(rows, "A", "estimate", 1.5)["A", "cubic", 7], true)
