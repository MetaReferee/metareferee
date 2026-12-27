"""The evaluation of real tests, tried with made-up curves whose answer is known."""

import csv
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

FOLDER = pathlib.Path(__file__).parents[1] / "studies/printed_lattices"
spec = importlib.util.spec_from_file_location("evaluate", FOLDER / "evaluate.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def ideal(x: np.ndarray) -> np.ndarray:
    """A steep start, a peak of 20 MPa at 2% strain, a drop to 12 MPa, and later a slow rise."""
    return np.interp(x, [0, 0.02, 0.06, 0.2, 0.4], [0, 20, 12, 12, 20])


def pressed(shift: float, points: int = 1501, noise: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """The same curve behind a soft start: at first, the plates only touch the highest places of the sample."""
    x = np.linspace(0, 0.35, points)
    soft = np.interp(x - shift, [-shift, 0.002], [0, 2.0])
    y = np.where(x - shift < 0.002, soft, ideal(np.maximum(x - shift, 0)))
    return x, y + noise * np.random.default_rng(1).normal(size=points)


@pytest.mark.parametrize("shift", [0.0, 0.004, 0.013])
def test_a_soft_start_is_shifted_away(shift):
    x, y = pressed(shift)
    assert x - module.settled(x, y) == pytest.approx(np.full(len(x), shift), abs=3e-5)
    x, y = pressed(shift, noise=0.05)
    assert (x - module.settled(x, y))[0] == pytest.approx(shift, abs=5e-4)


def test_a_steep_end_is_not_taken_for_the_start():
    """A dense lattice without a peak becomes stiff again when its holes are closed."""
    x = np.linspace(0, 0.35, 701)
    y = np.interp(x, [0, 0.02, 0.25, 0.35], [0, 20, 40, 400])
    assert module.settled(x, y)[0] == pytest.approx(0, abs=1e-6)


def test_the_average_of_three_samples():
    x = np.linspace(0, 0.35, 701)
    middle, scatter = module.average([(x, f * ideal(x)) for f in (0.9, 1.0, 1.1)])
    assert middle == pytest.approx(ideal(module.AT)) and scatter == pytest.approx(0.2 / 3)
    middle, _ = module.average([(x, ideal(x)), (x[:301], ideal(x[:301]))])  # one sample ends at 15%
    assert len(middle) == 61


def test_the_numbers_of_a_pair_of_curves():
    m = ideal(module.AT)
    row = module.figures(1.2 * m, m)
    assert row["distance"] == pytest.approx(0.2) and row["compared_until"] == pytest.approx(0.3)
    assert row["energy_calculated"] / row["energy_measured"] == pytest.approx(1.2)
    assert row["late_stress_measured"] == pytest.approx(14.0, abs=0.01)
    assert module.figures(m[:41], m)["compared_until"] == pytest.approx(0.1)
    assert "late_stress_measured" not in module.figures(m[:41], m)


def test_only_similar_lattices_are_put_into_order():
    share = np.array([0.20, 0.21, 0.30, 0.31, 0.50])
    order, pairs = module.right_order(share, np.array([1.0, 2, 3, 4, 5]), np.array([1.0, 2, 4, 3, 5]))
    assert pairs == 2 and order == pytest.approx(0.5)


def test_the_whole_evaluation(tmp_path, monkeypatch, capsys):
    """Three made-up lattices whose calculated curves are 0%, 10% and 30% too high."""
    (tmp_path / "test").mkdir()
    grid, names = np.linspace(0, 0.35, 141), ["A(+)-0.20", "B(+)-0.21", "C(-)-0.40"]
    with (tmp_path / "shapes.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["lattice", "solid_share", "narrowest_neck_mm", "in_the_main_results", "bricks_along_cell"])
        w.writerows([[names[0], 0.2, 1, True, 20], [names[1], 0.21, 1, True, 20], [names[2], 0.4, 0.5, False, 20]])
    with (tmp_path / "calculated.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test", "lattice", "mesh", "outcome", "strain_reached", "bricks", *(f"{e:.4f}" for e in grid)])
        for k, (name, more) in enumerate(zip(names, (1.0, 1.1, 1.3))):
            for test in ("sample", "endless"):
                w.writerow([test, name, 20, "completed", 0.35, 1000, *(more * (k + 1) * ideal(grid))])
                w.writerow([test, name, 10, "completed", 0.35, 100, *(9 * ideal(grid))])  # a coarser mesh
    x = np.linspace(0, 0.35, 701)
    for k, name in enumerate(names):
        rows = np.column_stack([x, *[(k + 1) * ideal(x)] * 3])
        np.savetxt(tmp_path / "test" / f"{name}.csv", rows, delimiter=",", header="strain,1,2,3")
    monkeypatch.setattr(
        sys, "argv", ["evaluate", *map(str, (tmp_path / "calculated.csv", tmp_path / "test", tmp_path))]
    )
    module.main()
    said = capsys.readouterr().out
    assert "sample: 2 lattices in the main results, typical distance 5.0%" in said and "100% of 1 pairs" in said
    with (tmp_path / "sample_against_test.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [float(r["distance"]) for r in rows] == pytest.approx([0, 0.1, 0.3], abs=1e-3)
