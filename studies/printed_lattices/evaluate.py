"""Compare the calculated curves with the measured ones, exactly as PLAN.md says.

    python studies/printed_lattices/evaluate.py studies/printed_lattices/results/calculated.csv MEASURED OUT

MEASURED is a folder on your own computer with one table for each lattice, for example "Gyroid(+)-0.28.csv". Its first
column is the strain, and each further column is the stress of one sample in MPa. The published files belong to their
authors and are not stored in this repository.

This program was written and tested with made-up curves before the measured curves were opened.
"""

from __future__ import annotations

import argparse
import csv
import pathlib

import numpy as np

from metareferee.metrics.curves import curve_error
from metareferee.metrics.energy import first_peak

UNTIL = 0.30
"""The curves are compared up to this strain."""
AT = np.linspace(0, UNTIL, 121)
PIECE, WITHOUT_PEAK, STEP = 0.01, 0.15, 0.0005
"""Strain: length of the steepest piece, where the search for it ends if the curve has no peak, and its step."""


def settled(strain: np.ndarray, stress: np.ndarray) -> np.ndarray:
    """The strain of a measured curve, shifted until the straight line through its steepest part goes through zero.

    At first, a sample settles between the plates. The steepest part is the steepest piece of 1% strain before the
    first peak, or in the first 15% of strain if there is no peak. A peak must be at least a tenth as high as the
    highest stress up to 30% strain, because the noise of the sensors makes tiny peaks at the start.
    """
    above = int(np.argmax(stress > 0.1 * stress[strain <= UNTIL].max()))
    peak = first_peak(strain[above:], stress[above:])
    fine = np.arange(strain[0], min(peak[0] if peak else WITHOUT_PEAK, strain[-1]) + STEP / 2, STEP)
    y, n = np.interp(fine, strain, stress), round(PIECE / STEP) + 1
    best, shift = 0.0, 0.0
    for k in range(max(len(fine) - n + 1, 1)):
        slope, height = np.polyfit(fine[k : k + n], y[k : k + n], 1)
        if slope > best:
            best, shift = float(slope), float(-height / slope)
    return strain - shift


def on_the_grid(strain: np.ndarray, stress: np.ndarray) -> np.ndarray:
    """The stress at the strains of AT, up to the end of the curve."""
    return np.interp(AT[AT <= strain[-1] + 1e-9], strain, stress)


def average(samples: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, float]:
    """The average curve of all samples of a lattice, and how far a typical sample is away from it."""
    curves = [on_the_grid(settled(x, y), y) for x, y in samples]
    n = min(map(len, curves))
    middle = np.mean([c[:n] for c in curves], axis=0)
    return middle, float(np.mean([curve_error(c[:n], middle) for c in curves]))


def figures(calculated: np.ndarray, measured: np.ndarray) -> dict[str, float]:
    """Distance, energy and average stress between 20% and 30% strain, up to the end of the shorter curve."""
    n = min(len(calculated), len(measured))
    c, m, x = calculated[:n], measured[:n], AT[:n]
    late = x >= 0.2 - 1e-9
    out = {
        "compared_until": float(x[-1]),
        "distance": curve_error(c, m),
        "energy_calculated": float(np.trapezoid(c, x)),
        "energy_measured": float(np.trapezoid(m, x)),
    }
    if late.sum() > 1:
        out |= {"late_stress_calculated": float(c[late].mean()), "late_stress_measured": float(m[late].mean())}
    return out


def right_order(share: np.ndarray, calculated: np.ndarray, measured: np.ndarray) -> tuple[float, int]:
    """How many pairs of lattices with a similar share of solid the calculation puts into the right order."""
    i, j = np.triu_indices(len(share), 1)
    alike = np.abs(share[i] - share[j]) < 0.1 * np.maximum(share[i], share[j])
    same = np.sign(calculated[i] - calculated[j]) == np.sign(measured[i] - measured[j])
    return float(same[alike].mean()) if alike.any() else float("nan"), int(alike.sum())


def read_calculated(path: pathlib.Path) -> dict[tuple[str, str], np.ndarray]:
    """The curve of each test and lattice. If a lattice was calculated with several meshes, the finest one counts."""
    out: dict[tuple[str, str], np.ndarray] = {}
    with path.open(newline="", encoding="utf-8") as f:
        head, *rows = csv.reader(f)
    first = head.index("bricks") + 1
    x = np.array(head[first:], float)
    for row in sorted(rows, key=lambda r: float(r[2])):
        y = np.array([v for v in row[first:] if v], float)
        out[row[0], row[1]] = on_the_grid(x[: len(y)], y)
    return out


def read_measured(path: pathlib.Path) -> list[tuple[np.ndarray, np.ndarray]]:
    table = np.genfromtxt(path, delimiter=",", skip_header=1)
    return [(table[np.isfinite(y), 0], y[np.isfinite(y)]) for y in table[:, 1:].T]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("calculated", type=pathlib.Path)
    p.add_argument("measured", type=pathlib.Path)
    p.add_argument("out", type=pathlib.Path)
    a = p.parse_args()
    curves = read_calculated(a.calculated)
    with (a.calculated.parent / "shapes.csv").open(newline="", encoding="utf-8") as f:
        shapes = {r["lattice"]: r for r in csv.DictReader(f)}
    for test in ("sample", "endless"):
        rows = []
        for name, shape in shapes.items():
            measured, scatter = average(read_measured(a.measured / f"{name}.csv"))
            row = {"lattice": name, "solid_share": float(shape["solid_share"]), "main": shape["in_the_main_results"],
                   "scatter_of_samples": scatter}  # fmt: skip
            found = curves.get((test, name))
            rows.append(row | (figures(found, measured) if found is not None and len(found) > 8 else {}))
        with (a.out / f"{test}_against_test.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(max(rows, key=len)), lineterminator="\n")
            w.writeheader()
            w.writerows({k: f"{v:.5g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
        good = [r for r in rows if r["main"] == "True" and "distance" in r]
        d, c, m = (np.array([r[k] for r in good]) for k in ("distance", "energy_calculated", "energy_measured"))
        order, pairs = right_order(np.array([r["solid_share"] for r in good]), c, m)
        print(f"{test}: {len(good)} lattices in the main results, typical distance {np.median(d):.1%}, "
              f"{(d < 0.1).sum()} within 10%, {(d < 0.2).sum()} within 20%, largest {d.max():.1%}; "
              f"samples apart {np.median([r['scatter_of_samples'] for r in good]):.1%}; "
              f"{order:.0%} of {pairs} pairs in the right order; energy too high in {(c > m).sum()}, "
              f"typical ratio {np.median(c / m):.2f}")  # fmt: skip


if __name__ == "__main__":
    main()
