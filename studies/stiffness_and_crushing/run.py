"""Is a stiff cell also good at taking in energy? This study compares two columns of the data set MR-2D.

    python studies/stiffness_and_crushing/run.py datasets/mr_2d studies/stiffness_and_crushing/results
    python studies/stiffness_and_crushing/run.py datasets/mr_truss studies/stiffness_and_crushing/results --struts

It needs no new crushing test. PLAN.md was written before the calculation, and README.md holds the answer.
"""

from __future__ import annotations

import argparse
import csv
import pathlib

import numpy as np

from metareferee.core.cards_in import Material
from metareferee.guess.numbers import LOAD, SHAPE, WAVES

GROUPS = 20
"""The cells are sorted by weight and cut into so many groups, because heavy cells are better in every respect."""
UP_TO = 0.4
"""Energy counts up to this strain."""
DRAWS = 500


def energy(f) -> np.ndarray:
    """Energy per volume of the whole cell in MJ per cubic metre. Behind the end of a test, the last stress counts."""
    x, out = np.linspace(0, UP_TO, 161), []
    for y in f["stress_MPa"].astype(float):
        known = np.isfinite(y)
        out.append(np.trapezoid(np.interp(x, f["strain"][known], y[known]), x))
    return np.array(out)


def pairs(a: np.ndarray, b: np.ndarray) -> float:
    """Share of all pairs that both columns put into the same order. A tie counts as half a pair."""
    i, j = np.triu_indices(len(a), 1)
    same = np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
    return float((same.mean() + 1) / 2)


def best_tenth(a: np.ndarray, b: np.ndarray) -> float:
    """Share of the best tenth of column b that is also in the best tenth of column a."""
    n = max(1, round(len(a) / 10))
    return len(set(np.argsort(-a)[:n].tolist()) & set(np.argsort(-b)[:n].tolist())) / n


def in_groups(weight: np.ndarray, groups: int) -> list[np.ndarray]:
    return np.array_split(np.argsort(weight, kind="stable"), groups)


def compare(guess: np.ndarray, real: np.ndarray, weight: np.ndarray, groups: int = GROUPS, draws: int = 0) -> dict:
    """Both main numbers, averaged over the groups of equal weight, with a range of 95% if draws are asked for."""
    lists = in_groups(weight, groups)
    row = {name: float(np.mean([f(guess[k], real[k]) for k in lists]))
           for name, f in (("pairs", pairs), ("best_tenth", best_tenth))}  # fmt: skip
    if draws:
        rng, found = np.random.default_rng(1), []
        for _ in range(draws):
            again = [rng.choice(k, len(k)) for k in lists]
            found.append([np.mean([f(guess[k], real[k]) for k in again]) for f in (pairs, best_tenth)])
        low, high = np.quantile(found, [0.025, 0.975], axis=0)
        row |= {"pairs_low": low[0], "pairs_high": high[0], "best_tenth_low": low[1], "best_tenth_high": high[1]}
    return row


def plane_cells(folder: pathlib.Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Family, weight, energy and quick guesses of all cells of MR-2D."""
    with np.load(folder / "house-plastic-1.npz", allow_pickle=False) as f:
        family, number, weight, real = f["family"], f["number"], f["solid_share"].astype(float), energy(f)
    names = list(zip(family.tolist(), number.tolist()))
    with np.load(folder / "numbers.npz", allow_pickle=False) as f:
        at = {(n, int(m)): v for n, m, v in zip(f["family"].tolist(), f["number"], f["numbers"])}
    load = np.array([at[n, int(m)][len(SHAPE) :] for n, m in names], float)
    with np.load(folder / "house-plastic-1-rough.npz", allow_pickle=False) as f:
        at = dict(zip(zip(f["family"].tolist(), f["number"].tolist()), energy(f)))
    rough = np.array([at.get(k, np.nan) for k in names])
    yields = Material.load("house-plastic-1").hardening[0][0]
    buckles = np.exp(load[:, 1 : 1 + len(WAVES)]).min(1)
    tenth = list(LOAD).index("stress in the walls that 90% of the solid stay below")
    gives = yields / (np.exp(load[:, tenth]) - 0.02)
    return (
        family,
        weight,
        real,
        {
            "weight alone": weight,
            "stiffness": load[:, 0],
            "stress at which the walls buckle": buckles,
            "stress at which a tenth of the solid yields": gives,
            "the smaller one of both stresses": np.minimum(buckles, gives),
            "very rough crushing test": rough,
        },
    )


def strut_lattices(folder: pathlib.Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Family, weight, energy and quick guesses of all lattices of MR-Truss."""
    with np.load(folder / "house-plastic-1.npz", allow_pickle=False) as f:
        family, weight, real = f["family"], f["solid_share"].astype(float), energy(f)
        whole = np.zeros((len(family), 6, 6))
        whole[(slice(None), *np.triu_indices(6))] = f["stiffness_MPa"]
        buckles = f["buckling_MPa"].astype(float)
    whole += np.triu(whole, 1).transpose(0, 2, 1)
    return (
        family,
        weight,
        real,
        {
            "weight alone": weight,
            "stiffness": 1 / np.linalg.inv(whole)[:, 2, 2],
            "stress at which the lattice buckles": np.where(np.isfinite(buckles), buckles, 1e9),
        },
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=pathlib.Path)
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--struts", action="store_true", help="the data set of strut lattices in space")
    a = p.parse_args()
    family, weight, real, guesses = (strut_lattices if a.struts else plane_cells)(a.data)
    usable = np.isfinite(np.array(list(guesses.values()))).all(0)
    print(f"{usable.sum()} of {len(usable)} cells have a curve and all quick numbers")
    rows = []
    for which in ("all", *sorted(set(family.tolist()))):
        k = np.flatnonzero(usable & ((family == which) | (which == "all")))
        for name, g in guesses.items():
            groups = GROUPS if which == "all" else 5
            row = compare(g[k], real[k], weight[k], groups, DRAWS if which == "all" else 0)
            rows.append({"cells": which, "guess": name, "number": len(k), "groups": groups}
                        | {n: round(float(v), 4) for n, v in row.items()})  # fmt: skip
            print(rows[-1], flush=True)
    k = np.flatnonzero(usable)
    for name in ("weight alone", "stiffness"):  # an extra: what if cells of different weight are compared?
        row = {"pairs": pairs(guesses[name][k], real[k]), "best_tenth": best_tenth(guesses[name][k], real[k])}
        rows.append({"cells": "all, any weight", "guess": name, "number": len(k), "groups": 1}
                    | {n: round(v, 4) for n, v in row.items()})  # fmt: skip
        print(rows[-1])
    a.out.mkdir(parents=True, exist_ok=True)
    fields = list(max(rows, key=len))
    with (a.out / ("pairs_in_space.csv" if a.struts else "pairs.csv")).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
