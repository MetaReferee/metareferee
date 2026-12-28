"""When do two struts of the same joint touch each other? The older rule let the mesh decide. How much did this matter?

    python verification/contact_near_joints.py run 0 2 >> verification/contact_near_joints.jsonl
    python verification/contact_near_joints.py report verification/contact_near_joints.jsonl

The first command crushes every second one of 80 random lattices of the data set MR-Truss (0 of 2 parts). Each one is
crushed four times, as a single endless cell: with the older and the newer rule, and with 6 and with 9 beams along the
shortest strut. The second command prints how far the curves are apart. The stored file holds the 47 lattices that were
done when we stopped. The error itself: project/ERRORS.md.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.engines.interface import get_engine
from metareferee.engines.native.lattice import OLDER_JOINTS
from metareferee.geometry.trusses import truss_cell
from metareferee.metrics.curves import curve_error

STRAIN = np.linspace(0, 0.4, 81)
KINDS = ("cubic", "mirrored")


def sample(count: int = 40) -> list[tuple[str, int]]:
    """The same random lattices of the data set in every call, in a mixed order."""
    known = np.load("datasets/mr_truss/house-plastic-1.npz", allow_pickle=False)
    rng = np.random.default_rng(5)
    drawn = [rng.choice(known["number"][known["family"] == kind], count, replace=False) for kind in KINDS]
    both = [(kind, int(n)) for pair in zip(*drawn) for kind, n in zip(KINDS, pair)]
    return [both[2 * (k // 2) + (k + k // 2) % 2] for k in range(len(both))]


def run(part: int, parts: int) -> None:
    recipe, solid = Recipe.load("crush-struts-3d-data"), Material.load("house-plastic-1")
    for kind, number in sample()[part::parts]:
        curves = {}
        for corner in (0.0, 0.5):
            for along in (6, 9):
                options = {"cells": [1, 1, 1], "strain": 0.41, "along": along} | OLDER_JOINTS | {"corner": corner}
                r = get_engine("strut-crush").run(truss_cell(kind, number), recipe, solid, **options)
                x = r.history.get("strain", np.zeros(1))
                y = np.interp(STRAIN, x, r.history["stress_MPa"]).round(6).tolist() if x[-1] > 0.4 else None
                curves[f"{corner}-{along}"] = y
        print(json.dumps({"family": kind, "number": number, "curves": curves}), flush=True)


def report(path: str) -> None:
    curves = [json.loads(line)["curves"] for line in pathlib.Path(path).read_text().splitlines()]

    def apart(one: str, two: str) -> str:
        v = np.array([curve_error(np.array(c[one]), np.array(c[two])) for c in curves if c[one] and c[two]])
        nine = np.quantile(v, 0.9)
        return f"median {np.median(v):.1%}, nine in ten {nine:.1%}, largest {v.max():.1%}, above 10%: {(v > 0.1).sum()}"

    print(len(curves), "lattices")
    print("6 against 9 beams, older rule:", apart("0.0-6", "0.0-9"))
    print("6 against 9 beams, newer rule:", apart("0.5-6", "0.5-9"))
    print("older against newer rule, 6 beams:", apart("0.0-6", "0.5-6"))
    energy = np.array([np.sum(c["0.0-6"]) / np.sum(c["0.5-6"]) - 1 for c in curves if c["0.0-6"] and c["0.5-6"]])
    low, middle, high = np.quantile(energy, [0, 0.5, 1])
    print(f"energy with the older rule, 6 beams: {low:+.1%} to {high:+.1%}, median {middle:+.1%}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), int(sys.argv[3]))
    else:
        report(sys.argv[2])
