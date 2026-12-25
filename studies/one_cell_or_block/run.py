"""Can a quick calculation tell whether a single repeating cell is enough for a crushing test? PLAN.md explains it.

    python run.py predict out                       buckling stress of one cell and of a block, for all twelve cells
    python run.py run out --cell random-113         crushes one cell and a block of 2 x 2 cells
    python run.py report out --lines saved.txt      compares the prediction with the crushing tests

Each run also prints its curve in one line that begins with RESULT. The report is made from such lines.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import pathlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.engines.modes import first_pattern
from metareferee.engines.native.engine import cell_mesh, upright
from metareferee.errors import DesignError

HERE = pathlib.Path(__file__).resolve().parent


def _program(study: str) -> Any:
    """The program of another study. All of them are called run.py, so each one gets a name of its own."""
    spec = importlib.util.spec_from_file_location(study, HERE.parent / study / "run.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[study] = module
    spec.loader.exec_module(module)
    return module


sys.modules["run"] = _program("plane_calibration")  # this is how rules_matter looks for it
rules = _program("rules_matter")  # the same runs and the same energy as in this study

CELLS = [f"random-{k}" for k in range(113, 125)]
WEAKER_BELOW, LOSS, SAME = 0.65, 0.25, 0.10  # the rule of the plan


def predict(a: argparse.Namespace) -> None:
    solid, settings = Material.load("house-plastic-1"), Recipe.load("crush-cell-2d").settings | {"cells": [1, 1]}
    with (pathlib.Path(a.out) / "prediction.csv").open("w", newline="") as f:
        table = csv.writer(f)
        table.writerow(["cell", "solid_share", "elements", "one_MPa", "block_MPa", "ratio", "prediction"])
        for cell in CELLS:
            try:
                mesh, facts = cell_mesh(upright(rules.base.design(cell)), settings, 4)
            except DesignError as problem:
                table.writerow([cell, *[""] * 5, "no mesh"])
                print(cell, problem.problem, flush=True)
                continue
            one, block = (
                first_pattern(mesh, solid.lame_MPa, solid.shear_MPa, block=(n, n), repeats=(1,)).block_stress
                for n in (1, 2)
            )
            words = "the block is weaker" if block < WEAKER_BELOW * one else "one cell is enough"
            row = [cell, f"{facts['solid_share']:.3f}", len(mesh.quads), f"{one:.4g}", f"{block:.4g}"]
            table.writerow([*row, f"{block / one:.3f}", words])
            print(*row, f"{block / one:.3f}", words, flush=True)


def run(a: argparse.Namespace) -> None:
    folder = pathlib.Path(a.out)
    rules.base.LONGEST_SECONDS = 5 * 3600

    def one(rule: str) -> None:
        (folder / rule).mkdir(parents=True, exist_ok=True)
        rules.base.one(folder / rule, a.cell, "native-crush:4", rules.RULES[rule])

    if a.rule:
        return one(a.rule)
    begin = [sys.executable, __file__, "run", a.out, "--cell", a.cell, "--rule"]
    with ThreadPoolExecutor(2) as pool:
        codes = pool.map(lambda r: subprocess.run([*begin, r]).returncode, ("four cells", "normal"))
        if any(codes):
            raise SystemExit("At least one run ended with an error.")


def report(a: argparse.Namespace) -> None:
    folder, found = pathlib.Path(a.out), {}
    for line in pathlib.Path(a.lines).read_text().splitlines():
        if "RESULT {" in line:
            d = json.loads(line[line.index("{") :])
            found[d["cell"], "block" if d["changes"] else "one"] = d
    rows = list(csv.DictReader((HERE / "results" / "prediction.csv").open()))
    right = known = 0
    with (folder / "comparison.csv").open("w", newline="") as f:
        table = csv.writer(f)
        table.writerow(["cell", "ratio", "prediction", "energy_one_MPa", "energy_block_MPa", "change", "right"])
        for r in rows:
            energy = [
                rules.figures(found[r["cell"], k])[0] if (r["cell"], k) in found else np.nan for k in ("one", "block")
            ]
            change = energy[1] / energy[0] - 1
            ok = change <= -LOSS if r["prediction"] == "the block is weaker" else abs(change) < SAME
            if np.isfinite(change) and r["prediction"] != "no mesh":
                known, right = known + 1, right + bool(ok)
            table.writerow([r["cell"], r["ratio"], r["prediction"], *(f"{e:.5g}" for e in energy), f"{change:.4f}", ok])
            print(
                r["cell"], r["ratio"], r["prediction"], f"change {change:+.1%}", "right" if ok else "wrong or unknown"
            )
    print(f"{right} of {known} cells are predicted correctly.")
    with (folder / "curves.csv").open("w", newline="") as f:
        points = [
            [c, k, round(float(e), 4), s] for (c, k), d in found.items() for e, s in zip(rules.base.AT, d["stress_MPa"])
        ]
        csv.writer(f).writerows([["cell", "calculated", "strain", "stress_MPa"], *points])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Predict and test whether a single cell is enough.")
    p.add_argument("action", choices=["predict", "run", "report"])
    p.add_argument("out")
    p.add_argument("--cell", choices=CELLS)
    p.add_argument("--rule", choices=["normal", "four cells"], help="only this run")
    p.add_argument("--lines", help="text file with RESULT lines (needed for the report)")
    arguments = p.parse_args()
    pathlib.Path(arguments.out).mkdir(parents=True, exist_ok=True)
    {"predict": predict, "run": run, "report": report}[arguments.action](arguments)
