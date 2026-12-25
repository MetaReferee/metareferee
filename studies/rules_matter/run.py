"""How much do the rules of a crushing test change its result? PLAN.md explains the question.

    python studies/rules_matter/run.py run out --cell random-101       up to ten runs, four side by side
    python studies/rules_matter/run.py report out                      table of all finished cells
    python studies/rules_matter/run.py report out --lines saved_output.txt
    python studies/rules_matter/run.py patterns out                    first buckling pattern of every cell

Each run also prints its curve in one line that begins with RESULT. The report can be made from such lines alone.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "plane_calibration"))
import run as base  # noqa: E402  (the 20 cells and the run itself are those of the study plane_calibration)

from metareferee.core.cards_in import Material, Recipe  # noqa: E402
from metareferee.engines.modes import first_pattern  # noqa: E402
from metareferee.engines.native.engine import cell_mesh, upright  # noqa: E402
from metareferee.errors import DesignError  # noqa: E402

RULES: dict[str, dict[str, Any]] = {  # the longest runs come first
    "sixteen cells": {"cells": [4, 4]},
    "four cells": {"cells": [2, 2]},
    "normal": {},
    "no friction": {"friction": 0.0},
    "more friction": {"friction": 0.6},
    "fixed sides": {"side": "fixed"},
    "no neighbours": {"copies": False},
    "two plates": {"support": "plates"},
    "hardly any flaw": {"flaw": {"share_of_wall": 0.01, "seed": 20260101, "buckling_share_of_wall": 0.0}},
    "larger flaw": {"flaw": {"share_of_wall": 0.01, "seed": 20260101, "buckling_share_of_wall": 0.2}},
}
MOST_ELEMENTS = 4000
"""Larger cells are not calculated in a block of sixteen, because that would take longer than the time limit."""


def run(a: argparse.Namespace) -> None:
    folder = pathlib.Path(a.out)
    if a.rule:
        base.LONGEST_SECONDS = 5 * 3600
        (folder / a.rule).mkdir(parents=True, exist_ok=True)
        return base.one(folder / a.rule, a.cell, f"{a.engine}:4", RULES[a.rule])
    settings = Recipe.load("crush-cell-2d").settings | {"cells": [1, 1]}
    try:
        elements = cell_mesh(base.design(a.cell), settings, 4)[1]["elements"]
    except DesignError as problem:
        print(f"{a.cell}: no result. {problem.problem}")
        return
    rules = [r for r in RULES if r != "sixteen cells" or elements < MOST_ELEMENTS]
    print(f"{a.cell}: {elements} elements in one cell, {len(rules)} runs", flush=True)
    begin = [sys.executable, __file__, "run", a.out, "--cell", a.cell, "--rule"]
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        if any(pool.map(lambda rule: subprocess.run([*begin, rule]).returncode, rules)):
            raise SystemExit("At least one run ended with an error.")


def figures(d: dict[str, Any]) -> tuple[float, float]:
    """Energy up to 40% strain divided by the solid share, and mean stress between 20% and 40%, both in MPa."""
    y = np.array(d["stress_MPa"], float)
    if len(y) == len(base.AT) - 1 and d["strain_reached"] > 0.999 * base.AT[-1]:  # the run ended a hair before 40%
        y = np.append(y, 2 * y[-1] - y[-2])
    if len(y) < len(base.AT):
        return np.nan, np.nan
    late = base.AT >= 0.2 - 1e-9
    share = d["health"]["solid_share"]
    return float(np.trapezoid(y, base.AT) / share), float(np.trapezoid(y[late], base.AT[late]) / 0.2)


def report(a: argparse.Namespace) -> None:
    folder, found, second = pathlib.Path(a.out), {}, {}
    text = pathlib.Path(a.lines).read_text().splitlines()
    for line in text:
        if "RESULT {" in line:
            d = json.loads(line[line.index("{") :])
            kept = found if d["engine"] == "native-crush" else second
            kept[d["cell"], next(k for k, v in RULES.items() if v == d["changes"])] = d
    energy, plateau = (
        np.array([[figures(found[c, r])[k] if (c, r) in found else np.nan for r in RULES] for c in base.CELLS])
        for k in (0, 1)
    )
    names = list(RULES)
    pairs = [(r, "normal") for r in RULES if r != "normal"] + [("sixteen cells", "four cells")]
    with (folder / "energy.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["cell", *(f"{kind}: {r}" for kind in ("energy per solid MPa", "plateau MPa") for r in names)])
        for c, e, p in zip(base.CELLS, energy, plateau):
            out.writerow([c, *(f"{v:.5g}" for v in (*e, *p))])
    rows = []
    for rule, against in pairs:
        k, m = names.index(rule), names.index(against)
        good = np.isfinite(energy[:, k]) & np.isfinite(energy[:, m])
        if not good.any():
            continue
        change = energy[good, k] / energy[good, m] - 1
        level = plateau[good, k] / plateau[good, m] - 1
        i, j = np.triu_indices(good.sum(), 1)
        x, y = energy[good, m], energy[good, k]
        turned = (x[i] > x[j]) != (y[i] > y[j])
        worst = np.argmax(np.abs(change))
        rows.append(
            {
                "rule": rule,
                "against": against,
                "cells": int(good.sum()),
                "energy_change_median": round(float(np.median(np.abs(change))), 4),
                "energy_change_largest": round(float(change[worst]), 4),
                "largest_in": str(np.array(base.CELLS)[good][worst]),
                "plateau_change_median": round(float(np.median(np.abs(level))), 4),
                "pairs": len(i),
                "pairs_in_other_order": int(turned.sum()),
            }
        )
        print(rows[-1])
    with (folder / "summary.csv").open("w", newline="") as f:
        table = csv.DictWriter(f, list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    second_opinion(folder, found, second)
    with (folder / "curves.csv").open("w", newline="") as f:
        points = [
            [c, r, round(float(e), 4), s] for (c, r), d in found.items() for e, s in zip(base.AT, d["stress_MPa"])
        ]
        csv.writer(f).writerows([["cell", "rule", "strain", "stress_MPa"], *points])


def patterns(a: argparse.Namespace) -> None:
    """Stress at which one cell, two blocks and an endless sheet begin to buckle, and the first pattern of the sheet."""
    solid, rules = Material.load("house-plastic-1"), Recipe.load("crush-cell-2d").settings | {"cells": [1, 1]}
    keys = ["cell", "elements_across_wall", "elements", "one_MPa", "four_MPa", "sixteen_MPa", "endless_MPa"]
    with (pathlib.Path(a.out) / "patterns.csv").open("w", newline="") as f:
        table = csv.writer(f)
        table.writerow([*keys, "columns", "rows"])
        for cell in base.CELLS:
            for across in rules["elements_across_wall"]:
                try:
                    mesh = cell_mesh(upright(base.design(cell)), rules, across)[0]
                    break
                except DesignError:  # the mesh falls into separate parts
                    continue
            found = {n: first_pattern(mesh, solid.lame_MPa, solid.shear_MPa, block=(n, n)) for n in (1, 2, 4)}
            stress = [*(found[n].block_stress for n in (1, 2, 4)), found[1].stress]
            table.writerow([cell, across, len(mesh.quads), *(f"{v:.5g}" for v in stress), *found[1].cells])
            print(cell, *(f"{v:.4g}" for v in stress), found[1].cells, flush=True)


def second_opinion(folder: pathlib.Path, found: dict, second: dict) -> None:
    """Runs of the second engine beside those of the own one: energy, and the typical gap between both curves."""
    with (folder / "second_engine.csv").open("w", newline="") as f:
        table = csv.writer(f)
        table.writerow(["cell", "rule", "energy_own_engine_MPa", "energy_second_engine_MPa", "gap_between_curves"])
        for key, d in second.items():
            x, y = (np.array(e["stress_MPa"], float) for e in (found[key], d))
            n = min(len(x), len(y))
            gap = float(np.sqrt(((x[:n] - y[:n]) ** 2).sum() / (x[:n] ** 2).sum()))
            table.writerow([*key, *(f"{figures(e)[0]:.5g}" for e in (found[key], d)), f"{gap:.4f}"])
            print(*key, f"gap between the curves of both engines: {gap:.1%}")


def main() -> None:
    p = argparse.ArgumentParser(description="Crush 20 plane cells under ten sets of rules.")
    p.add_argument("action", choices=["run", "report", "patterns"])
    p.add_argument("out")
    p.add_argument("--cell", choices=base.CELLS)
    p.add_argument("--rule", choices=list(RULES), help="only this run")
    p.add_argument(
        "--engine", default="native-crush", help="fedoo-crush for a second opinion, only together with --rule"
    )
    p.add_argument("--lines", help="text file with RESULT lines (needed for the report)")
    a = p.parse_args()
    pathlib.Path(a.out).mkdir(parents=True, exist_ok=True)
    {"run": run, "report": report, "patterns": patterns}[a.action](a)


if __name__ == "__main__":
    main()
