"""Are the best cells fragile? PLAN.md explains the question.

    python studies/fragile_winners/run.py choose datasets/mr_2d studies/fragile_winners/cells.json
    python studies/fragile_winners/run.py run --part 3/80                         one of 80 parts of the 720 tests
    python studies/fragile_winners/run.py report out --lines saved_output.txt     tables

Each test prints one line that begins with RESULT.
"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import pathlib
import sys
import time

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.defects import flawed_outline
from metareferee.engines.native.crush import Crush, CrushSettings
from metareferee.engines.native.engine import FINER, pace, slow_start, wall_thickness, with_flaw
from metareferee.geometry.quads import QuadMesh, fitted_mesh, outline

HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE.parents[1] / "datasets/mr_2d"))

GROUPS, EACH, COPIES, END = 20, 2, 8, 0.4
SEED = 20261227
SPREAD, LENGTH = 0.01, 0.1
"""Flaws of the outline: standard deviation of the shift, and distance over which it changes, as shares of a cell."""
AT = np.linspace(0, END, 81)
KINDS = ("winner", "ordinary")


def choose(a: argparse.Namespace) -> None:
    """Two winners and two ordinary cells from each group of equal weight."""
    from generate import energy

    with np.load(a.data / "house-plastic-1.npz", allow_pickle=False) as f:
        family, number, weight, real = f["family"], f["number"], f["solid_share"].astype(float), energy(f)
    rng, cells = np.random.default_rng(SEED), []
    for g, k in enumerate(np.array_split(np.argsort(weight, kind="stable"), GROUPS)):
        order = k[np.argsort(-real[k])]
        tenth = max(1, round(len(k) / 10))
        picked = [("winner", i) for i in order[:EACH]]
        picked += [("ordinary", i) for i in rng.choice(order[tenth:], EACH, replace=False)]
        limit = round(float(real[order[tenth - 1]]), 5)
        for kind, i in picked:
            name = {"group": g, "kind": kind, "family": str(family[i]), "number": int(number[i])}
            facts = {"solid_share": round(float(weight[i]), 4), "energy": round(float(real[i]), 5)}
            cells.append(name | facts | {"limit_of_the_best_tenth": limit})
    a.out.write_text(json.dumps({"cells": cells}, indent=1), encoding="utf-8")
    print(f"{len(cells)} cells")


@functools.cache
def meshes(family: str, number: int) -> tuple[float, float, list[QuadMesh]]:
    """Thickness of the wall, size of the elements, and the blocks of all copies. Copy 0 is the perfect one.

    If one of the blocks falls into separate parts, all copies get smaller elements.
    """
    from generate import data_cell

    design = data_cell(family, number)
    s, wall, side = Recipe.load("crush-cell-2d-data").settings, wall_thickness(design), float(design.cell_mm[0, 0])
    block = 2 * np.diag(design.cell_mm)
    perfect = outline(design, corner_mm=s["corner_radius"] * wall)
    levels = [perfect]
    levels += [flawed_outline(perfect, block, SPREAD * side, LENGTH * side, seed=k) for k in range(1, COPIES + 1)]
    wanted = max(
        min(wall / s["elements_across_wall"][1], side / s["elements_along_cell"]), s["smallest_element"] * side
    )
    for finer in FINER:
        element = max(wanted / finer, min(wanted, s["smallest_element"] * side))
        found = [fitted_mesh(level, block, element) for level in levels]
        if all(m.pieces() == 1 for m in found):
            break
    return wall, element, found


def one(family: str, number: int, copy: int) -> dict:
    began, recipe = time.perf_counter(), Recipe.load("crush-cell-2d-data")
    material = Material.load("house-plastic-1")
    wall, element, blocks = meshes(family, number)
    rules = {**recipe.settings, "strain": END}
    factor = pace(material, rules)
    rules |= {k: factor * rules[k] for k in ("speed", "damping")}
    mesh, facts = with_flaw(blocks[copy], rules, wall, material)
    names = ("strain", "friction", "copies", "side", "speed", "damping", "stop_ratio", "stop_filled")
    r = Crush([mesh], material, CrushSettings(**{k: rules[k] for k in names}), slow=[slow_start(facts, rules)]).run()[0]
    x, y = np.append(0, r.history["strain"]), np.append(0, r.history["stress_MPa"])
    reached = AT[AT <= x[-1] + 1e-3]
    return {"family": family, "number": number, "copy": copy, "pieces": blocks[copy].pieces(), "outcome": r.outcome,
            "reason": r.reason, "element": round(element, 5), "elements": int(facts["elements"]),
            "solid_share": round(float(mesh.solid_share), 5), "strain_reached": round(float(x[-1]), 4),
            "energy_account_error": float(f"{r.health.get('energy_account_error', np.nan):.4g}"),
            "motion_energy_share": float(f"{r.health.get('motion_energy_share', np.nan):.4g}"),
            "seconds": round(time.perf_counter() - began, 1),
            "stress_MPa": [float(f"{v:.5g}") for v in np.interp(reached, x, y)]}  # fmt: skip


def run(a: argparse.Namespace) -> None:
    """The copies of one cell stay in one part, because they share the search for a good mesh."""
    part, parts = map(int, a.part.split("/"))
    cells = json.loads((HERE / "cells.json").read_text(encoding="utf-8"))["cells"]
    for c in cells[part - 1 :: parts]:
        for copy in range(COPIES + 1):
            print("RESULT " + json.dumps(one(c["family"], c["number"], copy)), flush=True)


def energy_of(row: dict) -> float:
    """Behind the end of a test, the last stress counts. A test that ends before 20% strain has no result."""
    y = np.array(row["stress_MPa"], float)
    if row["strain_reached"] < 0.2:
        return float("nan")
    return float(np.trapezoid(np.append(y, np.full(len(AT) - len(y), y[-1])), AT))


def typical(values: np.ndarray, kind: np.ndarray, draws: int = 2000) -> dict[str, float]:
    """Median of both kinds, their difference, and its range of 95% from drawing the cells again."""
    rng, groups = np.random.default_rng(1), [values[kind == k] for k in KINDS]
    a, b = (float(np.median(g)) for g in groups)
    drawn = [np.median(rng.choice(groups[0], len(groups[0]))) - np.median(rng.choice(groups[1], len(groups[1])))
             for _ in range(draws)]  # fmt: skip
    low, high = np.quantile(drawn, [0.025, 0.975])
    return {"winners": a, "ordinary": b, "difference": a - b, "low": float(low), "high": float(high)}


def report(a: argparse.Namespace) -> None:
    lines = a.lines.read_text(encoding="utf-8").splitlines()
    rows = {(r["family"], r["number"], r["copy"]): r
            for r in (json.loads(x[x.index("{") :]) for x in lines if "RESULT {" in x)}  # fmt: skip
    a.out.mkdir(parents=True, exist_ok=True)
    table = []
    for c in json.loads((HERE / "cells.json").read_text(encoding="utf-8"))["cells"]:
        name = c["family"], c["number"]
        e = np.array([energy_of(rows[(*name, k)]) if (*name, k) in rows else np.nan for k in range(COPIES + 1)])
        flawed = e[1:][np.isfinite(e[1:])]
        if not np.isfinite(e[0]) or len(flawed) < 5:
            print(f"left out: {name[0]} {name[1]}, {len(flawed)} flawed copies with a result")
            continue
        change = flawed / e[0] - 1
        own = [rows[(*name, k)] for k in range(COPIES + 1) if (*name, k) in rows]
        table.append({**{k: c[k] for k in ("group", "kind", "family", "number", "solid_share")},
                      "energy_in_the_data_set": c["energy"], "energy_perfect": round(e[0], 5), "copies": len(flawed),
                      "typical_change": round(float(np.median(change)), 4), "worst": round(float(change.min()), 4),
                      "best": round(float(change.max()), 4),
                      "still_in_the_best_tenth": bool(np.median(flawed) >= c["limit_of_the_best_tenth"]),
                      "tests_with_a_snap": sum(r["motion_energy_share"] > 0.01 for r in own),
                      "tests_with_a_wrong_account": sum(r["energy_account_error"] > 0.02 for r in own)})  # fmt: skip
    with (a.out / "cells.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(table[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    kind = np.array([t["kind"] for t in table])
    answer = {"typical change": typical(np.array([t["typical_change"] for t in table]), kind),
              "spread between the best and the worst copy": typical(
                  np.array([t["best"] - t["worst"] for t in table]), kind)}  # fmt: skip
    stay = np.array([t["still_in_the_best_tenth"] for t in table])
    answer["share that is still in the best tenth"] = {k: float(stay[kind == k].mean()) for k in KINDS}
    away = np.array([t["energy_perfect"] / t["energy_in_the_data_set"] - 1 for t in table])
    answer["perfect copy against the data set"] = {
        "typical": float(np.median(np.abs(away))),
        "cells above 5%": int((np.abs(away) > 0.05).sum()),
    }
    print(json.dumps(answer, indent=1))
    (a.out / "answer.json").write_text(json.dumps(answer, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    c = sub.add_parser("choose")
    c.add_argument("data", type=pathlib.Path)
    c.add_argument("out", type=pathlib.Path)
    c.set_defaults(act=choose)
    c = sub.add_parser("run")
    c.add_argument("--part", default="1/1")
    c.set_defaults(act=run)
    c = sub.add_parser("report")
    c.add_argument("out", type=pathlib.Path)
    c.add_argument("--lines", type=pathlib.Path, required=True)
    c.set_defaults(act=report)
    a = p.parse_args()
    a.act(a)


if __name__ == "__main__":
    main()
