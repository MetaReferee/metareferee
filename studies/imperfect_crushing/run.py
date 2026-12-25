"""Do small flaws of the outline change which cell takes in the most energy? PLAN.md explains the question.

python studies/imperfect_crushing/run.py run out --cell 101       one perfect and eight flawed copies, side by side
python studies/imperfect_crushing/run.py report out               table and summary
python studies/imperfect_crushing/run.py report out --lines saved_output.txt
"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import os
import pathlib
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.defects import flawed_outline
from metareferee.engines.native.crush import Crush, CrushSettings
from metareferee.engines.native.engine import slow_start, wall_thickness, with_flaw
from metareferee.geometry.library import random_cell
from metareferee.geometry.quads import QuadMesh, fitted_mesh, outline
from metareferee.metrics.curves import curve_error

CELLS, COPIES, END = range(101, 113), 8, 0.4
LONGEST_SECONDS = 6000
SPREAD, LENGTH = 0.01, 0.1
"""Flaws of the outline: standard deviation of the shift, and distance over which it changes, as shares of the cell."""
AT = np.linspace(0, END, 81)


@functools.cache
def meshes(cell: int) -> tuple[int, float, list[QuadMesh]]:
    """Elements across the wall, thickness of the wall, and the meshes of all copies. Copy 0 is the perfect one.

    If one of the meshes falls into separate parts, all copies of the cell get the next finer mesh.
    """
    design, size = random_cell(cell), np.ones(2)
    s, wall, perfect = Recipe.load("crush-cell-2d").settings, wall_thickness(design), outline(design)
    levels = [perfect, *(flawed_outline(perfect, size, SPREAD, LENGTH, seed=k) for k in range(1, COPIES + 1))]
    for across in s["elements_across_wall"]:
        along = s["elements_along_cell"] * across / s["elements_across_wall"][1]
        element = max(min(wall / across, 1 / along), s["smallest_element"])
        found = [fitted_mesh(level, size, element) for level in levels]
        if all(m.pieces() == 1 for m in found):
            break
    return across, wall, found


def one(cell: int, copy: int) -> dict[str, Any]:
    """Crush one copy of one cell."""
    recipe = Recipe.load("crush-cell-2d")
    s, material, (across, wall, all_meshes) = recipe.settings, Material.load(recipe.materials[0]), meshes(cell)
    mesh, facts = with_flaw(all_meshes[copy], s, wall, material)
    row: dict[str, Any] = {"cell": cell, "copy": copy, "across": across, "pieces": mesh.pieces()}
    row |= {"recipe": recipe.version, "solid_share": mesh.solid_share, "buckling_strain": facts.get("buckling_strain")}
    names = ("friction", "copies", "side", "speed", "damping", "stop_ratio", "stop_filled")
    settings = CrushSettings(strain=END, **{k: s[k] for k in names})
    slow = slow_start(facts, {**s, "strain": END})
    r = Crush([mesh], material, settings, slow=[slow]).run(LONGEST_SECONDS)[0]
    x, y = np.append(0, r.history["strain"]), np.append(0, r.history["stress_MPa"])
    reached = AT[AT <= x[-1] + 1e-3]
    row |= {"outcome": r.outcome, "reason": r.reason, "strain_reached": float(x[-1]), "seconds": round(r.seconds)}
    row |= {"motion": r.health.get("motion_energy_share", 0.0)}
    return row | {"stress_MPa": [float(f"{v:.5g}") for v in np.interp(reached, x, y)]}


def run(a: argparse.Namespace) -> None:
    folder = pathlib.Path(a.out)
    folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        for row in pool.map(one, [a.cell] * (COPIES + 1), range(COPIES + 1)):
            (folder / f"{row['cell']}.{row['copy']}.json").write_text(json.dumps(row))
            print("RESULT " + json.dumps(row), flush=True)


def report(a: argparse.Namespace) -> None:
    folder = pathlib.Path(a.out)
    if a.lines:
        text = pathlib.Path(a.lines).read_text().splitlines()
        rows = [json.loads(line[line.index("{") :]) for line in text if "RESULT {" in line]
    else:
        rows = [json.loads(p.read_text()) for p in folder.glob("*.json")]
    found = {(r["cell"], r["copy"]): r for r in rows}
    table, perfect, middle, low, away = [], [], [], [], []
    for cell in sorted({c for c, _ in found}):
        curves = {k: np.array(found[cell, k]["stress_MPa"]) for k in range(COPIES + 1) if (cell, k) in found}
        if 0 not in curves or len(curves[0]) < len(AT):
            print(f"cell {cell}: the perfect copy failed")
            continue
        energy = {k: np.trapezoid(y, AT[: len(y)]) / found[cell, k]["solid_share"] for k, y in curves.items()}
        gap = [float(curve_error(y, curves[0][: len(y)])) for k, y in curves.items() if k]
        flawed = np.array([energy[k] for k in energy if k])
        perfect.append(energy[0])
        middle.append(float(np.median(flawed)))
        low.append(float(np.quantile(flawed, 0.1)))
        away += gap
        shares = [found[cell, k]["solid_share"] for k in energy if k]
        table.append(
            {
                "cell": cell,
                "elements_across_wall": found[cell, 0]["across"],
                "solid_share": round(found[cell, 0]["solid_share"], 4),
                "solid_share_flawed": f"{min(shares):.4f} to {max(shares):.4f}",
                "energy_per_solid_MJ_m3": round(float(energy[0]), 4),
                "flawed_median": round(middle[-1], 4),
                "retention": round(low[-1] / float(energy[0]), 4),
                "curve_distance_median": round(float(np.median(gap)), 4),
                "curve_distance_largest": round(max(gap), 4),
                "copies_that_ended_early": sum(len(y) < len(AT) for k, y in curves.items() if k),
            }
        )
        print(table[-1])
    with (folder / "summary.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, list(table[0]))
        out.writeheader()
        out.writerows(table)
    with (folder / "curves.csv").open("w", newline="") as f:
        points = [
            [c, k, round(float(e), 4), s] for (c, k), r in sorted(found.items()) for e, s in zip(AT, r["stress_MPa"])
        ]
        csv.writer(f).writerows([["cell", "copy", "strain", "stress_MPa"], *points])
    print(f"curve distance of the flawed copies: median {np.median(away):.3f}, largest {max(away):.3f}")
    i, j = np.triu_indices(len(perfect), 1)
    first = np.array(perfect)
    for name, values in (("median flawed copy", middle), ("value that 9 in 10 copies exceed", low)):
        other = np.array(values)
        changed = (first[i] > first[j]) != (other[i] > other[j])
        print(f"{name}: {changed.sum()} of {len(i)} pairs change their order")


def main() -> None:
    p = argparse.ArgumentParser(description="Crush cells with an uneven outline.")
    p.add_argument("action", choices=["run", "report"])
    p.add_argument("out")
    p.add_argument("--cell", type=int, choices=list(CELLS))
    p.add_argument("--lines", help="text file with RESULT lines")
    a = p.parse_args()
    run(a) if a.action == "run" else report(a)


if __name__ == "__main__":
    main()
