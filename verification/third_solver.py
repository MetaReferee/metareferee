"""Let a third, completely separate program calculate the beginning of the crushing test.

    python verification/third_solver.py run out.txt --cells honeycomb-30 random-101       needs the program ccx
    python verification/third_solver.py run out.txt --cells octet-10 --bricks 3           struts in space
    python verification/third_solver.py run out.txt --cells gyroid-10 --triangles 2       a thin smooth wall
    python verification/third_solver.py report out.txt                                    a table for the README

CalculiX is a free solver that many engineers use. It knows nothing of this project. It gets the same cell, material and
starting flaw through a file, and calculates in another way: with bricks instead of plane elements, and without any
speed. Its bricks have a node in the middle of each side, so they can be larger than the elements of our own engine.
Self-contact is left out there, so the comparison ends when the first walls touch each other in our own engine.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Surface
from metareferee.engines.native.bodies import SolidCrushing
from metareferee.engines.native.engine import NativeCrush
from metareferee.engines.native.walls import ShellCrushing
from metareferee.errors import RefereeError
from metareferee.exchange import model_of, run_calculix
from metareferee.exchange_space import crush_with_calculix, space_model
from metareferee.geometry.library import random_cell, textbook
from metareferee.metrics.curves import curve_error
from metareferee.tracks.crushing import run_slow_enough


def design(name: str) -> Design:
    family, number = name.rsplit("-", 1)
    return random_cell(int(number)) if family == "random" else textbook(family, density=int(number) / 100, cell_mm=1.0)


THIN = 0.2
"""Smooth walls with up to this share of solid count as thin. Thicker ones are filled with bricks."""


def one(name: str, cells: int, across: int, bricks: int, triangles: float, strain: float, hours: float) -> dict:
    began, d, solid = time.perf_counter(), design(name), Material.load("house-plastic-1")
    flat, thin = d.dim == 2, isinstance(d.shape, Surface) and int(name.rsplit("-", 1)[1]) <= 100 * THIN
    if flat:
        engine, recipe, own_size, size = NativeCrush(), "crush-cell-2d", {"across": across}, {"across": bricks}
    elif thin:
        engine, recipe, own_size, size = ShellCrushing(), "crush-shells-3d", {}, {"coarseness": triangles}
    else:
        engine, recipe, own_size, size = SolidCrushing(), "crush-solids-3d", {"bricks": across}, {"bricks": bricks}
    recipe, options = Recipe.load(recipe), {"cells": [cells] * d.dim, "strain": strain}
    own, slower = run_slow_enough(engine, d, recipe, solid, **options, **own_size)
    row = {"cell": name, "dim": d.dim, "cells": cells, "across": across, "bricks_across": bricks,
           "elements": own.health["elements" if flat else "triangles" if thin else "bricks"],
           "seconds_own": round(time.perf_counter() - began), "recipe": recipe.version,
           "times_slower": round(recipe.settings["speed"] / slower["speed"], 2) if slower else 1}  # fmt: skip
    began, (x, y) = time.perf_counter(), (own.history["strain"], own.history["stress_MPa"])
    touch = own.history["contact"] > 1e-6 * own.history["work"].max()
    free = float(x[np.argmax(touch)]) if touch.any() else float(x[-1])
    try:
        if flat:
            other = run_calculix(model_of(d, solid, recipe, **options, **size), seconds=3600 * hours)
        else:
            model = space_model(d, solid, recipe, **options, **size)
            row["elements_calculix"] = len(model.elements)
            other = crush_with_calculix(model, seconds=3600 * hours)
    except RefereeError as problem:
        return row | {"problem": str(problem)[:300]}
    end = min(free, float(other["strain"][-1]), float(x[-1]))
    at = np.linspace(0, end, 81)
    a, b = np.interp(at, other["strain"], other["stress_MPa"]), np.interp(at, x, y)
    s, t = np.interp(at, other["strain"], other["side_strain"]), np.interp(at, x, own.history["side_strain"])
    return row | {
        "seconds_calculix": round(time.perf_counter() - began), "walls_touch_at": round(free, 4),
        "calculix_reached": round(float(other["strain"][-1]), 4), "compared_until": round(end, 4),
        "error": round(curve_error(b, a), 5), "highest_own": round(float(b.max()), 5),
        "highest_calculix": round(float(a.max()), 5),
        "widening_difference": round(float(np.abs(s - t).max()), 5),
        "strain": at.round(5).tolist(), "own": b.round(5).tolist(), "calculix": a.round(5).tolist(),
    }  # fmt: skip


def run(a: argparse.Namespace) -> None:
    with a.out.open("a", encoding="utf-8") as f:
        for name in a.cells:
            row = one(name, a.block, a.across, a.bricks, a.triangles, a.strain, a.hours)
            print("RESULT " + json.dumps(row), flush=True)
            f.write("RESULT " + json.dumps(row) + "\n")


def report(a: argparse.Namespace) -> None:
    rows = [json.loads(line[7:]) for line in a.out.read_text().splitlines() if line.startswith("RESULT ")]
    print("| Cell | Block | Compared until | Distance between the curves | Highest stress, CalculiX and own engine |")
    print("| --- | --- | --- | --- | --- |")
    for r in sorted(rows, key=lambda r: (r["cells"], r["cell"], r["across"])):
        block = " × ".join([str(r["cells"])] * r.get("dim", 2))
        if "error" not in r:
            print(f"| {r['cell']} | {block} | no result | {r['problem'][:80]} | |")
            continue
        both = f"{r['highest_calculix']:.3g} and {r['highest_own']:.3g} MPa"
        print(f"| {r['cell']} | {block} | {r['compared_until']:.1%} strain | {r['error']:.1%} | {both} |")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    c = sub.add_parser("run")
    c.add_argument("out", type=pathlib.Path)
    c.add_argument("--cells", nargs="+", required=True, help="such as honeycomb-30 (30%% solid) or random-101")
    c.add_argument("--block", type=int, default=1, help="cells in each direction")
    c.add_argument("--across", type=int, default=6, help="elements across the thinnest wall in our own engine")
    c.add_argument("--bricks", type=int, default=4, help="bricks across the thinnest wall in CalculiX")
    c.add_argument("--triangles", type=float, default=2.0, help="for thin smooth walls: their size over the thickness")
    c.add_argument("--strain", type=float, default=0.25)
    c.add_argument("--hours", type=float, default=1.0)
    c.set_defaults(act=run)
    c = sub.add_parser("report")
    c.add_argument("out", type=pathlib.Path)
    c.set_defaults(act=report)
    a = p.parse_args()
    a.act(a)


if __name__ == "__main__":
    main()
