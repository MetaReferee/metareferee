"""Let a third, completely separate program calculate the beginning of the crushing test.

    python verification/third_solver.py run out.txt --cells honeycomb-30 random-101       needs the program ccx
    python verification/third_solver.py run out.txt --cells octet-10 --bricks 3           struts in space
    python verification/third_solver.py run out.txt --cells gyroid-10 --triangles 2       a thin smooth wall
    python verification/third_solver.py again old.txt new.txt                             our own curves again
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
from typing import Any

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Surface
from metareferee.core.result import RawResult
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


def ours(name: str, cells: int, across: int, strain: float) -> tuple[dict, RawResult, str, dict]:
    """The curve of our own engine with the mesh of the official recipe, and what CalculiX needs to know."""
    began, d, solid = time.perf_counter(), design(name), Material.load("house-plastic-1")
    flat, thin = d.dim == 2, isinstance(d.shape, Surface) and int(name.rsplit("-", 1)[1]) <= 100 * THIN
    engine: Any
    if flat:
        engine, kind, own_size = NativeCrush(), "crush-cell-2d", {"across": across}
    elif thin:
        engine, kind, own_size = ShellCrushing(), "crush-shells-3d", {}
    else:
        engine, kind, own_size = SolidCrushing(), "crush-solids-3d", {"bricks": across}
    recipe, options = Recipe.load(kind), {"cells": [cells] * d.dim, "strain": strain}
    own, slower = run_slow_enough(engine, d, recipe, solid, **options, **own_size)
    row = {"cell": name, "dim": d.dim, "cells": cells, "across": across,
           "elements": own.health["elements" if flat else "triangles" if thin else "bricks"],
           "seconds_own": round(time.perf_counter() - began), "recipe": recipe.version,
           "times_slower": round(recipe.settings["speed"] / slower["speed"], 2) if slower else 1}  # fmt: skip
    return row, own, kind, options


def compared(own: RawResult, strain: np.ndarray, stress: np.ndarray, side: np.ndarray | None) -> dict:
    """Both curves up to the strain at which the first walls touch in our own engine, and their distance."""
    x, y = own.history["strain"], own.history["stress_MPa"]
    touch = own.history["contact"] > 1e-6 * own.history["work"].max()
    free = float(x[np.argmax(touch)]) if touch.any() else float(x[-1])
    end = min(free, float(strain[-1]), float(x[-1]))
    at = np.linspace(0, end, 81)
    a, b = np.interp(at, strain, stress), np.interp(at, x, y)
    out = {
        "walls_touch_at": round(free, 4), "calculix_reached": round(float(strain[-1]), 4),
        "compared_until": round(end, 4), "error": round(curve_error(b, a), 5), "highest_own": round(float(b.max()), 5),
        "highest_calculix": round(float(a.max()), 5),
    }  # fmt: skip
    if side is not None:
        s, t = np.interp(at, strain, side), np.interp(at, x, own.history["side_strain"])
        out["widening_difference"] = round(float(np.abs(s - t).max()), 5)
    return out | {"strain": at.round(5).tolist(), "own": b.round(5).tolist(), "calculix": a.round(5).tolist()}


def one(name: str, cells: int, across: int, bricks: int, triangles: float, strain: float, hours: float) -> dict:
    row, own, kind, options = ours(name, cells, across, strain)
    began, d, solid, recipe = time.perf_counter(), design(name), Material.load("house-plastic-1"), Recipe.load(kind)
    row["bricks_across"] = bricks
    try:
        if d.dim == 2:
            other = run_calculix(model_of(d, solid, recipe, **options, across=bricks), seconds=3600 * hours)
        else:
            size = {"coarseness": triangles} if kind == "crush-shells-3d" else {"bricks": bricks}
            model = space_model(d, solid, recipe, **options, **size)
            row["elements_calculix"] = len(model.elements)
            other = crush_with_calculix(model, seconds=3600 * hours)
    except RefereeError as problem:
        return row | {"problem": str(problem)[:300]}
    row["seconds_calculix"] = round(time.perf_counter() - began)
    return row | compared(own, other["strain"], other["stress_MPa"], other["side_strain"])


def again(a: argparse.Namespace) -> None:
    """Calculate only our own curves again, for example after a change of the recipe. Those of CalculiX stay."""
    with a.new.open("a", encoding="utf-8") as f:
        for line in a.old.read_text().splitlines():
            old = json.loads(line[7:]) if line.startswith("RESULT ") else {}
            if "calculix" not in old:
                continue
            row, own, _, _ = ours(old["cell"], old["cells"], old["across"], a.strain)
            kept = {k: old[k] for k in ("bricks_across", "elements_calculix", "seconds_calculix") if k in old}
            row |= kept | compared(own, np.array(old["strain"]), np.array(old["calculix"]), None)
            print("RESULT " + json.dumps(row), flush=True)
            f.write("RESULT " + json.dumps(row) + "\n")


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
    c = sub.add_parser("again")
    c.add_argument("old", type=pathlib.Path)
    c.add_argument("new", type=pathlib.Path)
    c.add_argument("--strain", type=float, default=0.25)
    c.set_defaults(act=again)
    c = sub.add_parser("report")
    c.add_argument("out", type=pathlib.Path)
    c.set_defaults(act=report)
    a = p.parse_args()
    a.act(a)


if __name__ == "__main__":
    main()
