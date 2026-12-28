"""Do thin walls made of triangles behave like the same walls made of bricks?

    python verification/walls_of_bricks.py crush gyroid-10 --bricks 4                one lattice, up to some hours
    python verification/walls_of_bricks.py join LOG verification/walls_of_bricks.jsonl     keeps the lines of a log
    python verification/walls_of_bricks.py report verification/walls_of_bricks.jsonl       the table of the README

The engine for thin walls (shells.c) knows only the middle of a wall. The engine for thick parts (solids.c) fills the
same wall with small bricks, so it needs none of the shortcuts of the theory of thin walls. Both programs calculate the
forces in the solid in different ways. They share the rules for contact and the loading. One cell of each lattice gets
the same small waves and is crushed by 50%. The triangles are tried in two sizes, and with a wall that keeps its
thickness or changes it.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.engines.interface import Budget
from metareferee.engines.native.bodies import SolidCrushing
from metareferee.engines.native.walls import ShellCrushing
from metareferee.geometry.library import textbook
from metareferee.metrics.curves import curve_error

STRAIN = np.linspace(0, 0.49, 99)
SIZES = (1.0, 0.7)
"""Size of the triangles divided by the thickness of the wall. The first one is that of the official test."""


def design_of(name: str):
    family, share = name.rsplit("-", 1)
    return textbook(family, density=int(share) / 100, cell_mm=1.0)


def show(name: str, method: str, run, seconds: float) -> None:
    x = run.history.get("strain", np.zeros(1))
    row = {"cell": name, "method": method, "outcome": run.outcome, "reason": run.reason, "seconds": round(seconds)}
    if len(x) > 2:
        at = STRAIN[STRAIN <= x[-1] + 1e-4]
        row |= {
            "elements": run.health.get("bricks", run.health.get("triangles")),
            "solid_share": round(run.health["solid_share"], 5),
            "stress_MPa": np.interp(at, x, run.history["stress_MPa"]).round(6).tolist(),
        }
    print("RESULT " + json.dumps(row), flush=True)


def shells(job: tuple[str, float, bool]) -> tuple:
    name, size, thins = job
    began, solid = time.perf_counter(), Material.load("house-plastic-1")
    options = {"cells": [1, 1, 1], "coarseness": size, "thins": thins}
    run = ShellCrushing().run(design_of(name), Recipe.load("crush-shells-3d"), solid, **options)
    return run, time.perf_counter() - began


def crush(a: argparse.Namespace) -> None:
    solid = Material.load("house-plastic-1")
    jobs = [(name, size, thins) for name in a.cells for size in a.sizes for thins in (False, True)]
    with ProcessPoolExecutor(a.processes) as pool:
        for (name, size, thins), (run, seconds) in zip(jobs, pool.map(shells, jobs)):
            show(name, f"triangles {size:g}{', thickness changes' if thins else ''}", run, seconds)
    for name in a.cells:
        for bricks in a.bricks:
            began, rules = time.perf_counter(), {"cells": [1, 1, 1], "bricks": bricks, "bricks_along_cell": [12, 400]}
            recipe = Recipe.load("crush-solids-3d")
            run = SolidCrushing().run(design_of(name), recipe, solid, Budget(seconds=3600 * a.hours), **rules)
            show(name, f"{bricks:g} bricks", run, time.perf_counter() - began)


def read(path: pathlib.Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    return [json.loads(t[t.index("{") :]) for t in lines if "RESULT {" in t or t.startswith("{")]


def join(a: argparse.Namespace) -> None:
    rows = {(r["cell"], r["method"]): r for r in read(a.out) + read(a.log) if "stress_MPa" in r}
    a.out.write_text("".join(json.dumps(rows[k]) + "\n" for k in sorted(rows)), encoding="utf-8")
    print(len(rows), "curves")


def report(a: argparse.Namespace) -> None:
    """The distance of every other curve from the finest bricks, up to the strain that both reach."""
    rows = read(a.lines)
    print("| Lattice | Finest bricks across the wall | Method | Compared until | Distance | Energy |")
    print("| --- | --- | --- | --- | --- | --- |")
    for name in sorted({r["cell"] for r in rows}):
        some = {r["method"]: np.array(r["stress_MPa"]) for r in rows if r["cell"] == name}
        bricks = sorted((m for m in some if m.endswith("bricks")), key=lambda m: float(m.split()[0]))
        if not bricks:
            continue
        true = some[bricks[-1]]
        for method in sorted(some):
            if method == bricks[-1]:
                continue
            n = min(len(true), len(some[method]))
            energy = np.trapezoid(some[method][:n]) / np.trapezoid(true[:n]) - 1
            print(f"| {name} | {bricks[-1].split()[0]} | {method} | {STRAIN[n - 1]:.0%} strain | "
                  f"{curve_error(some[method][:n], true[:n]):.1%} | {energy:+.1%} |")  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    c = sub.add_parser("crush")
    c.add_argument("cells", nargs="+", help="for example gyroid-10, a gyroid with 10%% solid")
    c.add_argument("--bricks", type=float, nargs="*", default=[4], help="bricks across the wall")
    c.add_argument("--sizes", type=float, nargs="*", default=list(SIZES), help="triangles, as a share of the thickness")
    c.add_argument("--hours", type=float, default=4.5, help="longest time for one calculation with bricks")
    c.add_argument("--processes", type=int, default=os.cpu_count())
    c.set_defaults(act=crush)
    c = sub.add_parser("join")
    c.add_argument("log", type=pathlib.Path)
    c.add_argument("out", type=pathlib.Path)
    c.set_defaults(act=join)
    c = sub.add_parser("report")
    c.add_argument("lines", type=pathlib.Path)
    c.set_defaults(act=report)
    a = p.parse_args()
    a.act(a)


if __name__ == "__main__":
    main()
