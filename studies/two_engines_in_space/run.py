"""Both crushing programs on 20 lattices in space. PLAN.md says what is compared, and why.

    python run.py run --cells plastic:octet-20 rubber:gyroid-30      both programs, one after the other
    python run.py report out --lines saved_output.txt                table and summary of all finished designs

Each run prints its curve in one line that begins with RESULT. The report is made from such lines.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import time

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Surface
from metareferee.core.result import RawResult
from metareferee.engines.interface import Budget, get_engine
from metareferee.geometry.library import textbook
from metareferee.metrics.curves import curve_error
from metareferee.tracks.crushing import curve, distance, look_for_overlap, run_slow_enough

STRUTS = [
    f"{name}-{d}" for name in ("simple-cubic", "body-centred", "octet", "kelvin", "diamond-struts") for d in (10, 20)
]
WALLS = [f"{name}-{d}" for name in ("gyroid", "primitive") for d in (20, 30)]
OTHERS = ["body-centred-20", "octet-20", "gyroid-30"]
CELLS = [f"plastic:{c}" for c in STRUTS + WALLS] + [f"{m}:{c}" for m in ("rubber", "steel") for c in OTHERS]
TRIAL = "plastic:simple-cubic-20"
ENGINES = ("solid-crush", "fedoo-crush")
STRAIN, BRICKS = 0.5, {"struts": 3, "walls": 2}
AT = np.linspace(0, STRAIN, 251)
LIMITS = {"median": 0.03, "single": 0.08, "enough": 19}


def one(cell: str, engine: str, hours: float, bricks: int = 0) -> None:
    material, name = cell.split(":")
    lattice, density = name.rsplit("-", 1)
    design, solid = textbook(lattice, density=int(density) / 100, cell_mm=1.0), Material.load(f"house-{material}-1")
    recipe, began = Recipe.load("crush-solids-3d"), time.perf_counter()
    options = {
        "cells": [1, 1, 1],
        "strain": STRAIN,
        "bricks": bricks or BRICKS["walls" if isinstance(design.shape, Surface) else "struts"],
    }
    slower: dict = {}
    if engine == ENGINES[0]:
        r, slower = run_slow_enough(get_engine(engine), design, recipe, solid, **options)
    else:
        r = get_engine(engine).run(design, recipe, solid, Budget(3600 * hours), **options)
    if r.history:
        look_for_overlap(r)
        x, y = curve(r)
    else:
        x, y = np.zeros(1), np.zeros(1)
    touch = -1.0
    if "contact" in r.history:
        pushed = r.history["contact"] > 1e-6 * r.history["work"].max()
        touch = float(r.history["strain"][np.argmax(pushed)]) if pushed.any() else STRAIN
    row = {
        "cell": cell,
        "engine": engine,
        "outcome": r.outcome,
        "reason": r.reason,
        "recipe": recipe.version,
        "bricks_across": options["bricks"],
        "strain_reached": round(float(x[-1]), 5),
        "seconds": round(time.perf_counter() - began),
        "touch": round(touch, 4),
        "slower": slower,
        "health": {k: float(f"{v:.5g}") for k, v in r.health.items() if isinstance(v, (int, float))},
        "stress_MPa": [float(f"{np.interp(e, x, y):.5g}") for e in AT[AT <= x[-1] + 1e-9]],
    }
    print("RESULT " + json.dumps(row), flush=True)


def run(a: argparse.Namespace) -> None:
    for cell in a.cells:
        for engine in a.engines:
            one(cell, engine, a.hours, a.bricks)


def behind(own: np.ndarray, second: np.ndarray, touch: float, end: float) -> float:
    """Curve distance of the part behind the first contact."""
    n = min(len(own), len(second))
    part = (AT[:n] >= touch) & (AT[:n] <= end)
    return float(curve_error(second[:n][part], own[:n][part])) if part.sum() > 5 else float("nan")


def report(a: argparse.Namespace) -> None:
    found: dict[tuple[str, str], tuple[dict, RawResult]] = {}
    for line in pathlib.Path(a.lines).read_text().splitlines():
        if "RESULT {" in line:
            d = json.loads(line[line.index("{") :])
            y = np.array(d["stress_MPa"])
            r = RawResult("", "", d["engine"], "", d["outcome"], reason=d["reason"], health=d["health"])
            r.history = {"strain": AT[: len(y)], "stress_MPa": y}
            found[d["cell"], d["engine"]] = d, r
    out, rows = pathlib.Path(a.out), []
    out.mkdir(parents=True, exist_ok=True)
    ratio = Recipe.load("crush-solids-3d").settings["compare_until"]
    for cell in CELLS:
        if any((cell, e) not in found for e in ENGINES):
            continue
        (d, own), (f, second) = (found[cell, e] for e in ENGINES)
        end = min(d["strain_reached"], f["strain_reached"])
        apart = distance(second, own, ratio) if end >= 0.05 else float("nan")
        until, energy = AT[AT <= min(end, 0.4) + 1e-9], []
        for r in (own, second):
            energy.append(float(np.trapezoid(r.history["stress_MPa"][: len(until)], until)))
        rows.append({
            "material": cell.split(":")[0], "lattice": cell.split(":")[1], "bricks": int(d["health"]["bricks"]),
            "distance": round(apart, 5), "distance_behind_first_contact": round(
                behind(own.history["stress_MPa"], second.history["stress_MPa"], d["touch"], end), 5),
            "first_contact_at": d["touch"], "second_program_reached": f["strain_reached"],
            "energy_ratio": round(energy[1] / energy[0], 5) if energy[0] else "", "slower": bool(d["slower"]),
            "minutes_own": round(d["seconds"] / 60, 1), "minutes_second": round(f["seconds"] / 60, 1),
            "reason": f["reason"],
        })  # fmt: skip
    with (out / "distances.csv").open("w", newline="") as f:
        table = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    with (out / "curves.csv").open("w", newline="") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(["material", "lattice", "program", *(f"{e:.3f}" for e in AT)])
        for (cell, engine), (_, r) in sorted(found.items()):
            table.writerow([*cell.split(":"), engine, *r.history["stress_MPa"].tolist()])
    for r in rows:
        name, after = f"{r['material']:8s}{r['lattice']:18s}", r["distance_behind_first_contact"]
        print(f"{name}{r['distance']:7.1%}, behind contact {after:7.1%} (from {r['first_contact_at']:.0%})", end="")
        print(f", reached {r['second_program_reached']:.0%}, energy {r['energy_ratio']}")
    others = [r for r in rows if f"{r['material']}:{r['lattice']}" != TRIAL]
    for name, some in (("all", rows), ("without the trial", others)):
        v = np.array([r["distance"] for r in some])
        good, single = int((v < LIMITS["single"]).sum()), LIMITS["single"]
        print(f"{name}: {len(v)} designs, median {np.nanmedian(v):.2%}, {good} below {single:.0%}, ", end="")
        print(f"highest {np.nanmax(v):.1%}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    c = sub.add_parser("run")
    c.add_argument("--cells", nargs="+", default=CELLS, metavar="MATERIAL:LATTICE")
    c.add_argument("--engines", nargs="+", default=list(ENGINES), choices=ENGINES)
    c.add_argument("--hours", type=float, default=5.5, help="time limit for one run of the second program")
    c.add_argument("--bricks", type=int, default=0, help="bricks across the thinnest part, for an extra finer mesh")
    c.set_defaults(act=run)
    c = sub.add_parser("report")
    c.add_argument("out")
    c.add_argument("--lines", required=True)
    c.set_defaults(act=report)
    a = p.parse_args()
    a.act(a)


if __name__ == "__main__":
    main()
