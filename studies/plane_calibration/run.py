"""Both crushing engines and two meshes on 20 plane cells. PLAN.md says what is compared, and why.

    python studies/plane_calibration/run.py run out --cell random-101      four runs side by side
    python studies/plane_calibration/run.py report out                     table and summary of all finished cells

The first round used recipe 0.1, the second one recipe 0.2, and the third one uses recipe 0.3. Each run also prints its
curve in one line that begins with RESULT. The report can be made from such lines alone:

    python studies/plane_calibration/run.py report out --lines saved_output.txt
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import subprocess
import sys

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design
from metareferee.core.result import RawResult
from metareferee.engines.interface import Budget, get_engine
from metareferee.geometry.library import random_cell, textbook
from metareferee.metrics.energy import energy_figures
from metareferee.tracks.crushing import curve, distance, look_for_overlap

CELLS = [f"random-{k}" for k in range(101, 113)]
CELLS += [f"{name}-{d}" for name in ("honeycomb", "square", "triangle", "re-entrant") for d in (15, 30)]
JOBS = ("native-crush:4", "native-crush:6", "fedoo-crush:4", "fedoo-crush:6")
OPTIONS = {"cells": [1, 1], "strain": 0.4}
LONGEST_SECONDS = 3 * 3600
AT = np.linspace(0, OPTIONS["strain"], 81)


def design(name: str) -> Design:
    kind, number = name.rsplit("-", 1)
    return random_cell(int(number)) if kind == "random" else textbook(kind, density=int(number) / 100, cell_mm=1.0)


def exact_figures(r: RawResult) -> dict[str, float | None]:
    """First peak and plateau of the complete curve. The printed points are too far apart for a sharp peak."""
    if "figures" in r.health:
        found, (x, y) = dict(r.health["figures"]), curve(r)
        if found["plateau_MPa"] is None and x[-1] > 0.39:  # some runs ended a hair before 40%
            late = x > 0.2 - 1e-9
            found["plateau_MPa"] = float(np.trapezoid(y[late], x[late]) / (x[-1] - 0.2))
        return found
    e = energy_figures(*curve(r)) if curve(r)[0][-1] > 0.01 else None
    names = ("first_peak_MPa", "first_peak_strain", "plateau_MPa")
    return {n: getattr(e, n) and float(f"{getattr(e, n):.5g}") for n in names} if e else dict.fromkeys(names)


def one(folder: pathlib.Path, cell: str, job: str, changes: dict) -> None:
    """One run in this process."""
    engine, across = job.split(":")
    recipe = Recipe.load("crush-cell-2d")
    r = get_engine(engine).run(
        design(cell),
        recipe,
        Material.load("house-plastic-1"),
        Budget(LONGEST_SECONDS),
        across=int(across),
        **OPTIONS | changes,
    )
    r.save(folder / f"{cell}.{engine}.{across}.json")
    x, y = curve(r)
    look_for_overlap(r)
    keep = {k: float(f"{v:.5g}") for k, v in r.health.items() if isinstance(v, (int, float))}
    points = [float(f"{np.interp(e, x, y):.5g}") for e in AT[AT <= x[-1] + 1e-9]]
    line = {"cell": cell, "engine": engine, "across": int(across), "outcome": r.outcome, "reason": r.reason}
    line |= {
        "recipe": recipe.version,
        "figures": exact_figures(r),
        "strain_reached": round(float(x[-1]), 5),
        "seconds": round(r.seconds),
        "health": keep,
        "changes": changes,
        "stress_MPa": points,
    }
    print("RESULT " + json.dumps(line), flush=True)


def run(a: argparse.Namespace) -> None:
    folder = pathlib.Path(a.out)
    folder.mkdir(parents=True, exist_ok=True)
    if a.job:
        return one(folder, a.cell, a.job, {k: json.loads(v) for k, v in (t.split("=") for t in a.set)})
    begin = [sys.executable, __file__, "run", a.out, "--cell", a.cell, "--set", *a.set]
    running = [subprocess.Popen([*begin, "--job", job]) for job in a.only or JOBS]
    if any([p.wait() for p in running]):
        raise SystemExit("At least one run ended with an error.")


def report(a: argparse.Namespace) -> None:
    folder = pathlib.Path(a.out)
    found: dict[tuple[str, str], RawResult] = {}
    for path in folder.glob("*.json"):
        cell, engine, across = path.name.removesuffix(".json").rsplit(".", 2)
        found[cell, f"{engine}:{across}"] = RawResult.load(path)
    for line in pathlib.Path(a.lines).read_text().splitlines() if a.lines else ():
        if "RESULT {" not in line:
            continue
        d = json.loads(line[line.index("{") :])
        y = np.array(d["stress_MPa"])
        r = RawResult(
            "", "", d["engine"], "", d["outcome"], reason=d["reason"], seconds=d["seconds"], health=d["health"]
        )
        r.history = {"strain": AT[: len(y)], "stress_MPa": y}
        if "figures" in d:
            r.health["figures"] = d["figures"]
        found[d["cell"], f"{d['engine']}:{d['across']}"] = r
    ratio, rows, curves = Recipe.load("crush-cell-2d").settings["compare_until"], [], []
    for cell in CELLS:
        runs = [found.get((cell, job)) for job in JOBS]
        if runs[0] is None:
            continue
        coarse, fine, other, other_fine = runs
        known = next((r.health for r in (coarse, fine) if r and "solid_share" in r.health), {})
        row: dict[str, object] = {"cell": cell, "solid_share": round(known.get("solid_share", float("nan")), 3)}
        row["elements_across_wall"] = round(coarse.health.get("elements_across_wall", float("nan")), 2)
        for job, r in zip(JOBS, runs):
            row[f"{job} reached"] = round(float(curve(r)[0][-1]), 3) if r else ""
            row[f"{job} seconds"] = round(r.seconds) if r else ""
            row[f"{job} motion"] = round(r.health.get("motion_energy_share", float("nan")), 4) if r else ""
            peak = exact_figures(r)["first_peak_MPa"] if r else None
            row[f"{job} first peak MPa"] = "" if peak is None else peak
            for e, s in zip(*curve(r)) if r else ():
                curves.append([cell, job, round(float(e), 4), round(float(s), 4)])
        row["buckling stress of theory MPa"] = coarse.health.get("buckling_MPa", "")
        long = [r is not None and curve(r)[0][-1] > 0.05 for r in runs]
        row["engine_distance"] = round(distance(other, coarse, ratio), 4) if long[0] and long[2] else ""
        # walls thinner than the smallest element that the recipe allows give the same mesh twice, which proves nothing
        same_mesh = fine is not None and coarse.health.get("elements") == fine.health.get("elements")
        apart = long[0] and long[1] and not same_mesh
        row["mesh_distance"] = round(distance(coarse, fine, ratio), 4) if apart else ""
        row["engine_distance_finer_mesh"] = round(distance(other_fine, fine, ratio), 4) if long[1] and long[3] else ""
        rows.append(row)
        print(row)
    with (folder / "summary.csv").open("w", newline="") as f:
        table = csv.DictWriter(f, list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    with (folder / "curves.csv").open("w", newline="") as f:
        csv.writer(f).writerows([["cell", "run", "strain", "stress_MPa"], *curves])
    for name, limits in (
        ("engine_distance", (0.03, 0.08)),
        ("engine_distance_finer_mesh", (0.03, 0.08)),
        ("mesh_distance", (0.05, 0.10)),
    ):
        v = np.array([r[name] if r[name] != "" else np.inf for r in rows], float)
        counts = ", ".join(f"{(v < limit).sum()} of {len(v)} below {limit}" for limit in limits)
        print(f"{name}: median {np.median(v):.4f}, {counts}")


def main() -> None:
    p = argparse.ArgumentParser(description="Compare engines and meshes on 20 plane cells.")
    p.add_argument("action", choices=["run", "report"])
    p.add_argument("out")
    p.add_argument("--cell", choices=CELLS)
    p.add_argument("--job", choices=JOBS, help="only this run, in this process")
    p.add_argument("--only", nargs="*", choices=JOBS, help="only these runs, side by side")
    p.add_argument("--lines", help="text file with RESULT lines")
    p.add_argument("--set", nargs="*", default=[], help="changed settings, for tests only")
    a = p.parse_args()
    run(a) if a.action == "run" else report(a)


if __name__ == "__main__":
    main()
