"""Both crushing programs on 40 plane cells of rubber and steel. PLAN.md says what is compared, and why.

    python run.py run out --cells rubber:random-201 steel:square-15      both programs for these cells, side by side
    python run.py closer --cells steel:re-entrant-15                     an extra: smaller elements and slower tests
    python run.py run --engine native-crush --slowed --cells steel:re-entrant-15    an extra: with recipe 0.9
    python run.py report out --lines saved_output.txt                    table and summary of all finished cells

Each run prints its curve in one line that begins with RESULT. The report is made from such lines.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "plane_calibration"))
import run as base  # noqa: E402  (the 20 cells of hard plastic, and the way to print and read a run)

from metareferee.core.cards_in import Material, Recipe  # noqa: E402
from metareferee.core.result import RawResult  # noqa: E402
from metareferee.engines.interface import Budget, get_engine  # noqa: E402
from metareferee.tracks.crushing import (  # noqa: E402
    REPEATS,
    curve,
    distance,
    look_for_overlap,
    lost_by_speed,
    slow_enough,
)

TEXTBOOK = [f"{name}-{d}" for name in ("honeycomb", "square", "triangle", "re-entrant") for d in (15, 30)]
CELLS = [f"rubber:random-{k}" for k in range(201, 213)] + [f"rubber:{t}" for t in TEXTBOOK]
CELLS += [f"steel:random-{k}" for k in range(301, 313)] + [f"steel:{t}" for t in TEXTBOOK]
AGAIN = [f"plastic:random-{k}" for k in range(101, 113)] + [f"plastic:{t}" for t in TEXTBOOK]
"""The 20 cells of plane_calibration once more, with the corrected mesh. README.md says why."""
ENGINES = ("native-crush", "fedoo-crush")
LIMITS = {"median": 0.03, "single": 0.08, "share": 0.95}


def one(cell: str, engine: str, changes: dict, across: int = 4, slowed: bool = False) -> None:
    """One run in this process."""
    material, name = cell.split(":")
    recipe = Recipe.load("crush-cell-2d")
    crush = lambda **options: get_engine(engine).run(  # noqa: E731
        base.design(name), recipe, Material.load(f"house-{material}-1"), Budget(base.LONGEST_SECONDS), **options
    )
    options = {"across": across} | base.OPTIONS | changes
    r = crush(**options)
    if slowed:
        first, speed = r, recipe.settings["speed"]
        changes = changes | {"lost_at_normal_speed": round(lost_by_speed(first, recipe) or 0, 5)}
        for _ in range(REPEATS):
            slower = slow_enough(r, recipe, speed)
            if slower is None:
                break
            speed, r = slower, crush(**options | {"speed": slower})
        changes |= {"speed": float(f"{speed:.4g}"), "lost": round(lost_by_speed(r, recipe) or 0, 5)}
    x, y = curve(r)
    look_for_overlap(r)
    points = [float(f"{np.interp(e, x, y):.5g}") for e in base.AT[base.AT <= x[-1] + 1e-9]]
    line = {"cell": cell, "engine": engine, "across": across, "outcome": r.outcome, "reason": r.reason,
            "recipe": recipe.version,
            "strain_reached": round(float(x[-1]), 5), "seconds": round(r.seconds), "changes": changes,
            "health": {k: float(f"{v:.5g}") for k, v in r.health.items() if isinstance(v, (int, float))},
            "stress_MPa": points}  # fmt: skip
    print("RESULT " + json.dumps(line), flush=True)


def run(a: argparse.Namespace) -> None:
    if a.engine:
        return one(
            a.cells[0], a.engine, {k: json.loads(v) for k, v in (t.split("=") for t in a.set)}, a.across, a.slowed
        )
    begin = [sys.executable, __file__, "run", "--set", *a.set]
    running = [subprocess.Popen([*begin, "--cells", c, "--engine", e]) for c in a.cells for e in ENGINES]
    if any([p.wait() for p in running]):
        raise SystemExit("At least one run ended with an error.")


def closer(a: argparse.Namespace) -> None:
    """An extra after the main result: do both programs come closer together with smaller elements or slower tests?"""
    begin = [sys.executable, __file__, "run"]
    normal = Recipe.load("crush-cell-2d").settings["speed"]
    jobs = [(c, e, k, "speed=" + repr(normal)) for c in a.cells for k in (4, 6, 8) for e in ENGINES]
    jobs += [(c, ENGINES[0], 4, f"speed={normal / k}") for c in a.cells for k in (2, 4, 8)]
    with ThreadPoolExecutor(4) as pool:
        call = lambda j: subprocess.run(  # noqa: E731
            [*begin, "--cells", j[0], "--engine", j[1], "--across", str(j[2]), "--set", j[3]]
        )
        if any(p.returncode for p in pool.map(call, jobs)):
            raise SystemExit("At least one run ended with an error.")


def write(path: pathlib.Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        table = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def report(a: argparse.Namespace) -> None:
    found: dict[tuple[str, str], RawResult] = {}
    slowed: dict[str, tuple[dict, RawResult]] = {}
    closer_look: dict[tuple[str, str, int, float], RawResult] = {}
    for line in pathlib.Path(a.lines).read_text().splitlines():
        if "RESULT {" in line:
            d = json.loads(line[line.index("{") :])
            y = np.array(d["stress_MPa"])
            r = RawResult(
                "", "", d["engine"], "", d["outcome"], reason=d["reason"], seconds=d["seconds"], health=d["health"]
            )
            r.history = {"strain": base.AT[: len(y)], "stress_MPa": y}
            if "lost" in d["changes"]:
                slowed[d["cell"]] = d["changes"], r
            elif "speed" in d["changes"]:
                closer_look[d["cell"], d["engine"], d["across"], d["changes"]["speed"]] = r
            else:
                found[d["cell"], d["engine"]] = r
    rules, rows, curves = Recipe.load("crush-cell-2d").settings, [], []
    ratio, normal = rules["compare_until"], rules["speed"]
    for cell in CELLS + AGAIN * any(c in AGAIN for c, _ in found):
        own, other = (found.get((cell, e)) for e in ENGINES)
        ends = [float(curve(r)[0][-1]) if r else 0.0 for r in (own, other)]
        ok = own is not None and other is not None and min(ends) >= 0.05
        rows.append({
            "material": cell.split(":")[0], "cell": cell.split(":")[1],
            "solid_share": round(own.health.get("solid_share", float("nan")), 3) if own else "",
            "own_reached": round(ends[0], 3), "fedoo_reached": round(ends[1], 3),
            "own_seconds": round(own.seconds) if own else "", "fedoo_seconds": round(other.seconds) if other else "",
            "distance": round(distance(other, own, ratio), 4) if ok else "",
            "own_ended": own.reason if own else "missing", "fedoo_ended": other.reason if other else "missing",
        })  # fmt: skip
        for name, r in zip(("own", "fedoo"), (own, other)):
            curves += [[cell, name, round(float(e), 4), float(s)] for e, s in zip(*curve(r))] if r else []
    a.out.mkdir(parents=True, exist_ok=True)
    write(a.out / "summary.csv", rows)
    if slowed:  # the extra with recipe 0.9
        extra, new = [], {}
        for cell, (how, r) in slowed.items():
            other = found[cell, ENGINES[1]]
            new[cell] = distance(other, r, ratio)
            before = distance(other, found[cell, ENGINES[0]], ratio)
            extra.append({
                "cell": cell, "times_slower": round(normal / how["speed"], 2),
                "lost_before": how["lost_at_normal_speed"], "lost_after": how["lost"],
                "distance_before": round(before, 4), "distance_after": round(new[cell], 4), "seconds": round(r.seconds),
            })  # fmt: skip
            curves += [[cell, "own, recipe 0.9", round(float(e), 4), float(s)] for e, s in zip(*curve(r))]
        write(a.out / "recipe_0_9.csv", sorted(extra, key=lambda r: -r["distance_before"]))
    if closer_look:
        extra = []
        for (cell, engine, across, speed), r in closer_look.items():
            other = closer_look[cell, ENGINES[1], across, normal]
            extra.append({
                "cell": cell, "program": engine, "elements_across_wall": across,
                "times_slower": round(normal / speed, 2),
                "strain_reached": round(float(curve(r)[0][-1]), 3),
                "distance_to_fedoo_same_mesh": round(distance(other, r, ratio), 4),
            })  # fmt: skip
        write(a.out / "smaller_and_slower.csv", extra)
    with (a.out / "curves.csv").open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([["cell", "program", "strain", "stress_MPa"], *curves])
    with (HERE.parent / "plane_calibration/results/round_3.csv").open() as f:
        plastic = [r["engine_distance"] for r in csv.DictReader(f)]
    of = {m: [r["distance"] for r in rows if r["material"] == m] for m in ("rubber", "steel", "plastic")}
    groups = {"hard plastic, first round": plastic, "rubber": of["rubber"], "steel": of["steel"]}
    groups["all 60"] = plastic + of["rubber"] + of["steel"]
    if of["plastic"]:
        groups["hard plastic, second round"] = of["plastic"]
        groups["all 60, second round"] = of["plastic"] + of["rubber"] + of["steel"]
    if slowed:
        after = [new.get(f"{r['material']}:{r['cell']}", r["distance"]) for r in rows]
        groups["steel with recipe 0.9"] = [v for v, r in zip(after, rows) if r["material"] == "steel"]
        groups["all with recipe 0.9"] = after
    for name, values in groups.items():
        v = np.array([float(d) if d != "" else np.inf for d in values])
        print(f"{name}: {len(v)} designs, median {np.median(v):.4f}, {(v < LIMITS['single']).sum()} below 8%, "
              f"{np.isinf(v).sum()} without a result")  # fmt: skip
        if len(v) == 60:
            print("  limit for the median met:", bool(np.median(v) <= LIMITS["median"]))
            print("  limit for single designs met:", bool((v < LIMITS["single"]).mean() >= LIMITS["share"]))


def main() -> None:
    p = argparse.ArgumentParser(description="Compare both crushing programs for cells of rubber and steel.")
    p.add_argument("action", choices=["run", "closer", "report"])
    p.add_argument("out", nargs="?", type=pathlib.Path, default=pathlib.Path("out"))
    p.add_argument("--cells", nargs="+", choices=CELLS + AGAIN)
    p.add_argument("--engine", choices=ENGINES, help="only this program, in this process")
    p.add_argument("--across", type=int, default=4, help="elements across the thinnest wall")
    p.add_argument("--slowed", action="store_true", help="repeat a test more slowly if the recipe asks for it")
    p.add_argument("--lines", help="text file with RESULT lines")
    p.add_argument("--set", nargs="*", default=[], help="changed settings, for tests only")
    a = p.parse_args()
    {"run": run, "closer": closer, "report": report}[a.action](a)


if __name__ == "__main__":
    main()
