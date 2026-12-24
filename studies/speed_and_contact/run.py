"""Does the result depend on the speed of the test and on the stiffness of the contact? PLAN.md explains the question.

    python studies/speed_and_contact/run.py run out --cell random-101      three runs side by side
    python studies/speed_and_contact/run.py report out                     table of all finished cells
    python studies/speed_and_contact/run.py report out --lines saved_output.txt

Each run also prints its curve in one line that begins with RESULT. The report can be made from such lines alone.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import subprocess
import sys

import numpy as np

from metareferee.core.cards_in import Recipe
from metareferee.core.result import RawResult
from metareferee.metrics.energy import energy_figures
from metareferee.tracks.crushing import curve, distance

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "plane_calibration"))
from run import AT, CELLS, one  # noqa: E402  (the 20 cells and the run itself are those of the study plane_calibration)

CHANGES: dict[str, dict[str, float]] = {
    "normal": {},
    "half the speed": {"speed": 0.5 * Recipe.load("crush-cell-2d").settings["speed"]},
    "stiffer contact": {"contact_stiffness": 2.0},
}


def run(a: argparse.Namespace) -> None:
    folder = pathlib.Path(a.out)
    if a.kind:
        (folder / a.kind).mkdir(parents=True, exist_ok=True)
        print(f"KIND {a.cell}|{a.kind}", flush=True)
        return one(folder / a.kind, a.cell, "native-crush:4", CHANGES[a.kind])
    begin = [sys.executable, __file__, "run", a.out, "--cell", a.cell, "--kind"]
    running = [subprocess.Popen([*begin, kind]) for kind in CHANGES]
    if any([p.wait() for p in running]):
        raise SystemExit("At least one run ended with an error.")


def report(a: argparse.Namespace) -> None:
    folder, found = pathlib.Path(a.out), {}
    for path in folder.glob("*/*.json"):
        found[path.name.split(".native")[0], path.parent.name] = RawResult.load(path)
    for line in pathlib.Path(a.lines).read_text().splitlines() if a.lines else ():
        if "RESULT {" not in line:
            continue
        d = json.loads(line[line.index("{") :])
        kind = next(k for k, v in CHANGES.items() if v == d["changes"])
        y = np.array(d["stress_MPa"])
        r = RawResult("", "", d["engine"], "", d["outcome"], reason=d["reason"], health=d["health"])
        r.history = {"strain": AT[: len(y)], "stress_MPa": y}
        found[d["cell"], kind] = r
    ratio, rows = Recipe.load("crush-cell-2d").settings["compare_until"], []
    for cell in CELLS:
        base = found.get((cell, "normal"))
        if base is None:
            continue
        row: dict[str, object] = {"cell": cell, "motion_share": base.health.get("motion_energy_share", "")}
        for kind in list(CHANGES)[1:]:
            other = found.get((cell, kind))
            if other is None or curve(base)[0][-1] < 0.05 or curve(other)[0][-1] < 0.05:
                row |= {f"{kind}: {name}": "" for name in ("distance", "first peak", "plateau", "reached")}
                continue
            mine, theirs = energy_figures(*curve(base)), energy_figures(*curve(other))
            row[f"{kind}: distance"] = round(distance(other, base, ratio), 4)
            for name, x, y in (
                ("first peak", mine.first_peak_MPa, theirs.first_peak_MPa),
                ("plateau", mine.plateau_MPa, theirs.plateau_MPa),
            ):
                row[f"{kind}: {name}"] = round(y / x - 1, 4) if x and y else ""
            row[f"{kind}: reached"] = round(float(curve(other)[0][-1]), 3)
        rows.append(row)
        print(row)
    with (folder / "summary.csv").open("w", newline="") as f:
        table = csv.DictWriter(f, list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    with (folder / "curves.csv").open("w", newline="") as f:
        points = [
            [cell, kind, round(float(e), 4), round(float(s), 4)]
            for (cell, kind), r in sorted(found.items())
            for e, s in zip(*curve(r))
        ]
        csv.writer(f).writerows([["cell", "run", "strain", "stress_MPa"], *points])
    for kind in list(CHANGES)[1:]:
        v = np.array([r[f"{kind}: distance"] if r[f"{kind}: distance"] != "" else np.inf for r in rows], float)
        print(
            f"{kind}: median {np.median(v):.4f}, {(v < 0.05).sum()} of {len(v)} below 0.05, "
            f"{(v < 0.10).sum()} of {len(v)} below 0.10"
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Loading speed and contact stiffness on 20 plane cells.")
    p.add_argument("action", choices=["run", "report"])
    p.add_argument("out")
    p.add_argument("--cell", choices=CELLS)
    p.add_argument("--kind", choices=list(CHANGES), help="only this run")
    p.add_argument("--lines", help="text file with RESULT lines")
    a = p.parse_args()
    run(a) if a.action == "run" else report(a)


if __name__ == "__main__":
    main()
