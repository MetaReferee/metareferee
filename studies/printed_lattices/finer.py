"""How much of the distance from the measured curves comes from the size of our bricks? An extra, not in the plan.

    python studies/printed_lattices/finer.py run LINES           crush eight lattices with three sizes of bricks
    python studies/printed_lattices/finer.py report LINES OUT    the error of the size that the comparison used

The eight lattices are every third one of the main results, sorted by their share of solid. One endless cell of each is
crushed. The first size is the one of the comparison. The other two have 1.5 and 2 times as many bricks along the cell.
The error of small bricks falls with about the square of their size, so the two finest meshes together tell where ever
smaller bricks would end.
"""

from __future__ import annotations

import csv
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from run import AT, HERE, STRAIN, lattice

from metareferee.core.cards_in import Material, Recipe
from metareferee.engines.interface import Budget, get_engine

FINER = (1, 1.5, 2)


def chosen() -> list[tuple[str, int]]:
    with (HERE / "results" / "shapes.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["in_the_main_results"] == "True"]
    rows.sort(key=lambda r: (float(r["solid_share"]), r["lattice"]))
    return [(r["lattice"], int(r["bricks_along_cell"])) for r in rows[::3]]


def run(out: pathlib.Path) -> None:
    solid, recipe = Material.load(str(HERE / "printed-pla-1.yaml")), Recipe.load("crush-solids-3d")
    done = {(r["name"], r["bricks_along_cell"]) for r in read(out)} if out.exists() else set()
    for finer in FINER:  # all lattices with large bricks first
        for name, usual in chosen():
            n = round(usual * finer)
            if (name, n) in done:
                continue
            began = time.perf_counter()
            r = get_engine("solid-crush").run(
                lattice(name), recipe, solid, Budget(3600 * 5), strain=STRAIN, cells=[1, 1, 1], bricks_along_cell=[n, n]
            )
            x = np.maximum.accumulate(r.history["strain"]) if r.history else np.zeros(1)
            y = r.history["stress_MPa"] if r.history else np.zeros(1)
            row = {"name": name, "bricks_along_cell": n, "finer": finer, "outcome": r.outcome, "reason": r.reason,
                   "strain_reached": round(float(x[-1]), 4), "seconds": round(time.perf_counter() - began),
                   "stress_MPa": [float(f"{np.interp(e, x, y):.5g}") for e in AT[AT <= x[-1] + 1e-9]]}  # fmt: skip
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print({k: v for k, v in row.items() if k != "stress_MPa"}, flush=True)


def read(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def report(lines: pathlib.Path, out: pathlib.Path) -> None:
    found, rows = {(r["name"], r["finer"]): r for r in read(lines)}, []
    for name, usual in chosen():
        three = [found.get((name, k)) for k in FINER]
        if any(r is None or r["outcome"] == "failed" for r in three):
            print("missing:", name)
            continue
        n = min(int((AT <= 0.3 + 1e-9).sum()), *(len(r["stress_MPa"]) for r in three))
        energy = np.array([np.trapezoid(r["stress_MPa"][:n], AT[:n]) for r in three])
        size = np.array([1 / r["bricks_along_cell"] for r in three])
        best = energy[2] - (energy[1] - energy[2]) / ((size[1] / size[2]) ** 2 - 1)
        row = {"lattice": name, "bricks_along_cell": usual, "compared_until": round(float(AT[n - 1]), 3)}
        row |= {f"energy_too_high_{k}_times_as_fine": round(float(e / best - 1), 4) for k, e in zip(FINER, energy)}
        rows.append(row)
        print(row)
    with (out / "finer_bricks.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    e = np.array([r["energy_too_high_1_times_as_fine"] for r in rows])
    print(f"{len(e)} lattices: the energy is {np.median(e):.1%} too high in the middle, {e.min():.1%} to {e.max():.1%}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(pathlib.Path(sys.argv[2]))
    else:
        report(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]))
