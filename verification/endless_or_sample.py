"""Does a small sample between two plates behave like the endless lattice of the official test?

    python verification/endless_or_sample.py run LINES       from minutes to some hours
    python verification/endless_or_sample.py report LINES    the table in docs/design.md

Both tests crush a block of 2 x 2 x 2 cells with 10% of hard plastic by the rules of the official recipe. In the endless
test, the block repeats in all directions. The sample has open sides and is glued to two plates. Struts get the standard
mesh of the recipe. Thin walls get the coarser one of its two meshes, because the finer one needs four times as long.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Struts
from metareferee.engines.native.lattice import StrutCrushing
from metareferee.engines.native.walls import ShellCrushing
from metareferee.geometry.library import textbook
from metareferee.tracks.crushing import curve, run_slow_enough

LATTICES = {"body-centred": "Body-centred struts", "octet": "Octet struts", "gyroid": "Gyroid walls"}
TESTS = {"endless": {}, "sample": {"support": "plates", "sides": "open", "plates": "glued"}}


def run(out: pathlib.Path) -> None:
    done = {(r["lattice"], r["test"]) for r in read(out)} if out.exists() else set()
    for lattice in LATTICES:
        design = textbook(lattice, density=0.1, cell_mm=10.0)
        struts = isinstance(design.shape, Struts)
        recipe = Recipe.load("crush-struts-3d" if struts else "crush-shells-3d")
        for test, rules in TESTS.items():
            if (lattice, test) in done:
                continue
            began = time.perf_counter()
            mesh = {} if struts else {"coarseness": recipe.settings["triangle_over_thickness"][0]}
            engine = StrutCrushing() if struts else ShellCrushing()
            r, slower = run_slow_enough(engine, design, recipe, Material.load("house-plastic-1"), **rules, **mesh)
            x, y = curve(r)
            at = np.linspace(0, x[-1], 101)
            row = {"lattice": lattice, "test": test, "recipe": f"{recipe.name} {recipe.version}", "outcome": r.outcome,
                   "reason": r.reason, "slower": bool(slower), "seconds": round(time.perf_counter() - began),
                   "strain_reached": round(float(x[-1]), 4), "strain": [round(float(v), 5) for v in at],
                   "stress_MPa": [float(f"{v:.5g}") for v in np.interp(at, x, y)]}  # fmt: skip
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print({k: v for k, v in row.items() if k not in ("strain", "stress_MPa")}, flush=True)


def read(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def report(lines: pathlib.Path) -> None:
    found = {(r["lattice"], r["test"]): r for r in read(lines)}
    print("| Lattice | Highest stress up to 15% strain, endless | Sample | Energy up to 50% strain, endless | Sample |")
    print("| --- | --- | --- | --- | --- |")
    for lattice, name in LATTICES.items():
        peak, energy = [], []
        for test in TESTS:
            x, y = (np.array(found[lattice, test][k]) for k in ("strain", "stress_MPa"))
            peak.append(y[x <= 0.15].max())
            energy.append(np.trapezoid(y, x))
        more = [f"{100 * (b / a - 1):+.0f}%".replace("-", "−") for a, b in (peak, energy)]
        print(f"| {name} | {peak[0]:.2f} MPa | {peak[1]:.2f} MPa ({more[0]}) | {energy[0]:.3f} MJ/m³ "
              f"| {energy[1]:.3f} MJ/m³ ({more[1]}) |")  # fmt: skip


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]](pathlib.Path(sys.argv[2]))
