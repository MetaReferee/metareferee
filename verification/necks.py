"""How often does a plane cell have a neck that is narrower than its thinnest wall, and does it spoil the curve?

    python verification/necks.py measure              the 4,998 cells of the data set MR-2D, about ten minutes
    python verification/necks.py crush --part 1/8     crushes some of these cells with four meshes
    python verification/necks.py report LINES         puts the printed lines together

`thinnest` rolls a ball through the solid, and it can miss a neck that is shorter than about four pixels.
`narrowest_neck` shaves the solid until something breaks. The first command compares both for every cell of MR-2D,
writes the table necks.csv, and counts the cells whose neck is clearly narrower.

The mesh of the official test depends on the thinnest wall, so a very narrow neck is only one or two elements wide.
The second command crushes eight cells with such a neck, and eight cells without one, with 53, 80, 120 and 160 elements
along the cell. The official test uses 53 and 80. If necks spoil the curves, the first group must depend more on the
mesh.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import time
from dataclasses import replace

import numpy as np

from metareferee.checks.printability import narrowest_neck, thinnest
from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Grid
from metareferee.engines.interface import get_engine
from metareferee.geometry.families import family_cell
from metareferee.metrics.curves import curve_error

HERE = pathlib.Path(__file__).resolve().parent
PIXELS, AROUND, SEED, CELLS = 96, (True, True), 20261227, 8
MESHES = (4, 6, 9, 12)
"""Elements across the thinnest wall. With the rules of the recipe, this means 53, 80, 120 and 160 along the cell."""
STRAIN = np.linspace(0, 0.5, 101)


def pictures() -> dict[tuple[str, int], np.ndarray]:
    """The solid pixels of every cell of the data set."""
    with np.load(HERE.parent / "datasets/mr_2d/house-plastic-1.npz", allow_pickle=False) as f:
        solid = np.unpackbits(f["picture"], axis=1).reshape(-1, PIXELS, PIXELS).astype(bool)
        return dict(zip(zip(f["family"].tolist(), f["number"].tolist()), solid))


def measure(_: argparse.Namespace) -> None:
    rows = []
    for (family, number), solid in pictures().items():
        wall, neck = (found(solid, np.ones(2), AROUND) for found in (thinnest, narrowest_neck))
        rows.append({"family": family, "number": number, "wall_pixels": round(wall, 2), "neck_pixels": round(neck, 2)})
    with (HERE / "necks.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    wall, neck = (np.array([r[k] for r in rows]) for k in ("wall_pixels", "neck_pixels"))
    print(len(rows), "cells, thinnest wall of the middle cell:", np.median(wall), "pixels")
    for less in (1.0, 2.0, 3.0):
        print(f"the neck is more than {less} pixels narrower than the thinnest wall:", int((neck < wall - less).sum()))
    for most in (3, 4, 6):
        print(f"the neck is at most {most} pixels wide:", int((neck <= most).sum()))


def chosen() -> list[tuple[str, str, int]]:
    """Eight cells with a neck of at most 3 pixels, and eight cells without any narrow neck."""
    groups: dict[str, list[tuple[str, int]]] = {"neck": [], "no neck": []}
    with (HERE / "necks.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            wall, neck = float(r["wall_pixels"]), float(r["neck_pixels"])
            if neck <= 3 or neck > max(8, wall - 1):
                groups["neck" if neck <= 3 else "no neck"].append((r["family"], int(r["number"])))
    rng = np.random.default_rng(SEED)
    return [
        (kind, *some[k]) for kind, some in groups.items() for k in sorted(rng.choice(len(some), CELLS, replace=False))
    ]


def crush(a: argparse.Namespace) -> None:
    part, parts = map(int, a.part.split("/"))
    solid, recipe, shapes = Material.load("house-plastic-1"), Recipe.load("crush-cell-2d"), pictures()
    for kind, family, number in chosen()[part - 1 :: parts]:
        design = replace(family_cell(family, number), shape=Grid(shapes[family, number]))
        for across in MESHES:
            began = time.perf_counter()
            r = get_engine("native-crush").run(design, recipe, solid, cells=[1, 1], strain=0.5, across=across)
            x, y = r.history["strain"], r.history["stress_MPa"]
            row = {"kind": kind, "family": family, "number": number, "across": across, "outcome": r.outcome,
                   "reason": r.reason[:200], "element_mm": r.health.get("element_mm"),
                   "seconds": round(time.perf_counter() - began),
                   "stress_MPa": np.interp(STRAIN[STRAIN <= x[-1] + 1e-4], x, y).round(5).tolist()}  # fmt: skip
            print("RESULT " + json.dumps(row), flush=True)


def report(a: argparse.Namespace) -> None:
    text = pathlib.Path(a.lines).read_text(encoding="utf-8").splitlines()
    rows = [json.loads(t[t.index("{") :]) for t in text if "RESULT {" in t]
    curves = {(r["kind"], r["family"], r["number"], r["across"]): np.array(r["stress_MPa"]) for r in rows}
    for kind in ("neck", "no neck"):
        for across in MESHES[:-1]:
            gap = []
            for name in sorted({k[:3] for k in curves if k[0] == kind}):
                y, z = curves.get((*name, across)), curves.get((*name, MESHES[-1]))
                if y is not None and z is not None:
                    n = min(len(y), len(z))
                    gap.append(curve_error(y[:n], z[:n]))
            if gap:
                text = f"{kind}: {across} against {MESHES[-1]} elements across, {len(gap)} cells"
                print(f"{text}, middle {np.median(gap):.1%}, largest {max(gap):.1%}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    sub.add_parser("measure").set_defaults(act=measure)
    c = sub.add_parser("crush")
    c.add_argument("--part", default="1/1")
    c.set_defaults(act=crush)
    c = sub.add_parser("report")
    c.add_argument("lines")
    c.set_defaults(act=report)
    a = p.parse_args()
    a.act(a)


if __name__ == "__main__":
    main()
