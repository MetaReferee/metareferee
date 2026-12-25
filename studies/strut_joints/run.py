"""How stiff are the joints of a lattice? This study compares beams with much finer methods.

    python run.py stiffness --lattice kelvin --density 0.1      beams against small cubes, before anything yields
    python run.py crush --lattice honeycomb --density 0.1       beams against small elements in a whole crushing test
    python run.py report out --lines saved.txt                  makes the tables from the printed lines

Each run prints one line that begins with RESULT. README.md explains the question and the answer.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import time

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.engines.blocks import BlockStiffness
from metareferee.engines.interface import get_engine
from metareferee.geometry.library import textbook
from metareferee.metrics.curves import curve_error

SHARES = (0.0, 0.25, 0.5, 0.75, 1.0)
"""Tried stiff shares of the piece of a strut that lies inside of a joint. The recipe uses 0.55."""
GRIDS = (64, 96, 144)
STRAIN = np.linspace(0, 0.4, 81)


def slender(design) -> float:
    """Length of the shortest strut, divided by its diameter."""
    s = design.shape
    return float((np.linalg.norm(s.vectors_mm(design.cell_mm), axis=1) / (2 * s.radius_mm)).min())


def beams(design, material: Material, share: float, **options):
    recipe = Recipe.load("crush-struts-3d")
    if design.dim == 2:
        options = {"cells": [2, 2]} | options
    return get_engine("strut-crush").run(design, recipe, material, rigid_joints=share, **options)


def stiffness(a: argparse.Namespace) -> None:
    """Resistance along the load as a share of the solid, from small cubes and from beams with stiff joints."""
    design, solid = textbook(a.lattice, density=a.density), Material.load("house-plastic-1")
    young = solid.small_strain[0]
    row = {"part": "stiffness", "lattice": a.lattice, "density": a.density, "slenderness": slender(design)}
    for n in GRIDS:
        r = BlockStiffness().run(design, Recipe.load("stiffness"), solid, grid=n)
        row[f"cubes {n}"] = float(1 / np.linalg.inv(r.stiffness_MPa)[-4, -4]) / young
    # the error of cubes falls with the square of their size, so two grids show where it would end
    last, before = row[f"cubes {GRIDS[-1]}"], row[f"cubes {GRIDS[-2]}"]
    row["limit"] = last + (last - before) / ((GRIDS[-1] / GRIDS[-2]) ** 2 - 1)
    for share in SHARES:
        r = beams(design, solid, share, strain=1e-3, cells=[1, 1, 1], speed=2e-4, swings_before_buckling=0)
        x, y = r.history["strain"], r.history["stress_MPa"]
        row[f"share {share}"] = float((x @ y) / (x @ x)) / young
    print("RESULT " + json.dumps(row), flush=True)


def crush(a: argparse.Namespace) -> None:
    """A whole crushing test of a plane lattice with six small elements across each wall, and with beams."""
    design, solid = textbook(a.lattice, density=a.density, cell_mm=1.0), Material.load(a.material)
    began = time.perf_counter()
    r = get_engine("native-crush").run(design, Recipe.load("crush-cell-2d"), solid, across=6, strain=0.42)
    row = {"part": "crush", "lattice": a.lattice, "density": a.density, "material": a.material,
           "slenderness": slender(design), "seconds": round(time.perf_counter() - began),
           "elements": np.interp(STRAIN, r.history["strain"], r.history["stress_MPa"]).round(5).tolist()}  # fmt: skip
    for share in (0.0, 0.55, 1.0):
        began = time.perf_counter()
        b = beams(design, solid, share, strain=0.42)
        if b.outcome != "completed":
            row[f"share {share}"] = b.reason
            continue
        row[f"share {share}"] = np.interp(STRAIN, b.history["strain"], b.history["stress_MPa"]).round(5).tolist()
        row[f"seconds {share}"] = round(time.perf_counter() - began, 1)
    print("RESULT " + json.dumps(row), flush=True)


def report(a: argparse.Namespace) -> None:
    rows = [json.loads(t[7:]) for t in pathlib.Path(a.lines).read_text().splitlines() if t.startswith("RESULT ")]
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    first = sorted((r for r in rows if r["part"] == "stiffness"), key=lambda r: (r["lattice"], r["density"]))
    if first:
        with (out / "stiffness.csv").open("w", newline="") as f:
            table = csv.DictWriter(f, [k for k in first[0] if k != "part"], extrasaction="ignore")
            table.writeheader()
            table.writerows({k: f"{v:.5g}" if isinstance(v, float) else v for k, v in r.items()} for r in first)
        for r in first:
            shares = [r[f"share {s}"] / r["limit"] - 1 for s in SHARES]
            best = np.interp(0, shares, SHARES)
            print(f"{r['lattice']:14s} {r['density']:.2f} L/D {r['slenderness']:5.1f} best share {best:.2f} "
                  + " ".join(f"{e:+.1%}" for e in shares)
                  + f", with 0.55: {np.interp(0.55, SHARES, shares):+.1%}")  # fmt: skip
    second = sorted((r for r in rows if r["part"] == "crush"), key=lambda r: (r["lattice"], r["density"]))
    if second:
        with (out / "curves.csv").open("w", newline="") as f:
            table = csv.writer(f)
            table.writerow(["lattice", "density", "material", "method", "seconds", *(f"{x:.3f}" for x in STRAIN)])
            for r in second:
                head = [r["lattice"], r["density"], r["material"]]
                table.writerow([*head, "small elements", r["seconds"], *r["elements"]])
                for s in (0.0, 0.55, 1.0):
                    if isinstance(r[f"share {s}"], list):
                        table.writerow([*head, f"beams, stiff share {s}", r[f"seconds {s}"], *r[f"share {s}"]])
        for r in second:
            y = np.array(r["elements"])
            words = []
            for s in (0.0, 0.55, 1.0):
                found = r[f"share {s}"]
                if isinstance(found, list):
                    found = f"{curve_error(np.array(found), y):.3f} in {r[f'seconds {s}']} s"
                words.append(f"{s}: {found}")
            print(f"{r['lattice']} {r['density']} {r['material']}: {r['seconds']} s, beams: " + ", ".join(words))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    for name, act in (("stiffness", stiffness), ("crush", crush)):
        c = sub.add_parser(name)
        c.add_argument("--lattice", required=True)
        c.add_argument("--density", type=float, required=True)
        c.add_argument("--material", default="house-plastic-1")
        c.set_defaults(act=act)
    c = sub.add_parser("report")
    c.add_argument("out")
    c.add_argument("--lines", required=True)
    c.set_defaults(act=report)
    a = p.parse_args()
    a.act(a)


if __name__ == "__main__":
    main()
