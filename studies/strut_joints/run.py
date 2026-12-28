"""How stiff are the joints of a lattice? This study compares beams with much finer methods.

    python run.py stiffness --lattice kelvin --density 0.1      beams against small cubes, before anything yields
    python run.py exact                                         the same stiffness from an exact drawing of the struts
    python run.py crush --lattice honeycomb --density 0.1       beams against small elements in a whole crushing test
    python run.py space --lattice octet --density 0.1           beams against small bricks for a lattice in space
    python run.py report out --lines saved.txt                  makes the tables from the printed lines
    python run.py rules out                                     beams with other rules against the bricks in this table

Each run prints one line that begins with RESULT. README.md explains the question and the answer.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import pathlib
import sys
import time
from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree

from metareferee.core.cards_in import Material, Recipe
from metareferee.engines.blocks import BlockStiffness
from metareferee.engines.frames import first_pattern
from metareferee.engines.interface import get_engine
from metareferee.engines.native.engine import slow_start
from metareferee.engines.native.lattice import OLDER_JOINTS
from metareferee.engines.native.solids import SolidCrush, SolidSettings
from metareferee.engines.native.struts import StrutCrush, StrutSettings
from metareferee.geometry.bricks import brick_mesh
from metareferee.geometry.library import textbook
from metareferee.geometry.raster import relative_density
from metareferee.geometry.struts import normalise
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
    options = {"along": 9} | OLDER_JOINTS | {"rigid_joints": share} | options
    return get_engine("strut-crush").run(design, recipe, material, **options)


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


def exact(a: argparse.Namespace) -> None:
    """The stiffness of all lattices from an exact drawing that is filled with curved tetrahedra. It needs gmsh."""
    sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "verification"))
    import exact_struts

    exact_struts.POISSON = Material.load("house-plastic-1").small_strain[1]
    for lattice, density in itertools.product(("body-centred", "kelvin", "octet", "simple-cubic"), (0.03, 0.06, 0.1)):
        lines, radius = exact_struts.eighth(textbook(lattice, density=density, cell_mm=1.0))
        row = {"part": "exact", "lattice": lattice, "density": density}
        for size in a.sizes:
            x, elements, _ = exact_struts.tetrahedra(lines, radius, size)
            row["exact"], row["tetrahedra"] = exact_struts.stiffness_of_an_eighth(x, elements), len(elements)
            print("RESULT " + json.dumps(row | {"size": size}), flush=True)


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


def moved_like(beams: StrutCrush, straight: StrutCrush, x: np.ndarray) -> np.ndarray:
    """Movement of any point x of the solid, if it follows the closest strut from its straight to its flawed shape."""
    u, size = beams.x0 - straight.x0, straight.size0
    a, b = straight.x0[straight.a], straight.x0[straight.b] + straight.shift * size
    steps = np.array(list(itertools.product((-1, 0, 1), repeat=3))) * size
    start, end = (np.concatenate([p + s for s in steps]) for p in (a, b))
    one, two = np.tile(u[straight.a], (27, 1)), np.tile(u[straight.b], (27, 1))
    _, near = cKDTree((start + end) / 2).query(x, k=12)
    way, off = end[near] - start[near], x[:, None] - start[near]
    t = np.clip((off * way).sum(2) / (way**2).sum(2), 0, 1)[..., None]
    best = np.argmin(np.linalg.norm(off - t * way, axis=2), axis=1)
    rows = np.arange(len(x))
    k, t = near[rows, best], t[rows, best]
    return (1 - t) * one[k] + t * two[k]


def space(a: argparse.Namespace) -> None:
    """One repeating cell of a lattice in space, crushed with beams and with small bricks. Both have the same flaw."""
    design, solid = textbook(a.lattice, density=a.density, cell_mm=1.0), Material.load(a.material)
    recipe, began = Recipe.load("crush-struts-3d"), time.perf_counter()
    rules = recipe.settings | {"cells": [1, 1, 1], "strain": 0.42}
    options = {"cells": [1, 1, 1], "strain": 0.42, "along": 9} | OLDER_JOINTS
    b = get_engine("strut-crush").run(design, recipe, solid, **options)
    row = {"part": "space", "lattice": a.lattice, "density": a.density, "material": a.material,
           "slenderness": slender(design), "seconds beams": round(time.perf_counter() - began, 1),
           "beams": np.interp(STRAIN, b.history["strain"], b.history["stress_MPa"]).round(5).tolist()}  # fmt: skip
    # the same flaw for the bricks: every point moves like the closest strut
    along, flaw, shape = 9, rules["flaw"], normalise(design.shape)
    settings = StrutSettings(seed=flaw["seed"], bow=flaw["share_of_wall"], rigid=options["rigid_joints"], fewest=along,
                             pattern=flaw["buckling_share_of_wall"], most=4 * along, longest=7.5 / along)  # fmt: skip
    young, poisson = solid.small_strain
    pattern = first_pattern(shape, np.ones(3), young, poisson, free_sides=True, seed=flaw["seed"])
    bent = StrutCrush(shape, np.ones(3), solid, settings, pattern=pattern)
    straight = StrutCrush(shape, np.ones(3), solid, replace(settings, bow=0.0, pattern=0.0))
    slow = slow_start({k: b.health[k] for k in ("buckling_strain", "buckling_period") if k in b.health}, rules)
    thick = 2 * float(design.shape.radius_mm.min())
    for across in a.across:
        began, n = time.perf_counter(), int(np.ceil(across / thick))
        mesh = brick_mesh(design, n)
        mesh = replace(mesh, nodes=mesh.nodes + moved_like(bent, straight, mesh.nodes))
        s = SolidSettings(strain=0.42, speed=rules["speed"], friction=rules["friction"], flaw=0.0)
        r = SolidCrush(mesh, thick, solid, s, slow, threads=a.threads).run(3600 * a.hours)
        end = float(r.history["strain"][-1])
        curve = np.interp(STRAIN, r.history["strain"], r.history["stress_MPa"]).round(5)
        print("RESULT " + json.dumps(row | {
            "across": across, "bricks along the cell": n, "bricks": len(mesh.bricks), "outcome": r.outcome,
            "solid share": round(float(mesh.volumes.sum()), 5), "solid share of the beams": b.health["solid_share"],
            "seconds bricks": round(time.perf_counter() - began), "strain_reached": round(end, 4),
            "health": {k: float(f"{v:.4g}") for k, v in r.health.items()},
            "stress of the bricks": curve[STRAIN <= end + 1e-9].tolist(),
        }), flush=True)  # fmt: skip


RULES: dict[str, dict] = {
    "recipe 0.4": {},
    "contact": {"corner": 0.5},
    "contact and fold": {"corner": 0.5, "root": 0.7, "fold": 1.75},
    "all three": {"corner": 0.5, "root": 0.7, "fold": 1.75, "twist": True},
}
"""The better rules one after the other: when struts of a joint touch, where they fold, and how twisted ones yield."""


def rules(a: argparse.Namespace) -> None:
    """Beams with several rules against the finest bricks of each lattice. This takes some minutes."""
    out, fine, solid = pathlib.Path(a.out), {}, Material.load("house-plastic-1")
    with (out / "space_curves.csv").open(newline="", encoding="utf-8") as f:
        for row in list(csv.reader(f))[1:]:
            if "bricks" in row[2]:
                across, y = float(row[2].split()[0]), np.array([float(v) for v in row[3:] if v])
                key = row[0], float(row[1])
                if key not in fine or (across > fine[key][0] and len(y) > 0.6 * len(fine[key][1])):
                    fine[key] = across, y
    table, curves = [], []
    for (lattice, density), (across, y) in sorted(fine.items()):
        design = textbook(lattice, density=density, cell_mm=1.0)
        if slender(design) < 4:  # the recipe refuses such short struts
            continue
        for name, options in RULES.items():
            for along in (6, 9):
                r = get_engine("strut-crush").run(design, Recipe.load("crush-struts-3d"), solid, cells=[1, 1, 1],
                                                  strain=0.42, along=along, **OLDER_JOINTS | options)  # fmt: skip
                n, whole = len(y), r.outcome == "completed"
                z = (
                    np.interp(STRAIN, r.history["strain"], r.history["stress_MPa"])
                    if whole
                    else np.full(len(STRAIN), np.nan)
                )
                table.append({
                    "lattice": lattice, "density": density, "length_over_diameter": round(slender(design), 2),
                    "bricks_across_strut": across, "compared_until": float(STRAIN[n - 1]), "rules": name,
                    "beams": along,
                    "curve_error": round(float(curve_error(z[:n], y)), 4) if whole else "",
                    "energy": round(float(np.trapezoid(z[:n]) / np.trapezoid(y)), 3) if whole else "",
                })  # fmt: skip
                curves.append([lattice, density, f"{name}, {along} beams", *z.round(5)])
        print(
            lattice, density, " ".join(f"{r['rules']} {r['beams']}: {r['curve_error']}" for r in table[-8:]), flush=True
        )
    with (out / "rules.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(table[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    with (out / "rules_curves.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["lattice", "density", "method", *(f"{x:.3f}" for x in STRAIN)])
        w.writerows(curves)


def report(a: argparse.Namespace) -> None:
    rows = [json.loads(t[7:]) for t in pathlib.Path(a.lines).read_text().splitlines() if t.startswith("RESULT ")]
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    first = sorted((r for r in rows if r["part"] == "stiffness"), key=lambda r: (r["lattice"], r["density"]))
    fine = {
        (r["lattice"], r["density"]): r["exact"] for r in rows if r["part"] == "exact"
    }  # the last one is the finest
    if fine and not first:  # the exact drawings can be added to a table that exists
        with (out / "stiffness.csv").open(newline="") as f:
            first = [{k: v if k == "lattice" else float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    if first:
        first = [r | {"exact": fine[r["lattice"], r["density"]]} if fine else r for r in first]
        with (out / "stiffness.csv").open("w", newline="") as f:
            table = csv.DictWriter(f, [k for k in first[0] if k != "part"], extrasaction="ignore")
            table.writeheader()
            table.writerows({k: f"{v:.5g}" if isinstance(v, float) else v for k, v in r.items()} for r in first)
        for r in first:
            shares = [r[f"share {s}"] / r.get("exact", r["limit"]) - 1 for s in SHARES]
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
    third = sorted((r for r in rows if r["part"] == "space"), key=lambda r: (r["lattice"], r["density"], r["across"]))
    if third:
        table, curves = [], []
        for r in third:
            beam, brick = np.array(r["beams"]), np.array(r["stress of the bricks"])
            n = min(len(beam), len(brick))
            exact = relative_density(textbook(r["lattice"], density=r["density"], cell_mm=1.0), 400)
            table.append({
                "lattice": r["lattice"], "density": r["density"], "length_over_diameter": round(r["slenderness"], 2),
                "solid_share": round(float(exact), 4), "bricks_across_strut": r["across"], "bricks": r["bricks"],
                "solid_share_of_bricks": r["solid share"], "seconds_bricks": r["seconds bricks"],
                "seconds_beams": r["seconds beams"], "strain_reached": r["strain_reached"],
                "stress_at_2_percent": round(float(beam[4] / brick[4]), 3),
                "energy": round(float(np.trapezoid(beam[:n]) / np.trapezoid(brick[:n])), 3),
                "curve_error": round(float(curve_error(beam[:n], brick[:n])), 4),
            })  # fmt: skip
            print({k: v for k, v in table[-1].items() if not k.startswith("seconds")})
            for name, y in (("beams", beam), (f"{r['across']:g} bricks across a strut", brick)):
                curves.append([r["lattice"], r["density"], name, *y])
        with (out / "space.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, list(table[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(table)
        with (out / "space_curves.csv").open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["lattice", "density", "method", *(f"{x:.3f}" for x in STRAIN)])
            w.writerows(row for k, row in enumerate(curves) if row not in curves[:k])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    for name, act in (("stiffness", stiffness), ("crush", crush)):
        c = sub.add_parser(name)
        c.add_argument("--lattice", required=True)
        c.add_argument("--density", type=float, required=True)
        c.add_argument("--material", default="house-plastic-1")
        c.set_defaults(act=act)
    c = sub.add_parser("exact")
    c.add_argument("--sizes", nargs="+", type=float, default=[0.5, 0.3], help="tetrahedra, over the radius of a strut")
    c.set_defaults(act=exact)
    c = sub.add_parser("report")
    c.add_argument("out")
    c.add_argument("--lines", required=True)
    c.set_defaults(act=report)
    c = sub.add_parser("rules")
    c.add_argument("out")
    c.set_defaults(act=rules)
    c = sub.add_parser("space")
    c.add_argument("--lattice", required=True)
    c.add_argument("--density", type=float, required=True)
    c.add_argument("--material", default="house-plastic-1")
    c.add_argument("--across", type=float, nargs="+", default=[6, 9], help="bricks across the thinnest strut")
    c.add_argument("--threads", type=int, default=4)
    c.add_argument("--hours", type=float, default=2.5, help="longest time for each mesh")
    c.set_defaults(act=space)
    a = p.parse_args()
    a.act(a)


if __name__ == "__main__":
    main()
