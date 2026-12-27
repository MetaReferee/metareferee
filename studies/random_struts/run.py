"""How far is the quick test for lattices of struts from a much finer calculation? PLAN.md says what is compared.

    python studies/random_struts/run.py chosen                          the 48 lattices, in two sets
    python studies/random_struts/run.py crush --part 1/12               a twelfth of them: beams and small bricks
    python studies/random_struts/run.py report OUT --lines saved.txt    tables from the printed lines
    python studies/random_struts/run.py candidates --set A --part 1/2   the quick test alone, with other joint rules
    python studies/random_struts/run.py choose OUT --lines saved.txt --candidates others.txt    which rules are best?

Each curve is printed in one line that begins with RESULT.
"""

from __future__ import annotations

import argparse
import collections
import csv
import importlib.util
import itertools
import json
import pathlib
import time
from dataclasses import replace

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.engines.frames import first_pattern
from metareferee.engines.interface import get_engine
from metareferee.engines.native.engine import slow_start
from metareferee.engines.native.solids import SolidCrush, SolidSettings
from metareferee.engines.native.struts import StrutCrush, StrutSettings
from metareferee.geometry.bricks import brick_mesh
from metareferee.geometry.struts import normalise
from metareferee.geometry.trusses import TRUSS_FAMILIES, truss_cell
from metareferee.metrics.curves import curve_error

ROOT = pathlib.Path(__file__).resolve().parents[2]
SEED, GROUPS, SETS = 20261228, 12, ("A", "B")
ALONG = (4, 6, 9, 12)
"""Beams along the shortest strut."""
ACROSS, STRAIN = 5, np.linspace(0, 0.5, 101)
CORNERS = (0.5, 0.7, 0.85, 0.0)
"""Candidates for the moment at which two struts of the same joint touch (PLAN.md, addition)."""


def older(name: str):
    """The program of another study."""
    spec = importlib.util.spec_from_file_location(name, ROOT / f"studies/{name}/run.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def chosen() -> list[tuple[str, str, int, float]]:
    """Set, family, number and true share of solid of all lattices."""
    folder, rng, out = ROOT / "datasets/mr_truss", np.random.default_rng(SEED), []
    test = json.loads((folder / "split.json").read_text(encoding="utf-8"))["test"]
    with np.load(folder / "house-plastic-1.npz", allow_pickle=False) as f:
        share = dict(zip(zip(f["family"].tolist(), f["number"].tolist()), f["true_solid_share"].tolist()))
    for family in TRUSS_FAMILIES:
        order = sorted(test[family], key=lambda n: (share[family, n], n))
        for group in np.array_split(np.array(order), GROUPS):
            picked = rng.choice(group, len(SETS), replace=False).tolist()
            out += [(which, family, n, round(share[family, n], 5)) for which, n in zip(SETS, picked)]
    return sorted(out)


def show(row: dict) -> None:
    print("RESULT " + json.dumps(row), flush=True)


def crush(a: argparse.Namespace) -> None:
    part, parts = map(int, a.part.split("/"))
    solid, recipe = Material.load("house-plastic-1"), Recipe.load("crush-struts-3d")
    rules, flaw, moved_like = recipe.settings, recipe.settings["flaw"], older("strut_joints").moved_like
    for which, family, number, share in chosen()[part - 1 :: parts]:
        design = truss_cell(family, number, cell_mm=1.0)
        about = {"set": which, "family": family, "number": number, "true_solid_share": share}
        slow = (0.0, 0.0)
        for along in ALONG:
            began = time.perf_counter()
            r = get_engine("strut-crush").run(design, recipe, solid, cells=[1, 1, 1], strain=0.5, along=along)
            row = about | {"method": f"{along} beams", "outcome": r.outcome, "reason": r.reason}
            if len(r.history.get("strain", ())) > 2:
                x, y, h = r.history["strain"], r.history["stress_MPa"], r.health
                slow = slow_start({k: h[k] for k in ("buckling_strain", "buckling_period") if k in h}, rules)
                touch = r.history["contact"] > 1e-6 * r.history["work"].max()
                row |= {"strain_reached": round(float(x[-1]), 5), "seconds": round(time.perf_counter() - began, 1),
                        "energy_account_error": float(f"{h['energy_account_error']:.3g}"),
                        "length_over_diameter": round(h["length_over_diameter"], 3),
                        "touch": round(float(x[np.argmax(touch)]), 4) if touch.any() else 1.0,
                        "stress_MPa": np.interp(STRAIN[STRAIN <= x[-1] + 1e-4], x, y).round(6).tolist()}  # fmt: skip
            show(row)
        # the bricks get the same flaw as the beams: every point moves like the closest strut
        began, along, shape = time.perf_counter(), rules["elements_along_strut"][-1], normalise(design.shape)
        settings = StrutSettings(
            seed=flaw["seed"], bow=flaw["share_of_wall"], pattern=flaw["buckling_share_of_wall"],
            rigid=rules["rigid_joints"], fewest=along, most=4 * along, longest=7.5 / along,
        )  # fmt: skip
        pattern = first_pattern(shape, np.ones(3), *solid.small_strain, free_sides=True, seed=flaw["seed"])
        bent = StrutCrush(shape, np.ones(3), solid, settings, pattern=pattern)
        straight = StrutCrush(shape, np.ones(3), solid, replace(settings, bow=0.0, pattern=0.0))
        thick = 2 * float(design.shape.radius_mm.min())
        for across in a.across:
            mesh = brick_mesh(design, int(np.ceil(across / thick)))
            mesh = replace(mesh, nodes=mesh.nodes + moved_like(bent, straight, mesh.nodes))
            s = SolidSettings(strain=0.5, speed=a.speed, friction=rules["friction"], flaw=0.0)
            r = SolidCrush(mesh, thick, solid, s, slow, threads=a.threads).run(3600 * a.hours)
            x, touch = r.history["strain"], r.history["contact"] > 1e-6 * r.history["work"].max()
            show(about | {
                "method": f"{across:g} bricks", "outcome": r.outcome, "reason": r.reason, "bricks": len(mesh.bricks),
                "solid_share_of_bricks": round(float(mesh.volumes.sum()), 5), "strain_reached": round(float(x[-1]), 5),
                "seconds": round(time.perf_counter() - began, 1),
                "health": {k: float(f"{v:.4g}") for k, v in r.health.items()},
                "touch": round(float(x[np.argmax(touch)]), 4) if touch.any() else 1.0,
                "stress_MPa": np.interp(STRAIN[STRAIN <= x[-1] + 1e-4], x, r.history["stress_MPa"]).round(6).tolist(),
            })  # fmt: skip


def candidates(a: argparse.Namespace) -> None:
    """The quick test with every combination of the candidates."""
    part, parts = map(int, a.part.split("/"))
    solid, recipe = Material.load("house-plastic-1"), Recipe.load("crush-struts-3d")
    some = [c for c in chosen() if c[0] == a.set][part - 1 :: parts]
    for root, twist, corner in itertools.product(a.root, a.twist, a.corner):
        for which, family, number, _ in some:
            design = truss_cell(family, number, cell_mm=1.0)
            for along in a.along:
                began = time.perf_counter()
                rules = {"along": along, "root": root, "twist": bool(twist), "corner": corner}
                r = get_engine("strut-crush").run(design, recipe, solid, cells=[1, 1, 1], strain=0.5, **rules)
                row = {"set": which, "family": family, "number": number, "root": root, "twist": twist, "corner": corner,
                       "along": along, "outcome": r.outcome}  # fmt: skip
                if len(r.history.get("strain", ())) > 2:
                    x, y = r.history["strain"], r.history["stress_MPa"]
                    row |= {"seconds": round(time.perf_counter() - began, 1),
                            "energy_account_error": float(f"{r.health['energy_account_error']:.3g}"),
                            "stress_MPa": np.interp(STRAIN[STRAIN <= x[-1] + 1e-4], x, y).round(6).tolist(),
                            }  # fmt: skip
                show(row)


def lines(path: str) -> list[dict]:
    return [
        json.loads(s[7:]) for s in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if s[:7] == "RESULT "
    ]


def choose(a: argparse.Namespace) -> None:
    """The distance of every combination from the bricks, for the lattices of one set."""
    truth = {
        (r["family"], r["number"]): r for r in lines(a.lines) if r["set"] == a.set and r["method"] == f"{ACROSS} bricks"
    }
    truth = {k: r for k, r in truth.items() if r["strain_reached"] >= 0.2}
    rows, table = [], collections.defaultdict(list)
    for r in lines(a.candidates):
        fine = truth.get((r["family"], r["number"]))
        if r["set"] != a.set or fine is None:
            continue
        y, z = np.array(fine["stress_MPa"]), np.array(r.get("stress_MPa", ()))
        n = min(len(y), len(z))
        whole = r["outcome"] == "completed" and n > 2
        distance = curve_error(z[:n], y[:n]) if whole else 1.0
        at = STRAIN[:n] <= 0.4 + 1e-9
        energy = np.trapezoid(z[:n][at]) / np.trapezoid(y[:n][at]) if whole else np.nan
        key = {k: r[k] for k in ("root", "twist", "corner", "along")}
        rows.append({"family": r["family"], "number": r["number"], **key, "distance": round(distance, 4),
                     "energy": round(float(energy), 4), "seconds": r.get("seconds", "")})  # fmt: skip
        table[tuple(key.values())].append((distance, energy, r.get("seconds", np.nan)))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"candidates_{a.set}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(len(truth), "lattices of set", a.set, "with a fine calculation")
    print(
        "root twist corner beams | lattices, distance: middle, nine of ten, largest | energy: middle, range | seconds"
    )
    for key, values in sorted(table.items(), key=lambda item: np.median([v[0] for v in item[1]])):
        d, e, s = np.array(values, float).T
        print(f"{key[0]:4} {key[1]:4} {key[2]:6} {key[3]:5} | {len(d):3}", end=" ")
        print(f"{np.median(d):6.1%} {np.quantile(d, 0.9):6.1%} {d.max():6.1%}", end=" | ")
        print(f"{np.nanmedian(e):.2f} {np.nanmin(e):.2f} to {np.nanmax(e):.2f} | {np.nanmedian(s):.0f}")


def report(a: argparse.Namespace) -> None:
    found = {(r["set"], r["family"], r["number"], r["method"]): r for r in lines(a.lines)}
    out, rows = pathlib.Path(a.out), []
    out.mkdir(parents=True, exist_ok=True)
    truth = f"{ACROSS} bricks"
    for which, family, number, share in chosen():
        fine = found.get((which, family, number, truth))
        if fine is None or fine["strain_reached"] < 0.2:
            print("missing:", which, family, number, "" if fine is None else fine["reason"])
            continue
        y = np.array(fine["stress_MPa"])
        row = {"set": which, "family": family, "number": number, "true_solid_share": share, "bricks": fine["bricks"],
               "strain_reached": fine["strain_reached"], "minutes_bricks": round(fine["seconds"] / 60, 1),
               "touch_bricks": fine["touch"]}  # fmt: skip
        for along in ALONG:
            quick = found.get((which, family, number, f"{along} beams"), {"outcome": "missing"})
            row["length_over_diameter"] = quick.get("length_over_diameter", row.get("length_over_diameter", ""))
            z = np.array(quick.get("stress_MPa", ()))
            n = min(len(z), len(y))
            whole = quick["outcome"] == "completed" and n > 2
            at = STRAIN[:n] <= 0.4 + 1e-9
            row[f"distance_{along}"] = round(curve_error(z[:n], y[:n]), 4) if whole else 1.0
            before = STRAIN[:n] < min(fine["touch"], quick.get("touch", 1.0))
            for name, some in (("before", before), ("behind", ~before)):
                enough = whole and some.sum() > 3
                row[f"{name}_contact_{along}"] = round(curve_error(z[:n][some], y[:n][some]), 4) if enough else ""
            energy = [float(np.trapezoid(v[:n][at], STRAIN[:n][at])) for v in (z, y)] if whole else [0.0, 1.0]
            row[f"energy_{along}"] = round(energy[0] / energy[1], 4) if whole else ""
        rows.append(row)
    fields = list(max(rows, key=len))
    with (out / "distances.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with (out / "curves.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["set", "family", "number", "method", *(f"{x:.3f}" for x in STRAIN)])
        for k, r in sorted(found.items()):
            w.writerow([*k, *r.get("stress_MPa", ())])
    for which in SETS if a.both else SETS[:1]:
        some = [r for r in rows if r["set"] == which]
        for along in ALONG:
            v = np.array([r[f"distance_{along}"] for r in some])
            print(f"set {which}, {along} beams: {len(v)} lattices, middle {np.median(v):.1%}, ", end="")
            print(f"nine of ten below {np.quantile(v, 0.9):.1%}, largest {v.max():.1%}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    c = sub.add_parser("chosen")
    c.set_defaults(act=lambda a: print("\n".join(" ".join(map(str, r)) for r in chosen())))
    c = sub.add_parser("crush")
    c.add_argument("--part", default="1/1")
    c.add_argument("--across", type=float, nargs="+", default=[ACROSS], help="bricks across each strut")
    c.add_argument("--speed", type=float, default=2e-3, help="as in crush-solids-3d")
    c.add_argument("--threads", type=int, default=4)
    c.add_argument("--hours", type=float, default=1.25, help="longest time for the bricks of one lattice")
    c.set_defaults(act=crush)
    c = sub.add_parser("report")
    c.add_argument("out")
    c.add_argument("--lines", required=True)
    c.add_argument("--both", action="store_true", help="also set B, which is used only once, at the end")
    c.set_defaults(act=report)
    c = sub.add_parser("candidates")
    c.add_argument("--set", choices=SETS, default="A")
    c.add_argument("--part", default="1/1")
    c.add_argument("--root", type=float, nargs="+", default=[0.6])
    c.add_argument("--twist", type=int, nargs="+", default=[1])
    c.add_argument("--corner", type=float, nargs="+", default=CORNERS)
    c.add_argument("--along", type=int, nargs="+", default=ALONG)
    c.set_defaults(act=candidates)
    c = sub.add_parser("choose")
    c.add_argument("out")
    c.add_argument("--set", choices=SETS, default="A")
    c.add_argument("--lines", required=True)
    c.add_argument("--candidates", required=True)
    c.set_defaults(act=choose)
    a = p.parse_args()
    a.act(a)


if __name__ == "__main__":
    main()
