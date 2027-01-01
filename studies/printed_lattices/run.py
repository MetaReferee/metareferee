"""Real tests of printed lattices, rebuilt on the computer. PLAN.md says what is compared, and why.

    python run.py shapes results                      measure all 30 plastic lattices
    python run.py sample "Gyroid(+)-0.28"             the complete printed cube between two plates
    python run.py endless "Gyroid(+)-0.28"            the official test of the endless lattice, with the same plastic
    python run.py steel re-entrant DRAWING.stl        a plane sample of steel with its end plates
    python run.py collect LINES results               the curves of all finished calculations as a table
    python run.py printers results                    what our check for printers says about the 30 plastic lattices

Each calculation prints one line that begins with RESULT. No measured curve is needed for any of this.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import pathlib
import time
from typing import Any

import numpy as np
from scipy import ndimage, sparse

from metareferee.checks.printability import check_printability
from metareferee.core.cards_in import Material, Printer, Recipe
from metareferee.core.design import Design, Grid
from metareferee.core.result import RawResult
from metareferee.engines.interface import Budget, get_engine
from metareferee.engines.native.bodies import body_mesh, thinnest_part
from metareferee.engines.native.solids import SolidCrush, SolidSettings
from metareferee.geometry.bricks import BrickMesh
from metareferee.geometry.raster import to_grid
from metareferee.readers.surfaces import region_design
from metareferee.tracks.crushing import run_slow_enough

HERE = pathlib.Path(__file__).resolve().parent
ONE = "cos(x) + cos(y) + cos(z)"
TWO = "cos(x)*cos(y) + cos(y)*cos(z) + cos(z)*cos(x)"
THREE = "cos(x)*cos(y)*cos(z)"
ONE_2 = "cos(2*x) + cos(2*y) + cos(2*z)"
TWO_2 = "cos(2*x)*cos(2*y) + cos(2*y)*cos(2*z) + cos(2*z)*cos(2*x)"
EQUATIONS = {  # Table 1 of the paper, apart from the last term of the diamond, see PLAN.md
    "Diamond": "sin(x)*sin(y)*sin(z) + sin(x)*cos(y)*cos(z) + cos(x)*sin(y)*cos(z) + cos(x)*cos(y)*sin(z)",
    "FRD": f"8*{THREE} + cos(2*x)*cos(2*y)*cos(2*z) - ({TWO_2})",
    "Gyroid": "cos(x)*sin(y) + cos(y)*sin(z) + cos(z)*sin(x)",
    "IWP": f"2*({TWO}) - ({ONE_2})",
    "Neovius": f"3*({ONE}) + 4*{THREE}",
    "Octo": f"0.6*({TWO}) - 0.4*({ONE}) + 0.25",
    "PJxs": f"2*(cos(2*x)*cos(y) + cos(2*y)*cos(z) + cos(x)*cos(2*z)) + {ONE}",
    "PPJ-Jx": f"4*({TWO}) + 4*{THREE} + {TWO_2}",
    "Primitive": ONE,
}
SHARES = {
    "Diamond(+)": (0.27, 0.48, 0.70), "FRD(-)": (0.27, 0.30, 0.38), "Gyroid(+)": (0.19, 0.28, 0.52),
    "IWP(+)": (0.13, 0.28, 0.47), "IWP(-)": (0.14, 0.18, 0.40), "Neovius(+)": (0.38, 0.48, 0.58),
    "Octo(+)": (0.24, 0.36, 0.48), "PJxs(+)": (0.37, 0.48, 0.58), "PPJ-Jx(-)": (0.22, 0.37, 0.52),
    "Primitive(+)": (0.29, 0.49, 0.68),
}  # fmt: skip
"""Side and share of solid, as the published files name them."""
LATTICES = [f"{name}-{share:.2f}" for name, shares in SHARES.items() for share in shares]
CELL_MM, CELLS, STRAIN = 6.0, 5, 0.35
AT = np.linspace(0, STRAIN, 141)


def lattice(name: str) -> Design:
    """(+) fills the side where the equation is below a level, (-) the other one, as in the pictures of the paper."""
    side, share = name.rsplit("-", 1)
    equation = EQUATIONS[side[:-3]]
    equation = equation if side.endswith("(-)") else f"-({equation})"
    return region_design(equation, cell_mm=CELL_MM, density=float(share), name=name)


def neck(design: Design, n: int = 120) -> float:
    """Diameter of the largest ball that can roll through the solid from one cell to the next one along the load."""
    solid = to_grid(design, n).solid
    middle = (slice(n // 2, n // 2 + n),) * 3
    depth = ndimage.distance_transform_edt(np.pad(solid, n // 2, mode="wrap"))[middle]
    low, high = 0.0, float(depth.max())
    while high - low > 0.05:
        level = (low + high) / 2
        label = ndimage.label(np.tile(depth > level, (2, 2, 2)))[0]
        same = (label[:, :, 0] > 0) & (label[:, :, 0] == label[:, :, n])
        low, high = (level, high) if same.any() else (low, level)
    return 2 * low * float(design.cell_mm[2, 2]) / n


def bricks_along(name: str, narrowest: float) -> int:
    """Four bricks across the narrowest neck, but 12 to 20 along the cell, and at most 18 in very full lattices."""
    most = 18 if float(name.rsplit("-", 1)[1]) > 0.5 else 20
    return int(np.clip(np.ceil(4 * CELL_MM / narrowest - 1e-9), 12, most))


def main_piece(m: BrickMesh) -> tuple[BrickMesh, float]:
    """The largest connected part of a mesh, and the share of the solid that is left out."""
    e = len(m.bricks)
    table = sparse.csr_matrix((np.ones(8 * e), (np.repeat(np.arange(e), 8), m.bricks.ravel())), (e, len(m.nodes)))
    _, piece = sparse.csgraph.connected_components(table @ table.T, directed=False)
    size = np.bincount(piece, m.volumes)
    keep = piece == size.argmax()
    used = np.unique(m.bricks[keep])
    new = np.full(len(m.nodes), -1)
    new[used] = np.arange(len(used))
    skin = (new[m.skin] >= 0).all(1)
    part = BrickMesh(
        m.nodes[used], new[m.bricks[keep]], m.shift[keep], m.size, m.cut[used], new[m.skin[skin]], m.skin_shift[skin]
    )
    return part, float(1 - size.max() / size.sum())


def line(kind: str, name: str, r: RawResult, began: float, **more: Any) -> None:
    x = np.maximum.accumulate(r.history["strain"]) if r.history else np.zeros(1)
    y = r.history["stress_MPa"] if r.history else np.zeros(1)
    print("RESULT " + json.dumps({
        "kind": kind, "name": name, "outcome": r.outcome, "reason": r.reason, "strain_reached": round(float(x[-1]), 4),
        "seconds": round(time.perf_counter() - began), **more,
        "health": {k: float(f"{v:.4g}") for k, v in r.health.items() if isinstance(v, (int, float))},
        "stress_MPa": [float(f"{np.interp(e, x, y):.5g}") for e in AT[AT <= x[-1] + 1e-9]],
    }), flush=True)  # fmt: skip


def sample(a: argparse.Namespace) -> None:
    solid, recipe = Material.load(str(HERE / "printed-pla-1.yaml")), Recipe.load("crush-solids-3d")
    for name in a.names:
        began, design = time.perf_counter(), lattice(name)
        narrowest, thick = neck(design), thinnest_part(design)
        n = a.bricks or bricks_along(name, narrowest)
        rules = {**recipe.settings, "cells": [a.cells] * 3, "bricks_along_cell": [n, n], "support": "plates",
                 "sides": "open", "plates": "touching"}  # fmt: skip
        mesh, lost = main_piece(body_mesh(design, rules["bricks_across_wall"][-1], rules))
        s = SolidSettings(strain=STRAIN, speed=rules["speed"], friction=rules["friction"], damping=rules["damping"],
                          side="fixed", seed=rules["flaw"]["seed"], flaw=rules["flaw"]["share_of_wall"],
                          plates="touching", plate_friction=rules["friction"])  # fmt: skip
        crush = SolidCrush(mesh, thick, solid, s)
        more = {"bricks": len(mesh.bricks), "bricks_along_cell": n, "neck_mm": round(narrowest, 3),
                "loose_share": round(lost, 5), "recipe": recipe.version,
                "solid_share": round(float(mesh.volumes.sum() / mesh.size.prod()), 5)}  # fmt: skip
        print(name, more, f"mesh after {time.perf_counter() - began:.0f} s", flush=True)
        line("sample", name, crush.run(3600 * a.hours), began, cells=a.cells, **more)


def endless(a: argparse.Namespace) -> None:
    solid, recipe = Material.load(str(HERE / "printed-pla-1.yaml")), Recipe.load("crush-solids-3d")
    for name in a.names:
        began, design = time.perf_counter(), lattice(name)
        n = a.bricks or bricks_along(name, neck(design))
        r = get_engine("solid-crush").run(
            design, recipe, solid, Budget(3600 * a.hours), strain=STRAIN, bricks_along_cell=[n, n]
        )
        line("endless", name, r, began, bricks_along_cell=n, recipe=recipe.version)


def cross_section(path: pathlib.Path, pixel_mm: float = 0.02, margin_mm: float = 1.0) -> tuple[Design, float]:
    """The plane pattern of a drawing that is the same along its second direction, and some empty space beside it."""
    raw = path.read_bytes()
    count = int.from_bytes(raw[80:84], "little")
    kind = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("rest", "<u2")])
    corners = np.frombuffer(raw[84 : 84 + 50 * count], kind)["corners"].astype(float)
    front = corners[(np.abs(corners[:, :, 1] - corners[:, :, 1].min()) < 1e-4).all(1)][:, :, [0, 2]]
    low, size, margin = front.reshape(-1, 2).min(0), np.ptp(front.reshape(-1, 2), 0), np.array([margin_mm, 0.0])
    whole = size + 2 * margin
    shape = np.rint(whole / pixel_mm).astype(int)
    edge = whole / shape
    solid = np.zeros(tuple(shape), bool)
    for t in front - low + margin:
        a, b, c = t / edge - 0.5
        lo = np.maximum(np.floor(np.min([a, b, c], 0)).astype(int), 0)
        hi = np.minimum(np.ceil(np.max([a, b, c], 0)).astype(int) + 1, shape)
        x, y = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]), indexing="ij")
        area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(area) < 1e-9 or not x.size:
            continue
        u = ((x - a[0]) * (c[1] - a[1]) - (y - a[1]) * (c[0] - a[0])) / area
        v = ((b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])) / area
        solid[lo[0] : hi[0], lo[1] : hi[1]] |= (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
    design = Design(path.stem, Grid(solid), np.diag(whole), load_direction=(0.0, 1.0))
    return design, float(size[0])


def steel(a: argparse.Namespace) -> None:
    solid, recipe = Material.load("house-steel-1"), Recipe.load("crush-cell-2d")
    design, width = cross_section(a.drawing)
    for across in a.elements:
        began = time.perf_counter()
        r, slower = run_slow_enough(
            get_engine("native-crush"), design, recipe, solid,
            cells=[1, 1], strain=STRAIN, support="plates", side="fixed", across=across,
        )  # fmt: skip
        if r.history:  # the empty space beside the sample carries nothing
            r.history = {**r.history, "stress_MPa": r.history["stress_MPa"] * float(design.cell_mm[0, 0]) / width}
        line("steel", a.name, r, began, elements_across_wall=across, recipe=recipe.version, slower=slower)


def shapes(a: argparse.Namespace) -> None:
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "shapes.csv").open("w", newline="", encoding="utf-8") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(["lattice", "solid_share", "narrowest_neck_mm", "in_the_main_results", "bricks_along_cell"])
        for name in LATTICES:
            narrow = neck(lattice(name))
            row = [name, name.rsplit("-", 1)[1], f"{narrow:.2f}", narrow >= 0.8, bricks_along(name, narrow)]
            table.writerow(row)
            print(*row, flush=True)


def printers(a: argparse.Namespace) -> None:
    """Extra, not in the plan: does the check for printers find the narrow necks, if a wall needs two printed lines?"""
    nozzle = dataclasses.replace(Printer.load("resin-desktop-assumed"), name="nozzle of 0.4 mm", smallest_wall_mm=0.8)
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "printer_check.csv").open("w", newline="", encoding="utf-8") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(["lattice", "thinnest_wall", "wall_mm", "narrowest_neck", "neck_mm"])
        for name in LATTICES:
            found = {
                c.check: (c.verdict, round(c.value, 3)) for c in check_printability(lattice(name), nozzle).findings
            }
            row = [name, *found["thinnest wall"], *found.get("narrowest neck", ("not narrower than the walls", ""))]
            table.writerow(row)
            f.flush()
            print(*row, flush=True)


def collect(a: argparse.Namespace) -> None:
    rows = [json.loads(t[t.index("{") :]) for t in a.lines.read_text(encoding="utf-8").splitlines() if "RESULT {" in t]
    a.out.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: (r["kind"], r["name"], r.get("elements_across_wall", 0)))
    with (a.out / "calculated.csv").open("w", newline="", encoding="utf-8") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(["test", "lattice", "mesh", "outcome", "strain_reached", "bricks", *(f"{e:.4f}" for e in AT)])
        for r in rows:
            mesh = r.get("bricks_along_cell") or r.get("elements_across_wall")
            head = [r["kind"], r["name"], mesh, r["outcome"], r["strain_reached"]]
            table.writerow([*head, r.get("bricks") or r["health"].get("bricks", ""), *r["stress_MPa"]])
            print(*head, r["reason"][:80], round(r["seconds"] / 60), "min")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    for name, act in (("sample", sample), ("endless", endless)):
        c = sub.add_parser(name)
        c.add_argument("names", nargs="+", choices=LATTICES, metavar="LATTICE")
        c.add_argument("--hours", type=float, default=5.5)
        c.add_argument("--bricks", type=int, default=0, help="bricks along a cell; 0 follows the plan")
        c.add_argument("--cells", type=int, default=CELLS)
        c.set_defaults(act=act)
    c = sub.add_parser("steel")
    c.add_argument("name")
    c.add_argument("drawing", type=pathlib.Path)
    c.add_argument("--elements", type=int, nargs="+", default=[4, 6])
    c.set_defaults(act=steel)
    c = sub.add_parser("shapes")
    c.add_argument("out", type=pathlib.Path)
    c.set_defaults(act=shapes)
    c = sub.add_parser("printers")
    c.add_argument("out", type=pathlib.Path)
    c.set_defaults(act=printers)
    c = sub.add_parser("collect")
    c.add_argument("lines", type=pathlib.Path)
    c.add_argument("out", type=pathlib.Path)
    c.set_defaults(act=collect)
    a = p.parse_args()
    a.act(a)


if __name__ == "__main__":
    main()
