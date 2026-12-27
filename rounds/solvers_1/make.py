"""The four parts of the first solver round: designs, outlines and ready-made meshes.

    python rounds/solvers_1/make.py designs                      writes the files in designs/ (needs matplotlib)
    python rounds/solvers_1/make.py meshes OUT --across 6        meshes for Abaqus, CalculiX and LS-DYNA
    python rounds/solvers_1/make.py own A B C D                  the answer of the referee's own engine, as a table

Each part is a sheet of 3 x 3 cells with free space on its left and right side. It stands between two plates.
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Grid
from metareferee.engines.native.engine import NativeCrush
from metareferee.exchange import SOLVERS, model_of, write
from metareferee.geometry.families import family_cell
from metareferee.geometry.quads import outline

HERE = pathlib.Path(__file__).resolve().parent
PARTS = {
    "A": ("honeycomb", 70007, (0, 0)),
    "B": ("re-entrant", 70006, (24, 24)),
    "C": ("voronoi", 70004, (0, 0)),
    "D": ("symmetric", 70005, (0, 0)),
}
"""Random cells that belong to no data set. The last two numbers move the cell to the right and upwards by so many
pixels, so that no cut runs along a wall. Nobody has looked at their curves."""
CELL_MM, COPIES, FREE = 10.0, 3, 60
"""Width of a cell, cells in each direction, and pixels of free space on both sides."""
STRAIN = 0.4
AT = np.linspace(0, STRAIN, 81)
RULES = {"support": "plates", "side": "fixed", "copies": False, "cells": [1, 1], "strain": STRAIN,
         "flaw": {"share_of_wall": 0.0, "seed": 0}, "elements_along_cell": 24}  # fmt: skip


def part(name: str) -> Design:
    family, number, moved = PARTS[name]
    cell = np.roll(family_cell(family, number).shape.solid, moved, axis=(0, 1))
    solid = np.pad(np.tile(cell, (COPIES, COPIES)), ((FREE, FREE), (0, 0)))
    size = np.array(solid.shape) * CELL_MM / len(cell)
    origin = {
        "method": f"3 x 3 copies of family_cell({family!r}, {number}), moved by {moved} pixels",
        "licence": "CC0-1.0",
    }
    return Design(f"solver round 1, part {name}", Grid(solid), np.diag(size), origin=origin)


def polygons(design: Design, per_mm: int = 12) -> list[np.ndarray]:
    """Closed outlines in millimetres. The part ends exactly at both plates."""
    import contourpy

    wide, high = np.diag(design.cell_mm)
    x, y = np.linspace(0, wide, int(wide * per_mm) + 1), np.linspace(0, high, int(high * per_mm) + 1)
    level = outline(design)(*np.meshgrid(x, y))
    level = np.pad(level, ((1, 1), (0, 0)), constant_values=-1.0)  # a line just beyond each plate closes the outline
    y = np.concatenate([[-1e-7], y, [high + 1e-7]])
    lines = contourpy.contour_generator(x, y, level).lines(0.0)
    return [np.clip(fewer(line)[:-1], 0, [wide, high]) for line in lines]


def fewer(line: np.ndarray, off_mm: float = 0.003) -> np.ndarray:
    """Leave out points that lie on a nearly straight piece. No point is further than off_mm from the new line."""
    keep, todo = np.zeros(len(line), bool), [(0, len(line) // 2), (len(line) // 2, len(line) - 1)]
    while todo:
        a, b = todo.pop()
        keep[[a, b]] = True
        if b - a < 2:
            continue
        way, rest = line[b] - line[a], line[a + 1 : b] - line[a]
        length = max(float(np.linalg.norm(way)), 1e-12)
        away = np.abs(way[0] * rest[:, 1] - way[1] * rest[:, 0]) / length
        if away.max() > off_mm:
            middle = a + 1 + int(np.argmax(away))
            todo += [(a, middle), (middle, b)]
    return line[keep]


def dxf(lines: list[np.ndarray]) -> str:
    """The simplest kind of DXF file (R12), which nearly every drawing and simulation program reads."""
    out = ["0", "SECTION", "2", "ENTITIES"]
    for line in lines:
        out += ["0", "POLYLINE", "8", "OUTLINE", "66", "1", "70", "1"]
        for x, y in line:
            out += ["0", "VERTEX", "8", "OUTLINE", "10", f"{x:.5f}", "20", f"{y:.5f}"]
        out += ["0", "SEQEND"]
    return "\n".join([*out, "0", "ENDSEC", "0", "EOF"]) + "\n"


def designs(a: argparse.Namespace) -> None:
    folder, x0, shapes = HERE / "designs", 0.0, []
    folder.mkdir(exist_ok=True)
    for name in PARTS:
        d, lines = part(name), polygons(part(name))
        wide, high = np.diag(d.cell_mm)
        d.save(folder / f"part_{name}.json")
        (folder / f"part_{name}.dxf").write_text(dxf(lines), encoding="ascii")
        path = " ".join("M" + " L".join(f"{x0 + x:.2f} {high - y:.2f}" for x, y in line) + "Z" for line in lines)
        shapes.append(f'<path fill="#14506b" fill-rule="evenodd" d="{path}"/>')
        shapes += [f'<rect x="{x0 + 3:.2f}" y="{y}" width="{wide - 6:.2f}" height="1.4" fill="#8b9aa3"/>'
                   for y in (-1.4, high)]  # fmt: skip
        shapes.append(
            f'<text x="{x0 + wide / 2:.1f}" y="{high + 6}" font-size="4" text-anchor="middle">Part {name}</text>'
        )
        area = abs(sum(0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) for p in lines))
        print(f"part {name}: {wide:.2f} x {high:.2f} mm, {area:.1f} mm2 of solid, {len(lines)} closed lines")
        x0 += wide
    picture = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 -4 {x0:.1f} 42" font-family="sans-serif">'
    text = "\n".join([picture, f'<rect y="-4" width="{x0:.1f}" height="42" fill="white"/>', *shapes, "</svg>"])
    (folder / "parts.svg").write_text(text + "\n", encoding="utf-8")


def meshes(a: argparse.Namespace) -> None:
    a.out.mkdir(parents=True, exist_ok=True)
    for name in PARTS:
        model = model_of(part(name), Material.load("house-plastic-1"), **RULES, across=a.across)
        for solver in SOLVERS:
            ending = ".k" if solver == "lsdyna" else ".inp"
            (a.out / f"part_{name}_{solver}{ending}").write_text(write(model, solver), encoding="ascii")
        print(f"part {name}: {len(model.quads)} elements")


def own(a: argparse.Namespace) -> None:
    print("# program: MetaReferee, engine native-crush")
    print("part,strain,stress_MPa")
    for name in a.parts:
        r = NativeCrush().run(part(name), Recipe.load("crush-cell-2d"), Material.load("house-plastic-1"), **RULES,
                              across=a.across)  # fmt: skip
        x, y = r.history.get("strain", np.zeros(1)), r.history.get("stress_MPa", np.zeros(1))
        # the referee divides the force by the whole width with its free space, and the round by the 30 mm of the part
        y = y * np.diag(part(name).cell_mm)[0] / (COPIES * CELL_MM)
        for e in AT[AT <= x[-1] + 1e-9]:
            print(f"{name},{e:.3f},{np.interp(e, x, y):.5g}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    sub.add_parser("designs").set_defaults(act=designs)
    c = sub.add_parser("meshes")
    c.add_argument("out", type=pathlib.Path)
    c.add_argument("--across", type=float, default=6, help="elements across the thinnest wall")
    c.set_defaults(act=meshes)
    c = sub.add_parser("own")
    c.add_argument("parts", nargs="+", choices=list(PARTS))
    c.add_argument("--across", type=float, default=6)
    c.set_defaults(act=own)
    a = p.parse_args()
    a.act(a)


if __name__ == "__main__":
    main()
