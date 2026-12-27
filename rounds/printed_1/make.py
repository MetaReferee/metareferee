"""The four parts of the first round with printed parts, and two simple bodies that show how the plastic behaves.

    python rounds/printed_1/make.py designs                  writes the files in designs/ (needs mapbox_earcut)
    python rounds/printed_1/make.py own solid.yaml A B C D    the prediction of the referee's own engine, as a table

Each part has 4 x 4 cells between two solid plates that are printed with it. Its pattern is the same at every depth.
"""

from __future__ import annotations

import argparse
import importlib.util
import pathlib
import struct

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Grid
from metareferee.engines.native.engine import NativeCrush
from metareferee.geometry.families import family_cell

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("solvers_1_make", HERE.parent / "solvers_1/make.py")
first = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
_spec.loader.exec_module(first)  # type: ignore[union-attr]

PARTS = {
    "A": ("honeycomb", 71037, (24, 24)),
    "B": ("re-entrant", 71038, (24, 24)),
    "C": ("voronoi", 71028, (0, 0)),
    "D": ("symmetric", 71004, (48, 48)),
}
"""Random cells that belong to no data set. The last two numbers move the cell by so many pixels, so that no cut runs
along a wall. They were chosen because the fast guesser expects a force below 10 kN up to 40% compression."""
CELL_MM, COPIES, DEPTH_MM = 15.0, 4, 20.0
PLATE, FREE = 13, 64
"""Pixels: thickness of the two printed plates, and free space on the left and right side."""
FINE_MM = 0.02
"""The outlines in the files lie at most this far from the exact ones. A printer is about five times less exact."""
STRAIN = 0.4
AT = np.linspace(0, STRAIN, 81)
RULES = {"support": "plates", "side": "fixed", "copies": False, "cells": [1, 1], "strain": STRAIN,
         "flaw": {"share_of_wall": 0.0, "seed": 0}, "elements_along_cell": 96}  # fmt: skip


def part(name: str) -> Design:
    family, number, moved = PARTS[name]
    cell = np.roll(family_cell(family, number).shape.solid, moved, axis=(0, 1))
    solid = np.pad(np.tile(cell, (COPIES, COPIES)), ((0, 0), (PLATE, PLATE)), constant_values=True)
    solid = np.pad(solid, ((FREE, FREE), (0, 0)))
    origin = {
        "method": f"4 x 4 copies of family_cell({family!r}, {number}), moved by {moved} pixels, between two plates",
        "licence": "CC0-1.0",
    }
    size = np.array(solid.shape) * CELL_MM / len(cell)
    return Design(f"printed round 1, part {name}", Grid(solid), np.diag(size), origin=origin)


def bar() -> list[np.ndarray]:
    """A bar for the tensile test: 150 mm long, 20 mm wide at its ends and 10 mm in the middle, with round shoulders.

    The middle part is 60 mm long and the radius is 60 mm, like the bar of type 1B in the standard ISO 527-2.
    """
    end = np.arccos(1 - 5 / 60)
    turn = np.linspace(0, end, 25)
    x, y = 30 + 60 * np.sin(turn), 5 + 60 * (1 - np.cos(turn))  # one shoulder, seen from the middle of the bar
    quarter = np.column_stack([np.append(x, 75), np.append(y, 10)])
    right = np.vstack([quarter[::-1] * [1, -1], quarter])  # upwards along the right end
    right = np.vstack([right[len(quarter) :], right[: len(quarter)]])
    top, bottom = right[: len(quarter)], right[len(quarter) :]
    line = np.vstack([bottom[::-1], top[::-1], top * [-1, 1], (bottom * [-1, 1])])
    return [line + np.array([75, 10])]


def block() -> list[np.ndarray]:
    """A small full block for the compression test: 10 mm wide and 20 mm high. It is printed 10 mm deep."""
    return [np.array([[0, 0], [10, 0], [10, 20], [0, 20]], float)]


def turned(lines: list[np.ndarray]) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    """Every outer line with its holes. Outer lines run to the left, holes to the right."""

    def area(p: np.ndarray) -> float:
        return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))

    def inside(point: np.ndarray, p: np.ndarray) -> bool:
        a, b = p, np.roll(p, -1, axis=0)
        cut = (a[:, 1] > point[1]) != (b[:, 1] > point[1])
        x = a[cut, 0] + (point[1] - a[cut, 1]) * (b[cut, 0] - a[cut, 0]) / (b[cut, 1] - a[cut, 1])
        return bool((x > point[0]).sum() % 2)

    around = [[k for k, q in enumerate(lines) if q is not p and inside(p[0], q)] for p in lines]
    out = {k: (p if area(p) > 0 else p[::-1], []) for k, p in enumerate(lines) if len(around[k]) % 2 == 0}
    for k, p in enumerate(lines):
        if len(around[k]) % 2:  # it is a hole of the smallest line around it
            home = min((j for j in around[k] if j in out), key=lambda j: abs(area(lines[j])))
            out[home][1].append(p if area(p) < 0 else p[::-1])
    return list(out.values())


def triangles(lines: list[np.ndarray], depth: float) -> np.ndarray:
    """The closed surface of a body that has the same outline at every depth: triangles x 3 corners x 3 numbers."""
    from mapbox_earcut import triangulate_float64

    out = []
    for outer, holes in turned(lines):
        rings = [outer, *holes]
        points, ends = np.vstack(rings), np.cumsum([len(r) for r in rings]).astype(np.uint32)
        flat = triangulate_float64(points, ends).reshape(-1, 3)
        a, b, c = (points[flat[:, k]] for k in range(3))
        left = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0] > 0
        flat = np.where(left[:, None], flat, flat[:, ::-1])
        low = np.column_stack([points, np.zeros(len(points))])
        high = low + np.array([0, 0, depth])
        out += [low[flat[:, ::-1]], high[flat]]
        for ring_low, ring_high in zip(np.split(low, ends[:-1]), np.split(high, ends[:-1])):
            p, q = ring_low, np.roll(ring_low, -1, axis=0)
            pp, qq = ring_high, np.roll(ring_high, -1, axis=0)
            out += [np.stack([p, q, qq], 1), np.stack([p, qq, pp], 1)]
    return np.vstack(out)


def stl(shape: np.ndarray) -> bytes:
    """A binary STL file, which every program for 3D printers reads. The unit is the millimetre."""
    normal = np.cross(shape[:, 1] - shape[:, 0], shape[:, 2] - shape[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    rows = np.zeros(len(shape), [("numbers", "<f4", (4, 3)), ("end", "<u2")])
    rows["numbers"] = np.concatenate([normal[:, None], shape], axis=1)
    return b"MetaReferee, printed round 1, unit: mm".ljust(80) + struct.pack("<I", len(shape)) + rows.tobytes()


def volume(shape: np.ndarray) -> float:
    return float(np.einsum("ij,ij->i", shape[:, 0], np.cross(shape[:, 1], shape[:, 2])).sum() / 6)


def designs(a: argparse.Namespace) -> None:
    folder, x0, shapes = HERE / "designs", 0.0, []
    folder.mkdir(exist_ok=True)
    for name in PARTS:
        d = part(name)
        d.save(folder / f"part_{name}.json")
        free, (wide, high) = FREE * CELL_MM / 96, np.diag(d.cell_mm)
        moved = [first.fewer(np.vstack([line, line[:1]]), FINE_MM)[:-1] - [free, 0] for line in first.polygons(d)]
        (folder / f"part_{name}.dxf").write_text(first.dxf(moved), encoding="ascii")
        body = triangles(moved, DEPTH_MM)
        (folder / f"part_{name}.stl").write_bytes(stl(body))
        path = " ".join("M" + " L".join(f"{x0 + x:.2f} {high - y:.2f}" for x, y in line) + "Z" for line in moved)
        shapes.append(f'<path fill="#14506b" fill-rule="evenodd" d="{path}"/>')
        shapes.append(f'<text x="{x0 + 30:.1f}" y="{high + 8}" font-size="6" text-anchor="middle">Part {name}</text>')
        print(f"part {name}: {wide - 2 * free:.2f} x {high:.2f} x {DEPTH_MM} mm, {volume(body) / 1000:.2f} cm3, "
              f"{len(body)} triangles")  # fmt: skip
        x0 += 72
    for name, lines, depth in (("bar", bar(), 4.0), ("block", block(), 10.0)):
        body = triangles(lines, depth)
        (folder / f"{name}.stl").write_bytes(stl(body))
        print(f"{name}: {volume(body) / 1000:.2f} cm3")
    picture = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-4 -4 {x0:.1f} 80" font-family="sans-serif">'
    text = "\n".join([picture, f'<rect x="-4" y="-4" width="{x0:.1f}" height="80" fill="white"/>', *shapes, "</svg>"])
    (folder / "parts.svg").write_text(text + "\n", encoding="utf-8")


def own(a: argparse.Namespace) -> None:
    print("# program: MetaReferee, engine native-crush\n# seen: nothing\n# who: MetaReferee\npart,strain,stress_MPa")
    for name in a.parts:
        d = part(name)
        r = NativeCrush().run(d, Recipe.load("crush-cell-2d"), Material.load(a.solid), **RULES, across=a.across)
        x, y = r.history.get("strain", np.zeros(1)), r.history.get("stress_MPa", np.zeros(1))
        y = y * np.diag(d.cell_mm)[0] / (COPIES * CELL_MM)  # the free space on both sides carries nothing
        for e in AT[AT <= x[-1] + 1e-9]:
            print(f"{name},{e:.3f},{np.interp(e, x, y):.5g}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    sub.add_parser("designs").set_defaults(act=designs)
    c = sub.add_parser("own")
    c.add_argument("solid", help="a file with the law of the plastic, or the name of a solid of the referee")
    c.add_argument("parts", nargs="+", choices=list(PARTS))
    c.add_argument("--across", type=float, default=6)
    c.set_defaults(act=own)
    a = p.parse_args()
    a.act(a)


if __name__ == "__main__":
    main()
