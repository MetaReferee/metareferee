"""Study: rubber sheets with holes, compared with a measured test. PLAN.md explains the question.

    python run.py sheet  --sample 1 --engine native-crush --across 4 --flaw sharp
    python run.py sample --sample 1 --engine fedoo-crush --across 4
    python run.py waves
    python run.py report RESULTS --lines LINES

Each run prints one line that starts with RESULT. The report collects these lines.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
from dataclasses import dataclass

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Grid
from metareferee.engines.interface import Budget, get_engine
from metareferee.engines.modes import first_pattern
from metareferee.engines.native.engine import cell_mesh, upright

MATERIAL, RECIPE = "house-rubber-1", "crush-cell-2d"
LONGEST_SECONDS = 5 * 3600


@dataclass(frozen=True)
class Sample:
    """All lengths in millimetres, always sideways first and upwards second."""

    hole: tuple[float, float]
    spacing: tuple[float, float]
    count: tuple[int, int]
    size: tuple[float, float]
    end: float  # last strain of the calculation
    shifted: bool = False  # every second row is moved by half a spacing


SAMPLES = {
    "1": Sample((8.67, 8.67), (9.97, 9.97), (10, 10), (101.0, 101.0), 0.10),
    "2": Sample((8.67, 8.67), (10.97, 10.97), (10, 10), (112.0, 112.0), 0.15),
    "3": Sample((10.02, 5.34), (11.02, 5.99), (12, 17), (133.2, 102.5), 0.10),
    "4": Sample((8.67, 8.67), (10.97, 9.47), (9, 10), (104.0, 98.5), 0.25, shifted=True),
    "5": Sample((8.67, 8.67), (11.97, 10.42), (9, 10), (114.0, 109.0), 0.25, shifted=True),
}
FLAWS = {
    "official": Recipe.load(RECIPE).settings["flaw"],  # a random wave of 1% of the wall, and 5% in the first pattern
    "sharp": {"share_of_wall": 0, "seed": 20260101, "buckling_share_of_wall": 0.005},  # 0.5% in the first pattern
    "random": {"share_of_wall": 0.01, "seed": 20260101, "buckling_share_of_wall": 0},  # only the random wave
}


def picture(size: np.ndarray, centres: np.ndarray, hole: tuple[float, float], pixel: float, repeat: bool) -> np.ndarray:
    """A picture of a sheet with holes. True means rubber."""
    n = np.rint(size / pixel).astype(int)
    x, y = ((np.arange(k) + 0.5) * s / k for k, s in zip(n, size))
    solid = np.ones(n, bool)
    for a, b in centres:
        dx, dy = x - a, y - b
        if repeat:
            dx, dy = (dx + size[0] / 2) % size[0] - size[0] / 2, (dy + size[1] / 2) % size[1] - size[1] / 2
        solid &= (dx[:, None] / (hole[0] / 2)) ** 2 + (dy[None] / (hole[1] / 2)) ** 2 > 1
    return solid


def sheet(name: str) -> Design:
    """The smallest rectangle that repeats in an endless sheet."""
    s = SAMPLES[name.removesuffix("-along")]
    rows, hole = 2 if s.shifted else 1, s.hole
    size = np.array([s.spacing[0], rows * s.spacing[1]])
    centres = np.array([[0.25, 0.25], [0.75, 0.75]] if s.shifted else [[0.5, 0.5]]) * size
    if name.endswith("along"):  # squeezed along the long axis of the holes: the sheet is turned by 90 degrees
        size, centres, hole = size[::-1], centres[:, ::-1], hole[::-1]
    solid = picture(size, centres, hole, size.min() / 400, repeat=True)
    return Design(f"endless sheet {name}", Grid(solid), np.diag(size), load_direction=(0.0, 1.0))


def whole(name: str, pixel: float = 0.05) -> Design:
    """A whole sample with free space on its left and right, so that its sides can move freely."""
    along = name.endswith("along")  # squeezed along the long axis of the holes: the sample is turned by 90 degrees
    s = SAMPLES[name.removesuffix("-along")]
    columns, rows = s.count
    i, j = np.meshgrid(np.arange(columns), np.arange(rows), indexing="ij")
    x = (i - (columns - 1) / 2) * s.spacing[0] + (np.where(j % 2, 0.25, -0.25) * s.spacing[0] if s.shifted else 0)
    y = (j - (rows - 1) / 2) * s.spacing[1]
    centres, size = np.stack([x.ravel(), y.ravel()], 1) + np.array(s.size) / 2, np.array(s.size)
    hole = s.hole
    if along:
        centres, size, hole = centres[:, ::-1], size[::-1], hole[::-1]
    solid = picture(size, centres, hole, pixel, repeat=False)
    space = np.zeros((int(np.rint(0.12 * size[0] / pixel)), solid.shape[1]), bool)
    solid = np.concatenate([space, solid, space])
    cell = np.array([solid.shape[0] * size[0] / (solid.shape[0] - 2 * len(space)), size[1]])
    return Design(f"sample {name}", Grid(solid), np.diag(cell), load_direction=(0.0, 1.0))


def start_of_change(strain: np.ndarray, stress: np.ndarray) -> tuple[float, float]:
    """The rule of the plan: where has the slope of the curve fallen to half of its first value?"""
    x = np.arange(0, strain[-1], 2e-4)
    y = np.interp(x, strain, stress)
    first = (np.interp(0.01, x, y) - np.interp(0.002, x, y)) / 0.008
    half = 10  # the slope is taken over 0.4% strain
    slope, at = (y[2 * half :] - y[: -2 * half]) / (x[2 * half :] - x[: -2 * half]), x[half:-half]
    below = np.flatnonzero((slope < 0.5 * first) & (at > 0.002))
    if not len(below):
        return float("nan"), float("nan")
    where = float(at[below[0]])
    return where, float(np.interp(where, x, y))


def run(a: argparse.Namespace) -> None:
    recipe, key = Recipe.load(RECIPE), a.sample.removesuffix("-along")
    end = a.strain or (0.10 if a.sample.endswith("along") else SAMPLES[key].end)
    if a.part == "sheet":
        design, changes, share = sheet(a.sample), {"flaw": FLAWS[a.flaw]}, 1.0
    else:
        design = whole(a.sample)
        changes = {"support": "plates", "side": "fixed", "cells": [1, 1], "plate_friction": 0.4}
        changes |= {"smallest_element": 0.0005, "flaw": FLAWS[a.flaw]}
        width = SAMPLES[key].size[1 if a.sample.endswith("along") else 0]
        share = width / design.cell_mm[0, 0]  # the stress belongs to the width of the sample, not of the cell
    r = get_engine(a.engine).run(
        design, recipe, Material.load(MATERIAL), Budget(LONGEST_SECONDS), across=a.across, strain=end, **changes
    )
    line = {"part": a.part, "sample": a.sample, "engine": a.engine, "across": a.across, "flaw": a.flaw}
    line |= {"outcome": r.outcome, "reason": r.reason, "seconds": round(r.seconds), "recipe": recipe.version}
    if "strain" in r.history:
        x, y = np.asarray(r.history["strain"]), np.asarray(r.history["stress_MPa"]) / share
        where, kpa = start_of_change(x, y)
        grid = np.arange(0, x[-1] + 1e-9, 1e-3)
        line |= {"start_strain": round(where, 5), "start_kPa": round(1000 * kpa, 2), "reached": round(float(x[-1]), 4)}
        line["kPa"] = [round(1000 * float(v), 3) for v in np.interp(grid, x, y)]
        line["health"] = {k: float(f"{v:.5g}") for k, v in r.health.items() if isinstance(v, (int, float))}
        if a.out:
            r.save(pathlib.Path(a.out))
    print("RESULT " + json.dumps(line), flush=True)


def waves(a: argparse.Namespace) -> None:
    """In which pattern would an endless sheet buckle first? A quick calculation that treats all strains as small."""
    material, rules = Material.load(MATERIAL), Recipe.load(RECIPE).settings | {"cells": [1, 1]}
    print("sample,columns,rows,strain,stress_kPa,stress_of_2x2_kPa")
    for name in (*SAMPLES, "3-along"):
        mesh = cell_mesh(upright(sheet(name)), rules, a.across)[0]
        f = first_pattern(mesh, material.lame_MPa, material.shear_MPa, repeats=(1, 2, 3, 4, 8, 16))
        kpa = (1000 * f.stress, 1000 * f.block_stress)
        print(f"{name},{f.cells[0]},{f.cells[1]},{f.strain:.4f},{kpa[0]:.1f},{kpa[1]:.1f}", flush=True)


def report(a: argparse.Namespace) -> None:
    lines = [json.loads(t[t.index("{") :]) for t in pathlib.Path(a.lines).read_text().splitlines() if "RESULT {" in t]
    names = ("part", "sample", "engine", "across", "flaw", "start_strain", "start_kPa", "reached", "outcome", "seconds")
    folder = pathlib.Path(a.out)
    folder.mkdir(parents=True, exist_ok=True)
    lines.sort(key=lambda d: tuple(str(d.get(k, "")) for k in names[:5]))
    with (folder / "starts.csv").open("w", newline="") as f:
        table = csv.DictWriter(f, names, extrasaction="ignore")
        table.writeheader()
        table.writerows(lines)
    with (folder / "curves.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow([*names[:5], "strain", "stress_kPa"])
        for d in lines:
            out.writerows([*(d[k] for k in names[:5]), round(k * 1e-3, 3), v] for k, v in enumerate(d.get("kPa", ())))
    print(f"{len(lines)} runs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="part", required=True)
    for part in ("sheet", "sample"):
        q = sub.add_parser(part)
        q.add_argument("--sample", required=True, choices=[*SAMPLES, "3-along"])
        q.add_argument("--engine", default="native-crush")
        q.add_argument("--across", type=int, default=4)
        q.add_argument("--flaw", choices=[*FLAWS], default="sharp" if part == "sheet" else "random")
        q.add_argument("--strain", type=float, default=0)
        q.add_argument("--out", default="")
        q.set_defaults(func=run)
    q = sub.add_parser("waves")
    q.add_argument("--across", type=int, default=4)
    q.set_defaults(func=waves)
    q = sub.add_parser("report")
    q.add_argument("out")
    q.add_argument("--lines", required=True)
    q.set_defaults(func=report)
    arguments = p.parse_args()
    arguments.func(arguments)
