"""Make the sets of wanted stress curves for Track T, and the sets of cells for Track P.

    python tools/make_targets.py choose SPLIT.json cells.json               which cells give their curves
    python tools/make_targets.py run cells.json --part 3/40                 crush them by the official rules
    python tools/make_targets.py collect cells.json DATA.npz lines.txt OUT  write the sets

Four in five targets are curves of real cells, so they can be reached. The cells come from the parts of MR-2D that no
method may train with: the tuning part for the set `mr-2d-dev`, and the testing part for `mr-2d-test`. One in five is a
wish, such as a perfectly level stress. Nobody knows whether a cell can fulfil it.

The same cells and their official curves are the sets `predict-2d-dev` and `predict-2d-test` of Track P.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

from metareferee.core.cards_in import Recipe, TargetSet
from metareferee.core.encoding import pack_array
from metareferee.geometry.families import PIXELS
from metareferee.prediction import PredictionSet
from metareferee.tracks.crushing import curve, run_crushing

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "datasets/mr_2d"))
from generate import data_cell

RECIPE, MATERIAL = "crush-cell-2d", "house-plastic-1"
STRAIN = np.linspace(0, 0.4, 41)
SETS = {"mr-2d-dev": ("tune", 80, 20), "mr-2d-test": ("test", 160, 40)}
"""Name of the set: part of the data, number of cells, number of wishes."""
SPARE = 1.3
"""Some cells are not certain enough, or their holes close too early, so more of them are crushed than needed."""
SEED = 20261225
UNSURE = {("symmetric", 731), ("symmetric", 936), ("symmetric", 980)}
"""Their drawing depended a little on the processor, so nobody knows which one was crushed. See project/ERRORS.md."""


def choose(a: argparse.Namespace) -> None:
    split, rng, out = json.loads(a.split.read_text()), np.random.default_rng(SEED), {}
    for name, (part, cells, _) in SETS.items():
        lists = {n: list(v) for n, v in split[part].items()}
        for v in lists.values():
            rng.shuffle(v)
        picked: list[tuple[str, int]] = []
        while len(picked) < round(SPARE * cells) and any(lists.values()):  # the families take turns
            picked += [(n, int(v.pop())) for n, v in lists.items() if v]
        out[name] = picked[: round(SPARE * cells)]
        print(f"{name}: {len(out[name])} cells")
    a.out.write_text(json.dumps(out), encoding="utf-8")


def run(a: argparse.Namespace) -> None:
    part, parts = map(int, a.part.split("/"))
    jobs = [(s, n, k) for s, cells in json.loads(a.cells.read_text()).items() for n, k in cells]
    for name, family, number in jobs[part - 1 :: parts]:
        card, raw = run_crushing(data_cell(family, number), Recipe.load(RECIPE), material=MATERIAL)
        row = {"set": name, "family": family, "number": number, "verdict": card.verdict, "reasons": card.reasons,
               "uncertainty": card.uncertainty.get("mesh_difference"),
               "seconds": round(sum(r.seconds for r in raw))}  # fmt: skip
        if raw and len(raw[0].history.get("strain", ())) > 2:
            x, y = curve(raw[0])
            row |= {"reached": float(x[-1]), "stress_MPa": [round(float(v), 5) for v in np.interp(STRAIN, x, y)]}
        print("RESULT " + json.dumps(row), flush=True)


def wish(kind: str, level: float, other: float, start: float) -> np.ndarray:
    """A curve that is drawn by hand. level: first stress. other: last stress as a share of the first one."""
    x, y = STRAIN, np.ones(len(STRAIN))
    if kind in ("rising", "falling"):
        y = 1 + (other - 1) * np.clip((x - start) / (x[-1] - start), 0, 1)
    elif kind == "two levels":
        y = 1 + (other - 1) * np.clip((x - 0.19) / 0.04, 0, 1)
    elif kind != "level":
        raise ValueError(kind)
    rise = np.clip(x / start, 0, 1)
    return level * y * (1.5 * rise - 0.5 * rise**3)  # a rounded corner, as every real plastic has it


def wishes(count: int, levels: np.ndarray, rng: np.random.Generator) -> list[dict]:
    """Levels lie in the range that the cells of the data set really reach."""
    out, kinds = [], ("level", "rising", "falling", "two levels")
    for k in range(count):
        kind, level = kinds[k % 4], float(np.exp(rng.uniform(*np.log(np.quantile(levels, [0.15, 0.85])))))
        other = {"rising": rng.uniform(1.4, 2.5), "falling": rng.uniform(0.4, 0.8), "two levels": rng.uniform(1.4, 2.2)}
        stress = wish(kind, level, float(other.get(kind, 1.0)), float(rng.uniform(0.03, 0.06)))
        out.append(
            {
                "name": f"wish-{k + 1:02d}",
                "kind": "wish",
                "note": kind,
                "stress_MPa": [round(float(v), 5) for v in stress],
            }
        )
    return out


def collect(a: argparse.Namespace) -> None:
    with np.load(a.data, allow_pickle=False) as f:
        inside = (f["strain"] >= 0.1) & (f["strain"] <= 0.4)
        levels = np.nanmean(f["stress_MPa"][:, inside], axis=1)
        pictures = {(str(n), int(k)): p for n, k, p in zip(f["family"], f["number"], f["picture"])}
    recipe, rows = Recipe.load(RECIPE), {}
    for line in a.lines.read_text().splitlines():  # a later line about the same cell replaces an earlier one
        if line.startswith("RESULT "):
            r = json.loads(line[7:])
            rows[r["set"], r["family"], r["number"]] = r
    for folder in ("targets", "predictions"):
        (a.out / folder).mkdir(parents=True, exist_ok=True)
    for name, cells in json.loads(a.cells.read_text()).items():
        _, wanted, drawn = SETS[name]
        found = [rows[name, n, k] for n, k in cells if (name, n, k) in rows and (n, k) not in UNSURE]
        # a mesh difference of exactly zero means that both runs used the same mesh, so nobody checked the curve
        good = [r for r in found if r["verdict"] == "scored" and r["uncertainty"]]
        good = [r for r in good if r.get("reached", 0) >= STRAIN[-1] - 1e-6][:wanted]
        targets = [
            {"name": f"cell-{k + 1:03d}", "kind": "cell", "stress_MPa": r["stress_MPa"]} for k, r in enumerate(good)
        ]
        targets += wishes(drawn, levels, np.random.default_rng([SEED, len(name)]))
        data = {
            "schema": "metareferee/target-set/1", "name": name, "track": "T", "public": True, "recipe": RECIPE,
            "recipe_version": recipe.version, "material": MATERIAL, "licence": "CC-BY-4.0",
            "source": "tools/make_targets.py, from cells of MR-2D that no method may train with, and wishes",
            "strain": [round(float(v), 4) for v in STRAIN], "targets": targets,
        }  # fmt: skip
        TargetSet.from_dict(data, source=name)
        save(data, a.out / "targets" / f"{name}.json")
        other = name.replace("mr-2d", "predict-2d")
        shown = []
        for k, r in enumerate(good):
            packed = pictures.get((r["family"], r["number"]))
            if packed is None:  # the coarse test of the data set gave no curve for this cell, but the official one did
                packed = np.packbits(data_cell(r["family"], r["number"]).shape.solid)
            picture = np.unpackbits(packed).astype(bool).reshape(PIXELS, PIXELS)
            entry = {"name": f"cell-{k + 1:03d}", "family": r["family"], "number": r["number"]}
            shown.append(entry | {"picture": pack_array(picture), "stress_MPa": r["stress_MPa"]})
        about = {k: data[k] for k in ("recipe", "recipe_version", "material", "licence", "strain")}
        cells_too = {"schema": "metareferee/prediction-set/1", "name": other, "track": "P", **about, "cells": shown,
                     "source": "tools/make_targets.py, the cells of the target set " + name}  # fmt: skip
        PredictionSet.from_dict(cells_too, source=other)
        save(cells_too, a.out / "predictions" / f"{other}.json")
        print(
            f"{name}: {len(found)} of {len(cells)} cells were crushed, {len(good)} of {wanted} are used, {drawn} wishes"
        )
        print("  not used:", sum(r["verdict"] != "scored" for r in found), "unresolved or failed")


def save(data: dict, path: pathlib.Path) -> None:
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    c = sub.add_parser("choose")
    for n in ("split", "out"):
        c.add_argument(n, type=pathlib.Path)
    c.set_defaults(act=choose)
    c = sub.add_parser("run")
    c.add_argument("cells", type=pathlib.Path)
    c.add_argument("--part", default="1/1")
    c.set_defaults(act=run)
    c = sub.add_parser("collect")
    for n in ("cells", "data", "lines", "out"):
        c.add_argument(n, type=pathlib.Path)
    c.set_defaults(act=collect)
    a = p.parse_args()
    a.act(a)


if __name__ == "__main__":
    main()
