"""Teach the guesser for lattices of struts in space with the data set MR-Truss.

    pip install jax optax
    python training/strut_guesser/train.py datasets/mr_truss model.npz

The guess for a new lattice is a mixture of the crushing curves of all known lattices. The more similar a known lattice
is in 30 quick numbers (metareferee/guess/struts.py), the more it counts. The usual name is kernel ridge regression.
Five such guessers each leave out a fifth of the known patterns. How far they are apart shows how uncertain a guess is.

Options for experiments: --share 0.25 uses a quarter of the training lattices, --shuffle mixes up the answers (the guess
must then fail, or the data leaks), --without cubic leaves out a family.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

from metareferee.guess.struts import STRUT_LOAD, STRUT_SHAPE, for_strut_network, likeness

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "fast_guesser"))
import train as plane

FLOOR = 0.002
"""MPa. It is added to every stress before the logarithm. Lattices of struts are much softer than plane cells."""
SCALES = (5.0, 10.0, 20.0, 40.0)
"""Tried distances at which a known lattice counts only a third as much as an equal one."""
CARE = (0.003, 0.01, 0.03, 0.1)
"""Tried amounts of care. More care means that no single lattice counts very much."""


def weights(known: np.ndarray, wanted: np.ndarray, scale: float, care: float) -> np.ndarray:
    table = likeness(known, known, scale)
    return np.asarray(np.linalg.solve(table + care * np.eye(len(known)), wanted))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=pathlib.Path)
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--copies", type=int, default=5)
    p.add_argument("--share", type=float, default=1.0)
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--without")
    a = p.parse_args()
    began, plane.FLOOR = time.time(), FLOOR

    split = json.loads((a.folder / "split.json").read_text(encoding="utf-8"))
    with np.load(a.folder / "house-plastic-1.npz", allow_pickle=False) as f:
        family, number, pattern, solid = f["family"], f["number"], f["pattern"], f["true_solid_share"].astype(float)
        x, real = for_strut_network(f["numbers"].astype(float)), plane.curves(f)
    side = np.full(len(family), "none", dtype="<U5")
    for part in ("train", "tune", "test"):
        for n, numbers_of in split[part].items():
            side[(family == n) & np.isin(number, numbers_of)] = part
    keep = np.isfinite(x).all(1) & (real.max(1) > 0)
    training = np.flatnonzero((side == "train") & keep & (family != (a.without or "")))
    rng = np.random.default_rng(0)
    if a.share < 1:
        training = np.sort(rng.permutation(training)[: round(a.share * len(training))])
    answers = real.copy()
    if a.shuffle:
        answers[training] = answers[rng.permutation(training)]

    goal = plane.goal_level(answers)
    mean, spread = x[training].mean(0), x[training].std(0) + 1e-9
    x = np.clip((x - mean) / spread, -5, 5).astype(np.float32)
    centre = goal[training].mean(0)
    basis = np.linalg.svd(goal[training] - centre, full_matrices=False)[2][: plane.PARTS]
    wanted = (goal - centre) @ basis.T

    # the tuning part decides how far a known lattice reaches, and how careful the mixture is
    tune, tried = np.flatnonzero((side == "tune") & keep), {}
    for scale in SCALES:
        near = likeness(x[tune], x[training], scale)
        for care in CARE:
            found = near @ weights(x[training], wanted[training], scale, care) @ basis + centre
            tried[scale, care] = float(np.median(plane.errors(np.exp(found) - FLOOR, real[tune])))
    scale, care = min(tried, key=lambda k: tried[k])

    # each copy leaves out other lattices. Those with the same pattern behave alike, so they go together.
    names, which = np.unique(pattern[training], return_inverse=True)
    left_out = np.random.default_rng(1).permutation(np.arange(len(names)) % max(a.copies, 5))[which]
    copies = np.zeros((a.copies, len(training), len(basis)), np.float32)
    for k in range(a.copies):
        copies[k, left_out != k] = weights(x[training[left_out != k]], wanted[training[left_out != k]], scale, care)

    def guess(chosen: np.ndarray, of: np.ndarray = copies) -> np.ndarray:
        """Logarithm of the stress for each copy."""
        near = likeness(x[chosen], x[training], scale)
        return np.array([near @ w @ basis for w in of]) + centre

    unseen = [training[left_out == k] for k in range(a.copies)]
    off = np.concatenate([goal[k] - guess(k, copies[i : i + 1])[0] for i, k in enumerate(unseen)])
    typical = np.sqrt((off**2).mean(0))
    hard = plane.learn_difficulty(x[np.concatenate(unseen)], plane.needed_width(off, typical))
    rows = {}
    for part in ("tune", "test"):
        chosen = np.flatnonzero((side == part) & keep)
        each = guess(chosen)
        e = plane.errors(np.exp(each.mean(0)) - FLOOR, real[chosen])
        rows[part] = {
            "cells": len(chosen), "median_error": float(np.median(e)), "nine_in_ten_below": float(np.quantile(e, 0.9)),
            "by_family": {n: float(np.median(e[family[chosen] == n])) for n in sorted(set(family.tolist()))},
        }  # fmt: skip
        if part == "tune":
            reach = plane.honest_range(each, real[chosen], typical, plane.difficulty(hard, x[chosen]))
            rows["range"] = reach | {"hard_middle": hard["middle"], "hard_size": hard["size"]}
            continue
        width = plane.widths(each, plane.difficulty(hard, x[chosen]), reach)
        ok = plane.needed_width(plane.goal_level(real[chosen]) - each.mean(0), typical) <= width
        energy = [np.trapezoid(y, plane.GRID, axis=1) / solid[chosen]
                  for y in (real[chosen], np.exp(each.mean(0)) - FLOOR)]  # fmt: skip
        tenth = max(1, len(chosen) // 10)
        best, picked = (set(np.argsort(-v)[:tenth].tolist()) for v in energy)
        i, j = np.triu_indices(len(chosen), 1)
        alike = np.abs(np.log(solid[chosen][i] / solid[chosen][j])) < 0.1
        order = np.sign(energy[0][i] - energy[0][j]) == np.sign(energy[1][i] - energy[1][j])
        rows[part] |= {"inside_range": float(ok.mean()), "best_tenth_found": len(best & picked) / tenth,
                       "pairs_in_order": float(order[alike].mean()),
                       "inside_range_by_family": {n: float(ok[family[chosen] == n].mean())
                                                  for n in sorted(set(family.tolist()))}}  # fmt: skip
        check = {
            "check_family": family[chosen[:3]],
            "check_number": number[chosen[:3]],
            "check_answers": each.mean(0)[:3],
        }
    about = {"level": "struts", "kind": "mixture of known lattices", "copies": a.copies, "scale": scale, "care": care,
             "share": a.share, "shuffled": a.shuffle, "without": a.without, "training_cells": len(training),
             "minutes": round((time.time() - began) / 60, 1), **rows}  # fmt: skip
    np.savez_compressed(
        a.out, about=json.dumps(about), strain=plane.GRID, floor=FLOOR, mean=mean, spread=spread, centre=centre,
        basis=basis, typical=typical, names=np.array([*STRUT_SHAPE, *STRUT_LOAD]), scale=scale, known=x[training],
        weights=copies, **check, **{f"hard.{k}": v.astype(np.float32) for k, v in hard["weights"].items()},
    )  # fmt: skip
    print("TRAINED " + json.dumps(about), flush=True)


if __name__ == "__main__":
    main()
