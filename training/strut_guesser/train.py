"""Train the guesser for lattices of struts in space with the data set MR-Truss.

    pip install jax optax
    python training/strut_guesser/train.py datasets/mr_truss model.npz

It works like the instant level of the fast guesser for plane cells, but without a picture: five small networks look at
30 quick numbers of a lattice (metareferee/guess/struts.py) and expect its crushing curve up to 40% strain.

Options for experiments: --share 0.25 uses a quarter of the training lattices, --shuffle mixes up the answers (the model
must then fail, or the data leaks), --without cubic leaves out a family.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

from metareferee.guess.struts import STRUT_LOAD, STRUT_SHAPE, for_strut_network

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "fast_guesser"))
import train as plane

FLOOR = 0.002
"""MPa. It is added to every stress before the logarithm. Lattices of struts are much softer than plane cells."""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=pathlib.Path)
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--copies", type=int, default=5)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--rate", type=float, default=2e-3)
    p.add_argument("--share", type=float, default=1.0)
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--without")
    a = p.parse_args()
    began, plane.FLOOR = time.time(), FLOOR

    split = json.loads((a.folder / "split.json").read_text(encoding="utf-8"))
    with np.load(a.folder / "house-plastic-1.npz", allow_pickle=False) as f:
        family, number, solid = f["family"], f["number"], f["true_solid_share"].astype(float)
        x, real = for_strut_network(f["numbers"].astype(float)), plane.curves(f)
    side = np.full(len(family), "none", dtype="<U5")
    for part, table in split.items():
        if part in ("train", "tune", "test"):
            for n, numbers_of in table.items():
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
    centre, size = goal[training].mean(0), goal[training].std()
    wanted = ((goal - centre) / size).astype(np.float32)
    basis = np.linalg.svd(wanted[training], full_matrices=False)[2][: plane.PARTS]
    left_out = np.random.default_rng(1).permutation(np.arange(len(training)) % max(a.copies, 5))
    copies = [plane.train(s, [(None, x[training[left_out != s]], wanted[training[left_out != s]], 128)],
                          basis, a.steps, a.rate, False, 0) for s in range(a.copies)]  # fmt: skip

    def guess(chosen: np.ndarray, of=None) -> np.ndarray:
        """Logarithm of the stress for each copy."""
        none = np.zeros((len(chosen), 1, 1), np.float32)
        return np.array([np.asarray(plane.answer(w, none, x[chosen])) @ basis for w in of or copies]) * size + centre

    unseen = [training[left_out == s] for s in range(a.copies)]
    off = np.concatenate([goal[k] - guess(k, [w])[0] for k, w in zip(unseen, copies)])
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
        rows[part] |= {"inside_range": float(ok.mean()), "best_tenth_found": len(best & picked) / tenth,
                       "inside_range_by_family": {n: float(ok[family[chosen] == n].mean())
                                                  for n in sorted(set(family.tolist()))}}  # fmt: skip
        check = {
            "check_family": family[chosen[:3]],
            "check_number": number[chosen[:3]],
            "check_answers": each.mean(0)[:3],
        }
    about = {"level": "struts", "copies": a.copies, "steps": a.steps, "rate": a.rate, "share": a.share,
             "shuffled": a.shuffle, "without": a.without, "training_cells": len(training),
             "minutes": round((time.time() - began) / 60, 1), **rows}  # fmt: skip
    model = {f"{k}.{n}": v.astype(np.float16 if v.ndim > 1 else np.float32) for k, w in enumerate(copies)
             for n, v in w.items()}  # fmt: skip
    np.savez_compressed(
        a.out, about=json.dumps(about), strain=plane.GRID, floor=FLOOR, mean=mean, spread=spread, centre=centre,
        size=size, basis=basis, typical=typical, names=np.array([*STRUT_SHAPE, *STRUT_LOAD]), **check, **model,
        **{f"hard.{k}": v.astype(np.float32) for k, v in hard["weights"].items()},
    )  # fmt: skip
    print("TRAINED " + json.dumps(about), flush=True)


if __name__ == "__main__":
    main()
