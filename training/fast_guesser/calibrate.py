"""Make the stated ranges of the fast guesser right for the official test.

    python baselines/predict.py guesser - - predict-2d-dev guess.json --level rough
    python training/fast_guesser/calibrate.py src/metareferee/data/guess/house-plastic-1-rough.npz guess.json

The networks learn from MR-2D, whose test uses a coarser mesh than the official one. So a range that is right for the
data set is a little too narrow for the official test. This program compares the guesses for the development cells with
their official curves. Then it changes the width of all ranges by one common factor, so that nine in ten of these curves
lie inside from beginning to end. The testing cells are not used here, so they show afterwards whether it worked.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

from metareferee.prediction import FIRST_STRAIN, PredictionSet, read_predictions


def needed_factor(answer: dict, cells: PredictionSet, floor: float, promised: float) -> float:
    """By this factor, the ranges must become wider, so that the promised share of whole curves lies inside.

    The range is a distance above and below the guess on a scale with logarithms, as in metareferee/guess/__init__.py.
    """
    late, needed = cells.strain >= FIRST_STRAIN - 1e-9, []
    for name, real in cells.curves.items():
        middle, high = (np.log(np.array(answer["curves"][name][k])[late] + floor) for k in ("stress_MPa", "high_MPa"))
        needed.append((np.abs(np.log(np.maximum(real[late], 0) + floor) - middle) / (high - middle)).max())
    last = min(int(np.ceil(promised * (len(needed) + 1))), len(needed)) - 1
    return float(np.sort(needed)[last])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", type=pathlib.Path)
    p.add_argument("answer", type=pathlib.Path, help="guesses of this model for a set of cells")
    a = p.parse_args()
    answer = read_predictions(a.answer)
    cells = PredictionSet.load(answer["set"])
    with np.load(a.model, allow_pickle=False) as f:
        model = {k: f[k] for k in f.files}
    about = json.loads(str(model["about"]))
    if "official" in about["range"]:
        raise SystemExit("The ranges of this model were adjusted before. Please begin with a new one from train.py.")
    factor = needed_factor(answer, cells, float(model["floor"]), about["range"]["promised"])
    about["range"]["width"] *= factor
    about["range"]["official"] = {"set": cells.name, "cells": len(cells.curves), "factor": round(factor, 4)}
    for name in ("inside_range", "inside_range_by_family"):  # these shares belong to the ranges as they were before
        about["test"][f"{name}_before"] = about["test"].pop(name)
    model["about"] = np.array(json.dumps(about))
    np.savez_compressed(a.model, **model)
    print(f"The ranges are now {factor:.3f} times as wide as before.")


if __name__ == "__main__":
    main()
