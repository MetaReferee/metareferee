"""Simple baselines for Track P, which asks: what would the crushing test say about this cell?

    python baselines/predict.py average DATA.npz SPLIT.json predict-2d-dev out.json      cells of about the same weight
    python baselines/predict.py neighbour DATA.npz SPLIT.json predict-2d-dev out.json    the most similar known cell
    python baselines/predict.py trees DATA.npz SPLIT.json predict-2d-dev out.json        boosted decision trees
    python baselines/predict.py kernel DATA.npz SPLIT.json predict-2d-dev out.json       a weighted mixture of all cells
    python baselines/predict.py guesser - - predict-2d-dev out.json --level instant      our own fast guesser

They learn only from the training part of MR-2D. `trees` needs the package scikit-learn. The curves of the data set come
from a coarser mesh than the official ones, so even a perfect method keeps an error of about 4%.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

from metareferee.core.cards_in import Material
from metareferee.core.design import Design, Grid
from metareferee.guess import about as facts_of
from metareferee.guess import guess
from metareferee.guess.numbers import for_network, load_numbers, shape_numbers
from metareferee.prediction import PredictionSet

sys.path.insert(0, str(pathlib.Path(__file__).parent))
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "datasets/mr_2d"))
from lookup import WIDTH, known_cells
from split import distances, pictures, waves

CODE = "https://github.com/MetaReferee/metareferee/blob/main/baselines/predict.py"
FLOOR = 0.05
"""MPa. It is added to every stress before the logarithm, so that tiny stresses do not dominate."""
SIMILAR_WEIGHT = 50
"""So many cells with the closest solid share are averaged."""
REACH, SMOOTH = 6.0, 0.003
"""How far the influence of a known cell reaches, and how much its curve is smoothed. Chosen with the tuning part."""


def average(known: dict, solids: np.ndarray, strain: np.ndarray, material: Material) -> tuple[np.ndarray, str]:
    """The average curve of the known cells that are about as heavy. This uses nothing but the solid share."""
    own = np.log(np.array([np.interp(strain, known["strain"], s) for s in known["stress_MPa"]]) + FLOOR)
    share, out = known["picture_share"], []
    for solid in solids:
        near = np.argsort(np.abs(share - solid.mean()), kind="stable")[:SIMILAR_WEIGHT]
        out.append(np.exp(own[near].mean(0)) - FLOOR)
    return np.array(out), f"The average curve of the {SIMILAR_WEIGHT} known cells whose solid share is closest."


def neighbour(known: dict, solids: np.ndarray, strain: np.ndarray, material: Material) -> tuple[np.ndarray, str]:
    """The curve of the most similar known cell. The curve is moved up or down if the new cell is heavier or lighter."""
    a, b = waves(known["solid"]), waves(solids)
    own = np.array([np.interp(strain, known["strain"], s) for s in known["stress_MPa"]])
    a[:, 0], b[:, 0] = (
        3 * known["picture_share"],
        3 * solids.mean((1, 2)),
    )  # a different weight counts as a distance too
    nearest = distances(b, a).argmin(1)
    ratio = solids.mean((1, 2)) / known["picture_share"][nearest]
    text = "The known curve of the most similar cell, scaled with the square of the ratio of both solid shares."
    return own[nearest] * ratio[:, None] ** 2, text


def quick_numbers(known: dict, solids: np.ndarray, material: Material) -> tuple[np.ndarray, np.ndarray]:
    """The same 38 numbers that the fast guesser gets, for the known cells and for the new ones."""

    def numbers(cells: np.ndarray) -> np.ndarray:
        return np.array([for_network(shape_numbers(c), load_numbers(c, material)) for c in cells])

    return known["numbers"] if "numbers" in known else numbers(known["solid"]), numbers(solids)


def kernel(known: dict, solids: np.ndarray, strain: np.ndarray, material: Material) -> tuple[np.ndarray, str]:
    """Kernel ridge regression with the quick numbers, as in the notebook examples/first_steps_mr_2d.ipynb."""
    x, new = quick_numbers(known, solids, material)
    own = np.log(np.array([np.interp(strain, known["strain"], s) for s in known["stress_MPa"]]) + FLOOR)
    good, middle = np.isfinite(x).all(1), own.mean(0)
    mean, spread = x[good].mean(0), x[good].std(0) + 1e-9
    a, b = (np.clip((v - mean) / spread, -5, 5) for v in (x[good], new))

    def similar(p: np.ndarray, q: np.ndarray) -> np.ndarray:
        return np.exp(-((p**2).sum(1)[:, None] + (q**2).sum(1) - 2 * p @ q.T) / (2 * REACH**2))

    weights = np.linalg.solve(similar(a, a) + SMOOTH * np.eye(len(a)), own[good] - middle)
    text = "Mixes the curves of all known cells. Cells with similar quick numbers count more (kernel ridge regression)."
    return np.exp(similar(b, a) @ weights + middle) - FLOOR, text


def trees(known: dict, solids: np.ndarray, strain: np.ndarray, material: Material) -> tuple[np.ndarray, str]:
    """Boosted decision trees that get the same quick numbers as the fast guesser, but no picture."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    x, new = quick_numbers(known, solids, material)
    own = np.log(np.array([np.interp(strain, known["strain"], s) for s in known["stress_MPa"]]) + FLOOR)
    middle = own.mean(0)
    shapes = np.linalg.svd(own - middle, full_matrices=False)[2][:8]
    strength = (own - middle) @ shapes.T
    good = np.isfinite(x).all(1)
    found = []
    for k in range(len(shapes)):
        model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, l2_regularization=1.0, random_state=0)
        found.append(model.fit(x[good], strength[good, k]).predict(new))
    text = "Boosted decision trees with 38 quick numbers of each cell. Each curve is a mixture of eight typical shapes."
    return np.exp(np.array(found).T @ shapes + middle) - FLOOR, text


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("how", choices=("average", "neighbour", "trees", "kernel", "guesser"))
    p.add_argument("data", type=pathlib.Path)
    p.add_argument("split", type=pathlib.Path)
    p.add_argument("cells", help="name or file of the set of cells")
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--level", default="instant", choices=("instant", "rough"))
    p.add_argument("--numbers", type=pathlib.Path, help="quick numbers of the data set, to save time")
    a = p.parse_args()
    cells = PredictionSet.load(a.cells)
    names, solids = list(cells.pictures), np.array(list(cells.pictures.values()))
    began, curves = time.perf_counter(), {}
    if a.how == "guesser":
        for name, solid in zip(names, solids):
            g = guess(Design(name, Grid(solid), np.eye(2) * WIDTH, load_direction=(0.0, 1.0)), a.level)
            rows = {"stress_MPa": g.stress_MPa, "low_MPa": g.low_MPa, "high_MPa": g.high_MPa}
            curves[name] = {k: np.interp(cells.strain, g.strain, v).round(5).tolist() for k, v in rows.items()}
        facts = facts_of(a.level)
        title = {"instant": "Fast guesser, instant level", "rough": "Fast guesser, rough level"}[a.level]
        summary = {"instant": "Five small networks that look at the picture and at 38 quick numbers.",
                   "rough": "A very rough crushing test, corrected by five small networks."}[a.level]  # fmt: skip
        simulations = facts["training_cells"] + facts.get("more_cells", 0)
    else:
        known = known_cells(a.data, a.split)
        known["solid"] = pictures(known["picture"])
        known["picture_share"] = known["solid"].mean((1, 2))
        if a.numbers:
            with np.load(a.numbers, allow_pickle=False) as f:
                at = {(n, int(k)): v for n, k, v in zip(f["family"], f["number"], f["numbers"])}
            known["numbers"] = np.array([at[n, int(k)] for n, k in zip(known["family"], known["number"])])
        method = {"average": average, "neighbour": neighbour, "trees": trees, "kernel": kernel}[a.how]
        found, summary = method(known, solids, cells.strain, Material.load(cells.material))
        found[:, 0] = 0
        curves = {n: {"stress_MPa": np.maximum(y, 0).round(5).tolist()} for n, y in zip(names, found)}
        title = {"average": "Average of equal weight", "neighbour": "Nearest neighbour", "trees": "Boosted trees",
                 "kernel": "Weighted mixture"}[a.how]  # fmt: skip
        simulations = len(known["solid"])
    seconds = (time.perf_counter() - began) / len(names)
    data = {
        "schema": "metareferee/predictions/1", "set": cells.name,
        "method": {"name": title, "summary": summary, "code": CODE}, "submitted_by": "MetaReferee",
        "training": {"data": "MR-2D 0.1, training part", "simulations": simulations},
        "seconds_per_cell": round(seconds, 3), "curves": curves,
    }  # fmt: skip
    if a.how == "guesser":
        data["stated_share"] = 0.9
    a.out.write_text(json.dumps(data) + "\n", encoding="utf-8")
    print(f"{len(curves)} curves in {a.out}, {seconds:.2f} seconds per cell")


if __name__ == "__main__":
    main()
