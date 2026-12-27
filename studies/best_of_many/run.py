"""How much does "best of many" flatter a method? See PLAN.md.

    python studies/best_of_many/run.py studies/best_of_many/results

It only needs the data set MR-2D and takes some seconds.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib

import numpy as np
from scipy.special import gammaln

ROOT = pathlib.Path(__file__).parents[2]
TRIES = (1, 2, 5, 10, 30, 100, 300, 1000)
SKILLS = {"without skill": 1.0, "beginner": 0.10, "advanced": 0.03, "expert": 0.01}
UNTIL = np.linspace(0, 0.4, 41)


def curves(folder: pathlib.Path, part: str) -> np.ndarray:
    """Stresses of all cells of one part up to 40% strain. Behind the end of a test, the last stress counts."""
    chosen = json.loads((folder / "split.json").read_text(encoding="utf-8"))[part]
    out = []
    with np.load(folder / "house-plastic-1.npz", allow_pickle=False) as f:
        for name, number, y in zip(f["family"], f["number"], f["stress_MPa"].astype(float)):
            if int(number) in chosen.get(str(name), ()):
                known = np.isfinite(y)
                out.append(np.interp(UNTIL, f["strain"][known], y[known]))
    return np.array(out)


def errors(wanted: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Curve error of every known cell against every wanted curve, the smallest ones first."""
    square = (wanted**2).sum(1)[:, None] + (known**2).sum(1)[None] - 2 * wanted @ known.T
    return np.sort(np.sqrt(np.maximum(square, 0) / (wanted**2).sum(1)[:, None]), axis=1)


def best_of(sorted_errors: np.ndarray, tries: int) -> np.ndarray:
    """Average error of the best of some proposals, drawn without repetition. One row for each wanted curve.

    The k-th best design of a group of n is the best one of the draw if the other tries - 1 come from the n - k worse
    ones. The number of such draws, divided by the number of all draws, is its probability.
    """
    n = sorted_errors.shape[1]
    tries = min(tries, n)
    k = np.arange(1, n - tries + 2)
    ways = lambda a, b: gammaln(a + 1) - gammaln(b + 1) - gammaln(a - b + 1)  # noqa: E731
    share = np.exp(ways(n - k, tries - 1) - ways(n, tries))
    return np.asarray(sorted_errors[:, : len(k)] @ share)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--data", type=pathlib.Path, default=ROOT / "datasets/mr_2d")
    a = p.parse_args()
    wanted, known = curves(a.data, "test"), curves(a.data, "train")
    e = errors(wanted, known)
    print(f"{len(wanted)} wanted curves, {len(known)} known cells")
    a.out.mkdir(parents=True, exist_ok=True)
    typical: dict[str, np.ndarray] = {}
    with (a.out / "typical_error.csv").open("w", newline="") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(["program", "group", *TRIES])
        for name, share in SKILLS.items():
            size = round(share * len(known))
            group = e[:, :size]
            typical[name] = np.array([np.median(best_of(group, t)) for t in range(1, min(3000, size) + 1)])
            row = [round(float(typical[name][min(t, size) - 1]), 4) for t in TRIES]
            table.writerow([name, size, *row])
            print(f"{name:14s} group of {size:4d}: " + ", ".join(f"best of {t}: {v:.3f}" for t, v in zip(TRIES, row)))
    names = list(SKILLS)
    with (a.out / "tries_to_look_as_good.csv").open("w", newline="") as f:
        table = csv.writer(f, lineterminator="\n")
        table.writerow(["weaker program", "better program with one try", "its error", "tries of the weaker one"])
        for i, weak in enumerate(names):
            for better in names[i + 1 :]:
                goal = typical[better][0]
                needed = int(np.argmax(typical[weak] <= goal)) + 1 if (typical[weak] <= goal).any() else 0
                table.writerow([weak, better, round(float(goal), 4), needed])
                print(f"{weak} needs {needed} tries to look as good as {better} with one try ({goal:.3f})")


if __name__ == "__main__":
    main()
