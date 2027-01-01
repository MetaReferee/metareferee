"""Compare the two plane steel samples with their measured average curves, by the rules of evaluate.py.

    python studies/printed_lattices/steel.py studies/printed_lattices/results/calculated.csv RAW OUT

RAW is a folder with the two published tables of the slow test. Their columns are the strain, the average stress of all
samples in MPa, and its spread. The files belong to their authors and are not stored in this repository.

The plan counts the strain over the whole height of a sample. The authors do not say if they leave out the two end
plates, so the second row of each sample shows the distance for a strain that counts only the lattice between them.
"""

from __future__ import annotations

import csv
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from evaluate import AT, UNTIL, figures, on_the_grid, read_calculated, settled

FILES = {"re-entrant": "mean_INVH2D_quasistatic.txt", "missing-rib": "mean_2DCMRquasistatic_final.txt"}

LATTICE_SHARE = 0.953  # of the height of both drawings; each of the two plates is 0.3 mm thick


def main(calculated: pathlib.Path, raw: pathlib.Path, out: pathlib.Path) -> None:
    curves, rows = read_calculated(calculated), []
    for name, file in FILES.items():
        table = np.genfromtxt(raw / file, skip_header=0, invalid_raise=False)
        x, y, spread = table[np.isfinite(table).all(1)].T
        measured = on_the_grid(settled(x, y), y)
        at = (x > 0.05) & (x < UNTIL)
        scatter = float(np.mean(spread[at]) / np.mean(y[at]))
        for strain_over, share in ("the whole sample", 1.0), ("the lattice alone", LATTICE_SHARE):
            ours = curves["steel", name]
            ours = np.interp(AT, AT[: len(ours)] / share, ours, right=np.nan)
            row = {"lattice": name, "strain_over": strain_over, "spread_of_samples": scatter}
            row |= figures(ours[np.isfinite(ours)], measured)
            rows.append(row)
            print(
                f"{name}, strain over {strain_over}: distance {row['distance']:.1%}, "
                f"energy {row['energy_calculated'] / row['energy_measured']:.2f} times the measured one, "
                f"the samples spread by {scatter:.1%}"
            )
    with (out / "steel_against_test.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows({k: f"{v:.5g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)


if __name__ == "__main__":
    main(*map(pathlib.Path, sys.argv[1:4]))
