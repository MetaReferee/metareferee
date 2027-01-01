"""Two looks at the printed plastic lattices that the plan does not have, added after the measured curves were opened.

    python studies/printed_lattices/extra.py CALCULATED MEASURED OUT

CALCULATED is results/calculated.csv, and MEASURED the folder with one table for each lattice (see convert.py).

1. What if all calculated stresses are multiplied by one common number? The best number is chosen with the measured
   curves, so this is no test of the referee. It only tells how much of the distance is one common step, and how much is
   a wrong shape.
2. Is the calculated energy further too high in light lattices than in heavy ones?
3. In which lattices does the average measured stress fall by more than half behind its peak, as if the samples had
   broken? The programs of this project do not know cracks.
"""

from __future__ import annotations

import csv
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from evaluate import AT, average, read_calculated, read_measured

from metareferee.metrics.curves import curve_error

HERE, STEP = pathlib.Path(__file__).resolve().parent, AT[1] - AT[0]


def main(calculated: pathlib.Path, measured: pathlib.Path, out: pathlib.Path) -> None:
    ours = read_calculated(calculated)
    with (HERE / "results" / "shapes.csv").open(encoding="utf-8") as f:
        share = {r["lattice"]: float(r["solid_share"]) for r in csv.DictReader(f) if r["in_the_main_results"] == "True"}
    pairs, ratio = {}, {}
    for name in share:
        a, b = ours["sample", name], average(read_measured(measured / f"{name}.csv"))[0]
        n = min(len(a), len(b))
        pairs[name], ratio[name] = (a[:n], b[:n]), a[:n].sum() / b[:n].sum()
    with (out / "common_factor.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["all_stresses_times", "middle_distance", "within_10_percent", "within_20_percent", "lattices"])
        for k in np.round(np.arange(0.7, 1.051, 0.01), 2):
            d = np.array([curve_error(k * a, b) for a, b in pairs.values()])
            w.writerow([k, f"{np.median(d):.4f}", (d < 0.1).sum(), (d < 0.2).sum(), len(d)])
            if k in (0.83, 0.85, 1.0):
                print(f"all stresses times {k}: middle {np.median(d):.1%}, within 10%: {(d < 0.1).sum()} of {len(d)}")
    for text, which in (
        ("less than 35%", lambda s: s < 0.35),
        ("35% to 50%", lambda s: 0.35 <= s < 0.5),
        ("50% and more", lambda s: s >= 0.5),
    ):
        q = np.array([ratio[n] for n in share if which(share[n])])
        print(f"{text} solid: {len(q)} lattices, calculated energy {np.median(q):.2f} times the measured one", end="")
        print(f" ({q.min():.2f} to {q.max():.2f})")
    for file in sorted(measured.glob("*.csv")):
        b = average(read_measured(file))[0]
        high = np.maximum.accumulate(b)
        if (b < high / 2).any():
            at = int(np.argmax(b < high / 2))
            print(f"{file.stem}: the measured stress falls below half of its peak at {at * STEP:.1%} strain")


if __name__ == "__main__":
    main(*map(pathlib.Path, sys.argv[1:4]))
