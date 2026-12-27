"""Make the tables of README.md from the facts that the training program wrote.

    python training/fast_guesser/report.py results/trained.txt

The file holds one line for each training. It begins with TRAINED and comes from train.py. The two finished networks
bring their own facts.
"""

from __future__ import annotations

import json
import pathlib
import sys

from metareferee.guess import LEVELS, about

FAMILIES = ("honeycomb", "re-entrant", "noise", "symmetric", "voronoi")
LIMITS = {"known": 0.08, "new": 0.15, "range": (0.87, 0.93), "tenth": 0.90}
"""What the plan of the project asked for before the networks may be called ready."""


def percent(v: float) -> str:
    return f"{100 * v:.1f}%" if v < 0.1 else f"{100 * v:.0f}%"


def quality(facts: dict[str, dict]) -> None:
    print("| | " + " | ".join(f"`{n}`" for n in facts) + " |\n| --- |" + " --- |" * len(facts))
    rows = {
        "Typical error of the curve (median)": lambda f: percent(f["test"]["median_error"]),
        "Nine in ten cells stay below": lambda f: percent(f["test"]["nine_in_ten_below"]),
        **{f"Typical error, {n}": lambda f, n=n: percent(f["test"]["by_family"][n]) for n in FAMILIES},
        "Complete curves inside of the stated range (promised: 90%)": lambda f: percent(f["test"]["inside_range"]),
        "The same for each family": lambda f: ", ".join(
            percent(f["test"]["inside_range_by_family"][n]) for n in FAMILIES
        ),
        "Best tenth for energy that is also in the best tenth of the guess": lambda f: percent(
            f["test"]["best_tenth_found"]
        ),
    }
    for name, value in rows.items():
        print(f"| {name} | " + " | ".join(value(f) for f in facts.values()) + " |")


def experiments(rows: list[dict]) -> None:
    """One table for each question: how much data, which input, and a family that the network has never seen."""

    def find(level: str, **wanted) -> dict | None:
        usual = {"share": 1.0, "shuffled": False, "without": None, "blind": []}
        fits = [r for r in rows if r["level"] == level and all(r[k] == v for k, v in (usual | wanted).items())]
        return fits[-1] if fits else None

    def line(name: str, value, **wanted) -> None:
        found = [find(level, **wanted) for level in LEVELS]
        print(f"| {name} | " + " | ".join(value(r) if r else "–" for r in found) + " |")

    def error(r: dict) -> str:
        return percent(r["test"]["median_error"])

    head = "| " + " | ".join(f"`{n}`" for n in LEVELS) + " |\n| --- |" + " --- |" * len(LEVELS)
    print("\n| Share of the training cells " + head)
    for share in (0.1, 0.25, 0.5, 1.0):
        line(f"{share:.0%}", error, share=share)
    print("\n| What is changed " + head)
    line("Nothing", error)
    line("The network does not see the picture", error, blind=["picture"])
    line("It does not see the numbers for the shape", error, blind=["shape"])
    line("It does not see the stiffness, the stress and the buckling", error, blind=["load"])
    line("The answers are mixed up", error, shuffled=True)
    print("\n| Family that is left out of the training " + head)
    for n in FAMILIES:
        line(n, lambda r, n=n: percent(r["test"]["by_family"][n]), without=n)


def main() -> None:
    quality({n: about(n) for n in LEVELS})
    if len(sys.argv) > 1:
        lines = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
        experiments([json.loads(x[8:]) for x in lines if x.startswith("TRAINED ")])


if __name__ == "__main__":
    main()
