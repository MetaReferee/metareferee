"""The baseline of a person with a catalogue: take the textbook lattice whose curve lies closest to the wanted one.

    python baselines/textbook.py mr-2d-dev out/textbook-1 --tries 1

The catalogue holds a triangle lattice, a re-entrant one, a honeycomb and a square one, pressed along both directions,
with 10% to 50% solid. Their curves come from the official test. Between two known weights, the curve is estimated. So
this method may choose the pattern, the direction and the weight, but it never changes a shape.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

from metareferee.core.cards_in import TargetSet
from metareferee.core.design import Design
from metareferee.geometry.density import at_density
from metareferee.geometry.library import textbook
from metareferee.metrics.curves import curve_error
from metareferee.tracks.references import table

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from lookup import WIDTH, write

FLOOR = 0.05
"""MPa. It is added to every stress before the logarithm, so that tiny stresses do not dominate."""
WEIGHTS = 80
"""So many weights between the lightest and the heaviest known one are considered for each lattice."""


def known_rows(recipe: str, material: str) -> list[dict]:
    found = table(recipe)
    if found is None:
        raise SystemExit(f"The textbook lattices were not calculated with the present version of the recipe {recipe}.")
    return [r for r in found["rows"] if r["plane"] and r["material"] == material]


def catalogue(rows: list[dict], strain: np.ndarray) -> list[tuple[str, float, np.ndarray]]:
    """Lattice, solid share and expected curve."""
    out: list[tuple[str, float, np.ndarray]] = []
    for name in sorted({r["lattice"] for r in rows}):
        own = sorted((r for r in rows if r["lattice"] == name), key=lambda r: r["density"])
        weight = np.log([r["density"] for r in own])
        curves = np.log(np.array([np.interp(strain, r["strain"], r["stress_MPa"]) for r in own]).clip(0) + FLOOR)
        for w in np.linspace(weight[0], weight[-1], WEIGHTS):
            between = np.array([np.interp(w, weight, c) for c in curves.T])
            out.append((name, float(np.exp(w)), np.exp(between) - FLOOR))
    return out


def choose(
    known: list[tuple[str, float, np.ndarray]], wanted: np.ndarray, tries: int
) -> list[tuple[str, float, float]]:
    """The closest lattices with their expected errors. Two tries differ in the pattern, or by 5% in the weight."""
    found: list[tuple[str, float, float]] = []
    errors = [curve_error(c, wanted) for _, _, c in known]
    for k in np.argsort(errors, kind="stable"):
        name, weight, _ = known[k]
        if all(name != n or abs(np.log(weight / w)) > 0.05 for n, w, _ in found):
            found.append((name, weight, float(errors[k])))
        if len(found) == tries:
            break
    return found


def design(name: str, weight: float) -> Design:
    pattern, sideways, _ = name.partition(", sideways")
    d = at_density(textbook(pattern, density=weight, cell_mm=WIDTH), weight)
    load = (1.0, 0.0) if sideways else (0.0, 1.0)
    return Design(f"{name}, {weight:.1%} solid", d.shape, d.cell_mm, d.periodic, load, d.stated, d.origin)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("targets")
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--tries", type=int, choices=(1, 10, 100), default=1)
    a = p.parse_args()
    targets = TargetSet.load(a.targets)
    rows = known_rows(targets.recipe, targets.material)
    known, chosen = catalogue(rows, targets.strain), {}
    for name, wanted in targets.curves.items():
        chosen[name] = choose(known, wanted, a.tries)
    about = {
        "method": {
            "name": "Textbook",
            "summary": "The textbook lattice whose curve lies closest, at the best weight.",
            "code": "https://github.com/MetaReferee/metareferee/blob/main/baselines/textbook.py",
        },
        "submitted_by": "MetaReferee",
        "targets": targets.name,
        "tries": a.tries,
        "training": {"data": "The textbook lattices of the referee", "simulations": len(rows)},
    }
    write(a.out, about, {n: [design(p, w) for p, w, _ in v] for n, v in chosen.items()})
    typical = np.median([v[0][2] for v in chosen.values()])
    print(
        f"{len(chosen)} targets, {a.tries} designs each. In the catalogue, the closest curves have a typical error of"
    )
    print(f"{typical:.3f}.")


if __name__ == "__main__":
    main()
