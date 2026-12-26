"""Calculate the textbook lattices that serve as the yardstick of a track.

    python tools/make_references.py stability                     all lattices, about half an hour
    python tools/make_references.py crushing --part 3/40          one of 40 parts; prints lines that begin with ROW
    python tools/make_references.py crushing --collect lines.txt  put the printed lines of all parts together

The result is the file src/metareferee/data/references/NAME.json.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

from metareferee import __version__
from metareferee.core.cards_in import Recipe
from metareferee.core.design import Design
from metareferee.geometry.density import at_density
from metareferee.geometry.library import textbook
from metareferee.tracks import run_track
from metareferee.tracks.energy import energy_of_the_whole_test

OUT = pathlib.Path(__file__).resolve().parents[1] / "src/metareferee/data/references"
SPACE = ("simple-cubic", "body-centred", "body-centred-edges", "octet", "diamond-struts", "kelvin")
FIGURES = {
    "stability": ("strength_MPa", "buckling_MPa", "yield_MPa", "first", "pattern_cells"),
    "crushing": (
        "useful_energy_MPa",
        "second_end",
        "energy_to_50_MPa",
        "energy_MPa",
        "plateau_MPa",
        "plateau_end",
        "efficiency",
        "first_peak_MPa",
        "strain_reached",
        "jump_strains",
    ),
}


def jobs(name: str) -> list[tuple[str, float, int, str]]:
    """Lattice, density, load direction and material of every calculation, the slowest ones first."""
    ways = [(n, d) for n in ("triangle", "re-entrant", "honeycomb", "square") for d in (1, 0) if n != "square" or d]
    if (
        name == "crushing"
    ):  # rubber takes three times as long, because sound is faster in it, and light steel is slow too
        light, more = (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5), (0.15, 0.2, 0.3, 0.4)
        out = [(n, rho, d, "house-plastic-1") for rho in light for n, d in ways]
        others = [(n, rho, d, m) for rho in more for m in ("house-steel-1", "house-rubber-1") for n, d in ways]
        return others + out
    kinds = Recipe.load("stability").materials
    out = [(n, rho, d, m) for m in kinds for rho in (0.05, 0.08, 0.12, 0.2, 0.3, 0.4) for n, d in ways]
    return out + [(n, rho, 2, m) for m in kinds for rho in (0.01, 0.02, 0.04, 0.08) for n in SPACE]


def calculate(name: str, job: tuple[str, float, int, str]) -> dict:
    lattice, density, direction, material = job
    d = at_density(textbook(lattice, density=density, cell_mm=1.0), density)
    load = tuple(np.eye(d.dim)[direction])
    d = Design(d.name, d.shape, d.cell_mm, d.periodic, load, d.stated, d.origin)
    card, _ = run_track("B" if name == "stability" else "C", d, material=material)
    row = {"lattice": lattice if direction == d.dim - 1 else f"{lattice}, sideways", "plane": d.dim == 2,
           "material": material, "density": card.results.get("relative_density", density), "nominal": density,
           "verdict": card.verdict, "reasons": card.reasons}  # fmt: skip
    results = card.to_dict()["results"]
    if name == "crushing" and results:
        row["strain"] = [round(v, 4) for v in results["strain"][::2]]
        row["stress_MPa"] = [float(f"{v:.4g}") for v in results["stress_MPa"][::2]]
    doubt = card.to_dict()["uncertainty"]
    return row | {k: results.get(k) for k in FIGURES[name]} | {"uncertainty": doubt.get("numerical")}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", choices=list(FIGURES))
    p.add_argument("--part", default="1/1")
    p.add_argument("--collect", metavar="FILE")
    a = p.parse_args()
    part, parts = map(int, a.part.split("/"))
    if a.collect:
        rows = [json.loads(x[4:]) for x in pathlib.Path(a.collect).read_text().splitlines() if x.startswith("ROW ")]
    else:
        rows = []
        for job in jobs(a.name)[part - 1 :: parts]:
            rows.append(calculate(a.name, job))
            print("ROW " + json.dumps(rows[-1]), flush=True)
        if parts > 1:
            return
    recipe = Recipe.load("stability" if a.name == "stability" else "crush-cell-2d")
    if a.name == "crushing":  # the holes of some lattices are still open at the end; then Track E counts the whole test
        for r in rows:
            r["useful_energy_MPa"] = r["useful_energy_MPa"] or energy_of_the_whole_test(r, recipe.settings["strain"])
    kept = [r for r in rows if r["verdict"] == "scored"]
    for r in rows:
        if r["verdict"] != "scored":
            print(f"left out: {r['lattice']}, {r['nominal']}, {r['material']}: {r['reasons']}", file=sys.stderr)
    data = {"recipe": recipe.name, "recipe_version": recipe.version, "recipe_fingerprint": recipe.fingerprint,
            "metareferee": __version__, "licence": "CC0-1.0", "rows": kept}  # fmt: skip
    OUT.mkdir(exist_ok=True)
    text = json.dumps(data, indent=1).replace("\n   ", " ").replace("\n  }", " }")
    (OUT / f"{recipe.name}.json").write_text(text + "\n", encoding="utf-8")
    print(f"{len(kept)} of {len(rows)} rows saved")


if __name__ == "__main__":
    main()
