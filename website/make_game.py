"""Calculate the films of the guessing game: pairs of cells with the same amount of solid.

    python website/make_game.py website/game.json              all pairs, which takes about an hour
    python website/make_game.py website/game.json --only 3     a single pair is calculated again

All cells come from the data set MR-2D and are crushed by the recipe of that data set. The pairs were chosen by hand, so
that the stiffer cell wins in one half of them and loses in the other half.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.engines.native.crush import CrushSettings
from metareferee.engines.native.engine import cell_mesh, pace, slow_start, upright

sys.path.insert(0, str(pathlib.Path(__file__).parent))
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "datasets/mr_2d"))
import make_film
from generate import data_cell

PAIRS = (
    (("honeycomb", 899), ("symmetric", 413)),
    (("re-entrant", 949), ("voronoi", 986)),
    (("voronoi", 387), ("honeycomb", 637)),
    (("symmetric", 381), ("re-entrant", 579)),
    (("honeycomb", 842), ("symmetric", 739)),
    (("voronoi", 661), ("symmetric", 989)),
)
STRAIN, FRAMES, POINTS = 0.5, 21, 30


def thinned(film: dict, spacing: float = 85.0) -> dict:
    """Keep fewer points along small holes, so that the page loads quickly. The film is 3000 units high at the start."""
    frames = film["frames"]
    for i, hole in enumerate(frames[0]["holes"]):
        points = np.array(hole, float).reshape(-1, 2)
        length = np.linalg.norm(np.roll(points, -1, 0) - points, axis=1).sum()
        count = int(np.clip(round(length / spacing), 8, len(points)))
        keep = np.unique(np.linspace(0, len(points), count, endpoint=False).astype(int))
        ends = np.append(keep[1:], len(points))
        for f in frames:
            f["holes"][i] = np.array(f["holes"][i]).reshape(-1, 2)[keep].ravel().tolist()
            f["bent"][i] = "".join("1" if "1" in f["bent"][i][a:b] else "0" for a, b in zip(keep, ends))
    return film


def film_of(family: str, number: int) -> dict:
    recipe, solid = Recipe.load("crush-cell-2d-data"), Material.load("house-plastic-1")
    rules = {**recipe.settings, "strain": STRAIN}
    rules |= {k: pace(solid, rules) * rules[k] for k in ("speed", "damping")}
    mesh, facts = cell_mesh(upright(data_cell(family, number)), rules, 4, solid)
    names = ("strain", "friction", "copies", "side", "speed", "damping", "stop_ratio", "stop_filled")
    film = make_film.Film([mesh], solid, CrushSettings(**{k: rules[k] for k in names}), slow=[slow_start(facts, rules)])
    film.keep(np.linspace(0, STRAIN, FRAMES))
    r = film.run()[0]
    x, y = np.append(0, r.history["strain"]), np.append(0, r.history["stress_MPa"])
    make_film.POINTS = POINTS
    data = make_film.film_file(film, mesh, f"{family} {number}", round(mesh.solid_share, 4), x, y)
    data["recipe"] = f"{recipe.name} {recipe.version}"
    first = x < 0.002
    data["stiffness"] = round(float((x[first] @ y[first]) / (x[first] @ x[first])), 1)
    at = np.linspace(0, STRAIN, 201)
    data["energy"] = round(float(np.trapezoid(np.interp(at, x, y), at)), 4)
    data["curve"]["stress"] = data["curve"]["stress"][::4]
    thinned(data)
    print(
        family,
        number,
        r.outcome,
        f"{r.seconds:.0f} s",
        "stiffness",
        data["stiffness"],
        "energy",
        data["energy"],
        flush=True,
    )
    return data


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--only", type=int, nargs="*", help="numbers of the pairs, beginning with 1")
    a = p.parse_args()
    pairs = json.loads(a.out.read_text())["pairs"] if a.out.exists() else [None] * len(PAIRS)
    for k, pair in enumerate(PAIRS):
        if a.only is None or k + 1 in a.only:
            pairs[k] = [film_of(*c) for c in pair]
            text = json.dumps({"recipe": pairs[k][0]["recipe"], "pairs": pairs}, separators=(",", ":"))
            a.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
