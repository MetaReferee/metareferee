"""The crushing test for cells that visitors of the website draw themselves. It runs inside their browser.

The page sends a picture of 96 x 96 points. This file finds out whether the pattern can be tested, crushes it with the
rough recipe, and sends the shape of the cell back whenever it has moved a little further.

It also works without a browser: `python website/in_browser.py honeycomb 899` crushes a cell of the data set MR-2D.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from typing import Any

import make_film
import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Grid
from metareferee.engines.native.crush import CrushSettings
from metareferee.engines.native.engine import cell_mesh, pace, slow_start
from metareferee.errors import RefereeError
from metareferee.geometry.grids import grid_pieces
from metareferee.guess import guess

PIXELS, STRAIN, FRAMES, CELL_MM = 96, 0.4, 33, 10.0
RECIPE, MATERIAL = "crush-cell-2d-rough", "house-plastic-1"
SHARES = (0.03, 0.8)
"""Between these shares of solid, a picture counts as a lattice."""
Tell = Callable[[str, Any], None]


class Refused(Exception):
    """The picture cannot be tested. The text tells the visitor why."""


class LiveFilm(make_film.Film):
    """The crushing engine, which shows every new shape at once."""

    def show(self, mesh: Any, tell: Tell) -> None:
        self.mesh, self.tell, self.holes = mesh, tell, make_film.chains(mesh)
        self.keep(np.linspace(0, STRAIN, FRAMES))

    def _sample(self, rows: list, *others: Any) -> None:
        known = len(self.shapes)
        super()._sample(rows, *others)
        if len(self.shapes) > known:
            film = make_film.frame(self.shapes[-1], self.shapes[0], self.holes, float(self.mesh.size[1]))
            self.tell("frame", {**film, "stress": round(float(rows[0][-1][2]), 4)})


def connected(solid: np.ndarray) -> tuple[np.ndarray, int]:
    """The part of the picture that hangs together in all directions, and the number of loose points."""
    if not solid.any():
        raise Refused("The cell is empty. Draw some walls, or start from one of the patterns.")
    label, found = grid_pieces(solid)
    sizes = np.bincount(label[solid], minlength=len(found.loops))
    main = int(np.argmax(sizes))
    ways = np.linalg.matrix_rank(np.array(found.loops[main], float).reshape(-1, 2)) if len(found.loops[main]) else 0
    if ways < 2:
        raise Refused(
            "The walls do not hang together. Copies of this cell stand on all four sides, so walls must reach the "
            "borders, and they must meet the walls of the next cell there."
        )
    kept = label == main
    share = kept.mean()
    if share < SHARES[0]:
        raise Refused(
            f"Only {share:.0%} of the cell is solid. Such thin walls need finer calculations than this page can do."
        )
    if share > SHARES[1]:
        raise Refused(f"{share:.0%} of the cell is solid. This is nearly a full block and no lattice.")
    return kept, int(solid.sum() - kept.sum())


def crush(solid: np.ndarray, tell: Tell) -> dict[str, Any]:
    """Crush a picture, whose first direction runs to the right and whose second one runs upwards."""
    began = time.perf_counter()
    kept, loose = connected(np.asarray(solid, bool))
    tell("stage", "Building the mesh")
    recipe, material = Recipe.load(RECIPE), Material.load(MATERIAL)
    rules = {**recipe.settings, "strain": STRAIN + 0.02}
    rules |= {k: pace(material, rules) * rules[k] for k in ("speed", "damping")}
    design = Design("your cell", Grid(kept), np.eye(2) * CELL_MM, (True, True), (0.0, 1.0))
    try:
        mesh, facts = cell_mesh(design, rules, rules["elements_across_wall"][-1], material)
    except RefereeError as problem:
        raise Refused(f"{problem.problem} {problem.advice}".strip()) from problem
    names = ("strain", "friction", "copies", "side", "speed", "damping", "stop_ratio", "stop_filled", "reduced")
    film = LiveFilm([mesh], material, CrushSettings(**{k: rules[k] for k in names}), slow=[slow_start(facts, rules)])
    tell("stage", "Crushing")
    film.show(mesh, tell)
    r = film.run()[0]
    strain, stress = np.append(0, r.history["strain"]), np.append(0, r.history["stress_MPa"])
    end = min(STRAIN, float(strain[-1]))
    at = np.linspace(0, end, 201)
    curve, folds = np.interp(at, strain, stress), float(facts.get("buckling_strain", np.inf))
    return {
        "outcome": r.outcome, "reason": r.reason, "loose": loose, "density": round(float(kept.mean()), 4),
        "elements": len(mesh.quads), "seconds": round(time.perf_counter() - began, 1), "strain": round(end, 4),
        "stress": [round(float(v), 4) for v in curve], "energy": round(float(np.trapezoid(curve, at)), 4),
        "highest": round(float(curve.max()), 3), "folds": round(folds, 4) if folds < 10 else None,
        "recipe": f"{recipe.name} {recipe.version}", "design": json.dumps(design.to_dict()),
    }  # fmt: skip


def expect(solid: np.ndarray) -> dict[str, Any]:
    """What the fast guesser thinks of a picture, without any crushing test."""
    kept, _ = connected(np.asarray(solid, bool))
    try:
        g = guess(Design("your cell", Grid(kept), np.eye(2) * CELL_MM, (True, True), (0.0, 1.0)))
    except RefereeError as problem:
        raise Refused(f"{problem.problem} {problem.advice}".strip()) from problem
    at = np.linspace(0, STRAIN, 41)
    parts = {"stress": g.stress_MPa, "low": g.low_MPa, "high": g.high_MPa}
    curves = {k: [round(float(v), 4) for v in np.interp(at, g.strain, y)] for k, y in parts.items()}
    energy = [round(float(np.trapezoid(curves[k], at)), 4) for k in ("low", "stress", "high")]
    return {**curves, "strain": STRAIN, "energy": energy, "notes": g.notes, "seconds": round(g.seconds, 2)}


def _picture(rows: str) -> np.ndarray:
    """The page writes the cell as one long word of 0 and 1, row by row from the top."""
    return (np.array(list(rows), int).reshape(PIXELS, PIXELS) == 1)[::-1].T


def from_page(rows: str, tell: Callable[[str, str], None]) -> str:
    """The crushing test. All answers are JSON texts."""
    say = lambda kind, what: tell(kind, json.dumps(what))  # noqa: E731
    try:
        return json.dumps({"result": crush(_picture(rows), say)}, allow_nan=False)
    except Refused as why:
        return json.dumps({"refused": str(why)})


def guess_from_page(rows: str) -> str:
    """The quick guess."""
    try:
        return json.dumps({"guess": expect(_picture(rows))}, allow_nan=False)
    except Refused as why:
        return json.dumps({"refused": str(why)})


def main() -> None:
    from metareferee.geometry.families import family_cell

    design = family_cell(sys.argv[1], int(sys.argv[2]))
    assert isinstance(design.shape, Grid)
    count = [0]
    result = crush(design.shape.solid, lambda kind, what: count.__setitem__(0, count[0] + (kind == "frame")))
    print({k: v for k, v in result.items() if k not in ("stress", "design")}, count[0], "shapes")


if __name__ == "__main__":
    main()
