"""The fast guesser: what would the crushing test say? It helps to search, and it never gives a score.

    from metareferee.guess import guess
    g = guess(design)                      # a moment: from the picture and from a few quick numbers
    g = guess(design, level="rough")       # seconds: from a very rough crushing test, which is then corrected

A program that looks for good cells can sort thousands of them with the first level, look at the best ones with the
second level, and give only the winners to the referee. The guesser was trained with the data set MR-2D. It knows square
plane cells of one hard plastic. `training/fast_guesser/README.md` tells how good it is, and where it fails.

A second network, trained with the data set MR-Truss, knows lattices of slender struts in space. It has only one level.
"""

from __future__ import annotations

import functools
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from metareferee.checks.validity import carries_load
from metareferee.core.cards_in import DATA, Material, Recipe
from metareferee.core.design import Design, Struts
from metareferee.engines.interface import get_engine
from metareferee.engines.native.engine import upright
from metareferee.errors import RefereeError, UnsupportedError
from metareferee.geometry.raster import to_grid
from metareferee.geometry.trusses import DENSITY
from metareferee.guess.network import difficulty, network, smaller
from metareferee.guess.numbers import for_network, load_numbers, shape_numbers
from metareferee.guess.struts import for_strut_network, strut_numbers

LEVELS = ("instant", "rough")
IN_SPACE = "struts"
"""The name of the network for lattices of struts in space."""
MATERIAL = "house-plastic-1"
PIXELS = 96
VIEWS = ((0, 0, 1), (1, 1, 1), (3, 2, -1), (2, 3, -1))
"""Shifts and mirror images of the picture. They change nothing about a real cell, so their answers are averaged."""


@dataclass(frozen=True)
class Guess:
    """An expected curve up to 40% strain.

    low_MPa, high_MPa: the whole real curve lies between them in about nine of ten cells like those of the training.
    """

    strain: np.ndarray
    stress_MPa: np.ndarray
    low_MPa: np.ndarray
    high_MPa: np.ndarray
    level: str
    seconds: float
    solid_share: float
    notes: list[str] = field(default_factory=list)

    @property
    def energy_MPa(self) -> float:
        """Energy per volume that the cell takes in up to 40% strain, in MJ per cubic metre."""
        return float(np.trapezoid(self.stress_MPa, self.strain))

    @property
    def level_MPa(self) -> float:
        """Average stress between 20% and 40% strain."""
        x = np.linspace(0.2, 0.4, 41)
        return float(np.trapezoid(np.interp(x, self.strain, self.stress_MPa), x) / 0.2)


@functools.cache
def _model(level: str) -> Mapping[str, Any]:
    file = DATA.joinpath("guess", f"{MATERIAL}-{level}.npz")
    if level not in (*LEVELS, IN_SPACE) or not file.is_file():
        raise UnsupportedError(f"There is no guesser of the kind '{level}'.", advice=f"Known: {', '.join(LEVELS)}.")
    with file.open("rb") as f, np.load(f, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def about(level: str = "instant") -> dict[str, Any]:
    """How the guesser was trained, and how large its errors were for cells that it had never seen."""
    out: dict[str, Any] = json.loads(str(_model(level)["about"]))
    return out


def rough_curve(cell: Design) -> tuple[np.ndarray, np.ndarray]:
    """The curve of the very rough crushing test."""
    r = get_engine("native-crush").run(cell, Recipe.load("crush-cell-2d-rough"), Material.load(MATERIAL))
    if len(r.history.get("strain", ())) < 3:
        raise RefereeError(f"The rough test gave no curve. {r.reason}", source=cell.name)
    return r.history["strain"], r.history["stress_MPa"]


def guess(design: Design, level: str = "instant") -> Guess:
    """Guess the curve of a square plane cell that repeats in all directions."""
    began = time.perf_counter()
    if design.dim == 3 and isinstance(design.shape, Struts):
        return _in_space(design, level, began)
    m = _model(level)
    if design.dim != 2:
        raise UnsupportedError(
            "The guesser only knows plane cells and lattices of slender struts in space.", source=design.name
        )
    cell = upright(design)
    size = np.diag(cell.cell_mm)
    if abs(size[0] / size[1] - 1) > 0.02:
        raise UnsupportedError(
            "The guesser only knows square cells.", source=design.name,
            advice="Put several cells side by side until the block is about as wide as it is high.",
        )  # fmt: skip
    solid = to_grid(cell, PIXELS).solid
    if not carries_load(solid) or solid.all():
        raise RefereeError("The cell is a full block, or it carries no load.", source=design.name)
    numbers = for_network(shape_numbers(solid), load_numbers(solid, Material.load(MATERIAL)))
    strain, floor = m["strain"], float(m["floor"])
    inputs = [np.where(m["blind"], 0, numbers)]
    start = np.zeros(len(strain))
    if level == "rough":
        start = np.log(np.maximum(np.interp(strain, *rough_curve(cell)), 0) + floor)
        inputs.append(m["rough_shapes"] @ (start - m["rough_middle"]))
    x = np.clip((np.concatenate(inputs) - m["mean"]) / m["spread"], -5, 5)
    copies = sorted({k.split(".")[0] for k in m if k[0].isdigit()})
    each = np.zeros((len(copies), len(strain)))
    for i, name in enumerate(copies):
        w = {k.split(".")[1]: v.astype(float) for k, v in m.items() if k.startswith(name + ".")}
        views = VIEWS if "w0" in w else VIEWS[:1]
        for dx, dy, turn in views:
            picture = smaller(np.roll(solid, (2 * dx, 2 * dy), (0, 1))[::turn])
            each[i] += network(w, picture, x) @ m["basis"] / len(views)
    share = float(solid.mean())
    notes = [] if 0.15 <= share <= 0.6 else [
        f"The cell is {share:.0%} solid. The guesser only knows cells between 15% and 60%."]  # fmt: skip
    return _finish(m, x, each * float(m["size"]) + m["centre"] + start, level, began, share, notes)


def _in_space(design: Design, level: str, began: float) -> Guess:
    """Guess the curve of a lattice of struts in space from its quick numbers alone."""
    m = _model(IN_SPACE)
    if level != "instant":
        raise UnsupportedError("For lattices in space, there is only the level 'instant'.", source=design.name)
    size = np.diag(design.cell_mm)
    if np.ptp(size) > 0.02 * size.max():
        raise UnsupportedError("For lattices in space, the guesser only knows cubic cells.", source=design.name)
    numbers = strut_numbers(design, Material.load(MATERIAL))
    x = np.clip((for_strut_network(numbers) - m["mean"]) / m["spread"], -5, 5)
    copies = sorted({k.split(".")[0] for k in m if k[0].isdigit()})
    each = np.zeros((len(copies), len(m["strain"])))
    for i, name in enumerate(copies):
        w = {k.split(".")[1]: v.astype(float) for k, v in m.items() if k.startswith(name + ".")}
        each[i] = network(w, np.zeros((1, 1)), x) @ m["basis"]
    share, notes = float(numbers[0]), []
    if not DENSITY[0] <= share <= DENSITY[1]:
        notes.append(f"The lattice is {share:.0%} solid. The guesser only knows lattices between 3% and 12%.")
    return _finish(m, x, each * float(m["size"]) + m["centre"], level, began, share, notes)


def _finish(
    m: Mapping[str, Any], x: np.ndarray, each: np.ndarray, level: str, began: float, share: float, notes: list[str]
) -> Guess:
    """The average of all copies of the network, and an honest range around it. each: logarithms of the stress."""
    middle, floor = each.mean(0), float(m["floor"])
    reach = json.loads(str(m["about"]))["range"]
    doubt = float(np.sqrt((each.std(0) ** 2).mean()) + 1e-6) / reach["middle"]
    hard = np.exp(difficulty(m, x) * reach["hard_size"] + reach["hard_middle"])
    width = reach["width"] * hard * doubt ** reach["power"] * m["typical"]
    if doubt > 2:
        notes.append("The copies of the network disagree more than usual, so do not rely on this guess.")

    def stress(logarithm: np.ndarray) -> np.ndarray:
        return np.concatenate([[0.0], np.maximum(np.exp(logarithm) - floor, 0)])

    return Guess(
        np.concatenate([[0.0], m["strain"]]), stress(middle), stress(middle - width), stress(middle + width), level,
        time.perf_counter() - began, share, notes,
    )  # fmt: skip
