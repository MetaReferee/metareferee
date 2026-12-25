"""The best textbook lattice of the same weight. It is the yardstick for strength and for energy.

The tables in data/references hold the results of textbook lattices at several densities. They were calculated with the
recipe that they name, by tools/make_references.py. Between two densities, the value follows a straight line on a chart
with logarithmic axes, because strength and energy grow like a power of the density.
"""

from __future__ import annotations

import functools
import json
from collections import defaultdict
from dataclasses import dataclass
from importlib import resources
from typing import Any

import numpy as np

from metareferee.core.cards_in import Recipe


@dataclass(frozen=True)
class Best:
    """The strongest textbook lattice at one density, and its value."""

    lattice: str
    value: float


@functools.cache
def table(name: str) -> dict[str, Any] | None:
    """The table that belongs to a recipe, or nothing if it was made with another version of the recipe."""
    file = resources.files("metareferee") / "data" / "references" / f"{name}.json"
    if not file.is_file():
        return None
    data: dict[str, Any] = json.loads(file.read_text(encoding="utf-8"))
    return data if data["recipe_fingerprint"] == Recipe.load(name).fingerprint else None


def curves(name: str, material: str, figure: str, *, plane: bool) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """For each textbook lattice and load direction: the densities and the values of one figure."""
    data = table(name)
    rows: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for r in data["rows"] if data else ():
        if r["material"] == material and r["plane"] == plane and r.get(figure):
            rows[r["lattice"]].append((r["density"], r[figure]))
    out = {}
    for lattice, pairs in rows.items():
        x, y = np.array(sorted(pairs)).T
        out[lattice] = (x, y)
    return out


def best_textbook(name: str, material: str, figure: str, density: float, *, plane: bool) -> Best | None:
    """The highest value that a textbook lattice reaches at this density. Nothing outside of the calculated range."""
    found = []
    for lattice, (x, y) in curves(name, material, figure, plane=plane).items():
        if len(x) > 1 and x[0] * 0.999 <= density <= x[-1] * 1.001:
            found.append(Best(lattice, float(np.exp(np.interp(np.log(density), np.log(x), np.log(y))))))
    return max(found, key=lambda b: b.value, default=None)
