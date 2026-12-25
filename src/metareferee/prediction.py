"""Track P: how well does a program predict the curve of a design without crushing it?

A set of cells with known curves is public. A program looks at the pictures and writes down a curve for each cell. If it
can, it also gives a range in which the real curve should lie. `score` compares both with the official curves.

    metareferee prediction pictures predict-2d-dev pictures.npz      the pictures of the cells
    metareferee prediction score my-predictions.json                 the score

The answers are public as well, because everybody can calculate them. So the rule is simple: a method must not be
trained with these cells, or with any cell of the same groups of MR-2D.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from metareferee import __version__
from metareferee.core.cards_in import DATA
from metareferee.core.design import read_json
from metareferee.core.encoding import unpack_array
from metareferee.core.schema import check_schema
from metareferee.errors import FileError
from metareferee.metrics.curves import curve_error, summarise
from metareferee.stats.compare import mean_range

FIRST_STRAIN = 0.01
"""Below this strain, a range is not checked, because every curve begins at zero there."""


@dataclass(frozen=True)
class PredictionSet:
    """Cells with their official curves, all for the same strains, material and test."""

    name: str
    recipe: str
    recipe_version: str
    material: str
    strain: np.ndarray
    pictures: dict[str, np.ndarray]
    curves: dict[str, np.ndarray]
    families: dict[str, str]
    licence: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, source: str = "") -> PredictionSet:
        check_schema("prediction-set", data, source=source)
        strain, cells = np.array(data["strain"], float), data["cells"]
        curves = {c["name"]: np.array(c["stress_MPa"], float) for c in cells}
        if len(curves) != len(cells):
            raise FileError("Two cells have the same name.", source=source)
        if strain[0] != 0 or (np.diff(strain) <= 0).any() or any(len(v) != len(strain) for v in curves.values()):
            raise FileError("Every curve needs one stress for each strain. The strains begin at 0.", source=source)
        pictures = {c["name"]: unpack_array(c["picture"], source=source) for c in cells}
        if any(p.ndim != 2 or p.dtype != bool for p in pictures.values()):
            raise FileError("Every picture must be a table of solid and empty pixels.", source=source)
        about = {k: data[k] for k in ("name", "recipe", "recipe_version", "material")}
        families = {c["name"]: c["family"] for c in cells}
        return cls(**about, strain=strain, pictures=pictures, curves=curves, families=families, licence=data["licence"])

    @classmethod
    def load(cls, name: str | pathlib.Path) -> PredictionSet:
        """A file, or the name of a built-in set."""
        path = pathlib.Path(name)
        if path.suffix == ".json":
            return cls.from_dict(read_json(path), source=str(path))
        file = DATA.joinpath("predictions", f"{name}.json")
        if not str(name).replace("-", "").replace(".", "").isalnum() or not file.is_file():
            raise FileError(f"There is no set of cells called '{name}'.", source=str(name))
        return cls.from_dict(json.loads(file.read_text(encoding="utf-8")), source=str(name))


def read_predictions(path: str | pathlib.Path) -> dict[str, Any]:
    """Read and check a file with predicted curves."""
    data: dict[str, Any] = read_json(pathlib.Path(path))
    check_schema("predictions", data, source=str(path))
    return data


def _curve(entry: dict[str, Any], key: str, points: int, name: str) -> np.ndarray | None:
    if key not in entry:
        return None
    values = np.array(entry[key], float)
    if len(values) != points or not np.isfinite(values).all():
        raise FileError(f"The entry '{key}' of the cell '{name}' needs {points} ordinary numbers.", source=name)
    return values


def score(data: dict[str, Any], cells: PredictionSet) -> dict[str, Any]:
    """Compare predicted curves with the official ones. A cell without a prediction counts as an error of 1."""
    if data["set"] != cells.name:
        raise FileError(f"These predictions belong to the set '{data['set']}'.", source=data["set"])
    unknown = [n for n in data["curves"] if n not in cells.curves]
    if unknown:
        raise FileError(f"The cell '{unknown[0]}' does not belong to the set {cells.name}.", source=unknown[0])
    x = cells.strain
    errors: dict[str, float | None] = {}
    inside: dict[str, bool] = {}
    widths: list[float] = []
    energy: dict[str, list[float]] = {"real": [], "guess": []}
    checked = x >= FIRST_STRAIN - 1e-9
    for name, real in cells.curves.items():
        entry = data["curves"].get(name)
        if entry is None:
            errors[name] = None
            continue
        guess = _curve(entry, "stress_MPa", len(x), name)
        assert guess is not None
        errors[name] = curve_error(guess, real)
        weight = float(cells.pictures[name].mean())
        for key, y in (("real", real), ("guess", guess)):
            energy[key].append(float(np.trapezoid(y, x)) / weight)
        below, above = (_curve(entry, k, len(x), name) for k in ("low_MPa", "high_MPa"))
        if below is not None and above is not None:
            if (below > above).any():
                raise FileError(f"The range of the cell '{name}' has a lower end above its upper end.", source=name)
            inside[name] = bool(((real >= below) & (real <= above))[checked].all())
            widths.append(float((above - below)[checked].mean() / real[checked].mean()))
    total = summarise(list(errors.values()))
    capped = {n: 1.0 if e is None else min(e, 1.0) for n, e in errors.items()}
    low, high = mean_range(np.array(list(capped.values()))) if len(capped) > 1 else (total.capped, total.capped)
    names = sorted(set(cells.families.values()))
    of = {f: [n for n in capped if cells.families[n] == f] for f in names}
    out: dict[str, Any] = {
        "schema": "metareferee/prediction-score/1", "track": "P", "method": data["method"],
        "submitted_by": data["submitted_by"], "training": data["training"], "set": cells.name,
        "recipe": f"{cells.recipe} {cells.recipe_version}", "material": cells.material, "metareferee": __version__,
        "capped_error": total.capped, "capped_error_range": [low, high], "median_error": total.median,
        "share_below_10_percent": total.share_below_10_percent, "cells": len(capped),
        "cells_without_prediction": total.failed,
        "median_error_by_family": {f: float(np.median([capped[n] for n in v])) for f, v in of.items()},
        "seconds_per_cell": data.get("seconds_per_cell"),
    }  # fmt: skip
    if len(energy["real"]) >= 20:
        real, guess = np.array(energy["real"]), np.array(energy["guess"])
        tenth = max(1, round(len(real) / 10))
        best, chosen = set(np.argsort(-real)[:tenth].tolist()), set(np.argsort(-guess)[:tenth].tolist())
        out["order_of_energy"] = float(spearmanr(real, guess).statistic)
        out["best_tenth_found"] = len(best & chosen) / tenth
    if inside:
        out["ranges"] = {
            "stated_share": data["stated_share"],
            "found_share": float(np.mean(list(inside.values()))),
            "found_share_by_family": {f: float(np.mean([inside[n] for n in v if n in inside]))
                                      for f, v in of.items() if any(n in inside for n in v)},
            "cells_with_range": len(inside),
            "typical_width": float(np.median(widths)),
        }  # fmt: skip
    return out
