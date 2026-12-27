"""Track P: predicted curves against known ones."""

import json
import pathlib
import sys

import numpy as np
import pytest

from metareferee.cli import main
from metareferee.core.encoding import pack_array
from metareferee.errors import FileError
from metareferee.prediction import PredictionSet, read_predictions, score

STRAIN = [round(0.05 * k, 2) for k in range(9)]


def the_set(count=24):
    """Cells whose stress is a constant: 1 MPa for the first one, 2 MPa for the second one and so on."""
    rng, cells = np.random.default_rng(1), []
    for k in range(count):
        solid = rng.random((8, 8)) < 0.5
        solid[:4], solid[4:] = True, False  # every cell has the same weight
        cells.append({"name": f"cell-{k}", "family": "ab"[k % 2], "number": k, "picture": pack_array(solid),
                      "stress_MPa": [0.0] + [k + 1.0] * 8})  # fmt: skip
    return {"schema": "metareferee/prediction-set/1", "name": "small", "track": "P", "recipe": "crush-cell-2d",
            "recipe_version": "0.7", "material": "house-plastic-1", "licence": "CC-BY-4.0", "strain": STRAIN,
            "cells": cells}  # fmt: skip


def guesses(factor, width=None, count=24, **more):
    curves = {}
    for k in range(count):
        y = [0.0] + [factor * (k + 1.0)] * 8
        curves[f"cell-{k}"] = {"stress_MPa": y}
        if width is not None:
            curves[f"cell-{k}"] |= {"low_MPa": [v * (1 - width) for v in y], "high_MPa": [v * (1 + width) for v in y]}
    return {"schema": "metareferee/predictions/1", "set": "small", "method": {"name": "Guess", "summary": "A test."},
            "submitted_by": "Nobody", "training": {"data": "none", "simulations": 0}, "curves": curves} | more  # fmt: skip


def test_the_score_of_known_errors():
    cells = PredictionSet.from_dict(the_set())
    s = score(guesses(1.1, 0.05, stated_share=0.9), cells)
    assert s["capped_error"] == pytest.approx(0.1) and s["median_error"] == pytest.approx(0.1)
    assert s["median_error_by_family"] == pytest.approx({"a": 0.1, "b": 0.1})
    assert s["ranges"]["found_share"] == 0 and s["ranges"]["typical_width"] == pytest.approx(0.11)
    assert s["order_of_energy"] == pytest.approx(1) and s["best_tenth_found"] == 1
    wide = score(guesses(1.1, 0.2, stated_share=0.9), cells)["ranges"]
    assert wide["found_share"] == 1 and wide["found_share_by_family"] == {"a": 1, "b": 1}


def test_missing_cells_and_wild_guesses_count_as_one():
    cells = PredictionSet.from_dict(the_set())
    data = guesses(5.0)
    del data["curves"]["cell-3"]
    s = score(data, cells)
    assert s["capped_error"] == 1 and s["cells_without_prediction"] == 1 and "ranges" not in s
    half = guesses(1.0)
    for k in range(0, 24, 2):
        del half["curves"][f"cell-{k}"]
    s = score(half, cells)
    assert s["capped_error"] == pytest.approx(0.5) and s["median_error_by_family"] == {"a": 1, "b": 0}


def test_the_best_tenth():
    """The guess turns the order around, so none of the two best cells of 24 is found."""
    data = guesses(1.0)
    values = [data["curves"][f"cell-{k}"] for k in range(24)]
    data["curves"] = {f"cell-{k}": values[23 - k] for k in range(24)}
    s = score(data, PredictionSet.from_dict(the_set()))
    assert s["order_of_energy"] == pytest.approx(-1) and s["best_tenth_found"] == 0


def test_wrong_files_are_explained(tmp_path):
    cells = PredictionSet.from_dict(the_set())
    data = guesses(1.0)
    with pytest.raises(FileError, match="belong to the set"):
        score(data | {"set": "other"}, cells)
    data["curves"]["cell-99"] = data["curves"]["cell-1"]
    with pytest.raises(FileError, match="cell-99"):
        score(data, cells)
    data = guesses(1.0)
    data["curves"]["cell-1"] = {"stress_MPa": [0.0, 1.0, 1.0]}
    with pytest.raises(FileError, match="needs 9 ordinary numbers"):
        score(data, cells)
    data = guesses(1.0, 0.1, stated_share=0.9)
    entry = data["curves"]["cell-1"]
    entry["low_MPa"], entry["high_MPa"] = entry["high_MPa"], entry["low_MPa"]
    with pytest.raises(FileError, match="lower end above"):
        score(data, cells)
    path = tmp_path / "p.json"
    path.write_text(json.dumps(guesses(1.0) | {"curves": {"cell-1": {"stress_MPa": [0, 1, 1], "low_MPa": [0, 0, 0]}}}))
    with pytest.raises(FileError):
        read_predictions(path)
    twice = the_set()
    twice["cells"][1]["name"] = "cell-0"
    with pytest.raises(FileError, match="same name"):
        PredictionSet.from_dict(twice)
    short = the_set()
    short["cells"][1]["stress_MPa"] = [0, 1, 2]
    with pytest.raises(FileError, match="one stress for each strain"):
        PredictionSet.from_dict(short)
    with pytest.raises(FileError, match="no set of cells"):
        PredictionSet.load("../secret")


def test_the_two_commands(tmp_path, capsys):
    (tmp_path / "set.json").write_text(json.dumps(the_set()))
    (tmp_path / "mine.json").write_text(json.dumps(guesses(0.9, 0.2, stated_share=0.9)))
    assert main(["prediction", "pictures", str(tmp_path / "set.json"), str(tmp_path / "p.npz")]) == 0
    with np.load(tmp_path / "p.npz", allow_pickle=False) as f:
        assert f["solid"].shape == (24, 8, 8) and f["name"][5] == "cell-5" and f["strain"][-1] == pytest.approx(0.4)
    assert main(["prediction", "score", str(tmp_path / "mine.json"), "--set", str(tmp_path / "set.json")]) == 0
    assert "average capped error: 0.1000" in capsys.readouterr().out
    assert json.loads((tmp_path / "mine.score.json").read_text())["track"] == "P"


def test_ranges_can_be_made_right_for_the_official_test():
    """training/fast_guesser/calibrate.py: ranges that are far too narrow become so wide that nine in ten curves fit."""
    sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "training/fast_guesser"))
    from calibrate import needed_factor

    rng, strain, floor = np.random.default_rng(1), np.linspace(0, 0.4, 41), 0.05
    curves = {f"c{k}": 5 * np.minimum(strain / 0.05, 1) * rng.uniform(0.5, 2) for k in range(200)}
    cells = PredictionSet("made-up", "crush-cell-2d", "0.9", "house-plastic-1", strain, {}, curves, {})
    off = {n: rng.normal(0, 0.2) for n in curves}
    log = {n: np.log(c + floor) + off[n] for n, c in curves.items()}
    answer = {
        "curves": {n: {"stress_MPa": np.exp(v) - floor, "high_MPa": np.exp(v + 0.1) - floor} for n, v in log.items()}
    }
    factor = needed_factor(answer, cells, floor, 0.9)
    assert factor == pytest.approx(np.quantile(np.abs(list(off.values())), 0.9) / 0.1, rel=0.05)
    assert np.mean([abs(v) <= 0.1 * factor + 1e-9 for v in off.values()]) == pytest.approx(0.905, abs=0.006)
