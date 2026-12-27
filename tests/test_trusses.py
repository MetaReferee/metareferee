"""Random lattices of struts in space, and the program that makes a data set of them."""

import argparse
import importlib.util
import json
import pathlib
from dataclasses import replace

import numpy as np
import pytest

from metareferee.checks import check_design
from metareferee.core.design import struts_from_list
from metareferee.engines.beams import lattice_stiffness
from metareferee.errors import UnsupportedError
from metareferee.geometry.struts import crossings, degrees, relative_density
from metareferee.geometry.trusses import DENSITY, SHARPEST, SHORTEST, pattern, sharpest_angle, truss_cell
from metareferee.guess.struts import STRUT_LOAD, STRUT_SHAPE

spec = importlib.util.spec_from_file_location(
    "mr_truss", pathlib.Path(__file__).parents[1] / "datasets/mr_truss/generate.py"
)
data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(data)


@pytest.mark.parametrize("family, numbers", [("mirrored", range(12)), ("cubic", (0, 1, 4))])
def test_every_lattice_follows_the_rules(family, numbers):
    for k in numbers:
        d = truss_cell(family, k)
        s, length = d.shape, np.linalg.norm(d.shape.vectors_mm(d.cell_mm), axis=1)
        assert DENSITY[0] <= relative_density(s, d.cell_mm) <= DENSITY[1]
        assert (length / (2 * s.radius_mm)).min() >= SHORTEST and sharpest_angle(s, d.cell_mm) >= SHARPEST
        assert crossings(s, d.cell_mm) == 0 and degrees(s).min() >= 2
        assert not [f for f in check_design(d).findings if f.verdict == "fail"]
        again = truss_cell(family, k)
        assert np.array_equal(again.shape.nodes_fraction, s.nodes_fraction)


def test_the_families_have_the_symmetry_that_they_promise():
    for k in range(5):
        c = lattice_stiffness(truss_cell("mirrored", k).shape, np.eye(3) * 10, 1.0, 0.3)
        assert np.abs(c[:3, 3:]).max() < 1e-9 * c.max()  # pulling along an edge does not shear the cell
    d = truss_cell("cubic", 1)
    c = lattice_stiffness(d.shape, d.cell_mm, 1.0, 0.3)
    assert np.allclose(np.diag(c)[:3], c[0, 0]) and np.allclose(np.diag(c)[3:], c[3, 3])
    assert np.allclose([c[0, 1], c[0, 2], c[1, 2]], c[0, 1])


def test_an_unknown_family():
    with pytest.raises(UnsupportedError, match="no family of trusses"):
        truss_cell("round", 1)


def test_mirrored_and_turned_patterns_have_the_same_name():
    places, rows = np.array([[0, 0, 0], [2, 1, 0], [1, 2, 2]]), [(0, 1), (1, 2)]
    name = pattern(places, rows, 1)
    flipped = places.copy()
    flipped[:, 2] = 2 - flipped[:, 2]
    assert pattern(flipped, [(2, 1), (1, 0)], 1) == name
    assert pattern(places[:, [1, 0, 2]], rows, 1) == name  # sideways, both edges count the same
    upright = places[:, [2, 1, 0]]  # the load runs along the third edge, so this is another lattice
    assert pattern(upright, rows, 1) != name and pattern(upright, rows, 6) == pattern(places, rows, 6)


def test_the_sharpest_angle():
    s = struts_from_list([[0, 0, 0], [0.5, 0, 0], [0.5, 0.5, 0]], [(0, 1, (0, 0, 0)), (0, 2, (0, 0, 0))], 0.1)
    assert sharpest_angle(s, np.eye(3)) == pytest.approx(45)


def test_equal_patterns_stay_together():
    rng = np.random.default_rng(1)
    names, family = [f"p{k}" for k in rng.integers(0, 120, 400)], ["a"] * 200 + ["b"] * 200
    side = data.divide(names, family)
    parts = {n: {s for m, s in zip(names, side) if m == n} for n in set(names)}
    assert all(len(p) == 1 for p in parts.values())
    for part in ("tune", "test"):
        assert 0.1 <= (side == part).mean() < 0.17


def test_a_line_of_the_data_set(tmp_path, capsys, monkeypatch):
    """The quickest lattice is crushed, printed and read again. A damaged line is reported and left out."""
    monkeypatch.setattr(data, "truss_cell", lambda family, number: truss_cell("mirrored", 1))
    real = data.Recipe.load("crush-struts-3d-data")
    quick = replace(real, settings=real.settings | {"cells": [1, 1, 1], "strain": 0.1})
    monkeypatch.setattr(data.Recipe, "load", lambda name: quick)
    data.run(argparse.Namespace(part="1/2", each=1, first=0, material="house-plastic-1", fine=False))
    line = capsys.readouterr().out.strip()
    row = json.loads(line[7:])
    assert row["outcome"] == "completed" and row["family"] == "mirrored"
    broken = json.dumps(row | {"number": 7, "stress_MPa": "***" + row["stress_MPa"][5:]})
    (tmp_path / "log.txt").write_text(f"noise\n{line}\nRESULT {broken}\n")
    data.collect(argparse.Namespace(lines=tmp_path / "log.txt", out=tmp_path))
    assert "damaged, calculate them again: mirrored 7" in capsys.readouterr().out
    with np.load(tmp_path / "house-plastic-1.npz", allow_pickle=False) as f:
        d = truss_cell("mirrored", 1)
        joints = f["joints"][f["first_joint"][0] : f["first_joint"][1]]
        struts = f["struts"][f["first_strut"][0] : f["first_strut"][1]]
        assert np.allclose(joints, d.shape.nodes_fraction, atol=1e-6)
        assert np.array_equal(struts, np.column_stack([d.shape.start, d.shape.end, d.shape.shift]))
        assert np.isfinite(f["stress_MPa"][0, :20]).all() and np.isnan(f["stress_MPa"][0, 30:]).all()
        assert f["stress_MPa"][0, 1] > 0 and f["stiffness_MPa"].shape == (1, 21)
        assert f["numbers"].shape == (1, len(STRUT_SHAPE) + len(STRUT_LOAD)) and np.isfinite(f["numbers"]).all()
