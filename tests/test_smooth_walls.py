"""The random smooth walls of the data set MR-Shell, and how its lines are put together."""

from __future__ import annotations

import importlib.util
import json
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest

from metareferee.checks import check_design
from metareferee.core.cards_in import Material, Recipe
from metareferee.geometry.equations import Equation

spec = importlib.util.spec_from_file_location(
    "mr_shell", pathlib.Path(__file__).parents[1] / "datasets/mr_shell/generate.py"
)
assert spec and spec.loader
mr_shell = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr_shell)


def value(text, at):
    return Equation.parse(text).value(*at)


@pytest.mark.parametrize("family", mr_shell.FAMILIES)
def test_the_equations_of_each_family(family):
    """The walls of the first two families look the same along x, y and z, and only the first one has mirror planes."""
    rng, at = np.random.default_rng(3), np.random.default_rng(4).uniform(0, 2 * np.pi, (3, 50))
    texts = [mr_shell.equation(family, rng) for _ in range(30)]
    assert len(set(texts)) == 30 and all(Equation.parse(t).repeats() for t in texts)
    turned = [np.allclose(value(t, at), value(t, at[[1, 2, 0]])) for t in texts]
    mirrored = [np.allclose(value(t, at), value(t, at * np.array([[-1], [1], [1]]))) for t in texts]
    assert all(turned) if family != "uneven" else not any(turned)
    assert all(mirrored) if family == "cubic" else not any(mirrored) or family == "uneven"
    for t in texts:  # the wall divides the space between 30:70 and 70:30
        assert 0.28 < (mr_shell._values(t) < 0).mean() < 0.72


def test_a_random_wall_is_one_piece_and_thin_enough():
    recipe, solid = Recipe.load("crush-shells-3d-data"), Material.load("house-plastic-1")
    d = mr_shell.random_wall("cubic", 2, recipe, solid)
    assert check_design(d).ok and d.name == "cubic 2" and 0 < d.shape.wall_mm < 1
    assert d.shape == mr_shell.random_wall("cubic", 2, recipe, solid).shape


def test_the_data_recipe_is_the_check_mesh_of_the_official_one():
    data, full = Recipe.load("crush-shells-3d-data"), Recipe.load("crush-shells-3d")
    special = {"triangle_over_thickness", "triangles_along_cell", "expected_error"}
    assert {k: v for k, v in data.settings.items() if k not in special} == {
        k: v for k, v in full.settings.items() if k not in special
    }
    assert data.quality_limits == full.quality_limits
    check, standard = full.settings["triangle_over_thickness"]
    assert data.settings["triangle_over_thickness"] == [check, check]
    limits = [k * standard / check for k in full.settings["triangles_along_cell"]]
    assert data.settings["triangles_along_cell"] == pytest.approx(limits, rel=0.01)


def line(family, number, kind="normal", equation="cos(x)", outcome="completed", wrong=1e-6):
    curve = mr_shell.pack(np.linspace(0, 1, 101))
    return "RESULT " + json.dumps({
        "family": family, "number": number, "material": "house-plastic-1", "kind": kind, "equation": equation, "wall": 0.02,
        "stiffness": mr_shell.pack(np.arange(21.0)), "outcome": outcome, "reason": "", "seconds": 60.0, "jumps": 0,
        "stress_MPa": curve, "side_strain": curve, "side_strain_2": curve, "energy_account_error": wrong,
    })  # fmt: skip


def test_lines_become_a_data_set(tmp_path):
    lines = [line(f, n) for f in mr_shell.FAMILIES for n in range(40)]
    lines += [line("cubic", 50, outcome="failed"), line("cubic", 51, wrong=0.5), "something else"]
    lines += [line("cubic", 0, "fine"), line("cubic", 1, "fine", equation="sin(x)")]  # the second one is another wall
    (tmp_path / "lines.txt").write_text("\n".join(lines))
    mr_shell.collect(SimpleNamespace(lines=tmp_path / "lines.txt", out=tmp_path / "out"))
    with np.load(tmp_path / "out/house-plastic-1.npz", allow_pickle=False) as f:
        assert (
            len(f["number"]) == 120 and f["stress_MPa"].shape == (120, 100) and f["side_strain"].shape == (120, 2, 100)
        )
        assert f["stiffness"].shape == (120, 21) and f["strain"][-1] == pytest.approx(0.495)
    with np.load(tmp_path / "out/house-plastic-1-fine.npz", allow_pickle=False) as f:
        assert f["number"].tolist() == [0]
    assert [r["number"] for r in json.loads((tmp_path / "out/left_out.json").read_text())] == [50, 51]
    parts = json.loads((tmp_path / "out/split.json").read_text())
    assert sum(len(v) for p in ("train", "tune", "test") for v in parts[p].values()) == 120
    assert all(parts[p][f] for p in ("tune", "test") for f in mr_shell.FAMILIES)


def test_a_wall_never_changes_its_part(tmp_path):
    walls = [("cubic", n) for n in range(30)]
    parts = mr_shell.divide(walls, tmp_path / "split.json")
    moved = parts["test"]["cubic"][0]
    parts["test"]["cubic"].remove(moved)
    parts["train"]["cubic"].append(moved)  # as if an older version had put it there
    (tmp_path / "split.json").write_text(json.dumps(parts))
    again = mr_shell.divide([*walls, ("cubic", 99)], tmp_path / "split.json")
    assert moved in again["train"]["cubic"] and moved not in again["test"]["cubic"]
    assert set(parts["test"]["cubic"]) <= set(again["test"]["cubic"])
