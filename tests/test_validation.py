"""The replica of a published study, tried with made-up data that has a known answer."""

import importlib.util
import pathlib

import numpy as np
import pytest

from metareferee.core.cards_in import Material, Recipe
from metareferee.engines.native.engine import NativeCrush
from metareferee.geometry.library import random_cell

ROOT = pathlib.Path(__file__).parents[1]


@pytest.fixture(scope="module")
def replica():
    spec = importlib.util.spec_from_file_location("replica_r1", ROOT / "validation/video_metamaterials.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_whole_way_with_made_up_data(replica, tmp_path, capsys):
    """Two "published" curves come from our own engine. The second one is made 20% too high on purpose."""
    changes = {"strain": 0.02, "speed": 8e-3, "element_share": 0.04}
    recipe, plastic, lines, curves = Recipe.load("replica-r1"), Material.load("house-plastic-1"), [], []
    for seed, factor in ((0, 1.0), (1, 1.2)):
        d = random_cell(seed, 24)
        lines.append(",".join(str(int(v)) for v in d.shape.solid[:24, 24:].ravel()))
        h = NativeCrush().run(d, recipe, plastic, **changes).history
        curves.append(
            factor * np.interp(np.linspace(0, 0.02, 11), np.append(0, h["strain"]), np.append(0, h["stress_MPa"]))
        )
    (tmp_path / "geometries.csv").write_text("\n".join(lines) + "\n")
    np.savetxt(tmp_path / "curves.csv", curves, delimiter=",")
    files = [str(tmp_path / n) for n in ("geometries.csv", "curves.csv", "work")]
    replica.main(["pick", *files, "--strain", "0.02"])
    replica.main(["run", files[2], "--set", *(f"{k}={v}" for k, v in changes.items())])
    replica.main(["report", files[2]])
    text = capsys.readouterr().out
    errors = np.genfromtxt(tmp_path / "work/report.csv", delimiter=",", names=True)["error"]
    assert errors == pytest.approx([0, 1 - 1 / 1.2], abs=2e-3)
    assert "2 of 2 designs are finished" in text and "not enough for the gate" in text


def test_the_choice_covers_all_densities_and_curve_types(replica):
    rng = np.random.default_rng(3)
    density, curves = rng.uniform(0.2, 0.8, 5000), np.cumsum(rng.uniform(0, 1, (5000, 51)), axis=1)
    curves[::2, 25:] = curves[::2, 25:26] * np.linspace(1, 0.3, 26)  # half of the curves fall at the end
    rows = replica.choose(density, curves, 50, seed=1)
    assert len(set(rows.tolist())) == 50 and np.array_equal(rows, replica.choose(density, curves, 50, seed=1))
    assert np.histogram(density[rows], bins=np.quantile(density, np.linspace(0, 1, 11)))[0].tolist() == [5] * 10
    falling = (rows % 2 == 0).sum()
    assert 18 <= falling <= 32
    assert replica.choose(density[:7], curves[:7], 50, seed=1).tolist() == list(range(7))


def test_the_recipe_holds_the_published_settings():
    r = Recipe.load("replica-r1")
    assert r.status == "replica" and r.settings["strain"] == 0.2 and r.settings["element_share"] == 0.015
    d = random_cell(2)
    raw = NativeCrush().run(d, r, Material.load("house-plastic-1"), strain=0.015, speed=8e-3, element_share=0.04)
    assert raw.outcome == "completed" and raw.settings["support"] == "plates" and raw.settings["plate_friction"] == 0
    assert abs(raw.health["plate_force_difference"]) < 0.02  # both plates carry the same force
    assert np.abs(raw.history["side_strain"]).max() == 0
