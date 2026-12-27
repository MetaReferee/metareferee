"""The simple methods in baselines/. Their quality is measured by the referee, not here."""

import argparse
import base64
import json
import pathlib
import sys
import zlib

import numpy as np
import pytest

from metareferee.geometry.families import FAMILIES, _usable, family_cell

ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "baselines"))
import generator  # noqa: E402


@pytest.mark.parametrize("family", FAMILIES)
def test_a_picture_survives_the_way_into_a_smooth_field_and_back(family):
    solid = family_cell(family, 3).shape.solid
    small = generator.field(solid)
    again = generator.solid_of(small)
    assert small.shape == (48, 48) and np.abs(small).max() <= 1
    assert (again ^ solid).mean() < 0.005 and _usable(again)
    moved = generator.solid_of(np.roll(small, (5, -7), (0, 1)))  # the picture repeats
    assert np.array_equal(moved, np.roll(again, (10, -14), (0, 1)))


@pytest.fixture(scope="module")
def weights():
    jax = pytest.importorskip("jax")
    rng = np.random.default_rng(0)
    p = generator.start(jax.random.PRNGKey(0), 12)
    return {k: np.asarray(v) + 0.02 * rng.normal(size=v.shape).astype(np.float32) for k, v in p.items()}


def test_a_shifted_picture_gives_a_shifted_answer(weights):
    rng = np.random.default_rng(1)
    x, c = rng.normal(size=(2, 48, 48)).astype(np.float32), rng.normal(size=(2, 12)).astype(np.float32)
    t = np.array([0.3, 0.8], np.float32)
    a = np.asarray(generator.network(weights, x, t, c))
    b = np.asarray(generator.network(weights, np.roll(x, (8, 16), (1, 2)), t, c))
    assert a.shape == x.shape and np.allclose(np.roll(a, (8, 16), (1, 2)), b, atol=1e-4)
    other = np.asarray(generator.network(weights, x, t, c + 1))
    assert np.abs(other - a).max() > 1e-3  # the wanted curve matters


def test_it_draws_black_and_white_pictures(weights):
    m = {"w." + k: v for k, v in weights.items()}
    m |= {"spread": 0.8, "curve_middle": np.zeros(40), "curve_shapes": np.eye(10, 40), "curve_sizes": np.ones(10)}
    some = generator.draw(m, np.linspace(1, 2, 40), 2, 2.0, seed=0, steps=3)
    assert some.shape == (2, 96, 96) and some.dtype == bool and 0 < some.mean() < 1
    assert np.array_equal(some, generator.draw(m, np.linspace(1, 2, 40), 2, 2.0, seed=0, steps=3))


def test_a_printed_model_is_put_together_even_if_a_line_is_damaged(tmp_path, capsys):
    np.savez_compressed(tmp_path / "model.npz", about=json.dumps({"steps": 7}), x=np.arange(5))
    text = base64.b85encode((tmp_path / "model.npz").read_bytes()).decode()
    lines = []
    for i in [*range(0, len(text), 100)] * 2:
        row = {"at": i, "of": len(text), "sum": zlib.crc32(text[i : i + 100].encode()), "text": text[i : i + 100]}
        lines.append("MODEL " + json.dumps(row))
    lines[1] = lines[1].replace(text[110:114], "***")
    (tmp_path / "log.txt").write_text("something else\n" + "\n".join(lines))
    generator.join(argparse.Namespace(lines=tmp_path / "log.txt", out=tmp_path / "again.npz"))
    assert (tmp_path / "again.npz").read_bytes() == (tmp_path / "model.npz").read_bytes()
    assert "steps" in capsys.readouterr().out
    (tmp_path / "log.txt").write_text("\n".join(lines[: len(lines) // 2]))
    with pytest.raises(SystemExit, match="missing"):
        generator.join(argparse.Namespace(lines=tmp_path / "log.txt", out=tmp_path / "again.npz"))


def test_the_tables_of_the_baselines_are_up_to_date():
    """`python baselines/tables.py` writes them from the reports in results/."""
    import tables

    text = tables.PAGE.read_text(encoding="utf-8")
    assert tables.filled(text) == text
    assert "Boosted trees" in tables.predictions()


def test_the_catalogue_finds_a_textbook_lattice_again():
    """A wanted curve that belongs to a textbook lattice leads back to this lattice, its direction and its weight."""
    import textbook as shelf

    data = json.loads((ROOT / "src/metareferee/data/references/crush-cell-2d.json").read_text())
    rows = [r for r in data["rows"] if r["plane"] and r["material"] == "house-plastic-1"]
    strain = np.linspace(0, 0.4, 41)
    known = shelf.catalogue(rows, strain)
    for r in rows[::9]:
        wanted = np.interp(strain, r["strain"], r["stress_MPa"])
        name, weight, error = shelf.choose(known, wanted, 1)[0]
        assert name == r["lattice"] and weight == pytest.approx(r["density"], rel=0.02) and error < 0.05
    several = shelf.choose(known, wanted, 10)
    assert len(several) == 10 and [e for _, _, e in several] == sorted(e for _, _, e in several)
    d = shelf.design("honeycomb, sideways", 0.2)
    assert d.load_direction == (1.0, 0.0) and shelf.design("square", 0.3).load_direction == (0.0, 1.0)
