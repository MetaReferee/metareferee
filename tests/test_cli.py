"""Every command, used the way a person would use it."""

import json

import numpy as np
import pytest

from metareferee.cli import main


def run(*arguments):
    return main([str(a) for a in arguments])


@pytest.fixture
def honeycomb(tmp_path):
    assert run("textbook", "honeycomb", "--density", 0.1, "--out", tmp_path / "h.json") == 0
    return tmp_path / "h.json"


def test_check(honeycomb, tmp_path, capsys):
    assert run("check", honeycomb, "--printer", "resin-desktop-assumed") == 0
    said = capsys.readouterr().out
    assert "can be tested" in said and "thinnest strut" in said
    solid = np.zeros((8, 8), np.uint8)
    solid[:, 2] = 1
    np.save(tmp_path / "layer.npy", solid)
    assert run("check", tmp_path / "layer.npy", "--voxel-mm", 0.5) == 1
    assert "FAIL" in capsys.readouterr().out


def test_score_card_and_rerun(honeycomb, tmp_path, capsys):
    out = tmp_path / "cards"
    assert run("score", honeycomb, "--out", out, "--html") == 0
    (card,) = out.glob("*.card.json")
    assert len(list(out.glob("*.result.json"))) >= 3 and len(list(out.glob("*.html"))) == 1
    assert run("card", card) == 0
    assert "belongs to its hash" in capsys.readouterr().out
    assert run("rerun", card, honeycomb) == 0
    assert "largest difference is 0.00e+00" in capsys.readouterr().out
    run("textbook", "square", "--density", 0.1, "--out", tmp_path / "s.json")
    assert run("rerun", card, tmp_path / "s.json") == 2
    assert "not the one on the card" in capsys.readouterr().err


def test_curve_and_compare(tmp_path, capsys):
    x = np.linspace(0, 0.7, 141)
    y = 0.2 * np.minimum(x / 0.05, 1) + 8 * np.maximum(x - 0.45, 0) ** 2
    for name, scale in (("a", 1.0), ("b", 1.1)):
        rows = ["strain,stress_MPa"] + [f"{a:.6f},{scale * b:.6f}" for a, b in zip(x, y)]
        (tmp_path / f"{name}.csv").write_text("\n".join(rows))
    assert run("curve", tmp_path / "a.csv", "--json", tmp_path / "f.json") == 0
    assert json.loads((tmp_path / "f.json").read_text())["plateau_MPa"] == pytest.approx(0.2, abs=1e-4)
    assert run("compare", tmp_path / "b.csv", tmp_path / "a.csv") == 0
    said = capsys.readouterr().out
    assert "curve error: 0.1000" in said and "shape error: 0.0000" in said


def test_convert_keeps_the_design(honeycomb, tmp_path):
    assert run("convert", honeycomb, tmp_path / "n.json", "--name", "my cell") == 0
    a, b = (json.loads(p.read_text()) for p in (honeycomb, tmp_path / "n.json"))
    assert b["name"] == "my cell" and {k: v for k, v in a.items() if k != "name"} == {
        k: v for k, v in b.items() if k != "name"
    }


def test_lists_and_selftest(capsys):
    assert run("list") == 0 and run("textbook", "list") == 0 and run("selftest") == 0
    said = capsys.readouterr().out
    assert "octet" in said and "stiffness" in said and "All reference cases pass." in said


def test_problems_are_explained_without_a_traceback(tmp_path, capsys):
    assert run("check", tmp_path / "missing.json") == 2
    said = capsys.readouterr().err
    assert "Problem:" in said and "What to try:" in said
    (tmp_path / "evil.pkl").write_bytes(b"cos\nsystem\n(S'echo hacked'\ntR.")
    assert run("check", tmp_path / "evil.pkl") == 2
