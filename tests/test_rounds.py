"""The solver round: the files fit the program that made them, and the evaluation finds known distances."""

import importlib.util
import pathlib
import re

import numpy as np
import pytest

from metareferee.core.cards_in import Material
from metareferee.core.design import Design

ROUND = pathlib.Path(__file__).parents[1] / "rounds/solvers_1"


def program(name: str):
    spec = importlib.util.spec_from_file_location(f"round_{name}", ROUND / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", "ABCD")
def test_the_outline_and_the_design_hold_the_same_part(name):
    design = Design.load(ROUND / f"designs/part_{name}.json")
    assert (design.shape.solid == program("make").part(name).shape.solid).all()
    assert np.diag(design.cell_mm) == pytest.approx([42.5, 30.0])
    words = (ROUND / f"designs/part_{name}.dxf").read_text().split("\n")
    area = 0.0
    for part in "\n".join(words).split("POLYLINE")[1:]:
        p = np.array(re.findall(r"\n10\n(\S+)\n20\n(\S+)", part), float)
        assert len(p) >= 3 and p[:, 1].min() >= 0 and p[:, 1].max() <= 30 and 6 < p[:, 0].min() < p[:, 0].max() < 36.5
        area += 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])
    assert abs(area) / (42.5 * 30) == pytest.approx(design.shape.solid.mean(), rel=0.01)  # holes count backwards


def test_the_page_names_the_right_solid():
    text = (ROUND / "README.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| ([\d.]+) \| ([\d.]+) \|$", text, re.M)
    plastic = Material.load("house-plastic-1")
    assert [(float(a), float(b)) for a, b in rows] == [tuple(map(float, r)) for r in plastic.hardening]
    assert f"{plastic.youngs_MPa:,.0f} MPa" in text and f"ratio {plastic.poisson}" in text


def answer(path: pathlib.Path, height: float, until: float = 0.4) -> None:
    template = (ROUND / "template.csv").read_text(encoding="utf-8")
    head = template[: template.index("A,0.000")]
    rows = [f"{p},{e:.3f},{height * min(e / 0.02, 1):.5f}" for p in "AB" for e in np.arange(0, until + 1e-9, 0.005)]
    path.write_text(head + "\n".join(rows) + "\n", encoding="utf-8")


def test_the_evaluation_finds_the_distance_from_the_middle(tmp_path):
    evaluate = program("evaluate")
    for name, height, until in (("one", 1.0, 0.4), ("two", 1.1, 0.4), ("three", 2.0, 0.3)):
        answer(tmp_path / f"{name}.csv", height, until)
    answers = {f.stem: evaluate.read(f)[1] for f in tmp_path.glob("*.csv")}
    rows = {(r["part"], r["answer"]): r for r in evaluate.compare(answers)}
    assert len(rows) == 6 and all(r["compared_until"] == 0.3 for r in rows.values())
    assert rows["A", "two"]["distance"] == pytest.approx(0, abs=1e-12)
    assert rows["A", "one"]["distance"] == pytest.approx(0.1 / 1.1)
    assert rows["B", "three"]["energy_against_middle"] == pytest.approx(2 / 1.1)


@pytest.mark.parametrize(
    "change, words",
    [
        (("# program: name and version of your program", "# program:"), "program"),
        (("part,strain,stress_MPa", "part;strain;stress"), "must begin"),
        (("A,0.100,", "A,lots,"), "not a part"),
        (("B,0.100,", "E,0.100,"), "A to D"),
        (("A,0.100,", "A,0.010,"), "growing strain"),
    ],
)
def test_a_wrong_file_is_explained(tmp_path, change, words):
    answer(tmp_path / "x.csv", 1.0)
    text = (tmp_path / "x.csv").read_text(encoding="utf-8")
    assert change[0] in text
    (tmp_path / "x.csv").write_text(text.replace(*change, 1), encoding="utf-8")
    with pytest.raises(ValueError, match=words):
        program("evaluate").read(tmp_path / "x.csv")
