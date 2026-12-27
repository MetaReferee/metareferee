"""The prepared rounds: the files fit the programs that made them, and the evaluations find known distances."""

import importlib.util
import pathlib
import re

import numpy as np
import pytest
from scipy import ndimage

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design
from metareferee.engines.native.engine import NativeCrush

ROUND = pathlib.Path(__file__).parents[1] / "rounds/solvers_1"
PRINTED = ROUND.parent / "printed_1"


def program(name: str, folder: pathlib.Path = ROUND):
    spec = importlib.util.spec_from_file_location(f"{folder.name}_{name}", folder / f"{name}.py")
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


# ----------------------------------------------------------------------------------------------- the round with printed parts
def body_of(name: str) -> np.ndarray:
    """All triangles of a binary STL file."""
    raw = (PRINTED / f"designs/{name}.stl").read_bytes()
    rows = np.frombuffer(raw, [("numbers", "<f4", (4, 3)), ("end", "<u2")], offset=84)
    assert len(rows) == int.from_bytes(raw[80:84], "little")
    return rows["numbers"][:, 1:].astype(float)


@pytest.mark.parametrize("name", ["part_A", "part_B", "part_C", "part_D", "bar", "block"])
def test_a_printed_body_is_closed_and_has_the_right_volume(name):
    make, body = program("make", PRINTED), body_of(name)
    _, corner = np.unique(body.reshape(-1, 3).round(4), axis=0, return_inverse=True)
    corner = corner.reshape(-1, 3)
    edges = {(a, b) for t in corner.tolist() for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
    assert len(edges) == 3 * len(corner) and all((b, a) in edges for a, b in edges), "every edge has two triangles"
    if name.startswith("part"):
        design = Design.load(PRINTED / f"designs/{name}.json")
        solid = design.shape.solid
        assert (solid == make.part(name[-1]).shape.solid).all() and ndimage.label(solid)[1] == 1
        wanted = solid.mean() * np.prod(np.diag(design.cell_mm)) * make.DEPTH_MM
        assert np.ptp(body.reshape(-1, 3), axis=0) == pytest.approx([60, 64.0625, 20], abs=0.01)
    else:
        wanted = {"bar": 8310, "block": 2000}[name]
    assert make.volume(body) == pytest.approx(wanted, rel=0.01)


def test_the_page_of_the_printed_round_holds_the_right_numbers():
    text, make = (PRINTED / "README.md").read_text(encoding="utf-8"), program("make", PRINTED)
    d = make.part("A")
    wide = make.COPIES * make.CELL_MM
    assert "60 mm wide, 64.06 mm high and 20 mm deep" in text and np.diag(d.cell_mm)[1] == pytest.approx(
        64.06, abs=0.005
    )
    assert f"{wide * make.DEPTH_MM:,.0f} mm²" in text
    thinnest = 0.075 * make.CELL_MM  # a rule of all families of random cells
    assert "No wall is thinner than 1.1 mm" in text and thinnest >= 1.1
    grams = [make.volume(body_of(f"part_{n}")) / 1000 for n in "ABCD"]
    assert "between 24 and 28 g" in text and 24 < min(grams) < max(grams) < 28


def curves_file(path: pathlib.Path, heights: dict[str, list[float]]) -> None:
    rows = [f"{part},{k},{e:.3f},{h * min(e / 0.02, 1):.6f}" for part, hs in heights.items()
            for k, h in enumerate(hs) for e in np.arange(0, 0.4501, 0.005)]  # fmt: skip
    path.write_text("part,copy,strain,stress_MPa\n" + "\n".join(rows) + "\n", encoding="utf-8")


def forecast_file(path: pathlib.Path, height: float, until: float = 0.4) -> None:
    rows = [f"A,{e:.3f},{height * min(e / 0.02, 1):.6f}" for e in np.arange(0, until + 1e-9, 0.005)]
    head = "# program: a ruler\n# seen: nothing\n# who: anonymous\npart,strain,stress_MPa\n"
    path.write_text(head + "\n".join(rows) + "\n", encoding="utf-8")


def test_a_prediction_is_compared_with_the_average_of_the_copies(tmp_path):
    evaluate = program("evaluate", PRINTED)
    curves_file(tmp_path / "curves.csv", {"A": [0.9, 1.0, 1.1], "B": [2.0]})
    for name, height, until in (("right", 1.0, 0.4), ("soft", 0.8, 0.4), ("short", 1.0, 0.2)):
        forecast_file(tmp_path / f"{name}.csv", height, until)
    answers = {n: evaluate.prediction(tmp_path / f"{n}.csv")[1] for n in ("right", "soft", "short")}
    rows = {r["prediction"]: r for r in evaluate.compare(evaluate.measured(tmp_path / "curves.csv"), answers)}
    assert set(rows) == {"right", "soft", "short"} and all(r["part"] == "A" and r["copies"] == 3 for r in rows.values())
    assert rows["right"]["distance"] == pytest.approx(0, abs=1e-5)
    assert rows["soft"]["distance"] == pytest.approx(0.2, abs=1e-5) and rows["soft"]["level_off"] == pytest.approx(-0.2)
    assert rows["right"]["scatter"] == pytest.approx(
        0.1 / 1.05 * 1.5, rel=0.06
    )  # 0.9 against 1.05 and 1.1 against 0.95
    assert 0.6 < rows["short"]["distance"] < 0.75, "what is not predicted counts as zero"
    assert "| A | soft | 20.0% |" in evaluate.report(list(rows.values()))


def test_nobody_can_change_a_sealed_file(tmp_path):
    evaluate = program("evaluate", PRINTED)
    path = tmp_path / "curves.csv"
    curves_file(path, {"A": [1.0, 1.1]})
    mark = evaluate.seal(path)
    assert path.read_text().startswith("# secret: ") and evaluate.fingerprint(path) == mark
    assert evaluate.seal(path) == mark, "a second try changes nothing"
    assert evaluate.measured(path)["A"]["0"][1][-1] == 1.0, "the curves can still be read"
    path.write_text(path.read_text().replace("1.100000", "1.100001", 1))
    assert evaluate.fingerprint(path) != mark
    curves_file(tmp_path / "same.csv", {"A": [1.0, 1.1]})
    assert evaluate.seal(tmp_path / "same.csv") != mark, "equal curves get different fingerprints"


def test_the_law_of_the_plastic_comes_out_of_a_tensile_test(tmp_path):
    """A made-up plastic with a known law is pulled, and the program finds the law again."""
    evaluate = program("evaluate", PRINTED)
    plastic = np.concatenate([[0.0], np.geomspace(1e-5, 0.08, 300)])
    true = 30 + 25 * (1 - np.exp(-plastic / 0.01)) + 100 * plastic
    total = true / 2000 + plastic
    springy = np.linspace(0, 29.9, 100)  # below 30 MPa, this plastic springs back completely
    total, true = np.append(springy / 2000, total), np.append(springy, true)
    strain, stress = np.expm1(total), true * np.exp(-total)
    rows = [f"tension,{k},{e:.7f},{s * f:.6f}" for k, f in enumerate((0.98, 1.02)) for e, s in zip(strain, stress)]
    (tmp_path / "solid.csv").write_text("# poisson: 0.4\ntest,copy,strain,stress_MPa\n" + "\n".join(rows) + "\n")
    evaluate.write_law(tmp_path / "solid.csv", tmp_path / "solid.yaml")
    found = Material.load(tmp_path / "solid.yaml")
    assert found.youngs_MPa == pytest.approx(2000, rel=0.02) and found.poisson == 0.4
    s, e = np.array(found.hardening).T
    assert s == pytest.approx(np.interp(e + 5e-4, plastic, true[100:]), rel=0.03) and e[-1] > 0.07
    brittle = [r for r in rows if float(r.split(",")[2]) < 0.004]
    (tmp_path / "brittle.csv").write_text("test,copy,strain,stress_MPa\n" + "\n".join(brittle) + "\n")
    with pytest.raises(ValueError, match=r"broke before|at least ten"):
        evaluate.write_law(tmp_path / "brittle.csv", tmp_path / "x.yaml")


def test_wrong_files_of_the_printed_round_are_explained(tmp_path):
    evaluate, path = program("evaluate", PRINTED), tmp_path / "x.csv"
    forecast_file(path, 1.0)
    good = path.read_text()
    for old, new, words in (("# seen: nothing\n", "", "seen"), ("part,strain", "part;strain", "must begin"),
                            ("A,0.100,", "E,0.100,", "begins with .E."), ("A,0.100,", "A,0.100,1,", "3 columns"),
                            ("A,0.100,", "A,ten,", "needs a strain"), ("A,0.100,", "A,10,", "between 0 and 1")):  # fmt: skip
        assert old in good
        path.write_text(good.replace(old, new, 1))
        with pytest.raises(ValueError, match=words):
            evaluate.prediction(path)
    assert sorted(evaluate.prediction(PRINTED / "prediction.csv")[1]) == list("ABCD")


def test_our_own_program_can_predict_a_printed_part():
    """Only the first half percent, with a coarse mesh: part D is springy there, like its cell in an endless pattern."""
    make = program("make", PRINTED)
    d = make.part("D")
    r = NativeCrush().run(d, Recipe.load("crush-cell-2d"), Material.load("house-plastic-1"),
                          **(make.RULES | {"strain": 0.005}), across=3)  # fmt: skip
    stress = r.history["stress_MPa"][-1] * np.diag(d.cell_mm)[0] / 60
    assert r.outcome == "completed" and 0.5 < stress < 2.0
