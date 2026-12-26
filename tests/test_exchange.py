"""Input files for other solvers."""

import re
import shutil

import numpy as np
import pytest

from metareferee.cli import main
from metareferee.core.cards_in import Material
from metareferee.core.design import Design, Grid
from metareferee.errors import RefereeError, UnsupportedError
from metareferee.exchange import _read_dat, abaqus, calculix, lsdyna, model_of, run_calculix, write
from metareferee.geometry.library import textbook

PLASTIC = Material.load("house-plastic-1")
COARSE = {"cells": [1, 1], "across": 3, "elements_along_cell": 10, "strain": 0.02}


@pytest.fixture(scope="module")
def cell():
    return model_of(textbook("square", density=0.4, cell_mm=2.0), PLASTIC, **COARSE)


@pytest.fixture(scope="module")
def between_plates():
    solid = np.zeros((24, 16), bool)
    solid[4:9], solid[15:20], solid[4:20, 6:10] = True, True, True  # two legs and a bar, with space on both sides
    return model_of(
        Design("bridge", Grid(solid), np.diag([3.0, 2.0])), PLASTIC, support="plates", side="fixed", **COARSE
    )


def test_every_corner_has_its_own_node(cell):
    """The copies of the nodes lie one cell further on, and the elements keep their shape and their area."""
    for new, old, sx, sy in cell.ties:
        assert cell.nodes[new] - cell.nodes[old] == pytest.approx(np.array([sx, sy]) * cell.size)
    x = cell.nodes[cell.quads]
    d1, d2 = x[:, 2] - x[:, 0], x[:, 3] - x[:, 1]
    area = 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    assert (area > 0).all() and area.sum() / cell.size.prod() == pytest.approx(0.36, abs=0.03)
    assert len(np.unique(np.round(cell.nodes, 9), axis=0)) == len(cell.nodes)


def test_the_surface_has_no_edge_on_the_border_of_the_cell(cell):
    """Each edge of the surface looks into a hole, so its middle lies inside of the cell."""
    ends = [cell.nodes[cell.quads[e, [s - 1, s % 4]]] for e, s in cell.edges]
    middle = np.mean(ends, axis=1) % cell.size
    assert len(cell.edges) > 20 and (np.abs(middle - cell.size / 2).max(axis=1) < 0.45 * cell.size.min()).all()


def read_equations(text):
    """Terms of all equations of an input file: (point, direction, factor)."""
    out = []
    for block in re.findall(r"\*EQUATION\n\d+\n([^*]+)", text):
        v = [float(w) for w in block.replace("\n", " ").split(",")]
        out.append([(int(a), int(b), c) for a, b, c in zip(v[::3], v[1::3], v[2::3])])
    return out


def test_the_equations_allow_exactly_an_even_stretch(cell):
    """If every point moves as in an evenly stretched sheet, all equations hold."""
    text, stretch = abaqus(cell), np.array([0.03, -0.07])
    move = np.vstack([cell.nodes * stretch, [cell.size[0] * stretch[0], 0], [0, cell.size[1] * stretch[1]]])
    equations = read_equations(text)
    assert len(equations) == 2 * len(cell.ties)
    for terms in equations:
        assert sum(c * move[n - 1, d - 1] for n, d, c in terms) == pytest.approx(0, abs=1e-12)
    assert f"{len(cell.nodes) + 2}, 2, 2, -0.04" in text  # 2% of 2 mm


def test_the_files_hold_the_whole_model(cell, between_plates):
    text = abaqus(cell)
    assert text.count("\n*") > 10 and "*PLASTIC\n40.62, 0\n" in text and "2306, 0.35" in text
    assert "TYPE=CPE4R" in text and "*CONTACT PAIR" not in text  # contact only works between plates
    other = abaqus(between_plates)
    assert "*CONTACT PAIR" in other and "*FRICTION\n0.4" in other
    simple = calculix(cell, bricks="C3D8")
    assert simple.count("*EQUATION") == 2 * text.count("*EQUATION") and "TYPE=C3D8," in simple
    keys = lsdyna(between_plates)
    assert keys.startswith("*KEYWORD") and keys.rstrip().endswith("*END") and "never tried" in keys
    rows = keys.split("*ELEMENT_SHELL\n")[1].split("\n*")[0].splitlines()
    assert len(rows) == len(between_plates.quads) and len(rows[0]) == 48


@pytest.mark.parametrize("which", ["cell", "between_plates"])
def test_bricks_with_a_node_in_the_middle_of_each_side(which, request):
    """Every middle node lies halfway between its corners, and an even stretch fulfils all equations."""
    m = request.getfixturevalue(which)
    text = calculix(m)
    rows = lambda word: [x for x in text.split(word)[1].split("\n*")[0].split("\n")[1:] if x]  # noqa: E731
    x = np.array([[float(v) for v in r.split(",")[1:]] for r in rows("*NODE, NSET=NALL")])
    bricks = np.array(" ".join(rows("*ELEMENT, TYPE=C3D20R")).replace(",", " ").split(), int).reshape(-1, 21)[:, 1:] - 1
    assert len(bricks) == len(m.quads) and len(np.unique(x.round(9), axis=0)) == len(x)
    ends = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    for k, (a, b) in enumerate(ends):
        assert np.allclose(x[bricks[:, 8 + k]], (x[bricks[:, a]] + x[bricks[:, b]]) / 2, atol=1e-8)
    # a node without a brick is the original of nodes that lie in a neighbouring cell
    originals = {terms[1][0] - 1 for terms in read_equations(text)}
    assert set(range(len(x) - 2)) - set(bricks.ravel().tolist()) <= originals
    stretch = np.array([0.0 if m.plates else 0.03, -0.07, 0])
    move = x * stretch
    move[-2:] = [[m.size[0] * stretch[0], 0, 0], [0, m.size[1] * stretch[1], 0]]
    equations = read_equations(text)
    assert len(equations) > 2.5 * len(read_equations(calculix(m, bricks="C3D8"))) / 2
    for terms in equations:
        assert sum(c * move[n - 1, d - 1] for n, d, c in terms) == pytest.approx(0, abs=1e-8)


def test_the_ends_are_glued_to_the_plates(between_plates):
    m = between_plates
    assert m.bottom.sum() > 4 and m.top.sum() > 4 and len(m.ties) == 0
    text, load = abaqus(m), len(m.nodes) + 2
    glued = {int(line.split(",")[0]) for line in text.split("*BOUNDARY\n")[1].splitlines() if line.endswith(", 1, 2")}
    assert glued == set((np.flatnonzero(m.bottom) + 1).tolist())
    assert (
        all(terms[1] == (load, 2, -1.0) for terms in read_equations(text)) and len(read_equations(text)) == m.top.sum()
    )


def test_what_cannot_be_exported(cell):
    with pytest.raises(UnsupportedError, match="plane cells"):
        model_of(textbook("octet", density=0.1), PLASTIC)
    with pytest.raises(UnsupportedError, match="plastic"):
        model_of(textbook("square", density=0.4), Material.load("house-rubber-1"))
    with pytest.raises(UnsupportedError, match="two plates"):
        lsdyna(cell)
    with pytest.raises(UnsupportedError, match="no format"):
        write(cell, "excel")


def test_reading_a_result_file():
    text = """
 displacements (vx,vy,vz) for set LOAD and time  0.2000000E-02

        58  0.000000E+00 -2.000000E-05  0.000000E+00

 total force (fx,fy,fz) for set UP and time  0.2000000E-02

       -4.416782E-15 -1.310652E-02 -9.757820E-19

 displacements (vx,vy,vz) for set SIDE and time  0.2000000E-02

        57  1.076932E-05  0.000000E+00  0.000000E+00
"""
    assert _read_dat(text) == {"move": [-2e-5], "force": [-1.310652e-2], "wide": [1.076932e-5]}
    assert _read_dat("Something went wrong.") == {}


def test_a_missing_program_is_explained(cell):
    with pytest.raises(RefereeError, match="not installed"):
        run_calculix(cell, program="no-such-program")


@pytest.mark.skipif(shutil.which("ccx") is None, reason="CalculiX is not installed")
def test_calculix_finds_the_same_stiffness_of_a_block():
    block = Design("block", Grid(np.ones((8, 8), bool)), np.eye(2))
    found = run_calculix(model_of(block, PLASTIC, cells=[1, 1], element_share=0.2, strain=0.01))
    young, nu = PLASTIC.small_strain
    first = found["strain"] < 0.01
    slope = found["stress_MPa"][1] / found["strain"][1]
    assert first.any() and slope == pytest.approx(young / (1 - nu**2), rel=2e-3)
    assert found["side_strain"][1] / found["strain"][1] == pytest.approx(nu / (1 - nu), rel=2e-3)


def test_the_command(tmp_path):
    textbook("honeycomb", density=0.3, cell_mm=4.0).save(tmp_path / "h.json")
    for solver in ("calculix", "abaqus"):
        out = tmp_path / f"{solver}.inp"
        assert main(["export", str(tmp_path / "h.json"), "--to", solver, "--cells", "1", "--out", str(out)]) == 0
        assert out.read_text().startswith("*") and "honeycomb" in out.read_text()[:300]
