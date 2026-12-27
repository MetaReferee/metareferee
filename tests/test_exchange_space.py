"""Input files of lattices in space for the solver CalculiX."""

import re
import shutil

import numpy as np
import pytest

from metareferee.cli import main
from metareferee.core.cards_in import Material
from metareferee.core.design import Design, Grid, cube
from metareferee.errors import RefereeError, UnsupportedError
from metareferee.exchange_space import SIDES, calculix_space, crush_with_calculix, space_model
from metareferee.geometry.bricks import determinants
from metareferee.geometry.library import textbook

PLASTIC = Material.load("house-plastic-1")
BLOCK = Design("block", Grid(np.ones((4, 4, 4), bool)), cube(1.0, 3))


@pytest.fixture(scope="module")
def lattice():
    return space_model(textbook("body-centred", density=0.2, cell_mm=2.0), PLASTIC, cells=[1, 1, 2], strain=0.02)


def test_every_node_of_a_brick_has_its_own_place(lattice):
    m = lattice
    assert m.size == pytest.approx([2, 2, 4]) and len(np.unique(m.nodes.round(9), axis=0)) == len(m.nodes)
    x = m.nodes[m.bricks]
    for k, (a, b) in enumerate(SIDES):
        assert np.allclose(x[:, 8 + k], (x[:, a] + x[:, b]) / 2)
    assert np.linalg.norm(x[:, 8:] - x[:, :1], axis=2).max() < 0.4  # no brick reaches across the block
    assert determinants(x[:, :8]).min() > 0
    for new, old, *steps in m.ties:
        assert m.nodes[new] - m.nodes[old] == pytest.approx(np.array(steps) * m.size)
    # a node without a brick is the original of a node beyond the border
    assert set(range(len(m.nodes))) - set(m.bricks.ravel().tolist()) <= set(m.ties[:, 1].tolist())


def test_the_equations_allow_exactly_an_even_stretch(lattice):
    """If every point moves as in an evenly stretched block, all equations hold. A single missing one would tear it."""
    m, text, stretch = lattice, calculix_space(lattice), np.array([0.03, 0.01, -0.07])
    move = np.vstack([m.nodes * stretch, m.size * stretch])
    blocks = re.findall(r"\*EQUATION\n(\d)\n([^*]+)", text)
    assert len(blocks) == 3 * len(m.ties)
    for count, words in blocks:
        v = [float(w) for w in words.split(",")]
        assert len(v) == 3 * int(count)
        assert sum(c * move[int(n) - 1, int(d) - 1] for n, d, c in zip(v[::3], v[1::3], v[2::3])) == pytest.approx(0)
    assert f"\n{len(m.nodes) + 1}, 3, 3, -0.08\n" in text  # 2% of 4 mm
    assert max(map(len, text.splitlines())) < 133 and text.isascii()


def test_the_upper_border_carries_the_force(lattice):
    """The force is added up over all nodes that lie one block higher than their original."""
    m, text = lattice, calculix_space(lattice)
    up = {int(w) for w in text.split("*NSET, NSET=UP\n")[1].split("\n*")[0].replace("\n", " ").split(",")}
    assert up == {int(n) + 1 for n, _, _, _, z in m.ties if z}
    assert all(m.nodes[n - 1, 2] > 0.9 * m.size[2] for n in up)


def test_what_cannot_be_exported():
    octet = textbook("octet", density=0.2)
    with pytest.raises(UnsupportedError, match="plastic"):
        space_model(octet, Material.load("house-rubber-1"))
    with pytest.raises(UnsupportedError, match="repeats"):
        space_model(octet, PLASTIC, support="plates")
    with pytest.raises(UnsupportedError, match="space"):
        space_model(textbook("square", density=0.2), PLASTIC)
    with pytest.raises(RefereeError, match="not installed"):
        crush_with_calculix(space_model(BLOCK, PLASTIC, bricks_along_cell=[2, 2]), program="no-such-program")


@pytest.mark.skipif(shutil.which("ccx") is None, reason="CalculiX is not installed")
def test_calculix_finds_the_stiffness_of_a_full_block():
    m = space_model(BLOCK, PLASTIC, cells=[1, 1, 1], strain=0.02, bricks_along_cell=[2, 2])
    r, (young, nu) = crush_with_calculix(m, first=0.05, largest=0.5), PLASTIC.small_strain
    assert r["stress_MPa"][1] / r["strain"][1] == pytest.approx(young, rel=3e-3)
    for name in ("side_strain", "side_strain_2"):
        assert r[name][1] / r["strain"][1] == pytest.approx(nu, rel=3e-3)


def test_the_command(tmp_path, capsys):
    textbook("octet", density=0.3, cell_mm=4.0).save(tmp_path / "o.json")
    out = tmp_path / "o.inp"
    assert main(["export", str(tmp_path / "o.json"), "--to", "calculix", "--cells", "1", "--out", str(out)]) == 0
    assert "TYPE=C3D20R" in out.read_text() and "octet" in out.read_text()[:100]
    assert "bricks" in capsys.readouterr().out
    assert main(["export", str(tmp_path / "o.json"), "--to", "abaqus"]) != 0
    assert "CalculiX" in capsys.readouterr().err
