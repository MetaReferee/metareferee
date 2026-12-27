"""The quick numbers of strut lattices, compared with textbook formulas."""

import numpy as np
import pytest

from metareferee.core.cards_in import Material
from metareferee.core.design import Design
from metareferee.engines.beams import lattice_stiffness
from metareferee.errors import UnsupportedError
from metareferee.geometry.library import textbook
from metareferee.geometry.trusses import truss_cell
from metareferee.guess.struts import STRUT_LOAD, STRUT_SHAPE, for_strut_network, strut_numbers

PLASTIC = Material.load("house-plastic-1")
NAMES = (*STRUT_SHAPE, *STRUT_LOAD)


def named(design):
    return dict(zip(NAMES, strut_numbers(design, PLASTIC), strict=True))


def test_a_simple_cubic_lattice():
    """Only the upright struts work, and every number follows by hand."""
    d = textbook("simple-cubic", density=0.05, cell_mm=10.0)
    n, r = named(d), float(d.shape.radius_mm[0])
    young, section = PLASTIC.small_strain[0], np.pi * r**2 / 100
    assert n["struts in a cell"] == 3 and n["struts at a joint"] == 6 and n["solid share"] == pytest.approx(0.05)
    assert n["length over diameter, shortest strut"] == pytest.approx(10 / (2 * r))
    assert n["share of the solid in struts at 0 to 30 degrees to the load"] == pytest.approx(1 / 3)
    assert n["share of the solid in struts at 70 to 90 degrees to the load"] == pytest.approx(2 / 3)
    assert n["average squared cosine of the angle to the load"] == pytest.approx(1 / 3)
    assert n["stiffness along the load"] == pytest.approx(young * section, rel=1e-6)
    assert n["share of the stored energy that stretches the struts"] == pytest.approx(1)
    assert n["stress that 100% of the solid stay below"] == pytest.approx(1 / section, rel=1e-6)
    assert n["widening along the first edge for each unit of compression"] == pytest.approx(0, abs=1e-9)
    # neighbouring rows lean to different sides, and each upright strut bends against four flat ones
    inertia = np.pi * r**4 / 4
    clamped = 4 * np.pi**2 * young * inertia / 10**2 / 100
    lowest = min(v for k, v in n.items() if k.startswith("buckling stress"))
    assert 0.05 * clamped < lowest < clamped


def test_the_stiffness_agrees_with_the_beam_method():
    for d in (truss_cell("mirrored", 0), truss_cell("cubic", 1)):
        n = named(d)
        s = np.linalg.inv(lattice_stiffness(d.shape, d.cell_mm, *PLASTIC.small_strain, beams="slender"))
        assert n["stiffness along the load"] == pytest.approx(1 / s[2, 2], rel=1e-6)
        assert n["widening along the first edge for each unit of compression"] == pytest.approx(
            -s[0, 2] / s[2, 2], rel=1e-6
        )
        assert 0 < n["share of the stored energy that stretches the struts"] < 1
        levels = [v for k, v in n.items() if "of the solid stay below" in k]
        assert levels == sorted(levels) and levels[0] > 1


def test_a_turned_lattice_has_the_same_numbers():
    d = truss_cell("mirrored", 3)
    order = [2, 0, 1]  # the third edge becomes the first one
    s = d.shape
    turned = type(s)(s.nodes_fraction[:, order], s.start, s.end, s.shift[:, order], s.radius_mm)
    other = Design("turned", turned, d.cell_mm, load_direction=(1.0, 0.0, 0.0))
    a, b = for_strut_network(strut_numbers(d, PLASTIC)), for_strut_network(strut_numbers(other, PLASTIC))
    sideways = [k for k, n in enumerate(NAMES) if "widening" in n or "pattern" in n]
    same = np.setdiff1d(np.arange(len(NAMES)), sideways)
    assert np.allclose(a[same], b[same], atol=1e-6)
    assert np.allclose(np.sort(a[sideways]), np.sort(b[sideways]), atol=1e-5)


def test_only_lattices_in_space():
    with pytest.raises(UnsupportedError, match="in space"):
        strut_numbers(textbook("honeycomb", density=0.2), PLASTIC)
