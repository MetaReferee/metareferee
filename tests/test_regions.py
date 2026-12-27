"""Designs that fill one side of a surface equation. The simplest one is a flat plate, whose thickness is known exactly."""

from __future__ import annotations

import numpy as np
import pytest

from metareferee.checks import check_design
from metareferee.cli import main
from metareferee.core.design import Design, Region, cube
from metareferee.core.fingerprint import exact_fingerprint, shape_vector
from metareferee.errors import DesignError, RefereeError, UnsupportedError
from metareferee.geometry.bricks import brick_mesh
from metareferee.geometry.density import at_density
from metareferee.geometry.library import FILLED, textbook
from metareferee.geometry.raster import filling, region_distance, relative_density, to_grid
from metareferee.readers import read_design
from metareferee.readers.surfaces import region_design


def plate(share: float) -> Design:
    """Solid where cos(x) > c. This is a flat plate at the border of the cell that fills the wanted share."""
    return Design("plate", Region(f"cos(x) - {np.cos(np.pi * share):.12f}"), cube(10.0))


def test_a_flat_plate_has_the_right_thickness_and_distance():
    d = plate(0.3)
    assert relative_density(d, 200) == pytest.approx(0.3, abs=1e-9)
    assert float(filling(d, 40).mean()) == pytest.approx(0.3, abs=1e-3)
    distance = region_distance(d.shape.equation, d.cell_mm, (200, 1, 1))[:, 0, 0]
    x = 10 * (np.arange(200) + 0.5) / 200
    near = np.abs(x - 1.5) < 0.2  # the plate reaches from -1.5 to 1.5 mm, and the estimate is good near its side
    assert np.allclose(distance[near], x[near] - 1.5, atol=0.01)
    assert distance[0] < 0 < distance[100]


def test_the_bricks_of_a_flat_plate_end_exactly_at_its_sides():
    m = brick_mesh(plate(0.37), 12)
    side = np.unique(np.round(m.nodes[m.skin.ravel(), 0], 6))
    assert np.allclose(side, [1.85, 8.15], atol=2e-3)
    assert m.volumes.sum() / m.size.prod() == pytest.approx(0.37, abs=1e-3)


@pytest.mark.parametrize("name", FILLED)
def test_textbook_lattices_with_one_filled_side(name):
    d = textbook(name, density=0.3, cell_mm=6.0)
    assert d.kind == "region" and relative_density(d, 96) == pytest.approx(0.3, abs=0.003)
    assert check_design(d).ok
    m = brick_mesh(d, 12)
    assert m.volumes.sum() / m.size.prod() == pytest.approx(0.3, abs=0.006)
    again = Design.from_dict(d.to_dict())
    assert again.shape.equation == d.shape.equation and exact_fingerprint(again) == exact_fingerprint(d)


def test_both_sides_of_a_gyroid_are_mirror_images_and_fill_the_cell():
    one = region_design("gyroid")
    other = region_design("-(sin(x)*cos(y) + sin(y)*cos(z) + sin(z)*cos(x))")
    a, b = to_grid(one, 32).solid, to_grid(other, 32).solid
    assert (a ^ b).mean() > 0.999
    assert np.allclose(shape_vector(one), shape_vector(other), atol=1e-6)
    assert exact_fingerprint(one) != exact_fingerprint(other)


def test_lattices_below_their_limit_fall_into_pieces():
    assert check_design(textbook("diamond-filled", density=0.085)).ok
    assert not check_design(textbook("diamond-filled", density=0.075)).ok
    assert check_design(textbook("primitive-filled", density=0.23)).ok
    assert not check_design(textbook("primitive-filled", density=0.20)).ok


def test_the_share_of_solid_can_be_changed():
    d = at_density(textbook("iwp-filled", density=0.2), 0.4)
    assert relative_density(d, 96) == pytest.approx(0.4, abs=0.003)
    assert at_density(d, 0.2).kind == "region"


def test_a_text_file_can_describe_a_filled_side(tmp_path):
    file = tmp_path / "surfaces.txt"
    file.write_text("cos(x) + cos(y) + cos(z)\nneovius\n", encoding="utf-8")
    assert main(["convert", str(file), str(tmp_path / "a.json"), "--density", "0.4", "--filled"]) == 0
    d = Design.load(tmp_path / "a.json")
    assert d.kind == "region" and relative_density(d, 96) == pytest.approx(0.4, abs=0.003)
    with pytest.raises(DesignError, match="wall thickness"):
        read_design(file, line=1, wall_mm=0.4, filled=True)


def test_wrong_input_gives_a_clear_reason():
    with pytest.raises(DesignError, match="equation"):
        Region("  ")
    with pytest.raises(UnsupportedError, match="density"):
        textbook("gyroid-filled", radius_mm=1.0)
    with pytest.raises(RefereeError, match="repeat"):
        region_design("cos(0.5*x)")
    with pytest.raises(DesignError, match="between 0 and 1"):
        region_design("gyroid", density=1.2)
    with pytest.raises(RefereeError):
        Design.from_dict(
            {"schema": "metareferee/design/1", "name": "a", "kind": "region", "cell_mm": cube(1.0).tolist()}
        )
