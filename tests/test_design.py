"""The design object, its file format and its fingerprints."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from metareferee.core.cards_in import Material
from metareferee.core.design import Design, Grid, Mesh, Struts, Surface, cube, struts_from_list
from metareferee.core.encoding import canonical_json, pack_array, unpack_array
from metareferee.core.fingerprint import exact_fingerprint, nearest, shape_distance, shape_vector
from metareferee.errors import DesignError, FileError
from metareferee.geometry.library import random_cell, textbook
from metareferee.geometry.raster import to_grid


def tetrahedron() -> Mesh:
    return Mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])


def examples(rng: np.random.Generator) -> list[Design]:
    return [
        textbook("octet", density=0.1),
        textbook("honeycomb", density=0.2),
        textbook("gyroid", density=0.15),
        Design("pixels", Grid(rng.random((12, 9)) > 0.5), np.diag([4.0, 3.0]), stated={"relative_density": 0.5}),
        Design("voxels", Grid(rng.random((5, 6, 7)) > 0.5), cube(3), periodic=(True, False, True)),
        Design("mesh", tetrahedron(), cube(1)),
    ]


def test_saved_designs_come_back_unchanged(tmp_path, rng):
    for design in examples(rng):
        path = tmp_path / "design.json"
        design.save(path)
        again = Design.load(path)
        assert again.kind == design.kind
        assert again.to_dict() == design.to_dict()
        assert exact_fingerprint(again) == exact_fingerprint(design)


@pytest.mark.parametrize(
    "change",
    [
        {"schema": "other/1"},
        {"kind": "steps"},
        {"cell_mm": [[1, 0], [0, 1]]},
        {"cell_mm": [[1, 0, 0], [2, 0, 0], [0, 0, 1]]},
        {"struts": []},
        {"struts": [{"from": 0, "to": 9, "shift": [0, 0, 0], "radius_mm": 1}]},
        {"struts": [{"from": 0, "to": 1, "shift": [0, 0, 0], "radius_mm": -1}]},
        {"struts": [{"from": 0, "to": 1, "shift": [0, 0.5, 0], "radius_mm": 1}]},
        {"nodes_fraction": [[0, 0, 0], ["a", 0, 0]]},
        {"load_direction": [0, 0, 0]},
        {"unknown_field": 1},
    ],
)
def test_wrong_fields_are_refused_with_a_clear_message(body_centred, change):
    data = {**body_centred.to_dict(), **change}
    with pytest.raises((FileError, DesignError)) as caught:
        Design.from_dict(json.loads(json.dumps(data)), source="my-file.json")
    assert caught.value.problem.endswith((".", ":")) or caught.value.source


def test_numbers_that_are_not_finite_are_refused():
    with pytest.raises(DesignError):
        struts_from_list([[0, 0, np.nan]], [(0, 0, (1, 0, 0))], 1)
    with pytest.raises(DesignError):
        Design("x", Surface("cos(x)", 1.0), np.full((3, 3), np.inf))
    with pytest.raises(DesignError):
        Grid(np.array([[0.2, 1.0]]))


@given(st.integers(0, 2**32 - 1), st.sampled_from(["bits", "float", "int"]), st.lists(st.integers(0, 5), max_size=3))
def test_arrays_survive_packing(seed, kind, shape):
    rng = np.random.default_rng(seed)
    a = {"bits": rng.random(shape) > 0.5, "float": rng.normal(size=shape), "int": rng.integers(-99, 99, shape)}[kind]
    a = np.asarray(a)
    b = unpack_array(json.loads(json.dumps(pack_array(a))))
    assert b.shape == a.shape and (b == a).all()


def test_a_small_file_cannot_unpack_to_a_huge_array():
    bomb = pack_array(np.zeros(1000))
    bomb["shape"] = [10**12]
    with pytest.raises(FileError):
        unpack_array(bomb)
    lie = pack_array(np.zeros(100_000))
    lie["shape"] = [10]  # holds far more than it says
    with pytest.raises(FileError):
        unpack_array(lie)


def test_canonical_json_has_one_fixed_form():
    assert canonical_json({"b": 1, "a": [1.5, "é"]}) == canonical_json({"a": [1.5, "é"], "b": 1})
    with pytest.raises(ValueError):
        canonical_json({"a": float("nan")})


# ---- fingerprints -------------------------------------------------------


@given(st.integers(0, 2**32 - 1))
def test_exact_fingerprint_ignores_how_a_lattice_is_written(seed):
    rng = np.random.default_rng(seed)
    d = textbook(rng.choice(["octet", "kelvin", "body-centred-edges", "honeycomb"]), density=0.1)
    s = d.shape
    assert isinstance(s, Struts)
    order = rng.permutation(len(s.nodes_fraction))
    number = np.argsort(order)
    whole = rng.integers(-2, 3, s.nodes_fraction.shape)  # move nodes by whole cells
    nodes = (s.nodes_fraction + whole)[order]
    start, end, shift = number[s.start], number[s.end], s.shift + whole[s.start] - whole[s.end]
    back = rng.random(len(start)) < 0.5  # reverse some struts
    start, end = np.where(back, end, start), np.where(back, start, end)
    shift = np.where(back[:, None], -shift, shift)
    twice = rng.permutation(np.r_[np.arange(len(start)), rng.integers(0, len(start), 3)])
    other = Struts(nodes, start[twice], end[twice], shift[twice], s.radius_mm[twice])
    assert exact_fingerprint(d.with_shape(other)) == exact_fingerprint(d)


def test_exact_fingerprint_sees_real_changes():
    d = textbook("octet", density=0.1)
    s = d.shape
    assert isinstance(s, Struts)
    seen = {exact_fingerprint(d)}
    seen.add(exact_fingerprint(textbook("octet", density=0.11)))
    seen.add(exact_fingerprint(textbook("octet", density=0.1, cell_mm=11)))
    seen.add(
        exact_fingerprint(d.with_shape(Struts(s.nodes_fraction, s.start[1:], s.end[1:], s.shift[1:], s.radius_mm[1:])))
    )
    seen.add(exact_fingerprint(Design("x", s, d.cell_mm, load_direction=(1, 0, 0))))
    assert len(seen) == 5
    renamed = Design("another name", s, d.cell_mm, origin={"method": "somebody"})
    assert exact_fingerprint(renamed) in seen


@pytest.mark.parametrize("shape", [(24, 24), (24, 24, 24)])
def test_shape_vector_ignores_shifts_mirrors_and_quarter_turns(shape, rng):
    a = rng.random(shape) > 0.6
    cell = np.eye(len(shape))
    v = shape_vector(Design("a", Grid(a), cell))
    moved = np.roll(a, tuple(rng.integers(0, 24, len(shape))), tuple(range(len(shape))))
    turned = np.rot90(moved, 1, (0, 1))
    for b in (moved, moved[::-1], turned, np.swapaxes(moved, 0, -1)):
        assert shape_distance(v, shape_vector(Design("b", Grid(b), cell))) < 0.01
    other = shape_vector(Design("c", Grid(rng.random(shape) > 0.6), cell))
    assert shape_distance(v, other) > 0.05


def test_nearest_finds_the_copy():
    names = ["octet", "kelvin", "body-centred", "simple-cubic"]
    library = np.array([shape_vector(textbook(n, density=0.15)) for n in names])
    d = textbook("kelvin", density=0.15)
    s = d.shape
    assert isinstance(s, Struts)
    shifted = Struts(np.add(s.nodes_fraction, [0.25, 0.5, 0.125]), s.start, s.end, s.shift, s.radius_mm)
    i, distance = nearest(shape_vector(d.with_shape(shifted)), library)
    assert names[i] == "kelvin" and distance < 0.05
    for k, one in enumerate(library):  # both functions must state the same distance
        assert nearest(library[0], one[None])[1] == pytest.approx(shape_distance(library[0], library[k]), abs=1e-12)


def test_shape_vector_hardly_depends_on_the_grid():
    d = textbook("gyroid", density=0.3)
    assert shape_distance(shape_vector(d, 64), shape_vector(d, 40)) < 0.01
    tiny = shape_vector(Design("t", Grid(np.eye(2, dtype=bool)), np.eye(2)))
    assert np.isfinite(tiny).all()


def test_a_shifted_lattice_and_its_voxel_version_are_near_copies(rng):
    for name in ("kelvin", "octet", "triangle"):
        d = textbook(name, density=0.15)
        s = d.shape
        assert isinstance(s, Struts)
        v = shape_vector(d)
        moved = Struts(s.nodes_fraction + rng.random(s.dim), s.start, s.end, s.shift, s.radius_mm)
        assert shape_distance(v, shape_vector(d.with_shape(moved))) < 0.01
        assert shape_distance(v, shape_vector(d.with_shape(to_grid(d, 96)))) < 0.05
        assert shape_distance(v, shape_vector(textbook(name, density=0.3))) > 0.05


EXACT = ["241bd1f86145", "8594f0eaf74b", "5b05d808faca", "e64cb7535568"]
SHAPE = [
    [729, 0.08771, 0.0, 0.0, 2.28181],
    [81, 0.19, 1e-05, 0.39993, 1.55214],
    [81, 0.50304, 0.28135, 0.03787, 1.00345],
]
"""Length of the shape vector, its first, second and eighth number, and its norm."""


def test_fingerprints_never_change_by_accident():
    """Cards name their designs by fingerprint. If this test fails, old cards no longer find their designs.

    A wanted change needs a new version of the file format and an entry in project/DECISIONS.md.
    """
    octet, honeycomb = textbook("octet", density=0.1), textbook("honeycomb", density=0.2)
    pixels, gyroid = random_cell(0), textbook("gyroid", density=0.1)
    codes = [exact_fingerprint(d).removeprefix("sha256:")[:12] for d in (octet, honeycomb, pixels, gyroid)]
    assert codes == EXACT
    for d, expected in zip((octet, honeycomb, pixels), SHAPE):
        v = shape_vector(d)
        assert [len(v), *np.round([v[0], v[1], v[7], np.linalg.norm(v)], 5).tolist()] == pytest.approx(
            expected, abs=2e-5
        )


@pytest.mark.parametrize(
    "wrong", [{"periodic": (True, True)}, {"load_direction": (0.0, 1.0)}, {"periodic": (True,) * 4}]
)
def test_repeat_and_load_need_one_entry_per_direction(body_centred, wrong):
    with pytest.raises(DesignError, match="need 3 entries"):
        replace(body_centred, **wrong)


@pytest.mark.parametrize("points, triangles", [((4, 2), (4, 3)), ((4, 3), (4, 4)), ((4, 3), (3, 3))])
def test_a_mesh_needs_points_in_space_and_enough_triangles(points, triangles):
    with pytest.raises(DesignError):
        Mesh(np.random.default_rng(0).random(points), np.zeros(triangles, int) + np.arange(triangles[1]))


@pytest.mark.parametrize(
    "table", [[[40, 0.0], [50, 0.1], [60, 0.05]], [[40, 0.0], [50, 0.1], [45, 0.2]], [[40, 0.01], [50, 0.1]]]
)
def test_a_material_table_must_grow(table):
    data = {"schema": "metareferee/material/1", "name": "a", "law": "plastic", "source": "test", "youngs_MPa": 1000.0,
            "poisson": 0.3, "hardening": table}  # fmt: skip
    with pytest.raises(FileError, match="must start at plastic strain 0"):
        Material.from_dict(data)


def test_random_cells_never_change_by_accident():
    """Studies name their random cells only by number. Cell 55 depends on the smallest accepted width of a wall."""
    codes = [exact_fingerprint(random_cell(k)).removeprefix("sha256:")[:12] for k in (0, 55, 101)]
    assert codes == ["5b05d808faca", "bf7b7070f497", "e8106826b7c2"]


def test_a_single_strut_that_leads_too_far_away_is_refused():
    with pytest.raises(DesignError, match="1,000 cells away"):
        struts_from_list([[0, 0, 0]], [(0, 0, (1, 0, 0)), (0, 0, (0, 5000, 0))], 0.1)
    with pytest.raises(DesignError, match="1,000 cells away"):
        struts_from_list([[0, 0, 0], [0, 2000, 0]], [(0, 1, (0, 0, 0))], 0.1)


def test_only_one_end_of_a_strut_may_be_wrong():
    nodes = np.zeros((2, 3))
    for start, end in ((0, 2), (2, 0), (0, -1), (-1, 0)):
        with pytest.raises(DesignError, match="does not exist"):
            Struts(nodes, np.array([start]), np.array([end]), np.array([[1, 0, 0]]), np.array([0.1]))


@pytest.mark.parametrize("size", [1e-3, 1.0, 1e3])
def test_a_flat_cell_is_refused_at_every_size(size):
    cell = size * np.array([[1.0, 0.0], [1.0, 1e-10]])
    with pytest.raises(DesignError, match="do not span"):
        Design("flat", Grid(np.ones((4, 4), bool)), cell)
    Design("thin", Grid(np.ones((4, 4), bool)), size * np.diag([1.0, 1e-3]))


def test_soft_materials_are_accepted_but_no_strength_of_zero():
    data = {"schema": "metareferee/material/1", "name": "a", "law": "plastic", "source": "test", "youngs_MPa": 10.0,
            "poisson": 0.3, "hardening": [[0.4, 0.0], [0.5, 0.1], [0.5, 0.2]]}  # fmt: skip
    assert Material.from_dict(data).hardening[0] == (0.4, 0.0)
    with pytest.raises(FileError):
        Material.from_dict({**data, "hardening": [[0.0, 0.0], [0.5, 0.1]]})
