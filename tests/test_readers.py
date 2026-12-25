"""Every reader brings a design back unchanged, and refuses broken or dangerous files with a clear message."""

from __future__ import annotations

import io
import pathlib
import pickle
import sys
import zipfile

import numpy as np
import pytest

from metareferee.core.design import Design, Grid, Mesh, cube
from metareferee.core.fingerprint import exact_fingerprint
from metareferee.errors import DesignError, FileError, RefereeError
from metareferee.geometry.library import textbook
from metareferee.readers import read_design, read_mesh, read_pixel_table, read_strut_npz, read_voxels
from metareferee.readers.grids import mirror_quarter, save_pixel_table, save_voxels
from metareferee.readers.meshes import save_obj, save_stl
from metareferee.readers.strut_graphs import cell_from_lengths, save_strut_npz
from metareferee.readers.surfaces import surface_design


def box_mesh(size=(1.0, 2.0, 3.0)) -> Mesh:
    p = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)]) * size
    t = [
        [0, 1, 3],
        [0, 3, 2],
        [4, 6, 7],
        [4, 7, 5],
        [0, 4, 5],
        [0, 5, 1],
        [2, 3, 7],
        [2, 7, 6],
        [0, 2, 6],
        [0, 6, 4],
        [1, 5, 7],
        [1, 7, 3],
    ]
    return Mesh(p, t)


# ---- there and back -----------------------------------------------------


@pytest.mark.parametrize("name", ["octet", "kelvin", "body-centred", "simple-cubic", "diamond-struts"])
def test_strut_graph_there_and_back(tmp_path, name):
    design = textbook(name, density=0.12, cell_mm=8)
    save_strut_npz(design, tmp_path / "a.npz")
    again = read_strut_npz(tmp_path / "a.npz", density=0.12)
    assert exact_fingerprint(again) == exact_fingerprint(design)
    save_strut_npz(again, tmp_path / "b.npz")
    assert exact_fingerprint(read_design(tmp_path / "b.npz", density=0.12)) == exact_fingerprint(design)


def test_slanted_cells_keep_their_angles():
    cell = cell_from_lengths(np.array([1.0, 1.2, 0.9]), np.array([80.0, 95.0, 110.0]))
    length = np.linalg.norm(cell, axis=1)
    assert np.allclose(length, [1.0, 1.2, 0.9])
    cosine = [
        cell[1] @ cell[2] / length[1] / length[2],
        cell[0] @ cell[2] / length[0] / length[2],
        cell[0] @ cell[1] / length[0] / length[1],
    ]
    assert np.allclose(np.degrees(np.arccos(cosine)), [80, 95, 110])
    flat = cell_from_lengths(np.ones(3), np.array([90.0, 90.0, 12.0]))  # two edges with a very small angle
    assert np.degrees(np.arccos(flat[0] @ flat[1])) == pytest.approx(12) and np.allclose(
        np.linalg.norm(flat, axis=1), 1
    )
    with pytest.raises(DesignError):
        cell_from_lengths(np.ones(3), np.array([10.0, 10.0, 170.0]))


def test_pixel_table_there_and_back(tmp_path, rng):
    designs = [Design(str(i), Grid(rng.random((8, 8)) > 0.4), np.eye(2)) for i in range(3)]
    save_pixel_table(designs, tmp_path / "t.csv")
    for i, d in enumerate(designs):
        again = read_pixel_table(tmp_path / "t.csv", row=i, quarter=False)
        assert exact_fingerprint(again) == exact_fingerprint(d)


def test_a_quarter_is_mirrored_as_in_the_published_script(tmp_path):
    """First index sideways, second index along the load, with the mirror image first along the load."""
    q = np.arange(9).reshape(3, 3)
    full = mirror_quarter(q)
    assert full.shape == (6, 6)
    assert (full[:3, 3:] == q).all() and (full[3:, 3:] == q[::-1]).all() and (full[:3, :3] == q[:, ::-1]).all()
    (tmp_path / "geometries.csv").write_text("1,1,0,1\n0.0,1.0,1e0,1\n")
    d = read_design(tmp_path / "geometries.csv", row=1, cell_mm=2.0)
    assert isinstance(d.shape, Grid) and d.shape.solid.shape == (4, 4) and d.cell_volume == 4


def test_voxels_there_and_back(tmp_path, rng):
    d = Design("v", Grid(rng.random((4, 5, 6)) > 0.5), np.diag([0.4, 0.5, 0.6]))
    save_voxels(d, tmp_path / "v.npz")
    assert exact_fingerprint(read_voxels(tmp_path / "v.npz", voxel_mm=0.1)) == exact_fingerprint(d)
    np.save(tmp_path / "v.npy", np.asfortranarray(d.shape.solid.astype(np.uint8)))
    assert exact_fingerprint(read_design(tmp_path / "v.npy", voxel_mm=0.1)) == exact_fingerprint(d)
    np.save(tmp_path / "grey.npy", rng.random((4, 4, 4)))
    with pytest.raises(FileError, match="threshold"):
        read_voxels(tmp_path / "grey.npy", voxel_mm=0.1)
    assert read_voxels(tmp_path / "grey.npy", voxel_mm=0.1, threshold=0.5).kind == "voxels"
    with pytest.raises(FileError, match="voxel-mm"):
        read_design(tmp_path / "v.npy")


@pytest.mark.parametrize("save, name", [(save_stl, "box.stl"), (save_obj, "box.obj")])
def test_mesh_there_and_back(tmp_path, save, name):
    d = Design("box", box_mesh(), np.diag([1.0, 2.0, 3.0]))
    save(d, tmp_path / name)
    first = read_design(tmp_path / name)
    save(first, tmp_path / ("again-" + name))
    second = read_mesh(tmp_path / ("again-" + name))
    assert exact_fingerprint(first) == exact_fingerprint(second)
    assert isinstance(first.shape, Mesh) and len(first.shape.vertices_mm) == 8 and len(first.shape.triangles) == 12
    assert np.allclose(first.cell_mm, d.cell_mm)


def test_text_stl_and_reversed_triangles(tmp_path):
    m = box_mesh()
    lines = ["solid box"]
    for t in m.triangles[:, ::-1]:  # all triangles point inwards
        lines += ["facet normal 0 0 0", "outer loop"]
        lines += ["vertex " + " ".join(map(str, m.vertices_mm[i])) for i in t] + ["endloop", "endfacet"]
    (tmp_path / "box.stl").write_text("\n".join([*lines, "endsolid"]))
    d = read_mesh(tmp_path / "box.stl", cell_mm=(2, 2, 3))
    assert isinstance(d.shape, Mesh)
    a, b, c = (d.shape.vertices_mm[d.shape.triangles[:, k]] for k in range(3))
    assert np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6 == pytest.approx(6.0)
    with pytest.raises(DesignError):
        read_mesh(tmp_path / "box.stl", cell_mm=(0.5, 2, 3))


def test_equation_file(tmp_path):
    (tmp_path / "e.txt").write_text("cos(x)+cos(y)+cos(z)\n\n1.25*cos(x)*sin(y) + 0.5*cos(2*z)\n")
    d = read_design(tmp_path / "e.txt", line=1, density=0.1)
    assert d.kind == "surface" and "1.25" in d.shape.equation
    with pytest.raises(FileError):
        read_design(tmp_path / "e.txt", line=2, density=0.1)


# ---- dangerous and broken files -----------------------------------------


class Trap:
    """Opening a pickle of this object would create a file."""

    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return (open, (str(self.path), "w"))


@pytest.mark.parametrize("ending", [".pkl", ".pickle", ".pt", ".pth", ".joblib"])
def test_pickles_are_never_opened(tmp_path, ending):
    mark = tmp_path / "mark"
    bad = tmp_path / ("bad" + ending)
    bad.write_bytes(pickle.dumps(Trap(mark)))
    with pytest.raises(FileError, match="run code"):
        read_design(bad)
    assert not mark.exists()


def test_python_objects_inside_numpy_files_are_never_opened(tmp_path):
    mark = tmp_path / "mark"
    np.savez(tmp_path / "bad.npz", solid=np.array([Trap(mark)], dtype=object))
    with pytest.raises(FileError, match="Python objects"):
        read_voxels(tmp_path / "bad.npz", voxel_mm=1)
    np.savez(tmp_path / "half.npz", lengths=np.ones(3), edge_index=np.array(None))
    with pytest.raises(FileError):
        read_strut_npz(tmp_path / "half.npz", density=0.1)
    assert not mark.exists()


def test_a_tiny_zip_cannot_fill_the_memory(tmp_path):
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, {"descr": "|u1", "fortran_order": False, "shape": (10**10,)})
    with zipfile.ZipFile(tmp_path / "bomb.npz", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("solid.npy", header.getvalue() + bytes(1000))
    with pytest.raises(FileError):
        read_voxels(tmp_path / "bomb.npz", voxel_mm=1)
    with zipfile.ZipFile(tmp_path / "many.npz", "w") as z:
        for i in range(100):
            z.writestr(f"{i}.npy", b"")
    with pytest.raises(FileError, match="parts"):
        read_voxels(tmp_path / "many.npz", voxel_mm=1)


LATTICE = b"""{"schema": "metareferee/design/1", "name": "a", "kind": "struts", "nodes_fraction": [[0, 0, 0]],
 "cell_mm": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "struts": [{"from": 0, "to": 0, "shift": [1, 0, 0], "radius_mm": 0.1},
 {"from": 0, "to": 0, "shift": %s, "radius_mm": %s}]}"""


def test_the_lattice_that_is_damaged_below_is_valid(tmp_path):
    (tmp_path / "a.json").write_bytes(LATTICE % (b"[0, 0, 1]", b"0.1"))
    assert len(read_design(tmp_path / "a.json").shape.start) == 2


@pytest.mark.parametrize(
    "name, content",
    [
        ("a.json", b"[1, 2]"),
        ("a.json", b"{"),
        ("a.json", b"\xff\xfe"),
        ("a.json", b"[" * 100_000),
        ("a.json", LATTICE % (b"[0, 0, 99999999999999999999]", b"1.0")),
        ("a.json", LATTICE % (b"[0, 1]", b"1.0")),
        ("a.json", LATTICE % (b"[0, 0, 1]", b"1" + b"0" * 400)),
        ("a.npz", b"PK"),
        ("a.npy", b"\x93NUMPY"),
        ("a.npy", b"\x93NUMPY\x01\x00\x14\x00{'descr\x00': '<f8L', \n"),
        ("a.csv", b"1,0,1\n"),
        ("a.csv", b"1,x,0,1\n"),
        ("a.csv", b""),
        ("a.csv", b"1,nan,0,1\n"),
        ("a.stl", b"solid\nvertex 1 2\n"),
        ("a.stl", b""),
        ("a.obj", b"f 1 2 3\n"),
        ("a.obj", b"v 0 0 0\nf 1 1 1\n"),
        ("a.obj", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2\n"),
        ("a.obj", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 4\n"),
        ("a.txt", b"__import__('os')"),
        ("a.txt", b""),
        ("a.xyz", b""),
    ],
)
def test_broken_files_give_a_clear_error(tmp_path, name, content):
    (tmp_path / name).write_bytes(content)
    with pytest.raises(RefereeError) as caught:
        read_design(tmp_path / name, **({"density": 0.1} if name == "a.txt" else {}))
    assert caught.value.problem


def test_a_short_attack_with_damaged_files(tmp_path):
    """The long attack with a million files per reader is described in project/RUNS."""
    sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "tools"))
    try:
        from fuzz_readers import attack, examples
    finally:
        sys.path.pop(0)
    for name in examples(tmp_path):
        assert attack(name, 150, 7, tmp_path, print) == []


def test_missing_files_and_wrong_options(tmp_path):
    with pytest.raises(FileError, match="cannot be opened"):
        read_design(tmp_path / "nothing.json")
    (tmp_path / "a.csv").write_text("1,0,1,1")
    with pytest.raises(FileError, match="option"):
        read_design(tmp_path / "a.csv", density=0.1)


@pytest.mark.parametrize("shape", [(6,), (2, 2), (2, 3, 1), (3,)])
def test_joints_need_three_coordinates(tmp_path, shape):
    edges, box = np.array([[0, 1], [1, 0]]), {"lengths": np.ones(3), "angles": np.full(3, 90.0)}
    for name in ("cart_coords", "frac_coords"):
        np.savez(tmp_path / "a.npz", edge_index=edges, **box, **{name: np.random.default_rng(0).random(shape)})
        with pytest.raises(FileError, match="nodes x 3"):
            read_strut_npz(tmp_path / "a.npz", density=0.1)


def test_strut_file_needs_exactly_one_thickness(tmp_path):
    save_strut_npz(textbook("octet", density=0.1), tmp_path / "a.npz")
    with pytest.raises(FileError, match="exactly one"):
        read_strut_npz(tmp_path / "a.npz")
    with pytest.raises(FileError, match="exactly one"):
        read_strut_npz(tmp_path / "a.npz", density=0.1, radius_mm=1)
    assert read_strut_npz(tmp_path / "a.npz", radius_mm=0.3, unit_mm=2).cell_mm[0, 0] == pytest.approx(20)


def test_cube_helper():
    assert np.allclose(cube(2), 2 * np.eye(3))


def test_a_surface_with_a_given_wall():
    d = surface_design("gyroid", wall_mm=0.7, cell_mm=6.0)
    assert d.shape.wall_mm == 0.7 and d.cell_mm[0, 0] == 6.0
    for wrong in ({}, {"wall_mm": 0.7, "density": 0.1}):
        with pytest.raises(RefereeError, match="Exactly one"):
            surface_design("gyroid", **wrong)


def test_only_square_pictures_fit_into_a_pixel_table(tmp_path):
    flat = Design("flat", Grid(np.ones((4, 6), bool)), np.diag([4.0, 6.0]))
    with pytest.raises(RefereeError, match="square"):
        save_pixel_table([flat], tmp_path / "a.csv")


def test_a_saved_mesh_states_the_right_directions_of_its_faces(tmp_path):
    save_stl(Design("box", box_mesh(), cube(3)), tmp_path / "box.stl")
    data = np.frombuffer((tmp_path / "box.stl").read_bytes()[84:], np.dtype([("n", "<f4", 12), ("k", "<u2")]))["n"]
    normal, corner = data[:, :3], data[:, 3:].reshape(-1, 3, 3)
    middle = corner.reshape(-1, 3).mean(0)
    assert np.allclose(np.linalg.norm(normal, axis=1), 1, atol=1e-6)
    assert (((corner.mean(1) - middle) * normal).sum(1) > 0).all()  # all of them point out of the box
    assert np.allclose(((corner - corner[:, :1]) * normal[:, None]).sum(-1), 0, atol=1e-6)


def test_a_strut_file_without_angles_has_a_cell_with_right_angles(tmp_path):
    joints, struts = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]), np.array([[0, 0, 0], [1, 2, 3]])
    np.savez(tmp_path / "a.npz", lengths=[1.0, 2.0, 3.0], frac_coords=joints, edge_index=struts)
    assert np.allclose(read_strut_npz(tmp_path / "a.npz", density=0.1).cell_mm, np.diag([1.0, 2.0, 3.0]))


@pytest.mark.parametrize("wrong", [[1, -2, 3], [0, 1, 1], [1, 1, np.nan]])
def test_the_edges_of_a_cell_need_a_length(wrong):
    with pytest.raises(DesignError, match="above zero"):
        cell_from_lengths(np.array(wrong, float), np.full(3, 90.0))


def test_obj_files_may_count_points_from_the_end(tmp_path):
    """-1 is the last point so far. A number that leads before the first point must be refused, and never wrap around."""
    points = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n"
    (tmp_path / "a.obj").write_bytes(points + b"f 1 3 2\nf 1 2 4\nf 2 3 4\nf 1 4 3\n")
    (tmp_path / "b.obj").write_bytes(points + b"f -4 -2 -3\nf -4 -3 -1\nf -3 -2 -1\nf -4 -1 -2\n")
    a, b = (read_design(tmp_path / name).shape for name in ("a.obj", "b.obj"))
    assert np.array_equal(a.vertices_mm[a.triangles], b.vertices_mm[b.triangles])
    (tmp_path / "c.obj").write_bytes(points + b"f 1 3 2\nf 1 2 4\nf 2 3 4\nf 1 4 -6\n")
    with pytest.raises(FileError, match="does not exist"):
        read_design(tmp_path / "c.obj")


def test_a_tiny_part_keeps_its_directions(tmp_path):
    """A box with a volume of 0.006 cubic millimetres. Its triangles already point outwards and must stay so."""
    m = box_mesh()
    small = Mesh(m.vertices_mm * 0.1, m.triangles)
    save_stl(Design("tiny", small, cube(0.4)), tmp_path / "tiny.stl")
    d = read_mesh(tmp_path / "tiny.stl", cell_mm=(0.4, 0.4, 0.4))
    a, b, c = (d.shape.vertices_mm[d.shape.triangles[:, k]] for k in range(3))
    assert np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6 == pytest.approx(0.006)
