"""Validity and printability checks on designs with known answers."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from conftest import body_centred_rows
from scipy import ndimage
from scipy.sparse.csgraph import connected_components
from test_readers import box_mesh

from metareferee.checks import Library, check_copy, check_design, check_printability, check_validity
from metareferee.checks.printability import narrowest_neck, overhang, thinnest
from metareferee.core.cards_in import Printer
from metareferee.core.design import Design, Grid, Mesh, cube, struts_from_list
from metareferee.errors import UnsupportedError
from metareferee.geometry.grids import euler_number, touching_pieces
from metareferee.geometry.library import NAMES, textbook
from metareferee.geometry.raster import to_grid

ALWAYS = (True, True, True)


@pytest.mark.parametrize("name", NAMES)
def test_textbook_lattices_pass(name):
    report = check_validity(textbook(name, density=0.15))
    assert report.ok, report.reasons


def test_the_sheet_with_round_holes():
    """Sample 1 of the study holes_in_rubber: holes of 8.67 mm at a distance of 9.97 mm."""
    share = 1 - np.pi / 4 * (8.67 / 9.97) ** 2
    for d in (textbook("holes", density=share, cell_mm=9.97), textbook("holes", radius_mm=0.65, cell_mm=9.97)):
        report = check_validity(d)
        assert report.ok and report["density"].value == pytest.approx(share, abs=5e-4)
        assert d.origin["method"] == "textbook"
    for wrong in ({"density": 0.2}, {"density": 1.0}, {"radius_mm": 6.0}):
        with pytest.raises(UnsupportedError):
            textbook("holes", cell_mm=10.0, **wrong)


def lattice(rows, nodes=((0, 0, 0), (0.5, 0.5, 0.5)), radius=0.5, **more):
    return Design("test", struts_from_list(np.array(nodes), rows, radius), cube(10), **more)


def test_the_way_a_lattice_is_written_never_changes_the_verdict():
    """The four lattices of docs/design.md that confuse simpler checks."""
    once = body_centred_rows()
    both = once + [(b, a, tuple(-c for c in k)) for a, b, k in once]
    for rows in (once, both):
        report = check_validity(lattice(rows))
        assert report.ok and all(f.verdict == "pass" for f in report.findings)
    loose = check_validity(
        lattice([*both, (0, 2, (0, 0, 0)), (2, 0, (0, 0, 0))], [[0, 0, 0], [0.5, 0.5, 0.5], [0.2, 0.1, 0.3]])
    )
    assert loose["loose ends"].verdict == "warning" and loose["loose ends"].value == 1
    cubic = check_validity(lattice([(0, 0, (1, 0, 0)), (0, 0, (0, 1, 0)), (0, 0, (0, 0, 1))], [[0, 0, 0]]))
    assert cubic.ok and all(f.verdict == "pass" for f in cubic.findings)


def test_separate_pieces_and_interlocking_networks_fail():
    apart = lattice(
        [
            (0, 0, (1, 0, 0)),
            (0, 0, (0, 1, 0)),
            (0, 0, (0, 0, 1)),
            (1, 1, (1, 0, 0)),
            (1, 1, (0, 1, 0)),
            (1, 1, (0, 0, 1)),
        ]
    )
    assert "2 separate pieces" in check_validity(apart).reasons[0]
    woven = check_validity(lattice([(0, 0, (2, 0, 0)), (0, 0, (0, 2, 0)), (0, 0, (0, 0, 1))], [[0, 0, 0]]))
    assert "4 networks" in woven.reasons[0]


def test_no_load_path():
    rows = [(0, 0, (1, 0, 0)), (0, 0, (0, 1, 0))]
    flat = lattice(rows, [[0, 0, 0]])
    assert check_validity(flat)["carries load"].verdict == "fail"
    turned = Design("t", flat.shape, flat.cell_mm, load_direction=(1, 0, 0))
    report = check_validity(turned)
    assert report.ok and report["load paths"].verdict == "warning"


def test_slanted_bands_tilt_instead_of_carrying():
    """A bar at an angle to the load turns, and the free sides let it. The first version of the check accepted it."""
    solid = np.array([[(i - j) % 24 < 8 for j in range(24)] for i in range(24)])
    report = check_validity(Design("bands", Grid(solid), np.eye(2) * 10))
    assert report["carries load"].verdict == "fail" and "tilts" in report["carries load"].message
    assert "not hang together with all" in report["connected"].message and report["connected"].verdict == "pass"
    both = check_validity(Design("cross", Grid(solid | solid[::-1]), np.eye(2) * 10))
    assert both.ok and all(f.verdict == "pass" for f in both.findings)
    along = Design("along", Grid(solid), np.eye(2) * 10, load_direction=(1.0, 1.0))
    assert check_validity(along).ok and check_validity(along)["load paths"].verdict == "warning"
    # in space, a flat sheet carries only a load that lies in it
    rows = [(0, 0, (1, 0, 0)), (0, 0, (0, 1, 1))]
    for load, verdict in (((1, 0, 0), "pass"), ((0, 1, 1), "pass"), ((1, 1, 1), "pass"), ((0, 0, 1), "fail")):
        assert check_validity(lattice(rows, [[0, 0, 0]], load_direction=load))["carries load"].verdict == verdict


def test_crossing_struts_give_a_warning():
    d = Design(
        "x",
        struts_from_list([[0, 0], [0.5, 0.5]], [(0, 0, (1, 1)), (0, 0, (-1, 1)), (0, 0, (1, 0))], 0.2),
        np.eye(2) * 10,
    )
    assert check_validity(d)["clean shape"].verdict == "warning"


def test_wrong_density_is_reported():
    d = textbook("octet", density=0.1)
    right = Design("a", d.shape, d.cell_mm, stated={"relative_density": 0.1015})
    wrong = Design("b", d.shape, d.cell_mm, stated={"relative_density": 0.12})
    assert check_validity(right)["density"].verdict == "pass"
    assert check_validity(wrong)["density"].verdict == "warning"


def test_open_meshes_fail():
    m = box_mesh((1, 1, 1))
    assert check_validity(Design("closed", m, cube(1))).ok
    hole = Mesh(m.vertices_mm, m.triangles[1:])
    assert not check_validity(Design("open", hole, cube(1))).ok
    flipped = m.triangles.copy()
    flipped[0] = flipped[0][::-1]
    assert not check_validity(Design("flipped", Mesh(m.vertices_mm, flipped), cube(1))).ok


# ---- thickness ----------------------------------------------------------


@pytest.mark.parametrize("wall, n", [(6, 48), (10, 48), (5, 40)])
def test_thickness_of_a_flat_wall(wall, n):
    a = np.zeros((n, n), bool)
    a[:, 7 : 7 + wall] = True
    assert thinnest(a, np.ones(2), (True, True)) == pytest.approx(wall, abs=1.1)
    assert thinnest(~a, np.ones(2), (True, True)) == pytest.approx(n - wall, abs=1.1)


def test_the_thinnest_part_decides():
    """A thick wall with one thin neck: the neck counts, the sharp corners do not."""
    a = np.zeros((60, 60), bool)
    a[:, 10:30] = True
    a[25:35, 10:30] = False
    a[25:35, 17:22] = True
    assert thinnest(a, np.ones(2), (True, True), limit=3) == 3
    assert thinnest(a, np.ones(2), (True, True)) == pytest.approx(5, abs=1.1)


def test_a_short_pinch_between_two_round_holes():
    n, r, gap = 96, 30, 6
    x, y = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5, indexing="ij")
    a = np.ones((n, n), bool)
    for cx in (n / 2 - r - gap / 2, n / 2 + r + gap / 2):
        a &= (np.abs(x - cx) > r) | ((x - cx) ** 2 + (y - n / 2) ** 2 > r * r)
    a[:4] = a[-4:] = True
    assert thinnest(a, np.ones(2), (True, True)) == pytest.approx(gap, abs=1.6)


def two_blocks(neck, length, n=40):
    a = np.zeros((n, n), bool)
    a[5:35, 5:17] = a[5:35, 17 + length : 29 + length] = True
    a[18 : 18 + neck, 17 : 17 + length] = True
    return a


@pytest.mark.parametrize("neck, length", [(3, 1), (4, 2), (5, 3), (2, 8)])
def test_a_short_neck_between_two_blocks(neck, length):
    """A ball touches such a neck from both sides, so the thinnest part does not see it. Shaving finds it."""
    a = two_blocks(neck, length)
    assert length > 3 or thinnest(a, np.ones(2), (True, True)) > 2 * neck
    for b in (a, a.T, a[::-1], np.roll(a, (17, 21), (0, 1))):  # turned, mirrored, and across the border of the cell
        assert narrowest_neck(b, np.ones(2), (True, True)) == pytest.approx(neck, abs=0.51)
    assert narrowest_neck(a, np.ones(2), (False, False)) == pytest.approx(neck, abs=0.51)
    assert narrowest_neck(a, np.full(2, 0.1), (True, True), limit=0.1) == 0.1


@pytest.mark.parametrize("wall", range(2, 9))
def test_a_straight_wall_is_its_own_neck(wall):
    a = np.zeros((48, 48), bool)
    a[:, 7 : 7 + wall] = True
    assert narrowest_neck(a, np.ones(2), (True, True)) == pytest.approx(wall, abs=0.01)
    assert narrowest_neck(a, np.ones(2), (False, False)) == np.inf  # a loose strip holds nothing together


def test_what_holds_nothing_together_is_no_neck():
    a = np.zeros((60, 60), bool)
    a[10:40] = True
    a[40:52, 28:32] = True  # a thin fin on a thick band
    assert narrowest_neck(a, np.ones(2), (True, True)) == pytest.approx(30, abs=0.51)
    a[:] = False
    a[15:35, 15:35] = True  # a loose block
    assert narrowest_neck(a, np.ones(2), (True, True)) == np.inf
    assert narrowest_neck(np.ones((9, 9), bool), np.ones(2), (True, True)) == np.inf


def test_the_thin_side_of_a_ring_and_a_dent_in_a_plate():
    x, y = np.meshgrid(np.arange(60) - 29.5, np.arange(60) - 29.5, indexing="ij")
    ring = (np.hypot(x, y) < 25) & (np.hypot(x - 4, y) > 15)  # 14 pixels thick on one side, and 6 on the other
    assert narrowest_neck(ring, np.ones(2), (True, True)) == pytest.approx(6, abs=1.1)
    plate = np.zeros((24, 24, 20), bool)
    plate[..., 4:14] = True
    plate[10:13, 10:13, 7:14] = False  # a dent that leaves three cubes
    assert narrowest_neck(plate, np.ones(3), (True, True, True)) == pytest.approx(3, abs=0.51)


def test_pieces_that_touch_and_the_euler_number():
    rng = np.random.default_rng(0)
    for shape, share in (((7, 9), 0.35), ((8, 8), 0.5), ((5, 6, 7), 0.15)):
        for _ in range(20):
            a, d = rng.random(shape) < share, len(shape)
            label, count = touching_pieces(a, (True,) * d)
            # by hand: any two filled cubes that are at most one step apart belong together
            places = np.argwhere(a)
            gap = np.abs(places[:, None] - places[None])
            close = (np.minimum(gap, np.array(shape) - gap) <= 1).all(-1)
            found, part = connected_components(close, directed=False)
            assert count == found and len(set(zip(part, label[a]))) == found and (label[~a] == -1).all()
    ball, wrap, alone = np.zeros((12, 12, 12), bool), (True,) * 3, (False,) * 3
    ball[3:8, 3:8, 3:8] = True
    ring, hollow, beam = ball.copy(), ball.copy(), np.zeros_like(ball)
    ring[4:7, 4:7] = hollow[4:7, 4:7, 4:7] = False
    beam[3:5, 3:5] = True
    assert [euler_number(a, wrap) for a in (ball, ring, hollow, beam)] == [1, 0, 2, 0]
    assert [euler_number(a, alone) for a in (ball, ring, hollow, beam)] == [1, 0, 2, 1]


def test_a_thin_fin_counts():
    a = np.zeros((60, 60), bool)
    a[10:40] = True
    a[40:52, 28:32] = True
    assert thinnest(a, np.ones(2), (True, True)) == pytest.approx(4, abs=1.1)


def test_a_square_block_is_as_thick_as_its_side():
    a = np.zeros((50, 50), bool)
    a[15:35, 15:35] = True
    assert thinnest(a, np.ones(2), (True, True)) == pytest.approx(20, abs=1.5)


@pytest.mark.parametrize("name, radius", [("simple-cubic", 0.8), ("octet", 0.5)])
def test_thickness_of_round_struts_on_a_grid(name, radius):
    """A strut made of cubes has steps, so it is up to three cubes thinner than the round one."""
    solid, size = to_grid(textbook(name, radius_mm=radius), 64).solid, 10 / 64
    value = thinnest(solid, np.full(3, size), ALWAYS)
    assert 2 * radius - 3 * size <= value <= 2 * radius + 0.5 * size
    assert thinnest(solid, np.full(3, size), ALWAYS, limit=0.5) == 0.5


def test_surface_walls_have_the_stated_thickness():
    d = textbook("gyroid", density=0.25)
    solid, size, wall = to_grid(d, 64).solid, 10 / 64, d.shape.wall_mm
    assert wall - 3 * size <= thinnest(solid, np.full(3, size), ALWAYS) <= wall + 0.5 * size


def test_gaps_between_struts_are_exact():
    """Two struts pass each other with a slit of 0.6 mm. One printer needs 0.4 mm, the other one 0.8 mm."""
    rows = [(0, 0, (0, 0, 1)), (1, 1, (0, 0, 1)), (0, 0, (0, 1, 0)), (0, 0, (1, 0, 0))]
    d = Design("slit", struts_from_list([[0, 0, 0], [0.5, 0.26, 0]], rows, 1.0), cube(10))
    printer = Printer.load("resin-desktop-assumed")
    found = check_printability(d, printer)["smallest gap"]
    assert found.verdict == "pass" and found.value == pytest.approx(0.6, abs=1e-9)
    strict = Printer(**{**printer.__dict__, "smallest_gap_mm": 0.8})
    assert check_printability(d, strict)["smallest gap"].verdict == "fail"
    joined = Design("overlap", struts_from_list([[0, 0, 0], [0.5, 0.15, 0]], rows, 1.0), cube(10))
    found = check_printability(joined, printer)["smallest gap"]
    assert found.verdict == "warning" and found.value == pytest.approx(-0.5, abs=1e-9)


# ---- overhangs and pockets ----------------------------------------------


def test_a_bridge_and_an_island():
    a = np.zeros((40, 40, 40), bool)
    a[5:9] = a[31:35] = True  # two walls
    a[9:31, :, 26:30] = True  # a roof that spans 22 cubes
    share, bridge, islands = overhang(a, 0.5, 2, 45)
    assert islands == 0 and bridge == pytest.approx(22 * 0.5, abs=2) and share > 0
    a[18:22, 18:22, 12:16] = True  # a block that floats
    assert overhang(a, 0.5, 2, 45)[2] == 1
    floor = np.zeros((20, 20, 20), bool)
    floor[:, :, :4] = True
    assert overhang(floor, 1, 2, 45)[2] == 1 and overhang(floor, 1, 2, 45, plate=True)[2] == 0


def test_walls_with_an_allowed_slope_need_no_support():
    n = 48
    x, _, z = np.meshgrid(*[np.arange(n)] * 3, indexing="ij")
    slope = lambda deg: ((x - z * np.tan(np.radians(deg))) % n) < 12  # noqa: E731
    assert overhang(slope(0), 1, 2, 45) == (0, 0, 0)
    assert overhang(slope(30)[:, :, :20], 1, 2, 45)[0] < 0.1
    steep = ((x - z * 2.5) % n) < 12
    assert overhang(steep[:, :, :18], 1, 2, 45)[1] > 0


def test_closed_pockets_are_found():
    a = np.ones((20, 20, 20), bool)
    a[5:15, 5:15, 5:15] = False
    d = Design("hollow", Grid(a), cube(20))
    printer = Printer.load("resin-desktop-assumed")
    report = check_printability(d, printer)
    assert report["open pockets"].verdict == "fail" and report["open pockets"].value == 1
    a[9:11, 9:11, :] = False
    assert check_printability(Design("drained", Grid(a), cube(20)), printer)["open pockets"].verdict == "pass"


def test_the_smallest_printable_cell():
    printer = Printer.load("resin-desktop-assumed")
    d = textbook("octet", radius_mm=0.1, cell_mm=5)
    report = check_printability(d, printer)
    assert report["thinnest strut"].verdict == "fail" and report["smallest gap"].verdict == "pass"
    assert report["smallest cell"].value == pytest.approx(5 * 0.3 / 0.2, rel=1e-6)
    assert "assumed" in report["thinnest strut"].message


def test_a_printer_cannot_make_a_short_neck():
    """Two thick blocks hold together by a neck of 3 of 40 pixels, so 0.75 mm in a cell of 10 mm."""
    a = two_blocks(3, 2)
    a[8:32, 31:] = a[8:32, :5] = True  # both blocks also touch their neighbours, so nothing is loose
    a[35:, 8:14] = a[:5, 8:14] = True
    printer = replace(Printer.load("resin-desktop-assumed"), smallest_wall_mm=1.2)
    report = check_printability(Design("neck", Grid(a), np.eye(2) * 10), printer)
    assert report["thinnest wall"].verdict == "pass" and report["narrowest neck"].verdict == "fail"
    assert report["narrowest neck"].value == pytest.approx(0.75, abs=0.13)
    thick = check_printability(Design("no neck", Grid(two_blocks(20, 2)), np.eye(2) * 10), printer)
    assert "narrowest neck" not in [f.check for f in thick.findings]


def test_a_thick_wall_passes_at_a_coarse_printer():
    """The wall is 3 mm thick and the printer needs 2 mm."""
    solid = np.zeros((20, 20, 20), bool)
    solid[:, :, 4:10] = True
    coarse = replace(Printer.load("resin-desktop-assumed"), smallest_wall_mm=2.0)
    found = check_printability(Design("plate", Grid(solid), cube(10)), coarse)["thinnest wall"]
    assert found.verdict == "pass" and found.value == pytest.approx(3.0, abs=0.51)


def test_copy_check_names_the_nearest_design():
    library = Library.from_designs([textbook(n, density=0.1) for n in ("octet", "kelvin", "gyroid")])
    assert check_copy(textbook("kelvin", density=0.1), library)["copy check"].verdict == "warning"
    other = check_copy(textbook("simple-cubic", density=0.1), library)["copy check"]
    assert other.verdict == "pass" and other.value > 0.3
    assert check_copy(textbook("honeycomb", density=0.1), library)["copy check"].verdict == "not checked"
    assert check_copy(textbook("kelvin", density=0.1), None)["copy check"].verdict == "not checked"


def test_library_there_and_back(tmp_path):
    """Plane cells and cells in space share one file."""
    designs = [textbook(n, density=0.1) for n in ("octet", "honeycomb", "kelvin")]
    Library.from_designs(designs).save(tmp_path / "library.npz")
    again = Library.load(tmp_path / "library.npz")
    assert sorted(names for _, names in again.groups.values()) == [["honeycomb"], ["octet", "kelvin"]]
    for d in designs:
        found = check_copy(d, again)["copy check"]
        assert found.verdict == "warning" and d.name in found.message and found.value < 1e-9


def test_all_checks_together(body_centred):
    report = check_design(body_centred, Printer.load("resin-desktop-assumed"))
    assert report.ok and {f.check for f in report.findings} >= {"connected", "thinnest strut", "overhang", "copy check"}
    assert all(set(f) >= {"check", "verdict", "message"} for f in report.to_list())


def test_faces_that_do_not_match_give_a_warning():
    """On the first face the squares 0 to 15 are solid, on the last face the squares 6 to 20."""
    solid = np.ones((12, 24), bool)
    solid[0], solid[-1] = np.arange(24) < 16, (np.arange(24) >= 6) & (np.arange(24) < 21)
    r = check_design(Design("uneven", Grid(solid), np.diag([1.0, 2.0])))["faces match"]
    assert r.value == pytest.approx(11 / 21) and r.verdict == "warning"
    solid[-1] = np.arange(24) < 18
    assert check_design(Design("even", Grid(solid), np.diag([1.0, 2.0])))["faces match"].verdict == "pass"


# ---- small details of the printing checks -------------------------------


def test_a_wall_that_crosses_the_border_is_measured_whole():
    """A wall of 1.8 mm, with 0.7 mm on one side of the cell border and 1.1 mm on the other one."""
    a = np.zeros((60, 60), bool)
    a[:7] = a[-11:] = True
    for limit in (2.0, float("inf")):
        assert thinnest(a, np.full(2, 0.1), (True, True), limit) == pytest.approx(1.8, abs=0.11)


def test_a_cell_that_does_not_repeat_ends_at_its_border():
    """Two walls of 3 squares at opposite borders. Only a repeating cell joins them to one wall of 6."""
    a = np.zeros((20, 20), bool)
    a[:, :3] = a[:, 17:] = True
    assert thinnest(a, np.ones(2), (True, False)) == thinnest(a.T, np.ones(2), (False, True)) == pytest.approx(3)
    assert thinnest(a, np.ones(2), (True, True)) == pytest.approx(6, abs=1.1)


def test_the_measured_thickness_never_changes_by_accident():
    """Twelve random shapes. The numbers came from this program and are right to about one and a half squares."""
    rng, found = np.random.default_rng(1), []
    for _ in range(12):
        noise = ndimage.gaussian_filter(rng.normal(size=(64, 64)), 4, mode="wrap")
        found.append(thinnest(noise > np.quantile(noise, rng.uniform(0.3, 0.7)), np.ones(2), (True, True)))
    expected = [3, 3.4721, 9.198, 4.6569, 3, 1.8284, 1, 6.2111, 6.2111, 3.4721, 6.2111, 3]
    assert np.allclose(found, expected, atol=1e-3)


def test_an_arm_that_hangs_over_is_counted_exactly():
    """An arm of 10 cubes on top of a wall. The first 3 cubes are close enough to the wall below.

    The other 7 cubes hang free in the two lowest layers of the arm. The second wall does not carry anything.
    """
    a = np.zeros((8, 30, 12), bool)
    a[:, :4, :8] = a[:, :14, 8:11] = a[:, 20:24, :8] = True
    share, bridge, islands = overhang(a, 1.0, 2, 45, plate=True)
    assert share == pytest.approx(2 * 7 * 8 / a.sum()) and bridge == 20 and islands == 0
    floating = np.zeros((12, 12, 20), bool)
    floating[3:9, 3:9, 8:13] = True
    assert overhang(floating, 1.0, 2, 45, plate=True) == (pytest.approx(2 / 5), 0, 1)


def test_the_thinnest_strut_decides_and_a_printable_design_keeps_its_size():
    rows, resin = [(0, 0, (1, 0, 0)), (0, 0, (0, 1, 0)), (0, 0, (0, 0, 1))], Printer.load("resin-desktop-assumed")
    d = Design("uneven", struts_from_list([[0, 0, 0]], rows, [0.6, 0.6, 0.25]), cube(10))
    report = check_printability(d, resin)
    assert report["thinnest strut"].value == 0.5 and report["thinnest strut"].verdict == "pass"
    assert report["smallest cell"].verdict == "pass" and report["smallest cell"].value == 10


def test_a_block_without_holes_has_no_thin_walls_and_no_gaps():
    block = Design("block", Grid(np.ones((8, 8, 8), bool)), cube(8))
    report = check_printability(block, Printer.load("resin-desktop-assumed"))
    assert report["thinnest wall"].verdict == "pass" and "no holes" in report["thinnest wall"].message
    assert "smallest gap" not in [f.check for f in report.findings]


def test_faces_that_do_not_fit_together_are_explained():
    a = np.zeros((10, 10), bool)
    a[:, 2:4] = True
    fits = check_validity(Design("fits", Grid(a), np.eye(2)))["faces match"]
    a[5:, 2:4], a[5:, 6:8] = False, True  # the wall steps aside inside the cell and does not come back
    a[4:6, 2:8] = True
    broken = check_validity(Design("broken", Grid(a), np.eye(2)))["faces match"]
    assert fits.verdict == "pass" and "do not fit" not in fits.message
    assert broken.verdict == "warning" and "do not fit together" in broken.message
    # a grid whose walls lie at one edge of the picture fits, although its wall ends exactly at the border
    grid = np.zeros((24, 24), bool)
    grid[:4] = grid[:, :4] = True
    edge = check_validity(Design("walls at one edge", Grid(grid), np.eye(2)))["faces match"]
    assert edge.verdict == "pass" and edge.value == pytest.approx(20 / 24)
    grid[12:, :4], grid[12:, 12:16] = False, True  # the upright wall steps aside at the crossing below
    grid[8:12] = True
    aside = check_validity(Design("steps aside", Grid(grid[4:]), np.eye(2)))["faces match"]
    assert aside.verdict == "warning"


def test_the_report_names_the_longest_bridge():
    """Two walls and a roof that spans 22 cubes of half a millimetre."""
    a = np.zeros((40, 40, 40), bool)
    a[5:9] = a[31:35] = True
    a[9:31, :, 26:30] = True
    printer = replace(Printer.load("resin-desktop-assumed"), build_direction=(0.0, 0.0, 1.0))
    for longest, verdict in ((8.0, "warning"), (14.0, "pass")):
        found = check_printability(Design("roof", Grid(a), cube(20)), replace(printer, longest_bridge_mm=longest))
        assert found["overhang"].verdict == verdict and "bridge" in found["overhang"].message
        assert found["overhang"].value == pytest.approx(11, abs=1)
    a[5:9, :, 25] = False  # a slit of one cube below the roof does not make the bridge longer
    assert overhang(a, 0.5, 2, 45)[1] == pytest.approx(11, abs=1)
    tilted = replace(printer, build_direction=(0.0, 0.1, 1.0))
    assert check_printability(Design("roof", Grid(a), cube(20)), tilted)["overhang"].verdict == "not checked"
    flat = Design("roof", Grid(a), np.diag([20.0, 20.0, 30.0]))
    assert check_printability(flat, printer)["overhang"].verdict == "not checked"


def test_two_networks_that_pass_through_each_other_fail():
    woven = check_validity(lattice([(0, 0, (2, 0, 0)), (0, 0, (0, 1, 0)), (0, 0, (0, 0, 1))], [[0, 0, 0]]))
    assert woven["connected"].verdict == "fail" and "2 networks" in woven["connected"].message


def test_long_cells_are_searched_far_enough():
    """The same pattern, written as one short cell and as a cell of three copies, has the same thinnest part.

    An earlier version looked only as far beyond the border as the cell is wide. In 3 of 300 long cells, its thickness
    was wrong by up to a quarter.
    """
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = (int(rng.integers(6, 14)), int(rng.integers(20, 60)))
        a = ndimage.gaussian_filter(rng.normal(size=n), rng.uniform(1, 4), mode="wrap")
        a = a > np.quantile(a, rng.uniform(0.2, 0.8))
        once, thrice = (thinnest(np.tile(a, (k, 1)), np.full(2, 0.1), (True, True)) for k in (1, 5))
        assert once == pytest.approx(thrice, abs=1e-9)


def test_only_a_clearly_thicker_part_is_called_at_least():
    """Grids measure a little too small. The text says so when the true value is far above the limit anyway."""
    a = np.zeros((40, 40, 40), bool)
    a[10:20] = True
    printer = replace(Printer.load("resin-desktop-assumed"), smallest_wall_mm=0.8)
    for cell_mm, words in ((20.0, True), (6.0, False)):  # walls of 5 mm and 1.5 mm
        found = check_printability(Design("wall", Grid(a), cube(cell_mm)), printer)["thinnest wall"]
        assert found.verdict == "pass" and ("at least" in found.message) == words
