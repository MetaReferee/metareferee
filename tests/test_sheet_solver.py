"""The small program for replica R4: rubber sheets that are stretched and sheared at the same time."""

import pathlib
import sys

import numpy as np
import pytest

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Grid
from metareferee.engines.interface import Budget, get_engine

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "validation"))
from sheet_solver import Sheet


def sheet(radius, around=16, across=4):
    """A block of 2 x 2 square cells with edge length 1. Each has a round hole in the middle."""
    n, m = 2 * around, 2 * across
    turn = 2 * np.pi * np.arange(n) / n
    ray = np.column_stack([np.cos(turn), np.sin(turn)])
    edge = 0.5 * ray / np.abs(ray).max(1)[:, None]  # where the ray meets the border of the cell
    out = np.linspace(0, 1, m + 1)[:, None, None]
    cell = (0.5 + radius * ray * (1 - out) + edge * out).reshape(-1, 2)  # ring by ring, from the hole outwards
    at = lambda i, j: i * n + j % n  # noqa: E731
    parts = []
    for i in range(0, m, 2):
        for j in range(0, n, 2):
            a, b, c, d = (i, j), (i + 2, j), (i + 2, j + 2), (i, j + 2)
            for p, q, r in ((a, b, c), (a, c, d)):
                middle = [((u[0] + v[0]) // 2, (u[1] + v[1]) // 2) for u, v in ((p, q), (q, r), (r, p))]
                parts.append([at(*v) for v in (p, q, r, *middle)])
    points = np.concatenate([cell + np.array([x, y]) for x in (0, 1) for y in (0, 1)])
    triangles = np.concatenate([np.array(parts) + k * len(cell) for k in range(4)])
    _, first, same = np.unique(points.round(9), axis=0, return_index=True, return_inverse=True)
    points, triangles = points[first], same.ravel()[triangles]
    place = {(x, y): k for k, (x, y) in enumerate(points.round(9))}
    pairs = [(k, place[2.0, y]) for (x, y), k in place.items() if x == 0]
    pairs += [(k, place[x, 2.0]) for (x, y), k in place.items() if y == 0]
    return Sheet(points, triangles, np.array(pairs), 4.0)


@pytest.fixture(scope="module")
def holes():
    return sheet(0.42)


def test_a_sheet_that_is_nearly_full_obeys_the_law_of_the_rubber(holes):
    """If every part is stretched in the same way, the stress of the sheet is the stress of the rubber."""
    f = np.array([[1.2, 0.3], [-0.1, 0.9]])
    energy, stress, _, _ = holes.look(f, np.zeros((holes.free, 2)))
    a, b, k = holes.law
    j, i, solid = np.linalg.det(f), (f**2).sum() + 1, holes.weight.sum() / 4
    assert solid == pytest.approx(1 - np.pi * 0.42**2, rel=2e-3)
    assert energy == pytest.approx(solid * (a * (i - 3) + b * (i - 3) ** 2 - 2 * a * np.log(j) + k / 2 * (j - 1) ** 2))
    wanted = (2 * a + 4 * b * (i - 3)) * f + (k * (j - 1) * j - 2 * a) * np.linalg.inv(f).T
    assert np.allclose(stress, solid * wanted)
    assert np.allclose(holes.look(np.eye(2), np.zeros((holes.free, 2)))[1], 0, atol=1e-12)


def test_forces_and_stiffness_are_the_slopes_of_the_energy(holes):
    rng = np.random.default_rng(1)
    f, move, way = np.array([[1.05, 0.04], [0.02, 0.97]]), *(1e-3 * rng.normal(size=(2, holes.free, 2)))
    _, _, push, k = holes.look(f, move)
    h = 1e-4
    ahead, back = (holes.look(f, move + s * h * way) for s in (1, -1))
    assert (push @ way.ravel()) == pytest.approx((ahead[0] - back[0]) / (2 * h), rel=1e-6)
    assert np.allclose(k @ way.ravel(), (ahead[2] - back[2]) / (2 * h), rtol=1e-4, atol=1e-7)


def test_the_stress_of_the_sheet_is_the_slope_of_its_energy(holes):
    """This holds only if the sheet is really at rest."""
    f, h = np.array([[1.03, 0.05], [0.0, 0.99]]), 1e-4
    rest = holes.rest(f, np.zeros((holes.free, 2)))
    assert rest.stable
    for i in range(2):
        for j in range(2):
            step = np.zeros((2, 2))
            step[i, j] = h
            up, down = (holes.rest(f + s * step, rest.move).energy for s in (1, -1))
            assert rest.stress[i, j] == pytest.approx((up - down) / (2 * h), rel=1e-5, abs=1e-7)


def test_a_turned_sheet_has_the_same_energy(holes):
    f = np.array([[0.97, 0.02], [0.02, 1.01]])
    c, s = np.cos(0.4), np.sin(0.4)
    turn = np.array([[c, -s], [s, c]])
    one = holes.rest(f, np.zeros((holes.free, 2)))
    other = holes.rest(turn @ f, one.move @ turn.T)
    assert other.energy == pytest.approx(one.energy, rel=1e-9) and np.allclose(other.stress, turn @ one.stress)


def test_the_holes_change_their_pattern(holes):
    """Pressed from above, round holes in a square pattern suddenly become ovals that point up and sideways in turn. The
    sheet is softer afterwards, and it can lean to both sides with the same energy."""
    path = np.array([np.diag([1.0, 1 - e]) for e in (0.01, 0.02, 0.04, 0.06, 0.08)])
    right, left = (holes.follow(path, side=side) for side in (1, -1))
    assert all(r.stable for r in right) and [r.jumped for r in right].count(True) == 1
    stress = [-r.stress[1, 1] for r in right]
    first, last = stress[0] / 0.01, (stress[-1] - stress[-2]) / 0.02
    assert last < 0.5 * first
    assert [r.energy for r in right] == pytest.approx([r.energy for r in left], rel=1e-6)
    assert np.abs(right[-1].move - left[-1].move).max() > 0.05  # but these are two different shapes


def test_the_crushing_engine_finds_the_same_stress(holes):
    """The crushing engine works in another way: it follows the motion, with other elements. Both must agree when a sheet
    is pressed and cannot become wider. With finer meshes, both curves are 1% apart, see validation/README.md."""
    x = (np.arange(120) + 0.5) / 120 - 0.5
    sheet_too = Grid(np.hypot(*np.meshgrid(x, x)) > 0.42)
    design = Design("round holes", sheet_too, np.eye(2) * 10.0, (True, True), (0.0, 1.0))
    changes = {"side": "fixed", "friction": 0.0, "strain": 0.06, "speed": 4e-3, "smallest_element": 0.01,
               "flaw": {"share_of_wall": 0.002, "seed": 1, "buckling_share_of_wall": 0.01}}  # fmt: skip
    rubber, recipe = Material.load("house-rubber-1"), Recipe.load("crush-cell-2d")
    r = get_engine("native-crush").run(design, recipe, rubber, Budget(600), across=2, **changes)
    strain = np.array([0.01, 0.02, 0.03, 0.045, 0.06])
    other = np.interp(strain, np.append(0, r.history["strain"]), np.append(0, r.history["stress_MPa"]))
    own = np.array([-s.stress[1, 1] for s in holes.follow(np.array([np.diag([1.0, 1 - e]) for e in strain]))])
    assert r.outcome == "completed" and np.linalg.norm(own - other) < 0.06 * np.linalg.norm(own)


def test_the_comparison_finds_its_own_curves_again(holes, tmp_path):
    """Made-up data: the curves come from our own program. So the error is zero, also if the sheet leaned to the other
    side, and a wrong curve is noticed."""
    import argparse

    import perforated_sheets as r4

    sheet_in_kpa = Sheet(holes.points, holes.triangles, holes.pairs, holes.area, r4.LAW)
    stretch = np.array([np.diag([1.0, 1 - e]) for e in (0.02, 0.06)])
    shapes = sheet_in_kpa.follow(stretch, side=-1)
    stress = np.array([s.stress for s in shapes])
    for name, factor in (("right", 1.0), ("wrong", 1.2)):
        np.savez(tmp_path / f"{name}.npz", points=holes.points, triangles=holes.triangles, pairs=holes.pairs,
                 area=holes.area, path=np.array([3, 3]), stretch=stretch, stress=factor * stress, last_stretch=stretch[-1:],
                 last_move=shapes[-1].move[holes.group][None], last_stress=stress[-1:])  # fmt: skip
    r4.compare(argparse.Namespace(folder=tmp_path, out=tmp_path / "out.csv"))
    right, wrong = (line.split(",") for line in (tmp_path / "out.csv").read_text().splitlines()[1:])
    assert right[:3] == ["right", "3", "2"] and float(right[3]) < 1e-5 and right[4] == "True" and float(right[5]) < 1e-9
    assert float(wrong[3]) == pytest.approx(0.2 / 1.2, abs=1e-3)
