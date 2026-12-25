"""The version in C must do the same as the version in Warp, step by step."""

import ctypes
import platform
import subprocess
import sys

import numpy as np
import pytest

from metareferee.core.cards_in import Material
from metareferee.engines.native import compiler, fast
from metareferee.engines.native.crush import Crush, CrushSettings, _law, crush
from metareferee.errors import UnsupportedError
from metareferee.geometry.library import random_cell
from metareferee.geometry.quads import pixel_mesh

lib = fast.library()
pytestmark = pytest.mark.skipif(lib is None, reason="there is no C compiler here")
PLASTIC, RUBBER = Material.load("house-plastic-1"), Material.load("house-rubber-1")

NODES = (
    "x_old",
    "x_new",
    "v",
    "f",
    "stiffness",
    "inertia",
    "mass",
    "stress",
    "plastic",
    "resistance",
    "slip",
    "plate_slip",
)
CLOCK = ("time", "size_old", "size_new", "side_speed", "side_lost", "drop", "last_out", "work", "mean_out", "mean_width",
         "mean_strain", "mean_top", "mean_bottom", "steps")  # fmt: skip
SUMS = ("out", "stored", "guard", "viscous", "motion", "damped", "contact", "rubbed", "top", "bottom", "gap")


def slotted(n: int, plates: bool):
    """A plate with narrow slots of one element, whose walls almost touch each other."""
    solid = np.ones((n, n), bool)
    solid[2 : n - 4 : 6, 3 : n - 3] = False
    solid[n - 3 : n - 1, 4:7] = False
    solid[9:14, [0, -1]] = False  # shallow notches, whose floor nearly touches the plates
    return pixel_mesh(solid, np.full(2, n / 10), plates=plates)


def smallest_corner(c, x):
    """Area of the most distorted corner of all elements, divided by its area at the start."""
    p = x[c.quads] + c.shift * c.size0[0]
    a, b = np.roll(p, -1, 1) - p, np.roll(p, 1, 1) - p
    return ((a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]) / c.corner0).min()


def disturbed(mesh, material, seed, *, law=None, side="free"):
    """A cell in a wild state: moving, distorted, stressed and touching itself."""
    r, n = np.random.default_rng(seed), len(mesh.nodes)
    settings = CrushSettings(friction=0.4, plate_friction=0.3, contact_distance=1.6, side=side, fast=False)
    c = Crush([mesh], material, settings, law=law, slow=[(0.02, 1e-4)])
    loose = (c.held == 0)[:, None]

    def put(name, a):
        c.w[name].assign(a)

    x = c.x0 + 0.012 * r.uniform(-1, 1, (n, 2)) * loose
    used: set[int] = set()
    for e in r.permutation(len(c.quads)):  # in a few elements, one corner is almost flat, so the guard acts there
        corner, k = c.quads[e], len(used) // 4 % 4
        if len(used) < 32 and not used & set(corner) and (c.held[corner] == 0).all() and not c.shift[e].any():
            used |= set(corner)
            x[corner] = c.x0[corner]
            x[corner[k]] += 0.43 * (c.x0[corner[(k + 2) % 4]] - c.x0[corner[k]])
    assert 0.05 < smallest_corner(c, x) < 0.15
    put("x_new", x)
    put("x_old", x - 0.001 * r.normal(size=(n, 2)) * loose)
    put("v", 0.5 * r.normal(size=(n, 2)) * loose)
    put("f", 30 * r.normal(size=(n, 2)))
    put("stiffness", np.abs(3000 * r.normal(size=n)))
    put("inertia", np.abs(0.02 * r.normal(size=n)))
    put("resistance", r.normal(size=len(c.quads)))
    if not c.rubber:
        put("stress", 25 * r.normal(size=(len(c.quads), 4, 4)))
        put("plastic", np.abs(0.06 * r.normal(size=(len(c.quads), 4))))
    size = c.clock.size_new.numpy()
    c.clock.size_old.assign(size * (1 + 1e-4))
    c.clock.time.fill_(0.3 * float(c.clock.duration.numpy()[0]))
    c._search(c.w["x_new"].numpy(), size)
    near, count = c.w["near"].numpy(), np.maximum(c.w["count"].numpy(), 1)
    earlier = near[np.arange(len(near))[:, None], r.integers(0, count[:, None], (len(near), 4))]  # friction from before
    put("partner", np.where(r.uniform(size=earlier.shape) < 0.3, -1, earlier).astype(np.int32))
    put("slip", 2e-4 * r.normal(size=earlier.shape))
    put("plate_slip", 2e-4 * r.normal(size=len(near)))
    return c


def state(c):
    out = {n: c.w[n].numpy().copy() for n in NODES} | {n: getattr(c.clock, n).numpy().copy() for n in CLOCK}
    return out | {n: getattr(c.sums, n).numpy().copy() for n in SUMS} | {"partner": c.w["partner"].numpy().copy()}


SMALL_LOG = _law(RUBBER, CrushSettings())
SMALL_LOG.log_term = 3.0


def compare(program, material, law, plates):
    """Four steps with the version in Warp, and with the one in C with one thread and with two threads."""
    mesh, met = slotted(48, plates), {"guard": False, "contact": False, "friction": False}
    a, b, d = (disturbed(mesh, material, 4, law=law) for _ in range(3))
    one, two = fast.FastCell(b, program, 1), fast.FastCell(d, program, 2)
    assert one.blocks > 128 and len(a.edge_nodes) > 256 and len(mesh.nodes) > 2048  # several pieces for the threads
    a.w["shortest"].fill_(np.inf)
    a.measure.launch()
    shortest = float(a.w["shortest"].numpy()[0])
    assert one.measure() == pytest.approx(shortest, rel=1e-13) and two.measure() == one.measure()
    limit = 1.3 * shortest
    a.w["limit"].fill_(limit)
    a.w["added"].zero_()
    for part in a.weigh:
        part.launch()
    assert one.weigh(limit) == pytest.approx(float(a.w["added"].numpy()[0]), rel=1e-12) and two.weigh(limit) > 0
    dt = 0.05 * shortest / a.sound
    a.clock.dt.fill_(dt)
    for _ in range(4):
        for name in ("steps", "mean_out", "mean_width", "mean_strain", "mean_top", "mean_bottom"):
            getattr(a.clock, name).zero_()
        for part in a.step:
            part.launch()
        for c in (one, two):
            c.go(dt, 1)
            c.store()
        want, got, also = state(a), state(b), state(d)
        for name, values in want.items():
            assert np.isfinite(values).all(), name
            assert got[name] == pytest.approx(values, rel=1e-8, abs=1e-9 * np.abs(values).max() + 1e-300), name
            assert np.array_equal(got[name], also[name]), f"{name} depends on the number of threads"
        met["guard"] |= want["guard"][0] > 0
        met["contact"] |= (want["partner"] >= 0).sum() > 20
        met["friction"] |= want["rubbed"][0] > 0
        assert not a.sums.broken.numpy()[0] and not b.sums.broken.numpy()[0]
    assert all(met.values()), met


@pytest.mark.parametrize("plates", [False, True])
@pytest.mark.parametrize("material, law", [(PLASTIC, None), (RUBBER, None), (RUBBER, SMALL_LOG)])
def test_both_versions_take_the_same_steps(material, law, plates):
    compare(lib, material, law, plates)


@pytest.mark.parametrize("arch, width", [("x86-64-v2", 2), ("x86-64-v3", 4)])
def test_older_processors_do_the_same(tmp_path, arch, width):
    """They work on two or four numbers at once. The compiler must also have nothing to complain about."""
    if sys.platform != "linux" or platform.machine() != "x86_64":
        pytest.skip("only for ordinary Linux computers")
    command = ["cc", *(f for f in fast.ALWAYS if f != "-w"), "-Wall", f"-march={arch}", "-fopenmp", "-Wno-psabi"]
    command += [
        "-Wno-maybe-uninitialized",
        "-Wno-unknown-pragmas",
        "-o",
        str(tmp_path / "fast.so"),
        str(fast.SOURCE),
        "-lm",
    ]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0 and not done.stderr, done.stderr[:2000]
    program = fast.load(tmp_path / "fast.so")
    assert program.cell_width() == width
    for material in (PLASTIC, RUBBER):
        compare(program, material, None, plates=material is RUBBER)


def test_both_versions_give_the_same_curve():
    """A cell that yields, folds and touches itself. Tiny differences in rounding may grow, but only a little."""
    mesh = pixel_mesh(random_cell(3, 12).shape.solid, np.ones(2))
    for material in (PLASTIC, RUBBER):
        s = CrushSettings(strain=0.35, speed=5e-3)
        a, b = (crush(mesh, material, s, fast=f) for f in (False, True))
        assert a.program == "Warp on cpu" and b.program.startswith("C, ")
        assert a.outcome == b.outcome == "completed" and a.steps == b.steps
        assert a.history["contact"].max() > 0
        for name in ("strain", "stress_MPa", "side_strain", "stored", "contact"):
            assert np.abs(b.history[name] - a.history[name]).max() < 3e-3 * np.abs(a.history[name]).max(), name
        assert np.abs(a.nodes - b.nodes).max() < 1e-3 and np.abs(a.plastic - b.plastic).max() < 1e-2


def test_an_element_that_turns_inside_out_stops_both_versions():
    mesh, ends = pixel_mesh(np.ones((4, 4), bool), np.ones(2)), []
    for version in (False, True):
        c = Crush([mesh], PLASTIC, CrushSettings(strain=0.02, contact=False, fast=version))
        x = c.x0.copy()
        x[np.linalg.norm(x - 0.5, axis=1).argmin()] += 0.4
        c.w["x_new"].assign(x)
        c.w["x_old"].assign(x)
        r = c.run()[0]
        ends.append((r.outcome, r.reason, r.steps))
    assert ends[0] == ends[1] and "inside out" in ends[0][1]


def test_the_loading_curve_is_the_same():
    from metareferee.engines.native import kernels as K

    c = disturbed(slotted(20, False), PLASTIC, 1)
    cell = fast.FastCell(c, lib, 1)
    wp = pytest.importorskip("warp")

    @wp.kernel
    def ask(clock: K.Clock, t: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
        i = wp.tid()
        out[i] = K.loading_curve(clock, 0, t[i])

    t = np.linspace(0, 1.05, 200) * cell.cell.duration
    out = wp.zeros(len(t), dtype=wp.float64)
    wp.launch(ask, dim=len(t), inputs=[c.clock, wp.array(t, dtype=wp.float64), out])
    mine = [lib.cell_loading(ctypes.byref(cell.cell), v) for v in t]
    assert mine == pytest.approx(out.numpy(), rel=1e-12, abs=1e-15) and max(mine) > 0.5
    # a way back from 40% to 10% strain
    cell.leg(0.4, 0.1, 5.0, 2.0)
    for array, value in zip(
        (c.clock.leg_from, c.clock.leg_to, c.clock.leg_start, c.clock.leg_time), (0.4, 0.1, 5.0, 2.0)
    ):
        array.fill_(value)
    t = np.linspace(4.5, 7.5, 61)
    wp.launch(ask, dim=len(t), inputs=[c.clock, wp.array(t, dtype=wp.float64), out])
    mine = [lib.cell_loading(ctypes.byref(cell.cell), v) for v in t]
    assert mine == pytest.approx(out.numpy()[:61], rel=1e-12)
    assert (mine[0], mine[30], mine[-1]) == pytest.approx((0.4, 0.25, 0.1))


def test_without_a_compiler_the_other_version_does_the_work(monkeypatch):
    for setting in ({"METAREFEREE_FAST": "0"}, {"PATH": "", "CC": ""}):
        fast.library.cache_clear()
        with monkeypatch.context() as m:
            for name, value in setting.items():
                m.setenv(name, value)
            assert fast.library() is None
            r = crush(pixel_mesh(np.ones((2, 2), bool), np.ones(2)), PLASTIC, strain=0.01, speed=1e-2)
            assert r.program == "Warp on cpu" and r.outcome == "completed"
    fast.library.cache_clear()
    assert fast.library() is not None


def test_a_broken_compiler_is_no_problem(monkeypatch, tmp_path):
    bad = tmp_path / "badcc"
    bad.write_text("#!/bin/sh\nexit 1\n")
    bad.chmod(0o755)
    monkeypatch.setenv("CC", str(bad))
    monkeypatch.setenv("METAREFEREE_CACHE", str(tmp_path / "new"))
    fast.library.cache_clear()
    try:
        assert fast.library() is not None  # the next compiler in the list does it
        assert [p.name[:5] for p in (tmp_path / "new").iterdir()] == ["fast-"]
    finally:
        fast.library.cache_clear()


def test_a_cache_that_others_can_write_is_not_used(monkeypatch, tmp_path):
    """Somebody else could leave a harmful program there. A private folder is used instead."""
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o777)
    monkeypatch.setenv("METAREFEREE_CACHE", str(shared))
    chosen = compiler._folder()
    assert chosen != shared and compiler._private(chosen) and list(shared.iterdir()) == []
    shared.chmod(0o700)
    assert compiler._folder() == shared


def test_the_number_of_threads(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    assert [fast.threads_for(n) for n in (100, 4100, 6000, 100000)] == [1, 2, 3, 3]
    monkeypatch.delenv("OMP_NUM_THREADS")
    assert 1 <= fast.threads_for(10**6) <= 4096


# ---- elements with a single point, which only replicas of published tests use ----


def test_elements_with_one_point_agree_with_the_normal_ones_in_a_full_block():
    block = pixel_mesh(np.ones((3, 3), bool), np.ones(2))
    one, four = (crush(block, PLASTIC, strain=0.15, speed=2e-3, contact=False, reduced=r) for r in (True, False))
    at = np.linspace(0.005, 0.15, 30)
    a, b = (np.interp(at, r.history["strain"], r.history["stress_MPa"]) for r in (one, four))
    assert a == pytest.approx(b, rel=2e-4)
    assert one.health["energy_account_error"] < 1e-6


def test_elements_with_one_point_bend_walls_like_the_normal_ones():
    solid = np.ones((24, 24), bool)
    solid[4:20, 4:20] = False
    frame = pixel_mesh(solid, np.ones(2))
    one, four = (crush(frame, PLASTIC, strain=0.1, speed=2e-3, reduced=r) for r in (True, False))
    at = np.linspace(0.01, 0.1, 10)
    a, b = (np.interp(at, r.history["strain"], r.history["stress_MPa"]) for r in (one, four))
    assert a == pytest.approx(b, rel=0.05)
    assert one.health["energy_account_error"] < 2e-3


def test_the_solid_resists_fast_stretching():
    """The extra stress is the stiffness times the speed of the squeezing, and it follows with a short delay."""
    block, share = pixel_mesh(np.ones((8, 8), bool), np.ones(2)), 0.004
    rules = dict(strain=0.01, speed=5e-5, contact=False, reduced=True, side="fixed")
    plain, damped = crush(block, PLASTIC, **rules), crush(block, PLASTIC, **rules, material_damping=share)
    time = np.linspace(0, 1, 4001)
    speed = 30 * time**2 * (1 - time) ** 2 * 0.01  # strain per length of the test
    late = np.zeros_like(speed)
    for k in range(1, len(time)):
        late[k] = late[k - 1] + (time[1] / (3 * share)) * (speed[k] - late[k - 1])
    strain = 0.01 * time**3 * (10 - 15 * time + 6 * time**2)
    at = np.linspace(0.002, 0.009, 15)
    extra = np.interp(at, damped.history["strain"], damped.history["stress_MPa"])
    extra -= np.interp(at, plain.history["strain"], plain.history["stress_MPa"])
    expected = share * PLASTIC.side_restrained_MPa * np.interp(at, strain, late)
    assert extra == pytest.approx(expected, rel=0.03)


def test_only_elements_with_one_point_can_resist_fast_stretching(monkeypatch):
    block = pixel_mesh(np.ones((2, 2), bool), np.ones(2))
    with pytest.raises(UnsupportedError, match="single point"):
        crush(block, PLASTIC, material_damping=0.01)
    monkeypatch.setattr(fast, "library", lambda: None)
    with pytest.raises(UnsupportedError, match="C compiler"):
        crush(block, PLASTIC, reduced=True)


# ---- tests with several cycles ----


def test_a_rubber_ring_comes_back_on_the_same_way():
    solid = np.ones((12, 12), bool)
    solid[3:9, 3:9] = False
    r = crush(pixel_mesh(solid, np.ones(2)), RUBBER, strain=0.1, speed=1e-3, cycles=5, steady=0.02)
    assert r.outcome == "completed" and "same as the one before" in r.reason
    h = r.history
    assert h["leg"].max() == 3 and set(np.unique(h["leg"])) == {0, 1, 2, 3}
    up, down = (h["leg"] == 2), (h["leg"] == 3)
    at = np.linspace(0.02, 0.09, 8)
    a = np.interp(at, h["strain"][up], h["stress_MPa"][up])
    b = np.interp(at, h["strain"][down][::-1], h["stress_MPa"][down][::-1])
    assert a == pytest.approx(b, rel=0.03)
    assert h["strain"][-1] < 0.002 and r.health["energy_account_error"] < 1e-2


@pytest.mark.parametrize("version", [True, False])
def test_a_plastic_block_stays_shorter(version):
    """The part of the strain that comes back is the stress divided by the stiffness."""
    if not version:
        pytest.importorskip("warp")
    block = pixel_mesh(np.ones((3, 3), bool), np.ones(2))
    r = crush(block, PLASTIC, strain=0.08, speed=1e-3, contact=False, cycles=2, fast=version)
    h, young = r.history, PLASTIC.youngs_MPa / (1 - PLASTIC.poisson**2)
    assert r.reason == "All cycles are finished." and h["leg"].max() == 3
    top = h["stress_MPa"].max()
    first_back = h["strain"][np.flatnonzero(h["leg"] == 1)[-1]]
    assert 0.08 - first_back == pytest.approx(top / young, rel=0.1)
    again = h["leg"] == 2
    assert h["stress_MPa"][again].max() == pytest.approx(top, rel=0.02)  # it yields again where it stopped before
