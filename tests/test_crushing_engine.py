"""Engine B against exact answers, against a second program and against rules that must always hold."""

from __future__ import annotations

import pathlib
import subprocess
import sys

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Grid
from metareferee.engines.interface import Budget
from metareferee.engines.native import kernels
from metareferee.engines.native.crush import Crush, CrushSettings, crush
from metareferee.engines.native.engine import NativeCrush, pace
from metareferee.geometry.families import family_cell
from metareferee.geometry.library import random_cell, textbook
from metareferee.geometry.quads import QuadMesh, pixel_mesh
from metareferee.metrics.curves import curve_error
from metareferee.metrics.energy import energy_figures

PLASTIC, RUBBER = Material.load("house-plastic-1"), Material.load("house-rubber-1")
DATA = pathlib.Path(__file__).parent / "data"


def block(n: int, uneven: float = 0.25, seed: int = 1) -> QuadMesh:
    """A solid block that repeats in all directions, made of irregular elements."""
    m = pixel_mesh(np.ones((n, n), bool), np.ones(2))
    move = uneven / n * np.random.default_rng(seed).uniform(-1, 1, m.nodes.shape)
    return QuadMesh(m.nodes + move, m.quads, m.shift, m.size)


def at(history: dict, name: str, strain: float) -> float:
    return float(np.interp(strain, history["strain"], history[name]))


# ---- exact answers ------------------------------------------------------


def test_rubber_block_with_free_sides():
    """Reference case A3. The limit is wider than in the brief, because the block is squeezed at a finite speed."""
    mu, la = 1 / 2.6, 0.3 / (1.3 * 0.4)
    settings, law = CrushSettings(strain=0.45, contact=False), kernels.Law()
    law.c1, law.log_term, law.average = mu / 2, la, settings.average
    law.viscosity, law.guard, law.guard_start = settings.viscosity * np.sqrt(la + 2 * mu), 0.05, 0.2
    unit = Material("test", "elastic", "test", youngs_MPa=1.0, poisson=0.3)
    r = Crush([block(5)], unit, settings, law=law).run()[0]
    for strain, stress, stretch in (
        (0.05, 0.0574395, 1.021947),
        (0.2, 0.2686315, 1.094876),
        (0.4, 0.7146352, 1.214426),
    ):
        assert at(r.history, "stress_MPa", strain) == pytest.approx(stress, rel=2e-4)
        assert 1 + at(r.history, "side_strain", strain) == pytest.approx(stretch, rel=2e-4)
    uneven = r.nodes - block(5).nodes * r.size
    assert np.abs(uneven - uneven.mean(0)).max() < 1e-9  # irregular elements stretch evenly
    assert r.health["energy_account_error"] < 1e-6


def plastic_block(ends: np.ndarray) -> np.ndarray:
    """Engineering stress of a plastic block with free sides and no strain in depth.

    An independent solution: the equations of the material are followed in logarithmic strains with a general
    solver for differential equations. No part of the engine is used.
    """
    lam, g = PLASTIC.lame_MPa, PLASTIC.shear_MPa
    stress, plastic = np.array(PLASTIC.hardening).T
    c = np.full((3, 3), lam) + 2 * g * np.eye(3)

    def rate(_: float, y: np.ndarray, yielding: bool) -> np.ndarray:
        d = y[:3] - y[:3].mean()
        n = 1.5 * d / max(np.sqrt(1.5 * d @ d), 1e-30)
        k = min(np.searchsorted(plastic, y[3], side="right") - 1, len(plastic) - 2)
        h = (stress[k + 1] - stress[k]) / (plastic[k + 1] - plastic[k]) if y[3] < plastic[-1] else 0.0
        tangent = c - (2 * g) ** 2 / (3 * g + h) * np.outer(n, n) if yielding else c
        side = tangent[0, 1] / tangent[0, 0]  # keeps the stress on the free side at zero
        e = np.array([side, -1.0, 0.0])
        return np.r_[tangent @ e, n @ (c @ e) / (3 * g + h) if yielding else 0.0, side]

    def reaches_yield(_: float, y: np.ndarray, yielding: bool) -> float:
        d = y[:3] - y[:3].mean()
        return float(np.sqrt(1.5 * d @ d) - stress[0])

    reaches_yield.terminal = True
    end = -np.log(1 - ends.max()) + 1e-3
    first = solve_ivp(
        rate, (0, end), np.zeros(5), args=(False,), events=reaches_yield, rtol=1e-10, atol=1e-10, dense_output=True
    )
    start = first.t[-1]
    second = solve_ivp(
        rate, (start, end), first.y[:, -1], args=(True,), rtol=1e-9, atol=1e-9, max_step=1e-4, dense_output=True
    )
    t = -np.log(1 - ends)
    y = np.where(t < start, first.sol(np.minimum(t, start)), second.sol(np.maximum(t, start)))
    return -y[1] * np.exp(y[4])


def test_plastic_block_with_free_sides():
    r = crush(block(5), PLASTIC, strain=0.4, contact=False)
    strain = np.array([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.38])
    exact = plastic_block(strain)
    found = np.array([at(r.history, "stress_MPa", e) for e in strain])
    assert np.abs(found / exact - 1).max() < 1e-3
    assert r.health["energy_account_error"] < 1e-4 and r.health["largest_side_stress_share"] < 1e-3
    side, late = np.abs(r.history["side_stress_MPa"]), r.history["strain"] > 0.01
    assert r.health["largest_side_stress_share"] == side[late].max() / r.history["stress_MPa"].max()


def test_turning_a_loaded_element_turns_its_stress_and_its_forces():
    """Both must follow a rigid turn exactly, however large the steps are."""
    x = np.array([[4, 4], [5.1, 4.1], [5.2, 5.3], [3.9, 5.0]])
    mesh = QuadMesh(x, np.array([[0, 1, 2, 3]]), np.zeros((1, 4, 2), int), np.array([10.0, 10.0]))
    sim = Crush([mesh], PLASTIC, CrushSettings(contact=False))
    start = np.array([20.0, -10.0, 5.0, 8.0])
    sim.w["stress"].assign(np.tile(start, (1, 4, 1)))
    sim.clock.dt.fill_(1.0)
    turn = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])  # noqa: E731
    steps, centre = 7, x.mean(0)

    def move(before: float, after: float) -> tuple[np.ndarray, np.ndarray]:
        """Turn the element by one step. Returns the corner forces and the push on the walls of the cell."""
        sim.w["x_old"].assign((x - centre) @ turn(before).T + centre)
        sim.w["x_new"].assign((x - centre) @ turn(after).T + centre)
        sim.sums.out.zero_()
        sim.step[2].launch()
        return sim.w["force"].numpy()[0][:, :2].copy(), sim.sums.out.numpy()[0].copy()

    force, push = move(0, 0)
    for k in range(steps):
        turned_force, turned_push = move(k * np.pi / 2 / steps, (k + 1) * np.pi / 2 / steps)
    found = sim.w["stress"].numpy()[0]
    assert np.allclose(found, [start[1], start[0], start[2], -start[3]], atol=1e-8 * 20)
    assert np.allclose(turned_force, force @ turn(np.pi / 2).T, atol=1e-9 * np.abs(force).max())
    assert np.allclose(turned_push, push[::-1], rtol=1e-9)
    assert sim.w["plastic"].numpy().max() == 0


def test_the_stress_stays_level_in_strong_shear():
    """One element is sheared by 200%, far beyond the end of the table.

    The stress turns with the material by the rule of Jaumann, and plastic flow pulls it back. Both balance each other
    where the stress sideways is the squared shear strength divided by the shear stiffness.
    """
    mesh = QuadMesh(
        np.array([[4.0, 4], [5, 4], [5, 5], [4, 5]]),
        np.array([[0, 1, 2, 3]]),
        np.zeros((1, 4, 2), int),
        np.array([10.0, 10]),
    )
    sim = Crush([mesh], PLASTIC, CrushSettings(contact=False))
    sim.clock.dt.fill_(1.0)
    steps, found = 4000, []
    for k in range(steps):
        for name, share in (("x_old", k / steps), ("x_new", (k + 1) / steps)):
            sim.w[name].assign(mesh.nodes + np.array([[0, 0], [0, 0], [2.0 * share, 0], [2.0 * share, 0]]))
        sim.step[2].launch()
        if k + 1 in (steps // 2, steps):
            found.append(sim.w["stress"].numpy()[0].mean(0))
    level = PLASTIC.hardening[-1][0] / np.sqrt(3)
    side = level**2 / PLASTIC.shear_MPa
    for xx, yy, zz, xy in found:  # after 100% and after 200%
        assert xy == pytest.approx(np.sqrt(level**2 - side**2), rel=1e-4)
        assert xx == pytest.approx(side, rel=5e-3) and yy == pytest.approx(-side, rel=5e-3) and abs(zz) < 0.01


def test_the_guard_pushes_along_the_slope_of_its_energy():
    """An element whose corners have lost most of their area: every force must match the change of the energy."""
    square = np.array([[0.0, 0], [1, 0], [1, 1], [0, 1]])
    bent = np.array([[0.05, 0.02], [0.98, -0.03], [0.56, 0.53], [-0.06, 0.95]])
    law = kernels.Law()
    law.guard, law.guard_start = 3.0, 0.9

    def guard(x: np.ndarray) -> tuple[np.ndarray, float]:
        out = wp.zeros(9, dtype=wp.float64, device="cpu")
        wp.launch(_guard, dim=1, inputs=[kernels.M24(*x.T.ravel()), law, out], device="cpu")
        return out.numpy()[:8].reshape(2, 4).T, float(out.numpy()[8])

    assert guard(square)[1] == 0 and not guard(square)[0].any()
    force, energy = guard(bent)
    assert energy > 0
    for corner in range(4):
        for axis in range(2):
            step = np.zeros((4, 2))
            step[corner, axis] = 1e-6
            slope = (guard(bent + step)[1] - guard(bent - step)[1]) / 2e-6
            assert force[corner, axis] == pytest.approx(slope, rel=1e-5, abs=1e-7)
    assert np.allclose(force.sum(0), 0, atol=1e-12)


@pytest.mark.parametrize("material", [PLASTIC, RUBBER], ids=["plastic", "rubber"])
def test_viscosity_takes_the_right_amount_of_energy(material):
    """A solid block with held sides, where the loss can be calculated by hand."""
    n, end, speed = 4, 0.2, 2e-2
    s = CrushSettings(strain=end, side="fixed", contact=False, speed=speed, damping=0.0)
    r = Crush([pixel_mesh(np.ones((n, n), bool), np.ones(2))], material, s).run()[0]
    sound = np.sqrt(material.side_restrained_MPa)
    duration = 1.875 * end / (speed * sound)
    t = np.linspace(0, 1, 20001)
    height = 1 - end * (10 * t**3 - 15 * t**4 + 6 * t**5)
    rate = np.gradient(height, t * duration) / height  # relative change of the area per time
    loss = s.viscosity * sound * np.sqrt(height) / n * rate**2 * height  # push times rate times area
    assert r.history["viscous"][-1] == pytest.approx(np.trapezoid(loss, t * duration), rel=5e-3)


def swinging_wall(
    material: Material, passages: float, stressed: float = 0.0, **settings: float
) -> tuple[np.ndarray, np.ndarray]:
    """A wall that repeats along its length. Its nodes start with random speeds, and nothing drives them afterwards.

    passages: how long the wall swings, counted in passages of sound along it
    stressed: even stress along the wall at the start, divided by the yield stress
    Returns the sum of all energies and losses, and the energy of motion, both divided by the energy at the start.
    """
    solid = np.zeros((10, 20), bool)
    solid[3:7] = True
    mesh = pixel_mesh(solid, np.array([0.5, 1.0]))
    s = CrushSettings(strain=1e-7, speed=1.875e-7 / passages, side="fixed", contact=False, **settings)
    sim = Crush([mesh], material, s)
    if stressed:
        along = stressed * material.hardening[0][0]
        across = along * material.lame_MPa / (2 * (material.lame_MPa + material.shear_MPa))  # no strain in depth
        sim.w["stress"].assign(np.tile([0.0, along, across, 0.0], (len(mesh.quads), 4, 1)))
    mass = np.bincount(mesh.quads.ravel(), np.repeat(mesh.areas / 4, 4), len(mesh.nodes))
    speeds = 1e-3 * sim.sound * np.random.default_rng(1).normal(size=mesh.nodes.shape)
    sim.w["v"].assign(speeds)
    sim.w["inertia"].assign(mass)
    h = sim.run()[0].history
    start = 0.5 * (mass[:, None] * speeds**2).sum() / mesh.size.prod()
    total = h["stored"] + h["guard"] + h["motion"] + h["viscous"] + h["damped"] - h["work"]
    return total / start, h["motion"] / start


@pytest.mark.parametrize("stressed", [0.5, -0.5], ids=["pulled", "pressed"])
def test_a_stressed_wall_gains_no_energy_while_it_swings(stressed):
    """Nothing resists the wall, so its energy must stay the same.

    When the forces still belonged to the shape half a step earlier, this energy became almost three times as large.
    """
    total, motion = swinging_wall(PLASTIC, 200, stressed, damping=0.0, viscosity=0.0)
    parts = np.array([part.mean() for part in np.array_split(total, 4)])
    assert np.abs(parts / parts[0] - 1).max() < 0.005 and motion[-1] > 0.1


@pytest.mark.parametrize("viscosity", [0.0, 0.2])
@pytest.mark.parametrize("material", [PLASTIC, RUBBER], ids=["plastic", "rubber"])
def test_every_loss_of_a_swinging_wall_is_counted(material, viscosity):
    """When the wall has come to rest, the counted losses must equal the energy that it had at the start."""
    stressed = 0.5 if material is PLASTIC else 0.0
    total, motion = swinging_wall(material, 50, stressed, damping=1.0, viscosity=viscosity)
    assert motion[-1] < 1e-12 and total[-1] == pytest.approx(1, abs=2e-5)


def test_each_step_loses_exactly_the_energy_that_it_counts():
    """The inertia of some nodes grows and that of others shrinks, while forces act and the weak damping brakes.

    A force works over half of the way before the change of speed and half of the way after it. The part of this work
    that does not become energy of motion must be counted as lost.
    """
    mesh, rng = block(4), np.random.default_rng(4)
    sim, n, dt = Crush([mesh], PLASTIC, CrushSettings(contact=False, damping=3.0)), len(mesh.nodes), 1e-3
    mass, before, stiffness = rng.uniform(1, 2, n), rng.uniform(1, 3, n), rng.uniform(0, 0.7, n) / dt**2
    speed, force = rng.normal(size=(n, 2)), rng.normal(size=(n, 2)) / dt
    sim.clock.dt.fill_(dt)
    given = {"mass": mass, "inertia": before, "stiffness": stiffness, "v": speed, "f": force}
    for name, value in given.items():
        sim.w[name].assign(value)
    sim.step[1].launch()
    now, after = sim.w["inertia"].numpy(), sim.w["v"].numpy()
    assert (now > before).sum() >= 4 and (now < before).sum() >= 4
    motion_before, motion = ((0.5 * m[:, None] * v**2).sum() for m, v in ((before, speed), (now, after)))
    work = 0.5 * dt * (force * (speed + after)).sum()
    assert sim.sums.motion.numpy()[0] == pytest.approx(motion, rel=1e-12)
    assert sim.sums.damped.numpy()[0] == pytest.approx(motion_before + work - motion, rel=1e-12)


def test_forces_and_stiffness_of_the_elements_arrive_at_the_nodes():
    mesh = block(4)
    sim = Crush([mesh], RUBBER, CrushSettings(contact=False))
    sim.w["x_new"].assign(mesh.nodes + np.random.default_rng(5).uniform(-0.09, 0.09, mesh.nodes.shape))
    sim.clock.dt.fill_(1e-3)
    sim.w["f"].fill_(wp.vec2d(7.0, 7.0))  # old values must be replaced
    for part in sim.step[2:4]:
        part.launch()
    force = sim.w["force"].numpy().reshape(-1, 3)
    total = np.stack([np.bincount(mesh.quads.ravel(), force[:, k], len(mesh.nodes)) for k in range(3)], 1)
    assert force[:, 2].max() > 0  # the guard acts in some element and reports how stiff it is
    assert np.allclose(sim.w["f"].numpy(), -total[:, :2], atol=1e-12 * np.abs(total).max())
    assert np.allclose(sim.w["stiffness"].numpy(), total[:, 2], atol=1e-12 * np.abs(total).max())
    sim.w["limit"].fill_(1e-9)  # no element needs extra mass
    for part in [sim.measure, *sim.weigh]:
        part.launch()
    share = np.bincount(mesh.quads.ravel(), np.repeat(mesh.areas, 4) / 4, len(mesh.nodes))
    assert np.allclose(sim.w["mass"].numpy(), share, rtol=1e-12)


# ---- contact and friction -----------------------------------------------


def test_a_gap_closes_and_then_carries_load():
    """A block with a slit of 5% of the height, sides held. Afterwards it is as stiff as the solid."""
    solid = np.ones((10, 40), bool)
    solid[:, :2] = False
    mesh = pixel_mesh(solid, np.array([0.25, 1.0]))
    unit = Material("test", "elastic", "test", youngs_MPa=1.0, poisson=0.3)
    r = crush(mesh, unit, strain=0.12, side="fixed", friction=0.4, stop_ratio=1e9)
    gap = 0.1 / 40  # the surfaces begin to push at this distance
    assert at(r.history, "stress_MPa", 0.04) == pytest.approx(0, abs=2e-5)  # only the weak damping resists here
    short = np.log(0.95 / (0.90 - gap / 2))  # logarithmic strain of the solid at 10% squeeze
    assert at(r.history, "stress_MPa", 0.10) == pytest.approx(unit.side_restrained_MPa * short, rel=0.02)
    assert 0 < r.health["smallest_gap"] < 1 and r.health["energy_account_error"] < 0.005


def sliding_pair(friction: float) -> Crush:
    """Two squares on top of each other whose surfaces are half a contact distance apart."""
    lower, d = np.array([[3, 3], [4, 3], [4, 4], [3, 4]], float), 0.1
    upper = lower * [0.5, 1] + [1.75, 1 + 0.5 * d]  # a narrower square rests on a wider one
    mesh = QuadMesh(
        np.vstack([lower, upper]), np.arange(8).reshape(2, 4), np.zeros((2, 4, 2), int), np.array([10.0, 10.0])
    )
    sim = Crush([mesh], PLASTIC, CrushSettings(friction=friction, contact_distance=d / np.sqrt(0.75)))
    sim.clock.dt.fill_(1.0)
    sim._search(sim.x0, sim.size0)
    return sim


def pressed_together(x: np.ndarray, quads: np.ndarray, d: float) -> tuple[np.ndarray, np.ndarray]:
    """Contact forces and contact stiffness of a few elements that lie close to each other, without friction."""
    mesh = QuadMesh(x, quads, np.zeros((len(quads), 4, 2), int), np.array([10.0, 10.0]))
    sim = Crush([mesh], PLASTIC, CrushSettings(friction=0.0))
    sim.touch.distance.fill_(d)
    sim.clock.dt.fill_(1.0)
    sim._search(sim.x0, sim.size0)
    sim.step[4].launch()
    return sim.w["f"].numpy(), sim.w["stiffness"].numpy()


def test_a_joint_between_two_segments_pushes_only_once():
    """A corner lies exactly above the joint of two straight segments. Only one of them may push it.

    The joint itself is also a node. It presses against the corner, which doubles the force there.
    """
    d, k = 0.1, PLASTIC.side_restrained_MPa
    lower = np.array([[3, 3], [4, 3], [4, 4], [3, 4], [5, 3], [5, 4]], float)
    upper = np.array([[4, 4.05], [4.5, 4.05], [4.5, 5], [4, 5]])
    f, _ = pressed_together(np.vstack([lower, upper]), np.array([[0, 1, 2, 3], [1, 4, 5, 2], [6, 7, 8, 9]]), d)
    push = k * (d - 0.05) * d / 0.05
    assert np.allclose(f[[6, 7]], [[0, 2 * push], [0, push]], rtol=1e-9)
    assert np.allclose(f.sum(0), 0, atol=1e-9 * push)


@pytest.mark.parametrize("order", [[0, 1, 2], [1, 0, 2]], ids=["left side first", "right side first"])
def test_in_a_flat_valley_the_second_side_pushes_a_little(order):
    """Two segments meet at an angle of 20 degrees, and a corner has the same distance to both of them.

    The first one pushes fully, the second one with a share of 2 (1 - cos 20). A flat valley is thus treated almost
    like one surface, and a steep one like two.
    """
    d, near, k, tilt = 0.1, 0.05, PLASTIC.side_restrained_MPa, np.radians(10)
    deep, rise = near / np.cos(tilt), np.tan(tilt)
    lower = np.array([[3, 3], [4, 3], [4, 4], [3, 4 + rise], [5, 3], [5, 4 + rise]])
    upper = np.array([[4, 4 + deep], [4.5, 5], [4, 5.5], [3.5, 5]])
    quads = np.array([[0, 1, 2, 3], [1, 4, 5, 2], [6, 7, 8, 9]])[order]
    f, stiff = pressed_together(np.vstack([lower, upper]), quads, d)
    push, share = lambda gap: k * (d - gap) * d / gap, 2 * (1 - np.cos(2 * tilt))
    assert abs(f[6, 0]) == pytest.approx(push(near) * (1 - share) * np.sin(tilt), rel=1e-9)
    assert f[6, 1] == pytest.approx(push(near) * (1 + share) * np.cos(tilt) + push(deep), rel=1e-9)
    slope = lambda gap: k * d**2 / gap**2 + 0.5 * k  # noqa: E731, the push against the gap, plus the friction spring
    assert stiff[6] == pytest.approx(slope(near) * (1 + share) + slope(deep), rel=1e-9)


def test_the_numbering_of_the_elements_does_not_matter():
    """A small part whose walls lie close to each other. Every element takes the first place in the list once."""
    solid = random_cell(3, 8).shape.solid.copy()
    solid[[0, 1, -2, -1]] = solid[:, [0, 1, -2, -1]] = False
    mesh = pixel_mesh(solid, np.full(2, 10.0))
    x = mesh.nodes + np.random.default_rng(1).uniform(-0.2, 0.2, mesh.nodes.shape)
    force = pressed_together(x, mesh.quads, 0.7)[0]
    assert (np.abs(force).sum(1) > 0).sum() > 4
    for first in range(1, len(mesh.quads)):
        assert np.allclose(pressed_together(x, np.roll(mesh.quads, first, axis=0), 0.7)[0], force, rtol=1e-9)


def block_on_necks(size: float = 1.0) -> QuadMesh:
    """Thin necks hold a block between two plates. They are not above each other, so the block also turns."""
    solid = np.zeros((12, 12), bool)
    solid[1:11, 2:10] = True
    solid[3:5, :2] = solid[7:9, 10:] = True
    return pixel_mesh(solid, np.full(2, size), plates=True)


def test_a_block_between_plates_touches_both_of_them():
    """The necks are squashed until the free faces of the block press and rub on the plates."""
    mesh = block_on_necks()
    r = crush(mesh, PLASTIC, strain=0.36, side="fixed", plate_friction=0.4, speed=3e-3, stop_ratio=1e9)
    height = r.nodes[~(mesh.bottom | mesh.top), 1]
    assert 0 < height.min() < 0.1 / 12 and 0 < r.size[1] - height.max() < 0.1 / 12  # close to both, through neither
    top, bottom, strain = r.history["top_MPa"], r.history["bottom_MPa"], r.history["strain"]
    assert r.outcome == "completed" and r.health["smallest_gap"] < 1
    late = strain > 0.05
    assert np.abs(top - bottom)[late].max() < 0.02 * top.max()
    assert at(r.history, "stress_MPa", 0.35) > 2 * at(r.history, "stress_MPa", 0.1)
    assert r.history["friction"][-1] > 0 and r.health["energy_account_error"] < 0.01


def test_friction_sticks_first_and_slides_later():
    sim, mu = sliding_pair(0.4), 0.4
    k = PLASTIC.side_restrained_MPa
    push, kt, x = k * 0.05 * 0.1 / 0.05, 0.5 * k, sim.x0.copy()  # k (d - g) d / g with g = d / 2
    total, lost = 0.0, 0.0
    for step in (0.3, 0.5, 0.4, -0.3):  # movement in units of the distance at which sliding begins
        new = x.copy()
        new[4:, 0] += step * mu * push / kt
        for name, value in (("x_old", x), ("x_new", new)):
            sim.w[name].assign(value)
        for name in ("f", "stiffness"):
            sim.w[name].zero_()
        sim.step[4].launch()
        f = sim.w["f"].numpy()
        total += step
        lost += max(0.0, abs(total) - 1)
        total = float(np.clip(total, -1, 1))
        assert np.allclose(
            f[4:6], [[-total * mu * push, push]] * 2, rtol=1e-9
        )  # both lower corners of the upper square
        assert np.allclose(f.sum(0), 0, atol=1e-9 * push)  # action equals reaction
        x = new
    assert sim.sums.rubbed.numpy()[0] == pytest.approx(2 * lost * (mu * push) ** 2 / kt, rel=1e-9)


def test_the_neighbours_of_an_edge_belong_to_the_same_cell_of_a_batch():
    """Several cells can be crushed together. Their edges stand in one long list, one cell after the other."""
    cells = [pixel_mesh(random_cell(k, 16).shape.solid, np.ones(2)) for k in (0, 1, 2)]
    together, start = Crush(cells, PLASTIC, CrushSettings()), 0
    for mesh in cells:
        alone = Crush([mesh], PLASTIC, CrushSettings()).segment_beside
        assert (together.segment_beside[start : start + len(alone)] - start == alone).all()
        start += len(alone)


def test_the_rubber_is_as_stiff_as_its_law_says():
    """The stiffness for small strains, which also sets the speed of sound, against a crushed block."""
    youngs, poisson = RUBBER.small_strain
    r = crush(block(3), RUBBER, strain=0.004, contact=False)
    found = r.history["stress_MPa"][-1] / r.history["strain"][-1]
    assert found == pytest.approx(youngs / (1 - poisson**2), rel=0.01)  # free sides, no strain in depth
    assert RUBBER.shear_MPa == pytest.approx(1.1)
    r = crush(block(3), RUBBER, strain=0.004, contact=False, side="fixed")
    found = r.history["stress_MPa"][-1] / r.history["strain"][-1]  # no side can move, so the volume must shrink
    assert found == pytest.approx(RUBBER.side_restrained_MPa, rel=0.01)
    assert RUBBER.lame_MPa == pytest.approx(55 + 8 * 0.3)


def test_the_push_in_a_tight_fold_never_jumps():
    """The floor of a slit is squeezed until it is shorter than the distance at which surfaces begin to push.

    The corner at one end of this short floor then touches the wall that stands at its other end. The push must be the
    slope of an energy, and it must begin at zero when the wall starts to lean over the corner.
    """
    d = 0.1

    def slit(lean: float) -> tuple[Crush, np.ndarray]:
        x = np.array([[3, 3], [4, 3], [4.06, 3], [5, 3], [3, 4], [4, 4], [4.06, 4], [5, 4],
                      [3 - lean, 5], [4 - lean, 5], [4.14 - lean, 5], [5 - lean, 5]])  # fmt: skip
        quads = np.array([[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [4, 5, 9, 8], [6, 7, 11, 10]])
        mesh = QuadMesh(x, quads, np.zeros((5, 4, 2), int), np.array([10.0, 10.0]))
        sim = Crush([mesh], PLASTIC, CrushSettings(friction=0.0))
        sim.touch.distance.fill_(d)
        sim.clock.dt.fill_(1.0)
        sim._search(sim.x0, sim.size0)
        return sim, x

    def touch(sim: Crush, x: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
        for a in (sim.w["f"], sim.w["stiffness"], sim.sums.contact, sim.sums.out):
            a.zero_()
        sim.w["x_new"].assign(x)
        sim.w["x_old"].assign(x)
        sim.step[4].launch()
        return sim.w["f"].numpy().copy(), float(sim.sums.contact.numpy()[0]), sim.sums.out.numpy()[0].copy()

    sim, x = slit(0.5)
    force, energy, out = touch(sim, x)
    assert energy > 0 and np.abs(force).max() > 1 and np.allclose(force.sum(0), 0, atol=1e-9)
    assert np.allclose(out * 10, (force * x).sum(0), rtol=1e-9)  # the share of the push in the stress of the cell
    tiny = 1e-6
    for node, axis in ((n, a) for n in (5, 6, 9, 10) for a in (0, 1)):
        there = []
        for sign in (1, -1):
            moved = x.copy()
            moved[node, axis] += sign * tiny
            there.append(touch(sim, moved)[1])
        assert (there[1] - there[0]) / (2 * tiny) == pytest.approx(force[node, axis], rel=1e-5, abs=1e-4)
    # the wall begins to lean at 0.08, where it stands upright
    push = [np.abs(touch(*slit(lean))[0]).max() for lean in (0.0799, 0.0801, 0.09, 0.2)]
    assert push[0] == 0 and push[1] < push[2] < push[3] and push[1] < 1e-3 * push[3]


def test_friction_forgets_a_wall_that_is_no_longer_touched():
    """The upper corners touch edge 2 of the lower square and remember an old stretch, which still sticks.

    It counts if it belongs to the same edge or to one of its neighbours, but not if it belongs to the opposite edge.
    """
    old = 0.02
    for edge, counts in ((-1, False), (2, True), (1, True), (3, True), (0, False)):
        sim = sliding_pair(friction=0.5)
        sim.w["partner"].assign(np.tile([edge, -1, -1, -1], (8, 1)).astype(np.int32))
        sim.w["slip"].assign(np.tile([old, 0, 0, 0], (8, 1)))
        sim.step[4].launch()
        sideways = np.abs(sim.w["f"].numpy()[:, 0]).max()
        assert sideways == pytest.approx(0.5 * sim.touch.k * old if counts else 0, rel=1e-9, abs=1e-12)


def test_friction_on_a_plate_sticks_first_and_slides_later():
    """A square hangs half a contact distance above the lower plate, or below the upper one, and moves sideways."""
    d, mu, k = 0.1, 0.4, PLASTIC.side_restrained_MPa
    for low, corners, away in ((0.5 * d, [0, 1], 1), (9 - 0.5 * d, [2, 3], -1)):
        x = np.array([[3, low], [4, low], [4, 1 + low], [3, 1 + low]])
        mesh = QuadMesh(x, np.array([[0, 1, 2, 3]]), np.zeros((1, 4, 2), int), np.array([10.0, 10.0]), plates=True)
        sim = Crush([mesh], PLASTIC, CrushSettings(plate_friction=mu, contact_distance=d))
        sim.clock.dt.fill_(1.0)
        sim._search(sim.x0, sim.size0)
        push, kt, total, lost, stored = k * 0.05 * d / 0.05, 0.5 * k, 0.0, 0.0, 0.0
        for step in (0.3, 0.5, 0.4, -0.3):  # movement in units of the distance at which sliding begins
            new = x + np.array([step * mu * push / kt, 0])
            sim.w["x_old"].assign(x)
            sim.w["x_new"].assign(new)
            for name in ("f", "stiffness"):
                sim.w[name].zero_()
            sim.step[4].launch()
            total += step
            lost += max(0.0, abs(total) - 1)
            total = float(np.clip(total, -1, 1))
            stored += k * d**2 * (np.log(2) - 0.5) + (total * mu * push) ** 2 / (2 * kt)  # push and stretched friction
            assert np.allclose(sim.w["f"].numpy()[corners], [[-total * mu * push, away * push]] * 2, rtol=1e-9)
            x = new
        assert sim.sums.rubbed.numpy()[0] == pytest.approx(2 * lost * (mu * push) ** 2 / kt, rel=1e-9)
        assert (sim.sums.bottom if away > 0 else sim.sums.top).numpy()[0] == pytest.approx(4 * 2 * push, rel=1e-9)
        assert sim.sums.contact.numpy()[0] == pytest.approx(2 * stored, rel=1e-9)


def test_the_push_is_the_slope_of_its_energy():
    """Force and stiffness must be the first and second derivative of the contact energy."""
    import warp as wp

    gaps = np.linspace(-0.02, 0.11, 400)
    out = wp.zeros(len(gaps), dtype=wp.vec3d, device="cpu")
    wp.launch(_push, dim=len(gaps), inputs=[wp.array(gaps, dtype=wp.float64, device="cpu"), out], device="cpu")
    force, stiffness, energy = out.numpy().T
    step, middle = 2 * (gaps[1] - gaps[0]), gaps[1:-1]
    smooth = (np.abs(middle - 0.1) > step) & (
        np.abs(middle - 0.03) > step
    )  # the push has a kink at both ends of its law
    assert np.allclose((energy[:-2] - energy[2:]) / step, force[1:-1], rtol=1e-3, atol=1e-3 * force.max())
    assert np.allclose(((force[:-2] - force[2:]) / step)[smooth], stiffness[1:-1][smooth], rtol=2e-3)
    assert (force[gaps >= 0.1] == 0).all() and (np.diff(force) <= 0).all()


# ---- against the second program -----------------------------------------


def small_cell() -> QuadMesh:
    return pixel_mesh(random_cell(0, 16).shape.solid, np.ones(2), plates=True)


def test_small_plastic_cell_matches_the_trial_program():
    """The same model in the older C program of verification/crushing_trial, written with other data structures."""
    reference = np.genfromtxt(DATA / "trial_small_cell.csv", delimiter=",", names=True)
    r = crush(small_cell(), PLASTIC, strain=0.2, side="fixed", copies=False, plate_friction=0.4, damping=0.02)
    stress = np.interp(reference["strain"], r.history["strain"], r.history["stress_MPa"])
    assert curve_error(stress, reference["stress_MPa"]) < 0.01
    assert r.health["motion_energy_share"] < 0.01 and r.health["energy_account_error"] < 0.005
    assert r.health["plate_force_difference"] < 0.01


# ---- rules that must always hold ----------------------------------------


def test_a_batch_gives_the_same_result_as_single_runs():
    a, b = small_cell(), pixel_mesh(random_cell(1, 16).shape.solid, np.ones(2), plates=True)
    settings = CrushSettings(strain=0.06, side="fixed", speed=5e-3, fast=False)  # only Warp works on batches
    both = Crush([a, b], PLASTIC, settings).run()
    for mesh, together in zip((a, b), both):
        alone = Crush([mesh], PLASTIC, settings).run()[0]
        assert np.array_equal(alone.history["stress_MPa"], together.history["stress_MPa"])


def test_size_and_unit_do_not_matter():
    """A cell that is ten times larger gives the same stress."""
    solid = random_cell(2, 16).shape.solid
    a, b = (crush(pixel_mesh(solid, np.full(2, s)), RUBBER, strain=0.1, speed=5e-3) for s in (1.0, 10.0))
    for name, values in a.history.items():
        assert np.allclose(values, b.history[name], rtol=1e-6, atol=1e-9), name


def test_the_place_of_the_cell_border_does_not_matter():
    """The same endless pattern, cut at two different places. Walls that touch across the border must rub alike."""
    solid = random_cell(5, 16).shape.solid
    a, b = (
        crush(pixel_mesh(np.roll(solid, move, (0, 1)), np.ones(2)), PLASTIC, strain=0.32, speed=6e-3, friction=0.6)
        for move in ((0, 0), (5, 11))
    )
    assert a.history["friction"][-1] > 0.004 * a.history["work"][-1]  # the walls really rub
    for name in ("stress_MPa", "side_strain", "friction", "contact"):
        assert np.allclose(a.history[name], b.history[name], rtol=0, atol=1e-6 * np.abs(a.history[name]).max()), name


def test_plates_do_not_care_about_the_size_of_the_cell():
    rows = []
    for size in (1.0, 20.0):
        r = crush(block_on_necks(size), PLASTIC, strain=0.36, side="fixed", speed=6e-3, stop_ratio=1e9)
        rows.append([r.health["smallest_gap"], *(at(r.history, n, 0.35) for n in ("stress_MPa", "top_MPa", "contact"))])
    assert 0.001 < rows[0][0] < 1 and np.allclose(rows[0], rows[1], rtol=1e-6)


def test_a_run_ends_exactly_at_the_stated_multiple_of_the_average():
    """A made-up curve with an average of 1 up to the steep end. The recipe asks for ten times this average."""
    sim = Crush([block(2)], PLASTIC, CrushSettings(contact=False))
    x = np.linspace(0, 0.5, 200)
    for last, ended in ((9.7, False), (10.3, True)):
        rows = np.zeros((200, 17))
        rows[:, 0], rows[:, 2] = x, np.interp(x, [0, 1e-9, 0.4, 0.5], [0, 1, 1, last])
        assert sim._dense(list(rows), 0.46) == ended
    assert not sim._dense(list(rows[:99]), 0.46)


def test_a_soft_start_does_not_end_the_run():
    """Some cells carry almost nothing until a first gap closes. Their holes are still open at that point.

    Earlier versions ended such a test after 5% strain and said that all holes were closed.
    """
    sim = Crush([block(2)], PLASTIC, CrushSettings(contact=False))
    rows = np.zeros((200, 17))
    rows[:, 0] = np.linspace(0, 0.062, 200)
    rows[:, 2] = np.interp(rows[:, 0], [0, 0.01, 0.06, 0.062], [0, 0.5, 0.5, 6])
    assert not sim._dense(list(rows), 0.4)  # the solid fills less than half of the space that is left
    assert sim._dense(list(rows), 0.9)
    rows[:, 3] = 0.1  # the cell has become wider, so there is more space than before
    assert not sim._dense(list(rows), 0.9)


def test_a_run_reports_its_number_of_steps():
    r = crush(block(2), PLASTIC, strain=0.05, contact=False, speed=4e-3)
    assert r.steps == 50 * len(r.history["strain"])  # the history holds averages over 50 steps


def test_the_engine_starts_quietly():
    """New users should not see a warning about a missing graphics card, but every other message must still appear."""
    program = (
        "import os, warp as wp\n"
        "from metareferee.engines.native import crush\n"
        "start = wp.init\n"
        "wp.init = lambda: (start(), os.write(2, b'Something else happened.\\n'))\n"
        "crush._start_warp()\n"
        "crush._start_warp()\n"
    )
    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout == "" and done.stderr == "Something else happened.\n"


def test_the_settings_of_the_engine_are_those_of_the_recipe():
    """Studies that call the engine directly must not get other rules without noticing."""
    rules, own = Recipe.load("crush-cell-2d").settings, CrushSettings()
    names = [n for n in vars(own) if n in rules]
    assert {"speed", "damping", "friction", "stop_ratio", "stop_filled", "side", "copies"} <= set(names)
    assert {n: getattr(own, n) for n in names if n != "strain"} == {n: rules[n] for n in names if n != "strain"}
    assert own.plate_friction == 0  # plates are smooth unless a recipe says otherwise


def test_mirrored_cells_give_the_same_curve():
    solid = random_cell(3, 16).shape.solid[:20]
    a, b = (
        crush(pixel_mesh(s, np.array([20 / 32, 1.0]), plates=True), PLASTIC, strain=0.05, side="fixed", speed=4e-3)
        for s in (np.pad(solid, ((0, 0), (0, 0))), solid[::-1])
    )
    end = min(len(a.history["strain"]), len(b.history["strain"]))
    assert np.allclose(a.history["stress_MPa"][:end], b.history["stress_MPa"][:end], rtol=1e-6)


def test_elements_do_not_turn_inside_out():
    """This cell stopped the trial program at 17.6% strain, because an element turned inside out."""
    r = crush(small_cell(), PLASTIC, strain=0.45, side="fixed", friction=0.0, copies=False, speed=3e-3, stop_ratio=1e9)
    assert r.outcome == "completed" and r.history["strain"][-1] > 0.449
    assert r.health["guard_energy_share"] < 0.02 and r.health["energy_account_error"] < 0.02


def test_a_large_flaw_becomes_smaller_instead_of_breaking_the_mesh():
    """In a fine mesh, a flaw that is a share of the wall can be larger than an element. This flaw is far too large."""
    recipe, cell = Recipe.load("crush-cell-2d"), textbook("honeycomb", density=0.2)
    flaw = recipe.settings["flaw"] | {"buckling_share_of_wall": 40.0}
    r = NativeCrush().run(cell, recipe, PLASTIC, cells=[1, 1], strain=0.003, across=3, flaw=flaw)
    assert r.outcome == "completed" and 0 < r.health["smaller_flaw"] < 1
    assert any("inside out" in text for text in r.log)
    usual = NativeCrush().run(cell, recipe, PLASTIC, cells=[1, 1], strain=0.003, across=3)
    assert "smaller_flaw" not in usual.health and not any("inside out" in text for text in usual.log)


def test_a_lattice_folds_and_touches_itself():
    """Rubber cell with free sides far into contact: the energy stays accounted for."""
    mesh = pixel_mesh(random_cell(0, 16).shape.solid, np.ones(2)).flawed(0.002, 3)
    r = crush(mesh, RUBBER, strain=0.5, speed=4e-3, stop_ratio=1e9)
    assert r.outcome == "completed" and r.health["energy_account_error"] < 0.02
    assert 0 < r.health["smallest_gap"] < 0.9


def test_a_run_ends_when_the_holes_are_closed():
    """The last stress is far above the average up to the second plateau end, and no earlier point was."""
    rules = {"strain": 0.9, "side": "fixed", "copies": False, "speed": 4e-3, "stop_ratio": 2.0}
    r = crush(small_cell(), PLASTIC, stop_filled=0.0, **rules)
    assert r.outcome == "completed" and "holes are closed" in r.reason
    figures = energy_figures(np.append(0, r.history["strain"]), np.append(0, r.history["stress_MPa"]))
    level = figures.second_average_MPa
    assert 0.1 < r.history["strain"][-1] < 0.8 and r.history["stress_MPa"][-1] > 1.95 * level
    assert (r.history["stress_MPa"][:-40] < 2.05 * level).all()
    later = crush(small_cell(), PLASTIC, **rules)  # with the usual second condition: the holes are closed as well
    filled = small_cell().solid_share / (1 - later.history["strain"])
    assert "holes are closed" in later.reason and 0.9 <= filled[-1] < 0.95


def test_the_time_limit_stops_a_run():
    enough = Crush([block(6)], PLASTIC, CrushSettings(strain=0.05, speed=2e-3)).run(seconds=1000)[0]
    assert enough.outcome == "completed"
    r = Crush([block(12)], PLASTIC, CrushSettings()).run(seconds=0.2)[0]
    assert r.outcome == "stopped_early" and "time limit" in r.reason and len(r.history["strain"]) > 0


import warp as wp  # noqa: E402


@wp.kernel
def _push(gap: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    out[i] = kernels.push_away(gap[i], wp.float64(0.1), wp.float64(3.0))


@wp.kernel
def _guard(p: kernels.M24, law: kernels.Law, out: wp.array(dtype=wp.float64)):
    one = wp.float64(1.0)
    g = kernels.guard_force(p, one, kernels.V4(one, one, one, one), law)
    for k in range(4):
        out[k] = g.fx[k]
        out[4 + k] = g.fy[k]
    out[8] = g.energy


# ---- single building blocks ---------------------------------------------


@wp.kernel
def _back_to_the_curve(
    trial: wp.array(dtype=wp.float64),
    before: wp.array(dtype=wp.float64),
    three_g: wp.float64,
    strain: wp.array(dtype=wp.float64),
    stress: wp.array(dtype=wp.float64),
    out: wp.array(dtype=wp.float64),
):
    k = wp.tid()
    out[k] = kernels.plastic_step(trial[k], before[k], three_g, strain.shape[0], strain, stress)


def test_every_plastic_step_ends_on_the_yield_curve():
    """Also a large step that jumps over several rows of the table, and one that starts in the middle of a row."""
    stress, strain = np.array(PLASTIC.hardening).T
    before = np.repeat([0.0, 0.0005, 0.003, 0.02, 0.6 * strain[-1], strain[-1], 1.5 * strain[-1]], 40)
    jump = np.tile(np.geomspace(1e-4, 3.0, 40), 7)
    three_g = 3 * PLASTIC.shear_MPa
    trial = np.interp(before, strain, stress) + jump * three_g * strain[-1]
    out = wp.zeros(len(before), dtype=wp.float64, device="cpu")
    wp.launch(_back_to_the_curve, len(before), inputs=[trial, before, three_g, strain, stress, out], device="cpu")
    grown = out.numpy()
    assert (grown > 0).all()
    assert np.allclose(trial - three_g * grown, np.interp(before + grown, strain, stress), rtol=1e-9)


def test_the_length_that_limits_the_time_step():
    """L^2 = area / sum(J |grad N|^2) for uneven elements, compared with a plain calculation of the same formula."""
    mesh = block(5, uneven=0.3)
    sim = Crush([mesh], PLASTIC, CrushSettings(contact=False))
    sim.measure.launch()
    g, expected = 1 / np.sqrt(3), []
    for x in mesh.corners:
        area = total = 0.0
        for s, t in ((-g, -g), (g, -g), (g, g), (-g, g)):
            slope = np.array([[t - 1, 1 - t, 1 + t, -1 - t], [s - 1, -1 - s, 1 + s, 1 - s]]) / 4
            j = slope @ x
            area += np.linalg.det(j)
            total += np.linalg.det(j) * (np.linalg.solve(j, slope) ** 2).sum()
        expected.append(np.sqrt(area / total))
    assert np.allclose(sim.w["length"].numpy(), expected, rtol=1e-12)


@wp.kernel
def _strain_at(clock: kernels.Clock, times: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
    k = wp.tid()
    out[k] = kernels.loading_curve(clock, 0, times[k])


@pytest.mark.parametrize("slow", [None, (0.03, 5e-5)], ids=["normal", "with a slow start"])
def test_the_loading_curve_has_no_jumps_and_keeps_its_speed(slow):
    """All speeds are divided by the speed of sound. The slow start must last as long as its speed demands."""
    s = CrushSettings(strain=0.4, speed=1e-3, contact=False)
    sim = Crush([block(3)], PLASTIC, s, slow=[slow])
    duration = float(sim.duration[0])
    times = np.linspace(0, duration, 20001)
    out = wp.zeros(len(times), dtype=wp.float64, device="cpu")
    wp.launch(_strain_at, len(times), inputs=[sim.clock, times, out], device="cpu")
    strain = out.numpy()
    speed = np.gradient(strain, times) / sim.sound  # the block is 1 mm high
    assert strain[0] == 0 and strain[-1] == pytest.approx(0.4, abs=1e-12)
    assert (np.diff(strain) >= 0).all() and np.abs(np.diff(speed)).max() < 2e-6
    if slow is None:
        assert speed.max() == pytest.approx(1e-3, rel=1e-3) and duration * sim.sound == pytest.approx(
            1.875 * 0.4 / 1e-3
        )
    else:
        until, slowly = slow
        early = (strain > 0.1 * until) & (strain < until)
        assert np.allclose(speed[early], slowly, rtol=1e-3)
        assert np.interp(until, strain, times) * sim.sound == pytest.approx(1.05 * until / slowly, rel=1e-3)
        assert 0.9e-3 < speed.max() < 1e-3


def test_short_elements_get_more_mass():
    mesh = block(5, uneven=0.3)
    sim = Crush([mesh], PLASTIC, CrushSettings(contact=False))
    sim.measure.launch()
    length = sim.w["length"].numpy()
    limit = float(np.median(length))
    sim.w["limit"].fill_(limit)
    sim.w["added"].zero_()
    for part in sim.weigh:
        part.launch()
    expected = mesh.areas * np.maximum(1, (limit / length) ** 2)
    assert np.allclose(sim.w["element_mass"].numpy(), expected, rtol=1e-12) and expected.sum() > 1.05 * mesh.areas.sum()
    assert sim.w["added"].numpy()[0] == pytest.approx(expected.sum() - mesh.areas.sum(), rel=1e-9)


def test_the_health_report_counts_every_kind_of_energy():
    """Made-up energies of 1, 2, 4, 8 and so on: a forgotten or doubled one cannot hide behind the others."""
    names = ("stored", "guard", "contact", "motion", "side_motion", "viscous", "damped", "friction", "side_lost")
    h = {name: np.array([0.0, 0.0, 1.0, 1.0]) * 2.0**k for k, name in enumerate(names)}
    h |= {"strain": np.array([0, 0.005, 0.02, 0.03]), "work": np.array([0, 0, 511.0, 511.0]), "gap": np.ones(4)}
    h |= {"side_stress_MPa": np.array([0, 9.0, -3.0, 1.0]), "stress_MPa": np.array([0, 1.0, 12.0, 8.0])}
    sim = Crush([block(3)], PLASTIC, CrushSettings(contact=False))
    sim.most_added = np.zeros(1)
    out = sim._health(0, h)
    assert out["energy_account_error"] == 0
    shares = {"motion_energy_share": 8 + 16, "guard_energy_share": 2, "damping_share": 32 + 64 + 256}
    for name, value in (shares | {"friction_share": 128}).items():
        assert out[name] == pytest.approx(value / 511)
    assert out["largest_side_stress_share"] == pytest.approx(3 / 12)  # the start of the test does not count


def test_a_solid_block_without_any_edge_can_be_crushed_with_contact():
    """Alone, and together with a cell that has edges. The two must not disturb each other."""
    settings = CrushSettings(strain=0.02, speed=5e-3, fast=False)
    alone = Crush([block(3)], PLASTIC, settings).run()[0]
    both = Crush([block(3), pixel_mesh(random_cell(0, 16).shape.solid, np.ones(2))], PLASTIC, settings).run()
    assert [r.outcome for r in (alone, *both)] == ["completed"] * 3 and alone.history["contact"].max() == 0
    assert np.array_equal(alone.history["stress_MPa"], both[0].history["stress_MPa"])


def test_the_stress_inside_a_solid_block_is_the_stress_outside():
    r = crush(block(4), PLASTIC, strain=0.1, contact=False, speed=2e-3)
    load = r.history["stress_MPa"][-1] / (1 + r.history["side_strain"][-1])  # force divided by the present width
    assert r.stress.shape == (16, 4) and np.allclose(r.stress[:, 1], -load, rtol=2e-3)
    assert np.abs(r.stress[:, [0, 3]]).max() < 5e-3 * load


def test_plates_feel_the_same_stress_as_a_wide_block():
    """The cell is twice as wide as high, so a mix-up of its two sides would show."""
    mesh = pixel_mesh(np.ones((8, 4), bool), np.array([2.0, 1.0]), plates=True)
    r = crush(mesh, PLASTIC, strain=0.05, side="fixed", speed=1e-3, friction=0.0)
    late = r.history["strain"] > 0.02
    for name in ("top_MPa", "bottom_MPa"):
        assert np.allclose(r.history[name][late], r.history["stress_MPa"][late], rtol=5e-3)


# ---- one small run that must never change by accident -------------------

FROZEN = {
    "stress_MPa": [8.814078271, 9.046368301, 9.604972619, 10.42850675, 10.32066143, 14.59310105],
    "side_strain": 0.005984950744,
    "work": 2.927304253,
    "stored": 2.885623134,
    "guard": 0.003878489628,
    "contact": 0.005291293983,
    "damped": 0.007083664064,
    "friction": 0.02536260019,
    "side_lost": 5.427302631e-06,
    "gap": 0.7649532833,
    "plastic_strain": 79.67873626,
}


def test_a_frozen_run_never_changes_by_accident():
    """A small cell that bends, touches itself and rubs. Its stored numbers came from this program itself.

    So this test does not say that the numbers are right. It only makes sure that nobody changes them without noticing.
    A wanted change needs new numbers here, and an entry in project/DECISIONS.md.
    """
    cell = Design("small", random_cell(6, quarter=10).shape, np.diag([1.0, 1.2]))
    options = {"across": 2, "cells": [1, 1], "strain": 0.3, "speed": 4e-3}
    r = NativeCrush().run(cell, Recipe.load("crush-cell-2d"), PLASTIC, Budget(600), **options)
    stress = np.interp([0.05, 0.1, 0.15, 0.2, 0.25, 0.29], r.history["strain"], r.history["stress_MPa"])
    assert np.allclose(stress, FROZEN["stress_MPa"], rtol=1e-6)
    for name in list(FROZEN)[1:-1]:
        assert r.history[name][-1] == pytest.approx(FROZEN[name], rel=1e-5), name
    assert r.final_shape["plastic_strain"].sum() == pytest.approx(FROZEN["plastic_strain"], rel=1e-6)


def test_rubber_is_squeezed_as_slowly_as_its_walls_need():
    """Sound is much faster in rubber than a wave in a thin bar. The loading speed must follow the bar, not the sound."""
    recipe = Recipe.load("crush-cell-2d")
    assert pace(PLASTIC, recipe.settings) == 1.0  # exactly, so that no result for the plastic changes
    ahead = [np.sqrt(m.side_restrained_MPa / m.small_strain[0]) for m in (PLASTIC, RUBBER)]  # sound against the bar
    assert ahead == pytest.approx([1.267, 4.263], abs=1e-3)
    assert pace(RUBBER, recipe.settings) == pytest.approx(ahead[0] / ahead[1])
    assert pace(RUBBER, {}) == 1.0  # a recipe without this rule keeps its own speed
    one = Design("solid", Grid(np.ones((4, 4), bool)), np.eye(2))
    r = NativeCrush().run(one, recipe, RUBBER, strain=0.002, cells=[1, 1], outline="pixels")
    assert r.settings["speed"] == pytest.approx(recipe.settings["speed"] * ahead[0] / ahead[1])
    assert r.settings["damping"] == pytest.approx(recipe.settings["damping"] * ahead[0] / ahead[1])


def test_a_long_run_tells_how_far_it_is(monkeypatch):
    from metareferee.core.progress import listening
    from metareferee.engines.native import crush as module

    monkeypatch.setattr(module, "TELL_EVERY", 0.0)
    heard: list[str] = []
    with listening(heard.append):
        crush(block(2), PLASTIC, strain=0.02, contact=False)
    assert len(heard) > 2 and all("the goal is 2%. Time left: " in text for text in heard)
    shares = [float(text.split("%")[0]) for text in heard]
    assert shares == sorted(shares) and shares[-1] >= 1
    assert heard[-1].endswith("Time left: less than a minute.")  # the whole run takes a second
    count = len(heard)
    crush(block(2), PLASTIC, strain=0.02, contact=False)
    assert len(heard) == count  # silent again


def test_times_are_told_in_words():
    from metareferee.core.progress import roughly

    assert [roughly(s) for s in (5, 60, 1500, 9000)] == [
        "less than a minute",
        "about 1 minute",
        "about 25 minutes",
        "about 2.5 hours",
    ]


def test_a_block_that_falls_apart_gets_a_reason():
    """One cell of these slanted bands is in one piece, but a block of 2 x 2 cells holds two bands that can slide."""
    r = NativeCrush().run(
        family_cell("symmetric", 3086), Recipe.load("crush-cell-2d-rough"), Material.load("house-plastic-1")
    )
    assert r.outcome == "failed" and "slide past each other" in r.reason and not r.history
