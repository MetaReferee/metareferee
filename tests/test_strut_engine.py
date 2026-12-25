"""Crushing of lattices made of struts: exact answers, energy, contact, and the way from the recipe to the card."""

import ctypes

import numpy as np
import pytest

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Grid, struts_from_list
from metareferee.defects import tiled
from metareferee.engines.beams import lattice_stiffness
from metareferee.engines.frames import Frame, first_pattern
from metareferee.engines.interface import get_engine
from metareferee.engines.native import struts
from metareferee.engines.native.lattice import StrutCrushing, standing
from metareferee.engines.native.struts import (
    StrutCrush,
    StrutSettings,
    crush_struts,
    flat_section,
    highest_frequency,
    round_section,
)
from metareferee.errors import RefereeError, UnsupportedError
from metareferee.geometry.library import textbook
from metareferee.geometry.struts import normalise, share_inside_others
from metareferee.tracks import run_track

pytestmark = pytest.mark.skipif(struts.library() is None, reason="there is no C compiler here")
PLASTIC, RUBBER = Material.load("house-plastic-1"), Material.load("house-rubber-1")
ELASTIC = Material("test", "elastic", "test", youngs_MPa=1000.0, poisson=0.3)
SLOW = {"speed": 4e-5, "strain": 0.002, "bow": 0.0, "contact": False, "rigid": 0.0}


def slope(result):
    h = result.history
    k = (h["strain"] > 5e-4) & (h["strain"] < 1.8e-3)
    return np.polyfit(h["strain"][k], h["stress_MPa"][k], 1)[0]


def test_the_engine_passes_its_own_reference_cases():
    for case in StrutCrushing().self_test():
        assert case.ok, case


def test_cross_sections_have_the_right_area_and_stiffness():
    for section, inertia in ((round_section(), 1 / 4), (flat_section(), 1 / 3)):
        y, z, share = section
        assert share.sum() == pytest.approx(1)
        assert (share * y**2).sum() == pytest.approx(inertia)
        assert abs((share * y).sum()) < 1e-12 and abs((share * z).sum()) < 1e-12
    y, z, share = round_section()
    assert (share * z**2).sum() == pytest.approx(1 / 4)
    angle = np.linspace(0, np.pi, 720, endpoint=False)[:, None]  # moment at which the whole section yields
    moment = (share * np.abs(y * np.cos(angle) + z * np.sin(angle))).sum(1) / (4 / (3 * np.pi))
    assert np.abs(moment - 1).max() < 0.017 and moment.mean() == pytest.approx(1, abs=2e-4)


@pytest.mark.parametrize("name", ["octet", "body-centred", "simple-cubic", "kelvin"])
def test_the_first_stiffness_is_that_of_the_beam_method(name):
    d = textbook(name, density=0.03, cell_mm=1.0)
    c = lattice_stiffness(d.shape, np.eye(3), ELASTIC.youngs_MPa, ELASTIC.poisson)
    expected = 1 / np.linalg.inv(c)[2, 2]
    # slender beams without shear here, and with shear there
    assert slope(crush_struts(d.shape, np.ones(3), ELASTIC, **SLOW)) == pytest.approx(
        expected, rel=0.08 if name == "kelvin" else 0.01
    )


def test_a_rubber_strut_follows_the_law_of_the_solid():
    """Straight struts along the load: force from the strain energy c1 (I1 - 3) + c2 (I1 - 3)^2 at constant volume."""
    d = textbook("simple-cubic", density=0.2, cell_mm=1.0)
    h = crush_struts(d.shape, np.ones(3), RUBBER, strain=0.12, speed=1e-3, bow=0.0, contact=False, rigid=0.0).history
    for strain in (0.02, 0.05, 0.1):
        k = 1 - strain
        push = -2 * (RUBBER.c1_MPa + 2 * RUBBER.c2_MPa * (k**2 + 2 / k - 3)) * (k - k**-2)
        area = np.pi * d.shape.radius_mm[0] ** 2
        assert np.interp(strain, h["strain"], h["stress_MPa"]) == pytest.approx(push * area, rel=2e-3)


def test_hinges_in_a_honeycomb_give_the_textbook_strength():
    """Gibson and Ashby: 2/3 (t/l)^2 times the yield stress; a wall that cannot widen yields 2/sqrt(3) times later."""
    hard = Material("test", "plastic", "test", youngs_MPa=5e3, poisson=0.3, hardening=((10.0, 0.0), (10.0, 1.0)))
    d = textbook("honeycomb", density=0.05, cell_mm=1.0)
    size = np.diag(d.cell_mm)
    h = crush_struts(d.shape, size, hard, strain=0.05, speed=2e-4, bow=0.0, contact=False, rigid=0.0).history
    length = np.linalg.norm(d.shape.vectors_mm(d.cell_mm), axis=1).max()
    expected = 2 / np.sqrt(3) * 2 / 3 * (2 * d.shape.radius_mm[0] / length) ** 2 * 10
    assert np.interp(0.04, h["strain"], h["stress_MPa"]) == pytest.approx(expected, rel=0.03)


def test_stiff_joints_make_a_lattice_stiffer():
    d = textbook("body-centred", density=0.05, cell_mm=1.0)
    values = [slope(crush_struts(d.shape, np.ones(3), ELASTIC, **SLOW | {"rigid": r})) for r in (0.0, 0.5, 1.0)]
    assert values[0] < 0.9 * values[1] < 0.9**2 * values[2]


def test_the_energy_account_closes_and_the_result_is_calm():
    b = tiled(textbook("body-centred", density=0.06, cell_mm=1.0), (2, 2, 2))
    r = crush_struts(b.shape, np.diag(b.cell_mm), PLASTIC, strain=0.5, speed=4e-3, rigid=0.5)
    assert r.outcome == "completed" and r.history["strain"][-1] == pytest.approx(0.5, abs=1e-3)
    assert r.health["energy_account_error"] < 1e-3 and r.health["motion_energy_share"] < 0.01
    assert abs(r.history["side_stress_MPa"]).max() < 0.05 * r.history["stress_MPa"].max()
    assert share_inside_others(r.shape) == 0


def test_the_time_step_is_as_long_as_possible_but_safe():
    d = textbook("octet", density=0.06, cell_mm=1.0)
    rules = {"strain": 0.004, "speed": 2e-3, "contact": False, "rigid": 1.0}
    assert crush_struts(d.shape, np.ones(3), ELASTIC, step=0.97, **rules).outcome == "completed"
    wild = crush_struts(d.shape, np.ones(3), ELASTIC, step=1.06, **rules)
    assert (
        wild.outcome == "failed" or wild.health.get("motion_energy_share", 1) > 0.1 or wild.history["motion"].max() > 1
    )


def test_the_highest_frequency_of_a_single_bar():
    """A bar with half of its mass at each end swings with twice the speed of sound divided by its length."""
    nodes, vector, arm = np.array([[0, 1]]), np.array([[0.3, 0.4, 1.2]]), np.zeros((1, 2, 3))
    mass, length = np.full(2, 0.5 * 0.01 * 1.3), 1.3  # density 1, cross-section 0.01
    w = highest_frequency(nodes, vector, arm, np.array([[4.0 * 0.01, 1e-9, 1e-9]]), mass, np.ones(2))
    assert w == pytest.approx(2 * 2.0 / length, rel=1e-3)
    # stiff arms along the bar change nothing for stretching; an arm to the side turns the node
    w = highest_frequency(nodes, vector, arm + vector, np.array([[4.0 * 0.01, 1e-9, 1e-9]]), mass, np.ones(2))
    assert w == pytest.approx(2 * 2.0 / length, rel=1e-3)
    side = np.array([1.2, 0.0, -0.3]) / np.hypot(1.2, 0.3)
    across = np.cross(vector[0] / length, side)
    arm = np.stack([np.stack([0.2 * side, 0.2 * side])])
    w2 = highest_frequency(nodes, vector, arm, np.array([[4.0 * 0.01, 1e-9, 1e-9]]), mass, np.full(2, 1e-4))
    k, a = 4.0 * 0.01 / length, 0.2 * np.linalg.norm(across)
    assert w2 == pytest.approx(np.sqrt(2 * k * (1 / mass[0] + a**2 / 1e-4)), rel=1e-3)


def test_crossed_bars_carry_nothing_until_they_touch():
    """Two layers of bars, half a block apart, meet when the block has lost a fifth of its height."""
    pile = struts_from_list([[0, 0, 0.25], [0, 0, 0.75]], [(0, 0, (1, 0, 0)), (1, 1, (0, 1, 0))], 0.2)
    h = crush_struts(pile, np.ones(3), PLASTIC, strain=0.3, speed=2e-3, bow=0.0, rigid=0.0).history
    stress = np.interp([0.15, 0.195, 0.25, 0.28], h["strain"], h["stress_MPa"])
    assert np.abs(stress[:2]).max() < 1e-6 and stress[3] > stress[2] > 0.1


def test_friction_between_two_bars_holds_until_its_share_of_the_push():
    """Two crossed bars lie on each other. The upper one is pushed along the lower one."""
    pile = struts_from_list([[0, 0, 0.25], [0, 0, 0.75]], [(0, 0, (1, 0, 0)), (1, 1, (0, 1, 0))], 0.1)
    crush = StrutCrush(pile, np.ones(3), ELASTIC, StrutSettings(bow=0.0, rigid=0.0, friction=0.4, side="fixed"))
    x, before, f = (crush.kept[k].reshape(-1, 3) for k in ("x", "xo", "f"))
    upper = x[:, 2] > 0.5
    x[upper, 2] -= 0.5 - 0.95 * 0.2  # both radii together are 0.2
    x[upper, 0] += 1 / 12  # they cross in the middle of two elements
    x[~upper, 1] += 1 / 12
    crush._pairs()

    def push(way):
        before[:] = x
        x[upper, 0] += way
        f[:] = 0
        crush.forces(ctypes.byref(crush.c))
        return f[upper].sum(0)[[0, 2]]

    load, tiny = push(0.0)[1], 1e-6
    one = push(tiny)[0]
    assert load > 0 and one < 0 and push(tiny)[0] == pytest.approx(2 * one)
    crush._pairs()  # a new search for contacts forgets nothing
    assert push(tiny)[0] == pytest.approx(3 * one) and push(-3 * tiny)[0] == pytest.approx(0, abs=1e-9)
    assert crush.c.rubbed == 0 and push(0.01)[0] == pytest.approx(-0.4 * load) and crush.c.rubbed > 0
    # on the way back, the friction first lets go and then holds in the other direction
    assert push(-0.005)[0] == pytest.approx(-0.4 * load + 0.005 * crush.c.k)
    assert push(-0.015)[0] == pytest.approx(0.4 * load)


def test_struts_inside_of_each_other_are_noticed():
    def shape(gap_before, gap_now):
        def nodes(gap):
            return np.array([[-1.0, 0, 0], [1, 0, 0], [0, -1, gap], [0, 1, gap]])

        return {"elements": np.array([[0, 1], [2, 3]]), "element_shift": np.zeros((2, 3)),
                "element_strut": np.array([0, 1]), "radius_mm": np.full(2, 0.2),
                "nodes_mm": nodes(gap_now), "size_mm": np.full(3, 9.0),
                "nodes_at_start_mm": nodes(gap_before), "size_at_start_mm": np.full(3, 9.0)}  # fmt: skip

    assert share_inside_others(shape(1.0, 0.41)) == 0
    assert share_inside_others(shape(1.0, 0.35)) == 0  # a calculation of contact allows a little
    assert share_inside_others(shape(1.0, 0.1)) == pytest.approx(1 / 3)
    assert share_inside_others(shape(0.1, 0.1)) == 0  # a joint


@pytest.mark.parametrize(
    ("name", "density", "cells"),
    [("octet", 0.05, (2, 2, 2)), ("simple-cubic", 0.02, (2, 2, 2)), ("square", 0.1, (2, 2))],
)
def test_a_block_buckles_where_the_waves_say(name, density, cells):
    d = textbook(name, density=density, cell_mm=1.0)
    b, load = tiled(d, cells), np.eye(d.dim)[-1]
    p = first_pattern(b.shape, np.diag(b.cell_mm), 1000.0, 0.3, seed=3)
    f = Frame(d.shape, d.cell_mm, 1000.0, 0.3, parts=6)
    strain, stress = f.squeezed(load)
    lowest = min(f.buckling(f.forces(strain), np.array(q) / 2) for q in np.ndindex(*(2,) * d.dim))
    assert p.strain == pytest.approx(lowest, rel=1e-5) and p.stress == pytest.approx(lowest * stress, rel=1e-5)
    assert np.linalg.norm(p.moves, axis=2).max() == pytest.approx(1)
    ends, s = {}, normalise(b.shape)  # all struts of a joint move it alike
    for k, (i, j) in enumerate(zip(s.start, s.end)):
        for joint, share in ((i, 0.0), (j, 1.0)):
            assert ends.setdefault(joint, p.along(k, np.array([share]))) == pytest.approx(p.along(k, np.array([share])))


def test_the_free_swing_of_the_pattern_is_that_of_the_frame():
    """In a cubic grid, the slowest pattern is a sway of whole layers against each other."""
    b = tiled(textbook("simple-cubic", density=0.02, cell_mm=1.0), (2, 2, 2))
    p = first_pattern(b.shape, np.diag(b.cell_mm), 1000.0, 0.3)
    f = Frame(b.shape, b.cell_mm, 1000.0, 0.3, parts=6)
    slow = f.frequencies(np.zeros(3), 12)
    assert 2 * np.pi / p.period == pytest.approx(slow[slow > 1e-3 * slow[-1]][0], rel=0.03)


def test_the_flaw_has_the_size_of_the_recipe():
    d = textbook("octet", density=0.05, cell_mm=1.0)
    thick, size = 2 * float(d.shape.radius_mm[0]), np.ones(3)
    pattern = first_pattern(d.shape, size, 1000.0, 0.3)
    perfect, bowed, both = (
        StrutCrush(d.shape, size, ELASTIC, StrutSettings(bow=a), pattern=p).x0
        for a, p in ((0.0, None), (0.1, None), (0.0, pattern))
    )
    joints = len(d.shape.nodes_fraction)
    assert np.linalg.norm(bowed - perfect, axis=1).max() == pytest.approx(0.1 * thick, rel=1e-6)
    assert np.abs(bowed - perfect)[:joints].max() == 0
    assert np.linalg.norm(both - perfect, axis=1).max() == pytest.approx(0.05 * thick, rel=0.05)
    assert np.abs(both - perfect)[:joints].max() > 0


def test_a_lattice_can_be_loaded_along_any_edge():
    d = textbook("body-centred", density=0.05, cell_mm=1.0)
    long = Design("long", d.shape, np.diag([1.0, 1.2, 1.5]), load_direction=(1.0, 0, 0))
    up = standing(long)
    assert np.diag(up.cell_mm) == pytest.approx([1.2, 1.5, 1.0]) and up.load_direction == (0.0, 0.0, 1.0)
    recipe = Recipe.load("crush-struts-3d")
    options = {"cells": [1, 1, 1], "strain": 0.05, "speed": 4e-3, "along": 6}
    a = StrutCrushing().run(long, recipe, PLASTIC, **options)
    b = StrutCrushing().run(up, recipe, PLASTIC, **options)
    assert a.outcome == b.outcome == "completed"
    assert a.history["stress_MPa"] == pytest.approx(b.history["stress_MPa"], rel=1e-6)
    with pytest.raises(UnsupportedError, match="edge"):
        standing(Design("skew", d.shape, np.eye(3), load_direction=(1.0, 1.0, 0)))


def test_from_a_lattice_to_its_card():
    r = Recipe.load("crush-struts-3d")
    changes = {
        "cells": [1, 1, 1],
        "strain": 0.3,
        "speed": 4e-3,
        "elements_along_strut": [5, 7],
        "swings_before_buckling": 1,
    }
    recipe = Recipe(**{**r.__dict__, "settings": {**r.settings, **changes}})
    card, raw = run_track("C", textbook("body-centred", density=0.05, cell_mm=5.0), recipe=recipe)
    assert [x.settings["along"] for x in raw] == [7, 5] and raw[0].engine == "strut-crush"
    assert card.verdict == "scored", card.reasons
    assert card.results["relative_density"] == pytest.approx(0.05)
    assert card.uncertainty["mesh_difference"] < 0.05 and card.results["buckling_MPa"] > 0
    assert any("No second engine" in n for n in card.notes)
    thick, _ = run_track("C", textbook("kelvin", density=0.1, cell_mm=5.0), recipe=recipe, quick=True)
    assert thick.verdict == "unresolved" and any("diameters" in t for t in thick.reasons)


def test_what_the_engine_cannot_do():
    engine, recipe = get_engine("strut-crush"), Recipe.load("crush-struts-3d")
    d = textbook("octet", density=0.05)
    pixels = Design("pixels", Grid(np.ones((4, 4, 4), bool)), np.eye(3))
    assert not engine.supports(pixels, recipe).ok
    assert not engine.supports(d, Recipe.load("stiffness")).ok
    assert not engine.supports(d, Recipe.load("replica-r1")).ok
    assert "right angles" in engine.supports(Design("s", d.shape, np.eye(3) + 0.1), recipe).reason
    cross = struts_from_list(
        [[0, 0, 0], [0.5, 0.5, 0.5]], [(0, 0, (1, 1, 0)), (0, 0, (1, -1, 0)), (0, 1, (0, 0, 0))], 0.02
    )
    assert "common joint" in engine.supports(Design("cross", cross, np.eye(3)), recipe).reason
    assert engine.run(pixels, recipe, PLASTIC).outcome == "unsupported"
    with pytest.raises(RefereeError, match="free"):
        crush_struts(d.shape, np.ones(3), PLASTIC, side="loose")


def test_without_a_compiler_there_is_a_clear_message(monkeypatch):
    monkeypatch.setattr(struts, "library", lambda: None)
    r = StrutCrushing().run(textbook("octet", density=0.05), Recipe.load("crush-struts-3d"), PLASTIC)
    assert r.outcome == "failed" and "compiler" in r.reason


def test_a_run_can_be_stopped_early():
    d = textbook("octet", density=0.05, cell_mm=1.0)
    r = StrutCrush(d.shape, np.ones(3), PLASTIC, StrutSettings(speed=1e-5)).run(seconds=0.2)
    assert r.outcome == "stopped_early" and len(r.history["strain"]) > 0
