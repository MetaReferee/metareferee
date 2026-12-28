"""Track C from the design to the card, with small and coarse models."""

import numpy as np
import pytest

from metareferee.cards.page import DOUBTS, FIGURES, card_page
from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Grid
from metareferee.core.result import RawResult
from metareferee.engines.interface import Budget
from metareferee.engines.native.engine import NativeCrush, as_reported, cell_mesh, upright, wall_thickness
from metareferee.errors import UnsupportedError
from metareferee.geometry.library import random_cell, textbook
from metareferee.metrics.energy import energy_figures
from metareferee.tracks import run_track
from metareferee.tracks.crushing import _too_much_motion, curve, distance, jumps, lost_by_speed, slow_enough


@pytest.fixture(scope="module")
def recipe():
    """The official recipe with one cell, coarse meshes and a short, fast test."""
    r = Recipe.load("crush-cell-2d")
    changes = {
        "cells": [1, 1],
        "strain": 0.12,
        "elements_across_wall": [4, 5],
        "speed": 4e-3,
        "smallest_element": 0.02,
        "elements_along_cell": 10,
    }
    return Recipe(**{**r.__dict__, "settings": {**r.settings, **changes}})


def test_the_engine_passes_its_own_reference_cases():
    cases = NativeCrush().self_test()
    assert len(cases) == 10 and [c.name for c in cases if not c.ok] == []


def test_from_design_to_card(recipe, monkeypatch):
    monkeypatch.setattr("metareferee.tracks.crushing._second_engine", lambda: None)
    card, raw = run_track("C", textbook("honeycomb", density=0.3, cell_mm=1.0), recipe=recipe)
    assert len(raw) == 2 and {r.outcome for r in raw} == {"completed"}
    assert len(card.results["stress_MPa"]) == 101 and card.results["strain_reached"] == pytest.approx(0.12, abs=1e-3)
    assert card.results["relative_density"] == pytest.approx(0.27, abs=0.03)  # overlaps at the joints count once
    assert 0 < card.uncertainty["mesh_difference"] < 0.3
    assert any("Only one engine" in t for t in card.notes) and any("experimental" in t for t in card.notes)
    assert not any("counts as 1 MPa" in t for t in card.notes)  # the plastic has its real stiffness
    raw[0].history["motion"][:] = 1e9
    assert raw[0].health["energy_account_error"] < 1e-3


def test_a_wall_that_is_too_thin_for_the_mesh_is_never_scored(recipe, monkeypatch):
    """Two equal meshes would agree perfectly and pretend a precision that does not exist."""
    monkeypatch.setattr("metareferee.tracks.crushing._second_engine", NativeCrush)  # stands in for another engine
    rough = Recipe(**{**recipe.__dict__, "settings": {**recipe.settings, "strain": 0.03, "smallest_element": 0.05}})
    card, raw = run_track("C", textbook("square", density=0.3, cell_mm=1.0), recipe=rough)
    assert len(raw) == 2 and "elements thick instead of 4" in " ".join(card.reasons)
    assert card.verdict == "unresolved"


def test_two_engines_are_compared(recipe, monkeypatch):
    class Copy(NativeCrush):
        name = "fedoo-crush"

        def run(self, *a, **options):
            r = super().run(*a, **options)
            r.engine, r.history["stress_MPa"] = self.name, 1.3 * r.history["stress_MPa"]
            r.log = ["Something odd happened.", "Something odd happened."]
            return r

    monkeypatch.setattr("metareferee.tracks.crushing._second_engine", Copy)
    longer = Recipe(**{**recipe.__dict__, "settings": {**recipe.settings, "strain": 0.42}})
    card, raw = run_track("C", textbook("square", density=0.3, cell_mm=1.0), recipe=longer)
    assert [r.engine for r in raw] == ["native-crush", "native-crush", "fedoo-crush"]
    assert card.uncertainty["plateau_difference"] == pytest.approx(0.3, abs=1e-6)
    assert card.uncertainty["first_peak_difference"] == pytest.approx(0.3, abs=1e-6)
    assert any("do not rely on it" in t for t in card.notes)
    assert card.notes.count("Remark of the engine fedoo-crush: Something odd happened.") == 1
    assert not any("came only to a strain" in t for t in card.notes)  # both engines went to the end
    assert card.uncertainty["engine_difference"] == pytest.approx(0.3, abs=1e-6)
    assert card.verdict == "unresolved" and any("engines disagree" in t for t in card.reasons)


class MadeUp(NativeCrush):
    """Returns ready-made curves at once. The coarse mesh is too stiff by `error`, and finer ones have less error."""

    error = 0.0

    def run(self, design, recipe, material, budget=None, **options):
        across = options["across"]
        x = np.linspace(0, 0.6, 121)
        stress = np.interp(x, [0, 0.02, 0.45, 0.6], [0, 1, 1, 8]) * (1 + self.error * (4 / across) ** 2)
        history = {"strain": x, "stress_MPa": stress}
        health = {"solid_share": 0.2, "elements_across_wall": across, "motion_energy_share": 0.0}
        health |= {"energy_account_error": 0.0, "buckling_MPa": 0.7}
        r = RawResult("d", recipe.fingerprint, self.name, "1", "completed", history=history, health=health)
        r.settings = {"across": across}
        return r


@pytest.mark.parametrize("error, meshes", [(0.02, [6, 4]), (0.5, [9, 6, 4])])
def test_a_third_mesh_is_only_used_when_the_first_two_differ(monkeypatch, error, meshes):
    monkeypatch.setattr("metareferee.tracks.crushing._second_engine", lambda: None)
    monkeypatch.setattr("metareferee.tracks.crushing.get_engine", lambda name: MadeUp())
    monkeypatch.setattr(MadeUp, "error", error)
    card, raw = run_track("C", textbook("square", density=0.2, cell_mm=1.0))
    assert [r.settings["across"] for r in raw] == meshes
    assert card.results["strain_reached"] == 0.6
    quick, _ = run_track("C", textbook("square", density=0.2, cell_mm=1.0), quick=True)
    assert quick.verdict == "scored"  # the wall is exactly as many elements thick as the recipe asks for


@pytest.mark.parametrize(
    "sizes, meshes", [({4: 500, 6: 500, 9: 900}, [9, 6, 4]), ({4: 500, 6: 500, 9: 500}, [9, 6, 4])]
)
def test_two_runs_on_the_same_mesh_do_not_confirm_each_other(monkeypatch, sizes, meshes):
    """A narrow gap can force the coarser mesh to the size of the finer one. An older version then saw no doubt at all."""

    class Forced(MadeUp):
        def run(self, design, recipe, material, budget=None, **options):
            r = super().run(design, recipe, material, budget, **options)
            r.health["elements"] = sizes[options["across"]]
            return r

    monkeypatch.setattr("metareferee.tracks.crushing._second_engine", lambda: None)
    monkeypatch.setattr("metareferee.tracks.crushing.get_engine", lambda name: Forced())
    monkeypatch.setattr(MadeUp, "error", 0.05)
    card, raw = run_track("C", textbook("square", density=0.2, cell_mm=1.0))
    assert [r.settings["across"] for r in raw] == meshes
    warned = any("Only one mesh" in note for note in card.notes)
    if sizes[9] == 900:  # the finest mesh is compared with the one before it
        assert 0.005 < card.uncertainty["mesh_difference"] < 0.02 and not warned
    else:
        assert "mesh_difference" not in card.uncertainty and warned


def test_the_page_draws_the_curve_and_names_every_figure(monkeypatch):
    """The points of the curve once filled a row of the table, which pushed all other numbers out of sight."""
    monkeypatch.setattr("metareferee.tracks.crushing._second_engine", MadeUp)
    monkeypatch.setattr("metareferee.tracks.crushing.get_engine", lambda name: MadeUp())
    design = textbook("square", density=0.2, cell_mm=1.0)
    card, raw = run_track("C", design)
    page = card_page(card, raw, design)
    cells = [c.split("</td>")[0] for c in page.split("<td")[1:]]
    assert max(len(c) for c in cells) < 1500 and page.count("<polyline") == 2
    assert "own engine (native-crush)" in page and "squeezed away)</text>" in page
    drawn = {"strain", "stress_MPa"}
    assert set(card.results) - set(FIGURES) == drawn and set(card.uncertainty) <= set(DOUBTS)
    assert all(FIGURES[name][0] in page for name in card.results if name not in drawn)


@pytest.mark.parametrize("name, long", [("square", True), ("honeycomb", False)])
def test_the_card_warns_if_a_large_part_would_buckle_earlier(monkeypatch, name, long):
    """The columns of a square grid lean in long waves, which do not fit into the tested block of 2 x 2 cells."""
    monkeypatch.setattr("metareferee.tracks.crushing._second_engine", lambda: None)
    monkeypatch.setattr("metareferee.tracks.crushing.get_engine", lambda _: MadeUp())
    card, _ = run_track("C", textbook(name, density=0.15, cell_mm=1.0), quick=True)
    assert any("A large part may be weaker" in t for t in card.notes) == long
    assert card.results["pattern_cells"] == ([1, 8] if long else [1, 1])
    ratio = card.results["buckling_MPa"] / card.results["buckling_in_block_MPa"]
    assert ratio == pytest.approx(0.64 if long else 1.0, abs=0.02)


def test_walls_that_pass_through_each_other_make_a_card_unresolved(monkeypatch):
    """This is how an engine that misses a contact is caught, even if both curves agree."""
    square = np.array([[0.0, 0.0], [0.5, 0], [0.5, 0.5], [0, 0.5]])

    class Ghost(MadeUp):
        name, away = "fedoo-crush", 0.6

        def run(self, *a, **options):
            r = super().run(*a, **options)
            r.engine = self.name
            nodes = np.concatenate([square, square + np.array([self.away, 0])])
            r.final_shape = {"nodes_mm": nodes, "quads": np.arange(8).reshape(2, 4)}
            r.final_shape |= {"shift": np.zeros((2, 4, 2), int), "size_mm": np.array([2.0, 1.0])}
            return r

    monkeypatch.setattr("metareferee.tracks.crushing._second_engine", Ghost)
    monkeypatch.setattr("metareferee.tracks.crushing.get_engine", lambda name: MadeUp())
    design = textbook("square", density=0.2, cell_mm=1.0)
    good, _ = run_track("C", design)
    assert good.engines[-1]["health"]["overlap_share"] == 0 and good.verdict == "scored"
    monkeypatch.setattr(Ghost, "away", 0.4)  # both squares overlap by a fifth of their width, which may be a rounding
    good, _ = run_track("C", design)
    assert good.engines[-1]["health"]["overlap_share"] == 0 and good.verdict == "scored"
    monkeypatch.setattr(Ghost, "away", 0.2)
    bad, _ = run_track("C", design)
    assert bad.engines[-1]["health"]["overlap_share"] == pytest.approx(0.3, abs=0.04)
    assert bad.verdict == "unresolved" and "fedoo-crush, walls passed through each other" in " ".join(bad.reasons)
    alone = Recipe.load("crush-cell-2d")
    alone = Recipe(**{**alone.__dict__, "settings": {**alone.settings, "copies": False}})
    free, _ = run_track("C", design, recipe=alone)  # here, a cell may grow into its neighbours
    assert free.verdict == "scored"


def test_a_first_peak_above_the_buckling_stress_is_pointed_out(monkeypatch):
    """The made-up curve has no peak at first, and then one that is far above the theory of 0.7 MPa."""
    monkeypatch.setattr("metareferee.tracks.crushing._second_engine", lambda: None)
    monkeypatch.setattr("metareferee.tracks.crushing.get_engine", lambda name: MadeUp())
    words = "times as high as the stress"
    card, _ = run_track("C", textbook("square", density=0.2, cell_mm=1.0))
    assert not any(words in t for t in card.notes)
    usual = MadeUp.run

    def with_peak(self, *a, **k):
        r = usual(self, *a, **k)
        r.history["stress_MPa"] = r.history["stress_MPa"] + 0.5 * np.exp(-(((r.history["strain"] - 0.03) / 0.01) ** 2))
        return r

    monkeypatch.setattr(MadeUp, "run", with_peak)
    card, _ = run_track("C", textbook("square", density=0.2, cell_mm=1.0))
    assert any(words in t and "2.1 times" in t for t in card.notes)


def test_the_card_of_a_brick_test_states_the_error_that_is_left(monkeypatch):
    """The error of small bricks falls with the square of their size. So two meshes tell where endless ones would end."""
    strain, true = np.linspace(0, 0.5, 201), 1 + np.linspace(0, 1, 201)

    def run(self, design, recipe, material, budget=None, bricks=5, **options):
        health = {"solid_share": 0.2, "elements": bricks**3, "brick_mm": 1 / bricks, "motion_energy_share": 0.0}
        health |= {"energy_account_error": 0.0, "overlap_share": 0.0}
        stress = true * (1 + 1.25 / bricks**2) * np.minimum(strain / 0.02, 1)
        return RawResult(
            "test",
            "test",
            "solid-crush",
            "0",
            "completed",
            history={"strain": strain, "stress_MPa": stress},
            health=health,
        )

    monkeypatch.setattr("metareferee.engines.native.bodies.SolidCrushing.run", run)
    card, raw = run_track(
        "C", textbook("body-centred", density=0.2, cell_mm=1.0), recipe=Recipe.load("crush-solids-3d")
    )
    assert len(raw) == 2 and card.verdict != "failed"
    assert card.uncertainty["mesh_difference"] == pytest.approx(1.25 * (1 / 16 - 1 / 25) / 1.05, rel=0.02)
    assert card.uncertainty["expected_error"] == card.uncertainty["numerical"] == pytest.approx(0.05 / 1.05, rel=0.02)
    assert any("endlessly small bricks" in note for note in card.notes)


def test_the_distance_does_not_depend_on_the_unit_of_the_stress():
    x = np.linspace(0, 0.6, 601)
    one = np.minimum(x / 0.02, 1.0) + 300 * np.maximum(x - 0.4, 0) ** 2
    other = np.minimum(x / 0.02, 1.0) + 300 * np.maximum(x - 0.42, 0) ** 2
    found = []
    for unit in (0.01, 1.0, 100.0):
        a, b = (
            RawResult("d", "r", "e", "1", "completed", history={"strain": x, "stress_MPa": unit * s})
            for s in (one, other)
        )
        found.append(distance(b, a, 2))
    assert found[0] == pytest.approx(found[1], rel=1e-9) and found[2] == pytest.approx(found[1], rel=1e-9)


def test_rubber_is_a_second_material_with_its_own_card(recipe):
    card, raw = run_track(
        "C", textbook("honeycomb", density=0.3, cell_mm=1.0), recipe=recipe, material="house-rubber-1", quick=True
    )
    assert len(raw) == 1 and any("Quick run" in t for t in card.notes)
    assert card.material == "house-rubber-1" and card.results["stress_MPa"][-1] > 0
    with pytest.raises(UnsupportedError, match="does not use the material"):
        run_track("C", textbook("honeycomb", density=0.3), recipe=recipe, material="unit-elastic")


def test_a_cell_that_no_engine_can_crush_gets_a_reason():
    """The engine for solids in space needs a cell with right angles."""
    solid = np.ones((8, 8, 8), bool)
    solid[2:6, 2:6] = solid[:, 2:6, 2:6] = solid[2:6, :, 2:6] = False
    slanted = np.array([[10.0, 0, 0], [3.0, 10.0, 0], [0, 0, 10.0]])
    card, raw = run_track("C", Design("slanted", Grid(solid), slanted), quick=True)
    assert card.verdict == "failed" and "right angles" in card.reasons[0] and raw[0].outcome == "unsupported"


def test_the_load_direction_turns_the_cell():
    """Pressing a cell along its first direction is the same as pressing the turned cell along its second one."""
    solid = random_cell(1, 16).shape.solid[:, :24]
    size = np.diag([2.0, 1.5])
    a = upright(Design("a", Grid(solid), size, load_direction=(1.0, 0.0)))
    assert np.array_equal(a.shape.solid, solid.T) and np.allclose(a.cell_mm, np.diag([1.5, 2.0]))
    b = textbook("re-entrant", density=0.2, cell_mm=1.0)
    turned = upright(Design("b", b.shape, b.cell_mm, load_direction=(1.0, 0.0)))
    assert np.allclose(np.diag(turned.cell_mm), np.diag(b.cell_mm)[::-1])
    assert wall_thickness(turned) == wall_thickness(b)
    assert turned.load_direction == a.load_direction == (0.0, 1.0)
    with pytest.raises(UnsupportedError, match="edge of the cell"):
        upright(Design("c", b.shape, b.cell_mm, load_direction=(1.0, 1.0)))


def test_the_mesh_follows_the_recipe():
    rules = Recipe.load("crush-cell-2d").settings
    design = textbook("honeycomb", density=0.2, cell_mm=10.0)
    rules = {**rules, "elements_along_cell": 10}
    mesh, facts = cell_mesh(design, rules, 4)
    assert facts["elements_across_wall"] == pytest.approx(4) and facts["wall_mm"] == pytest.approx(1.0)
    assert np.allclose(mesh.size, 2 * np.diag(design.cell_mm)) and mesh.pieces() == 1
    perfect, _ = cell_mesh(design, {**rules, "flaw": {"share_of_wall": 0, "seed": 0}}, 4)
    assert np.linalg.norm(mesh.nodes - perfect.nodes, axis=1).max() == pytest.approx(0.01, rel=1e-6)


def test_the_distance_ignores_the_steep_end():
    x = np.linspace(0, 0.6, 601)
    level = np.minimum(x / 0.02, 1.0)
    steep = level + 300 * np.maximum(x - 0.4, 0) ** 2
    late = level + 300 * np.maximum(x - 0.42, 0) ** 2  # the holes close a little later
    a, b = (RawResult("d", "r", "e", "1", "completed", history={"strain": x, "stress_MPa": s}) for s in (steep, late))
    assert 0 < distance(b, a, 2) < distance(b, a, 3) < distance(b, a, 100)
    assert distance(b, a, 2) < 0.12
    assert curve(a)[0][0] == 0


def test_a_high_first_peak_does_not_end_the_comparison():
    """Thin walls resist strongly until they buckle. The curve behind the peak must still be compared."""
    x = np.linspace(0, 0.6, 601)
    peak = np.interp(x, [0, 0.01, 0.02, 0.45, 0.5, 0.6], [0, 5, 1, 1, 3, 30])
    lower = np.where(x > 0.015, 0.8 * peak, peak)
    a, b = (RawResult("d", "r", "e", "1", "completed", history={"strain": x, "stress_MPa": s}) for s in (peak, lower))
    level = energy_figures(x, peak).second_average_MPa
    assert peak[10] > 2 * level > peak[400]
    assert 0.05 < distance(b, a, 2) < 0.2


def test_the_card_says_how_far_the_second_engine_came(recipe, monkeypatch):
    class Short(NativeCrush):
        name = "fedoo-crush"

        def run(self, *a, **options):
            r = super().run(*a, **{**options, "strain": 0.05})
            r.engine = self.name
            return r

    monkeypatch.setattr("metareferee.tracks.crushing._second_engine", Short)
    card, _ = run_track("C", textbook("square", density=0.3, cell_mm=1.0), recipe=recipe)
    assert any("came only to a strain of 5.0%" in t and "no second engine confirms" in t for t in card.notes)


def test_the_engine_refuses_what_it_cannot_do(recipe):
    engine, plastic = NativeCrush(), Material.load("house-plastic-1")
    solid = random_cell(0, 16)
    for periodic in ((True, False), (False, True)):
        strip = Design("strip", solid.shape, solid.cell_mm, periodic=periodic)
        assert "repeats in every direction" in engine.supports(strip, recipe).reason
    slanted = Design("slanted", solid.shape, np.array([[1.0, 0.0], [0.2, 1.0]]))
    assert "right angles" in engine.supports(slanted, recipe).reason
    assert "only crushes" in engine.supports(solid, Recipe.load("stiffness")).reason
    short = engine.run(solid, recipe, plastic, Budget(seconds=1e-3), across=4)
    assert short.outcome == "stopped_early" and "time limit" in short.reason


def test_thick_walls_still_get_enough_elements():
    """The holes between thick walls can be narrow, so the number of elements along the cell counts as well."""
    rules, design = Recipe.load("crush-cell-2d").settings, textbook("square", density=0.6, cell_mm=10.0)
    sizes = [cell_mesh(design, {**rules, "cells": [1, 1]}, across)[1]["element_mm"] for across in (4, 6, 9)]
    assert sizes == pytest.approx([10 / 80 * 6 / 4, 10 / 80, 10 / 80 * 6 / 9])


def test_a_mesh_that_would_cut_a_wall_becomes_finer(recipe, monkeypatch):
    """This cell has a very narrow connection. With the usual size, the coarse mesh would fall into two parts."""
    monkeypatch.setattr("metareferee.tracks.crushing._second_engine", lambda: None)
    changes = {"elements_across_wall": [4, 6], "strain": 0.02, "smallest_element": 0.004, "outline": "smooth"}
    rough = Recipe(**{**recipe.__dict__, "settings": {**recipe.settings, **changes}})
    card, raw = run_track("C", random_cell(107), recipe=rough)
    across = [r.health["elements_across_wall"] for r in raw]
    assert len(raw) == 2 and across == pytest.approx([6, 6], abs=0.5)  # instead of 6 and 4
    assert all(r.outcome == "completed" for r in raw) and card.results["stress_MPa"][-1] > 1


def test_a_snap_is_named_as_such(recipe, monkeypatch):
    """A thin re-entrant cell snaps to a new shape. The card says where, and does not blame the speed of the test."""
    monkeypatch.setattr("metareferee.tracks.crushing._second_engine", lambda: None)
    changes = {"elements_across_wall": [3, 4], "strain": 0.12, "speed": 2e-3, "elements_along_cell": 20}
    settings = {k: v for k, v in recipe.settings.items() if k != "lost_by_speed"}  # do not slow this test down
    quick = Recipe(**{**recipe.__dict__, "settings": {**settings, **changes}})
    card, raw = run_track("C", textbook("re-entrant", density=0.3, cell_mm=1.0), recipe=quick, quick=True)
    assert raw[0].health["motion_energy_share"] > 0.01
    assert card.verdict == "unresolved" and "snapped to a new shape at a strain of about" in " ".join(card.reasons)


def test_a_recipe_can_keep_the_pixels_or_fix_the_element_size():
    """Replicas of published tests need this. A fixed element size counts more than all other rules."""
    rules = {**Recipe.load("crush-cell-2d").settings, "cells": [1, 1], "flaw": {"share_of_wall": 0, "seed": 0}}
    pixels = random_cell(1, 16)
    mesh, facts = cell_mesh(pixels, {**rules, "outline": "pixels"}, 4)
    assert len(mesh.quads) == pixels.shape.solid.sum() and facts["element_mm"] == pytest.approx(1 / 32)
    struts = textbook("square", density=0.3, cell_mm=1.0)
    with pytest.raises(UnsupportedError, match="Only a pixel design"):
        cell_mesh(struts, {**rules, "outline": "pixels"}, 4)
    assert cell_mesh(struts, {**rules, "element_share": 0.03}, 4)[1]["element_mm"] == pytest.approx(0.03)


class Jumping(MadeUp):
    """The cell jumps twice, at 20% and at 40% strain. Together, both jumps last for `lasting` of the test."""

    lasting = 0.0

    def run(self, *a, **options):
        r = super().run(*a, **options)
        x = np.linspace(0, 0.6, 6001)
        stress = np.interp(x, r.history["strain"], r.history["stress_MPa"])
        jump = np.abs(x - 0.2) < self.lasting * 0.6 / 4 + 1e-9
        jump |= np.abs(x - 0.4) < self.lasting * 0.6 / 4 + 1e-9
        motion = np.where(jump, 0.5, 1e-4)
        r.history = {"strain": x, "stress_MPa": stress, "motion": motion, "work": np.ones(len(x))}
        r.health["motion_energy_share"] = 0.5
        return r


@pytest.mark.parametrize("lasting, verdict", [(0.09, "scored"), (0.11, "unresolved")])
def test_a_short_jump_is_allowed_and_its_strain_stands_on_the_card(monkeypatch, lasting, verdict):
    monkeypatch.setattr("metareferee.tracks.crushing._second_engine", lambda: None)
    monkeypatch.setattr("metareferee.tracks.crushing.get_engine", lambda name: Jumping())
    monkeypatch.setattr(Jumping, "lasting", lasting)
    design = textbook("square", density=0.2, cell_mm=1.0)
    card, raw = run_track("C", design)
    assert card.verdict == verdict
    begins = [0.2 - lasting * 0.15, 0.4 - lasting * 0.15]
    assert jumps(raw[0], 0.01) == (pytest.approx(begins, abs=2e-4), pytest.approx(lasting, abs=1e-3))
    if verdict == "scored":
        assert card.results["jump_strains"] == pytest.approx(begins, abs=2e-4)
        assert any("snaps to a new shape at 18.6% and 38.6% strain" in t for t in card.notes)
        assert "Strains at which the cell snaps" in card_page(card, raw, design)
    else:
        assert "stayed in fast motion for 11% of the test" in " ".join(card.reasons)
        assert "jump_strains" not in card.results


@pytest.mark.parametrize("fast, words", [(0.47, "snapped to a new shape"), (0.53, "too fast for a slow test")])
def test_motion_in_more_than_half_of_the_test_means_that_all_of_it_was_too_fast(fast, words):
    x = np.linspace(0.0101, 0.4, 1000)
    motion = np.where(np.arange(1000) >= 1000 * (1 - fast), 0.02, 0.0)
    r = RawResult("d", "r", "one", "1", "completed", history={"strain": x, "motion": motion, "work": np.ones(1000)})
    assert words in _too_much_motion(r, 0.01)


def slowly(lost: np.ndarray, motion: np.ndarray, strain: np.ndarray) -> RawResult:
    """A run that takes in 1 unit of energy for each unit of strain."""
    h = {"strain": strain, "stress_MPa": np.ones(len(strain)), "work": strain.copy(), "motion": motion, "damped": lost}
    return RawResult("soft", "crush-cell-2d", "native-crush", "0", "completed", history=h)


def test_the_loss_by_the_speed_leaves_out_jumps():
    recipe, x = Recipe.load("crush-cell-2d"), np.linspace(0, 0.5, 501)
    still = np.zeros(501)
    assert lost_by_speed(slowly(0.03 * x, still, x), recipe) == pytest.approx(0.03)
    assert slow_enough(slowly(0.015 * x, still, x), recipe, 1e-3) is None
    assert slow_enough(slowly(0.08 * x, still, x), recipe, 1e-3) == pytest.approx(1e-3 * 0.02 / 0.08)
    assert slow_enough(slowly(0.9 * x, still, x), recipe, 1e-3) == pytest.approx(0.05e-3)  # the slowest test
    assert slow_enough(slowly(0.9 * x, still, x), recipe, 0.05e-3) is None  # it cannot become slower
    # a jump at 20% strain sets free a tenth of the work that was done before it
    jump = 0.01 * x + 0.02 * ((x > 0.2) & (x < 0.21)) * (x - 0.2) / 0.01 + 0.02 * (x >= 0.21)
    moves = np.where((x >= 0.199) & (x < 0.215), 0.1 * x, 0)
    r = slowly(jump, moves, x)
    assert lost_by_speed(r, recipe) == pytest.approx(0.01, abs=1e-3) and slow_enough(r, recipe, 1e-3) is None
    # fast motion in a fifth of the test: a jump rings for a fixed time, so a slower test hears it for a shorter part
    long = np.where((x >= 0.2) & (x < 0.3), 0.04 * x, 0)
    assert slow_enough(slowly(0.01 * x, long, x), recipe, 1e-3) == pytest.approx(1e-3 * 0.8 * 0.5, rel=0.05)
    assert lost_by_speed(slowly(jump, still, x), recipe) > 0.1  # the same without fast motion is no jump
    del r.history["damped"]
    assert lost_by_speed(r, recipe) is None and slow_enough(r, recipe, 1e-3) is None  # an engine without speed


def test_a_soft_cell_is_tested_again_more_slowly(monkeypatch):
    """The loss falls with the speed. The second mesh keeps the speed that was found with the first one."""
    speeds, x = [], np.linspace(0, 0.6, 301)

    class Soft(NativeCrush):
        def run(self, design, recipe, material, budget=None, **options):
            speed = options.get("speed", recipe.settings["speed"])
            speeds.append(speed)
            r = slowly(loss * speed / 1e-3 * x, np.zeros(301), x)
            r.settings |= {"across": options["across"]}
            r.health = {"elements_across_wall": options["across"], "solid_share": 0.2, "energy_account_error": 0.0}
            return r

    monkeypatch.setattr("metareferee.tracks.crushing.get_engine", lambda name: Soft())
    monkeypatch.setattr("metareferee.tracks.crushing._second_engine", lambda: None)
    monkeypatch.setattr("metareferee.tracks.crushing.look_for_longer_patterns", lambda *a: None)
    design, recipe = textbook("honeycomb", density=0.2, cell_mm=1.0), Recipe.load("crush-cell-2d")
    for loss, wanted, verdict in ((0.01, [1e-3, 1e-3], "scored"), (0.1, [1e-3, 2e-4, 2e-4], "scored"),
                                  (2.0, [1e-3, 5e-5, 5e-5], "unresolved")):  # fmt: skip
        speeds.clear()
        card, raw = run_track("C", design, recipe=recipe)
        assert speeds == pytest.approx(wanted) and card.verdict == verdict and len(raw) == 2
        assert raw[0].health["lost_by_speed"] == pytest.approx(loss * wanted[-1] / 1e-3)
        assert any("more slowly" in n for n in card.notes) == (len(wanted) == 3)
        assert any("too fast" in why for why in card.reasons) == (verdict == "unresolved")


def test_half_the_speed_loses_half_as_much():
    """The loss is about the amount by which the energy is too high."""
    recipe, cell = Recipe.load("crush-cell-2d"), textbook("honeycomb", density=0.3, cell_mm=1.0)
    options = {"cells": [1, 1], "strain": 0.2, "across": 3, "swings_before_buckling": 0}  # no slow start
    loss, energy = [], []
    for speed in (4e-3, 2e-3):
        r = NativeCrush().run(cell, recipe, Material.load("house-plastic-1"), speed=speed, **options)
        loss.append(lost_by_speed(r, recipe))
        energy.append(r.history["work"][-1])
    assert loss[0] / loss[1] == pytest.approx(2, rel=0.2) and loss[0] > 0.01
    assert 1 < (energy[0] / energy[1] - 1) / (loss[0] - loss[1]) < 2


def test_the_curve_as_an_implicit_solver_reports_it():
    """Such a solver mixes the forces at both ends of a long time step."""
    strain = np.linspace(0, 0.1, 501)
    history = {"strain": strain, "stress_MPa": 1000 * strain, "gap": np.cos(strain), "short": np.zeros(3)}
    told = as_reported(history, earlier_share=0.4, every=0.01, first_from=0.005)
    assert told["strain"] == pytest.approx(np.arange(11) * 0.01)
    assert told["stress_now_MPa"] == pytest.approx(1000 * told["strain"])
    assert told["stress_MPa"][:3] == pytest.approx([0, 10 - 0.4 * 5, 20 - 0.4 * 10])
    assert np.diff(told["stress_MPa"])[2:] == pytest.approx(np.full(8, 10))
    assert told["gap"] == pytest.approx(np.cos(told["strain"])) and "short" not in told
    short = {"strain": np.array([0, 0.004]), "stress_MPa": np.array([0, 1.0])}
    assert as_reported(short, earlier_share=0.4, every=0.01, first_from=0.005) is short


def test_the_replica_reports_like_the_original():
    cell = Design("frame", Grid(np.pad(np.zeros((24, 24), bool), 4, constant_values=True)), np.eye(2))
    recipe = Recipe.load("replica-r1")
    r = NativeCrush().run(cell, recipe, Material.load("house-plastic-1"), element_share=0.03, speed=4e-3)
    assert r.outcome == "completed", r.reason
    assert len(r.history["strain"]) >= 51 and r.history["strain"][50] == pytest.approx(0.2)
    later = r.history["stress_now_MPa"][1:4] / r.history["stress_MPa"][1:4]
    assert (later > 1.1).all()  # the steep start lags behind
    assert r.settings["reported_force"]["every"] == 0.004
