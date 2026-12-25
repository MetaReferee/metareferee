"""Track B: the stress at which lattices buckle, against theory and between both methods."""

import json

import numpy as np
import pytest

from metareferee.cards.page import card_page
from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, struts_from_list
from metareferee.engines.frames import Frame
from metareferee.engines.stability import BeamStability, SheetStability, summary, waves
from metareferee.geometry.library import random_cell, textbook, unit_struts
from metareferee.metrics.stiffness import along
from metareferee.tracks import references, run_track
from metareferee.tracks.references import best_textbook

RECIPE, PLASTIC = Recipe.load("stability"), Material.load("house-plastic-1")


@pytest.mark.parametrize("engine", [BeamStability(), SheetStability()])
def test_the_reference_cases_pass(engine):
    cases = engine.self_test()
    assert cases and all(c.ok for c in cases), cases


def test_all_waves_are_different_patterns():
    assert len(waves([1, 2, 4, 8], 2, 64)) == 34 + 4 and len(waves([1, 2], 3, 64)) == 8 + 13
    found = waves([1, 2, 3, 4, 8], 3, 64)
    keys = {tuple(x % 1 for x in q) for q in found}
    assert len(keys) == len(found) and not any(any(q) and tuple(-x % 1 for x in q) in keys - {q} for q in keys)


def test_the_summary_names_the_first_pattern_and_the_blocks():
    from fractions import Fraction as F

    strains = {(F(0), F(0)): 0.4, (F(1, 2), F(0)): 0.2, (F(1, 3), F(1, 3)): 0.1, (F(0), F(1, 64)): 0.3}
    s = summary(strains, 10.0, [1, 2, 3])
    assert s["buckling_strain"] == 0.1 and s["buckling_MPa"] == 1.0 and s["pattern_cells"] == [3, 3]
    assert s["block_buckling_MPa"] == [4.0, 2.0, 1.0]


@pytest.mark.parametrize("name", ["honeycomb", "square", "triangle", "octet", "kelvin", "body-centred-edges"])
def test_the_squeezed_frame_has_free_sides(name):
    """The same stiffness as in Track L, for lattices whose load runs along a direction of symmetry."""
    from metareferee.engines.beams import lattice_stiffness

    struts, cell = unit_struts(name, 0.02)
    d = struts.dim
    f = Frame(struts, cell, 1.0 if d == 3 else 1 / (1 - 0.3**2), 0.3, parts=2)  # a plane wall cannot become wider
    load = np.eye(d)[-1]
    strain, stress = f.squeezed(load)
    c = lattice_stiffness(struts, cell, 1.0, 0.3, beams="slender")
    n = 3 if d == 3 else 2
    side = np.linalg.solve(c[: n - 1, : n - 1], c[: n - 1, n - 1])
    assert stress == pytest.approx(c[n - 1, n - 1] - c[n - 1, : n - 1] @ side, rel=1e-6)
    if d == 3 and name != "kelvin":
        assert stress == pytest.approx(along(c, load), rel=1e-6)
    assert np.diag(strain)[-1] == pytest.approx(-1) and np.diag(strain)[:-1] == pytest.approx(side, rel=1e-6)


def test_the_highest_stress_of_a_bent_wall():
    """A square grid under a stretch carries P/A. A grid under shear also bends: the stress follows from both."""
    r, struts_cell = 0.03, unit_struts("square", 0.03)
    f = Frame(*struts_cell, 2.0, 0.3, parts=2)
    assert f.highest_stress(np.diag([0.0, -1e-3])) == pytest.approx(2e-3, rel=1e-9)
    # sideways load F on each wall end: moment F L / 2; the shear strain g gives F = 12 E I g / (2 L^2) for equal walls
    g, inertia = 1e-3, (2 * r) ** 3 / 12
    moment = 6 * 2.0 * inertia * g / 2 * 2 / 2
    strain = np.array([[0, g / 2], [g / 2, 0]])
    assert f.highest_stress(strain) == pytest.approx(moment * r / inertia, rel=1e-6)
    s = struts_from_list([[0, 0, 0]], [(0, 0, (1, 0, 0)), (0, 0, (0, 1, 0)), (0, 0, (0, 0, 1))], 0.05)
    cube = Frame(s, np.eye(3), 1.0, 0.3, parts=2)
    assert cube.highest_stress(np.diag([0, 0, -1.0])) == pytest.approx(1.0, rel=1e-9)


def test_the_solid_yields_where_the_stress_is_highest():
    """In a straight wall under pure pressure the yield strain is that of the solid in plane strain."""
    d = textbook("square", radius_mm=0.1, cell_mm=1.0)
    r = SheetStability().run(d, RECIPE, PLASTIC, across=4)
    e, nu = PLASTIC.small_strain
    expected = PLASTIC.hardening[0][0] / (e / (1 - nu**2) * np.sqrt(1 - nu + nu**2))
    assert 0.75 * expected < r.health["yield_strain"] < expected  # the joints concentrate the stress a little


def test_both_methods_agree_for_thin_walls():
    d = textbook("honeycomb", radius_mm=0.012, cell_mm=np.sqrt(3))
    card, raw = run_track("B", d, material="unit-elastic")
    assert card.verdict == "scored" and [r.engine for r in raw] == ["sheet-stability"] * 2 + ["beam-stability"]
    assert card.uncertainty["method_difference"] < 0.12 and card.uncertainty["mesh_difference"] < 0.05
    assert "yield_strain" not in card.results and card.results["first"] == "buckling"


def test_a_card_for_a_plane_cell(monkeypatch):
    monkeypatch.setattr(references, "table", lambda name: {"rows": [
        {"lattice": "a", "plane": True, "material": "house-plastic-1", "density": 0.05, "strength_MPa": 0.01},
        {"lattice": "a", "plane": True, "material": "house-plastic-1", "density": 0.20, "strength_MPa": 0.64}]})  # fmt: skip
    d = textbook("square", density=0.1, cell_mm=1.0)
    card, raw = run_track("B", d, quick=True)
    r = card.results
    assert card.verdict == "scored" and len(raw) == 2 and r["pattern_cells"] == [1, 64]
    assert r["first"] == "buckling" and r["strength_MPa"] == r["buckling_MPa"] < r["yield_MPa"]
    rho = r["relative_density"]
    assert r["best_textbook"] == "a" and r["share_of_best_textbook"] == pytest.approx(
        r["strength_MPa"] / (0.01 * (rho / 0.05) ** 3), rel=1e-6
    )
    assert any("a single cell would miss this pattern" in t for t in card.notes)
    page = card_page(card, raw, d)
    assert "Strength divided by that of the best textbook lattice" in page and "What comes first" in page
    thick = run_track("B", textbook("square", density=0.5, cell_mm=1.0), quick=True)[0]
    assert thick.results["first"] == "yielding" and any("before the walls could buckle" in t for t in thick.notes)


def test_cards_for_struts_in_space():
    card, raw = run_track("B", textbook("octet", density=0.02))
    assert card.verdict == "scored" and [r.engine for r in raw] == ["beam-stability"]
    assert card.uncertainty["numerical"] == pytest.approx(2 / raw[0].health["smallest_length_over_diameter"])
    card, _ = run_track("B", textbook("octet", density=0.3))
    assert card.verdict == "unresolved" and "too thick" in card.reasons[0]
    card, raw = run_track("B", textbook("gyroid", density=0.2))
    assert card.verdict == "failed" and "list of struts" in card.reasons[0] and not raw


def test_a_design_without_any_resistance():
    s = struts_from_list([[0.5, 0], [0.5, 0.5]], [(0, 1, (0, 0)), (1, 0, (0, 1)), (0, 0, (1, 0))], 0.02)
    bent = struts_from_list([[0, 0]], [(0, 0, (1, 0)), (0, 0, (0, 1))], 0.02)
    ok = BeamStability().run(Design("bars", bent, np.eye(2), load_direction=(0, 1)), RECIPE, PLASTIC)
    assert ok.ok
    assert BeamStability().run(Design("columns", s, np.eye(2), load_direction=(0, 1)), RECIPE, PLASTIC).ok
    r = SheetStability().run(random_cell(1), Recipe.load("stiffness"), PLASTIC)
    assert r.outcome == "unsupported" and "only looks for buckling" in r.reason


def test_between_two_densities_the_yardstick_follows_a_power(monkeypatch):
    rows = [{"lattice": n, "plane": True, "material": "m", "density": x, "v": a * x**p}
            for n, a, p in (("thin", 5.0, 2.0), ("thick", 40.0, 4.0)) for x in (0.1, 0.2, 0.4)]  # fmt: skip
    monkeypatch.setattr(references, "table", lambda name: {"rows": rows})
    find = lambda x: best_textbook("t", "m", "v", x, plane=True)  # noqa: E731
    assert find(0.15).lattice == "thin" and find(0.15).value == pytest.approx(5 * 0.15**2)
    assert find(0.38).lattice == "thick" and find(0.38).value == pytest.approx(40 * 0.38**4)
    assert find(0.09) is None and find(0.41) is None
    assert best_textbook("t", "other", "v", 0.2, plane=True) is None


def test_a_table_only_counts_for_its_own_recipe(monkeypatch, tmp_path):
    folder = tmp_path / "data/references"
    folder.mkdir(parents=True)
    monkeypatch.setattr(references.resources, "files", lambda name: tmp_path)
    for code, usable in ((RECIPE.fingerprint, True), ("sha256:other", False)):
        (folder / "stability.json").write_text(json.dumps({"recipe_fingerprint": code, "rows": []}))
        references.table.cache_clear()
        assert (references.table("stability") is not None) == usable
    assert references.table("stiffness") is None
    references.table.cache_clear()
