"""Tracks E and T and whole submissions, with an engine that returns ready-made curves."""

import json

import numpy as np
import pytest

from metareferee import submission
from metareferee.cards.page import card_page
from metareferee.cli import main
from metareferee.core.cards_in import Recipe, TargetSet
from metareferee.core.design import Design, Grid
from metareferee.core.result import RawResult
from metareferee.engines.native.engine import NativeCrush
from metareferee.errors import FileError, RefereeError
from metareferee.geometry.library import textbook
from metareferee.metrics.curves import curve_error
from metareferee.tracks import references, run_track
from metareferee.tracks.target import compare, run_target


def plateau(level, end=0.45, strain=0.6):
    x = np.linspace(0, strain, 121)
    return x, level * np.interp(x, [0, 0.02, end, 0.6], [0, 1, 1, 8])


class MadeUp(NativeCrush):
    """The stress level is one hundred times the square of the density, and the wall is one tenth too stiff if coarse."""

    def run(self, design, recipe, material, budget=None, **options):
        s = design.shape
        share = s.solid.mean() if isinstance(s, Grid) else 1 - (1 - 2 * s.radius_mm[0]) ** 2
        x, y = plateau(100 * share**2)
        r = RawResult("d", recipe.fingerprint, self.name, "1", "completed", history={"strain": x, "stress_MPa": y})
        r.health = {"solid_share": share, "elements_across_wall": options["across"], "motion_energy_share": 0.0}
        r.health |= {"energy_account_error": 0.0, "buckling_MPa": 1e9}
        r.settings = {"across": options["across"]}
        return r


@pytest.fixture(autouse=True)
def made_up(monkeypatch):
    monkeypatch.setattr("metareferee.tracks.crushing._second_engine", lambda: None)
    monkeypatch.setattr("metareferee.tracks.crushing.get_engine", lambda name: MadeUp())
    monkeypatch.setattr("metareferee.tracks.crushing.look_for_longer_patterns", lambda *a: None)


def square(share):
    return textbook("square", radius_mm=(1 - np.sqrt(1 - share)) / 2, cell_mm=1.0)


# ---- Track E ------------------------------------------------------------


def yardstick(monkeypatch, value):
    rows = [{"lattice": "honeycomb", "plane": True, "material": "house-plastic-1", "density": d,
             "useful_energy_MPa": value * d**2} for d in (0.1, 0.5)]  # fmt: skip
    monkeypatch.setattr(references, "table", lambda name: {"rows": rows} if name == "crush-cell-2d" else None)


def test_energy_is_compared_with_the_best_textbook_lattice(monkeypatch):
    yardstick(monkeypatch, 40.0)
    d = square(0.2)
    card, raw = run_track("E", d)
    r = card.results
    assert card.verdict == "scored" and card.recipe["track"] == "E" and card.recipe["name"] == "energy-cell-2d"
    assert card.recipe["fingerprint"] == Recipe.load("energy-cell-2d").fingerprint
    x, y = plateau(4.0)
    assert r["second_end"] == pytest.approx(0.45, abs=0.01)
    assert r["useful_energy_MPa"] == pytest.approx(
        np.trapezoid(y[x <= r["second_end"]], x[x <= r["second_end"]]), rel=0.02
    )
    assert r["energy_share"] == pytest.approx(r["useful_energy_MPa"] / (40 * 0.2**2), rel=1e-6)
    assert r["best_textbook"] == "honeycomb" and any("Track E is experimental" in t for t in card.notes)
    assert "Useful energy divided by that of the best textbook lattice" in card_page(card, raw, d)
    assert not any("A ranking only takes" in t for t in card.notes)


def test_a_density_outside_of_the_ranking(monkeypatch):
    yardstick(monkeypatch, 40.0)
    card, _ = run_track("E", square(0.25))
    assert any(
        "The relative density is 25.0%. A ranking only takes designs with 10%, 20%, 30%." in t for t in card.notes
    )
    assert "energy_share" in card.results
    card, _ = run_track("E", square(0.06))
    assert "energy_share" not in card.results and any("No textbook lattice" in t for t in card.notes)


def test_if_the_holes_stay_open_the_whole_test_counts(monkeypatch):
    yardstick(monkeypatch, 10.0)

    class Endless(MadeUp):
        end = 0.6

        def run(self, *a, **k):
            r = super().run(*a, **k)
            r.history["stress_MPa"] = np.interp(r.history["strain"], [0, 0.02, 0.6], [0, 1, 1])
            keep = r.history["strain"] <= self.end + 1e-9
            r.history = {k: v[keep] for k, v in r.history.items()}
            return r

    monkeypatch.setattr("metareferee.tracks.crushing.get_engine", lambda name: Endless())
    card, _ = run_track("E", square(0.2))
    assert card.verdict == "scored" and any("still open at a strain of 60%" in t for t in card.notes)
    assert card.results["useful_energy_MPa"] == pytest.approx(0.59, rel=1e-3)
    assert card.results["energy_share"] == pytest.approx(0.59 / 0.4, rel=0.01)
    monkeypatch.setattr(Endless, "end", 0.5)
    card, _ = run_track("E", square(0.2))
    assert card.verdict == "unresolved" and "energy is not known" in card.reasons[-1]


def test_track_e_needs_the_right_version_of_the_crushing_test():
    r = Recipe.load("energy-cell-2d")
    old = Recipe(
        **{**r.__dict__, "settings": {**r.settings, "crushing": {"recipe": "crush-cell-2d", "version": "0.1"}}}
    )
    with pytest.raises(RefereeError, match=r"needs version 0\.1"):
        run_track("E", square(0.2), recipe=old)


# ---- Track T ------------------------------------------------------------


def target_file(folder, **changes):
    x = np.linspace(0, 0.4, 41)
    curves = {"low": 4.0, "high": 16.0, "wish": 9.0}
    data = {"schema": "metareferee/target-set/1", "name": "test-set", "track": "T", "public": True,
            "recipe": "crush-cell-2d", "recipe_version": Recipe.load("crush-cell-2d").version,
            "material": "house-plastic-1", "strain": x.tolist(),
            "targets": [{"name": n, "kind": "wish" if n == "wish" else "cell",
                         "stress_MPa": np.interp(x, *plateau(v)).tolist()} for n, v in curves.items()]}  # fmt: skip
    path = folder / "targets.json"
    path.write_text(json.dumps(data | changes))
    return path


def test_a_design_against_a_target(tmp_path):
    targets = TargetSet.load(target_file(tmp_path))
    card, raw = run_target(square(0.2), targets, "low")
    assert card.recipe["track"] == "T" and card.results["target"] == "test-set/low"
    assert card.results["curve_error"] == pytest.approx(0, abs=1e-9)
    card, raw = run_target(square(0.2), targets, "high", quick=True)
    r = card.results
    assert r["curve_error"] == pytest.approx(0.75) and r["shape_error"] == pytest.approx(0, abs=1e-6)
    assert r["best_scale"] == pytest.approx(4) and len(raw) == 1
    assert "Best scaling of the stress" in card_page(card, raw)
    with pytest.raises(RefereeError, match="no target called"):
        run_target(square(0.2), targets, "other")
    other = TargetSet.load(target_file(tmp_path, recipe_version="0.1"))
    with pytest.raises(RefereeError, match=r"made with version 0\.1"):
        run_target(square(0.2), other, "low")


def test_a_test_that_ended_early_keeps_its_last_stress(tmp_path):
    targets = TargetSet.load(target_file(tmp_path))
    x = np.linspace(0, 0.2, 21)
    got = compare(x, np.full(21, 4.0), targets, "low")
    own = np.full(41, 4.0)
    assert got["curve_error"] == pytest.approx(curve_error(own, targets.curves["low"]))


@pytest.mark.parametrize(
    "changes, words",
    [
        ({"strain": [0.1, 0.2, 0.3]}, "one stress for each strain"),
        (
            {"targets": [{"name": "a", "kind": "cell", "stress_MPa": [0, 1, 2]}] * 2, "strain": [0, 0.1, 0.2]},
            "same name",
        ),
        ({"name": "../evil"}, "does not follow"),
    ],
)
def test_wrong_target_sets_are_refused(tmp_path, changes, words):
    with pytest.raises(FileError, match=words):
        TargetSet.load(target_file(tmp_path, **changes))
    with pytest.raises(FileError, match="no target set"):
        TargetSet.load("../../secret")


# ---- submissions --------------------------------------------------------


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "designs").mkdir()
    for name, share in (("a", 0.2), ("b", 0.41), ("c", 0.3)):
        square(share).save(tmp_path / f"designs/{name}.json")
    write(tmp_path)
    return tmp_path


def write(folder, **changes):
    data = {"schema": "metareferee/submission/1", "method": {"name": "Test", "summary": "Three squares."},
            "submitted_by": "somebody", "targets": "test-set", "tries": 10,
            "training": {"data": "none", "simulations": 0},
            "designs": {"low": ["designs/b.json", "designs/a.json"], "high": ["designs/b.json"]}}  # fmt: skip
    (folder / "submission.json").write_text(json.dumps(data | changes))
    target_file(folder)
    return folder


def test_a_submission_from_the_check_to_the_score(folder, capsys):
    def call(action, *more):
        return main(["submission", action, str(folder), "--targets", str(folder / "targets.json"), *more])

    assert call("check") == 1  # one target has no design
    assert "1 targets have no design, and each counts as an error of 1. First: wish" in capsys.readouterr().out
    assert call("report") == 2 and "3 designs have not been tested yet" in capsys.readouterr().err
    assert call("test", "--part", "1/2") == 0 and len(list((folder / "results").iterdir())) == 2
    before = {p: p.stat().st_mtime_ns for p in (folder / "results").iterdir()}
    assert call("test") == 0 and len(list((folder / "results").iterdir())) == 3
    assert all(p.stat().st_mtime_ns == t for p, t in before.items())  # finished designs are not tested again
    assert call("report") == 0
    text = capsys.readouterr().out
    score = json.loads((folder / "results/score.json").read_text())
    high = abs(0.41**2 / 0.16 - 1)
    assert score["best"]["low"]["error"] == pytest.approx(0, abs=1e-9) and score["best"]["wish"] is None
    assert score["best"]["high"]["error"] == pytest.approx(high)
    assert score["capped_error"] == pytest.approx((0 + high + 1) / 3) and "average capped error" in text
    low, top = score["capped_error_range"]
    assert low < score["capped_error"] < top and score["targets_without_result"] == 1
    assert score["designs"] == {"scored": 3, "unresolved": 0, "rejected": 0, "failed": 0} and not score["quick"]
    assert score["capped_error_by_kind"]["wish"] == 1 and score["share_below_10_percent"] == pytest.approx(2 / 3)


def test_what_a_check_finds(folder):
    targets = TargetSet.load(folder / "targets.json")
    Design("loose", Grid(np.eye(8, dtype=bool)), np.eye(2)).save(folder / "designs/loose.json")
    textbook("octet", density=0.1).save(folder / "designs/space.json")
    (folder / "designs/broken.json").write_text("{")
    names = ["a", "a", "loose", "space", "broken"]
    write(folder, designs={n: [f"designs/{x}.json" for x in names] for n in ("low", "high", "wish")})
    problems = submission.check(submission.read_submission(folder, targets))
    assert len(problems) == 12 and sum("this try is wasted" in p for p in problems) == 3
    assert sum("not a plane cell" in p for p in problems) == 3 and sum("broken.json" in p for p in problems) == 3
    s = submission.read_submission(
        write(folder, designs={"low": ["designs/loose.json", "designs/broken.json"]}), targets
    )
    submission.test(s, folder / "r")
    score = submission.report(s, folder / "r")
    assert score["designs"]["rejected"] == 1 and score["designs"]["failed"] == 1 and score["capped_error"] == 1


@pytest.mark.parametrize(
    "changes, words",
    [
        ({"designs": {"low": ["/etc/passwd"]}}, "inside the folder"),
        ({"designs": {"low": ["../other.json"]}}, "inside the folder"),
        ({"designs": {"low": ["designs/none.json"]}}, "does not exist"),
        ({"designs": {"unknown": []}}, "does not belong to the set"),
        ({"tries": 1, "designs": {"low": ["designs/a.json", "designs/b.json"]}}, "only 1 are announced"),
        ({"tries": 7}, "does not follow the published format"),
        ({"targets": "another"}, "belongs to the targets 'another'"),
    ],
)
def test_unsafe_or_wrong_submissions_are_refused(folder, changes, words):
    targets = TargetSet.load(folder / "targets.json")
    write(folder, **changes)
    with pytest.raises(FileError, match=words):
        submission.read_submission(folder, targets)


def test_a_link_that_leads_out_of_the_folder_is_refused(folder, tmp_path_factory):
    secret = tmp_path_factory.mktemp("other") / "secret.json"
    square(0.2).save(secret)
    (folder / "designs/link.json").symlink_to(secret)
    write(folder, designs={"low": ["designs/link.json"]})
    with pytest.raises(FileError, match="inside the folder"):
        submission.read_submission(folder, TargetSet.load(folder / "targets.json"))
