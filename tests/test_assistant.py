"""The desk for AI assistants: without the protocol, and once through the real protocol."""

import asyncio
import sys
import time

import pytest

from metareferee.assistant import TOOLS, TRACKS, Desk, answer
from metareferee.core.cards_in import Recipe
from metareferee.errors import UnsupportedError
from metareferee.geometry.library import textbook


@pytest.fixture(scope="module")
def desk(tmp_path_factory):
    return Desk(tmp_path_factory.mktemp("desk"), minutes=30)


@pytest.fixture(scope="module")
def cards(desk):
    """Two finished quick tests of stiffness."""
    out = []
    for name in ("gyroid", "simple-cubic"):
        r = desk.score_design(textbook(name, density=0.3).to_dict(), "L", wait_seconds=50)
        while r["state"] in ("waiting", "running"):
            time.sleep(0.5)
            r = desk.get_card(r["job"])
        out.append(r)
    return out


def test_all_tracks_have_a_recipe_and_a_main_result(desk):
    got = desk.list_tracks()["tracks"]
    assert set(got) == set(TRACKS) == {"L", "B", "C", "D", "E", "F", "G", "R", "S", "W"}
    for name, about in TRACKS.items():
        assert Recipe.load(about["recipe"]).track == name and got[name]["materials"]


def test_a_finished_test(desk, cards):
    r = cards[0]
    assert r["state"] == "finished" and r["verdict"] == "scored" and r["results"]["limit_share"] > 0.5
    assert "stiffness 0.2 (experimental)" in r["recipe"] and r["page"].endswith(".html") and r["uncertainty"]
    assert "stress_MPa" not in r["results"] and desk.left < 30 * 60
    assert desk.explain_failure(r["job"])["advice"] == ["Nothing failed. The design has a score."]


def test_designs_are_compared_by_the_main_result(desk, cards):
    got = desk.compare_designs([c["job"] for c in reversed(cards)])
    assert [d["name"] for d in got["designs"]] == ["gyroid", "simple-cubic"] and got["main_result"] == "limit_share"
    with pytest.raises(UnsupportedError, match="no job"):
        desk.compare_designs(["unknown"])


def test_bad_designs_are_refused_with_advice(desk):
    loose = {"schema": "metareferee/design/1", "name": "loose", "kind": "voxel", "cell_mm": [[1, 0], [0, 1]]}
    assert answer(desk.score_design, design=loose, track="C")["state"] == "refused"
    two = textbook("square", density=0.2).to_dict()
    two["struts"] = two["struts"][:1]  # only the walls in one direction are left
    got = desk.validate_design(two)
    assert not got["can_be_tested"] and any(f["verdict"] == "fail" for f in got["findings"])
    refused = desk.score_design(two, "C")
    assert refused["state"] == "refused" and refused["reasons"]
    assert answer(desk.score_design, design=textbook("square", density=0.2).to_dict(), track="X")["state"] == "refused"


def test_expensive_tests_are_refused(desk):
    d = textbook("honeycomb", density=0.2, cell_mm=1.0).to_dict()
    cost = desk.estimate_cost(d, "C", quick=False)
    assert cost["minutes"] > desk.estimate_cost(d, "C")["minutes"] > 0.1
    got = desk.score_design(d, "C", quick=False, max_minutes=0.5)
    assert got["state"] == "refused" and "The limit of this call is 0.5 minutes" in got["reasons"][0]
    poor = Desk(desk.folder / "poor", minutes=0.01)
    assert "0 minutes are left" in poor.score_design(textbook("octet", density=0.1).to_dict(), "L")["reasons"][0]


def test_a_test_that_takes_too_long_is_stopped(desk, monkeypatch):
    monkeypatch.setattr(desk, "_guess", lambda *a: -59.9)  # leaves a tenth of a second
    got = desk.score_design(textbook("octet", density=0.1).to_dict(), "L", wait_seconds=20)
    assert got["state"] == "failed" and "was stopped" in got["message"]
    assert "was stopped" in desk.explain_failure(got["job"])["reasons"][0]
    with pytest.raises(UnsupportedError, match="has no card"):
        desk.compare_designs([got["job"]])


def test_an_assistant_cannot_name_a_file(desk, tmp_path):
    """Only built-in names are accepted. A path could lead to a private file, whose content appears in a message."""
    d, secret = textbook("square", density=0.2).to_dict(), tmp_path / "secret.yaml"
    secret.write_text("password: 12345")
    for call in (
        lambda: desk.validate_design(d, printer=str(secret)),
        lambda: desk.estimate_cost(d, "C", material=str(secret)),
        lambda: desk.get_targets(str(secret.with_suffix(".json"))),
    ):
        with pytest.raises(UnsupportedError) as problem:
            call()
        assert "12345" not in str(problem.value) and "Known" in str(problem.value)


def test_waiting_tests_share_one_budget(desk, monkeypatch):
    """The second test was accepted while the first one was still waiting, but no time is left when its turn comes."""
    monkeypatch.setattr(desk, "left", 0.5)
    monkeypatch.setattr(desk, "_guess", lambda *a: 0.1)
    got = desk.score_design(textbook("octet", density=0.1).to_dict(), "L", wait_seconds=5)
    assert got["state"] == "failed" and "used up" in got["message"]


def test_target_sets(desk):
    sets = desk.get_targets()["sets"]
    for name in sets[:1]:
        got = desk.get_targets(name)
        first = next(iter(got["targets"]))
        curve = desk.get_targets(name, first)
        assert len(curve["strain"]) == len(curve["stress_MPa"]) > 10
        with pytest.raises(UnsupportedError, match="no target"):
            desk.get_targets(name, "unknown")


def test_through_the_real_protocol(tmp_path):
    """Start the server as an assistant would, list its tools and call two of them."""
    pytest.importorskip("mcp")
    from mcp import Client
    from mcp.client.stdio import StdioServerParameters

    async def talk():
        command = StdioServerParameters(
            command=sys.executable, args=["-m", "metareferee.cli", "assistant", "--folder", str(tmp_path / "c")]
        )
        async with Client(command) as client:
            tools = (await client.list_tools()).tools
            assert {t.name for t in tools} == set(TOOLS) and all(t.description for t in tools)
            got = await client.call_tool("textbook_design", {"name": "honeycomb", "density": 0.2})
            design = got.structured_content
            checked = await client.call_tool("validate_design", {"design": design})
            wrong = await client.call_tool("textbook_design", {"name": "unknown", "density": 0.2})
            return checked.structured_content, wrong.structured_content

    checked, wrong = asyncio.run(talk())
    assert checked["can_be_tested"] and wrong["state"] == "refused" and "no textbook lattice" in wrong["reasons"][0]
