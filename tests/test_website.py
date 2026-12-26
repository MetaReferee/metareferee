"""The website: it is built from files of the project, works without other servers, and has no dead links."""

import json
import pathlib
import re
import sys
from html.parser import HTMLParser

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "website"))
import build  # noqa: E402


class Page(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.open, self.links, self.loads, self.ids, self.words = [], [], [], [], []
        self.feed(text)
        assert self.open == []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag not in ("meta", "link", "input", "br", "img"):
            self.open.append(tag)
        self.links += [a["href"]] if tag == "a" and "href" in a else []
        self.loads += [a[k] for k in ("src", "href") if k in a and tag in ("script", "link", "img")]
        self.ids += [a["id"]] if "id" in a else []

    def handle_startendtag(self, tag, attrs):
        a = dict(attrs)
        self.ids += [a["id"]] if "id" in a else []

    def handle_endtag(self, tag):
        assert self.open.pop() == tag

    def handle_data(self, data):
        self.words.append(data)


def score(name, errors, **more):
    e = np.array(errors, float)
    about = {"name": name, "summary": "A made-up method.", "paper": "https://example.org/a?b=1&c=2",
             "code": "javascript:alert(1)"}  # fmt: skip
    return {
        "method": about, "submitted_by": "test", "training": {"data": "none", "simulations": 1234},
        "targets": "made-up", "tries": 10, "recipe": "crush-cell-2d 0.7", "material": "house-plastic-1", "quick": False,
        "capped_error": float(e.mean()), "capped_error_range": [float(e.mean() - 0.02), float(e.mean() + 0.02)],
        "median_error": float(np.median(e)), "share_below_10_percent": float((e < 0.1).mean()),
        "best": {f"t{k}": {"error": float(v)} for k, v in enumerate(e)},
    } | more  # fmt: skip


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    folder = tmp_path_factory.mktemp("site")
    rng = np.random.default_rng(1)
    good = rng.uniform(0.05, 0.2, 60)
    results = folder / "results"
    results.mkdir()
    for k, r in enumerate((score("Clearly best", good), score("Second <b>", good + 0.1), score("Third", good + 0.1 + rng.normal(0, 0.05, 60)),
                           score("Quick", good, quick=True))):  # fmt: skip
        (results / f"{k}.score.json").write_text(json.dumps(r))
    for name, error, more in (("Sure <i>", 0.05, {"ranges": {"found_share": 0.88}, "best_tenth_found": 0.75,
                                                  "seconds_per_cell": 0.6}), ("Only a curve", 0.4, {})):  # fmt: skip
        r = {"method": {"name": name, "summary": "Looks at pictures.", "code": "javascript:alert(2)"}, "cells": 80,
             "set": "made-up cells", "recipe": "crush-cell-2d 0.9", "material": "house-plastic-1", "median_error": error,
             "capped_error": error, "capped_error_range": [error - 0.01, error + 0.01]} | more  # fmt: skip
        (results / f"{error}.forecast.json").write_text(json.dumps(r))
    build.build(folder / "full", results)
    build.build(folder / "empty", folder / "nothing")
    return folder


@pytest.mark.parametrize("name", ["index.html", "scoreboards.html", "lattices.html", "guess.html", "own.html"])
@pytest.mark.parametrize("state", ["full", "empty"])
def test_every_page_is_complete(site, state, name):
    text = (site / state / name).read_text(encoding="utf-8")
    p = Page(text)
    assert len(p.ids) == len(set(p.ids)) and "nan" not in " ".join(p.words).lower().split()
    for load in p.loads:  # nothing comes from other servers
        assert not re.match(r"\w+:|//", load) and (site / state / load).is_file()
    for link in p.links:
        if link.startswith(build.FILES):
            assert (ROOT / link.removeprefix(build.FILES + "/")).exists(), link
        elif not link.startswith("https://"):
            assert (site / state / link).is_file(), link


def test_methods_that_cannot_be_separated_share_a_rank(site):
    text = (site / "full/scoreboards.html").read_text(encoding="utf-8")
    ranks = re.findall(r"<tr><td>([^<]*)</td><td>([^<]*)", text)
    assert [r for r, _ in ranks] == ["1", "2 to 3", "2 to 3"] and ranks[0][1].strip() == "Clearly best"
    assert "Second &lt;b&gt;" in text and "Quick" not in text and "1,234" in text


def test_forecasts_have_their_own_table(site):
    """The better method comes first. A method without ranges says so."""
    text = (site / "full" / "scoreboards.html").read_text(encoding="utf-8")
    part = text[text.index("Forecasts</h1>") :]
    first, second = part.index("Sure &lt;i&gt;"), part.index("Only a curve")
    assert first < second and "made-up cells, 80 cells" in part and "88%" in part[first:second] and "75%" in part
    assert part[second:].count(">none<") == 3 and "0.6 s" in part
    assert "Forecasts" not in (site / "empty" / "scoreboards.html").read_text(encoding="utf-8")


def test_only_ordinary_links_reach_the_page(site):
    text = (site / "full/scoreboards.html").read_text(encoding="utf-8")
    assert '<a href="https://example.org/a?b=1&amp;c=2">paper</a>' in text and "javascript:" not in text


def test_the_first_state_of_the_lattice_needs_no_script(site):
    film = json.loads((ROOT / "website/film.json").read_text(encoding="utf-8"))
    text = (site / "empty/index.html").read_text(encoding="utf-8")
    stress = np.interp(
        build.START, np.linspace(0, film["curve"]["strain"], len(film["curve"]["stress"])), film["curve"]["stress"]
    )
    assert f'<dd id="stress">{stress:.2f} MPa</dd>' in text
    assert text.count("<use ") == 9 and film["frames"][-1]["strain"] == pytest.approx(0.6, abs=0.01)
    for frame in film["frames"]:  # every hole keeps its number of points, so shapes can be mixed
        assert [len(h) for h in frame["holes"]] == [len(h) for h in film["frames"][0]["holes"]]
        assert all(len(b) == len(h) // 2 for b, h in zip(frame["bent"], frame["holes"]))


def test_lattices_are_drawn_from_the_tables(site):
    text = (site / "empty/lattices.html").read_text(encoding="utf-8")
    assert "Strength" in text and "octet" in text and text.count("<polyline") > 10
