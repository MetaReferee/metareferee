"""The website: it is built from files of the project, works without other servers, and has no dead links."""

import base64
import gzip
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
        if tag not in ("meta", "link", "source", "input", "br", "img"):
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


@pytest.mark.parametrize(
    "name", ["index.html", "scoreboards.html", "lattices.html", "guess.html", "own.html", "find.html", "space.html"]
)
@pytest.mark.parametrize("state", ["full", "empty"])
def test_every_page_is_complete(site, state, name):
    text = (site / state / name).read_text(encoding="utf-8")
    p = Page(text)
    assert len(p.ids) == len(set(p.ids)) and "nan" not in " ".join(p.words).lower().split()
    for load in p.loads:  # nothing comes from other servers
        assert not re.match(r"\w+:|//", load) and (site / state / load).is_file()
    for link in p.links:
        if link.startswith(build.FILES):
            assert (ROOT / link.removeprefix(build.FILES + "/").split("#")[0]).exists(), link
        elif not link.startswith("https://"):
            assert (site / state / link).is_file(), link


def test_the_first_page_shows_the_comparison_with_prints(site):
    """The numbers come from the table of the study, and there is one dot for each lattice of its main results."""
    text = (site / "full/index.html").read_text(encoding="utf-8")
    part = text[text.index("Does it agree with real tests?") :]
    assert part.count("<circle") == 22 and "in 86% of all pairs" in part and "typically 1.2 times as" in part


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


@pytest.fixture(scope="module")
def collection():
    """The file behind the page "Find a cell", read in the same way as in find.js."""
    raw = gzip.decompress((ROOT / "website/cells.bin").read_bytes())
    size = int.from_bytes(raw[:4], "little")
    head, start = json.loads(raw[4 : 4 + size]), 4 + size
    count = len(head["number"])
    pictures = np.frombuffer(raw, np.uint8, count * 1152, start).reshape(count, 1152)
    stress = np.frombuffer(raw, "<u2", count * 40, start + count * 1152).reshape(count, 40) / 1000
    assert start % 4 == 0 and len(raw) == start + count * (1152 + 80)
    return head, pictures, stress


def test_the_collection_of_cells_is_the_data_set(collection):
    head, pictures, stress = collection
    with np.load(ROOT / "datasets/mr_2d/house-plastic-1.npz", allow_pickle=False) as f:
        assert len(pictures) == len(f["number"]) and head["number"] == f["number"].tolist()
        for k in (0, 1234, 4000):
            assert head["families"][head["family"][k]] == f["family"][k]
            solid = np.unpackbits(f["picture"][k]).reshape(96, 96).astype(bool)
            assert base64.urlsafe_b64encode(pictures[k].tobytes()).decode() == build._packed(solid)  # as in own.html
            assert stress[k, 19] == pytest.approx(np.interp(0.2, f["strain"], f["stress_MPa"][k]), abs=6e-4)


def test_which_wishes_the_collection_can_fulfil(collection):
    """The page says: level lines from 2 MPa on are easy, and two clear steps are hard."""
    stress, percent = collection[2], np.arange(1, 41)

    def closest(wish):
        return np.sqrt(((stress - wish) ** 2).sum(1) / (wish**2).sum()).min()

    level = np.minimum(percent / 4, 1)
    assert all(closest(top * level) < 0.08 for top in (2, 4, 6, 8, 10, 12, 15, 20, 30))
    steps = level * (1 + np.clip((percent - 20) / 4, 0, 1))
    found = [closest(top * steps) for top in (2, 4, 6, 8, 10)]
    assert 0.135 < min(found) and max(found) < 0.225


def shapes_of(raw, film, widest, at):
    """Read one film of space.bin as space.js does: places of all points in every frame, triangles, colours."""
    n, m, frames, corners = (film[k] for k in ("nodes", "points", "frames", "corners"))

    def take(kind, count):
        nonlocal at
        out = np.frombuffer(raw, kind, count, at)
        at += out.nbytes
        return out

    start, steps = take("<u2", 3 * n).reshape(3, n), take("<i2", 3 * n * frames).reshape(frames, 3, n)
    node, triangles = take("<u2", m), take("<u2", corners).reshape(-1, 3)
    cell, colour = take("i1", 3 * m).reshape(m, 3), take("u1", m * frames).reshape(frames, m)
    at += -at % 4
    share = (
        start.astype(float) * 2 / 65535 - 0.5 + np.cumsum(steps.astype(int), 0) * widest / 32767
    )  # share of the block
    places = (share[:, :, node].transpose(0, 2, 1) + cell) * np.array(film["size"])[:, None]
    return places, triangles, colour, at


def test_the_lattices_in_space_can_be_read_and_are_squeezed():
    raw = gzip.decompress((ROOT / "website/space.bin").read_bytes())
    head = json.loads(raw[4 : (at := 4 + int.from_bytes(raw[:4], "little"))])
    assert at % 4 == 0 and [f["name"] for f in build.films()] == list(build.KINDS)
    for film in head["films"]:
        places, triangles, colour, at = shapes_of(raw, film, head["widest"], at)
        size = np.array(film["size"])
        assert film["outcome"] == "completed" and film["density"] == 0.1 and film["frames"] == len(size) == 26
        assert (np.diff(film["strains"]) > 0).all() and film["end"] == pytest.approx(0.5, abs=0.01)
        assert size[-1, 2] / size[0, 2] == pytest.approx(0.5, abs=0.01)  # half of the height is gone
        first = places[0]
        if film["kind"] == "walls":  # the wall fills a tenth of the block, whatever its direction
            a, b, c = (first[triangles[:, k]] for k in range(3))
            area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
            assert triangles.max() < film["points"] and area.min() > 0
            assert np.linalg.norm(b - a, axis=1).max() < 0.2 * size[0, 0]  # no triangle runs through the whole block
        else:
            ends = first.reshape(-1, 2, 3)
            length = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
            solid = np.pi * film["radius"] ** 2 * length.sum() / size[0].prod()
            assert solid == pytest.approx(film["density"], rel=0.01) and length.max() < 0.2 * size[0, 0]
        middle = first.reshape(-1, 2, 3).mean(1) if film["kind"] == "struts" else first[triangles].mean(1)
        assert (middle > -1e-3 * size[0]).all() and (middle < 1.001 * size[0]).all()
        assert colour[0].max() == 0 and colour[-1].max() > 200  # nothing is bent at the start
    assert at == len(raw)
