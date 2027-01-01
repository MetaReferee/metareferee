"""Build the website of the project: a few plain pages that load nothing from other servers.

    python website/build.py _site

Every number on the pages comes from a file of this repository: the curves of textbook lattices, the reports of tested
methods in results/, and the calculated film of a honeycomb. Nothing is typed in by hand.
"""

from __future__ import annotations

import argparse
import base64
import csv
import gzip
import json
import pathlib
import shutil
import sys
from collections import defaultdict
from html import escape
from typing import Any

import numpy as np

from metareferee import __version__
from metareferee.assistant import TRACKS
from metareferee.core.cards_in import Material, Recipe
from metareferee.stats.compare import rank_methods
from metareferee.tracks.references import best_textbook, curves

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "datasets/mr_2d"))
from generate import data_cell

HERE = pathlib.Path(__file__).parent
CODE = "https://github.com/MetaReferee/metareferee"
SITE = "https://metareferee.github.io/metareferee/"
FILES = f"{CODE}/blob/main"
START = 0.32
"""Strain that the first page shows before anybody touches it."""
VIEW = {"wide": 560, "high": 520, "above": 34, "plate": 18, "rows": 1, "left": 0}
SURPRISES = (
    ("honeycomb", 451), ("honeycomb", 637), ("honeycomb", 797), ("honeycomb", 842), ("re-entrant", 579), ("re-entrant", 739),
    ("symmetric", 381), ("symmetric", 413), ("symmetric", 739), ("symmetric", 989), ("voronoi", 661), ("voronoi", 986),
    ("noise", 3), ("noise", 587), ("noise", 731), ("symmetric", 11), ("voronoi", 11), ("symmetric", 200),
)  # fmt: skip
"""Cells of the data set MR-2D for the button "Surprise me"."""
GRAPH = {"wide": 560, "high": 442, "x0": 52, "y0": 384}


# ---- pieces of a page ---------------------------------------------------


def page(name: str, title: str, about: str, body: str, *, plain: bool = True) -> str:
    links = (("own.html", "Crush your own"), ("space.html", "In space"), ("find.html", "Find a cell"), ("guess.html", "Guess the winner"),
             ("scoreboards.html", "Scoreboards"), ("lattices.html", "Lattices to beat"), (CODE, "Code"))  # fmt: skip
    menu = "".join(f'<a href="{to}"{" aria-current=page" if to == name else ""}>{text}</a>' for to, text in links)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title><meta name="description" content="{escape(about)}">
<meta name="theme-color" content="#102731"><meta property="og:title" content="{escape(title)}">
<meta property="og:description" content="{escape(about)}"><meta property="og:image" content="{SITE}social.png">
<link rel="stylesheet" href="page.css"><link rel="icon" href="icon.svg" type="image/svg+xml"></head>
<body{' class="plain"' if plain else ""}>
<header class="top"><a class="brand" href="index.html"><picture>
<source srcset="logo-on-dark.svg" media="(prefers-color-scheme:dark)">
<img src="logo-on-light.svg" alt="MetaReferee" width="238" height="40"></picture></a><nav aria-label="Pages">{menu}</nav></header>
<main>
{body}
</main>
<footer class="foot">
<p>All results are simulations. They are no proof that a helmet, a vehicle, a building or an implant is safe.</p>
<p>MetaReferee was created, directed and built by <a href="https://profiles.ucl.ac.uk/79004-farooq-azam">Dr Farooq Azam</a>,
University College London, with assistance from AI agents. The code is free under the licence Apache 2.0.
<a href="{FILES}/project/CLAIMS.md">Every claim links to its evidence</a>, and
<a href="{FILES}/project/ERRORS.md">every error that we found is listed</a>. This page was built with version
{escape(__version__)}.</p>
</footer></body></html>
"""


def table(head: list[str], rows: list[list[str]], numeric: tuple[int, ...] = (), *, stack: bool = False) -> str:
    """stack: on a small screen, every row becomes a block of lines."""

    def cell(kind: str, k: int, text: str) -> str:
        return f"<{kind}{' class=n' if k in numeric else ''}>{text}</{kind}>"

    top = "".join(cell("th", k, h) for k, h in enumerate(head))
    body = "".join("<tr>" + "".join(cell("td", k, c) for k, c in enumerate(r)) + "</tr>" for r in rows)
    kind = ' class="stack"' if stack else ""
    return f'<div class="scroll"><table{kind}><thead><tr>{top}</tr></thead><tbody>{body}</tbody></table></div>'


# ---- the lattice that can be squeezed -----------------------------------


def frame_at(film: dict[str, Any], strain: float) -> dict[str, Any]:
    frames = film["frames"]
    place = min(max(strain / frames[-1]["strain"], 0), 1) * (len(frames) - 1)
    k = min(int(place), len(frames) - 2)
    a, b, t = frames[k], frames[k + 1], place - k
    mix = lambda u, v: [(1 - t) * p + t * q for p, q in zip(u, v)]  # noqa: E731
    return {
        "size": mix(a["size"], b["size"]),
        "holes": [mix(u, v) for u, v in zip(a["holes"], b["holes"])],
        "bent": (a if t < 0.5 else b)["bent"],
    }


def _path(points: list[float], s: float) -> str:
    pairs = [f"{points[k] * s:.1f},{points[k + 1] * s:.1f}" for k in range(0, len(points), 2)]
    return "M" + "L".join(pairs) + "Z"


def machine(film: dict[str, Any]) -> str:
    """The cell, the plate, the curve and the slider. Without scripts, all of it still shows one state."""
    now, v, g = frame_at(film, START), VIEW, GRAPH
    first = film["frames"][0]["size"]
    s = v["high"] / (first[1] * v["rows"])
    scale, wide, high = s * film["unit"], now["size"][0] * s, now["size"][1] * s
    x_end, top = film["curve"]["strain"], max(film["curve"]["stress"]) * 1.04
    sx, sy = (g["wide"] - g["x0"] - 14) / x_end, (g["y0"] - 16) / top
    stress = np.interp(START, np.linspace(0, x_end, len(film["curve"]["stress"])), film["curve"]["stress"])
    settings = {
        "start": START,
        "view": {"high": v["high"], "above": v["above"], "plate": v["plate"], "rows": v["rows"], "scale": scale,
                 "left": 0.5 * (v["wide"] - first[0] * s), "first": first[0] * s},
        "graph": {"x0": g["x0"], "y0": g["y0"], "sx": sx, "sy": sy},
    }  # fmt: skip
    left, y = settings["view"]["left"], v["high"] - high * v["rows"]
    holes = "".join(_path(h, s) for h in now["holes"])
    bent = ""
    for h, marks in zip(now["holes"], now["bent"]):
        n = len(h) // 2
        for k in range(n):
            if marks[k] == "1":
                j = (k + 1) % n
                bent += f"M{h[2 * k] * s:.1f},{h[2 * k + 1] * s:.1f}L{h[2 * j] * s:.1f},{h[2 * j + 1] * s:.1f}"
    copies = [(i, j) for i in (-1, 0, 1) for j in range(-1, v["rows"] + 1)]
    uses = "".join(
        f'<use href="#block" data-copy="{i} {j}" transform="translate({left + i * wide - 0.5 * (wide - first[0] * s):.1f} '
        f'{v["high"] - (j + 1) * high:.1f})"/>'
        for i, j in copies
    )
    box = f'x="0" width="{v["wide"]}" y="{y:.1f}" height="{high * v["rows"]:.1f}"'
    cell = (
        f'<svg id="cell" class="cell" viewBox="0 {-v["above"]} {v["wide"]} {v["high"] + v["above"]}" role="img" '
        f'aria-label="A honeycomb between two plates, squeezed by {START:.0%}">'
        f'<defs><clipPath id="window"><rect id="clip" {box}/></clipPath><g id="block"><path id="holes" class="hole" '
        f'd="{holes}"/><path id="bent" class="bent" stroke-width="5" d="{bent}"/></g></defs>'
        f'<line class="start" x1="0" x2="{v["wide"]}" y1="1" y2="1"/>'
        f'<rect id="solid" class="solid" {box}/><g clip-path="url(#window)">{uses}</g>'
        f'<g id="plate" transform="translate(0 {y - v["plate"]:.1f})"><rect class="plate" width="{v["wide"]}" height="{v["plate"]}"/>'
        + "".join(f'<rect class="grip" x="{v["wide"] / 2 + d}" y="5" width="4" height="8"/>' for d in (-14, -6, 2, 10))
        + "</g></svg>"
    )
    xs = np.linspace(0, x_end, len(film["curve"]["stress"]))
    line = [f"{g['x0'] + a * sx:.1f},{g['y0'] - b * sy:.1f}" for a, b in zip(xs, film["curve"]["stress"])]
    count = int(START / x_end * (len(xs) - 1))
    here = f"{g['x0'] + START * sx:.1f},{g['y0'] - stress * sy:.1f}"
    grid = ""
    for value in np.arange(0, top, _step(top)):
        level = g["y0"] - value * sy
        grid += f'<line class="grid" x1="{g["x0"]}" x2="{g["wide"] - 14}" y1="{level:.1f}" y2="{level:.1f}"/>'
        grid += f'<text x="{g["x0"] - 9}" y="{level + 5:.1f}" text-anchor="end">{value:g}</text>'
    for value in np.arange(0, x_end + 1e-9, 0.1):
        grid += f'<text x="{g["x0"] + value * sx:.1f}" y="{g["y0"] + 22}" text-anchor="middle">{value:.0%}</text>'
    graph = (
        f'<svg class="graph" viewBox="0 0 {g["wide"]} {g["high"]}" role="img" aria-label="Stress while the honeycomb is '
        f'squeezed. It rises quickly, falls when the walls fold, and rises again when they touch.">{grid}'
        f'<polygon id="area" class="area" points="{g["x0"]},{g["y0"]} {" ".join(line[:count])} {here} '
        f'{here.split(",")[0]},{g["y0"]}"/><polyline class="later" points="{" ".join(line)}"/>'
        f'<polyline id="now" class="now" points="{" ".join(line[:count])} {here}"/>'
        f'<circle id="dot" class="dot" r="8" cx="{here.split(",")[0]}" cy="{here.split(",")[1]}"/>'
        f'<text x="{g["wide"] - 14}" y="{g["high"] - 8}" text-anchor="end">height that is squeezed away</text>'
        f'<text x="{g["x0"] + 8}" y="14">stress in MPa</text></svg>'
    )
    energy = np.trapezoid(np.append(film["curve"]["stress"][:count], stress), np.append(xs[:count], START))
    reading = (
        f'<dl class="reading"><dt>Squeezed by</dt><dd id="squeezed">{START:.0%}</dd><dt>Stress</dt>'
        f'<dd id="stress">{stress:.2f} MPa</dd><dt>Energy so far</dt><dd id="energy">{energy:.2f} MJ/m³</dd></dl>'
    )
    data = json.dumps(settings | {k: film[k] for k in ("frames", "curve", "unit")}, separators=(",", ":"))
    return (
        f'<figure class="machine"><div>{cell}<label class="pull" id="pull" hidden><span>Pull the plate down, or use this '
        f'slider</span><input id="slider" type="range" min="0" max="600" value="{1000 * START:.0f}" step="5"></label></div>'
        f"<div>{graph}{reading}</div><figcaption>A honeycomb of hard plastic. {film['density']:.0%} of its space is solid. "
        "The pattern repeats in every direction. Yellow marks places that stay bent for good. All shapes and stresses "
        "come from one calculation with the official rules."
        f'</figcaption></figure><script type="application/json" id="film">{data}</script><script src="squeeze.js"></script>'
    )


# ---- charts -------------------------------------------------------------


def _step(end: float) -> float:
    step = 10 ** np.floor(np.log10(end / 2))
    return float(step * next(m for m in (1, 2, 2.5, 5, 10) if end / (m * step) <= 6))


def chart(title: str, unit: str, series: dict[str, tuple[np.ndarray, np.ndarray]], *, focus: int = 3) -> str:
    """Lines on logarithmic axes. The names stand beside the ends of the lines."""
    wide, high, left, low, right = 560, 380, 58, 44, 150
    xs, ys = np.concatenate([x for x, _ in series.values()]), np.concatenate([y for _, y in series.values()])
    x0, x1, y0, y1 = *np.log([xs.min(), xs.max()]), *np.log([ys.min() / 1.2, ys.max() * 1.2])
    at_x = lambda v: left + (np.log(v) - x0) / (x1 - x0) * (wide - left - right)  # noqa: E731
    at_y = lambda v: high - low - (np.log(v) - y0) / (y1 - y0) * (high - low - 14)  # noqa: E731
    out = [f'<svg viewBox="0 0 {wide} {high}" role="img" aria-label="{escape(title)}, in {unit}, against density">']
    for v in (m * 10.0**p for p in range(-5, 4) for m in (1, 3)):
        if y0 <= np.log(v) <= y1:
            out.append(f'<line class="grid" x1="{left}" x2="{wide - right}" y1="{at_y(v):.1f}" y2="{at_y(v):.1f}"/>')
            out.append(f'<text x="{left - 8}" y="{at_y(v) + 4:.1f}" text-anchor="end">{v:g}</text>')
    for v in (0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6):
        if x0 - 1e-6 <= np.log(v) <= x1 + 1e-6:
            out.append(f'<text x="{at_x(v):.1f}" y="{high - 24}" text-anchor="middle">{v:.0%}</text>')
    out.append(f'<text x="{(left + wide - right) / 2}" y="{high - 5}" text-anchor="middle">share that is solid</text>')
    # the names stand in a column on the right, in the order of the ends of the lines, and a thin line leads to each
    ends = sorted((float(at_y(y[-1])), float(at_x(x[-1])), name) for name, (x, y) in series.items())
    spots, last = {}, -2.0
    for y, _, name in ends:
        last = spots[name] = max(y, last + 16)
    too_low = max(0.0, last - (high - low))
    strongest = [name for *_, name in ends[:focus]]
    for y, x, name in reversed(ends):
        spot, strong = spots[name] - too_low, name in strongest
        paint = ("var(--solid)", "var(--yield)", "var(--good)")[strongest.index(name)] if strong else "var(--plate)"
        points = " ".join(f"{at_x(a):.1f},{at_y(b):.1f}" for a, b in zip(*series[name]))
        out.append(f'<path class="lead-line" d="M{x + 4:.1f},{y:.1f}L{wide - right + 6},{spot:.1f}"/>')
        out.append(f'<polyline points="{points}" stroke="{paint}"/>')
        out.append(f'<text class="{"name" if strong else "other"}" x="{wide - right + 10}" y="{spot + 4:.1f}">')
        out.append(f"{escape(name)}</text>")
    return f"<figure><figcaption>{escape(title)} <span class='soft'>in {unit}</span></figcaption>{''.join(out)}</svg></figure>"


# ---- pages --------------------------------------------------------------

STATES = {"experimental": "Works, rules may still change", "candidate": "Open for comments", "frozen": "Fixed for good"}
SHORT = {"L": "Stiffness", "B": "Buckling", "C": "Crushing", "D": "Printing flaws", "E": "Energy", "F": "First cracks", "G": "Graded parts", "R": "Reuse", "S": "Size",
         "T": "Target curves", "W": "Vibrations", "P": "Forecasts"}  # fmt: skip


def prints() -> str:
    """The comparison with the measured curves of printed plastic lattices, see studies/printed_lattices."""
    with (HERE.parent / "studies/printed_lattices/results/sample_against_test.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["main"] == "True"]
    share, ours, real = (
        np.array([float(r[k]) for r in rows]) for k in ("solid_share", "energy_calculated", "energy_measured")
    )
    i, j = np.triu_indices(len(rows), 1)
    alike = np.abs(share[i] - share[j]) < 0.1 * np.maximum(share[i], share[j])
    right = (np.sign(ours[i] - ours[j]) == np.sign(real[i] - real[j]))[alike].mean()
    wide, high, left, low, ticks = 560, 400, 58, 50, (0.3, 1, 3, 10)
    a, b = 0.2, 12
    at_x = lambda v: left + np.log(v / a) / np.log(b / a) * (wide - left - 14)  # noqa: E731
    at_y = lambda v: high - low - np.log(v / a) / np.log(b / a) * (high - low - 14)  # noqa: E731
    title = "Absorbed energy of printed plastic lattices"
    out = [f'<svg viewBox="0 0 {wide} {high}" role="img" aria-label="{title}: calculated against measured, in MJ/m³">']
    for v in ticks:
        out.append(f'<line class="grid" x1="{left}" x2="{wide - 14}" y1="{at_y(v):.1f}" y2="{at_y(v):.1f}"/>')
        out.append(f'<text x="{left - 8}" y="{at_y(v) + 4:.1f}" text-anchor="end">{v:g}</text>')
        out.append(f'<text x="{at_x(v):.1f}" y="{high - 28}" text-anchor="middle">{v:g}</text>')
    out.append(f'<text x="{(left + wide - 14) / 2}" y="{high - 7}" text-anchor="middle">measured</text>')
    out.append(f'<text x="{left}" y="10">calculated</text>')
    out.append(
        f'<line x1="{at_x(a):.1f}" y1="{at_y(a):.1f}" x2="{at_x(b):.1f}" y2="{at_y(b):.1f}" stroke="var(--soft)"/>'
    )
    out.append(f'<text x="{at_x(5):.1f}" y="{at_y(4.2) + 14:.1f}">both equal</text>')
    out += [f'<circle cx="{at_x(x):.1f}" cy="{at_y(y):.1f}" r="5.5" fill="var(--solid)"/>' for x, y in zip(real, ours)]
    return f"""<h2>Does it agree with real tests?</h2>
<p>It finds the right order better than the right stress. Another group has printed lattices from a tough plastic, crushed them
and published the curves. We calculated the same lattices before we opened these curves. Of two lattices with a similar weight,
the referee picked the one that takes in more energy in {right:.0%} of all pairs. But {"all" if (ours > real).all() else "most"}
{len(rows)} lattices take in more energy in the calculation than in the real test, typically {np.median(ours / real):.1f} times as
much. So use the test to compare lattices, and do not read its stress as a promise for a printed part.
<a href="{FILES}/studies/printed_lattices/README.md">The study</a> shows every single curve and explains the limits.</p>
<div class="charts" style="max-width:38rem"><figure><figcaption>{title} <span class="soft">in MJ/m³</span></figcaption>
{"".join(out)}</svg></figure></div>
<p class="soft">Each dot is one lattice, pressed together by 30%. Measured by L. Doyle, H. Terrones and C. González
(<a href="https://zenodo.org/records/14725395">data</a>, CC BY 4.0).</p>
"""


def home(film: dict[str, Any], boards: dict[tuple, list[dict]]) -> str:
    rows = []
    asked = {**TRACKS, "T": {"question": "How close does a method come to a wanted stress curve?", "recipe": "crush-cell-2d",
                             "designs": "plane cells"},
             "P": {"question": "Can a program foresee the crushing curve of a cell from its picture?",
                   "recipe": "crush-cell-2d", "designs": "plane cells"}}  # fmt: skip
    for name in sorted(asked, key=lambda k: "LBCETPDFGRSW".index(k)):
        t = asked[name]
        state = STATES[Recipe.load(t["recipe"]).status]
        rows.append(
            [SHORT[name], escape(t["question"]), escape(t["designs"].split(" with the recipe")[0].capitalize()), state]
        )
    scored = sum(len(v) for v in boards.values())
    news = (
        f"<p>{'The first method has its result' if scored == 1 else f'{scored} methods have their results'} on the "
        "<a href='scoreboards.html'>scoreboards</a>. Each result comes with its uncertainty, and methods that cannot be told "
        "apart share a rank.</p>"
        if scored
        else "<p>No method that designs cells has been scored yet. The <a href='scoreboards.html'>scoreboard</a> will open "
        "with simple methods of our own, so that every new method has something to beat.</p>"
    )
    return f"""<h1 id="headline">The same crushing test for every lattice</h1>
{machine(film)}
<p class="lead">MetaReferee is a free and open referee for mechanical metamaterials, which get their strength from a
designed inner structure. It takes a design from anyone, tests it on the computer by published rules, and says how
certain the answer is.</p>
<p class="lead">Papers on new lattices often use their own test, their own plastic and their own idea of a good result.
Their numbers cannot be compared. Here, every design gets the same test.</p>
<p class="lead"><a href="own.html">Draw your own lattice and crush it</a> without installing anything. Turn
<a href="space.html">a lattice in space</a> and squeeze it. Or play a round: <a href="guess.html">which of two lattices takes in
more energy?</a> It is not always the stiffer one. You can also <a href="find.html">draw a curve and find a cell</a> that
behaves like it.</p>
<h2>What the referee can answer</h2>
{table(["Test", "Question", "Designs", "State"], rows, stack=True)}
{prints()}<h2>Test your own design</h2>
<p>You need Python 3.12 or newer. The first result takes about a minute.</p>
<pre><code>git clone {CODE}
cd metareferee
pip install .
metareferee textbook octet --density 0.1 --out octet.json
metareferee score octet.json --html</code></pre>
<p><a href="{FILES}/docs/guides/first-score.md">The first guide</a> explains each step.
<a href="{FILES}/docs/guides/own-design.md">The second one</a> shows how to bring your own strut list, picture, voxel
table or surface equation.</p>
<h2>Enter a method</h2>
{news}
<p>If you have a program that designs cells for wanted stress curves, let it answer a public set of targets and send in the
designs. <a href="{FILES}/docs/guides/submit-a-method.md">This guide</a> leads from the targets to the score. The referee
calculates every design again. Curves that come with a submission are never used.</p>
<h2>Do you review a paper on lattices?</h2>
<p>One cell or a block of cells? Perfect or with flaws? The answer can change the absorbed energy several times over.
<a href="{FILES}/docs/guides/for-reviewers.md">Nine questions</a> show what a paper should state, and why.</p>
<h2>How the answer is checked</h2>
<p>Two separate programs crush the plane cells. If they disagree by more than 10%, the card says "unresolved" and gives no
rank. Every run keeps an account of all energy that goes in and comes out. The physics is tested against exact answers
from textbooks, and we plant errors in our own code to see whether the tests notice them.
<a href="{FILES}/project/CLAIMS.md">The list of claims</a> links each statement to its evidence.</p>
"""


def links(method: dict[str, str]) -> str:
    """Links to the paper and to the code. Only ordinary web addresses are accepted, because strangers write them."""
    given = [(word, method.get(word, "")) for word in ("paper", "code")]
    good = [f'<a href="{escape(a, quote=True)}">{word}</a>' for word, a in given if a.startswith("https://")]
    return f" <span class='soft'>({', '.join(good)})</span>" if good else ""


def forecasts(sets: dict[tuple, list[dict]]) -> list[str]:
    """The tables of Track P: which program knows best what the crushing test will say?"""
    if not sets:
        return []
    out = [
        "<h1>Forecasts</h1><p class='lead'>Here, a program only looks at the picture of a cell and says what the crushing test "
        "would find. The numbers compare its curve with the real result of the test.</p>"
    ]
    for (cells, recipe, material), reports in sorted(sets.items()):
        rows = []
        for r in sorted(reports, key=lambda q: q["capped_error"]):
            low, high = r["capped_error_range"]
            found, seconds = r.get("ranges", {}).get("found_share"), r.get("seconds_per_cell")
            rows.append([
                f"{escape(r['method']['name'])}{links(r['method'])}<span class='range'>{escape(r['method']['summary'])}</span>",
                f"{r['capped_error']:.3f}<span class='range'>{low:.3f} to {high:.3f}</span>", f"{r['median_error']:.3f}",
                f"{r['best_tenth_found']:.0%}" if "best_tenth_found" in r else "none",
                f"{found:.0%}" if found is not None else "none",
                "none" if seconds is None else f"{seconds:.2g} s" if seconds >= 0.05 else "below 0.1 s",
            ])  # fmt: skip
        out.append(f"<h2>{escape(cells)}, {reports[0]['cells']} cells</h2>")
        out.append(f"<p class='soft'>Recipe {escape(recipe)}, material {escape(material)}.</p>")
        head = ["Method", "Mean error", "Typical error", "Best tenth found", "Ranges right", "Time for a cell"]
        out.append(table(head, rows, (1, 2, 3, 4, 5)))
    out.append(
        "<p><strong>Best tenth found:</strong> the share of the cells with the highest energy that the method also expects "
        "among the best tenth. <strong>Ranges right:</strong> some methods also say how sure they are. They promise that 90% "
        "of all real curves lie in their ranges, and this is the share that really does.</p>"
    )
    return out


def scoreboards(boards: dict[tuple, list[dict]], sets: dict[tuple, list[dict]] | None = None) -> str:
    out = [
        "<h1>Scoreboards</h1><p class='lead'>Each method gets the same wanted stress curves and proposes designs. The referee "
        "crushes every design and measures the distance to the wanted curve. An error of 0 is a perfect match. An error of "
        "1 is as bad as no answer at all, and nothing counts worse than that.</p>"
    ]
    if not boards:
        out.append(
            "<h2>Nothing here yet</h2><p>The first 100 wanted curves are ready, and the referee is testing the answers of our "
            "own simple methods: a look into a table of known cells, and a search by trial and error. "
            "A published method appears here only after "
            f"its authors have seen their result for at least 30 days. <a href='{FILES}/GOVERNANCE.md'>These are the "
            f"rules</a>. You can already <a href='{FILES}/docs/guides/submit-a-method.md'>prepare a submission</a>.</p>"
        )
    for (targets, tries, recipe, material), reports in sorted(boards.items()):
        errors = {
            r["method"]["name"]: np.array([min(b["error"], 1.0) if b else 1.0 for b in r["best"].values()])
            for r in reports
        }
        ranks = {r.method: r for r in rank_methods(errors)} if len(errors) > 1 else {}
        rows = []
        for r in sorted(reports, key=lambda q: q["capped_error"]):
            name, (low, high) = r["method"]["name"], r["capped_error_range"]
            place = ranks.get(name)
            shown = (
                "1"
                if place is None
                else f"{place.best_rank}"
                if place.best_rank == place.worst_rank
                else f"{place.best_rank} to {place.worst_rank}"
            )
            rows.append([
                shown, f"{escape(name)}{links(r['method'])}<span class='range'>{escape(r['method']['summary'])}</span>",
                f"{r['capped_error']:.3f}<span class='range'>{low:.3f} to {high:.3f}</span>",
                f"{r['median_error']:.3f}" if r["median_error"] is not None else "none",
                f"{r['share_below_10_percent']:.0%}", f"{r['training']['simulations']:,}",
            ])  # fmt: skip
        out.append(f"<h2>{escape(targets)}, {tries} {'try' if tries == 1 else 'tries'} for each target</h2>")
        out.append(f"<p class='soft'>Recipe {escape(recipe)}, material {escape(material)}.</p>")
        head = ["Rank", "Method", "Mean error", "Typical error", "Close hits", "Simulations used"]
        out.append(table(head, rows, (2, 3, 4, 5)))
    if boards:
        out.append(
            "<h2>How to read this</h2><p><strong>Rank:</strong> a range such as 1 to 2 means that the number of targets is too "
            "small to separate these methods. <strong>Mean error:</strong> the small numbers below it are the range in which "
            "the mean lies with a certainty of 95%, if the targets are drawn again. <strong>Close hits:</strong> share of "
            "targets with an error below 0.1. <strong>Simulations used:</strong> crushing tests that the method needed for "
            "its training and its search.</p>"
        )
    return "\n".join(out + forecasts(sets or {}))


SMALLER = {"MPa": "kPa", "MJ/m³": "kJ/m³"}


def lattices() -> str:
    out = [
        "<h1>Lattices to beat</h1><p class='lead'>A new design should do better than the lattices that everybody knows. These "
        "are their results in the same tests, with the same amount of solid.</p>"
    ]
    names = {"house-plastic-1": "hard plastic", "house-rubber-1": "rubber", "house-steel-1": "steel"}
    parts = (
        ("Strength", "stability", "strength_MPa", "MPa",
         "The average stress at which the lattice begins to buckle or to yield, whichever comes first."),
        ("Useful energy", "crush-cell-2d", "useful_energy_MPa", "MJ/m³",
         "The work that a crushed cell takes in, per volume, until its holes have closed."),
    )  # fmt: skip
    for title, recipe, figure, unit, meaning in parts:
        drawn = []
        for plane, kind in ((True, "Plane cells"), (False, "Struts in space")):
            for material in names:
                found = curves(recipe, material, figure, plane=plane)
                found = {k: v for k, v in found.items() if len(v[0]) > 1}
                if found:
                    small = max(float(y.max()) for _, y in found.values()) < 0.1  # thousandths are easier to read
                    drawn.append((plane, f"{kind} of {names[material]}", material, found, small))
        if not drawn:
            continue
        out.append(f"<h2>{title}</h2><p>{meaning}</p><div class='charts'>")
        rows = []
        for plane, group, material, found, small in drawn:
            times, shown = (1000, SMALLER[unit]) if small else (1, unit)
            out.append(chart(group, shown, {k: (x, times * y) for k, (x, y) in found.items()}))
            for density in (0.03, 0.05, 0.1, 0.2, 0.3):
                best = best_textbook(recipe, material, figure, density, plane=plane)
                if best:
                    value = f"{times * best.value:.3g} {shown}"
                    rows.append([group, f"{density:.0%}", escape(best.lattice), value])
        out += ["</div>", table(["Group", "Solid", "Best lattice", title], rows, (1, 3))]
    solid = Material.load("house-plastic-1")
    out.append(
        f"<p class='soft'>\"Sideways\" means that the cell was turned by 90 degrees before the test. The hard plastic has a "
        f"stiffness of {solid.youngs_MPa:,.0f} MPa and begins to yield at {solid.hardening[0][0]:g} MPa. "
        f"<a href='{FILES}/docs/design.md'>The explanation of the tests</a> tells how these numbers are calculated.</p>"
    )
    return "\n".join(out)


def game(films: dict[str, Any]) -> str:
    """Two cells of equal weight, and the question which one takes in more energy. Without scripts, a table answers it."""
    pairs = films["pairs"]
    stiffer = sum((a["energy"] > b["energy"]) == (a["stiffness"] > b["stiffness"]) for a, b in pairs)
    words = ("none", "one", "two", "three", "four", "five", "six", "seven", "eight")
    rows = []
    for k, pair in enumerate(pairs, 1):
        for f in pair:
            best = "more" if f["energy"] == max(g["energy"] for g in pair) else ""
            rows.append(
                [str(k), escape(f["name"]), f"{f['density']:.0%}", f"{f['stiffness']:.0f}", f"{f['energy']:.2f}", best]
            )
    head = ["Pair", "Cell of the data set MR-2D", "Solid", "Stiffness in MPa", "Energy in J/cm³", ""]
    side = lambda name: (  # noqa: E731
        f'<button type="button" class="choice" id="{name}"><svg role="img" aria-label="The {name} cell"></svg>'
        '<span class="bar"><i></i></span><span class="value"></span></button>'
    )
    data = json.dumps(films, separators=(",", ":"))
    return f"""<h1>Same weight. Which one takes in more energy?</h1>
<p class="lead">Both cells hold the same amount of hard plastic, and their patterns repeat in every direction. The plates
come down until half of the height is gone. A good bumper takes in as much energy as possible on this way.</p>
<section id="game" class="game" data-stiffer="{stiffer}" hidden aria-label="Guessing game">
<p id="round" class="round"></p>
<div class="pair">{side("left")}{side("right")}</div>
<div class="answer"><p id="verdict" aria-live="polite"></p><button type="button" id="next" class="next" hidden></button></div>
</section>
<script type="application/json" id="films">{data}</script><script src="press.js"></script><script src="guess.js"></script>
<h2>Why the stiffer cell can lose</h2>
<p>Stiffness tells how strongly a cell pushes back at the first touch. Energy counts the whole way. Straight walls along
the load are stiff, but they buckle suddenly, and afterwards they hardly resist. Slanted and curved walls bend from the
beginning, so they are softer, but they keep pushing back until they touch each other. In {words[len(pairs) - stiffer]} of these
{words[len(pairs)]} pairs, the stiffer cell takes in less energy. We chose the pairs on purpose, so this says nothing about how
often it happens.</p>
<p>All shapes and numbers come from calculated tests with the recipe {escape(films["recipe"])}, which is a quicker version
of the official test. Yellow marks places that stay bent for good.</p>
<details><summary>All pairs as a table</summary>{table(head, rows, (2, 3, 4))}</details>
<noscript><p>The game needs JavaScript. The table above holds the answers.</p></noscript>
"""


def _packed(solid: np.ndarray) -> str:
    """A picture as a short text, row by row from the top. The first direction of the picture runs to the right."""
    return base64.urlsafe_b64encode(np.packbits(solid.T[::-1]).tobytes()).decode()


def patterns() -> dict[str, str]:
    """Pictures from which visitors can start."""
    n = 96
    x, y = np.meshgrid((np.arange(n) + 0.5) / n, (np.arange(n) + 0.5) / n, indexing="ij")
    from_border = lambda v: np.minimum(v, 1 - v)  # noqa: E731
    holes = np.minimum(np.hypot(from_border(x), from_border(y)), np.hypot(x - 0.5, y - 0.5))
    slanted = np.minimum(from_border((x + y) % 1), from_border((x - y) % 1))
    own = {
        "Honeycomb": data_cell("honeycomb", 899).shape.solid,
        "Squares": np.minimum(from_border(x), from_border(y)) < 0.055,
        "Diamonds": slanted < 0.075,
        "Holes": holes > 0.27,
        "Arrows": data_cell("re-entrant", 949).shape.solid,
        "Foam": data_cell("voronoi", 387).shape.solid,
    }
    return {name: _packed(solid) for name, solid in own.items()}


def own(collection: dict[str, Any], size: int) -> str:
    """A cell that visitors draw themselves, and the crushing test that runs in their browser."""
    data = {k: collection[k] for k in ("density", "energy")}
    data["surprises"] = [_packed(data_cell(f, k).shape.solid) for f, k in SURPRISES]
    load = f"about {size / 1e6:.0f} MB" if size else "the program"
    tools = "".join(
        f'<label><input type="radio" name="tool" value="{value}"{" checked" if value == "strut" else ""}>{text}</label>'
        for value, text in (("strut", "Straight wall"), ("pen", "Free line"), ("rubber", "Eraser"))
    )
    grid = "".join(f'<line class="grid" x1="44" x2="430" y1="{y}" y2="{y}"/>' for y in (14, 86, 158))
    ticks = "".join(
        f'<text x="{44 + 386 * s / 40:.0f}" y="178" text-anchor="{"end" if s == 40 else "middle"}">{s}{"%" if s else ""}</text>'
        for s in (0, 10, 20, 30, 40)
    )
    return f"""<h1>Draw a lattice and crush it</h1>
<p class="lead">Draw one cell. It repeats in all directions, as if you had tiled a wall with it. Then the program of the
referee crushes the lattice inside your browser. Your drawing never leaves your computer.</p>
<section id="own" class="own" hidden aria-label="Draw and crush">
<div class="half">
<h2>Your cell</h2>
<div class="starts" id="starts" role="group" aria-label="Start from a pattern"></div>
<div class="board"><canvas id="board" width="144" height="144" role="img" aria-label="Drawing of the cell"></canvas></div>
<fieldset class="tools"><legend>Draw with</legend>{tools}</fieldset>
<label class="thick"><span>Thickness</span><input type="range" id="thick" min="3" max="20" step="1" value="9"></label>
<label class="mirror"><input type="checkbox" id="mirror" checked> Mirror everything to the other sides</label>
<p class="buttons"><button type="button" id="undo" class="quiet" disabled>Undo</button>
<button type="button" id="clear" class="quiet">Empty the cell</button>
<button type="button" id="surprise" class="quiet">Surprise me</button><span id="share" class="soft"></span></p>
</div>
<div class="half">
<h2>The test</h2>
<p class="buttons"><button type="button" id="go" class="next">Crush it</button><span id="stage" class="soft" role="status">The first
time, your browser loads {load}.</span></p>
<label class="mirror"><input type="checkbox" id="foresee"> Guess the curve while I draw</label>
<p id="guessed" class="soft" role="status"></p>
<svg id="press" class="press" viewBox="0 -30 440 470" role="img" aria-label="The lattice between two plates"></svg>
<svg id="curve" class="curve" viewBox="0 0 440 202" role="img" aria-label="Stress over the squeezed share of the height">{grid}
<text x="38" y="19" text-anchor="end" id="top"></text><text x="38" y="162" text-anchor="end">0</text>
<text x="52" y="30">Stress in MPa</text>{ticks}<text x="430" y="196" text-anchor="end">Squeezed share of the height</text>
<polygon id="band" class="band"/><polyline id="old" class="old"/><polygon id="area" class="area"/><polyline id="guess" class="guess"/><polyline id="line"/><circle id="dot" class="dot" r="5" visibility="hidden"/></svg>
<p id="answer" class="lead" aria-live="polite"></p>
<div id="after" hidden>
<label class="pull"><span>Squeeze it by hand</span><input type="range" id="strain" min="0" max="0.4" step="0.002"></label>
<dl id="facts" class="reading"></dl>
<p class="buttons"><button type="button" id="link" class="quiet">Copy a link to this cell</button>
<a id="save" class="quiet" download="my-cell.json">Save the cell as a file</a></p>
</div></div>
</section>
<noscript><p>This page needs JavaScript, because the test runs in your browser.</p></noscript>
<script type="application/json" id="collection">{json.dumps(data, separators=(",", ":"))}</script>
<script type="application/json" id="patterns">{json.dumps(patterns(), separators=(",", ":"))}</script>
<script src="press.js"></script><script src="own.js"></script>
<h2>What the numbers mean</h2>
<p>The lattice consists of a hard plastic. The plate comes down until 40% of the height is gone. The stress is the force on
the plate divided by its area. The area under the curve is the energy that the lattice takes in, counted in joules for
each cubic centimetre of the lattice. A good bumper takes in much of it. Heavier lattices nearly always take in more, so your cell is only compared with cells of about the same weight:
{len(collection["density"])} cells of <a href="{FILES}/docs/datasets.md">our data set MR-2D</a>, which went through the same test.</p>
<h2>The quick guess</h2>
<p>If you wish, five small networks guess the curve while you draw, without any test. They learned from thousands of crushed
cells. The dashed line is their guess. The pale band shows how sure they are. For patterns like those from
which they learned, the whole real curve lies inside in at least nine of ten cases. A pattern of a new kind can surprise them. So
crush your cell and see who is right. <a href="{FILES}/training/fast_guesser/README.md">This page</a> tells how
good the networks are. They foresee our official test, and this page runs its quick version, so small differences are normal.</p>
<h2>This is the quick version of our test</h2>
<p>It uses the same program as our official test, but a much rougher mesh, and it squeezes the lattice faster. So it takes
seconds and not hours. It is good for playing and for a first idea. It gives no score and no place on a scoreboard. For
the full test, save your cell as a file, <a href="{FILES}/docs/guides/crush-a-cell.md">install the referee</a>, and run this line:</p>
<pre><code>metareferee score my-cell.json --track C --html</code></pre>
<p>The page works with <a href="https://pyodide.org">Pyodide</a>, a version of the programming language Python for browsers.</p>
"""


def finder() -> str:
    """Visitors draw a curve, and the page looks for the cell of the data set that comes closest."""
    grid = "".join(f'<line class="grid" x1="46" x2="548" y1="{y}" y2="{y}"/>' for y in (16, 173, 330))
    marks = "".join(
        f'<text id="mark{k}" x="40" y="{y}" text-anchor="end"></text>' for k, y in enumerate((21, 178, 334))
    )
    ticks = "".join(
        f'<text x="{46 + 502 * s / 40:.0f}" y="352" text-anchor="{"end" if s == 40 else "middle"}">{s}{"%" if s else ""}</text>'
        for s in (0, 10, 20, 30, 40)
    )
    tops = "".join(
        f'<label><input type="radio" name="top" value="{v}"{" checked" if v == 15 else ""}>{text}</label>'
        for v, text in ((5, "5 MPa"), (15, "15 MPa"), (40, "40 MPa"))
    )
    return f"""<h1>Draw a curve, find a cell</h1>
<p class="lead">How should a lattice push back while it is squeezed? Draw the line with your finger or your mouse. The page
shows the cell that comes closest, out of thousands that our program has crushed.</p>
<section id="draw" class="own" hidden aria-label="Draw a curve and find a cell">
<div class="half">
<h2>Your wish</h2>
<svg id="wish" class="curve wish" viewBox="0 0 560 386" role="group" aria-label="Wanted stress over the squeezed share of the height">{grid}
{marks}<text x="54" y="33">Stress in MPa</text>{ticks}<text x="548" y="378" text-anchor="end">Squeezed share of the height</text>
<polyline id="found"/><polyline id="wanted" class="wanted"/></svg>
<p class="keys"><span class="key wanted">Your wish</span><span class="key found">The cell</span></p>
<div class="buttons" id="wishes" role="group" aria-label="Start from a line"></div>
<fieldset class="tools"><legend>The axis ends at</legend>{tops}</fieldset>
</div>
<div class="half">
<h2>The cell</h2>
<p id="answer" class="lead" aria-live="polite">The cells are being loaded.</p>
<div id="result" hidden>
<canvas id="cell" class="tile" role="img" aria-labelledby="name"></canvas>
<p id="name" class="soft"></p>
<p class="buttons"><a id="crush" class="next" href="own.html">Crush this cell</a></p>
<h3>The five closest cells</h3>
<div id="others" class="starts others"></div>
</div></div>
</section>
<noscript><p>This page needs JavaScript, because the search runs in your browser.</p></noscript>
<script src="find.js"></script>
<h2>This is the simplest way to design a lattice</h2>
<p>The page invents nothing. It compares your line with the calculated curve of every cell in
<a href="{CODE}/tree/main/datasets/mr_2d">our data set MR-2D</a> and shows the best one. We call this method "Lookup". Many research groups train programs that
draw a new cell for a wanted curve. Such a program is only worth its effort if it comes closer than this page does. That
is why Lookup is a yardstick for our <a href="scoreboards.html">scoreboards</a>.</p>
<h2>Some wishes are hard to fulfil</h2>
<p>A level line is the dream of everybody who builds a bumper: the lattice pushes back with the same force all the way. From
2 MPa on, the collection has a cell for nearly every level, and its curve lies less than 8% away. Very soft cells are rare.
The hardest wish has two clear steps: first a level line, and later another one that is twice as high. Even the best cell is
then 14% to 22% away. Try it.</p>
<h2>What the numbers mean</h2>
<p>The cells are plane patterns of a hard plastic that repeat in all directions. All curves are calculated and not measured. The distance between two lines is their
typical gap, divided by the typical height of your line. If you crush the cell in your browser, a quicker and rougher
version of the test runs there, so its curve can differ a little.</p>
"""


KINDS = {
    "gyroid-10": ("Gyroid walls", "One thin wall winds through the whole block and splits it into two separate mazes."),
    "octet-10": ("Octet struts", "Many short struts hold each other. Each of them is mostly pulled or pressed along its own line."),
    "body-centred-10": ("Body-centred struts", "Eight struts meet in the middle of each cell. They bend like springs, because none of them stands upright."),
}  # fmt: skip


def films() -> list[dict[str, Any]]:
    """The heads of all films in space.bin."""
    raw = gzip.decompress((HERE / "space.bin").read_bytes())
    found = json.loads(raw[4 : 4 + int.from_bytes(raw[:4], "little")])["films"]
    for f in found:
        f["name"] = f"{f['lattice']}-{f['density'] * 100:.0f}"
    if [f["name"] for f in found] != list(KINDS) or any(f["outcome"] != "completed" for f in found):
        raise ValueError("The films in space.bin are not those of this page.")
    return list(found)


def in_space() -> str:
    """Visitors turn a lattice in space and squeeze it."""
    all_films = films()
    share = all_films[0]["density"]
    if any(f["density"] != share for f in all_films):
        raise ValueError("The page says that all lattices have the same share of solid.")
    buttons = "".join(
        f'<button type="button" class="quiet" data-about="{escape(about)}">{escape(name)}</button>'
        for name, about in KINDS.values()
    )
    rows, energies = [], {}
    for f in all_films:
        y = np.array(f["stress"])
        x = np.linspace(0, f["end"], len(y))
        energies[f["name"]] = float(np.trapezoid(y, x))
        rows.append([escape(KINDS[f["name"]][0]), f"{y[x <= 0.15].max():.2f} MPa", f"{energies[f['name']]:.2f} MJ/m³"])
    best, least = max(energies, key=energies.__getitem__), min(energies, key=energies.__getitem__)
    ticks = "".join(
        f'<text x="{46 + 502 * s / 50:.0f}" y="256" text-anchor="{"end" if s == 50 else "middle"}">{s}{"%" if s else ""}</text>'
        for s in (0, 10, 20, 30, 40, 50)
    )
    return f"""<h1>Crush a lattice in space</h1>
<p class="lead">Turn the lattice with your finger or your mouse, and squeeze it with the slider. Every shape comes from one
calculation with the official rules.</p>
<section id="space" class="own" hidden aria-label="A lattice that you can turn and squeeze">
<div class="half">
<div class="buttons" id="kinds" role="group" aria-label="Choose a lattice">{buttons}</div>
<canvas id="view" class="view" tabindex="0" role="img" aria-label="The lattice. The arrow keys turn it."></canvas>
</div>
<div class="half">
<p id="told" class="lead" aria-live="polite">The lattices are being loaded.</p>
<label class="pull"><span>Pull the slider to squeeze the lattice</span>
<input type="range" id="push" min="0" max="500" step="5" value="200"></label>
<p class="buttons"><button type="button" id="play" class="next">Squeeze it</button></p>
<dl class="reading"><dt>Squeezed by</dt><dd id="squeezed"></dd><dt>Stress</dt><dd id="stress"></dd><dt>Energy so far</dt><dd id="energy"></dd></dl>
<svg id="force" class="curve" viewBox="0 -8 560 292" role="img" aria-label="Stress over the squeezed share of the height" hidden>
<line class="grid" x1="46" x2="548" y1="16" y2="16"/><line class="grid" x1="46" x2="548" y1="236" y2="236"/>
<polygon id="area" class="area"/><polyline id="whole" class="old"/><polyline id="done"/><circle id="dot" class="dot" r="6"/>
<text id="top" x="46" y="8"></text>{ticks}<text x="548" y="276" text-anchor="end">Squeezed share of the height</text></svg>
</div>
</section>
<noscript><p>This page needs JavaScript, because your browser draws the lattice.</p></noscript>
<script src="space.js"></script>
<h2>What you see</h2>
<p>Each block consists of 2 × 2 × 2 cells of a hard plastic. The pattern goes on in every direction, so the outer sides of
the block are cuts and not the skin of a real part. {share:.0%} of its space is solid. Yellow marks places that stay bent for
good. The frame shows the block now, and how high it was before the test.</p>
<h2>The same weight, but not the same strength</h2>
<p>All these lattices weigh the same. Still, the {escape(KINDS[best][0].lower())} take in {energies[best] / energies[least]:.1f} times as
much energy as the {escape(KINDS[least][0].lower())}.</p>
{table(["Lattice", "Highest stress up to 15%", f"Energy up to {all_films[0]['end']:.0%}"], rows, (1, 2))}
<h2>How certain is this?</h2>
<p>Less certain than for the plane cells on the other pages. To save time, the program describes struts as beams and walls as
thin sheets. We compared both with a much finer calculation. For struts, nine of ten curves were
<a href="{FILES}/studies/random_struts/README.md">less than 22% away</a>, and for walls
<a href="{FILES}/verification/README.md#thin-walls-and-small-bricks">less than 10%</a>. A separate program called CalculiX also pressed
single cells of walls together by a quarter, and <a href="{FILES}/docs/guides/other-solvers.md#a-lattice-in-space">its curves</a> were
2.8% to 5.4% away from ours. To keep this page fast, the gyroid is shown with the coarser one of our two official meshes. And all of this is calculated: nobody has crushed these blocks in a laboratory.</p>
"""


BRAND = {
    "icon.svg": "avatar.svg",
    "logo-on-light.svg": "logo-on-light.svg",
    "logo-on-dark.svg": "logo-on-dark.svg",
    "social.png": "social.png",
}
"""Files of the logo on the website, and their names in docs/brand."""


def read_reports(folder: pathlib.Path) -> dict[tuple, list[dict]]:
    """All score reports, grouped by targets, number of tries, recipe and material. Quick runs never count."""
    boards: dict[tuple, list[dict]] = defaultdict(list)
    for path in sorted(folder.glob("**/*.score.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        if not r["quick"]:
            boards[r["targets"], r["tries"], r["recipe"], r["material"]].append(r)
    return dict(boards)


def read_forecasts(folder: pathlib.Path) -> dict[tuple, list[dict]]:
    """All reports about predicted curves, grouped by the set of cells, recipe and material."""
    sets: dict[tuple, list[dict]] = defaultdict(list)
    for path in sorted(folder.glob("**/*.forecast.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        sets[r["set"], r["recipe"], r["material"]].append(r)
    return dict(sets)


def build(out: pathlib.Path, results: pathlib.Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    film, boards = json.loads((HERE / "film.json").read_text(encoding="utf-8")), read_reports(results)
    size = sum(f.stat().st_size for f in (out / "python").glob("*"))  # what browser_files.py has put there
    pages = {
        "index.html": page("index.html", "MetaReferee: the same test for every lattice",
                           "A free and open referee that tests mechanical metamaterials by published rules.",
                           home(film, boards), plain=False),
        "scoreboards.html": page("scoreboards.html", "Scoreboards of MetaReferee",
                                 "How close do methods come to wanted stress curves?", scoreboards(boards, read_forecasts(results))),
        "lattices.html": page("lattices.html", "Lattices to beat: MetaReferee",
                              "Strength and energy of textbook lattices in the tests of MetaReferee.", lattices()),
        "guess.html": page("guess.html", "Which lattice takes in more energy?",
                           "A game: two cells of equal weight are crushed. Which one takes in more energy?",
                           game(json.loads((HERE / "game.json").read_text(encoding="utf-8")))),
        "space.html": page("space.html", "Crush a lattice in space: MetaReferee",
                           "Turn a gyroid or a lattice of struts and squeeze it. All shapes are calculated.", in_space()),
        "find.html": page("find.html", "Draw a curve, find a cell: MetaReferee",
                          "Draw how a lattice should push back, and find the cell that comes closest.", finder()),
        "own.html": page("own.html", "Draw a lattice and crush it: MetaReferee",
                         "Draw a cell, and the program of the referee crushes the lattice inside your browser.",
                         own(json.loads((HERE / "collection.json").read_text(encoding="utf-8")), size)),
    }  # fmt: skip
    for name, text in pages.items():
        (out / name).write_text(text, encoding="utf-8")
    for name in (
        "page.css",
        "squeeze.js",
        "guess.js",
        "press.js",
        "own.js",
        "own-worker.js",
        "find.js",
        "cells.bin",
        "space.js",
        "space.bin",
        "archivo.woff2",
        "archivo-licence.txt",
    ):
        shutil.copy(HERE / name, out / name)
    for name, source in BRAND.items():
        shutil.copy(HERE.parent / "docs" / "brand" / source, out / name)
    (out / ".nojekyll").write_text("")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--results", type=pathlib.Path, default=HERE.parent / "results")
    a = p.parse_args()
    build(a.out, a.results)
    print(f"The website is in {a.out}.")


if __name__ == "__main__":
    main()
