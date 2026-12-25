"""Build the website of the project: a few plain pages that load nothing from other servers.

    python website/build.py _site

Every number on the pages comes from a file of this repository: the curves of textbook lattices, the reports of tested
methods in results/, and the calculated film of a honeycomb. Nothing is typed in by hand.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
from collections import defaultdict
from html import escape
from typing import Any

import numpy as np

from metareferee import __version__
from metareferee.assistant import TRACKS
from metareferee.core.cards_in import Material, Recipe
from metareferee.stats.compare import rank_methods
from metareferee.tracks.references import best_textbook, curves

HERE = pathlib.Path(__file__).parent
CODE = "https://github.com/MetaReferee/metareferee"
FILES = f"{CODE}/blob/main"
START = 0.32
"""Strain that the first page shows before anybody touches it."""
VIEW = {"wide": 560, "high": 520, "above": 34, "plate": 18, "rows": 1, "left": 0}
GRAPH = {"wide": 560, "high": 442, "x0": 52, "y0": 384}


# ---- pieces of a page ---------------------------------------------------


def page(name: str, title: str, about: str, body: str, *, plain: bool = True) -> str:
    links = (("scoreboards.html", "Scoreboards"), ("lattices.html", "Lattices to beat"), (CODE, "Code"))
    menu = "".join(f'<a href="{to}"{" aria-current=page" if to == name else ""}>{text}</a>' for to, text in links)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title><meta name="description" content="{escape(about)}">
<link rel="stylesheet" href="page.css"><link rel="icon" href="icon.svg" type="image/svg+xml"></head>
<body{' class="plain"' if plain else ""}>
<header class="top"><strong><a href="index.html">MetaReferee</a></strong><nav aria-label="Pages">{menu}</nav></header>
<main>
{body}
</main>
<footer class="foot">
<p>All results are simulations. They are no proof that a helmet, a vehicle, a building or an implant is safe.</p>
<p>The code is free under the licence Apache 2.0. An AI assistant wrote its first version on behalf of the owner of the
project, so <a href="{FILES}/project/CLAIMS.md">every claim links to its evidence</a>, and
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
SHORT = {"L": "Stiffness", "B": "Buckling", "C": "Crushing", "D": "Printing flaws", "E": "Energy", "G": "Graded parts", "R": "Reuse", "S": "Size",
         "T": "Target curves", "W": "Vibrations"}  # fmt: skip


def home(film: dict[str, Any], boards: dict[tuple, list[dict]]) -> str:
    rows = []
    asked = {**TRACKS, "T": {"question": "How close does a method come to a wanted stress curve?", "recipe": "crush-cell-2d",
                             "designs": "plane cells"}}  # fmt: skip
    for name in sorted(asked, key=lambda k: "LBCETDGRSW".index(k)):
        t = asked[name]
        state = STATES[Recipe.load(t["recipe"]).status]
        rows.append(
            [SHORT[name], escape(t["question"]), escape(t["designs"].split(" with the recipe")[0].capitalize()), state]
        )
    scored = sum(len(v) for v in boards.values())
    news = (
        f"<p>{scored} results of methods stand on the <a href='scoreboards.html'>scoreboards</a>. Each one comes with its "
        "uncertainty, and methods that cannot be told apart share a rank.</p>"
        if scored
        else "<p>No method has been scored yet. The first <a href='scoreboards.html'>scoreboard</a> will open with "
        "simple baselines of our own, so that every new method has something to beat.</p>"
    )
    return f"""<h1 id="headline">The same crushing test for every lattice</h1>
{machine(film)}
<p class="lead">MetaReferee is a free and open referee for mechanical metamaterials, which get their strength from a
designed inner structure. It takes a design from anyone, tests it on the computer by published rules, and says how
certain the answer is.</p>
<p class="lead">Papers on new lattices often use their own test, their own plastic and their own idea of a good result.
Their numbers cannot be compared. Here, every design gets the same test.</p>
<h2>What the referee can answer</h2>
{table(["Test", "Question", "Designs", "State"], rows, stack=True)}
<h2>Test your own design</h2>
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


def scoreboards(boards: dict[tuple, list[dict]]) -> str:
    out = [
        "<h1>Scoreboards</h1><p class='lead'>Each method gets the same wanted stress curves and proposes designs. The referee "
        "crushes every design and measures the distance to the wanted curve. An error of 0 is a perfect match. An error of "
        "1 is as bad as no answer at all, and nothing counts worse than that.</p>"
    ]
    if not boards:
        out.append(
            "<h2>Nothing here yet</h2><p>The first sets of targets are being calculated. Our own simple baselines come first: "
            "a lookup in a table of known cells, and a search by trial and error. A published method appears here only after "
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
    return "\n".join(out)


SMALLER = {"MPa": "kPa", "MJ/m³": "kJ/m³"}


def lattices() -> str:
    out = [
        "<h1>Lattices to beat</h1><p class='lead'>A new design should do better than the lattices that everybody knows. These "
        "are their results in the same tests, with the same amount of solid.</p>"
    ]
    names = {"house-plastic-1": "hard plastic", "house-rubber-1": "rubber"}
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


ICON = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="4" fill="#0d2b36"/>'
    '<path d="M5 6h22" stroke="#7d929b" stroke-width="4"/><path d="M8 11l8 5 8-5M8 21l8-5 8 5M8 26v-5M24 26v-5" fill="none" '
    'stroke="#f4b400" stroke-width="3" stroke-linejoin="round"/></svg>'
)


def read_reports(folder: pathlib.Path) -> dict[tuple, list[dict]]:
    """All score reports, grouped by targets, number of tries, recipe and material. Quick runs never count."""
    boards: dict[tuple, list[dict]] = defaultdict(list)
    for path in sorted(folder.glob("**/*.score.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        if not r["quick"]:
            boards[r["targets"], r["tries"], r["recipe"], r["material"]].append(r)
    return dict(boards)


def build(out: pathlib.Path, results: pathlib.Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    film, boards = json.loads((HERE / "film.json").read_text(encoding="utf-8")), read_reports(results)
    pages = {
        "index.html": page("index.html", "MetaReferee: the same test for every lattice",
                           "A free and open referee that tests mechanical metamaterials by published rules.",
                           home(film, boards), plain=False),
        "scoreboards.html": page("scoreboards.html", "Scoreboards of MetaReferee",
                                 "How close do methods come to wanted stress curves?", scoreboards(boards)),
        "lattices.html": page("lattices.html", "Lattices to beat: MetaReferee",
                              "Strength and energy of textbook lattices in the tests of MetaReferee.", lattices()),
    }  # fmt: skip
    for name, text in pages.items():
        (out / name).write_text(text, encoding="utf-8")
    for name in ("page.css", "squeeze.js", "archivo.woff2", "archivo-licence.txt"):
        shutil.copy(HERE / name, out / name)
    (out / "icon.svg").write_text(ICON, encoding="utf-8")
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
