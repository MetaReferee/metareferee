"""One web page per card, for people. It loads nothing from the internet and runs no script."""

from __future__ import annotations

from collections.abc import Sequence
from html import escape
from typing import Any

import numpy as np

from metareferee.cards.card import Card
from metareferee.cards.picture import design_image
from metareferee.core.design import Design
from metareferee.core.result import RawResult

MEANING = {
    "scored": "The design passed all checks, and the results are precise enough to use.",
    "rejected": "The design failed a check, so it was not tested any further.",
    "unresolved": "There is a result, but it is not certain enough to be ranked.",
    "failed": "No method gave a result. This says nothing about the design itself.",
}
# name on the page, unit, and what it means, for every number that a track can write
FIGURES = {
    "method": ("Method", "", "How the main result was calculated."),
    "relative_density": ("Relative density", "", "Share of the space that is solid."),
    "strain_reached": ("Strain reached", "", "Share of the height that was squeezed away at the end of the test."),
    "youngs_MPa": ("Stiffness along the edges", "MPa", "Stress per unit of strain when pressed along each cell edge."),
    "shear_MPa": ("Shear stiffness", "MPa", "Resistance to sliding one face over the opposite face."),
    "poisson": (
        "Sideways widening (Poisson's ratio)",
        "",
        "Widening per unit of shortening. Below 0, the design becomes narrower when it is squeezed.",
    ),
    "lowest_MPa": ("Lowest stiffness", "MPa", "Stiffness in the softest direction."),
    "highest_MPa": ("Highest stiffness", "MPa", "Stiffness in the stiffest direction."),
    "average_youngs_MPa": ("Average stiffness", "MPa", "Mean over all directions."),
    "average_bulk_MPa": ("Resistance to equal pressure", "MPa", "Pressure per unit of volume lost."),
    "average_shear_MPa": ("Average shear stiffness", "MPa", "Mean resistance to a change of shape."),
    "anisotropy": ("Difference between directions", "", "0 means that all directions are equally stiff."),
    "limit_share": (
        "Share of the theoretical limit",
        "",
        "1 is the stiffest possible design of this density that is equally stiff in all directions.",
    ),
    "retention": (
        "Stiffness kept by 90% of the copies",
        "",
        "Share of the perfect stiffness that nine in ten copies exceed.",
    ),
    "retention_median": ("Stiffness kept by a typical copy", "", "Share of the perfect stiffness."),
    "retention_high": ("Stiffness kept by the best copies", "", "Only one copy in ten is better."),
    "copies": ("Imperfect copies", "", "Each has other random flaws."),
    "failed_share": ("Copies without any stiffness", "", "Share of copies that fall apart."),
    "plateau_MPa": ("Plateau stress", "MPa", "Mean stress between 20% and 40% strain."),
    "plateau_end": ("End of the plateau", "", "Strain at which the holes have closed and the stress rises steeply."),
    "energy_MPa": ("Energy taken up to the end of the plateau", "MJ/m³", "Work taken up per volume."),
    "energy_to_50_MPa": ("Energy taken up to 50% strain", "MJ/m³", "Work taken up per volume."),
    "efficiency": ("Efficiency", "", "1 would be a perfectly level stress."),
    "first_peak_MPa": (
        "First peak",
        "MPa",
        "Highest stress before the first drop. A drop after the holes have closed does not count.",
    ),
    "first_peak_strain": ("Strain at the first peak", "", "Share of the height that was squeezed away by then."),
    "buckling_MPa": (
        "Stress at which a large part begins to buckle",
        "MPa",
        "Calculated for a perfect elastic sheet without end. Thick walls bend for good before they reach it.",
    ),
    "buckling_in_block_MPa": (
        "The same for the tested block of cells",
        "MPa",
        "If it is clearly higher, the block is too small to show the first pattern of a large part.",
    ),
    "buckling_strain": ("Strain at which it begins to buckle", "", "Calculated for a perfect lattice without end."),
    "yield_strain": ("Strain at which the solid begins to yield", "", "From here on, it stays bent after the load."),
    "yield_MPa": ("Stress at which the solid begins to yield", "MPa", "Average stress, counted over the whole area."),
    "strength_MPa": ("Strength", "MPa", "The lower one of the two: buckling or yielding."),
    "first": ("What comes first", "", "Buckling is sudden and depends on tiny flaws. Yielding is gradual."),
    "best_textbook": ("Best textbook lattice of this density", "", "Among all textbook lattices that were tested."),
    "share_of_best_textbook": (
        "Strength divided by that of the best textbook lattice",
        "",
        "Above 1, the design beats every simple lattice of the same weight.",
    ),
    "jump_strains": (
        "Strains at which the cell snaps to a new shape",
        "",
        "The cell flips over like a bent ruler. Just after that, the stress depends on the speed of the test.",
    ),
    "pattern_cells": (
        "Cells in the first pattern",
        "",
        "The pattern in which a large part buckles first repeats after so many cells sideways and along the load.",
    ),
    "peak_ratio": ("First peak / plateau", "", "Values far above 1 mean a hard first blow."),
    "flatness": ("Unevenness of the plateau", "", "0 would be perfectly level."),
    "second_end": ("End of the plateau, from efficiency", "", "Strain at which the part works most efficiently."),
    "second_average_MPa": ("Mean stress up to that strain", "MPa", "Energy taken up so far, divided by the strain."),
    "useful_energy_MPa": ("Useful energy", "MJ/m³", "Work taken up to that strain, per volume. Track E compares it."),
    "energy_of_best_textbook_MPa": ("Useful energy of that lattice", "MJ/m³", "For the same density and material."),
    "energy_share": (
        "Useful energy divided by that of the best textbook lattice",
        "",
        "Above 1, the design takes in more than every simple lattice of the same weight.",
    ),
    "cycles": ("Complete cycles", "", "Each one goes to 40% strain and back."),
    "recovered_height": ("Height that comes back in the last cycle", "", "Share of the height that was squeezed away."),
    "recovered_height_first": ("Height that comes back in the first cycle", "", "The same for the first cycle."),
    "energy_lost_share": ("Energy lost in the last cycle", "", "Share of the work that the cell does not give back."),
    "energy_lost_share_first": ("Energy lost in the first cycle", "", "The same for the first cycle."),
    "work_kept": ("Work of the last cycle, divided by that of the first", "", "1 means that nothing is lost by use."),
    "peak_kept": ("Highest stress of the last cycle, divided by that of the first", "", ""),
    "work_first_MPa": ("Work of the first loading", "MJ/m³", "Energy per volume that squeezes the cell by 40%."),
    "cells_needed": (
        "Cells that a block needs in each direction",
        "",
        "From this size on, its energy differs by less than 10% from that of an endless pattern.",
    ),
    "energy_endless_MPa": (
        "Energy of the endless pattern",
        "MJ/m³",
        "Work taken up per volume, up to the last common strain.",
    ),
    "block_sizes": ("Tested blocks", "", "Cells in each direction."),
    "block_energy": ("Their energy, divided by that of the endless pattern", "", "In the same order."),
    "block_error": ("Distance between their curves and that of the endless pattern", "", "0 would be a perfect match."),
    "crack_strain": (
        "First cracks from this compression on",
        "",
        "For a solid that breaks when it is stretched by 20%. The cell is safe before this point.",
    ),
    "break_strains": ("Other elongations at break", "", "Look up the value of your own material."),
    "cracks_from": ("First cracks for these values", "", "In the same order. A dash means not before the end."),
    "energy_until_cracks_MPa": ("Energy until then", "MJ/m³", "In the same order."),
    "gain_fair": (
        "Energy of the graded part, divided by that of the even one",
        "",
        "For an allowed stress at which the even part just collapses completely. Above 1, the graded part is better.",
    ),
    "allowed_MPa": ("This allowed stress", "MPa", "5% above the first peak, or above the plateau of the even part."),
    "gain_total": (
        "The same without any limit of the stress",
        "",
        "Up to the last common strain. Parts of equal weight often come close to 1 here.",
    ),
    "layers": (
        "Densities of the layers",
        "",
        "As a share of the average density, from the lowest to the highest layer.",
    ),
    "allowed_stresses": (
        "Other allowed stresses",
        "",
        "As multiples of the average stress of the even part between 20% and 40% strain.",
    ),
    "gains": (
        "Energy of the graded part, divided by that of the even one",
        "",
        "For these stresses, in the same order.",
    ),
    "even_height_MPa": ("Average stress of the even part", "MPa", "Between 20% and 40% strain."),
    "blocked_width": (
        "Width of the widest blocked range",
        "",
        "Difference between its ends, divided by its middle. 0 means that every frequency can pass.",
    ),
    "blocked_from": (
        "It begins at",
        "c/a",
        "c: speed of sound in a thin bar of the solid, a: edge length of the cell.",
    ),
    "blocked_to": (
        "It ends at",
        "c/a",
        "For a cell of 10 mm in a hard plastic, 1 c/a is about 140,000 vibrations per second.",
    ),
    "searched_up_to": ("The search ended at", "c/a", "Ranges above this frequency are unknown."),
    "weakening_dB": (
        "Weakening of a wave by each cell",
        "dB",
        "In the middle of the blocked range, along the load. 20 dB means that a tenth of the movement is left.",
    ),
    "curve_error": ("Curve error", "", "0 is a perfect match with the wanted curve, 1 is as bad as no stress at all."),
    "shape_error": ("Shape error", "", "The same after the best scaling of the stress."),
    "best_scale": ("Best scaling of the stress", "", "The factor that brings the curve closest to the target."),
    "average_distance_MPa": ("Average distance to the target", "MPa", "Without regard to the size of the target."),
    "compared_until": ("Compared up to this strain", "", ""),
    "target": ("Target", "", "Name of the set and of the wanted curve."),
}
ENGINES = {"native-crush": "own engine (native-crush)", "fedoo-crush": "second engine (fedoo-crush)"}
DOUBTS = {
    "mesh_difference": "Change between the last two grids",
    "expected_error": "Expected error of the finest grid",
    "expected_error_of_beams": "Expected error of the beam method",
    "expected_error_of_walls": "Expected error of the thin-wall method",
    "numerical": "Numerical uncertainty of the main result",
    "engine_difference": "Difference between the curves of the two engines",
    "plateau_difference": "Difference between their plateau stresses",
    "first_peak_difference": "Difference between their first peaks",
    "sampling": "Uncertainty from the limited number of copies",
    "method_difference": "Difference between the two methods",
    "recovered_height_difference": "Difference in the recovered height, coarser mesh",
    "energy_lost_share_difference": "Difference in the lost energy, coarser mesh",
    "work_kept_difference": "Difference in the work that is kept, coarser mesh",
}
STYLE = """
:root{color-scheme:light dark;--paper:#fbfaf7;--card:#fff;--ink:#1d2430;--soft:#5b6575;--line:#dcdfe5;--blue:#265f96;
--good:#1f6b45;--warn:#8a5a00;--bad:#a32d22}
@media (prefers-color-scheme:dark){:root{--paper:#14171c;--card:#1c2027;--ink:#e8eaee;--soft:#a3acba;--line:#343b46;
--blue:#7fb2e5;--good:#7ccba0;--warn:#e6b65c;--bad:#f0968a}}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 system-ui,sans-serif}
main{max-width:58rem;margin:0 auto;padding:2rem 1.25rem 4rem}h1{font-size:1.7rem;line-height:1.25;margin:.2rem 0 .4rem;
overflow-wrap:anywhere}h2{font-size:1.1rem;margin:2.2rem 0 .6rem}p{margin:.4rem 0;max-width:42rem}
.soft{color:var(--soft)}
.top{display:flex;flex-wrap:wrap;gap:1.5rem;align-items:flex-start}.top>div{flex:1 1 20rem}
.top img{background:var(--card);border:1px solid var(--line);border-radius:6px;object-fit:contain;padding:10px}
.verdict{display:inline-block;border:2px solid;border-radius:4px;padding:.1rem .6rem;font-weight:650}
.scored{color:var(--good)}.unresolved{color:var(--warn)}.rejected,.failed{color:var(--bad)}
.wide{overflow-x:auto}table{border-collapse:collapse;width:100%;background:var(--card)}
th,td{text-align:left;vertical-align:top;padding:.45rem .6rem;border-bottom:1px solid var(--line)}
td.n,th.n{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
thead th{color:var(--soft);font-weight:600}
code{font-size:.86em;overflow-wrap:anywhere}
svg{max-width:100%;height:auto;background:var(--card);border:1px solid var(--line)}
svg text{fill:var(--soft);font:12px system-ui,sans-serif}svg .axis{stroke:var(--line)}
svg polyline{fill:none;stroke-width:2.2;stroke:var(--blue)}svg .second{stroke:var(--warn);stroke-dasharray:7 4}
svg .third{stroke:var(--good);stroke-dasharray:2 4}svg .fourth{stroke:var(--soft);stroke-dasharray:12 3 2 3}
svg .blocked{fill:var(--blue);opacity:.16}
"""


def number(x: Any) -> str:
    if x is None or (isinstance(x, float) and x != x):
        return "not reached"
    if isinstance(x, (list, tuple, np.ndarray)):
        return ", ".join(number(v) for v in x)
    return f"{x:.4g}" if isinstance(x, (int, float)) else str(x)


def _shown(value: Any) -> str | None:
    """A figure as text. Ratios for several directions become a range, and curves and matrices are left out."""
    if isinstance(value, dict):
        known = [v for v in value.values() if v is not None]
        low, high = min(known, default=None), max(known, default=None)
        return number(low) if low is None or high - low < 1e-3 else f"{number(low)} to {number(high)}"
    if isinstance(value, list) and (len(value) > 3 or isinstance(value[0], list)):
        return None
    return number(value)


def _table(head: Sequence[str], rows: Sequence[Sequence[str]], numeric: tuple[int, ...] = ()) -> str:
    def line(cells: Sequence[str]) -> str:
        return "".join(f'<td class="n">{c}</td>' if k in numeric else f"<td>{c}</td>" for k, c in enumerate(cells))

    top = "".join(f'<th class="n">{h}</th>' if k in numeric else f"<th>{h}</th>" for k, h in enumerate(head))
    body = "".join(f"<tr>{line(r)}</tr>" for r in rows)
    return f'<div class="wide"><table><thead><tr>{top}</tr></thead><tbody>{body}</tbody></table></div>'


def _ticks(end: float) -> np.ndarray:
    step = 10 ** np.floor(np.log10(max(end, 1e-12) / 2))
    step *= next(m for m in (1, 2, 2.5, 5, 10) if end / (m * step) <= 6)
    return np.arange(0, end + 1e-9 * end, step)


def curve_svg(raw: list[RawResult]) -> str:
    """Stress against strain of the main run and of one more: the other engine if there is one, else a coarser mesh.

    If a track has given names to its runs, because they belong to different parts, up to four of them are drawn.
    """
    curves = [
        (r.settings.get("shown_as") or ENGINES.get(r.engine, r.engine), r.history["strain"], r.history["stress_MPa"])
        for r in raw
        if "stress_MPa" in r.history
    ]
    if not curves:
        return ""
    if any("shown_as" in r.settings for r in raw):
        curves = curves[:4]
    else:
        others = [c for c in curves[1:] if c[0] != curves[0][0]]
        curves = [curves[0], *(others or [(f"{n}, coarser mesh", x, y) for n, x, y in curves[1:]])[:1]]
    wide, high, left, low, above = 640, 384, 64, 48, 40  # the names of the curves stand above the diagram
    if len(curves) > 2:
        high, above = high + 22, above + 22
    right = max(float(x.max()) for _, x, _ in curves) or 1.0
    top = max(float(np.nanmax(y)) for _, _, y in curves) * 1.05 or 1.0
    sx, sy = (wide - left - 16) / right, (high - low - above) / top
    out = [f'<svg viewBox="0 0 {wide} {high}" role="img" aria-label="Stress against strain">']
    for v in _ticks(right):
        out.append(f'<text x="{left + v * sx:.1f}" y="{high - 28}" text-anchor="middle">{v * 100:g}%</text>')
    for v in _ticks(top):
        y = high - low - v * sy
        out.append(f'<line class="axis" x1="{left}" x2="{wide - 16}" y1="{y:.1f}" y2="{y:.1f}"/>')
        out.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{v:g}</text>')
    for k, (name, x, s) in enumerate(curves):
        pick = np.unique(np.linspace(0, len(x) - 1, 400).astype(int))
        points = " ".join(f"{left + a * sx:.1f},{high - low - b * sy:.1f}" for a, b in zip(x[pick], s[pick]))
        style, colour = (("first", "blue"), ("second", "warn"), ("third", "good"), ("fourth", "soft"))[k]
        out.append(f'<polyline class="{style}" points="{points}"/>')
        begin, line = left + k % 2 * (wide - left) // 2, 18 + 22 * (k // 2)
        out.append(f'<line x1="{begin}" x2="{begin + 28}" y1="{line}" y2="{line}" class="{style}"')
        out.append(f' stroke="var(--{colour})" stroke-width="2.2"/>')
        out.append(f'<text x="{begin + 36}" y="{line + 4}">{escape(name)}</text>')
    across = "strain (share of the height that is squeezed away)"
    out.append(f'<text x="{(wide + left) / 2}" y="{high - 8}" text-anchor="middle">{across}</text>')
    out.append(f'<text x="16" y="{high / 2}" text-anchor="middle" transform="rotate(-90 16 {high / 2})">')
    out.append("stress in MPa</text></svg>")
    return "".join(out)


def band_svg(results: dict[str, Any]) -> str:
    """Frequencies of all waves that travel along the load, and the ranges that are blocked in every direction."""
    if "line_frequency" not in results:
        return ""
    x, f = np.asarray(results["line"], float), np.asarray(results["line_frequency"], float)
    wide, high, left, low, above = 640, 420, 64, 48, 16
    top = float(results["searched_up_to"]) * 1.02
    sx, sy = (wide - left - 16) / float(x.max()), (high - low - above) / top
    out = [f'<svg viewBox="0 0 {wide} {high}" role="img" aria-label="Frequencies of the waves along the load">']
    for a, b in results["blocked_ranges"]:
        y, tall = high - low - min(b, top) * sy, (min(b, top) - a) * sy
        out.append(f'<rect x="{left}" y="{y:.1f}" width="{wide - 16 - left}" height="{tall:.1f}" class="blocked"/>')
        if tall > 16:
            middle = y + tall / 2 + 5
            out.append(f'<text x="{(wide + left - 16) / 2:.0f}" y="{middle:.1f}" text-anchor="middle">blocked</text>')
    for v in _ticks(float(x.max())):
        out.append(f'<text x="{left + v * sx:.1f}" y="{high - 28}" text-anchor="middle">{v:g}</text>')
    for v in _ticks(top):
        y = high - low - v * sy
        out.append(f'<line class="axis" x1="{left}" x2="{wide - 16}" y1="{y:.1f}" y2="{y:.1f}"/>')
        out.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{v:g}</text>')
    for band in f.T:
        inside = band <= top
        if inside.sum() > 1:
            points = " ".join(f"{left + a * sx:.1f},{high - low - b * sy:.1f}" for a, b in zip(x[inside], band[inside]))
            out.append(f'<polyline class="first" points="{points}"/>')
    out.append(f'<text x="{(wide + left) / 2}" y="{high - 8}" text-anchor="middle">')
    out.append("share of a full swing from one cell to the next, along the load</text>")
    out.append(f'<text x="16" y="{high / 2}" text-anchor="middle" transform="rotate(-90 16 {high / 2})">')
    out.append("frequency in c/a</text></svg>")
    return "".join(out)


def card_page(card: Card, raw: list[RawResult] | None = None, design: Design | None = None) -> str:
    data = card.to_dict()
    about, rules, code = data["design"], data["recipe"], data["card_id"]
    name = escape(about["name"])
    reasons = "".join(f"<p><strong>Reason:</strong> {escape(t)}</p>" for t in data["reasons"])
    picture = f"<div style='flex:0 0 auto'>{design_image(design)}</div>" if design is not None else ""
    parts = [
        f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>{name}: referee card {code}</title>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        f"<style>{STYLE}</style></head><body><main><p class='soft'>MetaReferee card {code}</p>",
        f"<div class='top'><div><h1>{name}</h1><p><span class='verdict {card.verdict}'>{card.verdict}</span></p>",
        f"<p>{MEANING[card.verdict]}</p>{reasons}<p class='soft'>Track {escape(rules['track'])}, recipe ",
        f"{escape(rules['name'])} {escape(rules['version'])} ({escape(rules['status'])}), material ",
        f"{escape(data['material'])}. Tested on {escape(data['created'][:10])}.</p></div>{picture}</div>",
    ]
    rows = []
    for key, value in data["results"].items():
        label, unit, meaning = FIGURES.get(key, (key.replace("_", " "), "", ""))
        shown = _shown(value)
        if shown is not None:
            rows.append(
                (escape(label), escape(shown + (f" {unit}" if unit and value is not None else "")), escape(meaning))
            )
    if rows:
        parts += [
            "<h2>Results</h2>",
            curve_svg(raw or []),
            band_svg(data["results"]),
            _table(("Figure", "Value", "Meaning"), rows, (1,)),
        ]
    doubts = [
        (escape(DOUBTS.get(k, k.replace("_", " "))), f"{100 * v:.1f}%")
        for k, v in data["uncertainty"].items()
        if isinstance(v, (int, float))
    ]
    if doubts:
        parts += ["<h2>How certain is this?</h2>", _table(("Source of doubt", "Size"), doubts, (1,))]
    checks = [(escape(c["check"]), escape(c["verdict"]), escape(c["message"])) for c in data["checks"]]
    parts += ["<h2>Checks</h2>", _table(("Check", "Verdict", "What was found"), checks)]
    runs = [
        (
            f"{escape(e['engine'])} {escape(e['version'])}",
            escape(e["outcome"]) + (f": {escape(e['reason'])}" if e["reason"] else ""),
            escape(", ".join(f"{k.replace('_', ' ')} {number(v)}" for k, v in e["health"].items())),
            f"{e['seconds']:.3g} s",
        )
        for e in data["engines"]
    ]
    if runs:
        parts += ["<h2>Engine runs</h2>", _table(("Engine", "Outcome", "Health of the run", "Time"), runs, (3,))]
    notes = "".join(f"<li>{escape(t)}</li>" for t in data["notes"])
    parts += [
        f"<h2>Notes</h2><ul>{notes}</ul><h2>Repeat this result</h2>",
        f"<p><code>metareferee rerun {code}.card.json design.json</code></p>",
        f"<p class='soft'>Design <code>{escape(about['fingerprint'])}</code><br>Recipe ",
        f"<code>{escape(rules['fingerprint'])}</code><br>Content of this card <code>{data['content_hash']}</code></p>",
        f"<p class='soft'>Please cite: {escape(data['cite'])}</p></main></body></html>\n",
    ]
    return "".join(parts)


def badge(card: Card) -> str:
    """A small label for a project page. It names the recipe and never stands for safety."""
    left, right = "MetaReferee", f"{card.recipe['track']} {card.recipe['version']}: {card.verdict}"
    a, b = 12 + 6.6 * len(left), 12 + 6.6 * len(right)
    colour = {"scored": "#1f6b45", "unresolved": "#8a5a00"}.get(card.verdict, "#a32d22")
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{a + b:.0f}" height="20" role="img" '
        f'aria-label="{escape(left)}, {escape(right)}"><rect width="{a:.0f}" height="20" fill="#3c4350"/>'
        f'<rect x="{a:.0f}" width="{b:.0f}" height="20" fill="{colour}"/>'
        f'<g fill="#fff" font-family="Verdana,sans-serif" font-size="11"><text x="6" y="14">{escape(left)}</text>'
        f'<text x="{a + 6:.0f}" y="14">{escape(right)}</text></g></svg>\n'
    )
