"""Write the tables of README.md from the facts that the training program and the referee wrote.

    python training/fast_guesser/report.py                 write the tables
    python training/fast_guesser/report.py trained.txt     add new experiments first
    python training/fast_guesser/report.py --check         only say whether the tables are up to date

The file with new experiments holds one line for each training. It begins with TRAINED and comes from train.py. All
experiments are kept in experiments.json. The two finished networks bring their own facts, and their results in Track P
stand in results/.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

from metareferee.guess import LEVELS, about

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parents[1]
PAGE, KEPT = HERE / "README.md", HERE / "experiments.json"
FAMILIES = ("honeycomb", "re-entrant", "noise", "symmetric", "voronoi")
KNOWN, NEW, RANGE = 0.08, 0.15, (0.87, 0.93)
"""What the plan of the project asked for: errors for known and for new families, and the share of right ranges."""
CHANGES = ("level", "share", "without", "blind", "shuffled")
USUAL = {"share": 1.0, "shuffled": False, "without": None, "blind": []}


def percent(v: float) -> str:
    return f"{100 * v:.1f}%" if v < 0.1 else f"{100 * v:.0f}%"


def met(yes: bool) -> str:
    return "**Yes.**" if yes else "**No.**"


def table(head: str, rows: list[tuple[str, list[str]]], columns=LEVELS) -> str:
    lines = [[head, *(f"`{n}`" for n in columns)], ["---"] * (1 + len(columns)), *([n, *v] for n, v in rows)]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def official(level: str) -> dict:
    """The score of the finished network in Track P, for the 160 cells of the test set."""
    return json.loads((ROOT / f"results/fast-guesser-{level}-2d-test.forecast.json").read_text(encoding="utf-8"))


def experiments() -> list[dict]:
    return json.loads(KEPT.read_text(encoding="utf-8")) if KEPT.is_file() else []


def add(lines: list[str]) -> None:
    """Keep the results of new trainings. A training with the same settings replaces the old one."""
    kept = {json.dumps([r[k] for k in CHANGES]): r for r in experiments()}
    names = ("cells", "median_error", "nine_in_ten_below", "by_family", "inside_range", "inside_range_by_family")
    for x in lines:
        if x.startswith("TRAINED "):
            r = json.loads(x[8:])
            r["test"] = {n: r["test"][n] for n in (*names, "best_tenth_found") if n in r["test"]}
            kept[json.dumps([r[k] for k in CHANGES])] = {k: r[k] for k in (*CHANGES, "test")}
    KEPT.write_text("[\n" + ",\n".join(json.dumps(kept[k]) for k in sorted(kept)) + "\n]\n", encoding="utf-8")


def find(level: str, **wanted) -> dict | None:
    fits = [r for r in experiments() if r["level"] == level and all(r[k] == v for k, v in (USUAL | wanted).items())]
    return fits[0]["test"] if fits else None


def quality() -> str:
    """Two tables: against the official test, and against the coarser test from which the networks have learned."""
    scores, facts = [official(n) for n in LEVELS], [about(n)["test"] for n in LEVELS]
    best = "Cells of the best tenth for energy that the guess also puts into its best tenth"
    first = [
        ("Typical error of the curve (median)", [percent(r["median_error"]) for r in scores]),
        ("Average error", [percent(r["capped_error"]) for r in scores]),
        (
            "Complete curves inside the stated range (promised: 90%)",
            [f"{r['ranges']['found_share']:.0%}" for r in scores],
        ),
        (best, [f"{r['best_tenth_found']:.0%}" for r in scores]),
        ("Time for one cell", [f"{r['seconds_per_cell']:.1g} s" for r in scores]),
    ]
    second = [
        ("Typical error of the curve (median)", [percent(f["median_error"]) for f in facts]),
        ("Nine in ten cells stay below", [percent(f["nine_in_ten_below"]) for f in facts]),
        *((f"Typical error, {n}", [percent(f["by_family"][n]) for f in facts]) for n in FAMILIES),
        (best, [f"{f['best_tenth_found']:.0%}" for f in facts]),
    ]
    return (
        table(f"Against the official test, {scores[0]['cells']} cells", first)
        + "\n\n"
        + table(f"Against the coarser test of the data set, {facts[0]['cells']} cells", second)
    )


def requirements() -> str:
    """What the plan asked for before the networks may be called ready, and what came out."""

    def new(level: str) -> str:
        found = {n: find(level, without=n) for n in FAMILIES}
        found = {n: t["by_family"][n] for n, t in found.items() if t}
        if not found:
            return "–"
        worst = max(found, key=lambda n: found[n])
        seen = "" if len(found) == len(FAMILIES) else f", {len(found)} of {len(FAMILIES)} families are done"
        return f"{met(found[worst] <= NEW)} At worst {percent(found[worst])} ({worst}{seen})"

    known = {n: about(n)["test"]["median_error"] for n in LEVELS}
    inside = {n: official(n)["ranges"]["found_share"] for n in LEVELS}
    return table(
        "What we asked for",
        [
            (
                f"The typical error is at most {KNOWN:.0%} for families that the network knows",
                [f"{met(v <= KNOWN)} {percent(v)}" for v in known.values()],
            ),
            (f"It is at most {NEW:.0%} for a family that the network has never seen", [new(n) for n in LEVELS]),
            (
                f"{RANGE[0]:.0%} to {RANGE[1]:.0%} of all complete curves lie inside the stated range",
                [f"{met(RANGE[0] <= v <= RANGE[1])} {v:.0%}" for v in inside.values()],
            ),
        ],
    )


def studies() -> str:
    """Three tables: less data, changed inputs, and families that were left out."""

    def row(name: str, value, **wanted) -> tuple[str, list[str]]:
        found = [find(n, **wanted) for n in LEVELS]
        return name, [value(t) if t else "–" for t in found]

    def error(t: dict) -> str:
        return percent(t["median_error"])

    def left_out(n: str):
        return lambda t: f"{percent(t['by_family'][n])}, {t['inside_range_by_family'][n]:.0%} inside the range"

    data = [row(f"{share:.0%}", error, share=share) for share in (0.1, 0.25, 0.5, 1.0)]
    inputs = [
        row("Nothing", error),
        row("The network does not see the picture", error, blind=["picture"]),
        row("It does not see the numbers for the shape", error, blind=["shape"]),
        row("It does not see the stiffness, the stress and the buckling", error, blind=["load"]),
        row("The answers are mixed up", error, shuffled=True),
    ]
    families = [row(n, left_out(n), without=n) for n in FAMILIES]
    return "\n\n".join(
        table(head, rows)
        for head, rows in (
            ("Share of the training cells", data),
            ("What is changed", inputs),
            ("Family that is left out of the training", families),
        )
    )


def filled(text: str) -> str:
    """The page with new tables. Each table stands between two marks that readers do not see."""
    for mark, new in (("quality", quality()), ("requirements", requirements()), ("studies", studies())):
        text, count = re.subn(
            rf"(<!-- {mark} -->\n).*?(\n<!-- end -->)", lambda m, n=new: m[1] + n + m[2], text, flags=re.S
        )
        if count != 1:
            raise SystemExit(f"The marks for the table '{mark}' are missing in {PAGE.name}.")
    return text


def main() -> int:
    for path in sys.argv[1:]:
        if path != "--check":
            add(pathlib.Path(path).read_text(encoding="utf-8").splitlines())
    old = PAGE.read_text(encoding="utf-8")
    new = filled(old)
    if "--check" in sys.argv:
        print("The tables are up to date." if new == old else "The tables are old. Please run this program again.")
        return int(new != old)
    PAGE.write_text(new, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
