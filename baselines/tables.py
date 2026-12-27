"""Write the result tables of baselines/README.md from the reports in results/.

python baselines/tables.py            write the tables
python baselines/tables.py --check    only say whether they are up to date
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).parents[1]
PAGE = ROOT / "baselines/README.md"
NOT_YET = "The official tests are still running. This table will follow."


def reports(ending: str) -> dict[str, list[dict]]:
    """All reports of our own methods, grouped by the set of questions. The best one comes first."""
    sets: dict[str, list[dict]] = {}
    for path in sorted((ROOT / "results").glob(f"*{ending}")):
        r = json.loads(path.read_text(encoding="utf-8"))
        if r["submitted_by"] == "MetaReferee" and not r.get("quick"):
            sets.setdefault(r.get("targets") or r["set"], []).append(r)
    return {n: sorted(v, key=lambda r: (r.get("tries", 1), r["capped_error"])) for n, v in sorted(sets.items())}


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def average(r: dict) -> str:
    low, high = r["capped_error_range"]
    return f"**{r['capped_error']:.3f}** ({low:.3f} to {high:.3f})"


def predictions() -> str:
    """Track P."""
    out = []
    for name, found in reports(".forecast.json").items():
        rows = []
        for r in found:
            inside, seconds = r.get("ranges", {}), r.get("seconds_per_cell") or 0
            sure = f"{inside['found_share']:.0%} (promised: {inside['stated_share']:.0%})" if inside else "none"
            time = "less than 0.1 s" if seconds < 0.1 else f"{seconds:.2g} s"
            numbers = [f"{r['median_error']:.3f}", f"{r['best_tenth_found']:.0%}", sure, time]
            rows.append([r["method"]["name"], average(r), *numbers])
        head = ["Baseline", "Average error (95% range)", "Median error", "Best tenth found"]
        head += ["Curves inside the stated range", "Time per cell"]
        out.append(f"The set `{name}` with {found[0]['cells']} cells:\n\n{table(head, rows)}")
    return "\n\n".join(out) or NOT_YET


def designs() -> str:
    """Track T."""
    out = []
    for name, found in reports(".score.json").items():
        rows = []
        for r in found:
            close = f"{r['share_below_10_percent']:.0%}"
            rows.append([r["method"]["name"], str(r["tries"]), average(r), f"{r['median_error']:.3f}", close])
        head = ["Baseline", "Tries for each target", "Average error (95% range)", "Median error", "Errors below 0.1"]
        out.append(f"The set `{name}` with {len(found[0]['best'])} targets:\n\n{table(head, rows)}")
    return "\n\n".join(out) or NOT_YET


def filled(text: str) -> str:
    """The page with new tables. Each table stands between two marks that readers do not see."""
    for mark, new in (("designs", designs()), ("predictions", predictions())):
        text, count = re.subn(
            rf"(<!-- {mark} -->\n).*?(\n<!-- end -->)", lambda m, n=new: m[1] + n + m[2], text, flags=re.S
        )
        if count != 1:
            raise SystemExit(f"The marks for the table '{mark}' are missing in {PAGE.name}.")
    return text


def main() -> int:
    old = PAGE.read_text(encoding="utf-8")
    new = filled(old)
    if "--check" in sys.argv:
        print(
            "The tables are up to date."
            if new == old
            else "The tables are old. Please run this program without --check."
        )
        return int(new != old)
    PAGE.write_text(new, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
