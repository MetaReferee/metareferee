"""Do printing flaws change which lattice is the stiffest? PLAN.md explains the question and the sample.

python studies/imperfect_lattices/run.py calculate out --part 1/2      one half of the work, continues where it ended
python studies/imperfect_lattices/run.py report out                    tables and summary
python studies/imperfect_lattices/run.py two out                       extra: 1,000 copies each of two lattices
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
from collections.abc import Iterator

import numpy as np

from metareferee.core.cards_in import Recipe
from metareferee.core.design import Design, cube, struts_from_list
from metareferee.errors import RefereeError
from metareferee.geometry.library import STRUTS, textbook
from metareferee.geometry.struts import crossings, radius_for_density, strut_pieces
from metareferee.tracks.tolerance import run_tolerance

RANDOM, HALF_OF_THEM, DENSITY = 120, 60, 0.05
KINDS = {"all": {}, "thickness": {"joints": 0, "missing": 0}, "joints": {"thickness": 0, "missing": 0}}
KINDS |= {"missing": {"thickness": 0, "joints": 0}}
LEADS = (0, 0.02, 0.05, 0.1, 0.2, np.inf)
"""Classes of pairs: by how much the better perfect lattice is ahead."""


def random_lattice(seed: int) -> Design | None:
    """Joints at random places, joined by their shortest connections. None if the result is not usable."""
    rng = np.random.default_rng(seed)
    n, degree = int(rng.integers(2, 7)), rng.uniform(6, 14)
    x = rng.random((n, 3))
    steps = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij"), -1).reshape(-1, 3)
    pairs = []
    for i in range(n):
        for j in range(i, n):
            for step in steps:
                if i == j and tuple(step) <= (0, 0, 0):
                    continue  # the same strut seen from its other end, or a joint itself
                pairs.append((float(np.linalg.norm(x[j] + step - x[i])), i, j, tuple(int(c) for c in step)))
    pairs.sort()
    rows = [p[1:] for p in pairs[: round(n * degree / 2)]]
    if pairs[0][0] < 0.15:
        return None  # two joints almost at the same place
    s = struts_from_list(x, rows, 1.0)
    pieces = strut_pieces(s)
    if pieces.count != 1 or pieces.rank[0] != 3 or pieces.index[0] != 1 or crossings(s, np.eye(3)):
        return None
    return Design(f"random {seed}", struts_from_list(x, rows, radius_for_density(s, np.eye(3), DENSITY)), cube(1))


def jobs() -> Iterator[tuple[str, Design, dict[str, float], float]]:
    """Name, design, changed flaws, and size of the flaws compared with the recipe."""
    for name in STRUTS:
        for density in (0.05, 0.1, 0.2):
            for kind, changes in KINDS.items():
                yield f"{name}|{density}|{kind}|1", textbook(name, density=density, cell_mm=1.0), changes, 1.0
    found, seed = 0, 0
    while found < RANDOM:
        seed += 1
        d = random_lattice(seed)
        if d is None:
            continue
        found += 1
        for size in (1.0, 0.5, 2.0) if found <= HALF_OF_THEM else (1.0,):
            yield f"random-{seed}|{DENSITY}|all|{size:g}", d, {}, size


def calculate(folder: pathlib.Path, part: int, parts: int) -> None:
    path = folder / f"part{part}of{parts}.jsonl"
    done = {json.loads(line)["name"] for line in path.read_text().splitlines()} if path.exists() else set()
    recipe = Recipe.load("tolerance-stiffness")
    for number, (name, design, changes, size) in enumerate(jobs()):
        if number % parts != part - 1 or name in done:
            continue
        flaws = {k: size * v for k, v in (recipe.settings["flaws"] | changes).items()}
        r = Recipe(**{**recipe.__dict__, "settings": {**recipe.settings, "flaws": flaws}})
        try:
            card, _ = run_tolerance(design, r)
        except RefereeError as problem:
            row = {"name": name, "problem": problem.problem}
        else:
            row = {"name": name, "perfect": card.results["average_youngs_MPa"], "verdict": card.verdict}
            row |= {k: card.results[k] for k in ("retention", "retention_median", "retention_high", "failed_share")}
            row |= {"doubt": card.uncertainty["sampling"], "struts": len(design.shape.start)}
        with path.open("a") as f:
            f.write(json.dumps(row) + "\n")


def order_changes(perfect: np.ndarray, kept: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every pair: the lead of the better perfect lattice, and whether the flaws turn the order round."""
    i, j = np.triu_indices(len(perfect), 1)
    high, low = np.where(perfect[i] >= perfect[j], i, j), np.where(perfect[i] >= perfect[j], j, i)
    real = perfect * kept
    return perfect[high] / perfect[low] - 1, real[high] < real[low]


def safe_lead(lead: np.ndarray, changed: np.ndarray) -> float:
    """The smallest lead above which fewer than 5% of the pairs change their order."""
    order = np.argsort(-lead)
    share = np.cumsum(changed[order]) / np.arange(1, len(lead) + 1)
    bad = np.nonzero(share >= 0.05)[0]
    return float(lead[order][bad[0]]) if len(bad) else 0.0


def shares_by_lead(perfect: np.ndarray, kept: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Share of the pairs in each class of leads that change their order. times: how often each lattice counts."""
    i, j = np.triu_indices(len(perfect), 1)
    lead, changed = order_changes(perfect, kept)
    weight, kind = times[i] * times[j], np.digitize(lead, LEADS) - 1
    pairs = np.bincount(kind, weight, len(LEADS) - 1)
    return np.bincount(kind, weight * changed, len(LEADS) - 1) / np.maximum(pairs, 1e-300)


def report(folder: pathlib.Path) -> None:
    rows = [json.loads(line) for p in sorted(folder.glob("part*.jsonl")) for line in p.read_text().splitlines()]
    for r in rows:
        r["lattice"], r["density"], r["flaws"], r["size"] = r.pop("name").split("|")
    names = ["lattice", "density", "flaws", "size", "struts", "perfect", "retention", "retention_median"]
    names += ["retention_high", "doubt", "failed_share", "verdict", "problem"]
    rows.sort(key=lambda r: (r["lattice"], float(r["density"]), r["flaws"], float(r["size"])))
    with (folder / "retention.csv").open("w", newline="") as f:
        table = csv.DictWriter(f, names, restval="")
        table.writeheader()
        table.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    print("Textbook lattices: stiffness of the perfect lattice, retention, and order")
    for density in ("0.05", "0.1", "0.2"):
        for flat in (True, False):
            group = [r for r in rows if r["density"] == density and r["flaws"] == "all" and r["lattice"] in STRUTS]
            group = [r for r in group if (STRUTS[r["lattice"]]()[2].shape[0] == 2) == flat]
            before = sorted(group, key=lambda r: -r["perfect"])
            after = sorted(group, key=lambda r: -r["perfect"] * r["retention"])
            text = ", ".join(f"{r['lattice']} {r['perfect']:.5f} ({r['retention']:.2f})" for r in before)
            moved = [r["lattice"] for r in before] != [r["lattice"] for r in after]
            print(
                f"  {density}: {text}{'   ORDER CHANGES: ' + ', '.join(r['lattice'] for r in after) if moved else ''}"
            )
    out = []
    for size in ("0.5", "1", "2"):
        group = [r for r in rows if r["lattice"].startswith("random") and r["size"] == size and "perfect" in r]
        if len(group) < 3:
            continue
        perfect, kept = (np.array([r[k] for r in group]) for k in ("perfect", "retention"))
        lead, changed = order_changes(perfect, kept)
        print(f"Random lattices with {size} times the flaws: {len(group)} lattices, {len(lead)} pairs")
        print(f"  retention {np.quantile(kept, 0.1):.2f} to {np.quantile(kept, 0.9):.2f}, middle {np.median(kept):.2f}")
        print(f"  {changed.mean():.1%} of the pairs change their order, safe lead {safe_lead(lead, changed):.0%}")
        # pairs share lattices, so the range comes from drawing whole lattices again
        rng, n = np.random.default_rng(1), len(group)
        again = [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for _ in range(1000)]
        span = np.quantile([shares_by_lead(perfect, kept, w) for w in again], [0.025, 0.975], axis=0)
        best, kind = shares_by_lead(perfect, kept, np.ones(n)), np.digitize(lead, LEADS) - 1
        for k, share in enumerate(best):
            low, high, here = LEADS[k], LEADS[k + 1], kind == k
            row = [size, low, high, int(here.sum()), int(changed[here].sum())]
            out.append([*row, *(round(float(v), 4) for v in (share, span[0, k], span[1, k]))])
            print(
                f"  lead {low:.0%} to {high:.0%}: {share:.1%} of {here.sum()} pairs "
                f"(95% range {span[0, k]:.1%} to {span[1, k]:.1%})"
            )
    names = ["size_of_flaws", "lead_from", "lead_to", "pairs", "order_changes", "share", "range_low", "range_high"]
    with (folder / "pairs.csv").open("w", newline="") as f:
        csv.writer(f).writerows([names, *out])


def two_lattices(folder: pathlib.Path, first: str = "simple-cubic", second: str = "body-centred") -> None:
    """Added later: is the change of order of two textbook lattices more than chance? 1,000 copies of each."""
    r = Recipe.load("tolerance-stiffness")
    r, rows = Recipe(**{**r.__dict__, "settings": {**r.settings, "copies": 1000}}), []
    for density in (0.05, 0.1, 0.2):
        real = []
        for name in (first, second):
            _, raw = run_tolerance(textbook(name, density=density, cell_mm=1.0), r)
            card, _ = run_tolerance(textbook(name, density=density, cell_mm=1.0), r, quick=True)
            real.append((card.results["average_youngs_MPa"], np.asarray(raw[0].history["average_youngs_MPa"])))
        (a, x), (b, y) = real
        rng = np.random.default_rng(1)
        low_x, low_y = (np.quantile(v[rng.integers(0, len(v), (4000, len(v)))], 0.1, axis=1) for v in (x, y))
        span = np.quantile(low_x / low_y - 1, [0.025, 0.975])
        flawed = np.quantile(x, 0.1) / np.quantile(y, 0.1) - 1
        rows.append([density, *(round(float(v), 5) for v in (a / b - 1, flawed, *span))])
        print(f"{density}: {first} against {second}: perfect {a / b - 1:+.2%}, with flaws {flawed:+.2%} ({span})")
    with (folder / "two_lattices.csv").open("w", newline="") as f:
        names = ["density", "lead_perfect", "lead_with_flaws", "range_low", "range_high"]
        csv.writer(f).writerows([names, *rows])


def main() -> None:
    p = argparse.ArgumentParser(description="Stiffness of imperfect lattices.")
    p.add_argument("action", choices=["calculate", "report", "two"])
    p.add_argument("out")
    p.add_argument("--part", default="1/1")
    a = p.parse_args()
    folder = pathlib.Path(a.out)
    folder.mkdir(parents=True, exist_ok=True)
    if a.action == "calculate":
        calculate(folder, *map(int, a.part.split("/")))
    else:
        report(folder) if a.action == "report" else two_lattices(folder)


if __name__ == "__main__":
    main()
