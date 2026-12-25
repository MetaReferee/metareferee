"""Submissions to Track T: a folder with design files and one file `submission.json` that explains them.

    my-method/
        submission.json       who, how, for which targets, and which design files belong to which target
        designs/...           design files in any format that the referee can read

`check` finds mistakes within seconds. `test` crushes every design, and it continues where it was stopped. `report` puts
the results together. Curves that a submitter calculated are never used: the referee simulates every design again.
"""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from metareferee import __version__
from metareferee.cards.card import Card
from metareferee.checks import check_design
from metareferee.core.cards_in import Recipe, TargetSet
from metareferee.core.design import Design, read_json
from metareferee.core.fingerprint import exact_fingerprint
from metareferee.core.progress import tell
from metareferee.core.schema import check_schema
from metareferee.errors import FileError, RefereeError
from metareferee.metrics.curves import summarise
from metareferee.readers import read_design
from metareferee.stats.compare import mean_range
from metareferee.tracks.target import run_target


@dataclass(frozen=True)
class Submission:
    folder: pathlib.Path
    about: dict[str, Any]
    targets: TargetSet
    designs: dict[str, tuple[pathlib.Path, ...]]

    @property
    def tries(self) -> int:
        return int(self.about["tries"])


def _inside(folder: pathlib.Path, name: str) -> pathlib.Path:
    """A design file must lie inside the folder of the submission, also when somebody tries a trick."""
    path = (folder / name).resolve()
    if pathlib.PurePosixPath(name).is_absolute() or folder.resolve() not in path.parents:
        raise FileError("A design file must lie inside the folder of the submission.", source=name)
    if not path.is_file():
        raise FileError("This design file does not exist.", source=name)
    return path


def read_submission(folder: str | pathlib.Path, targets: TargetSet | None = None) -> Submission:
    """Read the explanation, and make sure that all named files exist."""
    folder = pathlib.Path(folder)
    source = folder / "submission.json"
    data = read_json(source)
    check_schema("submission", data, source=str(source))
    targets = targets or TargetSet.load(data["targets"])
    if targets.name != data["targets"]:
        raise FileError(f"The submission belongs to the targets '{data['targets']}'.", source=str(source))
    unknown = [n for n in data["designs"] if n not in targets.curves]
    if unknown:
        raise FileError(f"The target '{unknown[0]}' does not belong to the set {targets.name}.", source=str(source))
    designs = {}
    for name, files in data["designs"].items():
        if len(files) > data["tries"]:
            raise FileError(
                f"The target '{name}' has {len(files)} designs, but only {data['tries']} are announced.",
                source=str(source),
            )
        designs[name] = tuple(_inside(folder, f) for f in files)
    return Submission(folder, data, targets, designs)


def read_cell(path: pathlib.Path) -> Design:
    """Read one submitted design. A table of pixels (.npy) needs no size, because the curve does not depend on it."""
    return read_design(path, voxel_mm=0.1) if path.suffix.lower() == ".npy" else read_design(path)


def check(s: Submission) -> list[str]:
    """Problems that would cost the submitter points. An empty list means that everything looks right."""
    problems = []
    missing = [n for n in s.targets.curves if not s.designs.get(n)]
    if missing:
        problems.append(f"{len(missing)} targets have no design, and each counts as an error of 1. First: {missing[0]}")
    seen: dict[str, str] = {}
    for name, files in s.designs.items():
        for path in files:
            short = str(path.relative_to(s.folder.resolve()))
            try:
                design = read_cell(path)
                report = check_design(design)
            except RefereeError as problem:
                problems.append(f"{short}: {problem}")
                continue
            if design.dim != 2:
                problems.append(f"{short}: this design is not a plane cell.")
            elif not report.ok:
                problems.append(f"{short}: {report.reasons[0]}")
            code = f"{name} {exact_fingerprint(design)}"
            if code in seen:
                problems.append(f"{short}: the same design as {seen[code]}, so this try is wasted.")
            seen.setdefault(code, short)
    return problems


def _attempts(s: Submission) -> list[tuple[str, int, pathlib.Path]]:
    return [(name, k, path) for name in s.targets.curves for k, path in enumerate(s.designs.get(name, ()))]


def test(s: Submission, out: str | pathlib.Path, *, part: int = 1, parts: int = 1, quick: bool = False) -> None:
    """Crush all designs, or one of several equal parts of them, and save one small file for each."""
    folder = pathlib.Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    chosen = _attempts(s)[part - 1 :: parts]
    for number, (name, k, path) in enumerate(chosen, 1):
        goal = folder / f"{name}.{k}.json"
        if goal.exists():
            continue
        tell(f"Design {number} of {len(chosen)}: target {name}, try {k + 1}.")
        row = _one(s, name, path, quick)
        goal.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")


def _one(s: Submission, name: str, path: pathlib.Path, quick: bool) -> dict[str, Any]:
    row: dict[str, Any] = {"target": name, "file": str(path.relative_to(s.folder.resolve())), "quick": quick}
    try:
        design = read_cell(path)
        card, _ = run_target(design, s.targets, name, quick=quick)
    except RefereeError as problem:
        return row | {"verdict": "failed", "reasons": [str(problem)], "error": None}
    data = Card.to_dict(card)
    return row | {
        "verdict": card.verdict, "reasons": card.reasons, "error": data["results"].get("curve_error"),
        "shape_error": data["results"].get("shape_error"), "design": data["design"]["fingerprint"],
        "relative_density": data["results"].get("relative_density"), "uncertainty": data["uncertainty"],
        "strain": data["results"].get("strain"), "stress_MPa": data["results"].get("stress_MPa"),
        "metareferee": __version__,
    }  # fmt: skip


def report(s: Submission, out: str | pathlib.Path) -> dict[str, Any]:
    """The score of a submission. For each target, the best of its designs counts."""
    folder, best = pathlib.Path(out), {}
    recipe = Recipe.load(s.targets.recipe)
    waiting = [f"{n}.{k}" for n, k, _ in _attempts(s) if not (folder / f"{n}.{k}.json").exists()]
    if waiting:
        raise RefereeError(f"{len(waiting)} designs have not been tested yet. First: {waiting[0]}")
    counts = {"scored": 0, "unresolved": 0, "rejected": 0, "failed": 0}
    quick = False
    for name in s.targets.curves:
        rows = [json.loads((folder / f"{name}.{k}.json").read_text()) for k in range(len(s.designs.get(name, ())))]
        for r in rows:
            counts[r["verdict"]] += 1
            quick |= r["quick"]
        usable = [r for r in rows if r["error"] is not None]
        chosen = min(usable, key=lambda r: r["error"], default=None)
        best[name] = None if chosen is None else {k: chosen[k] for k in ("error", "shape_error", "design", "verdict")}
    errors = [b["error"] if b else None for b in best.values()]
    total = summarise(errors)
    capped = np.array([1.0 if e is None else min(e, 1.0) for e in errors])
    low, high = mean_range(capped) if len(capped) > 1 else (total.capped, total.capped)
    kinds = {k: [c for c, n in zip(capped, best) if s.targets.kinds[n] == k] for k in ("cell", "wish")}
    return {
        "schema": "metareferee/score/1",
        "method": s.about["method"],
        "submitted_by": s.about["submitted_by"],
        "training": s.about["training"],
        "track": "T",
        "targets": s.targets.name,
        "tries": s.tries,
        "recipe": f"{recipe.name} {recipe.version}",
        "recipe_fingerprint": recipe.fingerprint,
        "material": s.targets.material,
        "quick": quick,
        "metareferee": __version__,
        "capped_error": total.capped,
        "capped_error_range": [low, high],
        "median_error": total.median,
        "share_below_10_percent": total.share_below_10_percent,
        "capped_error_by_kind": {k: float(np.mean(v)) for k, v in kinds.items() if v},
        "targets_without_result": total.failed,
        "designs": counts,
        "best": best,
    }
