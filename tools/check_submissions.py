"""Look at the submissions of a pull request, without running anything that came with them.

    python tools/check_submissions.py INCOMING KNOWN

INCOMING: folder with the files of the pull request. KNOWN: the same folder before the change. Only folders below
`submissions` that are new or changed are examined. Everything in them is read as data and never started. The result is
printed, and on GitHub it also appears on the summary page of the check.
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import sys

from metareferee import prediction, submission
from metareferee.errors import RefereeError

ALLOWED = {".json", ".npz", ".npy", ".csv", ".md", ".txt"}
LARGEST_FILE, LARGEST_FOLDER = 2_000_000, 300_000_000
MOST_FILES = 25_000
NAME = re.compile(r"[a-z0-9][a-z0-9-]{1,60}")
SHOWN = 20
"""Longer lists of problems are cut, because nobody reads them."""


def codes(folder: pathlib.Path) -> dict[str, str]:
    """Check sum of every ordinary file below a folder. Links are listed as such and never followed."""
    out = {}
    for path in sorted(folder.rglob("*")):
        name = path.relative_to(folder).as_posix()
        if path.is_symlink():
            out[name] = "link"
        elif path.is_file():
            out[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def look(folder: pathlib.Path) -> list[str]:
    """All problems of one submission."""
    if not NAME.fullmatch(folder.name):
        return ["The name of the folder may only hold small letters, digits and hyphens."]
    files = [p for p in folder.rglob("*") if p.is_symlink() or p.is_file()]
    if any(p.is_symlink() for p in files):
        return ["The folder holds a link to another place. Please replace it by the file itself."]
    if len(files) > MOST_FILES:
        return [f"The folder holds {len(files)} files, and {MOST_FILES} are allowed."]
    problems = []
    for p in files:
        name = p.relative_to(folder).as_posix()
        if p.suffix.lower() not in ALLOWED:
            problems.append(f"{name}: files of this kind are not needed here. Allowed: {', '.join(sorted(ALLOWED))}.")
        elif p.stat().st_size > LARGEST_FILE:
            problems.append(f"{name}: the file is larger than {LARGEST_FILE / 1e6:.0f} MB.")
    if sum(p.stat().st_size for p in files) > LARGEST_FOLDER:
        problems.append(f"The folder is larger than {LARGEST_FOLDER / 1e6:.0f} MB.")
    if problems:
        return problems
    try:
        if (folder / "predictions.json").is_file():  # Track P: curves instead of designs
            data = prediction.read_predictions(folder / "predictions.json")
            empty = prediction.score(data, prediction.PredictionSet.load(data["set"]))["cells_without_prediction"]
            return [f"Cells without a curve: {empty}. Each of them would count as an error of 1."] if empty else []
        return submission.check(submission.read_submission(folder))
    except RefereeError as problem:
        return [str(problem)]


def examine(incoming: pathlib.Path, known: pathlib.Path) -> dict[str, list[str]]:
    """Problems of every submission that is new or changed. An empty list means that all is well."""
    here, before = incoming / "submissions", known / "submissions"
    found = {}
    for folder in sorted(p for p in here.iterdir() if p.is_dir() or p.is_symlink()) if here.is_dir() else []:
        if folder.is_symlink():
            found[folder.name] = ["The folder is a link to another place."]
        elif codes(folder) != (codes(before / folder.name) if (before / folder.name).is_dir() else {}):
            found[folder.name] = look(folder)
    return found


def text_of(found: dict[str, list[str]]) -> str:
    if not found:
        return "No submission was added or changed.\n"
    out = []
    for name, problems in found.items():
        out.append(f"## {name}\n")
        if not problems:
            out.append("Everything looks right. The maintainers will now calculate the score.\n")
            continue
        out += [f"- {p}" for p in problems[:SHOWN]]
        if len(problems) > SHOWN:
            out.append(f"- and {len(problems) - SHOWN} more problems of this kind")
        out.append("")
    return "\n".join(out)


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    found = examine(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
    text = text_of(found)
    print(text)
    page = os.environ.get("GITHUB_STEP_SUMMARY")
    if page:
        with open(page, "a", encoding="utf-8") as f:
            f.write(text)
    return int(any(found.values()))


if __name__ == "__main__":
    sys.exit(main())
