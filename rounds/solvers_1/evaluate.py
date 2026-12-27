"""Compare all answers of the first solver round.

    python rounds/solvers_1/evaluate.py rounds/solvers_1/results           prints the tables
    python rounds/solvers_1/evaluate.py --check my-answer.csv              checks a file before you send it

An answer is a table with the columns part, strain and stress_MPa. Lines that begin with # describe the program.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys

import numpy as np

PARTS, STRAIN = "ABCD", 0.4
AT = np.linspace(0, STRAIN, 81)
ASKED = ("program", "element", "elements", "method", "contact", "hours", "who")
"""The descriptions that every answer needs."""


def read(path: pathlib.Path) -> tuple[dict[str, str], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """The descriptions and the curve of each part. Raises a ValueError that says what is wrong."""
    about, rows = {}, []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.startswith("#"):
            name, _, text = line[1:].partition(":")
            about[name.strip()] = text.strip()
        elif line.strip():
            rows.append((number, line))
    missing = [name for name in ASKED if not about.get(name)]
    if missing:
        raise ValueError(f"These descriptions are missing: {', '.join(missing)}. See template.csv.")
    if not rows or [w.strip() for w in rows[0][1].split(",")] != ["part", "strain", "stress_MPa"]:
        raise ValueError("The table must begin with the line: part,strain,stress_MPa")
    curves: dict[str, list[tuple[float, float]]] = {}
    for (number, _), words in zip(rows[1:], csv.reader(line for _, line in rows[1:])):
        try:
            part, strain, stress = words[0].strip(), float(words[1]), float(words[2])
        except (IndexError, ValueError):
            raise ValueError(f"Line {number} is not a part, a strain and a stress.") from None
        if part not in PARTS or not (0 <= strain <= 1 and np.isfinite(stress)):
            raise ValueError(f"Line {number}: the part must be A to D, and the strain a share between 0 and 1.")
        curves.setdefault(part, []).append((strain, stress))
    out = {}
    for part, points in curves.items():
        x, y = np.array(points).T
        if len(x) < 10 or (np.diff(x) <= 0).any():
            raise ValueError(f"Part {part} needs at least ten points with growing strain.")
        out[part] = x, y
    return about, out


def compare(answers: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]) -> list[dict]:
    """For each part and program: distance from the middle of all programs, and the energy.

    The middle is the median of all curves at each strain. The comparison of a part ends at the last strain that every
    program reached.
    """
    rows = []
    for part in PARTS:
        there = {name: curves[part] for name, curves in answers.items() if part in curves}
        if not there:
            continue
        end = min(min(x[-1], STRAIN) for x, _ in there.values())
        at = AT[AT <= end + 1e-9]
        table = np.array([np.interp(at, x, y) for x, y in there.values()])
        middle = np.median(table, axis=0)
        for name, y in zip(there, table):
            rows.append(
                {
                    "part": part,
                    "answer": name,
                    "compared_until": round(float(at[-1]), 4),
                    "distance": float(np.sqrt(((y - middle) ** 2).sum() / (middle**2).sum())),
                    "energy_MJ_per_m3": float(np.trapezoid(y, at)),
                    "energy_against_middle": float(np.trapezoid(y, at) / np.trapezoid(middle, at)),
                    "reached": float(there[name][0][-1]),
                }
            )
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("path", type=pathlib.Path)
    p.add_argument("--check", action="store_true", help="only check one file")
    a = p.parse_args()
    files = [a.path] if a.check else sorted(a.path.glob("*.csv"))
    answers = {}
    for f in files:
        try:
            about, curves = read(f)
        except ValueError as problem:
            sys.exit(f"{f.name}: {problem}")
        answers[f.stem] = curves
        print(f"{f.stem}: {about['program']}, parts {', '.join(sorted(curves))}")
    if a.check or not answers:
        return print("The file is complete." if a.check else "There are no answers yet.")
    rows = compare(answers)
    print("\n| Part | Answer | Compared until | Distance from the middle | Energy against the middle |")
    print("| --- | --- | --- | --- | --- |")
    for r in rows:
        print(f"| {r['part']} | {r['answer']} | {r['compared_until']:.0%} | {r['distance']:.1%} "
              f"| {r['energy_against_middle'] - 1:+.0%} |")  # fmt: skip
    distances = [r["distance"] for r in rows]
    print(f"\n{len(answers)} answers, typical distance {np.median(distances):.1%}, largest {max(distances):.1%}")


if __name__ == "__main__":
    main()
