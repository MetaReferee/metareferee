"""Plant small errors in the code and count how many of them the tests notice.

A test suite that never fails proves little. This program changes one small thing at a time in a copy of the code,
for example a plus into a minus, and runs the tests. An error that no test notices shows where a test is missing.

    python tools/plant_errors.py out.json --count 200 --seed 1
    python tools/plant_errors.py out.json --count 30 --files metrics/curves.py
    python tools/plant_errors.py out.json --count 400 --part 3/16        the third of 16 equal parts
    python tools/plant_errors.py --summary part1.json part2.json         put finished parts together
    python tools/plant_errors.py out.json --again former.json            plant only those that nobody noticed before

The result lists every planted error with the first test that noticed it. Some changes have no effect on any result,
for example a slightly different limit for "almost zero". A person or an assistant has to look at each of them. The
file harmless_changes.json lists those that were judged, with the reason, so that everybody can disagree.
"""

from __future__ import annotations

import argparse
import ast
import functools
import json
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/metareferee"
HARMLESS = pathlib.Path(__file__).with_name("harmless_changes.json")

# source file: the tests that are tried first. All other quick tests follow when none of them fails.
TESTS = {
    "core/encoding.py": ["design"],
    "core/design.py": ["design"],
    "core/fingerprint.py": ["design", "checks"],
    "geometry/struts.py": ["struts", "design", "checks"],
    "geometry/grids.py": ["checks", "raster"],
    "geometry/equations.py": ["equations"],
    "geometry/raster.py": ["raster", "checks"],
    "geometry/library.py": ["struts", "stiffness_engines"],
    "geometry/quads.py": ["quads"],
    "readers/arrays.py": ["readers"],
    "readers/grids.py": ["readers"],
    "readers/meshes.py": ["readers", "raster"],
    "readers/strut_graphs.py": ["readers"],
    "readers/surfaces.py": ["readers", "equations"],
    "checks/validity.py": ["checks"],
    "checks/printability.py": ["checks"],
    "checks/copies.py": ["checks"],
    "metrics/curves.py": ["metrics"],
    "metrics/energy.py": ["metrics"],
    "metrics/stiffness.py": ["metrics", "stiffness_engines"],
    "metrics/testdata.py": ["testdata"],
    "stats/compare.py": ["stats"],
    "engines/beams.py": ["stiffness_engines"],
    "engines/blocks.py": ["stiffness_engines"],
    "engines/frames.py": ["frames"],
    "engines/modes.py": ["modes", "crushing_track"],
    "tracks/stiffness.py": ["tracks"],
    "cards/card.py": ["cards"],
    "core/cards_in.py": ["design", "tracks"],
    "core/result.py": ["cards", "crushing_track"],
    "defects/__init__.py": ["defects"],
    "tracks/tolerance.py": ["defects"],
    "tracks/crushing.py": ["crushing_track"],
    "engines/native/crush.py": ["crushing_engine", "crushing_track"],
    "engines/native/engine.py": ["crushing_track", "crushing_engine"],
    "engines/native/kernels.py": ["crushing_engine"],
    "engines/native/fast.py": ["fast_engine", "crushing_engine"],
    "engines/native/fast.c": ["fast_engine", "crushing_engine"],
    "engines/native/compiler.py": ["fast_engine", "strut_engine"],
    "engines/native/struts.c": ["strut_engine"],
    "engines/native/struts.py": ["strut_engine"],
    "engines/native/shells.c": ["shell_engine"],
    "engines/native/shells.py": ["shell_engine"],
    "engines/native/walls.py": ["shell_engine"],
    "engines/native/solids.c": ["solid_engine"],
    "engines/native/solids.py": ["solid_engine"],
    "engines/native/bodies.py": ["solid_engine"],
    "geometry/bricks.py": ["solid_engine"],
    "geometry/shells.py": ["shell_engine"],
    "engines/native/lattice.py": ["strut_engine"],
    "engines/native/plain.py": ["own_cell", "fast_engine"],
    "engines/stability.py": ["stability_track"],
    "engines/waves.py": ["waves"],
    "geometry/curves.py": ["curves"],
    "geometry/density.py": ["targets_and_energy", "families"],
    "geometry/families.py": ["families"],
    "prediction.py": ["prediction"],
    "tracks/cracks.py": ["cracks"],
    "tracks/energy.py": ["targets_and_energy"],
    "tracks/graded.py": ["graded"],
    "tracks/references.py": ["targets_and_energy", "stability_track"],
    "tracks/reuse.py": ["reuse"],
    "tracks/size.py": ["size"],
    "tracks/stability.py": ["stability_track"],
    "tracks/target.py": ["targets_and_energy"],
    "tracks/waves.py": ["waves"],
    "submission.py": ["targets_and_energy", "submission_check"],
    "exchange.py": ["exchange"],
    "exchange_space.py": ["exchange_space"],
    "guess/__init__.py": ["guess", "strut_numbers"],
    "guess/network.py": ["guess"],
    "guess/numbers.py": ["guess"],
    "guess/struts.py": ["strut_numbers"],
    "geometry/trusses.py": ["trusses"],
    "teacher.py": ["teacher"],
}
QUICK = "design struts readers equations raster metrics stats frames cards tracks testdata checks quads planted".split()
SLOW = (
    "curves families modes defects stability_track waves size reuse graded cracks prediction targets_and_energy "
    "crushing_track stiffness_engines fast_engine crushing_engine strut_engine shell_engine solid_engine exchange "
    "exchange_space guess strut_numbers trusses teacher baselines own_cell submission_check yaml_files website "
    "validation assistant cli examples studies docs"
).split()
PHYSICS = (
    "engines/",
    "geometry/",
    "metrics/",
    "stats/",
    "tracks/",
    "defects/",
    "guess/",
    "prediction.py",
    "teacher.py",
)
"""Folders with calculations. The others hold formats, readers, checks and cards."""

SWAPS: dict[type, type] = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
    ast.Mult: ast.Div,
    ast.Div: ast.Mult,
    ast.Lt: ast.GtE,
    ast.LtE: ast.Gt,
    ast.Gt: ast.LtE,
    ast.GtE: ast.Lt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.And: ast.Or,
    ast.Or: ast.And,
}
NAMES = {"sin": "cos", "cos": "sin", "min": "max", "max": "min", "argmin": "argmax", "argmax": "argmin", "any": "all"}
NAMES |= {"all": "any", "minimum": "maximum", "maximum": "minimum", "floor": "ceil", "ceil": "floor"}


def relevant(tree: ast.AST) -> Iterator[ast.AST]:
    """All parts of the code apart from texts, error messages and type notes."""
    for child in ast.iter_child_nodes(tree):
        if isinstance(child, (ast.Raise, ast.JoinedStr, ast.Import, ast.ImportFrom)):
            continue
        if isinstance(child, ast.Expr) and isinstance(child.value, ast.Constant):
            continue
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Name) and child.func.id.endswith("Error"):
            continue
        yield child
        if isinstance(child, ast.AnnAssign):
            if child.value is not None:
                yield child.value
                yield from relevant(child.value)
            continue
        if isinstance(child, ast.arg):
            continue
        yield from relevant(child)


def places(tree: ast.AST) -> list[tuple[ast.AST, str, Callable[[], None]]]:
    """Every place where an error can be planted: the part, a description, and the action that plants it."""
    out: list[tuple[ast.AST, str, Callable[[], None]]] = []

    def swap(node: ast.AST, field: str, index: int | None, new: ast.AST) -> Callable[[], None]:
        def act() -> None:
            if index is None:
                setattr(node, field, new)
            else:
                getattr(node, field)[index] = new

        return act

    for node in relevant(tree):
        if isinstance(node, (ast.BinOp, ast.BoolOp, ast.AugAssign)) and type(node.op) in SWAPS:
            text_like = isinstance(node, ast.BinOp) and any(
                isinstance(side, ast.JoinedStr) or (isinstance(side, ast.Constant) and isinstance(side.value, str))
                for side in (node.left, node.right)
            )
            if not text_like:
                new = SWAPS[type(node.op)]
                name = f"{type(node.op).__name__} becomes {new.__name__}"
                out.append((node, name, swap(node, "op", None, new())))
        elif isinstance(node, ast.Compare):
            for k, op in enumerate(node.ops):
                if type(op) in SWAPS:
                    new = SWAPS[type(op)]
                    out.append((node, f"{type(op).__name__} becomes {new.__name__}", swap(node, "ops", k, new())))
        elif isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if isinstance(node.value, float) and abs(node.value) < 1e-4:
                if node.value != 0:
                    continue  # limits for "almost zero"
            value = node.value + 1 if isinstance(node.value, int) else node.value * 1.1 or 0.1
            out.append((node, f"{node.value} becomes {value:g}", swap(node, "value", None, value)))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            out.append((node, "'not' disappears", swap(node, "op", None, ast.UAdd())))
        elif (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.USub)
            and not isinstance(node.operand, ast.Constant)
        ):
            out.append((node, "a minus sign disappears", swap(node, "op", None, ast.UAdd())))
        elif isinstance(node, ast.Attribute) and node.attr in NAMES:
            out.append((node, f"{node.attr} becomes {NAMES[node.attr]}", swap(node, "attr", None, NAMES[node.attr])))
        elif isinstance(node, ast.Name) and node.id in NAMES and isinstance(node.ctx, ast.Load):
            out.append((node, f"{node.id} becomes {NAMES[node.id]}", swap(node, "id", None, NAMES[node.id])))
    return out


C_SWAPS = {"+": "-", "-": "+", "*": "/", "/": "*", "+=": "-=", "-=": "+=", "*=": "/=", "/=": "*=", "<": ">=", ">=": "<"}
C_SWAPS |= {">": "<=", "<=": ">", "==": "!=", "!=": "==", "&&": "||", "||": "&&", "MAX(": "MIN(", "MIN(": "MAX("}
C_TOKEN = re.compile(
    r"(?<= )(?:[-+*/]=?|[<>]=?|[=!]=|&&|\|\|)(?= )|\bM(?:AX|IN)\(|(?<![\w.\[\"])\d+(?:\.\d+)?(?:e-?\d+)?(?![\w.\]])"
)


def places_in_c(text: str) -> list[tuple[int, str, Callable[[], str]]]:
    """The same for C code: line, description, and the action that returns the changed code."""
    out: list[tuple[int, str, Callable[[], str]]] = []
    code = re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m[0]), text, flags=re.S)  # without the comments
    begin = 0
    for number, line in enumerate(code.splitlines(keepends=True), 1):
        if not line.startswith("#"):
            for m in C_TOKEN.finditer(line):
                token = m[0]
                if token in C_SWAPS:
                    new = C_SWAPS[token]
                elif token[0].isdigit() and not 0 < float(token) < 1e-4:
                    new = f"{float(token) * 1.1:g}" if "." in token else str(int(float(token)) + 1)
                else:
                    continue
                a, b = begin + m.start(), begin + m.end()
                act = functools.partial("".join, (text[:a], new, text[b:]))
                out.append((number, f"{token.strip('(')} becomes {new.strip('(')}", act))
        begin += len(line)
    return out


def errors_in(name: str, text: str) -> list[tuple[int, str, Callable[[], str]]]:
    """Every error that can be planted in a file: line, description, and the action that returns the changed code."""
    if name.endswith(".c"):
        return places_in_c(text)
    tree = ast.parse(text)

    def change(act: Callable[[], None]) -> str:
        act()
        return ast.unparse(tree)

    return [(getattr(node, "lineno", 1), what, functools.partial(change, act)) for node, what, act in places(tree)]


def translates(path: pathlib.Path) -> bool:
    """A change in C code can make it meaningless. The compiler notices this, so such an error proves nothing."""
    command = ["cc", "-std=gnu11", "-march=native", "-fopenmp", "-w", "-fsyntax-only", str(path)]
    return path.suffix != ".c" or subprocess.run(command, capture_output=True).returncode == 0


ENDLESS = "the tests did not end in time"


def run_tests(folder: pathlib.Path, names: list[str], limit: float) -> str:
    """Returns an empty text when all tests pass, otherwise the name of the first failure."""
    if not names:
        return ""
    paths = [str(folder / f"tests/test_{n}.py") for n in names]
    command = [sys.executable, "-m", "pytest", "-x", "-q", "--no-header", "-p", "no:cacheprovider", *paths]
    env = {**os.environ, "PYTHONPATH": str(folder / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        done = subprocess.run(command, cwd=folder, env=env, capture_output=True, text=True, timeout=limit)
    except subprocess.TimeoutExpired:
        return ENDLESS
    if done.returncode == 0:
        return ""
    failed = [line for line in done.stdout.splitlines() if line.startswith(("FAILED", "ERROR"))]
    return failed[0].split(" - ")[0].split("tests/")[-1] if failed else "the tests could not start"


def reason_why_harmless(r: dict[str, str], known: list[dict[str, str]]) -> str:
    same = (k for k in known if all(k[name] == r[name] for name in ("file", "error", "code")))
    return next((k["reason"] for k in same), "")


def summary(report: list[dict[str, str]]) -> str:
    """One line per file, the errors that no test noticed, and the share of noticed errors."""
    known = json.loads(HARMLESS.read_text())
    lines = [f"{'file':32s} planted noticed"]
    for name in sorted({r["file"] for r in report}):
        rows = [r for r in report if r["file"] == name]
        lines.append(f"{name:32s} {len(rows):7d} {sum(bool(r['noticed_by']) for r in rows):7d}")
    missed = [r for r in report if not r["noticed_by"]]
    for r in sorted(missed, key=lambda r: bool(reason_why_harmless(r, known))):
        why = reason_why_harmless(r, known)
        text = f"{r['file']}:{r['line']} {r['error']}: {r['code']}"
        lines.append(f"harmless    {text}  [{why}]" if why else f"NOT NOTICED {text}")
    for title, rows in (("calculations", [r for r in report if r["file"].startswith(PHYSICS)]), ("all parts", report)):
        if rows:
            caught, real = (sum(bool(r["noticed_by"]) for r in rows), 0)
            real = sum(bool(r["noticed_by"]) or not reason_why_harmless(r, known) for r in rows)
            lines.append(
                f"In {title}, the tests noticed {caught} of {len(rows)} errors ({100 * caught / len(rows):.1f}%). "
                f"Without the harmless ones: {caught} of {real} ({100 * caught / max(real, 1):.1f}%). "
                f"In {sum(r['noticed_by'] == ENDLESS for r in rows)} cases, a test took more than four times as long."
            )
    return "\n".join(lines)


def find_again(former: list[dict[str, str]]) -> list[tuple[str, int]]:
    """The places of errors that went unnoticed in a former run, also when the lines have moved."""
    out: list[tuple[str, int]] = []
    for r in former:
        if r["noticed_by"]:
            continue
        original = (SOURCE / r["file"]).read_text()
        lines = original.splitlines()
        for k, (line, what, _) in enumerate(errors_in(r["file"], original)):
            text = lines[line - 1].strip()
            if what == r["error"] and text == r["code"] and (r["file"], k) not in out:
                out.append((r["file"], k))
                break
        else:
            print(f"gone: {r['file']}: {r['error']}: {r['code']}")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Plant small errors and count how many the tests notice.")
    p.add_argument("out", nargs="?", default="planted.json")
    p.add_argument("--summary", nargs="+", metavar="FILE", help="put finished parts together, and plant nothing")
    p.add_argument("--again", metavar="FILE", help="result of a former run; plant only the errors that it missed")
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--part", default="1/1", help="which part of the errors to plant, for example 3/16")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--files", nargs="*", default=list(TESTS))
    p.add_argument("--limit", type=float, default=300, help="shortest time limit for a group of tests, in seconds")
    a = p.parse_args()
    if a.summary:
        report = [r for path in a.summary for r in json.loads(pathlib.Path(path).read_text())]
        print(summary(report))
        return
    choices = [(f, k) for f in a.files for k in range(len(errors_in(f, (SOURCE / f).read_text())))]
    part, parts = map(int, a.part.split("/"))
    if a.again:
        choices = find_again(json.loads(pathlib.Path(a.again).read_text()))
        chosen = choices[part - 1 :: parts]
    else:
        chosen = random.Random(a.seed).sample(choices, min(a.count, len(choices)))[part - 1 :: parts]
    print(f"{len(choices)} possible places, {len(chosen)} errors in this part", flush=True)
    report = []
    with tempfile.TemporaryDirectory() as temporary:
        folder = pathlib.Path(temporary)
        leave = shutil.ignore_patterns("__pycache__", ".git", ".*_cache", "*.egg-info", ".hypothesis", ".venv")
        shutil.copytree(ROOT, folder, ignore=leave, dirs_exist_ok=True)
        # an error can make a test endless, but a test that is slow without any error proves nothing
        limits: dict[tuple[str, ...], float] = {}

        def limit(group: list[str]) -> float:
            """Four times as long as the same tests take without a planted error."""
            if tuple(group) not in limits:
                began = time.perf_counter()
                if problem := run_tests(folder, group, 7200):
                    sys.exit(f"The tests fail without any planted error: {problem}")
                limits[tuple(group)] = max(a.limit, 4 * (time.perf_counter() - began))
            return limits[tuple(group)]

        for number, (name, k) in enumerate(chosen, 1):
            first = TESTS[name]
            groups = [first, [t for t in QUICK if t not in first], [t for t in SLOW if t not in first]]
            allowed = [limit(group) for group in groups]
            path = folder / "src/metareferee" / name
            original = path.read_text()
            line, what, changed = errors_in(name, original)[k]
            path.write_text(changed())
            if not translates(path):
                path.write_text(original)
                print(f"{number}/{len(chosen)} {name}:{line} {what}: the code has no meaning any more", flush=True)
                continue
            noticed = ""
            for group, longest in zip(groups, allowed):
                noticed = noticed or run_tests(folder, group, longest)
            path.write_text(original)
            text = original.splitlines()[line - 1].strip()
            report.append({"file": name, "line": line, "code": text, "error": what, "noticed_by": noticed})
            print(f"{number}/{len(chosen)} {name}:{line} {what}: {noticed or 'NOT NOTICED: ' + text}", flush=True)
            pathlib.Path(a.out).write_text(json.dumps(report, indent=1))
    print(summary(report))


if __name__ == "__main__":
    main()
