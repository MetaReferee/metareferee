"""Plant small errors in the code and count how many of them the tests notice.

A test suite that never fails proves little. This program changes one small thing at a time in a copy of the code,
for example a plus into a minus, and runs the tests. An error that no test notices shows where a test is missing.

    python tools/plant_errors.py out.json --count 200 --seed 1
    python tools/plant_errors.py out.json --count 30 --files metrics/curves.py

The result lists every planted error with the first test that noticed it. Some changes have no effect on any result,
for example a slightly different limit for "almost zero". They have to be sorted out by hand.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import pathlib
import random
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/metareferee"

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
    "tracks/stiffness.py": ["tracks"],
    "cards/card.py": ["cards"],
}
QUICK = "design struts readers equations raster metrics stats frames cards tracks testdata checks quads".split()
SLOW = "stiffness_engines cli docs".split()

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
                continue  # limits for "almost zero"
            value = node.value + 1 if isinstance(node.value, int) else node.value * 1.1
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
        return "the tests did not end in time"
    if done.returncode == 0:
        return ""
    failed = [line for line in done.stdout.splitlines() if line.startswith(("FAILED", "ERROR"))]
    return failed[0].split(" - ")[0].split("tests/")[-1] if failed else "the tests could not start"


def main() -> None:
    p = argparse.ArgumentParser(description="Plant small errors and count how many the tests notice.")
    p.add_argument("out")
    p.add_argument("--count", type=int, default=100)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--files", nargs="*", default=list(TESTS))
    p.add_argument("--limit", type=float, default=300, help="longest time for one group of tests, in seconds")
    a = p.parse_args()
    choices = [(f, k) for f in a.files for k in range(len(places(ast.parse((SOURCE / f).read_text()))))]
    chosen = random.Random(a.seed).sample(choices, min(a.count, len(choices)))
    report: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory() as temporary:
        folder = pathlib.Path(temporary)
        for part in ("src", "tests", "docs", "project"):
            shutil.copytree(ROOT / part, folder / part, ignore=shutil.ignore_patterns("__pycache__"))
        for name in ("README.md", "pyproject.toml", "CONTRIBUTING.md", "LICENSE", "THIRD_PARTY.md", "CITATION.cff"):
            shutil.copy(ROOT / name, folder / name)
        problem = run_tests(folder, QUICK + SLOW, 1200)
        if problem:
            sys.exit(f"The tests fail without any planted error: {problem}")
        for number, (name, k) in enumerate(chosen, 1):
            path = folder / "src/metareferee" / name
            original = path.read_text()
            tree = ast.parse(original)
            node, what, act = places(tree)[k]
            line = getattr(node, "lineno", 0)
            act()
            path.write_text(ast.unparse(tree))
            first = TESTS[name]
            noticed = ""
            for group in (first, [t for t in QUICK if t not in first], [t for t in SLOW if t not in first]):
                noticed = noticed or run_tests(folder, group, a.limit)
            path.write_text(original)
            text = original.splitlines()[line - 1].strip()
            report.append({"file": name, "line": line, "code": text, "error": what, "noticed_by": noticed})
            print(f"{number}/{len(chosen)} {name}:{line} {what}: {noticed or 'NOT NOTICED: ' + text}", flush=True)
            pathlib.Path(a.out).write_text(json.dumps(report, indent=1))
    caught = sum(bool(r["noticed_by"]) for r in report)
    print(f"The tests noticed {caught} of {len(report)} planted errors ({100 * caught / len(report):.1f}%).")


if __name__ == "__main__":
    main()
