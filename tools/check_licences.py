"""Stop the build if software under the GPL or AGPL has entered the main package.

Two things are checked. First, no file below src/ may import a known GPL package. Second, no package that the
main package needs, directly or through others, may carry a GPL or AGPL licence. The LGPL is allowed.
"""

from __future__ import annotations

import ast
import pathlib
import re
import sys
from importlib import metadata

ROOT = pathlib.Path(__file__).resolve().parents[1]
FORBIDDEN_IMPORTS = {"fedoo", "simcoon", "microgen", "gmsh", "jax_fem", "feax", "engibench"}
STRONG = re.compile(r"(?<!L)(?<!Lesser )\b(A?GPL|(Affero )?General Public License)", re.I)


def imports(path: pathlib.Path) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.add(node.module.split(".")[0])
    return found


def needed(package: str, seen: set[str]) -> set[str]:
    """All packages that are installed because of this one. Optional extras are left out."""
    for text in metadata.requires(package) or []:
        if "extra ==" in text:
            continue
        name = re.split(r"[ ;<>=!~\[(]", text, maxsplit=1)[0].lower().replace("_", "-")
        if name and name not in seen:
            try:
                metadata.version(name)
            except metadata.PackageNotFoundError:
                continue  # only needed on another system
            seen.add(name)
            needed(name, seen)
    return seen


def licence(package: str) -> str:
    m = metadata.metadata(package)
    names = [c.split("::")[-1].strip() for c in m.get_all("Classifier") or [] if c.startswith("License")]
    text = m.get("License-Expression") or "; ".join(names) or (m.get("License") or "unknown").split("\n")[0]
    return str(text)


def main() -> int:
    problems = []
    for path in sorted((ROOT / "src").rglob("*.py")):
        for name in sorted(imports(path) & FORBIDDEN_IMPORTS):
            problems.append(f"{path.relative_to(ROOT)} imports {name}, which is under the GPL or AGPL.")
    for package in sorted(needed("metareferee", set())):
        text = licence(package)
        print(f"{package} {metadata.version(package)}: {text}")
        if STRONG.search(text) and " OR " not in text:
            problems.append(f"The package {package} has the licence '{text}'.")
        if text == "unknown":
            problems.append(f"The licence of the package {package} could not be found. Please check it by hand.")
    for problem in problems:
        print("PROBLEM:", problem)
    print("No GPL or AGPL software in the main package." if not problems else f"{len(problems)} problems found.")
    return bool(problems)


if __name__ == "__main__":
    sys.exit(main())
