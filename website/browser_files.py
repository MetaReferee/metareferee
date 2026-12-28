"""Put everything into one folder that a browser needs to run the referee: Python itself, four packages and the engine.

    pip install ziglang==0.17.1
    python website/browser_files.py _site/python

Python for browsers comes from the project Pyodide. Its files are compared with fixed checksums, and afterwards they lie
on our own website, so that visitors load nothing from other servers. The engine is translated from the same C file as
everywhere else.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import pathlib
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile

import metareferee

HERE, PACKAGE = pathlib.Path(__file__).parent, pathlib.Path(metareferee.__file__).parent
VERSION = "314.0.8"
CORE = f"https://registry.npmjs.org/pyodide/-/pyodide-{VERSION}.tgz"
CORE_SHA512 = "74Wq1kXOC+CCEzAfxuRAO701nAcCMLjf8NrwvWpu8S41dVMXwXmLQ05dYB+F4e46AdnGo0oq7YHSVUpHsoarLQ=="
CORE_FILES = ("pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip", "pyodide-lock.json")
PACKAGES = f"https://cdn.jsdelivr.net/pyodide/v{VERSION}/full/"
NEEDED = ("numpy", "scipy", "pyyaml", "jsonschema")


def fetch(address: str) -> bytes:
    with urllib.request.urlopen(address, timeout=120) as answer:
        return answer.read()


def core(out: pathlib.Path) -> dict:
    """Python itself. Returns the list of all packages with their checksums."""
    data = fetch(CORE)
    if base64.b64encode(hashlib.sha512(data).digest()).decode() != CORE_SHA512:
        raise SystemExit("The file with Python for browsers is not the expected one.")
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        for name in CORE_FILES:
            part = archive.extractfile(f"package/{name}")
            assert part is not None
            (out / name).write_bytes(part.read())
    return json.loads((out / "pyodide-lock.json").read_text(encoding="utf-8"))["packages"]


def packages(out: pathlib.Path, known: dict) -> None:
    """The needed packages, and everything that they need themselves."""
    wanted, done = list(NEEDED), set()
    while wanted:
        entry = known[wanted.pop().lower().replace("_", "-")]
        if entry["file_name"] in done:
            continue
        done.add(entry["file_name"])
        data = fetch(PACKAGES + entry["file_name"])
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise SystemExit(f"The package {entry['file_name']} is not the expected one.")
        (out / entry["file_name"]).write_bytes(data)
        wanted += entry["depends"]


def engine(out: pathlib.Path) -> None:
    """Translate the C program of the crushing engine for browsers."""
    zig = [sys.executable, "-m", "ziglang"]
    with tempfile.TemporaryDirectory() as work:
        part = pathlib.Path(work) / "fast.o"
        subprocess.run(
            [*zig, "cc", "-target", "wasm32-wasi", "-O3", "-std=gnu11", "-fno-math-errno",
             "-fno-trapping-math", "-ffp-contract=off", "-msimd128", "-fPIC", "-fvisibility=default", "-w", "-c",
             str(PACKAGE / "engines/native/fast.c"), "-o", str(part)], check=True)  # fmt: skip
        subprocess.run(
            [*zig, "wasm-ld", "-shared", "--experimental-pic", "--unresolved-symbols=import-dynamic",
             "--export-dynamic", "-o", str(out / "fast.so"), str(part)], check=True)  # fmt: skip


def referee(out: pathlib.Path) -> None:
    """The package of the referee as one file, with the two files of the page."""
    with zipfile.ZipFile(out / "metareferee.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(PACKAGE.rglob("*")):
            if path.suffix in (".py", ".c", ".h", ".yaml", ".json", ".npz") and "__pycache__" not in path.parts:
                z.write(path, pathlib.Path("metareferee") / path.relative_to(PACKAGE))
        for name in ("in_browser.py", "make_film.py"):
            z.write(HERE / name, name)


def main() -> None:
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    engine(out)
    referee(out)
    if "--own-files-only" not in sys.argv:
        packages(out, core(out))
    size = sum(f.stat().st_size for f in out.iterdir())
    print(f"{len(list(out.iterdir()))} files with {size / 1e6:.1f} MB in {out}")


if __name__ == "__main__":
    main()
