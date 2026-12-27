"""Replica R4: rubber sheets with holes that are stretched, squeezed and sheared in twelve ways each.

    python validation/perforated_sheets.py look                       what the published files hold

The data come from F. Hendriks and others, "Wallpaper Group-Based Mechanical Metamaterials: Dataset Including
Mechanical Responses" (https://arxiv.org/abs/2507.11195). They lie at https://zenodo.org/records/15849549, licence
CC BY 4.0. The main file has 46 GB, and this program reads only the parts that it needs.

The files are pickles. Such a file can start programs when it is opened. So this reader allows nothing but plain
numbers, texts and tables, and everything else becomes an empty mark. Run it only on a computer that holds nothing of
value.
"""

from __future__ import annotations

import argparse
import io
import json
import pathlib
import pickle
import sys
import urllib.request
import zipfile
from typing import Any

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from published_archive import RemoteFile, describe

RECORD = "https://zenodo.org/api/records/15849549"
ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
}


class Unknown:
    """Stands in the place of everything that is not allowed. It does nothing."""

    def __init__(self, *_: Any, **__: Any) -> None: ...

    def __setstate__(self, state: Any) -> None: ...


class OnlyNumbers(pickle.Unpickler):
    """Reads numbers, texts, lists and numpy tables. It never imports anything that the file asks for."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in ALLOWED:
            print(f"   not allowed, and therefore skipped: {module}.{name}")
            return type(name, (Unknown,), {})
        if name in ("ndarray", "dtype"):
            return getattr(np, name)
        return getattr(np._core.multiarray, name)


def read(data: bytes) -> Any:
    return OnlyNumbers(io.BytesIO(data)).load()


def published() -> dict[str, dict[str, Any]]:
    """Address and size of every file of the record."""
    request = urllib.request.Request(RECORD, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as answer:
        record = json.load(answer)
    print(record["metadata"]["title"], record["metadata"].get("version"), record["metadata"].get("license"))
    return {f["key"]: {"address": f["links"]["self"], "bytes": int(f["size"])} for f in record["files"]}


def archive() -> zipfile.ZipFile:
    f = published()["data.zip"]
    return zipfile.ZipFile(io.BufferedReader(RemoteFile(f["address"], f["bytes"]), 1 << 16))


def tree(thing: Any, depth: int = 0, name: str = "") -> None:
    """Print names, sizes and first numbers of everything in a file."""
    space = "  " * depth
    if isinstance(thing, dict):
        print(f"{space}{name}: {len(thing)} entries")
        for k in list(thing)[:60]:
            tree(thing[k], depth + 1, str(k))
    elif isinstance(thing, np.ndarray):
        some = np.array2string(thing.ravel()[:6], precision=5, threshold=6).replace("\n", " ")[:160]
        print(f"{space}{name}: table {thing.shape} {thing.dtype}, first {some}")
    elif isinstance(thing, (list, tuple)):
        print(f"{space}{name}: {type(thing).__name__} with {len(thing)} parts")
        for k, part in enumerate(thing[:3]):
            tree(part, depth + 1, f"[{k}]")
    else:
        print(f"{space}{name}: {str(thing)[:300]!r} ({type(thing).__name__})")


def look(_: argparse.Namespace) -> None:
    there = published()
    for name, f in there.items():
        print(name, f["bytes"], "bytes")
    with urllib.request.urlopen(there["README.md"]["address"], timeout=120) as answer:
        for line in answer.read().decode("utf-8").splitlines():
            print("README |", line[:600])
    with urllib.request.urlopen(there["material_parameters.pkl"]["address"], timeout=120) as answer:
        tree(read(answer.read()), name="material_parameters.pkl")
    z = archive()
    print(describe(z))
    files = sorted((f for f in z.infolist() if f.filename.endswith(".pkl")), key=lambda f: f.file_size)
    print(len(files), "pickles, from", files[0].file_size, "to", files[-1].file_size, "bytes")
    for f in (files[0], files[len(files) // 2]):
        print("=====", f.filename, f.file_size)
        tree(read(z.read(f)), name="file")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    c = sub.add_parser("look")
    c.set_defaults(act=look)
    a = p.parse_args()
    a.act(a)


if __name__ == "__main__":
    main()
