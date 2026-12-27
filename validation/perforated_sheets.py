"""Replica R4: rubber sheets with holes that are stretched, squeezed and sheared in twelve ways each.

    python validation/perforated_sheets.py look                       what the published files hold
    python validation/perforated_sheets.py take --part 1/4            print every tenth sheet with three of its paths
    python validation/perforated_sheets.py collect lines.txt FOLDER   put the printed lines together again
    python validation/perforated_sheets.py compare FOLDER out.csv     find the shapes ourselves and compare the stresses

The data come from F. Hendriks and others, "Wallpaper Group-Based Mechanical Metamaterials: Dataset Including
Mechanical Responses" (https://arxiv.org/abs/2507.11195). They lie at https://zenodo.org/records/15849549, licence
CC BY 4.0. The main file has 46 GB, and this program reads only the parts that it needs.

The files are pickles. Such a file can start programs when it is opened. So this reader allows nothing but plain
numbers, texts and tables, and everything else becomes an empty mark. Run it only on a computer that holds nothing of
value.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import pathlib
import pickle
import sys
import time
import urllib.request
import zipfile
from typing import Any

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from published_archive import RemoteFile, describe
from sheet_solver import Sheet

RECORD = "https://zenodo.org/api/records/15849549"
EVERY = 10
"""Every tenth sheet is compared, see the rules in README.md."""
LAW = (550.0, 300.0, 55000.0)
"""The constants of the rubber as the original program uses them. The paper calls them 0.55, 0.3 and 55 MPa."""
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


def three_paths(area: np.ndarray, shear: np.ndarray, step_of: np.ndarray, turn: int) -> list[int]:
    """One path that ends with the smallest area, one with the largest area and one with the strongest shear."""
    kind, chosen = np.where(np.isclose(shear, 0.5), 2, np.where(np.isclose(area, 1.5), 1, 0)), []
    for k in range(3):
        own = np.flatnonzero(kind == k)
        for path in np.roll(own, -turn):
            if (step_of == path).sum() >= 2:
                chosen.append(int(path))
                break
    return chosen


def small(data: dict[str, Any], turn: int) -> dict[str, np.ndarray]:
    """The part of a published file that the comparison needs."""
    mesh, steps, paths = data["mesh"]["RVE"], data["simulations"]["time_steps"], data["simulations"]["trajectories"]
    step_of = np.asarray(steps["trajectory"]).ravel()
    chosen = three_paths(np.ravel(paths["J_final"]), np.ravel(paths["t_final"]), step_of, turn)
    keep = np.flatnonzero(np.isin(step_of, chosen))
    last = [int(np.flatnonzero(step_of == p)[-1]) for p in chosen[:1]]
    return {
        "points": np.asarray(mesh["p"], float), "triangles": np.asarray(mesh["t"], np.int32),
        "pairs": np.column_stack([np.ravel(mesh[n]) for n in ("source_nodes", "image_nodes")]).astype(np.int32),
        "area": np.array(4 * abs(np.linalg.det(np.asarray(data["geometry"]["unit_cell"]["lattice_vectors"], float)))),
        "path": step_of[keep].astype(np.int32), "stretch": np.asarray(steps["F"], float)[keep],
        "stress": np.asarray(steps["P"], float)[keep], "energy": np.ravel(steps["W"])[keep],
        "jump": np.ravel(steps["is_bifurcation_point"])[keep].astype(bool),
        "last_stretch": np.asarray(steps["F"], float)[last], "last_stress": np.asarray(steps["P"], float)[last],
        "last_move": np.asarray(steps["microfluctuation"], np.float32)[last],
    }  # fmt: skip


def take(a: argparse.Namespace) -> None:
    part, parts = map(int, a.part.split("/"))
    z = archive()
    names = sorted(f.filename for f in z.infolist() if f.filename.endswith(".pkl"))[::EVERY]
    print(f"{len(names)} sheets are chosen.")
    for k, name in list(enumerate(names))[part - 1 :: parts]:
        packed, data = io.BytesIO(), read(z.read(name))
        if not isinstance(data, dict) or "simulations" not in data:
            print(f"{name} holds no sheet and is left out.")
            continue
        np.savez_compressed(packed, **small(data, turn=k % 4))
        text = base64.b64encode(packed.getvalue()).decode()
        lines = [text[i : i + 4000] for i in range(0, len(text), 4000)]
        for i, line in enumerate(lines):
            print(f"SHEET {pathlib.PurePosixPath(name).stem} {i + 1} {len(lines)} {line}", flush=True)


def collect(a: argparse.Namespace) -> None:
    parts: dict[str, dict[int, str]] = {}
    for line in a.lines.read_text(encoding="utf-8").splitlines():
        if line.startswith("SHEET "):
            _, name, i, count, text = line.split(" ")
            parts.setdefault(f"{name}/{count}", {})[int(i)] = text
    a.folder.mkdir(parents=True, exist_ok=True)
    for key, lines in parts.items():
        name, _, count = key.rpartition("/")
        if len(lines) != int(count) or pathlib.PurePath(name).name != name:
            print(f"{name}: {len(lines)} of {count} lines, left out")
            continue
        text = "".join(lines[i] for i in sorted(lines))
        (a.folder / f"{name}.npz").write_bytes(base64.b64decode(text, validate=True))
    print(f"{len(list(a.folder.glob('*.npz')))} sheets in {a.folder}")


def distance(found: np.ndarray, published: np.ndarray) -> float:
    """Typical distance of all four parts of the stress over a path, as a share of the published stress."""
    return float(np.sqrt(((found - published) ** 2).sum() / (published**2).sum()))


def compare_path(sheet: Sheet, stretch: np.ndarray, published: np.ndarray) -> dict[str, Any]:
    """Follow one path. If the sheet jumps into another pattern, follow it to both sides and count the closer one."""
    out: dict[str, Any] = {"steps": len(stretch), "error": 1.0, "jumped": False, "reason": ""}
    for side in (1, -1):
        try:
            shapes = sheet.follow(stretch, side=side)
        except ArithmeticError as problem:
            out["reason"] = str(problem)
            continue
        error = distance(np.array([s.stress for s in shapes]), published)
        if error < out["error"]:
            out |= {"error": error, "side": side, "last": float(np.abs(shapes[-1].stress - published[-1]).max())}
        out["jumped"] = any(s.jumped for s in shapes)
        if not out["jumped"]:
            break
    return out


def compare(a: argparse.Namespace) -> None:
    """Compare every chosen path of every sheet in the folder. The result belongs to the authors first."""
    done = set()
    if a.out.is_file():
        done = {tuple(r.split(",")[:2]) for r in a.out.read_text(encoding="utf-8").splitlines()[1:]}
    else:
        a.out.write_text("sheet,path,steps,error,jumped,law_error,seconds,reason\n", encoding="utf-8")
    for file in sorted(a.folder.glob("*.npz")):
        with np.load(file, allow_pickle=False) as f:
            d = {k: f[k] for k in f.files}
        sheet = Sheet(d["points"], d["triangles"].astype(int), d["pairs"].astype(int), float(d["area"]), LAW)
        # the published movements must give the published stress, or the law and the points inside are not the same
        first = [int(np.flatnonzero(sheet.group == g)[0]) for g in range(sheet.free)]
        own = [sheet.look(f, m[first], matrix=False)[1] for f, m in zip(d["last_stretch"], d["last_move"])]
        law = distance(np.array(own), d["last_stress"])
        for path in np.unique(d["path"]):
            if (file.stem, str(path)) in done:
                continue
            began, rows = time.time(), d["path"] == path
            r = compare_path(sheet, d["stretch"][rows], d["stress"][rows])
            text = f"{file.stem},{path},{r['steps']},{r['error']:.6f},{r['jumped']},{law:.2e}"
            with a.out.open("a", encoding="utf-8") as out:
                out.write(f"{text},{time.time() - began:.0f},{r['reason']}\n")
            print(text, flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    c = sub.add_parser("look")
    c.set_defaults(act=look)
    c = sub.add_parser("take")
    c.add_argument("--part", default="1/1")
    c.set_defaults(act=take)
    c = sub.add_parser("collect")
    c.add_argument("lines", type=pathlib.Path)
    c.add_argument("folder", type=pathlib.Path)
    c.set_defaults(act=collect)
    c = sub.add_parser("compare")
    c.add_argument("folder", type=pathlib.Path)
    c.add_argument("out", type=pathlib.Path)
    c.set_defaults(act=compare)
    a = p.parse_args()
    a.act(a)


if __name__ == "__main__":
    main()
