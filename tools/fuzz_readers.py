"""Try to break the file readers with damaged and random files.

Every reader must answer a bad file with a clear error of the type RefereeError. Any other error, a hang or a huge use
of memory counts as a failure. Valid example files are damaged in many ways: bytes are changed, removed, doubled or
swapped, numbers are replaced by extreme ones, and parts of different files are mixed.

    python tools/fuzz_readers.py --count 1000000 --seed 1            all readers, about two hours on one core
    python tools/fuzz_readers.py --count 20000 --only stl npz-struts
"""

from __future__ import annotations

import argparse
import io
import json
import pathlib
import random
import resource
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np

from metareferee.core.design import Design, Mesh
from metareferee.errors import RefereeError
from metareferee.geometry.library import textbook
from metareferee.readers import read_design
from metareferee.readers.strut_graphs import save_strut_npz

SLOW = 5.0
"""Seconds after which one file counts as a hang."""
STRANGE = [b"nan", b"inf", b"-1", b"0", b"1e999", b"99999999999999999999", b"-0.0", b"1e-320", b"null", b"[]", b"{}"]
STRANGE += [b"", b'""', b"true", b"\x00", b"\xff\xfe", "ü".encode(), b"[" * 40, b"(" * 400, b"sin(", b"x^999999", b"\n"]


def box() -> Design:
    """A closed cube as a mesh."""
    v = np.array([[i, j, k] for i in (0.0, 1.0) for j in (0.0, 1.0) for k in (0.0, 1.0)]) * 2
    t = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4]]
    return Design("box", Mesh(v, np.array([*t, [1, 5, 7], [1, 7, 3]])), 2 * np.eye(3))


def examples(folder: pathlib.Path) -> dict[str, tuple[str, list[bytes], dict[str, Any]]]:
    """For each reader: the file ending, valid files, and the options that go with them."""
    octet, honeycomb = textbook("octet", density=0.1), textbook("honeycomb", density=0.1)
    solid = np.random.default_rng(0).integers(0, 2, (6, 5, 4)).astype(np.uint8)
    save_strut_npz(octet, folder / "a.npz")
    v, t = box().shape.vertices_mm, box().shape.triangles
    text_stl = "solid a\n" + "".join(
        "facet normal 0 0 0\nouter loop\n"
        + "".join("vertex {} {} {}\n".format(*p) for p in v[f])
        + "endloop\nendfacet\n"
        for f in t
    )
    binary = bytes(80) + len(t).to_bytes(4, "little")
    for f in t:
        binary += np.zeros(3, "<f4").tobytes() + v[f].astype("<f4").tobytes() + b"\0\0"
    obj = "".join("v {} {} {}\n".format(*p) for p in v) + "".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in t)
    arrays = []
    for a in (solid, solid[0].astype(bool), solid.astype(float)):
        for save in (np.save, np.savez, np.savez_compressed):
            stream = io.BytesIO()
            save(stream, a)
            arrays.append(stream.getvalue())
    designs = [octet, honeycomb, textbook("gyroid", density=0.1), box(), Design("v", _grid(solid > 0), 5 * np.eye(3))]
    pixels = "\n".join(",".join(str(v) for v in row) for row in np.random.default_rng(1).integers(0, 2, (3, 36)))
    equations = "sin(x)*cos(y) + sin(y)*cos(z) + sin(z)*cos(x)\ncos(x) + cos(y) - 0.3*cos(2*z)^2\n"
    return {
        "json": (".json", [json.dumps(d.to_dict()).encode() for d in designs], {}),
        "npz-struts": (".npz", [(folder / "a.npz").read_bytes()], {"density": 0.1}),
        "arrays": (".npz", [a for a in arrays if a[:2] == b"PK"], {"voxel_mm": 0.5}),
        "npy": (".npy", [a for a in arrays if a[:2] != b"PK"], {"voxel_mm": 0.5}),
        "csv": (".csv", [pixels.encode()], {}),
        "equations": (".txt", [equations.encode()], {"density": 0.1, "cell_mm": 5.0}),
        "stl": (".stl", [text_stl.encode(), binary], {}),
        "obj": (".obj", [obj.encode()], {}),
    }


def _grid(solid: np.ndarray) -> Any:
    from metareferee.core.design import Grid

    return Grid(solid)


def damage(data: bytes, others: list[bytes], rng: random.Random) -> bytes:
    """Change a file in one to four random ways."""
    out = bytearray(data)
    for _ in range(rng.choice((1, 1, 1, 2, 4))):
        n = max(len(out), 1)
        a, b = sorted((rng.randrange(n), rng.randrange(n)))
        b = min(b, a + rng.choice((1, 4, 16, 200)))
        way = rng.randrange(9)
        if way == 0 and out:
            out[a] = rng.randrange(256)
        elif way == 1 and out:
            out[a] ^= 1 << rng.randrange(8)
        elif way == 2:
            del out[a:b]
        elif way == 3:
            out[a:a] = out[a:b]
        elif way == 4:
            out[a:b] = rng.choice(STRANGE)
        elif way == 5:
            out[a:a] = rng.randbytes(rng.choice((1, 2, 4, 8, 64)))
        elif way == 6:
            del out[a:]
        elif way == 7:
            other = rng.choice(others)
            c = rng.randrange(max(len(other), 1))
            out[a:b] = other[c : c + rng.choice((4, 40, 400))]
        else:  # replace one whole number in a text by a strange one
            digits = [i for i in range(a, min(a + 200, len(out))) if 48 <= out[i] < 58]
            if digits:
                i = digits[0]
                j = i
                while j < len(out) and out[j] in b"0123456789.eE+-":
                    j += 1
                out[i:j] = rng.choice(STRANGE)
    return bytes(out)


def attack(name: str, count: int, seed: int, folder: pathlib.Path, report: Callable[[str], None]) -> list[str]:
    ending, valid, options = examples(folder)[name]
    everything = [v for _, group, _ in examples(folder).values() for v in group]
    path, rng, seen = folder / f"attack{ending}", random.Random(f"{seed} {name}"), Counter[str]()
    failures: list[str] = []
    for data in valid:  # the undamaged files must work
        path.write_bytes(data)
        read_design(path, **options)
    began = time.time()
    for number in range(count):
        data = damage(rng.choice(valid), everything, rng) if number % 50 else rng.randbytes(rng.randrange(300))
        path.write_bytes(data)
        start = time.time()
        try:
            read_design(path, **options)
            seen["read"] += 1
        except RefereeError:
            seen["refused"] += 1
        except BaseException as problem:
            if isinstance(problem, KeyboardInterrupt):
                raise
            seen["FAILED"] += 1
            keep = folder / f"failure-{name}-{len(failures)}{ending}"
            keep.write_bytes(data)
            failures.append(f"{name}: {type(problem).__name__}: {str(problem)[:120]} ({keep})")
            if len(failures) >= 20:
                break
        if time.time() - start > SLOW:
            seen["SLOW"] += 1
            keep = folder / f"slow-{name}-{seen['SLOW']}{ending}"
            keep.write_bytes(data)
            failures.append(f"{name}: one file took {time.time() - start:.1f} s ({keep})")
    memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    text = ", ".join(f"{v:,} {k}" for k, v in sorted(seen.items()))
    took = time.time() - began
    report(f"{name}: {sum(seen.values()):,} files in {took:.0f} s: {text}. Largest memory so far {memory:.2f} GB")
    return failures


def main() -> None:
    p = argparse.ArgumentParser(description="Try to break the file readers with damaged and random files.")
    p.add_argument("--count", type=int, default=20_000, help="files per reader")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--only", nargs="*", help="names of single readers")
    p.add_argument("--keep", help="folder for the files that caused a failure")
    a = p.parse_args()
    # no single file may use more than 6 GB
    resource.setrlimit(resource.RLIMIT_AS, (6 << 30, resource.getrlimit(resource.RLIMIT_AS)[1]))
    folder = pathlib.Path(a.keep) if a.keep else pathlib.Path(tempfile.mkdtemp())
    folder.mkdir(parents=True, exist_ok=True)
    failures = []
    for name in a.only or examples(folder):
        failures += attack(name, a.count, a.seed, folder, lambda t: print(t, flush=True))
    print("\n".join(failures) or "No reader failed.")
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()
