"""Translate the C files of the engines with the compiler of this computer, and keep the result.

Nothing is downloaded, and only files of this package are translated. The finished programs lie in the cache folder of
the user, under a name that depends on the source, the compiler, its switches and the processor.

A web browser has no compiler. There, the environment variable METAREFEREE_FAST_FILES names a folder with the finished
programs.
"""

from __future__ import annotations

import atexit
import ctypes
import functools
import hashlib
import os
import pathlib
import platform
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from typing import Any

ALWAYS = ("-O3", "-std=gnu11", "-fno-math-errno", "-fno-trapping-math", "-ffp-contract=fast", "-fPIC", "-shared", "-w")
TRIES = (("-march=native", "-fopenmp"), ("-march=native", "-fopenmp-simd"), ("-fopenmp",), ())
"""Compilers differ in what they know. The first set of switches that works is used."""
KINDS: dict[str, Any] = {
    "int64_t": ctypes.c_int64, "double": ctypes.c_double, "int32_t": ctypes.c_int32, "uint8_t": ctypes.c_uint8,
}  # fmt: skip


def fields(source: pathlib.Path, name: str) -> list[tuple[str, Any]]:
    """The content of a struct, read from the C file, so that both sides can never disagree."""
    text = re.sub(r"/\*.*?\*/", "", source.read_text(encoding="utf-8"), flags=re.S)
    body = re.search(rf"typedef struct \{{([^}}]*)\}} {name};", text)
    assert body is not None
    out: list[tuple[str, Any]] = []
    for line in body[1].split(";")[:-1]:
        kind, names = line.split(None, 1)
        for entry in names.split(","):
            plain = entry.strip(" *\n")
            out.append((plain, ctypes.POINTER(KINDS[kind]) if "*" in entry else KINDS[kind]))
    return out


def _processor() -> str:
    """What this processor can do. A program that was made for another one could fail."""
    try:
        lines = pathlib.Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
        return "".join(sorted({x for x in lines if x.startswith(("model name", "flags", "Features", "CPU part"))}))
    except OSError:
        return f"{platform.machine()} {platform.processor()} {platform.node()}"


def _folder() -> pathlib.Path:
    """The cache folder. If somebody else could write into it, they could give us a harmful program to start.

    In this case, a new private folder is used until this program ends.
    """
    base = os.environ.get("METAREFEREE_CACHE") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "metareferee"
    )
    folder = pathlib.Path(base)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    return folder if _private(folder) else _own_folder()


def _private(folder: pathlib.Path) -> bool:
    if not hasattr(os, "getuid"):
        return True  # Windows gives every user a protected home folder
    facts = folder.stat()
    return facts.st_uid == os.getuid() and not facts.st_mode & 0o022


@functools.cache
def _own_folder() -> pathlib.Path:
    folder = pathlib.Path(tempfile.mkdtemp(prefix="metareferee-"))  # only this user can open it
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    return folder


def _content(source: pathlib.Path) -> bytes:
    """The text of a program together with the files of this package that it includes."""
    text = source.read_bytes()
    for name in re.findall(rb'^#include "([a-z_]+\.h)"', text, re.M):
        text += _content(source.with_name(name.decode()))
    return text


def _compile(source: pathlib.Path, compiler: str, extra: tuple[str, ...], goal: pathlib.Path) -> bool:
    """The finished file appears at once, so that two programs can do this at the same time."""
    with tempfile.TemporaryDirectory(dir=goal.parent) as work:
        made = pathlib.Path(work) / "made.so"
        command = [compiler, *ALWAYS, *extra, "-o", str(made), str(source), "-lm"]
        try:
            done = subprocess.run(command, capture_output=True, timeout=300, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return False
        if done.returncode or not made.exists():
            return False
        os.replace(made, goal)
    return True


def translated(source: pathlib.Path, load: Callable[[pathlib.Path], ctypes.CDLL]) -> ctypes.CDLL | None:
    """The translated and opened program, or nothing if this computer has no suitable compiler.

    load: opens a finished program, and raises an OSError if it does not fit.
    """
    if os.environ.get("METAREFEREE_FAST", "1") == "0":
        return None
    if ready := os.environ.get("METAREFEREE_FAST_FILES"):  # a folder with programs that were translated elsewhere
        return load(pathlib.Path(ready) / f"{source.stem}.so")
    found = [os.environ.get("CC"), "cc", "gcc", "clang"]
    compilers = [path for name in found if name and (path := shutil.which(name))]
    text = _content(source)
    for compiler in dict.fromkeys(compilers):
        for extra in TRIES:
            what = "\0".join((compiler, str(os.path.getmtime(compiler)), *ALWAYS, *extra, _processor()))
            try:
                goal = _folder() / f"{source.stem}-{hashlib.sha256(text + what.encode()).hexdigest()[:20]}.so"
                if goal.exists() or _compile(source, compiler, extra, goal):
                    return load(goal)
            except OSError:
                continue
    return None
