"""Open NumPy files (.npy and .npz) without trusting them.

Three dangers are handled here. Arrays of Python objects can run code, so they are never opened. A tiny
compressed file can unpack to a huge one, so sizes are checked first. Broken files give a clear error.
"""

from __future__ import annotations

import io
import math
import pathlib
import struct
import tokenize
import zipfile
import zlib
from typing import BinaryIO

import numpy as np

from metareferee.core.encoding import MAX_ARRAY_BYTES
from metareferee.errors import FileError

MAX_MEMBERS = 64
PICKLES = (".pkl", ".pickle", ".pt", ".pth", ".joblib")

_PROBLEMS = (
    zipfile.BadZipFile,
    zlib.error,
    ValueError,
    EOFError,
    OSError,
    struct.error,
    OverflowError,
    NotImplementedError,
    RuntimeError,
    SyntaxError,
    TypeError,
    MemoryError,
    KeyError,
    tokenize.TokenError,  # NumPy looks at the text at the start of a file with Python's own word splitter
)


def refuse_pickle(path: pathlib.Path) -> None:
    if path.suffix.lower() in PICKLES:
        raise FileError(
            "This file type can run code when it is opened, so MetaReferee never opens it.",
            source=str(path),
            advice="Convert it to .npz on a separate computer or in a container without network access.",
        )


def _read_npy(stream: BinaryIO, size: int) -> np.ndarray | None:
    """Read one array of plain numbers. Returns None for arrays that hold anything else."""
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream, max_header_size=10_000)
    elif version == (2, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream, max_header_size=10_000)
    else:
        raise ValueError(f"version {version} of the .npy format is not supported")
    if dtype.kind not in "biuf" or dtype.hasobject or dtype.itemsize == 0:
        return None
    if any(n < 0 for n in shape):
        raise ValueError("a negative size")
    needed = math.prod(shape) * dtype.itemsize
    if needed > min(MAX_ARRAY_BYTES, size):
        raise ValueError(f"an array claims {needed:,} bytes, which is more than the file holds or the limit allows")
    raw = stream.read(needed)
    if len(raw) != needed:
        raise ValueError("the file ends too early")
    a = np.frombuffer(raw, dtype).reshape(shape, order="F" if fortran else "C")
    return np.array(a, dtype=dtype.newbyteorder("="))


def read_arrays(path: str | pathlib.Path) -> dict[str, np.ndarray]:
    """All number arrays of a .npz file by name, or the array of a .npy file under the name 'array'."""
    path = pathlib.Path(path)
    refuse_pickle(path)
    try:
        size = path.stat().st_size
        if size > MAX_ARRAY_BYTES:
            raise ValueError(f"the file has {size:,} bytes and the limit is {MAX_ARRAY_BYTES:,}")
        if path.suffix.lower() == ".npy":
            with path.open("rb") as f:
                array = _read_npy(f, size)
            found = {} if array is None else {"array": array}
        else:
            found = {}
            with zipfile.ZipFile(path) as z:
                members = z.infolist()
                if len(members) > MAX_MEMBERS:
                    raise ValueError(f"the file holds {len(members)} parts and the limit is {MAX_MEMBERS}")
                if sum(m.file_size for m in members) > MAX_ARRAY_BYTES:
                    raise ValueError(f"the file unpacks to more than {MAX_ARRAY_BYTES:,} bytes")
                for m in members:
                    with z.open(m) as f:
                        raw = f.read(m.file_size + 1)
                    if len(raw) != m.file_size:
                        raise ValueError(f"the part '{m.filename}' does not have its stated size")
                    array = _read_npy(io.BytesIO(raw), len(raw))
                    if array is not None:
                        found[m.filename.removesuffix(".npy")] = array
    except _PROBLEMS as problem:
        raise FileError(
            f"The file cannot be read: {problem}.",
            source=str(path),
            advice="Save it again with numpy.savez, using arrays of numbers only.",
        ) from None
    if not found:
        raise FileError(
            "The file holds no arrays of numbers.",
            source=str(path),
            advice="Arrays of Python objects are never opened, because they can run code.",
        )
    return found


def need(arrays: dict[str, np.ndarray], names: tuple[str, ...], path: str | pathlib.Path) -> np.ndarray:
    """The first array that exists among several accepted names."""
    for name in names:
        if name in arrays:
            return arrays[name]
    raise FileError(
        f"The array '{names[0]}' is missing. The file holds: {', '.join(sorted(arrays))}.",
        source=str(path),
        advice="Arrays of Python objects count as missing, because they are never opened.",
    )
