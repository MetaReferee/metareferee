"""Store number arrays inside JSON files, and write JSON in one fixed way.

Python's pickle format is never used, because a pickle can run code when it is opened.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import zlib
from typing import Any

import numpy as np

from metareferee.errors import FileError

MAX_ARRAY_BYTES = 512 * 1024 * 1024
"""Largest unpacked size of one stored array. A tiny file can unpack to a huge one, so this is checked first."""

_KINDS: dict[str, np.dtype[Any]] = {"f8": np.dtype("<f8"), "i8": np.dtype("<i8"), "i4": np.dtype("<i4")}


def pack_array(a: np.ndarray) -> dict[str, Any]:
    """Turn an array into a small JSON object. Yes/no arrays take one bit per value."""
    if a.dtype == bool:
        kind, raw = "bits", np.packbits(a.ravel()).tobytes()
    elif np.issubdtype(a.dtype, np.floating):
        kind, raw = "f8", np.ascontiguousarray(a, "<f8").tobytes()
    elif np.issubdtype(a.dtype, np.integer):
        kind, raw = "i8", np.ascontiguousarray(a, "<i8").tobytes()
    else:
        raise TypeError(f"arrays of type {a.dtype} cannot be stored")
    data = base64.b64encode(zlib.compress(raw, 9)).decode("ascii")
    return {"type": kind, "shape": list(a.shape), "zlib_base64": data}


def unpack_array(obj: Any, *, source: str = "") -> np.ndarray:
    """Read an array written by pack_array. Checks the size before unpacking anything."""
    try:
        kind, shape, text = obj["type"], obj["shape"], obj["zlib_base64"]
        if not isinstance(shape, list) or not all(isinstance(n, int) and n >= 0 for n in shape):
            raise ValueError("the shape must be a list of whole numbers")
        count = math.prod(shape)
        size = (count + 7) // 8 if kind == "bits" else count * _KINDS[kind].itemsize
        if size > MAX_ARRAY_BYTES:
            raise ValueError(f"the array needs {size} bytes and the limit is {MAX_ARRAY_BYTES}")
        unpacker = zlib.decompressobj()
        raw = unpacker.decompress(base64.b64decode(text, validate=True), size + 1)
        if len(raw) != size:
            raise ValueError("the stored data does not have the stated size")
    except (KeyError, TypeError, ValueError, zlib.error) as problem:
        raise FileError(
            f"A stored array cannot be read: {problem}.",
            source=source,
            advice="Export the design again with metareferee.",
        ) from None
    if kind == "bits":
        return np.unpackbits(np.frombuffer(raw, np.uint8), count=count).astype(bool).reshape(shape)
    return np.frombuffer(raw, _KINDS[kind]).reshape(shape).copy()


def canonical_json(obj: Any) -> bytes:
    """One fixed way to write an object, so that equal objects always give equal bytes."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def finite_or_none(x: float | None) -> float | None:
    """JSON has no symbol for 'not a number', so such values are stored as null."""
    return None if x is None or not math.isfinite(x) else float(x)
