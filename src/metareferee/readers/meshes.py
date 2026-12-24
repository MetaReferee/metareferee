"""Triangle meshes in STL and OBJ files."""

from __future__ import annotations

import pathlib
import struct

import numpy as np

from metareferee.core.design import MAX_FILE_BYTES, Design, Mesh
from metareferee.errors import DesignError, FileError

MAX_TRIANGLES = 5_000_000


def _stl(raw: bytes) -> np.ndarray:
    """Corners as an array of triangles x 3 x 3."""
    if len(raw) >= 84:
        count = struct.unpack_from("<I", raw, 80)[0]
        if len(raw) == 84 + 50 * count:
            if count > MAX_TRIANGLES:
                raise ValueError(f"{count:,} triangles, and the limit is {MAX_TRIANGLES:,}")
            row = np.dtype([("normal", "<f4", 3), ("corner", "<f4", (3, 3)), ("extra", "<u2")])
            return np.frombuffer(raw, row, count, 84)["corner"].astype(float)
    text = raw.decode("utf-8")
    if not text.lstrip().lower().startswith("solid"):
        raise ValueError("this is neither a binary nor a text STL file")
    numbers = []
    for line in text.splitlines():
        words = line.split()
        if words and words[0].lower() == "vertex":
            if len(words) != 4:
                raise ValueError(f"a corner needs three numbers: '{line.strip()[:60]}'")
            numbers.append([float(w) for w in words[1:]])
    if len(numbers) % 3 or not numbers:
        raise ValueError("the number of corners is not a multiple of three")
    return np.array(numbers).reshape(-1, 3, 3)


def _obj(raw: bytes) -> np.ndarray:
    points: list[list[float]] = []
    corners: list[tuple[int, int, int]] = []
    for line in raw.decode("utf-8").splitlines():
        words = line.split()
        if not words:
            continue
        if words[0] == "v":
            if len(words) < 4:
                raise ValueError(f"a point needs three numbers: '{line.strip()[:60]}'")
            points.append([float(w) for w in words[1:4]])
        elif words[0] == "f":
            index = [int(w.split("/")[0]) for w in words[1:]]
            index = [i - 1 if i > 0 else len(points) + i for i in index]
            if len(index) < 3 or min(index) < 0 or max(index) >= len(points):
                raise ValueError(f"a face names a point that does not exist: '{line.strip()[:60]}'")
            corners += [(index[0], index[k], index[k + 1]) for k in range(1, len(index) - 1)]
            if len(corners) > MAX_TRIANGLES:
                raise ValueError(f"more than {MAX_TRIANGLES:,} triangles")
    if not corners:
        raise ValueError("the file holds no faces")
    return np.array(points)[np.array(corners)]


def join_corners(corners: np.ndarray, tolerance: float = 1e-7) -> tuple[np.ndarray, np.ndarray]:
    """Turn loose triangles into points and triangles, and leave out triangles without an area."""
    if not np.isfinite(corners).all():
        raise ValueError("a corner is not a finite number")
    flat = corners.reshape(-1, 3)
    size = float((flat.max(0) - flat.min(0)).max())
    if not size > 0:
        raise ValueError("the mesh has no size")
    key = np.rint((flat - flat.min(0)) / (tolerance * size)).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    triangles = inverse.reshape(-1, 3)
    good = (
        (triangles[:, 0] != triangles[:, 1])
        & (triangles[:, 1] != triangles[:, 2])
        & (triangles[:, 2] != triangles[:, 0])
    )
    return flat[first], triangles[good]


def read_mesh(
    path: str | pathlib.Path, *, cell_mm: tuple[float, float, float] | None = None, unit_mm: float = 1.0
) -> Design:
    """Read a closed mesh. Without a cell size, the outer box of the part is taken as its cell."""
    path = pathlib.Path(path)
    try:
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(f"the file is larger than {MAX_FILE_BYTES:,} bytes")
        raw = path.read_bytes()
        points, triangles = join_corners(_obj(raw) if path.suffix.lower() == ".obj" else _stl(raw))
    except (OSError, UnicodeDecodeError, ValueError, OverflowError) as problem:
        raise FileError(f"The mesh cannot be read: {problem}.", source=str(path)) from None
    points = (points - points.min(0)) * float(unit_mm)
    box = points.max(0)
    cell = box if cell_mm is None else np.asarray(cell_mm, float)
    if cell.shape != (3,) or (cell < box * (1 - 1e-6)).any():
        raise DesignError("The cell is smaller than the part.", source=str(path))
    if len(triangles) < 4 or (box <= 0).any():
        raise FileError("The mesh is flat or has too few triangles.", source=str(path))
    a, b, c = (points[triangles[:, k]] for k in range(3))
    if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:
        triangles = triangles[:, ::-1]  # the file lists corners clockwise
    return Design(path.stem, Mesh(points, triangles), np.diag(cell), origin={"method": "unknown", "file": path.name})


def save_stl(design: Design, path: str | pathlib.Path) -> None:
    m = design.shape
    if not isinstance(m, Mesh):
        raise DesignError("Only meshes can be written as STL.", source=design.name)
    corner = m.vertices_mm[m.triangles].astype("<f4")
    normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-30)[:, None]
    row = np.zeros(len(corner), np.dtype([("normal", "<f4", 3), ("corner", "<f4", (3, 3)), ("extra", "<u2")]))
    row["normal"], row["corner"] = normal, corner
    head = b"MetaReferee design, lengths in millimetres".ljust(80, b" ")
    pathlib.Path(path).write_bytes(head + struct.pack("<I", len(row)) + row.tobytes())


def save_obj(design: Design, path: str | pathlib.Path) -> None:
    m = design.shape
    if not isinstance(m, Mesh):
        raise DesignError("Only meshes can be written as OBJ.", source=design.name)
    lines = ["# MetaReferee design, lengths in millimetres"]
    lines += ["v " + " ".join(repr(float(c)) for c in p) for p in m.vertices_mm]
    lines += ["f " + " ".join(str(int(i) + 1) for i in t) for t in m.triangles]
    pathlib.Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
