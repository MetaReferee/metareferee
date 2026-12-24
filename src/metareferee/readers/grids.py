"""Designs made of squares (pixels) or cubes (voxels)."""

from __future__ import annotations

import pathlib

import numpy as np

from metareferee.core.design import MAX_FILE_BYTES, Design, Grid
from metareferee.errors import FileError
from metareferee.readers.arrays import read_arrays

MAX_PIXELS = 4096 * 4096


def mirror_quarter(q: np.ndarray) -> np.ndarray:
    """Build the full cell from one quarter, exactly as the VideoMetamaterials script does.

    The first index of the quarter runs sideways and the second one along the load. The full cell starts
    with the quarter sideways, but with its mirror image along the load.
    """
    half = np.concatenate([q, q[::-1]], axis=0)
    return np.concatenate([half[:, ::-1], half], axis=1)


def _yes_no(a: np.ndarray, threshold: float | None, path: str | pathlib.Path) -> np.ndarray:
    if a.dtype == bool:
        return a
    if not np.isfinite(a).all():
        raise FileError("The grid contains values that are not finite numbers.", source=str(path))
    if threshold is not None:
        return np.asarray(a > threshold)
    if not np.isin(np.unique(a), (0, 1)).all():
        raise FileError(
            "The grid holds values other than 0 (empty) and 1 (solid).",
            source=str(path),
            advice="Give a threshold. Values above it count as solid.",
        )
    return a.astype(bool)


def read_pixel_table(
    path: str | pathlib.Path,
    *,
    row: int = 0,
    quarter: bool = True,
    cell_mm: float = 1.0,
    threshold: float | None = None,
) -> Design:
    """Read one design from a table with one flat picture per line, such as `geometries.csv` of VideoMetamaterials.

    quarter: the line holds one quarter of the cell, which is mirrored twice.
    cell_mm: edge length of the full cell in millimetres.
    """
    path = pathlib.Path(path)
    line = ""
    try:
        if path.stat().st_size > 5 * MAX_FILE_BYTES:
            raise FileError("The table is too large.", source=str(path), advice="Split it into smaller files.")
        with path.open(encoding="utf-8") as f:
            for number, line in enumerate(f):  # noqa: B007
                if number == row:
                    break
            else:
                raise FileError(f"The table has no line {row}. Lines are counted from 0.", source=str(path))
    except (OSError, UnicodeDecodeError) as problem:
        raise FileError(f"The file cannot be read: {problem}.", source=str(path)) from None
    parts = line.split(",")
    side = round(len(parts) ** 0.5)
    if side * side != len(parts) or side < 2 or len(parts) > MAX_PIXELS:
        raise FileError(f"Line {row} holds {len(parts)} values, which is not a square picture.", source=str(path))
    try:
        values = np.array([float(p) for p in parts]).reshape(side, side)
    except ValueError as problem:
        raise FileError(f"Line {row} holds something that is not a number: {problem}.", source=str(path)) from None
    solid = _yes_no(values, threshold, path)
    if quarter:
        solid = mirror_quarter(solid)
    return Design(
        f"{path.stem} line {row}",
        Grid(solid),
        np.eye(2) * float(cell_mm),
        origin={"method": "unknown", "file": path.name, "line": row},
    )


def save_pixel_table(designs: list[Design], path: str | pathlib.Path) -> None:
    """Write full cells, one per line, as 0 and 1. Read them back with quarter=False."""
    with pathlib.Path(path).open("w", encoding="utf-8") as f:
        for d in designs:
            if not isinstance(d.shape, Grid) or d.dim != 2 or d.shape.solid.shape[0] != d.shape.solid.shape[1]:
                raise FileError("Only square pixel designs can be written as a table.", source=d.name)
            f.write(",".join("1" if v else "0" for v in d.shape.solid.ravel()) + "\n")


def read_voxels(path: str | pathlib.Path, *, voxel_mm: float, key: str = "", threshold: float | None = None) -> Design:
    """Read a 2D or 3D array. The first index runs along the first repeat direction."""
    if not voxel_mm > 0:
        raise FileError("The edge length of one cube in millimetres (voxel_mm) must be above zero.", source=str(path))
    arrays = read_arrays(path)
    if key:
        if key not in arrays:
            raise FileError(
                f"There is no array '{key}'. The file holds: {', '.join(sorted(arrays))}.", source=str(path)
            )
        a = arrays[key]
    else:
        fitting = [v for v in arrays.values() if v.ndim in (2, 3)]
        if len(fitting) != 1:
            raise FileError(
                f"The file holds {len(fitting)} arrays with two or three dimensions, so the choice is unclear.",
                source=str(path),
                advice=f"Name one with key. The file holds: {', '.join(sorted(arrays))}.",
            )
        a = fitting[0]
    solid = _yes_no(a, threshold, path)
    return Design(
        pathlib.Path(path).stem,
        Grid(solid),
        np.diag(np.array(solid.shape) * float(voxel_mm)),
        origin={"method": "unknown", "file": pathlib.Path(path).name},
    )


def save_voxels(design: Design, path: str | pathlib.Path) -> None:
    if not isinstance(design.shape, Grid):
        raise FileError("Only pixel and voxel designs can be written as an array.", source=design.name)
    np.savez_compressed(path, solid=design.shape.solid)
