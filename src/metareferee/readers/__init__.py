"""Readers turn files of many kinds into one Design object. They never run code found in a file."""

from __future__ import annotations

import pathlib
from typing import Any

from metareferee.core.design import Design
from metareferee.errors import FileError
from metareferee.readers.arrays import read_arrays, refuse_pickle
from metareferee.readers.grids import read_pixel_table, read_voxels
from metareferee.readers.meshes import read_mesh
from metareferee.readers.strut_graphs import read_strut_npz
from metareferee.readers.surfaces import read_equation_file, region_design, surface_design

__all__ = [
    "read_design",
    "read_equation_file",
    "read_mesh",
    "read_pixel_table",
    "read_strut_npz",
    "read_voxels",
    "region_design",
    "surface_design",
]


def read_design(path: str | pathlib.Path, **options: Any) -> Design:
    """Read any supported file. The options belong to the reader of that file type and are listed in docs/formats.md."""
    path = pathlib.Path(path)
    refuse_pickle(path)
    kind = path.suffix.lower()
    options = {k: v for k, v in options.items() if v is not None}
    try:
        if kind == ".json":
            return Design.load(path, **options)
        if kind == ".npz" and "edge_index" in read_arrays(path):
            return read_strut_npz(path, **options)
        if kind in (".npz", ".npy"):
            if "voxel_mm" not in options:
                raise FileError(
                    "The edge length of one cube is missing.",
                    source=str(path),
                    advice="Add --voxel-mm 0.1, for example.",
                )
            return read_voxels(path, **options)
        if kind == ".csv":
            return read_pixel_table(path, **options)
        if kind == ".txt":
            return read_equation_file(path, **options)
        if kind in (".stl", ".obj"):
            return read_mesh(path, **options)
    except TypeError as problem:
        raise FileError(f"An option does not fit this file type: {problem}.", source=str(path)) from None
    raise FileError(
        f"Files of the type '{kind}' are not supported.",
        source=str(path),
        advice="Supported types: .json, .npz, .npy, .csv, .txt, .stl and .obj. See docs/formats.md.",
    )
