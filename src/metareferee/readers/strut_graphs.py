"""Strut graphs in .npz files, as used by the MetamatBench collection.

Nodes are fractions of the cell. Nodes on a face of the cell are usually repeated on the opposite face;
they are joined later. These files hold no strut thickness, so it follows from a wanted density.
"""

from __future__ import annotations

import pathlib

import numpy as np

from metareferee.core.design import Design, Struts
from metareferee.errors import DesignError, FileError
from metareferee.geometry.struts import normalise, radius_for_density
from metareferee.readers.arrays import need, read_arrays

MAX_NODES = 100_000


def cell_from_lengths(lengths: np.ndarray, angles_deg: np.ndarray) -> np.ndarray:
    """Repeat vectors from three edge lengths and the angles between edges 2-3, 1-3 and 1-2."""
    a, b, c = (float(v) for v in lengths)
    if min(a, b, c) <= 0 or not np.isfinite([a, b, c]).all():
        raise DesignError("The three edge lengths of the cell must be above zero.", source="lengths")
    ca, cb, cg = np.cos(np.radians(np.asarray(angles_deg, float)))
    sg = np.sqrt(max(0.0, 1 - cg * cg))
    if sg < 1e-9:
        raise DesignError("The angles of the cell do not span a volume.", source="angles")
    y = (ca - cb * cg) / sg
    z2 = 1 - cb * cb - y * y
    if z2 <= 1e-12:
        raise DesignError("The angles of the cell do not span a volume.", source="angles")
    return np.array([[a, 0, 0], [b * cg, b * sg, 0], [c * cb, c * y, c * np.sqrt(z2)]])


def read_strut_npz(
    path: str | pathlib.Path, *, density: float | None = None, radius_mm: float | None = None, unit_mm: float = 1.0
) -> Design:
    """Read one strut graph.

    unit_mm:   how many millimetres one length unit of the file stands for.
    density:   wanted share of solid, counted without correcting for overlap at the nodes. Sets the radius.
    radius_mm: one radius for all struts, instead of a density.
    """
    if (density is None) == (radius_mm is None):
        raise FileError(
            "The file holds no strut thickness, so exactly one of density and radius_mm is needed.",
            source=str(path),
            advice="For example: --density 0.1",
        )
    arrays = read_arrays(path)
    lengths = need(arrays, ("lengths",), path).ravel()
    angles = arrays.get("angles", np.full(3, 90.0)).ravel()
    if len(lengths) != 3 or len(angles) != 3:
        raise FileError("The arrays 'lengths' and 'angles' must hold three numbers each.", source=str(path))
    cell = cell_from_lengths(lengths, angles) * float(unit_mm)
    edges = need(arrays, ("edge_index", "origin_edge_index"), path)
    if edges.ndim != 2 or 2 not in edges.shape:
        raise FileError(f"The array 'edge_index' must have the shape 2 x struts, not {edges.shape}.", source=str(path))
    edges = (edges if edges.shape[0] == 2 else edges.T).astype(np.int64)
    if "frac_coords" in arrays:
        nodes = arrays["frac_coords"].astype(float)
    else:
        cart = need(arrays, ("cart_coords",), path).astype(float)
        nodes = cart @ np.linalg.inv(cell / float(unit_mm)) if cart.ndim == 2 and cart.shape[1] == 3 else cart
    if nodes.ndim != 2 or nodes.shape[1] != 3 or len(nodes) > MAX_NODES:
        raise FileError(
            f"The node positions must have the shape nodes x 3, with at most {MAX_NODES:,} nodes.", source=str(path)
        )
    count = edges.shape[1]
    struts = Struts(nodes, edges[0], edges[1], np.zeros((count, 3), int), np.full(count, float(radius_mm or 1.0)))
    struts = normalise(struts)
    if density is not None:
        r = radius_for_density(struts, cell, density)
        struts = Struts(struts.nodes_fraction, struts.start, struts.end, struts.shift, np.full(len(struts.start), r))
    return Design(pathlib.Path(path).stem, struts, cell, origin={"method": "unknown", "file": pathlib.Path(path).name})


def save_strut_npz(design: Design, path: str | pathlib.Path) -> None:
    """Write a strut design in the same layout. Struts that leave the cell get an extra end node outside."""
    s = design.shape
    if not isinstance(s, Struts) or design.dim != 3:
        raise DesignError("Only 3D strut designs can be written in this format.", source=design.name)
    cell = design.cell_mm
    lengths = np.linalg.norm(cell, axis=1)
    u = cell / lengths[:, None]
    angles = np.degrees(np.arccos(np.clip([u[1] @ u[2], u[0] @ u[2], u[0] @ u[1]], -1, 1)))
    nodes = [tuple(x) for x in s.nodes_fraction]
    number = {(i, (0, 0, 0)): i for i in range(len(nodes))}
    ends = []
    for j, k in zip(s.end.tolist(), map(tuple, s.shift.tolist())):
        if (j, k) not in number:
            number[(j, k)] = len(nodes)
            nodes.append(tuple(s.nodes_fraction[j] + k))
        ends.append(number[(j, k)])
    np.savez_compressed(
        path,
        lengths=lengths,
        angles=angles,
        frac_coords=np.array(nodes),
        edge_index=np.array([s.start, ends]),
        radius_mm=s.radius_mm,
    )
