"""Two kinds of fingerprint.

The exact fingerprint is a short code for one geometry. It stays the same when nodes are listed in another
order, when struts are listed twice or backwards, and when the name or the history of the design changes.

The shape vector is a list of numbers that stays (almost) the same when a design is shifted, mirrored or
turned by a quarter. Two designs with a small distance between their shape vectors are near-copies.
"""

from __future__ import annotations

import numpy as np

from metareferee.core.design import Design, Grid, Region, Struts, Surface
from metareferee.core.encoding import canonical_json, sha256
from metareferee.geometry.raster import filling
from metareferee.geometry.struts import normalise


def _numbers(a: np.ndarray, digits: int = 9) -> list:
    """Round, and write minus zero as zero, so that harmless differences do not change the code."""
    return (np.round(np.asarray(a, float), digits) + 0.0).tolist()


def exact_fingerprint(design: Design) -> str:
    """SHA-256 code of the geometry in one fixed notation."""
    s = design.shape
    head: dict = {
        "version": 1,
        "kind": design.kind,
        "cell_mm": _numbers(design.cell_mm),
        "periodic": list(design.periodic),
        "load": _numbers(np.array(design.load_direction)),
    }
    if isinstance(s, Struts):
        t = normalise(s)
        head |= {
            "nodes": _numbers(t.nodes_fraction, 6),
            "from": t.start.tolist(),
            "to": t.end.tolist(),
            "shift": t.shift.tolist(),
            "radius": _numbers(t.radius_mm),
        }
        return sha256(canonical_json(head))
    if isinstance(s, Grid):
        head["shape"] = list(s.solid.shape)
        return sha256(canonical_json(head) + b"\n" + np.packbits(s.solid.ravel()).tobytes())
    if isinstance(s, Surface):
        head |= {"equation": "".join(s.equation.split()), "wall": round(s.wall_mm, 9)}
        return sha256(canonical_json(head))
    if isinstance(s, Region):
        return sha256(canonical_json(head | {"equation": "".join(s.equation.split())}))
    head["shape"] = [len(s.vertices_mm), len(s.triangles)]
    return sha256(
        canonical_json(head)
        + b"\n"
        + np.ascontiguousarray(s.vertices_mm, "<f8").tobytes()
        + np.ascontiguousarray(s.triangles, "<i8").tobytes()
    )


def shape_vector(design: Design, n: int | None = None, waves: int = 4) -> np.ndarray:
    """Strength of the longest waves in the pattern, sorted within each family of equivalent directions.

    A shift only changes where a wave starts, not how strong it is. Mirror images and quarter turns only
    swap directions within one family, so sorting removes them. Two cells that hold a different number of
    copies of one pattern are not recognised as equal.
    """
    d = design.dim
    solid = filling(design, n or {2: 256, 3: 64}[d])
    for axis, size in enumerate(solid.shape):  # a very coarse grid is made finer without changing it
        solid = np.repeat(solid, -(-(2 * waves + 1) // size), axis) if size <= 2 * waves else solid
    strength = np.abs(np.fft.fftn(solid)) / solid.sum()
    steps = np.arange(-waves, waves + 1)
    k = np.stack(np.meshgrid(*[steps] * d, indexing="ij"), -1).reshape(-1, d)
    k = k[(k != 0).any(1)]
    values = strength[tuple(k.T % np.array(solid.shape)[:, None])]
    family = np.sort(np.abs(k), axis=1)
    order = np.lexsort((-values, *family.T))
    return np.concatenate([[solid.mean()], values[order]])


def shape_distance(a: np.ndarray, b: np.ndarray) -> float:
    """0 for copies. Unrelated designs are usually further apart than 0.3."""
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a), np.linalg.norm(b)))


def nearest(vector: np.ndarray, library: np.ndarray) -> tuple[int, float]:
    """Index and distance of the closest entry in a library of shape vectors, one per row."""
    size = np.maximum(np.linalg.norm(library, axis=1), np.linalg.norm(vector))
    distance = np.linalg.norm(library - vector, axis=1) / size
    i = int(np.argmin(distance))
    return i, float(distance[i])
