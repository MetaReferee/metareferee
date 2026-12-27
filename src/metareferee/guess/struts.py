"""Numbers that describe a lattice of struts and take less than a second: its shape, its stiffness and its weak points.

They belong to the data set MR-Truss. A program can learn from them how the crushing curve of a lattice will look,
because they hold what classical mechanics knows before the first strut yields.
"""

from __future__ import annotations

import itertools

import numpy as np

from metareferee.core.cards_in import Material
from metareferee.core.design import Design, Struts
from metareferee.engines.frames import Frame
from metareferee.engines.native.lattice import standing
from metareferee.errors import UnsupportedError
from metareferee.geometry.struts import normalise, relative_density

SHARES = (0.25, 0.5, 0.75, 0.9, 1.0)
WAVES = tuple(itertools.product((0, 1), repeat=3))
"""Buckling patterns that are tried, in halves of a swing from one cell to the next, along the three edges."""
STRUT_SHAPE = (
    "solid share",
    "struts in a cell",
    "struts at a joint",
    *(f"length over diameter, {q}" for q in ("shortest strut", "middle", "longest strut")),
    *(
        f"share of the solid in struts at {a} to {b} degrees to the load"
        for a, b in ((0, 30), (30, 50), (50, 70), (70, 90))
    ),
    "average squared cosine of the angle to the load",
    "difference between the two directions sideways",
)
STRUT_LOAD = (
    "stiffness along the load",
    "stiffness along the load, as a share of the solid in it",
    *(f"widening {a} for each unit of compression" for a in ("along the first edge", "along the second edge")),
    "share of the stored energy that stretches the struts",
    *(f"stress that {q:.0%} of the solid stay below" for q in SHARES),
    *("buckling stress of the pattern " + " ".join(map(str, w)) for w in WAVES),
)  # fmt: skip
PARTS = 3
"""Pieces of each strut in the quick calculation."""


def strut_numbers(design: Design, material: Material) -> np.ndarray:
    """One value for each entry of STRUT_SHAPE and STRUT_LOAD. Stresses belong to an average stress of 1.

    Stiffness and buckling stresses are in MPa. A pattern that never buckles gets 1e6 MPa.
    """
    cell = standing(design)
    if not isinstance(cell.shape, Struts) or cell.dim != 3:
        raise UnsupportedError("These numbers only exist for lattices of struts in space.", source=design.name)
    s = normalise(cell.shape)
    v = s.vectors_mm(cell.cell_mm)
    length = np.linalg.norm(v, axis=1)
    volume, slender, cosine = length * s.radius_mm**2, length / (2 * s.radius_mm), np.abs(v[:, 2]) / length
    volume, angle = volume / volume.sum(), np.degrees(np.arccos(np.clip(cosine, 0, 1)))
    solid = relative_density(s, cell.cell_mm)
    edges = (0, 30, 50, 70, 90.001)
    shape = [
        solid, len(length), 2 * len(length) / len(s.nodes_fraction), slender.min(), np.median(slender), slender.max(),
        *(volume[(angle >= a) & (angle < b)].sum() for a, b in itertools.pairwise(edges)),
        (volume * cosine**2).sum(), abs((volume * (v[:, 0] ** 2 - v[:, 1] ** 2) / length**2).sum()),
    ]  # fmt: skip

    young, poisson = material.small_strain
    f = Frame(s, cell.cell_mm, young, poisson, parts=PARTS)
    strain, stiff = f.squeezed(np.array([0.0, 0.0, 1.0]))
    u = f._stretched(strain)
    ends = np.einsum("nij,nj->ni", f.k, u).reshape(len(u), 2, f.per_node)
    pull = np.einsum("ni,ni->n", ends[:, 1, :3], f.along)
    turn = ends[:, :, 3:]
    turn = turn - np.einsum("nei,ni->ne", turn, f.along)[..., None] * f.along[:, None]
    fibre = (np.abs(pull) / f.area + np.linalg.norm(turn, axis=2).max(1) * f.radius / f.inertia) / stiff
    stretched = float((pull**2 / f.pull).sum() / np.einsum("ni,nij,nj->", u, f.k, u))
    order, weight = np.argsort(fibre), f.length * f.area
    passed = np.cumsum(weight[order]) / weight.sum()
    levels = [float(fibre[order][min(int(np.searchsorted(passed, q - 1e-9)), len(order) - 1)]) for q in SHARES]
    forces = f.forces(strain)
    buckles = [min(f.buckling(forces, np.array(w) / 2) * stiff, 1e6) for w in WAVES]
    load = [stiff, stiff / (young * solid), strain[0, 0], strain[1, 1], stretched, *levels, *buckles]
    return np.array([*shape, *load], float)


def for_strut_network(numbers: np.ndarray) -> np.ndarray:
    """The numbers in the form in which a network gets them. Values that span many sizes count by their logarithm."""
    names, out = (*STRUT_SHAPE, *STRUT_LOAD), np.array(numbers, float)
    many = [any(w in n for w in ("struts in", "length over", "stiffness", "stress")) for n in names]
    out[..., many] = np.log(np.clip(out[..., many], 1e-4, 1e6))
    return out


def likeness(a: np.ndarray, b: np.ndarray, scale: float) -> np.ndarray:
    """How similar each lattice of a is to each one of b: 1 if all their numbers are equal, and nearly 0 far away."""
    a, b = a.astype(float), b.astype(float)
    apart = (a**2).sum(1)[:, None] + (b**2).sum(1) - 2 * a @ b.T
    return np.asarray(np.exp(-np.sqrt(np.maximum(apart, 0)) / scale))
