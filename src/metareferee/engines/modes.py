"""When does a plane cell buckle, and how slowly does it swing? A quick calculation for small strain.

A cell with thin walls buckles at a small strain. In a crushing test that follows the motion, the walls need time to
bend sideways, and the stress keeps rising meanwhile. The test is only right if it passes this point slowly enough.
This module finds the point beforehand, with the mesh of the crushing test:

1. The cell is squeezed by a tiny amount, which gives the stress in every element.
2. The stress in a wall lowers its resistance against sideways bending. Classical buckling theory asks by which factor
   this stress must grow until the resistance of one pattern of movement is used up.
3. The same pattern, set free without any load, would swing with a certain period. This is its natural clock.

The material counts as elastic, and all changes of shape before buckling count as small. For thick walls, the material
yields first, and the buckling strain is then only a large number without a meaning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh, splu

from metareferee.geometry.quads import QuadMesh

_G = 1 / np.sqrt(3)
_POINTS = np.array([[-_G, -_G], [_G, -_G], [_G, _G], [-_G, _G]])
_CORNERS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
_SYMMETRIC: dict[str, Any] = {
    "permc_spec": "MMD_AT_PLUS_A",
    "diag_pivot_thresh": 0.0,
    "options": {"SymmetricMode": True},
}
NEARLY = 0.98
"""Share of the buckling stress under which the shape of the flaw grows."""
NEARLY_BETWEEN_PLATES = 0.9999
"""The same for a cell or a whole sample between two plates. The smooth wave hardly contains the short waves in which
many small walls buckle, so these need more room to grow."""


@dataclass(frozen=True)
class Buckling:
    """The first buckling pattern of a perfect elastic cell.

    strain:  average strain along the load at which the cell buckles. Infinite if it never does.
    stress:  average stress at this point, in the unit of the stiffness.
    period:  time of one free swing of the pattern, divided by the time that sound needs along the height of the cell.
    shape:   how a slightly wavy cell bends shortly before it buckles. The largest movement of a node has the length 1.
    """

    strain: float
    stress: float
    period: float
    shape: np.ndarray


def _slopes(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Slopes of the corner functions at the four points of each element (elements, points, corners, 2), and areas."""
    local = np.array([0.25 * _CORNERS * (1 + _CORNERS[:, ::-1] * p[::-1]) for p in _POINTS])  # points, corners, 2
    j = np.einsum("qna,enb->eqab", local, x)
    area = np.linalg.det(j)
    return np.einsum("eqab,qnb->eqna", np.linalg.inv(j), local), area


def _strain_rows(slope: np.ndarray, area: np.ndarray, average: float) -> np.ndarray:
    """Strain (xx, yy, xy) from the movement of the corners. Part of the change of area is averaged over the element."""
    e = len(slope)
    b = np.zeros((e, 4, 3, 8))
    b[:, :, 0, 0::2] = b[:, :, 2, 1::2] = slope[..., 0]
    b[:, :, 1, 1::2] = b[:, :, 2, 0::2] = slope[..., 1]
    grow = b[:, :, 0] + b[:, :, 1]
    mean = (grow * area[:, :, None]).sum(1, keepdims=True) / area.sum(1)[:, None, None]
    shift = 0.5 * average * (mean - grow)
    b[:, :, 0] += shift
    b[:, :, 1] += shift
    return b


def buckling(
    mesh: QuadMesh, lame: float, shear: float, *, free_sides: bool = True, average: float = 0.95, seed: int = 1
) -> Buckling:
    """First buckling of a cell that repeats in all directions and is squeezed along its second direction.

    lame, shear: the two elastic constants of the solid. The cell cannot shear on average, as in the crushing test.

    seed: random start of the smooth wave from which the shape grows.

    If the mesh lies between two plates, its lowest and highest nodes are held by them, and the cell keeps its width.

    Symmetric cells often have two or more patterns that need the same stress. A computer then returns any mixture of
    them, with any sign, so the pattern itself is no good description of a flaw. The shape is therefore the answer to
    another question: how does a cell with a fixed small waviness bend under 98% of the buckling stress? This grows
    mainly in the first patterns, and it does not depend on the mesh or on chance.
    """
    x, n = mesh.corners, len(mesh.nodes)
    slope, area = _slopes(x)
    b = _strain_rows(slope, area, average)
    d = np.array([[lame + 2 * shear, lame, 0], [lame, lame + 2 * shear, 0], [0, 0, shear]])
    k = np.einsum("eqai,ab,eqbj,eq->eij", b, d, b, area)
    dof = (2 * mesh.quads[:, :, None] + np.arange(2)).reshape(len(k), 8)
    rows, cols = np.repeat(dof, 8, axis=1).ravel(), np.tile(dof, (1, 8)).ravel()

    held = mesh.bottom | mesh.top if mesh.plates else np.arange(n) == 0  # without plates, holding one node is enough
    free = np.flatnonzero(np.repeat(~held, 2))

    def assemble(parts: np.ndarray) -> csc_matrix:
        return coo_matrix((parts.ravel(), (rows, cols)), (2 * n, 2 * n)).tocsc()[free][:, free]

    def every(moves: np.ndarray) -> np.ndarray:  # movement of all nodes, also of the ones that are held
        out = np.zeros(2 * n)
        out[free] = moves
        return out

    stiff = assemble(k)
    solve = splu(stiff, **_SYMMETRIC).solve
    # movement for one unit of average strain sideways and along the load
    even = np.zeros((2, len(k), 8))
    even[0, :, 0::2], even[1, :, 1::2] = x[..., 0], x[..., 1]
    move = []
    for u in even:
        load = np.bincount(dof.ravel(), np.einsum("eij,ej->ei", k, u).ravel(), 2 * n)
        move.append(u + every(solve(-load[free]))[dof])
    size = mesh.size.prod()
    c = np.array([[np.einsum("ei,eij,ej->", p, k, q) / size for q in move] for p in move])
    side = -c[0, 1] / c[0, 0] if free_sides and not mesh.plates else 0.0
    squeezed = -(move[1] + side * move[0])
    stress = float(c[1, 1] + side * c[0, 1])  # average stress for the strain 1
    inside = np.einsum("ab,eqbi,ei->eqa", d, b, squeezed)
    tensor = np.stack([inside[..., [0, 2]], inside[..., [2, 1]]], -2)
    softer = np.einsum("eqna,eqab,eqmb,eq->enm", slope, tensor, slope, area)
    push = assemble(-np.einsum("enm,ab->enamb", softer, np.eye(2)).reshape(len(k), 8, 8))
    start, inverse = np.random.default_rng(1).normal(size=len(free)), LinearOperator(stiff.shape, solve, dtype=float)
    try:
        factor, pattern = eigsh(push, k=1, M=stiff, Minv=inverse, which="LA", tol=1e-6, v0=start)
    except ArpackNoConvergence:
        factor = np.zeros(1)
    if factor[0] <= 1e-9:
        return Buckling(float("inf"), float("inf"), 0.0, np.zeros((n, 2)))
    strain, first = float(1 / factor[0]), pattern[:, 0]
    wave = mesh.waviness(seed)
    wave = wave if mesh.plates else wave - wave[0]
    nearly = splu(stiff - (NEARLY_BETWEEN_PLATES if mesh.plates else NEARLY) * strain * push, **_SYMMETRIC)
    shape = every(nearly.solve(push @ wave.ravel()[free])).reshape(n, 2)
    v = every(first).reshape(n, 2)
    mass = np.bincount(mesh.quads.ravel(), np.repeat(area.sum(1) / 4, 4), n)
    if not mesh.plates:
        for move_all in (shape, v):  # without the movement of the whole cell
            move_all -= (mass[:, None] * move_all).sum(0) / mass.sum()
    swing = np.sqrt((mass[:, None] * v**2).sum() / float(first @ (stiff @ first)))
    period = float(2 * np.pi * swing * np.sqrt(lame + 2 * shear) / mesh.size[1])
    return Buckling(strain, strain * stress, period, shape / np.linalg.norm(shape, axis=1).max())
