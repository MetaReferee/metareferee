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

A second question belongs here as well: how many cells must be tested together? The first pattern may repeat only after
two, four or more cells, and a smaller block cannot show it. `first_pattern` finds the answer with a single cell, by the
method of Bloch waves: in a wave, each cell moves like its neighbour, only a certain part of a swing later.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix, identity
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh, splu

from metareferee.errors import UnsupportedError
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


@dataclass(frozen=True)
class FirstPattern:
    """The first buckling pattern of an endless sheet of cells.

    strain, stress: average strain and stress at which the sheet buckles. Infinite if it never does.
    cells:          the pattern repeats after so many cells sideways and along the load.
    block_stress:   the stress at which a repeating block of a given size buckles. It is higher if the first pattern
                    does not fit into the block.
    """

    strain: float
    stress: float
    cells: tuple[int, int]
    block_stress: float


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


def softest(push: csc_matrix, stiff: csc_matrix, solve: Callable, exact: float) -> tuple[float, np.ndarray]:
    """The movement for which the stress takes away the largest share of the resistance, and this share.

    In a nearly solid block, very many movements are almost equally soft. No search can separate them, and none has to:
    after a while, any of them is good enough.
    """
    start = np.random.default_rng(1).normal(size=stiff.shape[0]).astype(stiff.dtype)
    inverse = LinearOperator(stiff.shape, solve, dtype=stiff.dtype)
    for limit, tries in ((exact, 50), (max(exact, 0.01), 500)):
        try:
            share, moves = eigsh(push, k=1, M=stiff, Minv=inverse, which="LA", tol=limit, maxiter=tries, v0=start)
            return float(share[0]), moves[:, 0]
        except ArpackNoConvergence:
            continue
    raise UnsupportedError(
        "The search for the first buckling pattern did not come to an end.",
        advice="Use a slightly different number of elements or pixels.",
    )


class _Squeezed:
    """A cell under a tiny squeeze: its resistance, and how the stress in its walls lowers this resistance.

    filled: share of solid in each element, for rough meshes. A partly filled element counts as a thinner sheet.
    """

    def __init__(
        self, mesh: QuadMesh, lame: float, shear: float, free_sides: bool, average: float,
        filled: np.ndarray | None = None,
    ) -> None:  # fmt: skip
        self.mesh = mesh
        x, n = mesh.corners, len(mesh.nodes)
        slope, area = _slopes(x)
        b = _strain_rows(slope, area, average)
        if filled is not None:
            area = area * filled[:, None]
        d = np.array([[lame + 2 * shear, lame, 0], [lame, lame + 2 * shear, 0], [0, 0, shear]])
        self.k = k = np.einsum("eqai,ab,eqbj,eq->eij", b, d, b, area)
        self.dof = dof = (2 * mesh.quads[:, :, None] + np.arange(2)).reshape(len(k), 8)
        self.rows, self.cols = np.repeat(dof, 8, axis=1).ravel(), np.tile(dof, (1, 8)).ravel()
        self.area = area

        held = mesh.bottom | mesh.top if mesh.plates else np.arange(n) == 0  # without plates, one held node is enough
        self.free = np.flatnonzero(np.repeat(~held, 2))
        self.stiff = self.assemble(k)
        self.solve = splu(self.stiff, **_SYMMETRIC).solve
        # movement for one unit of average strain sideways and along the load
        even = np.zeros((2, len(k), 8))
        even[0, :, 0::2], even[1, :, 1::2] = x[..., 0], x[..., 1]
        move = []
        for u in even:
            load = np.bincount(dof.ravel(), np.einsum("eij,ej->ei", k, u).ravel(), 2 * n)
            move.append(u + self.every(self.solve(-load[self.free]))[dof])
        size = mesh.size.prod()
        c = np.array([[np.einsum("ei,eij,ej->", p, k, q) / size for q in move] for p in move])
        side = -c[0, 1] / c[0, 0] if free_sides and not mesh.plates else 0.0
        squeezed = -(move[1] + side * move[0])
        self.stress = float(c[1, 1] + side * c[0, 1])  # average stress for the strain 1
        inside = np.einsum("ab,eqbi,ei->eqa", d, b, squeezed)
        sx, sy, sxy = np.moveaxis(inside, 2, 0)
        sz = lame / (2 * (lame + shear)) * (sx + sy)  # the sheet keeps its thickness
        self.mises = np.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2) + 3 * sxy**2)
        tensor = np.stack([inside[..., [0, 2]], inside[..., [2, 1]]], -2)
        softer = np.einsum("eqna,eqab,eqmb,eq->enm", slope, tensor, slope, area)
        self.softer = -np.einsum("enm,ab->enamb", softer, np.eye(2)).reshape(len(k), 8, 8)

    def assemble(self, parts: np.ndarray, free: np.ndarray | None = None) -> csc_matrix:
        n, free = 2 * len(self.mesh.nodes), self.free if free is None else free
        return coo_matrix((parts.ravel(), (self.rows, self.cols)), (n, n)).tocsc()[free][:, free]

    def every(self, moves: np.ndarray) -> np.ndarray:
        """Movement of all nodes, also of the ones that are held."""
        out = np.zeros(2 * len(self.mesh.nodes))
        out[self.free] = moves
        return out

    @cached_property
    def push(self) -> csc_matrix:
        return self.assemble(self.softer)

    def wave(self, q: tuple[Fraction, Fraction], exact: float = 1e-5) -> float:
        """Strain at which the sheet buckles in a wave. Each cell is the share q of a swing ahead of the one before."""
        if not any(q):
            free, k, push = self.free, self.stiff, self.push
        else:  # no node must be held, because a wave cannot move the whole sheet to one side
            lag = np.exp(2j * np.pi * (self.mesh.shift @ np.array(q, float)))
            if all((2 * v).denominator == 1 for v in q):  # the next cell moves alike or in the opposite way
                lag = np.rint(lag.real)
            turn = np.repeat(lag, 2, axis=1)
            both, free = turn.conj()[:, :, None] * turn[:, None, :], np.arange(2 * len(self.mesh.nodes))
            k, push = self.assemble(self.k * both, free), self.assemble(self.softer * both, free)
            k = k + 1e-12 * float(k.diagonal().real.mean()) * identity(len(free), format="csc")
            # without this tiny resistance, columns that hang together with nothing could slide past each other freely
        share, _ = softest(push, k, splu(k, **_SYMMETRIC).solve if any(q) else self.solve, exact)
        return 1 / share if share > 1e-9 else float("inf")

    def first_yield(self, limit: float, share: float = 0.01) -> float:
        """Average strain at which this share of the solid has reached the stress `limit` (von Mises).

        In sharp corners the highest stress has no fixed value, because it grows with every finer mesh. A small share of
        the solid gives a number that hardly depends on the mesh.
        """
        stress, area = self.mises.ravel(), self.area.ravel()
        order = np.argsort(-stress)
        reached = np.searchsorted(np.cumsum(area[order]), share * area.sum())
        return float(limit / stress[order[min(reached, len(order) - 1)]])


def _waves(repeats: Iterable[int]) -> list[tuple[Fraction, Fraction]]:
    """All waves that repeat after one of these numbers of cells, each only once. q and -q are the same pattern."""
    found: dict[tuple[Fraction, Fraction], None] = {}
    for n in repeats:
        for i in range(n):
            for j in range(n):
                q = (Fraction(i, n), Fraction(j, n))
                if ((-q[0]) % 1, (-q[1]) % 1) not in found:
                    found[q] = None
    return list(found)


def first_pattern(
    mesh: QuadMesh,
    lame: float,
    shear: float,
    *,
    block: tuple[int, int] = (2, 2),
    repeats: Iterable[int] = (1, 2, 3, 4, 8),
    free_sides: bool = True,
    average: float = 0.95,
) -> FirstPattern:
    """First buckling of an endless sheet, whatever the number of cells after which its pattern repeats.

    mesh:    a single cell.
    block:   size of the block that is tested, in cells.
    repeats: the numbers of cells after which a pattern may repeat. The answer is only as complete as this list.
    """
    cell = _Squeezed(mesh, lame, shear, free_sides, average)
    found = {q: cell.wave(q) for q in _waves(sorted({*repeats, *block}))}
    first = min(found, key=lambda q: round(found[q], 9))  # among equal ones, the wave over the fewest cells comes first
    fits = min(v for q, v in found.items() if not any(n % p.denominator for n, p in zip(block, q)))
    if not np.isfinite(found[first]):
        return FirstPattern(float("inf"), float("inf"), (1, 1), float("inf"))
    cells = (first[0].denominator, first[1].denominator)
    return FirstPattern(found[first], found[first] * cell.stress, cells, fits * cell.stress)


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
    cell, n = _Squeezed(mesh, lame, shear, free_sides, average), len(mesh.nodes)
    stiff, push, solve, free, area = cell.stiff, cell.push, cell.solve, cell.free, cell.area
    share, first = softest(push, stiff, solve, 1e-6)
    if share <= 1e-9:
        return Buckling(float("inf"), float("inf"), 0.0, np.zeros((n, 2)))
    strain = 1 / share
    wave = mesh.waviness(seed)
    wave = wave if mesh.plates else wave - wave[0]
    nearly = splu(stiff - (NEARLY_BETWEEN_PLATES if mesh.plates else NEARLY) * strain * push, **_SYMMETRIC)
    shape = cell.every(nearly.solve(push @ wave.ravel()[free])).reshape(n, 2)
    v = cell.every(first).reshape(n, 2)
    mass = np.bincount(mesh.quads.ravel(), np.repeat(area.sum(1) / 4, 4), n)
    if not mesh.plates:
        for move_all in (shape, v):  # without the movement of the whole cell
            move_all -= (mass[:, None] * move_all).sum(0) / mass.sum()
    swing = np.sqrt((mass[:, None] * v**2).sum() / float(first @ (stiff @ first)))
    period = float(2 * np.pi * swing * np.sqrt(lame + 2 * shear) / mesh.size[1])
    return Buckling(strain, strain * cell.stress, period, shape / np.linalg.norm(shape, axis=1).max())
