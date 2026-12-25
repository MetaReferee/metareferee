"""Waves in lattices made of slender struts: vibration and the start of buckling.

A wave can stretch over many cells. Its wave vector q states how far it moves on from one cell to the next, as a
share of a full turn. With q = (0.5, 0), cells that are neighbours along the first direction move in opposite ways.
One cell is enough to calculate every such wave (Bloch's theorem).

All struts are slender: shear and the turning inertia of a cross-section are left out. In the plane, a strut is a wall
of unit depth. For a wall that cannot move sideways out of the plane, give E / (1 - poisson^2) as its stiffness.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh, splu

from metareferee.core.design import Struts
from metareferee.geometry.struts import normalise

# one strut with a sideways shape of third order: end positions and end slopes, for length 1
_BEND = np.array([[12, 6, -12, 6], [6, 4, -6, 2], [-12, -6, 12, -6], [6, 2, -6, 4]], float)
_MASS = np.array([[156, 22, 54, -13], [22, 4, 13, -3], [54, 13, 156, -22], [-13, -3, -22, 4]], float) / 420
_PULL = np.array([[36, 3, -36, 3], [3, 4, -3, -1], [-36, -3, 36, -3], [3, -1, -3, 4]], float) / 30
_BAR = np.array([[1, -1], [-1, 1]], float)
_BAR_MASS = np.array([[2, 1], [1, 2]], float) / 6


def assemble(parts: np.ndarray, dof: np.ndarray, shift: np.ndarray, q: np.ndarray, size: int) -> np.ndarray:
    """Add up part matrices. shift tells for each degree of freedom of a part in which cell it lies."""
    turn = np.exp(2j * np.pi * (shift @ np.asarray(q, float)))
    out = np.zeros((size, size), complex)
    np.add.at(out, (dof[:, :, None], dof[:, None, :]), turn.conj()[:, :, None] * parts * turn[:, None, :])
    return 0.5 * (out + out.conj().T)


def own_frequencies(stiffness: np.ndarray, mass: np.ndarray, count: int | None = None) -> np.ndarray:
    """Lowest angular frequencies of a system, in radians per unit of time."""
    last = None if count is None else (0, min(count, len(mass)) - 1)
    return np.sqrt(np.maximum(eigh(stiffness, mass, eigvals_only=True, subset_by_index=last), 0))


class Frame:
    """A periodic lattice of round struts (space) or walls of unit depth (plane), all rigidly joined."""

    def __init__(
        self,
        struts: Struts,
        cell_mm: np.ndarray,
        youngs: float = 1.0,
        poisson: float = 0.3,
        density: float = 1.0,
        parts: int = 6,
    ) -> None:
        """parts: number of pieces that each strut is cut into. More pieces resolve shorter waves."""
        s = normalise(struts)
        self.d, self.cell = s.dim, np.asarray(cell_mm, float)
        d, n, joints = self.d, len(s.start), len(s.nodes_fraction)
        turns = 1 if d == 2 else 3
        self.per_node = d + turns
        between = joints + np.arange(n * (parts - 1)).reshape(n, parts - 1)
        chain = np.concatenate([s.start[:, None], between, s.end[:, None]], 1)
        self.start, self.end = chain[:, :-1].ravel(), chain[:, 1:].ravel()
        self.size = self.per_node * (joints + between.size)
        moved = np.zeros((n, parts, d))
        moved[:, -1] = s.shift  # only the last piece of a strut leaves the cell
        self.vector = np.repeat(s.vectors_mm(self.cell) / parts, parts, 0)
        self.length = np.linalg.norm(self.vector, axis=1)
        r = np.repeat(s.radius_mm, parts)
        area, bend = (2 * r, (2 * r) ** 3 / 12) if d == 2 else (np.pi * r**2, np.pi * r**4 / 4)
        self.pull = youngs * area / self.length
        self.radius, self.area, self.inertia = r, area, bend

        def expand(x: np.ndarray) -> np.ndarray:
            return x[:, None, None]

        length, line = expand(self.length), expand(density * area * self.length)
        self.along = self.vector / self.length[:, None]
        axial = self._rows(self.along, None)
        k = expand(self.pull) * self._square(axial, _BAR)
        m = line * self._square(axial, _BAR_MASS)
        self.tension = np.zeros_like(k)
        for sideways, axis in self._planes():
            q = self._rows(sideways, axis)
            q[:, 1::2] *= length  # slopes become lengths, so that the matrices above fit any length
            k += expand(youngs * bend / self.length**3) * self._square(q, _BEND)
            m += line * self._square(q, _MASS)
            self.tension += self._square(q, _PULL) / length
        if d == 3:
            twist = np.roll(self._rows(self.along, None), d, axis=2)
            shear = youngs / (2 + 2 * poisson)
            k += expand(shear * 2 * bend / self.length) * self._square(twist, _BAR)
            m += expand(density * 2 * bend * self.length) * self._square(twist, _BAR_MASS)
        self.k, self.m = k, m
        own = np.arange(self.per_node)
        self.dof = np.concatenate([self.per_node * e[:, None] + own for e in (self.start, self.end)], 1)
        self.shift = np.zeros((*self.dof.shape, d))
        self.shift[:, self.per_node :] = moved.reshape(-1, 1, d)

    def _planes(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Pairs of a sideways direction and the axis that a strut turns around when it bends that way."""
        t = self.along
        if self.d == 2:
            return [(np.stack([-t[:, 1], t[:, 0]], 1), np.ones((len(t), 1)))]
        other = np.eye(3)[np.argmin(np.abs(t), axis=1)]
        a = np.cross(t, other)
        a /= np.linalg.norm(a, axis=1)[:, None]
        b = np.cross(t, a)
        return [(a, b), (b, -a)]

    def _rows(self, move: np.ndarray, turn: np.ndarray | None) -> np.ndarray:
        """Matrix that picks the movement along `move`, and the turn around `turn`, at both ends of each part."""
        p, d = self.per_node, self.d
        out = np.zeros((len(move), 2 if turn is None else 4, 2 * p))
        step = 1 if turn is None else 2
        out[:, 0, :d] = out[:, step, p : p + d] = move
        if turn is not None:
            out[:, 1, d:p] = out[:, 3, p + d :] = turn
        return out

    @staticmethod
    def _square(q: np.ndarray, middle: np.ndarray) -> np.ndarray:
        return np.asarray(np.einsum("nai,ab,nbj->nij", q, middle, q))

    def _matrix(self, parts: np.ndarray, q: np.ndarray) -> np.ndarray:
        return assemble(parts, self.dof, self.shift, q, self.size)

    def frequencies(self, q: np.ndarray, count: int = 8) -> np.ndarray:
        """The lowest angular frequencies of waves with the wave vector q."""
        return own_frequencies(self._matrix(self.k, q), self._matrix(self.m, q), count)

    def _stretched(self, strain: np.ndarray) -> np.ndarray:
        """Movement of both ends of every part when the whole lattice gets a small average strain."""
        out = np.zeros((len(self.dof), 2 * self.per_node))
        out[:, self.per_node : self.per_node + self.d] = self.vector @ np.asarray(strain, float)
        load = np.zeros(self.size)
        np.add.at(load, self.dof, -np.einsum("nij,nj->ni", self.k, out))
        u = np.linalg.lstsq(self._matrix(self.k, np.zeros(self.d)).real, load, rcond=1e-12)[0]
        return np.asarray(out + u[self.dof])

    def energy(self, strain: np.ndarray) -> float:
        """Stored energy per volume of the cell for a small average strain."""
        u = self._stretched(strain)
        return float(0.5 * np.einsum("ni,nij,nj->", u, self.k, u) / abs(np.linalg.det(self.cell)))

    def forces(self, strain: np.ndarray) -> np.ndarray:
        """Force along each part for a small average strain. Tension is positive."""
        move = self._stretched(strain).reshape(len(self.dof), 2, self.per_node)[:, :, : self.d]
        return np.asarray(self.pull * np.einsum("ni,ni->n", move[:, 1] - move[:, 0], self.along))

    def squeezed(self, load: np.ndarray) -> tuple[np.ndarray, float]:
        """Average strain when the lattice is squeezed by 1 along `load` while its sides are free, and the stress.

        load: unit vector. The lattice cannot shear on average, as in the crushing test.
        """
        side = np.linalg.svd(np.asarray(load, float)[None])[2][1:]
        axes = [np.outer(a, a) for a in (np.asarray(load, float), *side)]
        moves = [self._stretched(a) for a in axes]
        volume = abs(np.linalg.det(self.cell))
        c = np.array([[np.einsum("ni,nij,nj->", u, self.k, v) for v in moves] for u in moves]) / volume
        wider = np.linalg.lstsq(c[1:, 1:], c[1:, 0], rcond=1e-9)[0]
        strain = -axes[0] + sum((w * a for w, a in zip(wider, axes[1:])), np.zeros_like(axes[0]))
        return strain, float(c[0, 0] - c[0, 1:] @ wider)

    def highest_stress(self, strain: np.ndarray) -> float:
        """Highest stress in the outer fibres of the struts for a small average strain."""
        u = self._stretched(strain)
        ends = np.einsum("nij,nj->ni", self.k, u).reshape(len(u), 2, self.per_node)
        pull = np.einsum("ni,ni->n", ends[:, 1, : self.d], self.along)
        turn = ends[:, :, self.d :]
        if self.d == 3:  # without the part that twists the strut
            turn = turn - np.einsum("nei,ni->ne", turn, self.along)[..., None] * self.along[:, None]
        bend = np.linalg.norm(turn, axis=2).max(1)
        return float((np.abs(pull) / self.area + bend * self.radius / self.inertia).max())

    def buckling(self, forces: np.ndarray, q: np.ndarray) -> float:
        """Factor by which the forces must grow until the lattice buckles in a wave q. Infinite if it never does.

        The slopes and forces before buckling count as small, as in the classical theory.
        """
        q = np.asarray(q, float)
        k = self._matrix(self.k, q)
        push = self._matrix(-forces[:, None, None] * self.tension, q)
        if not np.any(np.abs(q - np.rint(q)) > 1e-9):  # every cell moves alike, so the first joint is held in its place
            k, push = k[self.d :, self.d :], push[self.d :, self.d :]
        largest = eigh(push, k, eigvals_only=True, subset_by_index=(len(k) - 1, len(k) - 1))[0]
        return float(1 / largest) if largest > 0 else float("inf")


# ---- the first buckling pattern of a block, as a starting flaw -----------

NEARLY = 0.98
"""Share of the buckling stress under which the shape of the flaw grows, as in modes.py."""


@dataclass(frozen=True)
class Pattern:
    """How a block of a lattice bends shortly before it buckles.

    strain: average strain along the load at which the block buckles. Infinite if it never does.
    stress: average stress at this point.
    period: time of one free swing of the pattern, for a solid with the density 1.
    moves:  movement of points along each strut (struts, points, directions). The largest movement has the length 1.
    """

    strain: float
    stress: float
    period: float
    moves: np.ndarray

    def along(self, strut: int, share: np.ndarray) -> np.ndarray:
        """Movement of the points of one strut that lie at these shares of its length."""
        points = self.moves[strut]
        return np.asarray(CubicSpline(np.linspace(0, 1, len(points)), points)(share))


def first_pattern(
    struts: Struts,
    size_mm: np.ndarray,
    youngs: float,
    poisson: float,
    *,
    free_sides: bool = True,
    parts: int = 6,
    seed: int = 1,
) -> Pattern:
    """First buckling of a block that repeats in all directions and is squeezed along its last direction.

    struts: all struts of the block. size_mm: the lengths of its edges.

    Lattices often have several patterns that need the same stress, and a computer returns any mixture of them. The
    shape is therefore the answer to another question, as in modes.py: how does a block with a fixed small waviness
    bend under 98% of the buckling stress?
    """
    f, size = Frame(struts, np.diag(size_mm), youngs, poisson, parts=parts), np.asarray(size_mm, float)
    d, p, whole = f.d, f.per_node, f.size
    free = np.arange(d, whole)  # the first joint cannot move, but it can turn
    rows, cols = np.repeat(f.dof, 2 * p, axis=1).ravel(), np.tile(f.dof, (1, 2 * p)).ravel()

    def sparse(matrices: np.ndarray) -> csc_matrix:
        return coo_matrix((matrices.ravel(), (rows, cols)), (whole, whole)).tocsc()[free][:, free]

    def every(moves: np.ndarray) -> np.ndarray:
        out = np.zeros(whole)
        out[free] = moves
        return out

    options = {"permc_spec": "MMD_AT_PLUS_A", "diag_pivot_thresh": 0.0, "options": {"SymmetricMode": True}}
    stiff = sparse(f.k)
    solve = splu(stiff, **options).solve
    moves = []  # movement of both ends of every part for one unit of average strain along each direction
    for axis in range(d):
        even = np.zeros((len(f.dof), 2 * p))
        even[:, p + axis] = f.vector[:, axis]
        load = np.bincount(f.dof.ravel(), np.einsum("nij,nj->ni", f.k, even).ravel(), whole)
        moves.append(even + every(solve(-load[free]))[f.dof])
    c = np.array([[np.einsum("ni,nij,nj->", u, f.k, v) for v in moves] for u in moves]) / size.prod()
    wider = np.linalg.lstsq(c[:-1, :-1], c[:-1, -1], rcond=1e-9)[0] if free_sides else np.zeros(d - 1)
    stress = float(c[-1, -1] - c[-1, :-1] @ wider)
    squeezed = -moves[-1] + sum((w * u for w, u in zip(wider, moves)), np.zeros_like(moves[-1]))
    ends = squeezed.reshape(len(f.dof), 2, p)[:, :, :d]
    forces = f.pull * np.einsum("ni,ni->n", ends[:, 1] - ends[:, 0], f.along)
    push = sparse(-forces[:, None, None] * f.tension)
    inverse = LinearOperator(stiff.shape, solve, dtype=float)
    start = np.random.default_rng(1).normal(size=len(free))
    try:
        factor, vector = eigsh(push, k=1, M=stiff, Minv=inverse, which="LA", tol=1e-6, v0=start)
    except ArpackNoConvergence:
        factor = np.zeros(1)
    count = len(f.start) // parts
    if factor[0] <= 1e-9:
        return Pattern(float("inf"), float("inf"), 0.0, np.zeros((count, parts + 1, d)))
    strain, first = float(1 / factor[0]), vector[:, 0]
    heavy = coo_matrix((f.m.ravel(), (rows, cols)), (whole, whole)).tocsr()
    swinging, even = every(first), np.tile(np.eye(d, p), (whole // p, 1, 1)).transpose(0, 2, 1).reshape(whole, d)
    swinging -= even @ np.linalg.solve(even.T @ (heavy @ even), even.T @ (heavy @ swinging))  # the block stays in place
    swing = np.sqrt(float(swinging @ (heavy @ swinging)) / float(first @ (stiff @ first)))
    # a fixed smooth wave through the whole block, which is the same for every mesh
    rng, wave = np.random.default_rng(seed), np.zeros((whole // p, p))
    joints = normalise(struts)
    place = np.zeros((whole // p, d))
    place[: len(joints.nodes_fraction)] = joints.nodes_fraction
    along = (np.arange(1, parts) / parts)[None, :, None]
    vectors = joints.vectors_mm(np.diag(size)) / size
    place[len(joints.nodes_fraction) :] = (
        joints.nodes_fraction[joints.start][:, None] + along * vectors[:, None]
    ).reshape(-1, d)
    for k in np.ndindex(*(5,) * d):
        turn = 2 * np.pi * place @ (np.array(k) - 2)
        a, b = rng.normal(size=(2, d))
        wave[:, :d] += np.cos(turn)[:, None] * a + np.sin(turn)[:, None] * b
    nearly = splu((stiff - NEARLY * strain * push).tocsc(), **options)
    bent = every(nearly.solve(push @ wave.ravel()[free])).reshape(-1, p)[:, :d]
    bent -= bent.mean(0)
    bent /= max(float(np.linalg.norm(bent, axis=1).max()), 1e-300)
    chain = np.concatenate([f.start.reshape(count, parts), f.end.reshape(count, parts)[:, -1:]], 1)
    return Pattern(strain, strain * stress, float(2 * np.pi * swing), bent[chain])
