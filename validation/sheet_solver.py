"""Find how a rubber sheet with holes deforms when it is stretched and sheared at the same time.

This small program belongs to replica R4, see perforated_sheets.py. The sheet repeats in two directions and is so thick
that nothing moves out of the plane. Nothing moves fast here: for every deformation of the whole sheet, the program
looks for a shape at rest, in which no small push lets the sheet jump into another shape. The walls of a hole may pass
through each other, because the published curves stop where this begins.

The rubber follows the law of Bertoldi and Boyce with the energy

    W = a (I - 3) + b (I - 3)^2 - 2 a ln J + k/2 (J - 1)^2

per unit of volume. J is the change of volume, and I is the sum of the squares of all three stretches.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

INSIDE = np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])
"""The three points of each triangle where the stress is calculated, as shares of its corners."""
SHORTEST = 1 / 64
"""Shortest step of a path, as a share of the way between two wanted stretches."""


def _slopes(points: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Slopes of the six shape functions at the three inner points of each triangle, and the area that each point stands
    for. Corners 1 to 3 come first, then the middle of the edges 1-2, 2-3 and 3-1."""
    a, b, c = INSIDE.T
    zero = np.zeros(3)
    # with the coordinates s and t: a = 1 - s - t, b = s, c = t
    ds = np.array([1 - 4 * a, 4 * b - 1, zero, 4 * (a - b), 4 * c, -4 * c]).T
    dt = np.array([1 - 4 * a, zero, 4 * c - 1, -4 * b, 4 * b, 4 * (a - c)]).T
    along = np.stack([ds, dt], 2)  # (point, shape function, direction)
    x = points[triangles]  # (triangle, shape function, axis)
    turn = np.einsum("pnd,tnx->tpxd", along, x)
    size = np.linalg.det(turn)
    if (size.sum(1) <= 0).any():
        raise ValueError("A triangle is turned inside out.")
    size = np.abs(size)  # a single point of a strongly curved triangle may be turned, as in one published sheet
    return np.einsum("pnd,tpdx->tpnx", along, np.linalg.inv(turn)), size / 6


@dataclass
class Shape:
    """A shape at rest. move: extra movement of each node besides the even stretching."""

    stretch: np.ndarray
    move: np.ndarray
    energy: float
    stress: np.ndarray
    stable: bool
    jumped: bool = False


class Sheet:
    """One block that repeats. pairs: rows of two nodes that are copies of each other."""

    tell = False
    """Print every step of the search, to find errors."""

    def __init__(self, points: np.ndarray, triangles: np.ndarray, pairs: np.ndarray, area: float,
                 law: tuple[float, float, float] = (0.55, 0.3, 55.0)) -> None:  # fmt: skip
        self.points, self.triangles, self.pairs, self.area, self.law = points, triangles, pairs, area, law
        self.slopes, self.weight = _slopes(points, triangles)
        links = sp.coo_matrix((np.ones(len(pairs)), tuple(np.asarray(pairs).T)), (len(points),) * 2)
        self.free, group = sp.csgraph.connected_components(links, directed=False)
        self.group = group  # nodes that are copies of each other move together
        used = np.unique(group[triangles])
        if len(used) != self.free:
            raise ValueError("Some nodes belong to no triangle.")
        dof = 2 * group[triangles][:, :, None] + np.arange(2)
        self.dof = dof.reshape(len(triangles), 12)
        self.rows, self.columns = np.repeat(self.dof, 12, 1).ravel(), np.tile(self.dof, 12).ravel()
        self.length = float(np.ptp(points, 0).max())

    def _law(self, f: np.ndarray, slopes_too: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Energy, stress (first Piola-Kirchhoff) and its slope at every inner point."""
        a, b, k = self.law
        j = np.linalg.det(f)
        if (j <= 0).any():
            raise FloatingPointError("The sheet was turned inside out somewhere.")
        i = (f**2).sum((-1, -2)) + 1 - 3
        back = np.linalg.inv(f).swapaxes(-1, -2)
        energy = a * i + b * i**2 - 2 * a * np.log(j) + 0.5 * k * (j - 1) ** 2
        first, second = 2 * (a + 2 * b * i), k * (j - 1) * j - 2 * a
        stress = first[..., None, None] * f + second[..., None, None] * back
        if not slopes_too:
            return energy, stress, None
        one = np.eye(2)
        slope = first[..., None, None, None, None] * np.einsum("ik,jl->ijkl", one, one)
        slope = slope + 8 * b * np.einsum("...ij,...kl->...ijkl", f, f)
        slope += np.einsum("...,...ij,...kl->...ijkl", k * (2 * j - 1) * j, back, back)
        slope -= np.einsum("...,...il,...kj->...ijkl", second, back, back)
        return energy, stress, slope

    def look(self, stretch: np.ndarray, move: np.ndarray, matrix: bool = True):
        """Energy, average stress, forces on the free nodes and the stiffness matrix. All per unit area of the sheet."""
        f = stretch + np.einsum("tpnx,tni->tpix", self.slopes, move[self.group][self.triangles])
        energy, stress, slope = self._law(f, matrix)
        w = self.weight / self.area
        mean = np.einsum("tp,tpij->ij", w, stress)
        push = np.bincount(
            self.dof.ravel(), np.einsum("tp,tpnx,tpix->tni", w, self.slopes, stress).ravel(), 2 * self.free
        )
        if not matrix:
            return float((w * energy).sum()), mean, push, None
        half = np.einsum("tpnj,tpijkl->tpnikl", self.slopes, slope)
        parts = np.einsum("tp,tpnikl,tpml->tnimk", w, half, self.slopes).reshape(-1)
        k = sp.coo_matrix((parts, (self.rows, self.columns)), (2 * self.free,) * 2).tocsc()
        return float((w * energy).sum()), mean, push, k

    def _solver(self, k: sp.csc_matrix) -> tuple[spl.SuperLU, int]:
        """The factors of the matrix without its first node, and how many directions make the sheet unstable."""
        lu = spl.splu(k[2:, 2:], permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
        if (lu.perm_r != lu.perm_c).any():
            raise ArithmeticError("The rows were exchanged, so the signs cannot be counted.")
        return lu, int((lu.U.diagonal() < 0).sum())

    def _downhill(self, k: sp.csc_matrix, push: np.ndarray) -> tuple[np.ndarray, int]:
        """The step to the bottom of the energy valley. In a direction in which the energy bends downwards, the usual
        step would lead uphill, so it is turned around there. If there are many such directions, the matrix is made
        stiffer instead, until none is left."""
        lu, down = self._solver(k)
        extra, count = 0.0, down if down > 4 else 0
        while count:
            extra = max(2.5 * extra, 1e-5 * float(np.abs(k.diagonal()).mean()))
            lu, count = self._solver(k + extra * sp.eye(2 * self.free, format="csc"))
        step = lu.solve(-push[2:])
        if 0 < down <= 4:
            begin, solve = np.random.default_rng(1).normal(size=lu.shape[0]), spl.LinearOperator(lu.shape, lu.solve)
            inverse, ways = spl.eigsh(solve, down, which="SA", v0=begin, tol=1e-8)
            step += 2 * ways @ (inverse * (ways.T @ push[2:]))
        return np.concatenate([[0, 0], step]).reshape(-1, 2), down

    def rest(self, stretch: np.ndarray, move: np.ndarray, *, limit: int = 150, exact: float = 1e-9,
             summit: float = 0.0) -> Shape:  # fmt: skip
        """Go downhill in energy from the given shape until no force is left. stretch: 2 x 2 table F.

        A sheet can also be balanced on the top of a hill. Such a shape counts as found when the largest force is below
        `summit`, because the search would roll down from there by itself, to a side that depends on tiny errors.
        """
        move, size = move.copy(), 2 * self.law[0]
        for _ in range(limit):
            energy, stress, push, k = self.look(stretch, move)
            step, down = self._downhill(k, push)
            if self.tell:
                print(f"      energy {energy:.8f}, force {np.abs(push).max() / size:.1e}, {down} ways down", flush=True)
            if np.abs(push).max() < (max(exact, summit) if down else exact) * size:
                return Shape(stretch, move, energy, stress, down == 0)
            step *= min(1.0, 0.03 * self.length / np.abs(step).max())
            slope, share = float((step.ravel() * push).sum()), 1.0
            # close to the rest, the gain of energy drowns in the rounding of the energy: then take the whole step
            while slope < -1e-13 * abs(energy) - 1e-15:
                try:
                    if self.look(stretch, move + share * step, matrix=False)[0] <= energy + 1e-4 * share * slope:
                        break
                except FloatingPointError:
                    pass  # turned inside out: a shorter step
                share /= 2
                if share < 1e-6:
                    raise ArithmeticError("No smaller energy was found.")
            move = move + share * step
        raise ArithmeticError("The sheet did not come to rest.")

    def weakest(self, shape: Shape) -> np.ndarray:
        """The movement for which the sheet resists least, with a largest value of 1."""
        lu, _ = self._solver(self.look(shape.stretch, shape.move)[3])
        begin = np.random.default_rng(1).normal(size=lu.shape[0])
        way = spl.eigsh(spl.LinearOperator(lu.shape, lu.solve), 1, which="SA", v0=begin)[1][:, 0]
        way = np.concatenate([[0, 0], way]).reshape(-1, 2)
        return way / np.abs(way).max()

    def ahead(self, shape: Shape, stretch: np.ndarray, tiny: float = 1e-4) -> np.ndarray | None:
        """A good first guess for the movements after a further stretch: a straight line from the known shape. There is
        none if the sheet would move far, because then a straight line is a bad guess."""
        change = stretch - shape.stretch
        push = self.look(shape.stretch + tiny * change, shape.move, matrix=False)[2] / tiny
        lu, _ = self._solver(self.look(shape.stretch, shape.move)[3])
        step = np.concatenate([[0, 0], lu.solve(-push[2:])]).reshape(-1, 2)
        return shape.move + step if np.abs(step).max() < 0.05 * self.length else None

    def follow(self, stretches: np.ndarray, *, longest: float = 0.05, side: int = 1) -> list[Shape]:
        """The shapes at rest along a path that begins with the undeformed sheet.

        stretches: tables F, one after the other. Between two of them, the path is straight, and steps longer than
        `longest` are divided. If a shape becomes unstable, the sheet is pushed a little in its weakest direction, to
        one side or to the other (side 1 or -1), and finds a new shape.
        """
        zero = np.zeros((self.free, 2))
        shape, out = Shape(np.eye(2), zero, 0.0, np.zeros((2, 2)), True), []
        for wanted in stretches:
            begin, jumped, done = shape.stretch, False, 0.0
            usual = part = 1 / max(1, int(np.ceil(np.abs(wanted - begin).max() / longest)))
            while done < 1 - 1e-9:
                now = begin + (wanted - begin) * min(done + part, 1.0)
                guess = self.ahead(shape, now)
                if guess is None and part > SHORTEST:
                    part /= 2
                    continue
                new = self.rest(now, shape.move if guess is None else guess, summit=1e-6)
                if not new.stable:
                    pushed = new.move + side * 1e-3 * self.length * self.weakest(new)
                    new, jumped = self.rest(now, pushed), True
                done, part, shape = min(done + part, 1.0), min(2 * part, usual), new
            out.append(Shape(shape.stretch, shape.move, shape.energy, shape.stress, shape.stable, jumped))
        return out
