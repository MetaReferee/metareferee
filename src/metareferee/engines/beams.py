"""Average stiffness of a strut lattice, with every strut treated as one straight beam.

Idea. Take one repeating cell. Prescribe a small average strain, let the joints move and turn until all
forces are in balance, and read off the average stress. Doing this for every kind of strain gives the
full stiffness matrix.

Each strut is described by the few numbers that cost energy: its change in length, its twist, and the
bending at its two ends relative to the straight line between them. This differs on purpose from the
12 x 12 beam matrices in the reference checks, so that both can test each other.

Material that several struts share at a joint is not corrected for. Real joints are stiffer, so beams are
a lower estimate for thick struts.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix, diags
from scipy.sparse.linalg import splu

from metareferee import __version__
from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Struts
from metareferee.core.result import RawResult
from metareferee.engines.interface import Budget, CaseResult, Support
from metareferee.geometry.struts import normalise, strut_pieces

PAIRS = {2: ((0, 0), (1, 1), (0, 1)), 3: ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))}
"""Order of the strain components. The mixed ones are counted as the full change of angle."""


def unit_strains(d: int) -> np.ndarray:
    """One symmetric matrix per strain component."""
    out = np.zeros((len(PAIRS[d]), d, d))
    for k, (i, j) in enumerate(PAIRS[d]):
        out[k, i, j] += 0.5
        out[k, j, i] += 0.5
    return out


def _directions(v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Length of each strut, its direction, and two directions at right angles to it."""
    length = np.linalg.norm(v, axis=1)
    e1 = v / length[:, None]
    helper = np.where((np.abs(e1[:, 2]) < 0.9)[:, None], [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
    e2 = np.cross(helper, e1)
    e2 /= np.linalg.norm(e2, axis=1)[:, None]
    return length, e1, e2, np.cross(e1, e2)


def lattice_stiffness(
    struts: Struts,
    cell_mm: np.ndarray,
    youngs: float = 1.0,
    poisson: float = 0.3,
    *,
    beams: str = "shear-flexible",
    pinned: bool = False,
    plane: str = "strain",
) -> np.ndarray:
    """Average stiffness matrix: 6 x 6 in 3D, or 3 x 3 in 2D.

    beams:  "slender" ignores the extra bending of short struts through shear, "shear-flexible" includes it.
    pinned: joints that turn freely, so that struts only stretch. Used for textbook checks.
    plane:  for 2D walls, "strain" (a long block) or "stress" (a thin sheet).
    """
    s = normalise(struts)
    d, n, m = s.dim, len(s.nodes_fraction), len(s.start)
    v, r = s.vectors_mm(cell_mm), s.radius_mm
    shear = youngs / (2 * (1 + poisson))
    if d == 3:
        length, e1, e2, e3 = _directions(v)
        area, inertia = np.pi * r**2, np.pi * r**4 / 4
        kappa = 6 * (1 + poisson) / (7 + 6 * poisson)  # shape factor of a round bar (Cowper)
        modulus, turns = youngs, 3
    else:
        length = np.linalg.norm(v, axis=1)
        e1 = v / length[:, None]
        e2 = np.stack([-e1[:, 1], e1[:, 0]], 1)
        area, inertia, kappa, turns = 2 * r, (2 * r) ** 3 / 12, 5 / 6, 1
        modulus = youngs / (1 - poisson**2) if plane == "strain" else youngs
    phi = np.zeros(m) if beams == "slender" else 12 * modulus * inertia / (shear * kappa * area * length**2)
    size = d + turns  # unknowns per joint: movement and turning
    strains = unit_strains(d)
    drift = np.einsum("kij,mj->mki", strains, v)  # movement of the far end from the average strain

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    vals: list[np.ndarray] = []
    forced: list[np.ndarray] = []  # deformation from the average strain alone
    count = 0

    def add(move: np.ndarray | None, turn_start: np.ndarray | None, turn_end: np.ndarray | None) -> None:
        """One deformation measure per strut: move . (far end - near end) + turn . rotation of each end."""
        nonlocal count
        row = np.arange(m) + count * m
        if move is not None:
            for node, sign in ((s.start, -1.0), (s.end, 1.0)):
                for c in range(d):
                    rows.append(row)
                    cols.append(size * node + c)
                    vals.append(sign * move[:, c])
            forced.append(np.einsum("mki,mi->mk", drift, move))
        else:
            forced.append(np.zeros((m, len(strains))))
        for node, turn in ((s.start, turn_start), (s.end, turn_end)):
            if turn is not None:
                for c in range(turns):
                    rows.append(row)
                    cols.append(size * node + d + c)
                    vals.append(turn[:, c])
        count += 1

    add(e1, None, None)  # change in length
    blocks = [modulus * area / length]
    pairs: list[tuple[int, int, np.ndarray]] = []
    if not pinned:
        if d == 3:
            add(None, -e1, e1)  # twist
            blocks.append(shear * 2 * inertia / length)
            planes: tuple[tuple[np.ndarray, np.ndarray], ...] = (
                (e2, e3),
                (e3, -e2),
            )  # direction of the deflection and axis of the bending
        else:
            planes = ((e2, np.ones((m, 1))),)
        for deflection, axis in planes:
            chord = -deflection / length[:, None]  # turning of the straight line between the ends
            first = count
            add(chord, axis, None)
            add(chord, None, axis)
            k = modulus * inertia / (length * (1 + phi))
            blocks += [k * (4 + phi)] * 2
            pairs.append((first, first + 1, k * (2 - phi)))
    b = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (count * m, size * n)).tocsr()
    stiff = diags(np.concatenate(blocks)).tocsr()
    for i, j, k in pairs:
        a, c = np.arange(m) + i * m, np.arange(m) + j * m
        stiff = stiff + coo_matrix((np.r_[k, k], (np.r_[a, c], np.r_[c, a])), stiff.shape).tocsr()
    q0 = np.concatenate(forced)
    matrix = (b.T @ stiff @ b).tocsc()
    load = b.T @ (stiff @ q0)
    moved = _solve(matrix, load, s, size, d, pinned)
    q = q0 - b @ moved
    return np.asarray(q0.T @ (stiff @ q)) / abs(np.linalg.det(cell_mm))


def _solve(matrix: csc_matrix, load: np.ndarray, s: Struts, size: int, d: int, pinned: bool) -> np.ndarray:
    """Solve for the joints. Each separate piece can slide freely, so one joint of each piece is held."""
    if pinned:
        return np.linalg.pinv(matrix.toarray(), rcond=1e-12, hermitian=True) @ load
    label = strut_pieces(s).label
    held = np.concatenate([size * int(np.argmax(label == k)) + np.arange(d) for k in range(label.max() + 1)])
    free = np.setdiff1d(np.arange(matrix.shape[0]), held)
    out = np.zeros_like(load)
    # the matrix is symmetric and positive, so no exchange of rows is needed, which is three to four times faster
    part = matrix[free][:, free].tocsc()
    solver = splu(part, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
    out[free] = solver.solve(np.asarray(load[free]))
    return out


class BeamStiffness:
    """Track L, method 1: struts as beams."""

    name = "beam-stiffness"
    version = __version__

    def supports(self, design: Design, recipe: Recipe) -> Support:
        if recipe.test != "stiffness":
            return Support(False, "This engine only calculates stiffness for small deformation.")
        if not isinstance(design.shape, Struts):
            return Support(False, "This engine needs a design made of struts.")
        if not all(design.periodic):
            return Support(False, "This engine needs a cell that repeats in every direction.")
        return Support(True)

    def run(
        self, design: Design, recipe: Recipe, material: Material, budget: Budget | None = None, **options: Any
    ) -> RawResult:
        from metareferee.core.fingerprint import exact_fingerprint

        began = time.perf_counter()
        result = RawResult(
            exact_fingerprint(design),
            recipe.fingerprint,
            self.name,
            self.version,
            "unsupported",
            material=material.name,
        )
        support = self.supports(design, recipe)
        if not support.ok:
            result.reason = support.reason
            return result
        assert isinstance(design.shape, Struts)
        youngs, poisson = material.small_strain
        settings = {"beams": recipe.settings.get("struts", {}).get("beams", "shear-flexible")} | options
        result.settings = settings
        c = lattice_stiffness(design.shape, design.cell_mm, youngs, poisson, **settings)
        s = normalise(design.shape)
        slender = np.linalg.norm(s.vectors_mm(design.cell_mm), axis=1) / (2 * s.radius_mm)
        limit = recipe.settings.get("struts", {}).get("slender_if_longer_than", 5)
        result.health = {
            "asymmetry": float(np.abs(c - c.T).max() / np.abs(c).max()),
            "smallest_length_over_diameter": float(slender.min()),
            "share_of_thick_struts": float((slender < limit).mean()),
        }
        result.outcome, result.stiffness_MPa = "completed", 0.5 * (c + c.T)
        result.steps, result.seconds = 1, time.perf_counter() - began
        return result

    def self_test(self) -> list[CaseResult]:
        """Reference cases of Appendix A1 that a beam model can answer."""
        from metareferee.geometry.library import unit_struts

        out: list[CaseResult] = []

        def case(name: str, c: np.ndarray, expected: tuple[float, float, float], limit: float) -> None:
            for label, value, right in zip(("C11", "C12", "C44"), (c[0, 0], c[0, 1], c[3, 3]), expected):
                out.append(CaseResult(f"{name}: {label}", float(value), right, limit))

        case(
            "simple cubic, slender",
            lattice_stiffness(*unit_struts("simple-cubic", 0.05), beams="slender"),
            (0.007853982, 0.0, 0.00002945243),
            1e-6,
        )
        case(
            "octet, slender",
            lattice_stiffness(*unit_struts("octet", 0.05), beams="slender"),
            (0.02254763, 0.01094060, 0.01127382),
            1e-6,
        )
        case(
            "octet, shear-flexible",
            lattice_stiffness(*unit_struts("octet", 0.05)),
            (0.02253359, 0.01094762, 0.01126679),
            1e-6,
        )
        struts, cell = unit_struts("honeycomb", 0.05)
        compliance = np.linalg.inv(lattice_stiffness(struts, cell * 3**0.5, beams="slender", plane="stress"))
        out.append(CaseResult("honeycomb: stiffness along 1", float(1 / compliance[0, 0]), 0.002242137, 1e-6))
        out.append(CaseResult("honeycomb: stiffness along 2", float(1 / compliance[1, 1]), 0.002242137, 1e-6))
        out.append(
            CaseResult("honeycomb: Poisson's ratio", float(-compliance[0, 1] / compliance[0, 0]), 0.961165, 1e-6)
        )
        return out
