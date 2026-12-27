# SPDX-License-Identifier: GPL-3.0-or-later
"""Engine A: crush a flat, repeating cell with fedoo, which finds the balance of forces step by step.

fedoo is a separate program by other authors (https://github.com/3MAH/fedoo, GPL-3.0). This file adds four things that
its version 1.3.0 does not offer: plastic flow that is governed by the true stress, contact between a cell and its own
copies, a mesh whose elements may reach into the neighbouring cell, and a barrier against elements that turn inside out.
It also defines the rubber law of the project.
It needs only NumPy, SciPy and fedoo.
"""

from __future__ import annotations

import contextlib
import io
import time
import warnings
from typing import Any

import fedoo as fd
import numpy as np
from fedoo.constraint.ipc_contact import IPCSelfContact, _import_ipctk
from fedoo.core.base import AssemblyBase, InvalidKinematicStateError
from fedoo.core.mechanical3d import MechanicalUMAT
from fedoo.util.voigt_tensors import StrainTensorList, StressTensorList
from scipy import sparse

try:
    from .copies import outline_points
except ImportError:  # the worker runs this file outside of the package
    from copies import outline_points  # type: ignore[no-redef]

warnings.filterwarnings("ignore")
GUARD_BEGINS = 0.2
"""The barrier against elements that turn inside out acts on corners that are smaller than this share of the start."""


class TrueStressPlasticity(fd.constitutivelaw.ElastoPlasticity):
    """Permanent bending, with all material data valid for the true (Cauchy) stress, as Abaqus defines it.

    fedoo applies the stiffness and the yield limit to the Kirchhoff stress, which is the true stress times the change
    of volume J. A plastic block that is squeezed with free sides then becomes 1% to 2% too strong. Here, everything
    is calculated with the true stress, and the result is multiplied by J before fedoo receives it.
    The hardening curve is a table with straight lines between its points, so each step is solved exactly.
    """

    def __init__(self, youngs: float, poisson: float, stress: np.ndarray, plastic: np.ndarray) -> None:
        super().__init__(youngs, poisson, stress[0])
        self.table_stress, self.table_plastic = stress, plastic
        self.slope = np.append(np.diff(stress) / np.diff(plastic), 0.0)
        self.set_hardening_function(  # fedoo asks for these functions, but only the table is used below
            "user",
            hardening_function=lambda p: np.interp(p, plastic, stress) - stress[0],
            hardening_function_derivative=lambda p: np.zeros_like(p),
        )

    def _integrate(self, total_strain: Any, plasticity_old: Any, plastic_strain_old: Any) -> tuple:
        strain, before = self._as_point_array(total_strain), self._as_point_array(plastic_strain_old)
        p0 = np.asarray(plasticity_old, float).reshape(-1)
        elastic, g = np.asarray(self.get_elastic_matrix(), float), self.shear_modulus
        trial = elastic @ (strain - before)
        mean = trial[:3].mean(0)
        shape = trial.copy()
        shape[:3] -= mean
        q = np.sqrt(1.5 * ((shape[:3] ** 2).sum(0) + 2 * (shape[3:] ** 2).sum(0)))
        # growth of the plastic strain if each straight piece of the table were valid: the first piece that contains
        # its own answer is the right one, because the balance falls steadily
        base = self.table_stress[:, None] + self.slope[:, None] * (p0 - self.table_plastic[:, None])
        grow = (q - base) / (3 * g + self.slope[:, None])
        ends = np.append(self.table_plastic[1:], np.inf)[:, None]
        piece = np.argmax(p0 + grow <= ends, axis=0)
        dp = np.maximum(grow[piece, np.arange(len(p0))], 0.0)
        safe = np.where(q > 0, q, 1.0)
        stress = shape * (1 - 3 * g * dp / safe)
        stress[:3] += mean
        flow = 1.5 * shape / safe  # direction of plastic flow; shear counts as the full change of angle in strains
        after = before + dp * np.concatenate([flow[:3], 2 * flow[3:]])
        # how the stress answers a small further strain within this step
        tangent = np.repeat(elastic[:, :, None], len(p0), axis=2)
        y = dp > 0
        if y.any():
            share = np.diag([1.0, 1, 1, 0.5, 0.5, 0.5])
            share[:3, :3] -= 1 / 3
            unit = shape[:, y] * np.sqrt(1.5) / q[y]
            tangent[:, :, y] -= 6 * g**2 * dp[y] / q[y] * share[:, :, None]
            bend = dp[y] / q[y] - 1 / (3 * g + self.slope[piece[y]])
            tangent[:, :, y] += 6 * g**2 * bend * np.einsum("ip,jp->ijp", unit, unit)
        volume = np.exp(strain[:3].sum(0))
        tangent[:, :3] += stress[:, None]
        return StressTensorList(volume * stress), StrainTensorList(after), p0 + dp, volume * tangent


def rubber(c1: float, c2: float, bulk: float) -> Any:
    """A rubber whose stress follows from the stored energy c1 (I - 3) + c2 (I - 3)^2 - 2 c1 ln J + bulk/2 (J - 1)^2.

    I is the sum of the squared stretches in all three directions, and J is the change of volume. fedoo gives the
    deformation gradient of each point, already with the averaged change of volume.
    """
    pairs = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))  # the order in which fedoo lists the six stresses
    unit = np.eye(3)

    def respond(strain: Any, dstrain: Any, f0: Any, f1: Any, stress: Any, turn: Any, props: Any, state: Any,
                time: float, dtime: float, work: Any, temperature: Any, **_: Any) -> tuple:  # fmt: skip
        f = np.asarray(f1, float)
        b, volume = np.einsum("ikp,jkp->ijp", f, f), np.linalg.det(f.transpose(2, 0, 1))
        if volume.min() <= 0:
            raise InvalidKinematicStateError("The rubber has turned inside out.")
        slope = c1 + 2 * c2 * (np.trace(b) - 3)
        push = -2 * c1 + bulk * volume * (volume - 1)
        times_volume = np.stack([2 * slope * b[i, j] + push * unit[i, j] for i, j in pairs])
        # how this stress, as seen by an observer who turns with the material, answers a small further strain
        tangent = np.empty((6, 6, len(volume)), order="F")
        for m, (i, j) in enumerate(pairs):
            for n, (k, l) in enumerate(pairs):
                turning = unit[i, k] * b[j, l] + unit[i, l] * b[j, k] + unit[j, k] * b[i, l] + unit[j, l] * b[i, k]
                swelling = bulk * volume * (2 * volume - 1) * unit[i, j] * unit[k, l]
                tangent[m, n] = 8 * c2 * b[i, j] * b[k, l] + swelling + slope * turning
        return np.asfortranarray(times_volume / volume), state, work, tangent

    law = MechanicalUMAT(respond, is_isotropic=True, use_elastic_tangent=False, name="Rubber")
    law.required_corate = "jaumann"
    return law


def solid_form(law: Any) -> Any:
    """Balance of forces in a solid that deforms strongly.

    The stress turns with the material by the rule of Jaumann, as in the engine of the main package. The preset rule
    of fedoo ("log_r") adds up elastic and plastic parts of the logarithmic strain. In a strong shear band, its shear
    stress falls although the material does not become weaker, and a false stress sideways appears.
    """
    form = fd.weakform.StressEquilibrium(law, nlgeom="UL", incompressibility="fbar")
    form.corate = "jaumann"
    return form


class LocalDamping(fd.weakform.ArtificialDamping):
    """Weak resistance against fast movement, measured from the average movement of the cell.

    Walls that snap to a new shape have no balance on the way, and this resistance carries them over. fedoo resists
    every movement, which would also make an evenly squeezed block a little too strong. Here, a block that deforms
    evenly feels nothing.
    """

    def __init__(self, strength: float, points: np.ndarray, size: np.ndarray, right: int, up: int) -> None:
        super().__init__(c_stab=strength, energy_fraction=False)
        self._share, self._right, self._up = points / size, right, up

    dim = 2

    def local(self, move: np.ndarray) -> np.ndarray:
        """Movement of all nodes (one row per direction) without the even part, which the control nodes hold."""
        even = np.stack([self._share[:, 0] * move[0, self._right], self._share[:, 1] * move[1, self._up]])
        return np.asarray(move[:2] - even)

    def get_weak_equation(self, assembly: Any, pb: Any) -> Any:
        if pb.dtime == 0:
            return 0
        step = pb._dU
        names = [self.space.variable(v) for v in self.damped_variables]
        tangent = sum(v.virtual * v * (self._c_stab / pb.dtime) for v in names if v != 0)
        if np.array_equal(step, 0):
            return tangent
        n, d, step = len(self._share), self.dim, np.array(step, float)
        step[: d * n] = self.local(step[: d * n].reshape(d, n)).ravel()
        return tangent + assembly.operator_apply(tangent, step)


class CellContact(IPCSelfContact):
    """Contact of a cell with itself and with its neighbouring copies.

    Every point of the outline is a node plus a whole number of cells, see copies.py. Two control nodes hold the
    movement from one cell to the next, so a copy moves like its original plus the movement of the control nodes.
    """

    dim = 2

    def __init__(self, mesh: fd.Mesh, job: dict, edges: np.ndarray, edge_shift: np.ndarray, **options: Any) -> None:
        super().__init__(mesh, **options)
        self._job, self._edge_nodes, self._edge_shift = job, edges, edge_shift

    def _outline(self) -> tuple[np.ndarray, np.ndarray, Any]:
        """Node and cell of every point, and the surface that they form."""
        copies, plates = bool(self._job["copies"]), bool(self._job.get("plates", False))
        node, cell, edges = outline_points(self._edge_nodes, self._edge_shift, copies, plates)
        rest = np.asfortranarray(self.mesh.nodes[node] + cell * self._job["size"])
        return node, cell, _import_ipctk().CollisionMesh(rest, edges, np.empty((0, 3), int))

    def _carriers(self, d: int, cell: np.ndarray) -> list[tuple[int, np.ndarray]]:
        """Control nodes that move a copy along direction d, and how often they count for each point."""
        n = self.mesh.n_nodes
        return [(n - 2, cell[:, 0]), (n - 1, cell[:, 1])]

    def initialize(self, pb: Any) -> None:
        ipctk = _import_ipctk()
        job, self._pb, self._n_global_dof = self._job, pb, pb.n_global_dof
        node, cell, self._collision_mesh = self._outline()
        self._surface_node_indices = node
        self._rest_positions = np.asfortranarray(self.mesh.nodes[node] + cell * job["size"])
        n, points = self.mesh.n_nodes, len(node)
        ranks = np.array(self.space.get_rank_vector("Disp"))
        rows, cols, data = [], [], []
        for d in range(self.dim):
            column = self.dim * np.arange(points) + d
            for which, factor in ((node, np.ones(points)), *self._carriers(d, cell)):
                rows.append(ranks[d] * n + np.broadcast_to(which, points))
                cols.append(column)
                data.append(factor)
        shape = (self.space.nvar * n + self._n_global_dof, self.dim * points)
        self._scatter_matrix = sparse.csc_matrix(
            (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=shape
        )
        self._broad_phase = self._create_broad_phase()
        self._bbox_diag = float(np.linalg.norm(job["size"]))
        self._actual_dhat = self._dhat
        self._barrier_potential = ipctk.BarrierPotential(self._actual_dhat, 1.0)
        if self.friction_coefficient > 0:
            self._friction_potential = ipctk.FrictionPotential(self._eps_v)
        vertices = self._get_current_vertices(pb)
        self._collisions = self._build_collisions(vertices)
        self._initialize_kappa(vertices)
        if self.friction_coefficient > 0:
            self._friction_collisions = ipctk.TangentialCollisions()
            self._build_friction_collisions(vertices)
        self._prev_min_distance = self._minimum_distance(vertices)
        self._compute_ipc_contributions(vertices)
        self.sv.update(
            kappa=self._kappa,
            max_kappa=self._max_kappa,
            prev_min_distance=self._prev_min_distance,
            max_kappa_set=self._max_kappa_set,
        )
        self.sv_start = dict(self.sv)
        pb.add_line_search(self._ccd_line_search, name="ccd")

    def _moved(self, full: np.ndarray) -> np.ndarray:
        """Movement of all points for a vector with the movement of all nodes."""
        return np.asarray(self._scatter_matrix.T @ full[: self._scatter_matrix.shape[0]]).reshape(-1, self.dim)

    def _get_current_vertices(self, pb: Any) -> np.ndarray:
        disp = pb.get_disp()
        if np.isscalar(disp):
            return self._rest_positions.copy()
        full = np.zeros(self._scatter_matrix.shape[0])
        full[: self.dim * self.mesh.n_nodes] = np.asarray(disp)[: self.dim].reshape(-1)
        return np.asfortranarray(self._rest_positions + self._moved(full))

    def _ccd_line_search(self, pb: Any, step: np.ndarray) -> float:
        """Largest share of a step that lets no surface pass through another one."""
        ipctk, now = _import_ipctk(), self._get_current_vertices(pb)
        then = np.asfortranarray(now + self._moved(np.asarray(step)))
        share = 0.0
        for least in (0.1 * self._actual_dhat, 0.0) if self._n_collisions_at_start == 0 else (0.0,):
            share = ipctk.compute_collision_free_stepsize(
                self._collision_mesh, now, then, min_distance=least, broad_phase=self._broad_phase
            )
            if share > 0:
                break
        return share if share >= 1 else 0.9 * share


class CornerGuard(AssemblyBase):
    """A barrier that keeps the corners of the elements from turning inside out.

    fedoo averages the change of volume over each element, because a plastic solid would become too stiff otherwise.
    In places of strong squeezing, one corner of an element can then shrink to nothing while the others grow, and the
    calculation stops there. The barrier acts only on corners that have lost most of their area. Its energy for each
    corner is w (r - 1 - ln r), where r is the area of the corner divided by the area at which the barrier begins.
    """

    def __init__(self, mesh: fd.Mesh, corner: np.ndarray, points: np.ndarray, stiffness: float, begin: float) -> None:
        AssemblyBase.__init__(self, "Corner guard", fd.ModelingSpace.get_active())
        self.mesh, self._points = mesh, points
        # each corner with the next and the previous one of its element
        self._three = np.concatenate([corner[:, [k, (k + 1) % 4, (k + 3) % 4]] for k in range(4)])
        area = self._areas(points)
        self._begin, self._weight = begin * area, stiffness * area / 4
        self.energy = 0.0
        # the area is a product of coordinates, so its second derivative is a fixed table
        table = np.zeros((6, 6))
        for sign, a, b in ((1, 2, 5), (-1, 2, 1), (-1, 0, 5), (-1, 3, 4), (1, 3, 0), (1, 1, 4)):
            table[a, b] = table[b, a] = sign
        self._bend = table

    def _areas(self, x: np.ndarray) -> np.ndarray:
        """Area of the parallelogram at each corner."""
        a, b = x[self._three[:, 1]] - x[self._three[:, 0]], x[self._three[:, 2]] - x[self._three[:, 0]]
        return np.asarray(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])

    def initialize(self, pb: Any) -> None:
        n, ranks = self.mesh.n_nodes, np.array(self.space.get_rank_vector("Disp"))[:2]
        self._size = self.space.nvar * n + pb.n_global_dof
        self._dof = (self._three[:, :, None] + ranks * n).reshape(-1, 6)
        pb.add_line_search(self._longest_step, name="corners")
        self._assemble(self._points)

    def _now(self, pb: Any) -> np.ndarray:
        move = pb.get_disp()
        return self._points if np.isscalar(move) else self._points + np.asarray(move)[:2].T

    def _assemble(self, x: np.ndarray) -> None:
        r = self._areas(x) / self._begin
        near = np.flatnonzero(r < 1)
        if len(near) and r[near].min() <= 0:
            raise InvalidKinematicStateError("The corner of an element has turned inside out.")
        t, r, w, begin = self._three[near], r[near], self._weight[near], self._begin[near]
        a, b = x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]
        slope = np.stack([a[:, 1] - b[:, 1], b[:, 0] - a[:, 0], b[:, 1], -b[:, 0], -a[:, 1], a[:, 0]], 1)
        pull = w * (1 - 1 / r) / begin
        self.energy = float((w * (r - 1 - np.log(r))).sum())
        dof = self._dof[near]
        self.global_vector = -np.bincount(dof.ravel(), (pull[:, None] * slope).ravel(), self._size)
        full = (w / (r * begin) ** 2)[:, None, None] * slope[:, :, None] * slope[:, None, :]
        value, shape = np.linalg.eigh(full + pull[:, None, None] * self._bend)
        full = np.einsum("nik,nk,njk->nij", shape, np.maximum(value, 0), shape)  # never push along a falling slope
        rows, cols = np.repeat(dof, 6, axis=1), np.tile(dof, (1, 6))
        self.global_matrix = sparse.csc_matrix((full.ravel(), (rows.ravel(), cols.ravel())), (self._size, self._size))

    def set_start(self, pb: Any) -> None:
        self._assemble(self._now(pb))

    def to_start(self, pb: Any) -> None:
        self._assemble(self._now(pb))

    def update(self, pb: Any, compute: str = "all") -> None:
        self._assemble(self._now(pb))

    def _longest_step(self, pb: Any, step: np.ndarray) -> float:
        """Largest share of a step that leaves every corner at least a tenth of its present or of its limiting area."""
        x, move = self._now(pb), np.asarray(step)[self._dof].reshape(-1, 3, 2)
        a, b = x[self._three[:, 1]] - x[self._three[:, 0]], x[self._three[:, 2]] - x[self._three[:, 0]]
        c, d = move[:, 1] - move[:, 0], move[:, 2] - move[:, 0]
        cross = lambda p, q: p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]  # noqa: E731
        now, first, second = cross(a, b), cross(a, d) + cross(c, b), cross(c, d)  # area = now + first t + second t^2
        rest = now - 0.1 * np.minimum(now, self._begin)
        root = first**2 - 4 * second * rest
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(root >= 0, 2 * rest / (-first + np.sqrt(np.maximum(root, 0))), np.inf)
        t = t[(t > 0) & np.isfinite(t)]
        share = float(t.min()) if len(t) else np.inf
        return 1.0 if share >= 1 else 0.9 * share


class _Dense(Exception):
    """The stress has risen far above its plateau."""


class _AtPlate(Exception):
    """A wall has reached one of the two plates."""


def crush(job: dict[str, Any], limit_seconds: float | None = None) -> dict[str, Any]:
    """Squeeze one cell. All lengths are in millimetres and all stresses in megapascals.

    The job holds the mesh (nodes, quads, shift, size, edges, edge_shift, solid_share), the material (youngs, poisson,
    and either table_stress and table_plastic, or c1, c2 and bulk), the test (strain, side, friction, copies, plates,
    stop_ratio, stop_filled) and the numerical settings (contact_distance, slip, first_step, largest_step, tolerance,
    damping, guard). With plates, the lowest and the highest nodes are held by two rigid plates, and the cell repeats
    sideways only.
    """
    began, size, strain = time.time(), np.asarray(job["size"], float), float(job["strain"])
    nodes, quads = np.asarray(job["nodes"], float), np.asarray(job["quads"], int)
    shift = np.asarray(job["shift"], int)
    # corners in a neighbouring cell become nodes of their own, which are tied to the originals
    keys = np.column_stack([quads.reshape(-1), shift.reshape(-1, 2)])
    outside = (keys[:, 1:] != 0).any(1)
    extra, where = np.unique(keys[outside], axis=0, return_inverse=True)
    corner = quads.reshape(-1).copy()
    corner[outside] = len(nodes) + where.reshape(-1)
    n = len(nodes) + len(extra)
    points = np.concatenate([nodes, nodes[extra[:, 0]] + extra[:, 1:] * size, np.zeros((2, 2))])
    right, up = n, n + 1  # control nodes: movement of the next cell to the right, and of the next cell above

    fd.ModelingSpace("2D")
    mesh = fd.Mesh(points, corner.reshape(-1, 4), "quad4")
    if "c1" in job:
        law = rubber(float(job["c1"]), float(job["c2"]), float(job["bulk"]))
    else:
        table = np.asarray(job["table_stress"], float), np.asarray(job["table_plastic"], float)
        law = TrueStressPlasticity(job["youngs"], job["poisson"], *table)
    form = solid_form(law)
    # `damping` is a share of the stiffness, and the energy that it takes away is reported
    thickness = float(job["damping"]) * float(job["youngs"]) / (strain * size[1] ** 2)
    damping = LocalDamping(thickness, points, size, right, up)
    if thickness > 0:
        form = form + damping
    solid = fd.Assembly.create(form, mesh)
    corners = points[corner.reshape(-1, 4)]
    a1, a2 = corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1]
    weight = np.zeros(n + 2)
    np.add.at(weight, corner, np.repeat(0.125 * (a1[:, 0] * a2[:, 1] - a1[:, 1] * a2[:, 0]), 4))
    contact = None
    if len(job["edges"]):
        contact = CellContact(
            mesh,
            job,
            np.asarray(job["edges"], int),
            np.asarray(job["edge_shift"], int),
            dhat=float(job["contact_distance"]),
            dhat_is_relative=False,
            friction_coefficient=float(job["friction"]),
            eps_v=float(job["slip"]),
            use_ccd=True,
        )
    stiffness = job["youngs"] * (1 - job["poisson"]) / ((1 + job["poisson"]) * (1 - 2 * job["poisson"]))
    guard = CornerGuard(mesh, corner.reshape(-1, 4), points, float(job["guard"]) * stiffness, GUARD_BEGINS)
    plates = bool(job.get("plates", False))
    loose = np.unique(np.asarray(job["edges"], int))  # nodes of the outline that no plate holds
    loose = loose[(nodes[loose, 1] > 1e-9 * size[1]) & (nodes[loose, 1] < (1 - 1e-9) * size[1])]
    pb = fd.problem.NonLinear(fd.Assembly.sum(*[part for part in (solid, contact, guard) if part is not None]))
    tied, original, ones = np.arange(len(nodes), n), extra[:, 0], np.ones(len(extra))
    for name in ("DispX", "DispY"):
        if len(extra):
            pb.bc.add(
                fd.MPC(
                    [tied, original, np.full(len(extra), right), np.full(len(extra), up)],
                    [name] * 4,
                    [-ones, ones, extra[:, 1].astype(float), extra[:, 2].astype(float)],
                )
            )
        if not plates:
            pb.bc.add("Dirichlet", [0], name, 0)  # the cell as a whole does not drift away
    pb.bc.add("Dirichlet", [up], "DispX", 0)
    pb.bc.add("Dirichlet", [right], "DispY", 0)
    pb.bc.add("Dirichlet", [up], "DispY", -strain * size[1])
    pulled = np.array([up])  # the nodes that carry the load
    if plates:
        low, pulled = (np.flatnonzero(at) for at in (nodes[:, 1] < 1e-9 * size[1], nodes[:, 1] > (1 - 1e-9) * size[1]))
        for held, down in ((low, 0.0), (pulled, -strain * size[1])):
            pb.bc.add("Dirichlet", held, "DispX", 0)
            pb.bc.add("Dirichlet", held, "DispY", down)
    if job["side"] == "fixed" or not len(extra):
        pb.bc.add("Dirichlet", [right], "DispX", 0)

    rows: list[tuple[float, ...]] = [(0.0,) * 4 + (1.0, 0.0, 0.0)]
    last: dict[str, Any] = {"move": np.zeros((2, n + 2)), "time": 0.0}

    def record(p: Any) -> None:
        move, force = np.asarray(p.get_disp()), np.asarray(p.get_ext_forces("Disp"))
        passed = p.time - last["time"]
        if passed <= 0:
            return
        gap = contact._minimum_distance(contact._last_vertices) / contact._actual_dhat if contact else 1.0
        rows.append(
            (
                -move[1, up] / size[1],
                -force[1, pulled].sum() / size[0],
                move[0, right] / size[0],
                -force[0, right] / size[1],
                min(float(gap), 1.0),
                rows[-1][5]
                + float(
                    thickness * (weight * damping.local(move[:2] - last["move"]) ** 2).sum() / passed / size.prod()
                ),
                guard.energy / float(size.prod()),
            )
        )
        last["move"], last["time"] = move[:2].copy(), p.time
        if limit_seconds and time.time() - began > limit_seconds:
            raise TimeoutError
        if plates and len(loose):
            height = nodes[loose, 1] + move[1, loose]
            if min(height.min(), size[1] + move[1, up] - height.max()) < float(job["contact_distance"]):
                raise _AtPlate
        a = np.array(rows)
        if len(a) > 20:
            work = np.concatenate([[0], np.cumsum(0.5 * (a[1:, 1] + a[:-1, 1]) * np.diff(a[:, 0]))])
            end = int(np.argmax(np.where(a[:, 1] > 0.01 * a[:, 1].max(), work / np.maximum(a[:, 1], 1e-300), 0)))
            filled = float(job["solid_share"]) / ((1 - a[-1, 0]) * (1 + a[-1, 2]))
            steep = a[end, 0] > 0.05 and a[-1, 1] > job["stop_ratio"] * work[end] / a[end, 0]
            if steep and filled >= job["stop_filled"]:
                raise _Dense

    pb.set_nr_criterion("Force", tol=float(job["tolerance"]), max_subiter=25)
    outcome, reason = "completed", ""
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            pb.nlsolve(
                dt=min(job["first_step"] / strain, 1.0),
                dt_max=min(job["largest_step"] / strain, 1.0),
                dt_min=1e-7,
                tmax=1.0,
                update_dt=True,
                print_info=0,
                dt_increase_niter=12,
                save_at_exact_time=False,
                interval_output=1,
                callback=record,
            )
    except _Dense:
        reason = "The holes are closed: the stress has risen far above the plateau."
    except _AtPlate:
        outcome, reason = "stopped_early", "A wall touches one of the plates. This engine cannot follow it from there."
    except TimeoutError:
        outcome, reason = "stopped_early", f"The time limit of {limit_seconds:.0f} seconds was reached."
    except (RuntimeError, np.linalg.LinAlgError) as problem:
        outcome, reason = "stopped_early", f"No balance of forces was found: {str(problem)[:200]}"
    a = np.array(rows)
    move = np.asarray(pb.get_disp())[:2].T
    return {
        "outcome": outcome,
        "reason": reason,
        "strain": a[:, 0],
        "stress_MPa": a[:, 1],
        "side_strain": a[:, 2],
        "side_stress_MPa": a[:, 3],
        "gap": a[:, 4],
        "damped": a[:, 5],
        "guard": a[:, 6],
        "nodes": nodes + move[: len(nodes)],
        "size": size + np.array([move[right, 0], move[up, 1]]),
        "steps": len(a) - 1,
        "seconds": time.time() - began,
        "version": fd.__version__,
    }
