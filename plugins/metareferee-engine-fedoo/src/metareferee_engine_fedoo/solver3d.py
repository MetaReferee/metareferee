# SPDX-License-Identifier: GPL-3.0-or-later
"""Engine A in space: crush a repeating block of small bricks with fedoo, step by step and always in balance.

The laws of the materials, the treatment of large movements and the contact with friction are those of solver.py. A
single control node carries the stretch of the block in all three directions. It needs only NumPy, SciPy and fedoo.
"""

from __future__ import annotations

import contextlib
import io
import time
from typing import Any

import fedoo as fd
import numpy as np
from fedoo.constraint.ipc_contact import _import_ipctk

try:
    from .copies import skin_points
    from .solver import CellContact, LocalDamping, TrueStressPlasticity, _Dense, rubber, solid_form
except ImportError:  # the worker runs this file outside of the package
    from copies import skin_points  # type: ignore[no-redef]
    from solver import (  # type: ignore[no-redef]
        CellContact,
        LocalDamping,
        TrueStressPlasticity,
        _Dense,
        rubber,
        solid_form,
    )


class BlockDamping(LocalDamping):
    """Weak resistance against fast movement, without the even squeezing of the whole block."""

    dim = 3

    def __init__(self, strength: float, points: np.ndarray, size: np.ndarray, stretch: int) -> None:
        super().__init__(strength, points, size, stretch, stretch)

    def local(self, move: np.ndarray) -> np.ndarray:
        return np.asarray(move[:3] - self._share.T * move[:3, self._up][:, None])


class BlockContact(CellContact):
    """Contact of a block with itself and with its copies on all sides."""

    dim = 3

    def _outline(self) -> tuple[np.ndarray, np.ndarray, Any]:
        node, cell, edges, faces, home = skin_points(self._edge_nodes, self._edge_shift, bool(self._job["copies"]))
        rest = np.asfortranarray(self.mesh.nodes[node] + cell * self._job["size"])
        ipctk = _import_ipctk()
        surface = ipctk.CollisionMesh(rest, np.asfortranarray(edges), np.asfortranarray(faces))
        surface.can_collide = ipctk.make_static_obstacle_filter(home)  # two copies never meet, only their originals
        return node, cell, surface

    def _carriers(self, d: int, cell: np.ndarray) -> list[tuple[int, np.ndarray]]:
        return [(self.mesh.n_nodes - 1, cell[:, d])]


def crush_block(job: dict[str, Any], limit_seconds: float | None = None) -> dict[str, Any]:
    """Squeeze one repeating block along its third direction. All lengths are in millimetres, all stresses in MPa.

    The job holds the mesh (nodes, bricks, shift, size, skin, skin_shift, solid_share). Everything else is as in
    `solver.crush`, but there are no plates and no barrier against flat corners.
    """
    began, size, strain = time.time(), np.asarray(job["size"], float), float(job["strain"])
    nodes, bricks = np.asarray(job["nodes"], float), np.asarray(job["bricks"], int)
    keys = np.column_stack([bricks.reshape(-1), np.asarray(job["shift"], int).reshape(-1, 3)])
    outside = (keys[:, 1:] != 0).any(1)
    extra, where = np.unique(keys[outside], axis=0, return_inverse=True)
    corner = bricks.reshape(-1).copy()
    corner[outside] = len(nodes) + where.reshape(-1)
    corner, n = corner.reshape(-1, 8), len(nodes) + len(extra)
    points = np.concatenate([nodes, nodes[extra[:, 0]] + extra[:, 1:] * size, np.zeros((1, 3))])
    fd.ModelingSpace("3D")
    mesh = fd.Mesh(points, corner, "hex8")
    if "c1" in job:
        law = rubber(float(job["c1"]), float(job["c2"]), float(job["bulk"]))
    else:
        table = np.asarray(job["table_stress"], float), np.asarray(job["table_plastic"], float)
        law = TrueStressPlasticity(job["youngs"], job["poisson"], *table)
    form = solid_form(law)
    thickness = float(job["damping"]) * float(job["youngs"]) / (strain * size[2] ** 2)
    damping = BlockDamping(thickness, points, size, n)
    if thickness > 0:
        form = form + damping
    parts, contact, skin = [fd.Assembly.create(form, mesh)], None, np.asarray(job["skin"], int)
    if len(skin):
        contact = BlockContact(
            mesh, job, skin, np.asarray(job["skin_shift"], int), dhat=float(job["contact_distance"]),
            dhat_is_relative=False, friction_coefficient=float(job["friction"]), eps_v=float(job["slip"]), use_ccd=True,
        )  # fmt: skip
        parts.append(contact)
    x = points[corner]
    a, b, c = x[:, 6] - x[:, 0], x[:, 1] - x[:, 7], x[:, 3] - x[:, 5]  # diagonals; good enough for the weight of a node
    weight = np.zeros(n + 1)
    np.add.at(weight, corner, np.repeat(np.abs(np.einsum("ei,ei->e", a, np.cross(b, c)))[:, None] / 32, 8, 1))
    pb = fd.problem.NonLinear(fd.Assembly.sum(*parts) if len(parts) > 1 else parts[0])
    tied, ones = np.arange(len(nodes), n), np.ones(len(extra))
    for d, name in enumerate(("DispX", "DispY", "DispZ")):
        terms = [tied, extra[:, 0], np.full(len(extra), n)]
        pb.bc.add(fd.MPC(terms, [name] * 3, [-ones, ones, extra[:, 1 + d].astype(float)]))
        pb.bc.add("Dirichlet", [0], name, 0)  # the block as a whole does not drift away
        if job["side"] == "fixed" and d < 2:
            pb.bc.add("Dirichlet", [n], name, 0)
    pb.bc.add("Dirichlet", [n], "DispZ", -strain * size[2])

    rows: list[tuple[float, ...]] = [(0.0,) * 4 + (1.0, 0.0)]
    last: dict[str, Any] = {"move": np.zeros((3, n + 1)), "time": 0.0}

    def record(p: Any) -> None:
        move, force = np.asarray(p.get_disp()), np.asarray(p.get_ext_forces("Disp"))
        passed = p.time - last["time"]
        if passed <= 0:
            return
        gap = contact._minimum_distance(contact._last_vertices) / contact._actual_dhat if contact else 1.0
        lost = thickness * float((weight * damping.local(move - last["move"]) ** 2).sum()) / passed / float(size.prod())
        rows.append((
            -move[2, n] / size[2], -force[2, n] / float(size[0] * size[1]), move[0, n] / size[0], move[1, n] / size[1],
            min(float(gap), 1.0), rows[-1][5] + lost,
        ))  # fmt: skip
        last["move"], last["time"] = move.copy(), p.time
        if limit_seconds and time.time() - began > limit_seconds:
            raise TimeoutError
        a = np.array(rows)
        if len(a) > 20:
            work = np.concatenate([[0], np.cumsum(0.5 * (a[1:, 1] + a[:-1, 1]) * np.diff(a[:, 0]))])
            end = int(np.argmax(np.where(a[:, 1] > 0.01 * a[:, 1].max(), work / np.maximum(a[:, 1], 1e-300), 0)))
            filled = float(job["solid_share"]) / ((1 - a[-1, 0]) * (1 + a[-1, 2]) * (1 + a[-1, 3]))
            steep = a[end, 0] > 0.05 and a[-1, 1] > job["stop_ratio"] * work[end] / a[end, 0]
            if steep and filled >= job["stop_filled"]:
                raise _Dense

    pb.set_nr_criterion("Force", tol=float(job["tolerance"]), max_subiter=25)
    outcome, reason = "completed", ""
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            pb.nlsolve(
                dt=min(job["first_step"] / strain, 1.0), dt_max=min(job["largest_step"] / strain, 1.0), dt_min=1e-7,
                tmax=1.0, update_dt=True, print_info=0, dt_increase_niter=12, save_at_exact_time=False,
                interval_output=1, callback=record,
            )  # fmt: skip
    except _Dense:
        reason = "The holes are closed: the stress has risen far above the plateau."
    except TimeoutError:
        outcome, reason = "stopped_early", f"The time limit of {limit_seconds:.0f} seconds was reached."
    except (RuntimeError, np.linalg.LinAlgError) as problem:
        outcome, reason = "stopped_early", f"No balance of forces was found: {str(problem)[:200]}"
    a, move = np.array(rows), np.asarray(pb.get_disp())[:3].T
    names = ("strain", "stress_MPa", "side_strain", "side_strain_2", "gap", "damped")
    return {name: a[:, k] for k, name in enumerate(names)} | {
        "outcome": outcome, "reason": reason, "nodes": nodes + move[: len(nodes)], "size": size + move[n],
        "steps": len(a) - 1, "seconds": time.time() - began, "version": fd.__version__,
    }  # fmt: skip
