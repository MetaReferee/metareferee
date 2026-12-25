# SPDX-License-Identifier: GPL-3.0-or-later
"""Second engine for crushing: connects MetaReferee with the solver fedoo.

fedoo runs in its own process, and this module only writes its input and reads its output. If fedoo is installed in
another Python environment, set METAREFEREE_FEDOO_PYTHON to the Python program of that environment.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design
from metareferee.core.result import RawResult
from metareferee.engines.interface import Budget, CaseResult, Support
from metareferee.engines.native.engine import cell_mesh, upright
from metareferee.errors import DesignError, UnsupportedError
from metareferee.geometry.quads import QuadMesh, pixel_mesh

__version__ = "0.1.0.dev0"
WORKER = pathlib.Path(__file__).with_name("worker.py")
CONTACT_DISTANCE = 0.1
"""Surfaces begin to push at this share of the typical element size."""
STEPS = (0.001, 0.001)
"""First and largest load step, as strain. With twice the step, a strong shear band becomes 0.5% weaker."""
SLIP = 3e-4
"""Friction has its full strength once two surfaces slide by this share of the cell height within one load step.

Below this limit, fedoo makes the friction weaker, which helps the search for balance. A limit of a third or of three
times this size gives the same curve. It must grow with the cell, so that a large cell behaves like a small one."""
DAMPING = 1e-5
"""Weak resistance against fast movement, as a share of the stiffness. It helps walls to snap to a new shape.

It also delays the buckling of thin walls, which makes the first peak of the stress too high. So the first run has no
damping at all. Only if it stops early, a second run with damping adds the rest of the curve."""
LARGEST_JUMP = 0.05
"""The rest is only added if both runs give nearly the same stress at the point where they are joined."""
GUARD = 0.05
"""Strength of the barrier against elements that turn inside out, as a share of the stiffness of the solid."""
TOLERANCE = 5e-4
"""Largest accepted imbalance of the forces, as a share of the forces."""


def python() -> str:
    return os.environ.get("METAREFEREE_FEDOO_PYTHON", sys.executable)


def make_job(mesh: QuadMesh, material: Material, rules: dict[str, Any]) -> dict[str, Any]:
    edges, shift = mesh.edges()
    if material.law == "rubber":
        youngs, poisson = material.small_strain
        law = {"c1": material.c1_MPa, "c2": material.c2_MPa, "bulk": material.bulk_MPa}
    else:
        youngs, poisson, table = material.youngs_MPa, material.poisson, np.array(material.hardening, float)
        law = {"table_stress": table[:, 0], "table_plastic": table[:, 1]}
    return law | {
        "nodes": mesh.nodes,
        "quads": mesh.quads,
        "shift": mesh.shift,
        "size": mesh.size,
        "edges": edges.reshape(-1, 2),
        "edge_shift": shift.reshape(-1, 2, 2),
        "copies": rules["copies"],
        "plates": mesh.plates,
        "strain": rules["strain"],
        "friction": rules["friction"],
        "side": rules["side"],
        "stop_ratio": rules["stop_ratio"],
        "stop_filled": rules.get("stop_filled", 0.9),
        "solid_share": mesh.solid_share,
        "contact_distance": CONTACT_DISTANCE * float(np.sqrt(np.mean(mesh.areas))),
        "slip": SLIP * float(mesh.size[1]),
        "youngs": youngs,
        "poisson": poisson,
        "first_step": STEPS[0],
        "largest_step": STEPS[1],
        "tolerance": TOLERANCE,
        "damping": 0.0,
        "guard": GUARD,
    }


def run_job(job: dict[str, Any], limit_seconds: float | None = None) -> dict[str, Any]:
    """Run one job in a separate process and return its result."""
    with tempfile.TemporaryDirectory() as temporary:
        folder = pathlib.Path(temporary)
        np.savez(folder / "job.npz", **job, limit_seconds=limit_seconds or 0)
        done = subprocess.run([python(), str(WORKER), str(folder)], capture_output=True, text=True)
        if done.returncode != 0 or not (folder / "result.json").exists():
            last = (done.stderr.strip().splitlines() or ["no message"])[-1]
            raise UnsupportedError(
                f"fedoo could not run: {last[:300]}",
                advice="Install it with: pip install fedoo simcoon ipctk. If it lives in another environment, set "
                "METAREFEREE_FEDOO_PYTHON to the Python program there.",
            )
        out: dict[str, Any] = json.loads((folder / "result.json").read_text())
        with np.load(folder / "result.npz", allow_pickle=False) as f:
            out |= dict(f.items())
    return out


def joined(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any] | None:
    """The first run, continued with the second one from the strain at which the first one stopped."""
    stop = float(first["strain"][-1])
    if second["strain"][-1] <= stop or stop <= 0:
        return None
    there = float(np.interp(stop, second["strain"], second["stress_MPa"]))
    jump = abs(there / float(first["stress_MPa"][-1]) - 1)
    if jump > LARGEST_JUMP:
        return None
    later = second["strain"] > stop
    out = dict(second) | {"joint_strain": stop, "joint_jump": jump}
    before = float(first["damped"][-1] - np.interp(stop, second["strain"], second["damped"]))
    for name in ("strain", "stress_MPa", "side_strain", "side_stress_MPa", "gap", "damped", "guard"):
        rest = second[name][later] + (before if name == "damped" else 0)
        out[name] = np.concatenate([first[name], rest])
    out["steps"] = int(first["steps"]) + int(later.sum())
    return out


class FedooCrush:
    """Track C for plane cells, solved by finding the balance of forces step by step."""

    name = "fedoo-crush"
    version = __version__

    def supports(self, design: Design, recipe: Recipe) -> Support:
        if recipe.test != "crushing":
            return Support(False, "This engine only crushes cells.")
        if design.dim != 2:
            return Support(False, "This engine can only crush plane cells so far.")
        if not all(design.periodic):
            return Support(False, "This engine needs a cell that repeats in every direction.")
        if not np.allclose(design.cell_mm, np.diag(np.diag(design.cell_mm))):
            return Support(False, "This engine needs a cell with right angles.")
        return Support(True)

    def run(
        self, design: Design, recipe: Recipe, material: Material, budget: Budget | None = None, **options: Any
    ) -> RawResult:
        from metareferee.core.fingerprint import exact_fingerprint

        began, code = time.perf_counter(), exact_fingerprint(design)
        result = RawResult(code, recipe.fingerprint, self.name, self.version, "unsupported", material=material.name)
        support = self.supports(design, recipe)
        if not support.ok or material.law not in ("plastic", "rubber"):
            result.reason = support.reason or f"This engine does not know the material law '{material.law}'."
            return result
        rules = {**recipe.settings, **options}
        across = rules.pop("across", rules["elements_across_wall"][0])
        names = ("strain", "friction", "copies", "side", "stop_ratio", "cells", "flaw", "outline")
        result.settings = {k: rules[k] for k in names} | {"across": across}
        try:
            mesh, facts = cell_mesh(upright(design), rules, across, material)
            job, limit = make_job(mesh, material, rules), budget.seconds if budget else None
            r = run_job(job, limit)
            if r["outcome"] != "completed" and "balance" in r["reason"]:
                both = joined(r, run_job(job | {"damping": DAMPING}, limit))
                if both is not None:
                    r = both
                    result.log.append(
                        f"From a strain of {r['joint_strain']:.1%} on, the curve comes from a second run with weak "
                        "damping, because the first run found no balance of forces there."
                    )
        except (DesignError, UnsupportedError) as problem:
            result.outcome, result.reason = "failed", problem.problem
            return result
        result.outcome, result.reason, result.steps = r["outcome"], r["reason"], int(r["steps"])
        names = ("strain", "stress_MPa", "side_strain", "side_stress_MPa", "gap", "damped", "guard")
        result.history = {k: r[k] for k in names}
        result.final_shape = {"nodes_mm": r["nodes"], "quads": mesh.quads, "shift": mesh.shift, "size_mm": r["size"]}
        result.health = {**facts, "smallest_gap": float(r["gap"].min()), "fedoo": r["version"]}
        work = float(np.trapezoid(r["stress_MPa"], r["strain"]))
        for name, energy in (("damping_share", r["damped"]), ("guard_energy_share", r["guard"])):
            result.health[name] = float(energy[-1]) / work if work > 0 else 0.0
        result.health |= {k: r[k] for k in ("joint_strain", "joint_jump") if k in r}
        result.seconds = time.perf_counter() - began
        return result

    def self_test(self) -> list[CaseResult]:
        """A solid block with free sides, for which the exact answer is known: once of plastic and once of rubber."""
        rules = {"copies": False, "strain": 0.2, "friction": 0.0, "side": "free", "stop_ratio": 1e9}
        block, out = pixel_mesh(np.ones((2, 2), bool), np.ones(2)), []
        plastic = ((0.02, 51.40347), (0.05, 80.43505), (0.10, 97.89359), (0.20, 117.58159))
        rubber = ((0.02, 0.0888788), (0.05, 0.2337697), (0.10, 0.5202634), (0.20, 1.4038845))
        for name, step, cases in (("plastic", STEPS[0], plastic), ("rubber", 5 * STEPS[0], rubber)):
            job = make_job(block, Material.load(f"house-{name}-1"), rules)
            r = run_job(job | {"first_step": step, "largest_step": step, "tolerance": 1e-6})
            for strain, stress in cases:
                found = float(np.interp(strain, r["strain"], r["stress_MPa"]))
                out.append(CaseResult(f"{name} block, {strain:.0%} squeezed: stress", found, stress, 2e-3))
        return out
