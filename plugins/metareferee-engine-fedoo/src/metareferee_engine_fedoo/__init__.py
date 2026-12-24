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
STEPS = (0.001, 0.002)
"""First and largest load step, as strain."""
DAMPING = (1e-4, 1e-3)
"""Weak resistance against fast movement, as a share of the stiffness. It lets walls snap to a new shape.

The second value is used only if the run stops early with the first one."""
TOLERANCE = 5e-4
"""Largest accepted imbalance of the forces, as a share of the forces."""


def python() -> str:
    return os.environ.get("METAREFEREE_FEDOO_PYTHON", sys.executable)


def make_job(mesh: QuadMesh, material: Material, rules: dict[str, Any]) -> dict[str, Any]:
    edges, shift = mesh.edges()
    table = np.array(material.hardening, float)
    return {
        "nodes": mesh.nodes,
        "quads": mesh.quads,
        "shift": mesh.shift,
        "size": mesh.size,
        "edges": edges.reshape(-1, 2),
        "edge_shift": shift.reshape(-1, 2, 2),
        "copies": rules["copies"],
        "strain": rules["strain"],
        "friction": rules["friction"],
        "side": rules["side"],
        "stop_ratio": rules["stop_ratio"],
        "contact_distance": CONTACT_DISTANCE * float(np.sqrt(np.mean(mesh.areas))),
        "youngs": material.youngs_MPa,
        "poisson": material.poisson,
        "table_stress": table[:, 0],
        "table_plastic": table[:, 1],
        "first_step": STEPS[0],
        "largest_step": STEPS[1],
        "tolerance": TOLERANCE,
        "damping": DAMPING[0],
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


class FedooCrush:
    """Track C for plane plastic cells, solved by finding the balance of forces step by step."""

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
        if recipe.settings.get("support", "periodic") != "periodic":
            return Support(False, "This engine cannot put a cell between plates yet.")
        return Support(True)

    def run(
        self, design: Design, recipe: Recipe, material: Material, budget: Budget | None = None, **options: Any
    ) -> RawResult:
        from metareferee.core.fingerprint import exact_fingerprint

        began, code = time.perf_counter(), exact_fingerprint(design)
        result = RawResult(code, recipe.fingerprint, self.name, self.version, "unsupported", material=material.name)
        support = self.supports(design, recipe)
        if not support.ok or material.law != "plastic":
            result.reason = support.reason or "This engine handles only the plastic material law so far."
            return result
        rules = {**recipe.settings, **options}
        across = rules.pop("across", rules["elements_across_wall"][0])
        names = ("strain", "friction", "copies", "side", "stop_ratio", "cells", "flaw", "outline")
        result.settings = {k: rules[k] for k in names} | {"across": across}
        try:
            mesh, facts = cell_mesh(upright(design), rules, across)
            job, limit = make_job(mesh, material, rules), budget.seconds if budget else None
            r = run_job(job, limit)
            for more in DAMPING[1:]:
                if r["outcome"] == "completed" or "balance" not in r["reason"]:
                    break
                again = run_job(job | {"damping": more}, limit)
                result.log.append(f"Repeated with a damping of {more:g}, because the first run stopped early.")
                r = again if again["strain"][-1] > r["strain"][-1] else r
        except (DesignError, UnsupportedError) as problem:
            result.outcome, result.reason = "failed", problem.problem
            return result
        result.outcome, result.reason, result.steps = r["outcome"], r["reason"], int(r["steps"])
        names = ("strain", "stress_MPa", "side_strain", "side_stress_MPa", "gap", "damped")
        result.history = {k: r[k] for k in names}
        result.final_shape = {"nodes_mm": r["nodes"], "quads": mesh.quads, "shift": mesh.shift, "size_mm": r["size"]}
        result.health = {**facts, "smallest_gap": float(r["gap"].min()), "fedoo": r["version"]}
        work = float(np.trapezoid(r["stress_MPa"], r["strain"]))
        result.health["damping_share"] = float(r["damped"][-1]) / work if work > 0 else 0.0
        result.seconds = time.perf_counter() - began
        return result

    def self_test(self) -> list[CaseResult]:
        """A solid plastic block with free sides, for which the exact answer is known."""
        rules = {"copies": False, "strain": 0.2, "friction": 0.0, "side": "free", "stop_ratio": 1e9}
        block = pixel_mesh(np.ones((2, 2), bool), np.ones(2))
        r = run_job(
            make_job(block, Material.load("house-plastic-1"), rules) | {"largest_step": STEPS[0], "tolerance": 1e-6}
        )
        out = []
        for strain, stress in ((0.02, 51.40347), (0.05, 80.43505), (0.10, 97.89359), (0.20, 117.58159)):
            found = float(np.interp(strain, r["strain"], r["stress_MPa"]))
            out.append(CaseResult(f"plastic block, {strain:.0%} squeezed: stress", found, stress, 2e-3))
        return out
