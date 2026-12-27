"""A desk at which an AI assistant can ask the referee.

    metareferee assistant --folder my-cards --minutes 60

starts a server for the Model Context Protocol, the usual way in which AI assistants call tools. It runs on the computer
of the user, talks only to the assistant that started it, and needs no internet. All tests run in separate processes,
one after the other. A test that would take longer than the assistant allows is refused, and the whole session has a
time limit as well.

The class `Desk` does the work and knows nothing about the protocol, so it can also be used from other programs.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import threading
import time
import uuid
from typing import Any

import numpy as np

from metareferee import __version__
from metareferee.cards.card import Card
from metareferee.checks import check_design
from metareferee.core.cards_in import DATA, Material, Printer, Recipe, TargetSet, built_in
from metareferee.core.design import Design, Surface
from metareferee.core.fingerprint import exact_fingerprint
from metareferee.errors import RefereeError, UnsupportedError
from metareferee.geometry.library import NAMES, textbook

TRACKS: dict[str, dict[str, Any]] = {
    "L": {"question": "How stiff is the lattice for its weight?", "recipe": "stiffness", "designs": "plane and space",
          "main_result": "limit_share"},
    "B": {"question": "At which stress does it buckle, and does it yield first?", "recipe": "stability",
          "designs": "plane cells, and struts in space", "main_result": "strength_MPa"},
    "C": {"question": "How does a lattice collapse when it is crushed?", "recipe": "crush-cell-2d",
          "designs": "plane cells, and struts, thin walls or voxels in space", "main_result": "second_average_MPa"},
    "D": {"question": "How much stiffness survives imperfect printing?", "recipe": "tolerance-stiffness",
          "designs": "struts", "main_result": "retention"},
    "E": {"question": "How much energy does a plane cell take in, compared with the best textbook lattice?",
          "recipe": "energy-cell-2d", "designs": "plane cells", "main_result": "energy_share"},
    "F": {"question": "At which compression could the solid begin to crack?", "recipe": "crack-cell-2d",
          "designs": "plane cells", "main_result": "crack_strain"},
    "G": {"question": "Does a part whose layers have different densities take in more energy than an even part?",
          "recipe": "graded-cell-2d", "designs": "plane cells", "main_result": "gain_fair"},
    "R": {"question": "How much height and strength does a cell keep when it is squeezed again and again?",
          "recipe": "reuse-cell-2d", "designs": "plane cells", "main_result": "recovered_height"},
    "S": {"question": "How many cells does a real block need before the result of an endless pattern holds?",
          "recipe": "size-cell-2d", "designs": "plane cells", "main_result": "cells_needed"},
    "W": {"question": "Which vibrations cannot travel through the lattice?", "recipe": "waves",
          "designs": "plane cells, and struts in space", "main_result": "blocked_width"},
}  # fmt: skip
"""What each track asks, and the figure that matters most."""
CURVES = ("strain", "stress_MPa")
HINTS = {
    "separate pieces": "Connect the pieces with walls or struts. The cell repeats, so walls may also leave it on one "
    "side and come back on the other side.",
    "too thin": "Make the thin parts thicker, or ask for a finer mesh with a smaller cell.",
    "elements thick": "The thinnest wall is too thin for the smallest element of the recipe. Make it thicker.",
    "engines disagree": "Two solvers give different curves. Such cells often snap or fold in several ways. "
    "Try a design with a smoother collapse.",
    "coarser mesh": "The result still depends on the mesh. Thicker walls and fewer sharp corners help.",
    "snapped": "The cell jumps to a new shape. If this is wanted, the jump must take less than a tenth of the test.",
    "too thick for the theory": "Track B counts struts in space as slender beams. Use thinner struts.",
    "walls passed through": "The contact failed in a very narrow gap. Avoid gaps that are narrower than an element.",
}


def _known(kind: str, name: str) -> str:
    """An assistant may only name things that come with the referee. A path could lead to private files."""
    if name not in built_in(kind):
        raise UnsupportedError(f"There is no entry '{name}' in {kind}.", advice=f"Known: {', '.join(built_in(kind))}.")
    return name


def _figures(card: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in card["results"].items() if k not in CURVES}


class Desk:
    """Checks, tests and explains designs. One test runs at a time, the others wait."""

    def __init__(self, folder: str | pathlib.Path, minutes: float = 60.0) -> None:
        self.folder, self.left = pathlib.Path(folder), 60.0 * minutes
        self.folder.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, dict[str, Any]] = {}
        self.turn = threading.Lock()

    # ---- questions that are answered at once ----------------------------

    def list_tracks(self) -> dict[str, Any]:
        """The virtual tests, with their materials and the figure that matters most."""
        out = {}
        for name, about in TRACKS.items():
            r = Recipe.load(about["recipe"])
            out[name] = {**about, "recipe": f"{r.name} {r.version} ({r.status})", "materials": list(r.materials)}
        return {
            "metareferee": __version__,
            "tracks": out,
            "note": "Simulation only. No result is a safety certificate.",
        }

    def validate_design(self, design: dict[str, Any], printer: str = "none") -> dict[str, Any]:
        """Does the design make sense, and can it be printed? This takes seconds and costs no computing time."""
        d = Design.from_dict(design, source="design")
        report = check_design(d, None if printer == "none" else Printer.load(_known("printers", printer)))
        findings = [{"check": f.check, "verdict": f.verdict, "message": f.message} for f in report.findings]
        return {"name": d.name, "fingerprint": exact_fingerprint(d), "can_be_tested": report.ok, "findings": findings}

    def textbook_design(self, name: str, density: float) -> dict[str, Any]:
        """A well-known lattice as a design. It also shows how a design has to look."""
        return textbook(name, density=density, cell_mm=10.0).to_dict()

    def get_targets(self, name: str = "", target: str = "") -> dict[str, Any]:
        """Without a name: all sets of wanted curves. With a name: its targets. With a target: the points of the curve."""
        folder = DATA.joinpath("targets")
        known = sorted(p.name[:-5] for p in folder.iterdir() if p.name.endswith(".json")) if folder.is_dir() else []
        if not name:
            return {"sets": known}
        if name not in known:
            raise UnsupportedError(f"There is no set of targets called '{name}'.", advice=f"Known: {', '.join(known)}.")
        s = TargetSet.load(name)
        if not target:
            return {
                "set": s.name,
                "material": s.material,
                "recipe": f"{s.recipe} {s.recipe_version}",
                "targets": s.kinds,
            }
        if target not in s.curves:
            raise UnsupportedError(f"The set {name} has no target called '{target}'.")
        return {"target": target, "kind": s.kinds[target], "strain": s.strain.tolist(), "stress_MPa": s.curves[target].tolist()}  # fmt: skip

    def estimate_cost(
        self, design: dict[str, Any], track: str, material: str = "", quick: bool = True
    ) -> dict[str, Any]:
        """A rough guess of the computing time in minutes on this computer. The true time can be half or twice as long."""
        seconds = self._guess(Design.from_dict(design, source="design"), track, material, quick)
        return {"minutes": round(seconds / 60, 1), "minutes_left_in_this_session": round(self.left / 60, 1)}

    def _guess(self, d: Design, track: str, material: str, quick: bool) -> float:
        if track not in TRACKS:
            raise UnsupportedError(f"There is no track '{track}'.", advice=f"Known tracks: {', '.join(TRACKS)}.")
        if material:
            _known("materials", material)
        if track in ("L", "D"):
            return 15.0 if quick or d.dim == 2 else 90.0
        if track in ("B", "W"):
            return 20.0 if d.dim == 3 or quick else 90.0
        if isinstance(d.shape, Surface):  # walls as triangles
            return 240.0 if quick else 900.0
        if d.dim == 3:  # struts as beams
            return 60.0 if quick else 300.0
        from metareferee.engines.native.engine import expected_seconds

        recipe = Recipe.load("crush-cell-2d")
        solid = Material.load(material or recipe.materials[0])
        meshes = recipe.settings["elements_across_wall"][: 1 if quick else 2]
        # R: two cycles up to 40% and back, against one way to 60%. S: a block of 4 x 4 cells needs eight times as long.
        times = {"R": 3, "S": 1.5 if quick else 10, "G": 2 if quick else 8}.get(track, 1)
        return 5.0 + times * sum(expected_seconds(d, recipe, solid, a) for a in meshes)

    # ---- tests ----------------------------------------------------------

    def score_design(
        self, design: dict[str, Any], track: str, material: str = "", quick: bool = True, max_minutes: float = 10.0,
        wait_seconds: float = 20.0,
    ) -> dict[str, Any]:  # fmt: skip
        """Test a design. The answer is the card if the test ends within `wait_seconds`, otherwise a job to ask for later."""
        d = Design.from_dict(design, source="design")
        report = check_design(d)
        if not report.ok:
            return {"state": "refused", "reasons": report.reasons, "advice": self._hints(report.reasons)}
        guess, limit = self._guess(d, track, material, quick), 60.0 * max_minutes
        if guess > limit or guess > self.left:
            return {"state": "refused", "reasons": [
                f"The test would take about {guess / 60:.0f} minutes. The limit of this call is {max_minutes:g} minutes, "
                f"and {self.left / 60:.0f} minutes are left in this session."]}  # fmt: skip
        job = uuid.uuid4().hex[:12]
        folder = self.folder / job
        folder.mkdir()
        d.save(folder / "design.json")
        command = [sys.executable, "-m", "metareferee.cli", "score", str(folder / "design.json"), "--track", track,
                   "--out", str(folder / "cards"), "--html"]  # fmt: skip
        command += ["--material", material] if material else []
        command += ["--quick"] if quick else []
        self.jobs[job] = {"state": "waiting", "name": d.name, "track": track, "limit": min(3 * guess + 60, 2 * limit)}
        threading.Thread(target=self._work, args=(job, command), daemon=True).start()
        end = time.monotonic() + max(0.0, min(wait_seconds, 50.0))
        while time.monotonic() < end and self.jobs[job]["state"] in ("waiting", "running"):
            time.sleep(0.1)
        return self.get_card(job)

    def _work(self, job: str, command: list[str]) -> None:
        about = self.jobs[job]
        with self.turn:
            if self.left < 1:  # several tests can be waiting, and the ones before this one used up the time
                about["state"], about["message"] = "failed", "The computing time of this session is used up."
                return
            about["state"], began = "running", time.monotonic()
            try:
                limit = min(about["limit"], self.left)
                done = subprocess.run(command, capture_output=True, text=True, timeout=limit, check=False)
                files = list((self.folder / job / "cards").glob("*.card.json"))
                about["state"] = "finished" if files else "failed"
                about["message"] = "" if files else done.stderr.strip()[-500:]
            except subprocess.TimeoutExpired:
                about["state"], about["message"] = "failed", "The test took much longer than expected and was stopped."
            self.left = max(0.0, self.left - (time.monotonic() - began))

    def _card(self, job: str) -> dict[str, Any]:
        if job not in self.jobs:
            raise UnsupportedError(f"There is no job '{job}' in this session.")
        files = list((self.folder / job / "cards").glob("*.card.json"))
        if not files:
            raise UnsupportedError(f"The job '{job}' has no card. Its state is: {self.jobs[job]['state']}.")
        return Card.load(files[0]).to_dict()

    def get_card(self, job: str, with_curve: bool = False) -> dict[str, Any]:
        """The result of a test, or its state while it is still running."""
        if job not in self.jobs:
            raise UnsupportedError(f"There is no job '{job}' in this session.")
        about = self.jobs[job]
        if about["state"] != "finished":
            return {"job": job, "state": about["state"], "message": about.get("message", "")}
        card = self._card(job)
        out = {
            "job": job, "state": "finished", "name": card["design"]["name"], "verdict": card["verdict"],
            "reasons": card["reasons"], "track": card["recipe"]["track"], "material": card["material"],
            "recipe": f"{card['recipe']['name']} {card['recipe']['version']} ({card['recipe']['status']})",
            "results": _figures(card), "uncertainty": card["uncertainty"], "notes": card["notes"], "cite": card["cite"],
            "page": str(next((self.folder / job / "cards").glob("*.html"), "")),
        }  # fmt: skip
        if with_curve and "stress_MPa" in card["results"]:
            out["curve"] = {k: [float(f"{v:.4g}") for v in card["results"][k][::2]] for k in CURVES}
        return out

    def compare_designs(self, jobs: list[str]) -> dict[str, Any]:
        """The main figure of several finished tests, best first. Only equal tests of equal materials can be compared."""
        cards = {job: self._card(job) for job in jobs}
        kinds = {(c["recipe"]["fingerprint"], c["material"]) for c in cards.values()}
        if len(kinds) != 1:
            raise UnsupportedError(
                "These tests used different recipes or materials, so their results cannot be compared."
            )
        track = next(iter(cards.values()))["recipe"]["track"]
        figure, rows = TRACKS[track]["main_result"], []
        for job, c in cards.items():
            value, doubt = c["results"].get(figure), c["uncertainty"].get("numerical")
            rows.append({"job": job, "name": c["design"]["name"], "verdict": c["verdict"], figure: value,
                         "uncertainty": doubt, "relative_density": c["results"].get("relative_density")})  # fmt: skip
        rows.sort(key=lambda r: (r["verdict"] != "scored", -(r[figure] if r[figure] is not None else -np.inf)))
        note = "Two designs whose difference is smaller than their uncertainty are tied."
        return {"track": track, "main_result": figure, "designs": rows, "note": note}

    @staticmethod
    def _hints(reasons: list[str]) -> list[str]:
        return [hint for words, hint in HINTS.items() if any(words in r for r in reasons)]

    def explain_failure(self, job: str) -> dict[str, Any]:
        """Why a design got no score, and what could help."""
        about = self.jobs.get(job)
        if about is not None and about["state"] == "failed":
            return {"job": job, "reasons": [about["message"]], "advice": self._hints([about["message"]])}
        card = self._card(job)
        if card["verdict"] == "scored":
            return {"job": job, "reasons": [], "advice": ["Nothing failed. The design has a score."]}
        return {
            "job": job,
            "verdict": card["verdict"],
            "reasons": card["reasons"],
            "advice": self._hints(card["reasons"]),
        }


TOOLS = ("list_tracks", "validate_design", "textbook_design", "get_targets", "estimate_cost", "score_design", "get_card",
         "compare_designs", "explain_failure")  # fmt: skip
INSTRUCTIONS = f"""MetaReferee tests designs of architected materials with fixed, versioned virtual tests.
Begin with list_tracks. textbook_design shows how a design looks: struts, a grid of pixels or voxels, or the equation of a
surface. Known lattices: {", ".join(NAMES)}. Check a design with validate_design before you test it. Quick tests
(quick=true) are for searching. Only a full test (quick=false) gives a result with an uncertainty that may be quoted.
Always quote the unit, the recipe with its version and the uncertainty. A verdict other than "scored" is no result."""


def answer(function: Any, **arguments: Any) -> Any:
    """Turn the errors of the referee into answers that an assistant can read. Special numbers become text or null."""
    try:
        return json.loads(json.dumps(function(**arguments), default=str))
    except RefereeError as problem:
        return {"state": "refused", "reasons": [str(problem)]}


def server(desk: Desk) -> Any:
    """The desk behind the Model Context Protocol. Needs the package `mcp`."""
    try:
        from mcp.server.mcpserver import MCPServer
    except ImportError:
        raise UnsupportedError(
            "The library for the Model Context Protocol is missing.",
            advice='Install it: pip install "metareferee[assistant]"',
        ) from None
    s = MCPServer("MetaReferee", version=__version__, instructions=INSTRUCTIONS, log_level="WARNING")

    @s.tool(description=desk.list_tracks.__doc__)
    def list_tracks() -> dict[str, Any]:
        return dict(answer(desk.list_tracks))

    @s.tool(description=desk.validate_design.__doc__)
    def validate_design(design: dict[str, Any], printer: str = "none") -> dict[str, Any]:
        return dict(answer(desk.validate_design, design=design, printer=printer))

    @s.tool(description=desk.textbook_design.__doc__)
    def textbook_design(name: str, density: float) -> dict[str, Any]:
        return dict(answer(desk.textbook_design, name=name, density=density))

    @s.tool(description=desk.get_targets.__doc__)
    def get_targets(name: str = "", target: str = "") -> dict[str, Any]:
        return dict(answer(desk.get_targets, name=name, target=target))

    @s.tool(description=desk.estimate_cost.__doc__)
    def estimate_cost(design: dict[str, Any], track: str, material: str = "", quick: bool = True) -> dict[str, Any]:
        return dict(answer(desk.estimate_cost, design=design, track=track, material=material, quick=quick))

    @s.tool(description=desk.score_design.__doc__)
    def score_design(
        design: dict[str, Any], track: str, material: str = "", quick: bool = True, max_minutes: float = 10.0
    ) -> dict[str, Any]:
        return dict(answer(desk.score_design, design=design, track=track, material=material, quick=quick, max_minutes=max_minutes))  # fmt: skip

    @s.tool(description=desk.get_card.__doc__)
    def get_card(job: str, with_curve: bool = False) -> dict[str, Any]:
        return dict(answer(desk.get_card, job=job, with_curve=with_curve))

    @s.tool(description=desk.compare_designs.__doc__)
    def compare_designs(jobs: list[str]) -> dict[str, Any]:
        return dict(answer(desk.compare_designs, jobs=jobs))

    @s.tool(description=desk.explain_failure.__doc__)
    def explain_failure(job: str) -> dict[str, Any]:
        return dict(answer(desk.explain_failure, job=job))

    return s


__all__ = ["TOOLS", "TRACKS", "Desk", "answer", "built_in", "server"]
