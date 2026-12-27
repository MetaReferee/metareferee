"""A teacher for programs that learn to propose cells: it looks at a proposal and answers with a reward.

    from metareferee.teacher import Teacher

    teacher = Teacher("mr-2d-dev")                    # wanted curves of a built-in set
    lesson = teacher.judge("cell-012", picture)       # a square picture that repeats, True is solid
    lesson.reward                                     # 1: exactly the wanted curve, 0: useless
    teacher.spent                                     # how many proposals were judged at each level

A program that learns by trial and error needs thousands of answers, and the official test is far too slow for that. So
there are three levels. "instant" asks the fast guesser and takes about half a second. "rough" crushes the cell very
roughly and corrects the curve, in about ten seconds. "official" is the real test, which takes from half an hour to many
hours. A reward of the first two levels is a guess and never a score. A program can also learn to please the guesser
instead of the referee, so check its best proposals with the official test.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from metareferee.checks import check_design
from metareferee.core.cards_in import TargetSet
from metareferee.core.design import Design, Grid, cube
from metareferee.errors import RefereeError
from metareferee.guess import guess
from metareferee.metrics.curves import curve_error
from metareferee.tracks.target import run_target

LEVELS = ("instant", "rough", "official")


@dataclass(frozen=True)
class Lesson:
    """The answer to one proposal."""

    reward: float
    """1 minus the curve error, and at least 0. An invalid cell gets 0."""
    error: float | None
    """The distance to the wanted curve, or nothing if there is no curve."""
    reason: str = ""
    """Why there is no curve."""
    strain: np.ndarray = field(default_factory=lambda: np.zeros(0))
    stress_MPa: np.ndarray = field(default_factory=lambda: np.zeros(0))


class Teacher:
    """Judges plane cells against the wanted curves of a set."""

    def __init__(self, targets: str | TargetSet, level: str = "instant") -> None:
        if level not in LEVELS:
            raise RefereeError(f"There is no level called '{level}'.", advice=f"Known: {', '.join(LEVELS)}.")
        self.targets = targets if isinstance(targets, TargetSet) else TargetSet.load(targets)
        self.level = level
        self.spent = dict.fromkeys(LEVELS, 0)
        self.seconds = 0.0

    @property
    def names(self) -> list[str]:
        """The names of all wanted curves."""
        return list(self.targets.curves)

    def wanted(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Strain and stress of one wanted curve."""
        return self.targets.strain, self.targets.curves[name]

    @staticmethod
    def drawn(solid: np.ndarray) -> Design:
        """A picture as a square cell. The load runs along the second direction of the picture."""
        return Design("proposal", Grid(np.asarray(solid, bool)), cube(10.0, 2), load_direction=(0.0, 1.0))

    def judge(self, name: str, cell: Design | np.ndarray, level: str | None = None) -> Lesson:
        """How close does this cell come to the wanted curve? Broken cells get no error message, but a reward of 0."""
        level, began = level or self.level, time.perf_counter()
        if name not in self.targets.curves or level not in LEVELS:
            raise RefereeError(f"There is no wanted curve '{name}' or no level '{level}'.", source=self.targets.name)
        self.spent[level] += 1
        try:
            design = cell if isinstance(cell, Design) else self.drawn(cell)
            report = check_design(design)
            if not report.ok:
                return Lesson(0.0, None, report.reasons[0])
            if level == "official":
                card, _ = run_target(design, self.targets, name)
                if not card.results:
                    return Lesson(0.0, None, (card.reasons or ["The test gave no result."])[0])
                error, strain, stress = (card.results[k] for k in ("curve_error", "strain", "stress_MPa"))
            else:
                g = guess(design, level)
                strain, stress = g.strain, g.stress_MPa
                error = curve_error(np.interp(self.targets.strain, strain, stress), self.targets.curves[name])
        except RefereeError as problem:
            return Lesson(0.0, None, str(problem))
        finally:
            self.seconds += time.perf_counter() - began
        return Lesson(float(max(0.0, 1.0 - error)), float(error), "", np.asarray(strain), np.asarray(stress))
