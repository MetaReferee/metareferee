"""The only door between the main package and any solver.

A new solver needs three functions: `supports` says whether it can do a job, `run` does the job, and
`self_test` proves that it passes the reference cases. Solvers never change a design.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design
from metareferee.core.result import RawResult


@dataclass(frozen=True)
class Support:
    """Can the engine do this job? If not, `reason` says why in plain words."""

    ok: bool
    reason: str = ""


@dataclass(frozen=True)
class Budget:
    """Limits for one run. None means no limit."""

    seconds: float | None = None
    memory_GB: float | None = None


@dataclass(frozen=True)
class CaseResult:
    """One reference case: the value that came out, the value that is right, and the allowed difference."""

    name: str
    value: float
    expected: float
    limit: float

    @property
    def error(self) -> float:
        return abs(self.value - self.expected) / (abs(self.expected) if self.expected else 1.0)

    @property
    def ok(self) -> bool:
        return self.error <= self.limit


@runtime_checkable
class Engine(Protocol):
    name: str
    version: str

    def supports(self, design: Design, recipe: Recipe) -> Support: ...

    def run(
        self, design: Design, recipe: Recipe, material: Material, budget: Budget | None = None, **options: Any
    ) -> RawResult: ...

    def self_test(self) -> list[CaseResult]: ...


_REGISTRY: dict[str, Callable[[], Engine]] = {}


def register(name: str, factory: Callable[[], Engine]) -> None:
    _REGISTRY[name] = factory


def get_engine(name: str) -> Engine:
    """Look up an engine by name. Engines of other packages announce themselves through entry points."""
    from importlib import metadata

    from metareferee.errors import UnsupportedError

    if name not in _REGISTRY:
        for entry in metadata.entry_points(group="metareferee.engines"):
            if entry.name == name:
                _REGISTRY[name] = entry.load()
                break
    if name not in _REGISTRY:
        known = sorted(set(_REGISTRY) | {e.name for e in metadata.entry_points(group="metareferee.engines")})
        raise UnsupportedError(f"There is no engine called '{name}'.", advice=f"Installed engines: {', '.join(known)}.")
    return _REGISTRY[name]()
