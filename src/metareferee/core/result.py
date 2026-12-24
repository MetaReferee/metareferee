"""What an engine returns. Nothing is rounded, removed or judged here."""

from __future__ import annotations

import functools
import json
import os
import pathlib
import platform
import sys
from dataclasses import dataclass, field
from importlib import metadata
from typing import Any

import numpy as np

from metareferee import __version__
from metareferee.core.design import read_json
from metareferee.core.encoding import pack_array, unpack_array
from metareferee.core.schema import check_schema

OUTCOMES = ("completed", "stopped_early", "failed", "unsupported")


@functools.cache
def environment() -> dict[str, str]:
    """The computer and the versions behind a result, so that somebody else can repeat it."""
    out = {
        "metareferee": __version__,
        "python": platform.python_version(),
        "system": platform.platform(),
        "processor": _processor(),
        "cores": str(os.cpu_count()),
    }
    for package in ("numpy", "scipy", "warp-lang"):
        try:
            out[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            out[package] = "not installed"
    return out


def _processor() -> str:
    if sys.platform.startswith("linux"):
        try:
            for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


@dataclass
class RawResult:
    """Everything that one engine found out about one design.

    history holds equally long lists over time, such as strain, stress_MPa and the energies.
    stiffness_MPa is the matrix of a small-deformation test, in the order 11, 22, 33, 23, 13, 12.
    """

    design: str
    recipe: str
    engine: str
    engine_version: str
    outcome: str
    reason: str = ""
    material: str = ""
    history: dict[str, np.ndarray] = field(default_factory=dict)
    stiffness_MPa: np.ndarray | None = None
    final_shape: dict[str, np.ndarray] = field(default_factory=dict)
    health: dict[str, Any] = field(default_factory=dict)
    settings: dict[str, Any] = field(default_factory=dict)
    log: list[str] = field(default_factory=list)
    seconds: float = 0.0
    steps: int = 0
    environment: dict[str, str] = field(default_factory=lambda: dict(environment()))

    def __post_init__(self) -> None:
        if self.outcome not in OUTCOMES:
            raise ValueError(f"unknown outcome '{self.outcome}'")

    @property
    def ok(self) -> bool:
        return self.outcome == "completed"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema": "metareferee/result/1",
            "design": self.design,
            "recipe": self.recipe,
            "material": self.material,
            "engine": self.engine,
            "engine_version": self.engine_version,
            "outcome": self.outcome,
            "reason": self.reason,
            "history": {k: pack_array(np.asarray(v)) for k, v in self.history.items()},
            "final_shape": {k: pack_array(np.asarray(v)) for k, v in self.final_shape.items()},
            "health": self.health,
            "settings": self.settings,
            "environment": self.environment,
            "log": self.log,
            "seconds": self.seconds,
            "steps": self.steps,
        }
        if self.stiffness_MPa is not None:
            out["stiffness_MPa"] = np.asarray(self.stiffness_MPa).tolist()
        return out

    def save(self, path: str | pathlib.Path) -> None:
        pathlib.Path(path).write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | pathlib.Path) -> RawResult:
        data, source = read_json(path), str(path)
        check_schema("result", data, source=source)
        data.pop("schema")
        for name in ("history", "final_shape"):
            data[name] = {k: unpack_array(v, source=source) for k, v in data.get(name, {}).items()}
        if "stiffness_MPa" in data:
            data["stiffness_MPa"] = np.array(data["stiffness_MPa"], float)
        return cls(**data)
