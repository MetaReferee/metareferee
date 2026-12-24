"""One finding per check. A failed check never deletes a design; it explains why no score is possible."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

PASS, WARN, FAIL, SKIP = "pass", "warning", "fail", "not checked"


@dataclass(frozen=True)
class Finding:
    check: str
    verdict: str
    message: str
    value: float | None = None
    unit: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"check": self.check, "verdict": self.verdict, "message": self.message}
        if self.value is not None:
            out |= {"value": float(self.value), "unit": self.unit}
        return out


@dataclass
class Report:
    findings: list[Finding] = field(default_factory=list)

    def add(self, check: str, verdict: str, message: str, value: float | None = None, unit: str = "") -> None:
        self.findings.append(Finding(check, verdict, message, value, unit))

    @property
    def ok(self) -> bool:
        """True when no check failed. Warnings are shown but do not stop a design."""
        return all(f.verdict != FAIL for f in self.findings)

    @property
    def reasons(self) -> list[str]:
        return [f.message for f in self.findings if f.verdict == FAIL]

    def __getitem__(self, check: str) -> Finding:
        for f in self.findings:
            if f.check == check:
                return f
        raise KeyError(check)

    def to_list(self) -> list[dict[str, Any]]:
        return [f.to_dict() for f in self.findings]
