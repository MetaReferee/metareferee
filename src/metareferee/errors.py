"""Errors that tell the user what went wrong, where, and what to try next."""

from __future__ import annotations


class RefereeError(Exception):
    """A problem that a user can fix.

    problem: what went wrong, in one sentence.
    source:  the file, field or object that caused it.
    advice:  what to try next.
    """

    def __init__(self, problem: str, *, source: str = "", advice: str = "") -> None:
        self.problem, self.source, self.advice = problem, source, advice
        parts = [problem]
        if source:
            parts.append(f"Where: {source}")
        if advice:
            parts.append(f"What to try: {advice}")
        super().__init__("\n".join(parts))


class FileError(RefereeError):
    """A file is missing, too large, unsafe or not in the expected format."""


class DesignError(RefereeError):
    """A design is described in a way that makes no sense, such as a strut to a missing node."""


class UnsupportedError(RefereeError):
    """The request is understood, but this version cannot do it."""
