"""Checks that run before any simulation."""

from __future__ import annotations

from metareferee.checks.copies import Library, check_copy
from metareferee.checks.printability import check_printability
from metareferee.checks.report import Finding, Report
from metareferee.checks.validity import check_validity
from metareferee.core.cards_in import Printer
from metareferee.core.design import Design

__all__ = ["Finding", "Library", "Report", "check_copy", "check_design", "check_printability", "check_validity"]


def check_design(
    design: Design, printer: Printer | None = None, library: Library | None = None, *, grid: int = 64
) -> Report:
    """Run all checks and return one list of findings."""
    report = check_validity(design, grid=grid)
    if printer is not None and printer.name != "none" and report.ok:
        report.findings += check_printability(design, printer, grid=grid).findings
    if report.ok:
        report.findings += check_copy(design, library).findings
    return report
