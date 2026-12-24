"""Compare stress-strain curves.

Curves are engineering values with compression counted as positive. They are compared at evenly spaced
strain points, so that a solver that writes more points gains no weight.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from metareferee.errors import RefereeError

POINTS = 101


def resample(strain: np.ndarray, stress: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Straight-line values of a curve at given strains. The curve must cover all of them."""
    strain, stress = np.asarray(strain, float), np.asarray(stress, float)
    if len(strain) < 2 or len(strain) != len(stress) or (np.diff(strain) < 0).any():
        raise RefereeError("A curve needs at least two points and a strain that never falls.", source="curve")
    slack = 1e-9 * max(1.0, abs(float(strain[-1])))
    if at.min() < strain[0] - slack or at.max() > strain[-1] + slack:
        raise RefereeError(
            f"The curve covers strains from {strain[0]:.4g} to {strain[-1]:.4g}, but values from "
            f"{at.min():.4g} to {at.max():.4g} are needed.",
            source="curve",
        )
    return np.asarray(np.interp(at, strain, stress))


def grid(end: float, points: int = POINTS) -> np.ndarray:
    return np.linspace(0.0, end, points)


def curve_error(stress: np.ndarray, target: np.ndarray) -> float:
    """Distance between two curves, relative to the size of the target: 0 is perfect, 1 is as bad as no stress at all.

    e = sqrt( sum (s - s*)^2 / sum s*^2 ). The VideoMetamaterials project uses the same formula under the name NRMSE.
    """
    stress, target = np.asarray(stress, float), np.asarray(target, float)
    size = float((target**2).sum())
    if size == 0:
        raise RefereeError("The target curve is zero everywhere.", source="target")
    return float(np.sqrt(((stress - target) ** 2).sum() / size))


def shape_error(stress: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """The error after the best rescaling of the simulated curve, and the scale factor itself."""
    stress, target = np.asarray(stress, float), np.asarray(target, float)
    size = float((stress**2).sum())
    if size == 0:
        return 1.0, 0.0
    scale = float((stress * target).sum()) / size
    return curve_error(scale * stress, target), scale


def overlap(stress: np.ndarray, target: np.ndarray) -> float:
    """Shared area under two curves divided by the joint area, as in the GraphMetaMat project (Jaccard index)."""
    a, b = np.maximum(np.asarray(stress, float), 0), np.maximum(np.asarray(target, float), 0)
    joint = float(np.maximum(a, b).sum())
    return float(np.minimum(a, b).sum()) / joint if joint else 1.0


def mean_absolute(stress: np.ndarray, target: np.ndarray) -> float:
    """Average distance in megapascals."""
    return float(np.abs(np.asarray(stress, float) - np.asarray(target, float)).mean())


@dataclass(frozen=True)
class Summary:
    """The errors of one method over all targets. Failed designs count as an error of 1."""

    capped: float
    median: float
    share_below_10_percent: float
    targets: int
    failed: int


def summarise(errors: list[float | None]) -> Summary:
    """None stands for a design that was invalid, unprintable or could not be simulated."""
    if not errors:
        raise RefereeError("There are no results to summarise.", source="errors")
    failed = sum(e is None or not np.isfinite(e) for e in errors)
    e = np.array([1.0 if v is None or not np.isfinite(v) else v for v in errors])
    capped = np.minimum(e, 1.0)
    return Summary(float(capped.mean()), float(np.median(capped)), float((e < 0.10).mean()), len(e), failed)
