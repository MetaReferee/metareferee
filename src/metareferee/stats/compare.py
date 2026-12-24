"""Compare methods fairly. Each target counts as one observation, not each design."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from metareferee.errors import RefereeError

SAMPLES = 10_000


def _draws(n: int, samples: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, (samples, n))


def mean_range(
    errors: np.ndarray, *, samples: int = SAMPLES, seed: int = 20260101, level: float = 0.95
) -> tuple[float, float]:
    """Range of the average that other, equally good sets of targets would have given."""
    e = np.asarray(errors, float)
    if len(e) < 2:
        raise RefereeError("At least two targets are needed for a range.", source="errors")
    means = e[_draws(len(e), samples, seed)].mean(1)
    low, high = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)


@dataclass(frozen=True)
class Difference:
    """Average error of A minus average error of B on the same targets. Below zero means that A is better."""

    value: float
    low: float
    high: float
    p: float

    @property
    def tied(self) -> bool:
        return self.low <= 0 <= self.high


def paired_difference(
    a: np.ndarray, b: np.ndarray, *, samples: int = SAMPLES, seed: int = 20260101, level: float = 0.95
) -> Difference:
    """Resample the targets, always taking both methods together."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or a.ndim != 1 or len(a) < 2:
        raise RefereeError("Both methods need results on the same targets, and at least two of them.", source="errors")
    d = a - b
    means = d[_draws(len(d), samples, seed)].mean(1)
    low, high = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
    tail = min((means <= 0).mean(), (means >= 0).mean())
    return Difference(float(d.mean()), float(low), float(high), float(min(1.0, max(2 * tail, 2 / samples))))


def holm(p: np.ndarray, level: float = 0.05) -> np.ndarray:
    """Which findings survive when many pairs are compared at once? (S. Holm, 1979)"""
    p = np.asarray(p, float)
    order = np.argsort(p)
    out = np.zeros(len(p), bool)
    for k, i in enumerate(order):
        if p[i] > level / (len(p) - k):
            break
        out[i] = True
    return out


@dataclass(frozen=True)
class Rank:
    method: str
    average: float
    low: float
    high: float
    best_rank: int
    worst_rank: int


def rank_methods(
    errors: dict[str, np.ndarray], *, samples: int = SAMPLES, seed: int = 20260101, level: float = 0.95
) -> list[Rank]:
    """Order methods by average error and give each a range of ranks.

    A method can only be ahead of another one when their paired difference survives the Holm correction.
    """
    names = sorted(errors, key=lambda n: float(np.mean(errors[n])))
    pairs = [(i, j) for i in range(len(names)) for j in range(i + 1, len(names))]
    found = [
        paired_difference(errors[names[i]], errors[names[j]], samples=samples, seed=seed, level=level) for i, j in pairs
    ]
    clear = holm(np.array([f.p for f in found]), 1 - level) if pairs else np.zeros(0, bool)
    ahead = np.zeros((len(names), len(names)), bool)
    for (i, j), c, f in zip(pairs, clear, found):
        if c and not f.tied:
            ahead[i, j] = True
    out = []
    for i, name in enumerate(names):
        low, high = mean_range(errors[name], samples=samples, seed=seed, level=level)
        out.append(
            Rank(
                name,
                float(np.mean(errors[name])),
                low,
                high,
                1 + int(ahead[:, i].sum()),
                len(names) - int(ahead[i].sum()),
            )
        )
    return out


def targets_needed(spread: float, difference: float, *, power: float = 0.8, level: float = 0.95) -> int:
    """How many targets are needed to see a given difference? `spread` is the typical spread of paired differences."""
    if spread <= 0 or difference <= 0:
        raise RefereeError("Spread and difference must be above zero.", source="targets_needed")
    z = stats.norm.ppf((1 + level) / 2) + stats.norm.ppf(power)
    return int(np.ceil((z * spread / difference) ** 2))
