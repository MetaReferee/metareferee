"""Energy figures of a crushing curve.

The definitions follow the ideas of ISO 13314, the standard for pressing porous metals, in our own words. That
standard assumes a long level stretch from 20% to 40% strain. Many printed lattices close their holes earlier, so
a second plateau end is always calculated from the energy efficiency.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from metareferee.errors import RefereeError


@dataclass(frozen=True)
class EnergyFigures:
    """All stresses in MPa and all energies in MPa, which is the same as MJ per cubic metre. None means not reached."""

    plateau_MPa: float | None = None
    plateau_end: float | None = None
    energy_MPa: float | None = None
    energy_to_50_MPa: float | None = None
    efficiency: float | None = None
    first_peak_MPa: float | None = None
    first_peak_strain: float | None = None
    peak_ratio: float | None = None
    flatness: float | None = None
    second_end: float | None = None
    second_average_MPa: float | None = None
    useful_energy_MPa: float | None = None
    flags: list[str] = field(default_factory=list)


def _area(strain: np.ndarray, stress: np.ndarray, end: float) -> float:
    """Exact area below straight lines between the points, from zero to `end`."""
    keep = strain < end
    x = np.append(strain[keep], end)
    y = np.append(stress[keep], np.interp(end, strain, stress))
    return float(np.trapezoid(y, x))


def first_peak(strain: np.ndarray, stress: np.ndarray, drop: float = 0.02) -> tuple[float, float] | None:
    """The first maximum that is followed by a real drop of at least 2% of its height.

    The energy figures leave it out if it comes only after the end of the plateau.
    """
    best = 0
    for i in range(1, len(stress)):
        if stress[i] > stress[best]:
            best = i
        elif stress[best] > 0 and stress[i] < (1 - drop) * stress[best]:
            return float(strain[best]), float(stress[best])
    return None


def energy_figures(
    strain: np.ndarray, stress: np.ndarray, *, plateau: tuple[float, float] = (0.2, 0.4)
) -> EnergyFigures:
    x, y = np.asarray(strain, float), np.asarray(stress, float)
    if len(x) < 3 or len(x) != len(y) or (np.diff(x) < 0).any() or not np.isfinite([x, y]).all():
        raise RefereeError("A curve needs at least three points, and its strain must never fall.", source="curve")
    if x[0] > 0:
        x, y = np.concatenate([[0.0], x]), np.concatenate([[0.0], y])
    flags: list[str] = []
    out: dict[str, float | None] = {}

    peak = first_peak(x, y)
    if peak:
        out["first_peak_strain"], out["first_peak_MPa"] = peak

    # second plateau end: the strain up to which the part works most efficiently
    fine = np.unique(np.concatenate([x, np.linspace(0, x[-1], 2001)]))
    value = np.interp(fine, x, y)
    energy = np.concatenate([[0], np.cumsum(0.5 * (value[1:] + value[:-1]) * np.diff(fine))])
    ratio = np.divide(energy, value, out=np.zeros_like(energy), where=value > 1e-9 * max(value.max(), 1e-300))
    k = int(np.argmax(ratio))
    if 0 < k < len(fine) - 1:
        out["second_end"], out["second_average_MPa"] = float(fine[k]), float(energy[k] / fine[k])
        out["useful_energy_MPa"] = float(energy[k])
    else:
        flags.append("The efficiency still rises at the last point, so the second plateau end was not reached.")

    a, b = plateau
    if x[-1] < b - 1e-9:
        flags.append(f"The curve ends at a strain of {x[-1]:.3f}, before the end of the plateau window at {b:.2f}.")
        return EnergyFigures(**out, flags=flags)
    level = (_area(x, y, b) - _area(x, y, a)) / (b - a)
    out["plateau_MPa"] = level
    if level <= 0:
        flags.append("The average stress in the plateau window is not above zero.")
        return EnergyFigures(**out, flags=flags)
    inside = (fine >= a) & (fine <= b)
    out["flatness"] = float(np.sqrt(np.trapezoid((value[inside] - level) ** 2, fine[inside]) / (b - a)) / level)
    if peak:
        out["peak_ratio"] = peak[1] / level
    flatness = out["flatness"]
    if flatness is not None and flatness > 0.25:
        flags.append(
            "The stress changes by more than a quarter inside the plateau window, so there is no real plateau there."
        )
    second = out.get("second_end")
    if second is not None and second < a + 0.5 * (b - a):
        flags.append("The holes close before the middle of the plateau window. Use the second plateau end instead.")
    if x[-1] >= 0.5 - 1e-9:
        out["energy_to_50_MPa"] = _area(x, y, 0.5)
    end = _first_crossing(x, y, 1.3 * level, b)
    if end is None:
        flags.append("The stress never reaches 1.3 times the plateau stress after the plateau window.")
    else:
        w = _area(x, y, end)
        highest = max(float(y[x <= end].max(initial=0.0)), float(np.interp(end, x, y)))
        out |= {"plateau_end": end, "energy_MPa": w, "efficiency": w / (highest * end)}
        if peak and peak[0] > end:  # a drop after the holes have closed says nothing about the collapse
            for name in ("first_peak_strain", "first_peak_MPa", "peak_ratio"):
                del out[name]
    return EnergyFigures(**out, flags=flags)


def _first_crossing(x: np.ndarray, y: np.ndarray, level: float, after: float) -> float | None:
    """First strain after `after` at which a straight-line curve reaches a level."""
    if np.interp(after, x, y) >= level:
        return float(after)
    for i in range(1, len(x)):
        if x[i] > after and y[i] >= level:
            x0, y0 = (after, float(np.interp(after, x, y))) if x[i - 1] < after else (x[i - 1], y[i - 1])
            return float(x0 + (x[i] - x0) * (level - y0) / (y[i] - y0)) if y[i] > y0 else float(x[i])
    return None
