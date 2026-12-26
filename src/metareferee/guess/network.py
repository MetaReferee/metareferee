"""A small network that reads the picture of a cell, written with numpy only.

It was trained with another library, see `training/fast_guesser`. Here it only has to be used, which needs no more than
a few multiplications. `tests/test_guess.py` compares both.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import erf

STEPS = (2, 2, 2, 1)
"""How far each filter moves between two places. 2 halves the size of the picture."""


def bend(x: np.ndarray) -> np.ndarray:
    """The bent line between two layers of the network (its usual name is GELU)."""
    return np.asarray(0.5 * x * (1 + erf(x / np.sqrt(2))))


def filtered(h: np.ndarray, weights: np.ndarray, offset: np.ndarray, step: int) -> np.ndarray:
    """One layer of filters. The picture repeats, so a filter at the border sees the other side."""
    n = weights.shape[0] // 2
    windows = sliding_window_view(np.pad(h, ((n, n), (n, n), (0, 0)), mode="wrap"), weights.shape[:2], axis=(0, 1))
    return np.asarray(np.einsum("ijcab,abcd->ijd", windows[::step, ::step], weights, optimize=True) + offset)


def network(w: Mapping[str, np.ndarray], picture: np.ndarray, numbers: np.ndarray) -> np.ndarray:
    """Answer of one copy of the network. Without filters, the picture is not used.

    picture: share of solid in each of 48 x 48 squares. numbers: the quick numbers, already scaled.
    """
    parts = []
    if "w0" in w:
        h = picture[..., None] - 0.45
        for k, step in enumerate(STEPS):
            h = bend(filtered(h, w[f"w{k}"], w[f"b{k}"], step))
        parts = [h.mean((0, 1)), h.max((0, 1))]
    h = np.concatenate([*parts, numbers])
    h = bend(h @ w["d0"] + w["e0"])
    h = bend(h @ w["d1"] + w["e1"])
    return np.asarray(h @ w["d2"] + w["e2"])


def difficulty(m: Mapping[str, np.ndarray], numbers: np.ndarray) -> float:
    """How far off is the guess for a cell with these numbers, compared with others? 0 is usual, 1 is more than usual.

    Three tiny networks learned it from the errors for cells that the large network had not seen.
    """
    found = []
    for k in sorted({n.split(".")[1] for n in m if n.startswith("hard.")}):
        s0, t0, s1, t1 = (m[f"hard.{k}.{n}"].astype(float) for n in ("s0", "t0", "s1", "t1"))
        found.append(float((bend(numbers @ s0 + t0) @ s1 + t1)[0]))
    return float(np.mean(found))


def smaller(solid: np.ndarray, pixels: int = 48) -> np.ndarray:
    """Share of solid in larger squares."""
    step = len(solid) // pixels
    return np.asarray(solid.reshape(pixels, step, pixels, step).mean((1, 3)), float)
