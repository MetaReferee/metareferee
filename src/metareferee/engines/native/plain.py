"""Plain arrays in place of Warp, for computers on which Warp does not run, such as the Python inside a web browser.

Only arrays are kept here, under the names that Warp uses. No kernel can run, so the engine needs its C version.
"""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np


class Kind:
    """What one entry of an array is: a number, a vector or a matrix."""

    def __init__(self, base: type, *shape: int) -> None:
        self.base, self.shape = base, shape

    def __call__(self, *values: Any) -> Any:
        return np.array(values, self.base).reshape(self.shape) if self.shape else self.base(*values)


class array:
    """An array of such entries. `numpy()` gives the array itself and no copy, as in Warp."""

    def __init__(self, data: Any, dtype: Kind, device: str | None = None) -> None:
        self.data = np.array(data, dtype.base)

    def numpy(self) -> np.ndarray:
        return self.data

    def assign(self, values: Any) -> None:
        self.data[...] = values

    def fill_(self, value: float) -> None:
        self.data[...] = value

    def zero_(self) -> None:
        self.data[...] = 0


def zeros(shape: Any, dtype: Kind, device: str | None = None) -> array:
    lengths = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape)
    return array(np.zeros((*lengths, *dtype.shape)), dtype)


def _unchanged(thing: Any) -> Any:
    return thing


def launch(kernel: Callable[..., Any], **settings: Any) -> SimpleNamespace:
    """The engine prepares its kernels before it knows which version will run. They only fail when they are started."""

    def stop() -> None:
        raise RuntimeError(f"{kernel.__name__} needs Warp, which is not installed.")

    return SimpleNamespace(launch=stop)


float64, int32 = Kind(float), Kind(np.int32)
vec2d, vec3d, vec4d = Kind(float, 2), Kind(float, 3), Kind(float, 4)
vec2i, vec4i = Kind(np.int32, 2), Kind(np.int32, 4)
types = SimpleNamespace(
    vector=lambda length, dtype: Kind(dtype.base, length), matrix=lambda shape, dtype: Kind(dtype.base, *shape)
)
struct = func = kernel = _unchanged
config = SimpleNamespace()


def set_module_options(options: dict[str, Any]) -> None:
    """Warp would keep these options."""


def init() -> None:
    """There is nothing to start."""
