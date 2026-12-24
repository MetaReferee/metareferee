"""The small equation reader: right values, right slopes, and nothing but arithmetic."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from metareferee.errors import FileError
from metareferee.geometry.equations import Equation
from metareferee.readers.surfaces import NAMED, surface_design

expressions = st.recursive(
    st.one_of(st.sampled_from(["x", "y", "z"]), st.floats(0, 9, allow_nan=False).map(lambda v: f"{v:.3f}")),
    lambda inner: st.one_of(
        st.tuples(inner, st.sampled_from(["+", "-", "*"]), inner).map(lambda t: f"({t[0]}{t[1]}{t[2]})"),
        inner.map(lambda t: f"sin({t})"),
        inner.map(lambda t: f"cos({t})"),
        inner.map(lambda t: f"(-{t})"),
        st.tuples(inner, inner, inner).map(lambda t: f"{t[0]} - {t[1]} * {t[2]}"),
    ),
    max_leaves=8,
)


@given(expressions, st.tuples(*[st.floats(-3, 3)] * 3))
def test_values_and_slopes_match_python(text, at):
    """The test may use eval, because the test itself writes the text."""
    x, y, z = at
    names = {"__builtins__": {}, "sin": math.sin, "cos": math.cos}
    expected = eval(text, names, {"x": x, "y": y, "z": z})
    e = Equation.parse(text)
    assert e.value(*map(np.array, at)) == pytest.approx(expected, rel=1e-9, abs=1e-9)
    slope = e.gradient(*map(np.array, at))
    for axis in range(3):
        h = 1e-5
        up, down = list(at), list(at)
        up[axis] += h
        down[axis] -= h
        step = (e.value(*map(np.array, up)) - e.value(*map(np.array, down))) / (2 * h)
        size = max(1.0, abs(expected), *(abs(float(s)) for s in slope))
        assert float(slope[axis]) == pytest.approx(float(step), abs=1e-3 * size**3)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "x +",
        "* x",
        "sin x",
        "sin()",
        "(x",
        "x)",
        "2x",
        "x y",
        "x/2",
        "x**2",
        "exp(x)",
        "__import__('os')",
        "x; y",
        "lambda: x",
        "sinx",
        "cos(x",
        "1e999",
        "a",
        "x.real",
        "x[0]",
        "sin(x)cos(y)",
        "(" * 60 + "x" + ")" * 60,
        "+".join(["x"] * 400),
        "1" * 5000,
        "x=1",
        "\u00d7",
    ],
)
def test_everything_else_is_refused(text):
    with pytest.raises(FileError):
        Equation.parse(text)


def test_named_surfaces_repeat_and_reach_their_density():
    for name in NAMED:
        d = surface_design(name, density=0.12)
        assert Equation.parse(d.shape.equation).repeats()
        from metareferee.geometry.raster import relative_density

        assert relative_density(d, 64) == pytest.approx(0.12, abs=0.01)


def test_surfaces_that_do_not_repeat_are_refused():
    for text in ("cos(0.5*x) + cos(y)", "x + cos(y)", "cos(1.01*x)"):
        assert not Equation.parse(text).repeats()
        with pytest.raises(Exception, match="repeat"):
            surface_design(text, density=0.1)
