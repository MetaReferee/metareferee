"""A small, safe reader for surface equations such as `1.25*cos(x)*sin(y) + 0.5*cos(2*z) - 0.1`.

Submitted equations are never passed to eval, sympy or any other general evaluator, because such a
text could run code. This reader accepts only numbers, x, y, z, sin, cos, +, -, * and brackets.
Anything else is an error.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from metareferee.errors import FileError

MAX_LENGTH = 4000
MAX_PARTS = 500
MAX_DEPTH = 50

_TOKEN = re.compile(r"\s*(?:(\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)|(sin|cos|x|y|z)|([-+*()]))")
_AXES = {"x": 0, "y": 1, "z": 2}

Node = tuple
"""("number", v), ("axis", i), ("neg", a), ("sin", a), ("cos", a), ("+", a, b), ("-", a, b) or ("*", a, b)"""


def _tokens(text: str) -> list[str]:
    if len(text) > MAX_LENGTH:
        raise FileError(f"The equation has {len(text)} characters and the limit is {MAX_LENGTH}.", source="equation")
    out, at = [], 0
    stripped = text.rstrip()
    while at < len(stripped):
        m = _TOKEN.match(stripped, at)
        if not m or not m.group(0).strip():
            raise FileError(
                f"The equation contains something that is not allowed at position {at + 1}: "
                f"'{stripped[at : at + 12]}'.",
                source="equation",
                advice="Use only numbers, x, y, z, sin, cos, +, -, * and brackets.",
            )
        out.append(m.group(0).strip())
        at = m.end()
    if len(out) > MAX_PARTS:
        raise FileError(f"The equation has {len(out)} parts and the limit is {MAX_PARTS}.", source="equation")
    return out


class _Reader:
    """Turns the list of parts into a tree. Each method handles one level of priority."""

    def __init__(self, tokens: list[str]) -> None:
        self.tokens, self.at, self.depth = tokens, 0, 0

    def peek(self) -> str:
        return self.tokens[self.at] if self.at < len(self.tokens) else ""

    def take(self, wanted: str = "") -> str:
        token = self.peek()
        if not token or (wanted and token != wanted):
            raise FileError(
                f"The equation is incomplete: '{wanted or 'a value'}' was expected at part {self.at + 1}, "
                f"but '{token or 'the end'}' was found.",
                source="equation",
            )
        self.at += 1
        return token

    def sum(self) -> Node:
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise FileError(f"The equation has more than {MAX_DEPTH} nested brackets.", source="equation")
        left = self.product()
        while self.peek() in ("+", "-"):
            sign = self.take()
            left = (sign, left, self.product())
        self.depth -= 1
        return left

    def product(self) -> Node:
        left = self.signed()
        while self.peek() == "*":
            self.take()
            left = ("*", left, self.signed())
        return left

    def signed(self) -> Node:
        negative = False
        while self.peek() in ("+", "-"):
            negative ^= self.take() == "-"
        value = self.value()
        return ("neg", value) if negative else value

    def value(self) -> Node:
        token = self.take()
        if token == "(":
            inside = self.sum()
            self.take(")")
            return inside
        if token in ("sin", "cos"):
            self.take("(")
            inside = self.sum()
            self.take(")")
            return (token, inside)
        if token in _AXES:
            return ("axis", _AXES[token])
        if token[0].isdigit() or token[0] == ".":
            number = float(token)
            if not np.isfinite(number):
                raise FileError(f"The number '{token}' is too large.", source="equation")
            return ("number", number)
        raise FileError(f"The equation cannot have '{token}' at part {self.at}.", source="equation")


def _value(node: Node, at: tuple[np.ndarray, ...]) -> np.ndarray:
    kind = node[0]
    if kind == "number":
        return np.asarray(node[1])
    if kind == "axis":
        return at[node[1]]
    a = _value(node[1], at)
    if kind == "neg":
        return -a
    if kind == "sin":
        return np.sin(a)
    if kind == "cos":
        return np.cos(a)
    b = _value(node[2], at)
    return a + b if kind == "+" else a - b if kind == "-" else a * b


def _slope(node: Node, at: tuple[np.ndarray, ...], axis: int) -> np.ndarray:
    """Exact derivative, by the usual rules for sums, products, sine and cosine."""
    kind = node[0]
    if kind == "number":
        return np.asarray(0.0)
    if kind == "axis":
        return np.asarray(1.0 if node[1] == axis else 0.0)
    da = _slope(node[1], at, axis)
    if kind == "neg":
        return -da
    if kind == "sin":
        return np.cos(_value(node[1], at)) * da
    if kind == "cos":
        return -np.sin(_value(node[1], at)) * da
    db = _slope(node[2], at, axis)
    if kind == "+":
        return da + db
    if kind == "-":
        return da - db
    return da * _value(node[2], at) + _value(node[1], at) * db


@dataclass(frozen=True)
class Equation:
    text: str
    tree: Node

    @classmethod
    def parse(cls, text: str) -> Equation:
        reader = _Reader(_tokens(text))
        if not reader.tokens:
            raise FileError("The equation is empty.", source="equation")
        tree = reader.sum()
        if reader.peek():
            raise FileError(
                f"The equation has something left over after part {reader.at}: '{reader.peek()}'.",
                source="equation",
                advice="Check the brackets and the * signs.",
            )
        return cls(text.strip(), tree)

    def value(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.asarray(_value(self.tree, (x, y, z)), float)

    def gradient(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        at = (np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
        return tuple(np.asarray(_slope(self.tree, at, a), float) for a in range(3))  # type: ignore[return-value]

    def repeats(self) -> bool:
        """Does the value come back after one full turn (2 pi) in x, y and z?"""
        rng = np.random.default_rng(7)
        p = rng.uniform(0, 2 * np.pi, (3, 64))
        here = self.value(*p)
        scale = max(1.0, float(np.abs(here).max()))
        for axis in range(3):
            q = p.copy()
            q[axis] += 2 * np.pi
            if np.abs(self.value(*q) - here).max() > 1e-9 * scale:
                return False
        return True
