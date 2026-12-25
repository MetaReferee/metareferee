"""Replica R2: do our crushing curves of thin smooth walls agree with those of the DiffuMeta study?

    python validation/shell_metamaterials.py look DATA.json                   what the published file holds
    python validation/shell_metamaterials.py pick DATA.json designs.txt       choose designs by a fixed rule

The study: L. Zheng, S. Kumar and D. M. Kochmann, "DiffuMeta: algebraic language models for inverse design of
metamaterials via diffusion transformers" (https://doi.org/10.1038/s42256-026-01218-8). The data are in the archive of
ETH Zurich (https://doi.org/10.3929/ethz-b-000746797, licence CC BY 4.0). They hold 23,534 surface equations, the stress
at eleven strains when one cell is squeezed by 30% between two plates, and the stiffness.

The paper names the shape, the mesh, the plates and the friction, but not everything about the plastic. So the unknown
numbers must be found with some of the designs, and other designs show whether they are right. The two groups are chosen
before anything is calculated.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

import numpy as np

STRAIN = np.array([1.57, 3.14, 5.49, 9.41, 14.9, 16.5, 20.4, 22.7, 26.7, 28.2, 30.0]) / 100
"""The strains of the published stresses. The curve begins at zero."""
SIZE_MM, DENSITY = 10.0, 0.1
TERMS = (
    "cos(x) sin(x) cos(y) sin(y) cos(z) sin(z) cos(2*x) cos(2*y) cos(2*z) sin(2*x) sin(2*y) sin(2*z) cos(x)*cos(y) "
    "cos(x)*sin(y) cos(x)*cos(z) cos(x)*sin(z) cos(y)*cos(z) cos(y)*sin(z) sin(x)*cos(y) sin(x)*sin(y) sin(y)*sin(z) "
    "sin(y)*cos(z) sin(x)*cos(z) sin(x)*sin(z) cos(x)*cos(y)*cos(z) sin(x)*sin(y)*sin(z) cos(x)*cos(x) cos(y)*cos(y) "
    "cos(z)*cos(z) sin(x)*sin(x) sin(y)*sin(y) sin(z)*sin(z)"
).split()
WORDS = ["", ".", "*", "-", "+", *TERMS, *"0123456789"]
"""The published file writes each equation as a row of numbers. This is what they mean, in the order of the authors' own
program (https://github.com/li-zhengz/DiffuMeta, licence MIT)."""


def equation(numbers: list[int]) -> str:
    """The text of a surface equation. The surface lies where it is zero. One cell is one full turn of x, y and z."""
    return "".join(WORDS[int(k)] for k in numbers).replace("[", "").lstrip("+")


def load(path: pathlib.Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def look(a: argparse.Namespace) -> None:
    for name, values in load(a.data).items():
        try:
            table = np.array(values, float)
        except (TypeError, ValueError):
            print(name, type(values).__name__, str(values)[:300])
            continue
        print(name, table.shape, f"from {np.nanmin(table):.6g} to {np.nanmax(table):.6g}")
        for row in table.reshape(len(table), -1)[:3] if table.ndim else []:
            print("   ", np.array2string(row[:24], precision=5, max_line_width=400))


def pick(a: argparse.Namespace) -> None:
    """Every design has the same chance. The first ones serve to find the unknown numbers, the others are the test."""
    data = load(a.data)
    rows = np.random.default_rng(a.seed).permutation(len(data["tokens"]))[: a.fit + a.test]
    with a.out.open("w", encoding="utf-8") as f:
        for k, row in enumerate(rows):
            entry = {"part": "fit" if k < a.fit else "test", "row": int(row), "equation": equation(data["tokens"][row])}
            for name in ("control_points_stress", "stiffness", "moduli"):
                if name in data:
                    entry[name] = [float(f"{v:.6g}") for v in np.ravel(data[name][row])]
            print("DESIGN " + json.dumps(entry))
            f.write(json.dumps(entry) + "\n")


def main(arguments: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(required=True)
    c = commands.add_parser("look")
    c.add_argument("data", type=pathlib.Path)
    c.set_defaults(act=look)
    c = commands.add_parser("pick")
    c.add_argument("data", type=pathlib.Path)
    c.add_argument("out", type=pathlib.Path)
    c.add_argument("--fit", type=int, default=40)
    c.add_argument("--test", type=int, default=100)
    c.add_argument("--seed", type=int, default=20261225)
    c.set_defaults(act=pick)
    a = p.parse_args(arguments)
    a.act(a)


if __name__ == "__main__":
    main()
