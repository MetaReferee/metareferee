"""Write the crushing test of a lattice in space as an input file for the free solver CalculiX.

    metareferee export lattice.json --to calculix --out lattice.inp

The file holds the small bricks of the referee, with one more node in the middle of every side, because such bricks bend
well. The cell repeats in all directions: equations tie each border to the opposite one. One extra point carries the
stretch of the block in the three directions. Its third direction is pressed down, and the other two are free. Parts
that touch each other are not noticed, so the curve only holds until then.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design
from metareferee.engines.interface import Support
from metareferee.engines.native.bodies import SolidCrushing, body_mesh, thinnest_part
from metareferee.engines.native.shells import waviness
from metareferee.errors import RefereeError, UnsupportedError
from metareferee.exchange import numbers, plastic_words, solve, title_of
from metareferee.geometry.bricks import BrickMesh

SIDES = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]])
"""The twelve sides of a brick, in the order in which CalculiX lists the nodes in their middles."""


@dataclass(frozen=True)
class SpaceModel:
    """Bricks, and the rules that tie the borders of the block together.

    nodes: positions in millimetres. bricks: eight corners and twelve middle nodes each.
    ties: for each extra node its number, the node that it copies, and how many blocks it lies further on (x, y, z).
    """

    name: str
    nodes: np.ndarray
    bricks: np.ndarray
    ties: np.ndarray
    size: np.ndarray
    material: Material
    strain: float


def space_model(
    design: Design, material: Material, recipe: Recipe | None = None, *, strain: float | None = None, **options: Any
) -> SpaceModel:
    """Build the model of a crushing test. options replace settings of the recipe, such as cells=[1, 1, 1]."""
    recipe = recipe or Recipe.load("crush-solids-3d")
    rules = {**recipe.settings, **options}
    support: Support = SolidCrushing().supports(design, recipe)
    if not support.ok:
        raise UnsupportedError(support.reason, source=design.name)
    if rules.get("support", "periodic") == "plates":
        raise UnsupportedError("In space, only a block that repeats can be exported so far.", source=design.name)
    if not material.hardening:
        raise UnsupportedError("Only plastic materials can be exported so far.", source=material.name)
    mesh, flaw = body_mesh(design, rules.pop("bricks", rules["bricks_across_wall"][-1]), rules), rules["flaw"]
    wavy = flaw["share_of_wall"] * thinnest_part(design) * waviness(mesh.nodes, mesh.size, flaw["seed"])
    nodes, bricks, ties = _spread(mesh, mesh.nodes + wavy)
    return SpaceModel(design.name, nodes, bricks, ties, mesh.size, material, float(strain or rules["strain"]))


def _spread(mesh: BrickMesh, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Put a node in the middle of every side, and give a node of its own to everything beyond the border."""
    one, two = mesh.bricks[:, SIDES[:, 0]].ravel(), mesh.bricks[:, SIDES[:, 1]].ravel()
    at, to = mesh.shift[:, SIDES[:, 0]].reshape(-1, 3), mesh.shift[:, SIDES[:, 1]].reshape(-1, 3)
    turn = one > two  # a side has the same name in all its bricks
    one, two = np.where(turn, two, one), np.where(turn, one, two)
    at, to = np.where(turn[:, None], to, at), np.where(turn[:, None], at, to)
    place = np.minimum(at, to)
    names = np.column_stack([one, two, at - place, to - place]).astype(int)
    lines, which = np.unique(names, axis=0, return_inverse=True)
    middle = (x[lines[:, 0]] + x[lines[:, 1]] + (lines[:, 2:5] + lines[:, 5:]) * mesh.size) / 2
    nodes = np.concatenate([x, middle])
    node = np.concatenate([mesh.bricks, len(x) + which.reshape(-1, 12)], 1).ravel()
    shift = np.concatenate([mesh.shift, place.reshape(-1, 12, 3)], 1).reshape(-1, 3).astype(int)
    far = shift.any(1)
    extra, which = np.unique(np.column_stack([node, shift])[far], axis=0, return_inverse=True)
    node[far] = len(nodes) + which.ravel()
    ties = np.column_stack([len(nodes) + np.arange(len(extra)), extra])
    return np.concatenate([nodes, nodes[extra[:, 0]] + extra[:, 1:] * mesh.size]), node.reshape(-1, 20), ties


def calculix_space(m: SpaceModel, *, first: float = 0.002, largest: float = 0.005) -> str:
    """Input file for CalculiX. first, largest: size of the first and the largest load step, as shares of the test."""
    stretch = len(m.nodes) + 1
    out = ["*HEADING", title_of(m.name, f"a cell in space that repeats, squeezed by {m.strain:.0%}")]
    out += ["*NODE, NSET=NALL"]
    out += [f"{k + 1}, {x:.10g}, {y:.10g}, {z:.10g}" for k, (x, y, z) in enumerate(m.nodes)]
    out += [f"{stretch}, {', '.join(f'{1.2 * v:.6g}' for v in m.size)}", "*ELEMENT, TYPE=C3D20R, ELSET=CELL"]
    for e, brick in enumerate(m.bricks + 1):
        out += [f"{e + 1}, {', '.join(map(str, brick[:15]))},", ", ".join(map(str, brick[15:]))]
    out += [*plastic_words(m.material), "*SOLID SECTION, ELSET=CELL, MATERIAL=SOLID"]
    for new, old, *steps in m.ties:
        for d, step in enumerate(steps, 1):
            last = f", {stretch}, {d}, {-step}" if step else ""
            out += ["*EQUATION", "3" if step else "2", f"{new + 1}, {d}, 1, {old + 1}, {d}, -1{last}"]
    # CalculiX gives no force for a point without elements, so the forces on the upper border are added up
    out += [f"*NSET, NSET=STRETCH\n{stretch}", "*NSET, NSET=UP", numbers(m.ties[m.ties[:, 4] > 0, 0] + 1)]
    out += ["*STEP, NLGEOM, INC=20000", "*STATIC", f"{first:g}, 1., 1e-7, {largest:g}"]
    out += ["*BOUNDARY", "1, 1, 3", f"{stretch}, 3, 3, {-m.strain * m.size[2]:.10g}"]
    out += ["*NODE PRINT, NSET=STRETCH, FREQUENCY=1", "U", "*NODE PRINT, NSET=UP, FREQUENCY=1, TOTALS=ONLY", "RF"]
    return "\n".join([*out, "*END STEP"]) + "\n"


def crush_with_calculix(
    m: SpaceModel, *, program: str = "ccx", seconds: float = 3600, **steps: Any
) -> dict[str, np.ndarray]:
    """Calculate the model with CalculiX, if it is installed. Returns strain, stress and the change of both widths."""
    text, message = solve(calculix_space(m, **steps), program, seconds)
    moves, forces, what = [], [], ""
    for line in text.splitlines():
        words = line.split()
        if "displacements" in line or "total force" in line:
            what = "move" if "displacements" in line else "force"
        elif what == "move" and len(words) == 4:
            moves.append([float(w) for w in words[1:]])
        elif what == "force" and len(words) == 3:
            forces.append(float(words[2]))
    count = min(len(moves), len(forces))
    if not count:
        raise RefereeError(f"CalculiX gave no result. {message[-400:]}", source=m.name)
    move = np.vstack([np.zeros(3), moves[:count]]) / m.size
    force = np.concatenate([[0.0], forces[:count]])
    return {
        "strain": -move[:, 2],
        "stress_MPa": -force / float(m.size[0] * m.size[1]),
        "side_strain": move[:, 0],
        "side_strain_2": move[:, 1],
    }
