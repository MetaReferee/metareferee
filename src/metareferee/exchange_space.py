"""Write the crushing test of a lattice in space as an input file for the free solver CalculiX.

    metareferee export lattice.json --to calculix --out lattice.inp

Struts and thick parts become the small bricks of the referee, and a thin smooth wall becomes one layer of wedges on its
triangles. Every side gets one more node in its middle, because such elements bend well. The cell repeats in all
directions: equations tie each border to the opposite one. One extra point carries the stretch of the block in the three
directions. Its third direction is pressed down, and the other two are free. Parts that touch each other are not
noticed, so the curve only holds until then.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Surface
from metareferee.engines.native.bodies import SolidCrushing, body_mesh, thinnest_part
from metareferee.engines.native.shells import waviness
from metareferee.engines.native.walls import ShellCrushing, wall_mesh
from metareferee.errors import RefereeError, UnsupportedError
from metareferee.exchange import numbers, plastic_words, solve, title_of
from metareferee.geometry.shells import ShellMesh

BRICK = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4], [0, 4], [1, 5], [2, 6], [3, 7]])
WEDGE = np.array([[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 3], [0, 3], [1, 4], [2, 5]])
"""The sides of both elements, in the order in which CalculiX lists the nodes in their middles."""
KINDS = {20: "C3D20R", 15: "C3D15"}


@dataclass(frozen=True)
class SpaceModel:
    """Bricks or wedges, and the rules that tie the borders of the block together.

    nodes: positions in millimetres. elements: first the corners, then the middle nodes: 8 + 12 or 6 + 9.
    ties: for each extra node its number, the node that it copies, and how many blocks it lies further on (x, y, z).
    """

    name: str
    nodes: np.ndarray
    elements: np.ndarray
    ties: np.ndarray
    size: np.ndarray
    material: Material
    strain: float


def space_model(
    design: Design, material: Material, recipe: Recipe | None = None, *, strain: float | None = None, **options: Any
) -> SpaceModel:
    """Build the model of a crushing test. options replace settings of the recipe, such as cells=[1, 1, 1].

    recipe: crush-shells-3d for a smooth wall, and crush-solids-3d for all others, if nothing else is said.
    """
    recipe = recipe or Recipe.load("crush-shells-3d" if isinstance(design.shape, Surface) else "crush-solids-3d")
    rules, thin = {**recipe.settings, **options}, recipe.settings["engine"] == "shell-crush"
    support = (ShellCrushing() if thin else SolidCrushing()).supports(design, recipe)
    if not support.ok:
        raise UnsupportedError(support.reason, source=design.name)
    if rules.get("support", "periodic") == "plates":
        raise UnsupportedError("In space, only a block that repeats can be exported so far.", source=design.name)
    if not material.hardening:
        raise UnsupportedError("Only plastic materials can be exported so far.", source=material.name)
    flaw = rules["flaw"]
    if thin:
        assert isinstance(design.shape, Surface)
        wall = wall_mesh(design, rules.pop("coarseness", rules["triangle_over_thickness"][-1]), rules)
        thick = design.shape.wall_mm
        x = wall.nodes + flaw["share_of_wall"] * thick * waviness(wall.nodes, wall.size, flaw["seed"])
        x, corners, shift = _two_faces(wall, x, thick)
        size, sides = wall.size, WEDGE
    else:
        mesh = body_mesh(design, rules.pop("bricks", rules["bricks_across_wall"][-1]), rules)
        x = mesh.nodes + flaw["share_of_wall"] * thinnest_part(design) * waviness(mesh.nodes, mesh.size, flaw["seed"])
        corners, shift, size, sides = mesh.bricks, mesh.shift, mesh.size, BRICK
    nodes, elements, ties = _spread(x, corners, shift, size, sides)
    return SpaceModel(design.name, nodes, elements, ties, size, material, float(strain or rules["strain"]))


def _two_faces(wall: ShellMesh, x: np.ndarray, thick: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One wedge for each triangle of a wall. Its corners lie half a thickness below and above the middle surface."""
    at, count = x[wall.triangles] + wall.shift * wall.size, len(x)
    normal = np.cross(at[:, 1] - at[:, 0], at[:, 2] - at[:, 0])
    up = np.stack([np.bincount(wall.triangles.ravel(), np.repeat(normal[:, d], 3), count) for d in range(3)], 1)
    up /= np.linalg.norm(up, axis=1)[:, None]
    # the triangles around a node lean a little, so the wall would become thinner than it should be
    lean = np.einsum("ekd,ed->ek", up[wall.triangles], normal / np.linalg.norm(normal, axis=1)[:, None])
    lean = np.bincount(wall.triangles.ravel(), lean.ravel(), count) / np.bincount(
        wall.triangles.ravel(), minlength=count
    )
    half = 0.5 * thick * up / lean[:, None]
    corners = np.concatenate([wall.triangles, wall.triangles + count], 1)
    a, b, c, d, e, f = np.moveaxis(np.concatenate([at - half[wall.triangles], at + half[wall.triangles]], 1), 1, 0)
    if min(float(np.einsum("ei,ei->e", np.cross(q - p, r - p), d + e + f - a - b - c).min())
           for p, q, r in ((a, b, c), (d, e, f))) <= 0:  # fmt: skip
        raise UnsupportedError("The wall is too thick for one layer of wedges.", advice="Use crush-solids-3d.")
    return np.concatenate([x - half, x + half]), corners, np.concatenate([wall.shift, wall.shift], 1)


def _spread(
    x: np.ndarray, corners: np.ndarray, shift: np.ndarray, size: np.ndarray, sides: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Put a node in the middle of every side, and give a node of its own to everything beyond the border.

    Every element moves to the copy of the block in which none of its corners lies before the border. So all forces
    between a block and the next one act on the nodes that lie one block further on.
    """
    shift = shift - shift.min(1, keepdims=True)
    one, two = corners[:, sides[:, 0]].ravel(), corners[:, sides[:, 1]].ravel()
    at, to = shift[:, sides[:, 0]].reshape(-1, 3), shift[:, sides[:, 1]].reshape(-1, 3)
    turn = one > two  # a side has the same name in all its elements
    one, two = np.where(turn, two, one), np.where(turn, one, two)
    at, to = np.where(turn[:, None], to, at), np.where(turn[:, None], at, to)
    place = np.minimum(at, to)
    names = np.column_stack([one, two, at - place, to - place]).astype(int)
    lines, which = np.unique(names, axis=0, return_inverse=True)
    middle = (x[lines[:, 0]] + x[lines[:, 1]] + (lines[:, 2:5] + lines[:, 5:]) * size) / 2
    nodes = np.concatenate([x, middle])
    node = np.concatenate([corners, len(x) + which.reshape(-1, len(sides))], 1)
    moved = np.concatenate([shift, place.reshape(-1, len(sides), 3)], 1).reshape(-1, 3).astype(int)
    all_nodes, far = node.ravel(), moved.any(1)
    extra, which = np.unique(np.column_stack([all_nodes, moved])[far], axis=0, return_inverse=True)
    all_nodes[far] = len(nodes) + which.ravel()
    ties = np.column_stack([len(nodes) + np.arange(len(extra)), extra])
    return np.concatenate([nodes, nodes[extra[:, 0]] + extra[:, 1:] * size]), all_nodes.reshape(node.shape), ties


def calculix_space(m: SpaceModel, *, first: float = 0.002, largest: float = 0.005) -> str:
    """Input file for CalculiX. first, largest: size of the first and the largest load step, as shares of the test."""
    stretch = len(m.nodes) + 1
    out = ["*HEADING", title_of(m.name, f"a cell in space that repeats, squeezed by {m.strain:.0%}")]
    out += ["*NODE, NSET=NALL"]
    out += [f"{k + 1}, {x:.10g}, {y:.10g}, {z:.10g}" for k, (x, y, z) in enumerate(m.nodes)]
    out += [f"{stretch}, {', '.join(f'{1.2 * v:.6g}' for v in m.size)}"]
    out += [f"*ELEMENT, TYPE={KINDS[m.elements.shape[1]]}, ELSET=CELL"]
    for e, some in enumerate(m.elements + 1):
        words = [str(v) for v in (e + 1, *some)]
        out += [", ".join(words[:16]) + "," * (len(words) > 16)] + [", ".join(words[16:])] * (len(words) > 16)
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
