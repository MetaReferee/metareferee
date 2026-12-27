"""Write the crushing test of a plane cell as an input file for other solvers.

    metareferee export cell.json --to abaqus --out cell.inp

People trust a result more when their own program confirms it. The file holds the same mesh, flaw, material and loading
as the test of the referee, so nothing has to be drawn again. Three formats exist:

    calculix   the free solver CalculiX. The files are tried with this program in `verification/third_solver.py`.
    abaqus     the solver Abaqus/Standard. CalculiX reads most of the same words, but we do not own Abaqus itself.
    lsdyna     the solver LS-DYNA, only for a cell between two plates. We could not try this file at all.

The product names belong to their owners, who have nothing to do with this project.

A cell that repeats is held together by equations: the right side moves like the left side plus the stretch of the cell.
Walls that touch across the border of the cell do not feel each other there, so such a curve only holds until then.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import tempfile
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design
from metareferee.engines.native.engine import cell_mesh, upright
from metareferee.errors import RefereeError, UnsupportedError
from metareferee.geometry.quads import QuadMesh

SOLVERS = ("calculix", "abaqus", "lsdyna")
DENSITY = 1.2e-9
"""Tonnes per cubic millimetre, a usual value for hard plastics. It only matters in LS-DYNA, which takes time steps."""


@dataclass(frozen=True)
class Model:
    """A mesh in which every corner has its own node, and the rules that tie the borders of the cell together.

    ties: for each extra node its number, the node that it copies, and how many cells it lies further on.
    """

    name: str
    nodes: np.ndarray
    quads: np.ndarray
    ties: np.ndarray
    size: np.ndarray
    plates: bool
    bottom: np.ndarray
    top: np.ndarray
    edges: np.ndarray
    material: Material
    strain: float
    friction: float


def model_of(
    design: Design, material: Material, recipe: Recipe | None = None, *, strain: float | None = None, **options: Any
) -> Model:
    """Build the model of a crushing test.

    options replace settings of the recipe, for example cells=[1, 1], across=6 or support="plates".
    """
    recipe = recipe or Recipe.load("crush-cell-2d")
    if design.dim != 2:
        raise UnsupportedError("Only plane cells can be exported so far.", source=design.name)
    if not material.hardening:
        raise UnsupportedError("Only plastic materials can be exported so far.", source=material.name)
    rules = {**recipe.settings, **options}
    across = rules.pop("across", rules["elements_across_wall"][-1])
    mesh, _ = cell_mesh(upright(design), rules, across, material)
    nodes, quads, ties = _spread(mesh)
    height, low, high = mesh.size[1], np.zeros(len(nodes), bool), np.zeros(len(nodes), bool)
    if mesh.plates:
        low, high = nodes[:, 1] < 1e-9 * height, nodes[:, 1] > (1 - 1e-9) * height
    return Model(
        design.name, nodes, quads, ties, mesh.size, mesh.plates, low, high, _free_edges(quads, len(mesh.nodes), ties),
        material, float(strain or rules["strain"]), float(rules["friction"]),
    )  # fmt: skip


def _spread(mesh: QuadMesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Give a node of its own to every corner that lies in a neighbouring cell."""
    quads, extra, nodes = mesh.quads.copy(), {}, list(mesh.nodes)
    ties = []
    for e, k in np.argwhere(mesh.shift.any(axis=2)):
        node, (sx, sy) = int(mesh.quads[e, k]), (int(v) for v in mesh.shift[e, k])
        key = (node, sx, sy)
        if key not in extra:
            extra[key] = len(nodes)
            nodes.append(mesh.nodes[node] + np.array([sx, sy]) * mesh.size)
            ties.append((extra[key], node, sx, sy))
        quads[e, k] = extra[key]
    return np.array(nodes), quads, np.array(ties, int).reshape(-1, 4)


def _free_edges(quads: np.ndarray, own: int, ties: np.ndarray) -> np.ndarray:
    """Element and side (1 to 4) of every edge that belongs to the surface and not to the border of the cell."""
    original = np.arange(quads.max() + 1)
    original[ties[:, 0]] = ties[:, 1]
    a, b = original[quads], original[np.roll(quads, -1, 1)]
    pairs = np.sort(np.stack([a, b], -1).reshape(-1, 2), axis=1)
    _, where, count = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
    single = count[where.ravel()].reshape(-1, 4) == 1
    return np.argwhere(single) + np.array([0, 1])


def numbers(values: Any, per_line: int = 12) -> str:
    """A long list of whole numbers in short lines."""
    text = [str(int(v)) for v in values]
    return ",\n".join(", ".join(text[k : k + per_line]) for k in range(0, len(text), per_line))


def title_of(name: str, kind: str) -> str:
    """One line without special characters."""
    return f"{re.sub('[^A-Za-z0-9 .,_-]', ' ', name)}: {kind}. MetaReferee"


def _title(m: Model) -> str:
    kind = "between two plates" if m.plates else "that repeats in both directions"
    return title_of(m.name, f"a plane cell {kind}, squeezed by {m.strain:.0%}")


def plastic_words(solid: Material) -> list[str]:
    """The law of a plastic in the words of Abaqus, which CalculiX reads too."""
    rows = [f"{s:.6g}, {p:.8g}" for s, p in solid.hardening]
    return ["*MATERIAL, NAME=SOLID", "*ELASTIC", f"{solid.youngs_MPa:.8g}, {solid.poisson:.6g}", "*PLASTIC", *rows]


def abaqus(m: Model) -> str:
    """Input file for Abaqus/Standard: plane strain, large movements, permanent bending, and contact between plates."""
    count = len(m.nodes)
    side, load = count + 1, count + 2  # two points that carry the stretch of the cell
    out = ["*HEADING", _title(m), "** Millimetres, newtons and MPa. The sheet is 1 mm thick and keeps its thickness.",
           f"** Stress: force on node {load} (RF2) divided by {m.size[0]:.10g}. "
           f"Strain: its movement divided by {m.size[1]:.10g}.", "*NODE"]  # fmt: skip
    out += [f"{k + 1}, {x:.10g}, {y:.10g}" for k, (x, y) in enumerate(m.nodes)]
    out += [f"{side}, {1.5 * m.size[0]:.6g}, 0.", f"{load}, 0., {1.2 * m.size[1]:.6g}"]
    out += ["*ELEMENT, TYPE=CPE4R, ELSET=CELL"]
    out += [f"{e + 1}, " + ", ".join(str(n + 1) for n in q) for e, q in enumerate(m.quads)]
    out += ["*SOLID SECTION, ELSET=CELL, MATERIAL=SOLID", "1.,", *plastic_words(m.material)]
    out += _equations(m, side, load)
    out += [f"*NSET, NSET=LOAD\n{load}", f"*NSET, NSET=SIDE\n{side}"]
    if m.plates:
        out += ["*SURFACE, NAME=WALLS, TYPE=ELEMENT"] + [f"{e + 1}, S{s}" for e, s in m.edges]
        out += ["*SURFACE INTERACTION, NAME=TOUCH", "*FRICTION", f"{m.friction:g}",
                "*CONTACT PAIR, INTERACTION=TOUCH, TYPE=SURFACE TO SURFACE", "WALLS,"]  # fmt: skip
    out += ["*STEP, NLGEOM=YES, INC=10000", "*STATIC, STABILIZE=0.0002, ALLSDTOL=0.05", "0.002, 1., 1e-9, 0.005"]
    out += ["*BOUNDARY", *_boundary(m, side, load)]
    out += ["*OUTPUT, FIELD, NUMBER INTERVAL=60", "*NODE OUTPUT", "U", "*ELEMENT OUTPUT", "S, PEEQ"]
    out += ["*OUTPUT, HISTORY, FREQUENCY=1", "*NODE OUTPUT, NSET=LOAD", "U2, RF2", "*END STEP"]
    return "\n".join(out) + "\n"


def _equations(m: Model, side: int, load: int) -> list[str]:
    """Tie the borders of the cell, and the upper plate, to the two extra points."""
    out = []
    for new, old, sx, sy in m.ties:
        first = [(new + 1, 1, 1.0), (old + 1, 1, -1.0)] + ([(side, 1, -float(sx))] if sx else [])
        second = [(new + 1, 2, 1.0), (old + 1, 2, -1.0)] + ([(load, 2, -float(sy))] if sy else [])
        for terms in (first, second):
            out += ["*EQUATION", str(len(terms)), ", ".join(f"{n}, {d}, {c:g}" for n, d, c in terms)]
    held = set(m.ties[:, 0].tolist())  # an extra node on the plate already follows its original
    for n in np.flatnonzero(m.top):
        if int(n) not in held:
            out += ["*EQUATION", "2", f"{n + 1}, 2, 1, {load}, 2, -1"]
    return out


def _boundary(m: Model, side: int, load: int) -> list[str]:
    out = [f"{side}, 2, 2", f"{load}, 1, 1", f"{load}, 2, 2, {-m.strain * m.size[1]:.10g}"]
    held = set(m.ties[:, 0].tolist())
    if m.plates:  # both ends are glued to their plates, so they cannot slide
        out += [f"{n + 1}, 1, 2" for n in np.flatnonzero(m.bottom) if int(n) not in held]
        out += [f"{n + 1}, 1, 1" for n in np.flatnonzero(m.top) if int(n) not in held]
        if len(m.ties):
            out += [f"{side}, 1, 1"]
    else:
        out += ["1, 1, 2"]
    return out


def _with_middles(m: Model) -> tuple[Model, np.ndarray]:
    """Put a node in the middle of every side of every element. Returns the numbers of the four middle nodes too."""
    count = len(m.nodes)
    own, shift = np.arange(count), np.zeros((count, 2), int)
    own[m.ties[:, 0]], shift[m.ties[:, 0]] = m.ties[:, 1], m.ties[:, 2:]
    known: dict[tuple[int, ...], dict[tuple[int, int], int]] = {}
    nodes, ties = [*m.nodes], [*m.ties.tolist()]
    middle = np.zeros((len(m.quads), 4), int)
    for e, quad in enumerate(m.quads):
        for k in range(4):
            a, b = int(quad[k]), int(quad[(k + 1) % 4])
            if (own[a], *shift[a]) > (own[b], *shift[b]):
                a, b = b, a
            # the same side can also belong to an element in a neighbouring cell
            places = known.setdefault((int(own[a]), int(own[b]), *(shift[b] - shift[a]).tolist()), {})
            here = (int(shift[a][0]), int(shift[a][1]))
            if here not in places:
                if places:
                    there, first = next(iter(places.items()))
                    ties.append([len(nodes), first, here[0] - there[0], here[1] - there[1]])
                places[here] = len(nodes)
                nodes.append((m.nodes[a] + m.nodes[b]) / 2)
            middle[e, k] = places[here]
    x = np.array(nodes)
    low, high = np.zeros(len(x), bool), np.zeros(len(x), bool)
    if m.plates:
        low, high = x[:, 1] < 1e-9 * m.size[1], x[:, 1] > (1 - 1e-9) * m.size[1]
    return replace(m, nodes=x, ties=np.array(ties, int).reshape(-1, 4), bottom=low, top=high), middle


def calculix(m: Model, *, first: float = 0.002, largest: float = 0.005, bricks: str = "C3D20R") -> str:
    """Input file for CalculiX: one layer of bricks that keeps its thickness. Contact is left out.

    first, largest: size of the first and of the largest load step, as a share of the whole test.
    bricks: C3D20R has a node in the middle of each side and bends well. The simpler C3D8 is far too stiff when a thin
    wall bends and yields, and C3D8I loses its strength when it is squeezed a lot, see docs/guides/other-solvers.md.
    """
    corners, thick, middle = len(m.nodes), float(np.sqrt(np.median(_areas(m)))), None
    if bricks == "C3D20R":
        m, middle = _with_middles(m)
    flat = len(m.nodes)
    layers = [np.arange(flat), np.arange(flat)] + ([np.arange(corners)] if middle is not None else [])
    count = flat  # the second layer begins behind the first one, and the nodes between both follow at the end
    total = sum(len(some) for some in layers)
    side, load = total + 1, total + 2
    out, number = ["*HEADING", _title(m), "*NODE, NSET=NALL"], 0
    for some, height in zip(layers, (0.0, thick, 0.5 * thick)):
        for x, y in m.nodes[some]:
            number += 1
            out.append(f"{number}, {x:.10g}, {y:.10g}, {height:.10g}")
    out += [f"{side}, {1.5 * m.size[0]:.6g}, 0., 0.", f"{load}, 0., {1.2 * m.size[1]:.6g}, 0."]
    out += [f"*ELEMENT, TYPE={bricks}, ELSET=CELL"]
    for e, q in enumerate(m.quads):
        all_nodes = [*q, *(q + count)]
        if middle is not None:
            all_nodes += [*middle[e], *(middle[e] + count), *(q + 2 * count)]
        words = [str(e + 1), *(str(n + 1) for n in all_nodes)]
        out += [
            ", ".join(words[:16]) + ("," if len(words) > 16 else ""),
            *([", ".join(words[16:])] if words[16:] else []),
        ]
    out += [*plastic_words(m.material), "*SOLID SECTION, ELSET=CELL, MATERIAL=SOLID"]
    between = m.ties[(m.ties[:, :2] < corners).all(1)] + np.array([2 * count, 2 * count, 0, 0])
    ties = [m.ties, m.ties + np.array([count, count, 0, 0])] + ([between] if middle is not None else [])

    def whole(values: np.ndarray) -> np.ndarray:
        return np.concatenate([values[some] for some in layers])

    both = replace(m, nodes=whole(m.nodes), ties=np.concatenate(ties), bottom=whole(m.bottom), top=whole(m.top))
    out += _equations(both, side, load)
    out += [f"*NSET, NSET=LOAD\n{load}", f"*NSET, NSET=SIDE\n{side}", f"*NSET, NSET=FLAT, GENERATE\n1, {total}, 1"]
    fixed = _boundary(both, side, load)
    if not m.plates:
        fixed += [f"{1 + count}, 1, 2"]
    out += ["*STEP, NLGEOM, INC=20000", "*STATIC", f"{first:g}, 1., 1e-7, {largest:g}"]
    out += ["*BOUNDARY", "FLAT, 3, 3", f"{side}, 3, 3", f"{load}, 3, 3", *fixed]
    # CalculiX gives no force for a point without elements, so the forces on the upper border are added up
    up = np.flatnonzero(both.top) if m.plates else both.ties[both.ties[:, 3] > 0, 0]
    step = out.index("*STEP, NLGEOM, INC=20000")
    out[step:step] = ["*NSET, NSET=UP", numbers(np.unique(up) + 1)]
    out += ["*NODE PRINT, NSET=LOAD, FREQUENCY=1", "U", "*NODE PRINT, NSET=UP, FREQUENCY=1, TOTALS=ONLY", "RF"]
    out += ["*NODE PRINT, NSET=SIDE, FREQUENCY=1", "U", "*END STEP"]
    return f"** The layer is {thick:.10g} mm thick.\n" + "\n".join(out) + "\n"


def _areas(m: Model) -> np.ndarray:
    x = m.nodes[m.quads]
    d1, d2 = x[:, 2] - x[:, 0], x[:, 3] - x[:, 1]
    return np.asarray(0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]))


def lsdyna(m: Model) -> str:
    """Keyword file for LS-DYNA: a cell between two plates, with contact and friction."""
    if not m.plates or len(m.ties):
        raise UnsupportedError(
            "The file for LS-DYNA only works for a part between two plates that does not repeat sideways.",
            advice="Use --support plates and a design with empty space on its left and right side.",
        )
    seconds = m.strain / 20.0  # a slow test compared with the vibrations of the walls
    curve = [f"{p:20.10g}{s:20.10g}" for s, p in m.material.hardening]
    out = ["*KEYWORD", "*TITLE", _title(m)[:80], "$ Tonnes, millimetres, seconds, newtons and MPa.",
           "$ This file was never tried in LS-DYNA, because the project does not own it. Tell us what to change.",
           "*CONTROL_TERMINATION", f"{seconds:10.4g}", "*CONTROL_TIMESTEP", f"{0.0:10.3g}{0.8:10.3g}",
           "*DATABASE_NODFOR", f"{seconds / 500:10.4g}", "*DATABASE_NODAL_FORCE_GROUP", f"{2:10d}",
           "*DATABASE_BINARY_D3PLOT", f"{seconds / 60:10.4g}",
           "*PART", "cell", f"{1:10d}{1:10d}{1:10d}", "*SECTION_SHELL", f"{1:10d}{13:10d}{1.0:10.3g}{4:10d}",
           f"{1.0:10.3g}{1.0:10.3g}{1.0:10.3g}{1.0:10.3g}",
           "*MAT_PIECEWISE_LINEAR_PLASTICITY",
           f"{1:10d}{DENSITY:10.3g}{m.material.youngs_MPa:10.6g}{m.material.poisson:10.4g}",
           f"{0.0:10.3g}{0.0:10.3g}{1:10d}", "", "",
           "*DEFINE_CURVE", f"{1:10d}", *curve,
           "*DEFINE_CURVE", f"{2:10d}", f"{0.0:20.10g}{0.0:20.10g}",
           f"{seconds:20.10g}{-m.strain * m.size[1]:20.10g}"]  # fmt: skip
    out += ["*NODE"] + [f"{k + 1:8d}{x:16.8g}{y:16.8g}{0.0:16.8g}" for k, (x, y) in enumerate(m.nodes)]
    out += ["*ELEMENT_SHELL"] + [f"{e + 1:8d}{1:8d}" + "".join(f"{n + 1:8d}" for n in q) for e, q in enumerate(m.quads)]
    for number, chosen in ((1, m.bottom), (2, m.top)):
        out += ["*SET_NODE_LIST", f"{number:10d}"]
        nodes = np.flatnonzero(chosen) + 1
        out += ["".join(f"{n:10d}" for n in nodes[k : k + 8]) for k in range(0, len(nodes), 8)]
    out += ["*BOUNDARY_SPC_SET", f"{1:10d}{0:10d}{1:10d}{1:10d}{1:10d}{1:10d}{1:10d}{1:10d}",
            "*BOUNDARY_SPC_SET", f"{2:10d}{0:10d}{1:10d}{0:10d}{1:10d}{1:10d}{1:10d}{1:10d}",
            "*BOUNDARY_PRESCRIBED_MOTION_SET", f"{2:10d}{2:10d}{2:10d}{2:10d}{1.0:10.3g}",
            "*CONTACT_2D_AUTOMATIC_SINGLE_SURFACE", f"{0:10d}{0:10d}{1.0:10.3g}{m.friction:10.3g}{m.friction:10.3g}",
            "", "*END"]  # fmt: skip
    return "\n".join(out) + "\n"


def write(m: Model, solver: str) -> str:
    if solver not in SOLVERS:
        raise UnsupportedError(f"There is no format called '{solver}'.", advice=f"Known: {', '.join(SOLVERS)}.")
    return {"calculix": calculix, "abaqus": abaqus, "lsdyna": lsdyna}[solver](m)


def solve(text: str, program: str, seconds: float) -> tuple[str, str]:
    """Let CalculiX calculate an input file. Returns its table of results, which may be empty, and its last words."""
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "cell.inp"
        path.write_text(text, encoding="ascii")
        try:
            done = subprocess.run([program, "cell"], cwd=folder, capture_output=True, text=True, timeout=seconds)
            message = done.stdout[-2000:]
        except FileNotFoundError:
            raise RefereeError("CalculiX is not installed.", advice="On Ubuntu: apt install calculix-ccx") from None
        except subprocess.TimeoutExpired:
            message = "The time limit was reached."
        result = path.with_suffix(".dat")
        return result.read_text(encoding="ascii", errors="replace") if result.exists() else "", message


def run_calculix(m: Model, *, program: str = "ccx", seconds: float = 3600, **steps: Any) -> dict[str, np.ndarray]:
    """Calculate the model with CalculiX, if it is installed. Returns strain, stress and the change of the width."""
    text = calculix(m, **steps)
    thick = float(text.split("thick")[0].split("is ")[-1].split(" mm")[0]) if "thick" in text else 1.0
    result, message = solve(text, program, seconds)
    table = _read_dat(result)
    if not table:
        raise RefereeError(f"CalculiX gave no result. {message[-400:]}", source=m.name)
    move, force, wide = (np.array(table[k]) for k in ("move", "force", "wide"))
    count = min(len(move), len(force), len(wide))
    zero = [0.0]
    return {
        "strain": np.concatenate([zero, -move[:count] / m.size[1]]),
        "stress_MPa": np.concatenate([zero, -force[:count] / (m.size[0] * thick)]),
        "side_strain": np.concatenate([zero, wide[:count] / m.size[0]]),
    }


def _read_dat(text: str) -> dict[str, list[float]]:
    """Movement and force of the two extra points from the result file of CalculiX."""
    out: dict[str, list[float]] = {"move": [], "force": [], "wide": []}
    what = ""
    for line in text.splitlines():
        words = line.split()
        if "displacements" in line:
            what = "wide" if "SIDE" in line else "move"
        elif "total force" in line:
            what = "force"
        elif len(words) == (3 if what == "force" else 4) and what:  # with or without the number of the point
            out[what].append(float(words[2] if what == "move" else words[1]))
    return out if out["move"] else {}
