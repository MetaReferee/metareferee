"""Compare lattices made of bricks with an exact drawing of the same lattices.

    pip install gmsh                                                           (only for this check, GPL licence)
    python verification/exact_struts.py limits verification/exact_struts.json      the stiffness of the exact struts
    python verification/exact_struts.py table verification/exact_struts.json       how far our bricks are away from it
    python verification/exact_struts.py crush octet-20 kelvin-10            a crushing test, which needs the program ccx
    python verification/exact_struts.py report verification/exact_struts_lines.txt         a table of all crushing tests

Our bricks follow round struts only roughly, and the sharp lines where struts meet are the hardest places. So this check
uses a completely different way. The program Gmsh draws the struts exactly and fills them with curved tetrahedra. All
lattices here have mirror planes, so an eighth of the cell is enough: its borders stay flat, and nothing has to repeat.
"""

from __future__ import annotations

import argparse
import itertools
import json
import pathlib
import time
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Struts
from metareferee.engines.native.bodies import SolidCrushing, body_mesh
from metareferee.engines.native.lattice import first_buckling
from metareferee.engines.native.solids import SolidSettings
from metareferee.exchange import numbers, plastic_words, solve
from metareferee.geometry.bricks import BrickMesh, determinants, point_slopes
from metareferee.geometry.library import textbook
from metareferee.metrics.curves import curve_error

LATTICES = [f"{name}-{share}" for name in ("body-centred", "kelvin", "octet", "simple-cubic") for share in (10, 20)]
POISSON = 0.3


def design(name: str) -> Design:
    family, share = name.rsplit("-", 1)
    return textbook(family, density=int(share) / 100, cell_mm=1.0)


# ---- the exact struts ------------------------------------------------


def eighth(d: Design) -> tuple[np.ndarray, float]:
    """The middle lines of all struts that reach into an eighth of the cell, and their radius."""
    s = d.shape
    assert isinstance(s, Struts)
    radius, found = float(s.radius_mm[0]), {}
    if not np.allclose(s.radius_mm, radius):
        raise ValueError("All struts must have the same radius.")
    first, last = s.nodes_fraction[s.start], s.nodes_fraction[s.end] + s.shift
    middle = {tuple(m) for m in np.round((first + last) / 2 % 1, 6) % 1}
    for d_ in range(3):
        if {tuple(np.round(np.where(np.arange(3) == d_, -1, 1) * np.array(m) % 1, 6) % 1) for m in middle} != middle:
            raise ValueError("This lattice has no mirror planes, so an eighth of it is not enough.")
    for step in itertools.product((-1, 0, 1), repeat=3):
        for a, b in zip(first + step, last + step):
            line = a + np.linspace(0, 1, 80)[:, None] * (b - a)
            if np.linalg.norm(line - np.clip(line, 0, 0.5), axis=1).min() < 1.05 * radius:
                found[tuple(sorted((tuple(np.round(a, 6)), tuple(np.round(b, 6)))))] = (a, b)
    return np.array(list(found.values())), radius


def tetrahedra(lines: np.ndarray, radius: float, size: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Nodes, curved tetrahedra with ten nodes each, and the exact volume of an eighth of the cell."""
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        draw = gmsh.model.occ
        balls = {tuple(np.round(p, 6)) for line in lines for p in line}
        parts = [(3, draw.addCylinder(*a, *(b - a), radius)) for a, b in lines]
        parts += [(3, draw.addSphere(*p, radius)) for p in sorted(balls)]
        whole, _ = draw.fuse(parts[:1], parts[1:])
        out, _ = draw.intersect(whole, [(3, draw.addBox(0, 0, 0, 0.5, 0.5, 0.5))])
        draw.synchronize()
        for name, value in (("MeshSizeMax", size * radius), ("MeshSizeMin", size * radius / 4), ("ElementOrder", 2),
                            ("HighOrderOptimize", 1)):  # fmt: skip
            gmsh.option.setNumber(f"Mesh.{name}", value)
        gmsh.model.mesh.generate(3)
        tags, x, _ = gmsh.model.mesh.getNodes()
        kinds, _, nodes = gmsh.model.mesh.getElements(3)
        volume = sum(draw.getMass(*o) for o in out)
    finally:
        gmsh.finalize()
    place = np.zeros(int(tags.max()) + 1, int)
    place[tags.astype(int)] = np.arange(len(tags))
    all_nodes = place[np.asarray(nodes[list(kinds).index(11)]).astype(int)]
    used, all_nodes = np.unique(all_nodes, return_inverse=True)
    return x.reshape(-1, 3)[used], all_nodes.reshape(-1, 10), float(volume)


# ---- the stiffness of both -------------------------------------------


def law() -> np.ndarray:
    """Stress for each strain (xx yy zz yz xz xy) of a solid with a stiffness of 1."""
    shear = 1 / (2 + 2 * POISSON)
    out = np.diag([2 * shear] * 3 + [shear] * 3)
    out[:3, :3] += 2 * shear * POISSON / (1 - 2 * POISSON)
    return out


def strains(slope: np.ndarray) -> np.ndarray:
    """Strains for each movement of a node, from the slopes of the corner functions (element, direction, node)."""
    e, _, n = slope.shape
    out = np.zeros((e, 6, 3 * n))
    for row, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))):
        out[:, row, i::3] += slope[:, j]
        if i != j:
            out[:, row, j::3] += slope[:, i]
    return out


def solved(table: sp.csr_matrix, push: np.ndarray) -> np.ndarray:
    scale = sp.diags(1 / np.sqrt(table.diagonal()))
    found, failed = spl.cg(scale @ table @ scale, scale @ push, rtol=1e-8, maxiter=40000)
    if failed:
        raise ArithmeticError("The equations were not solved.")
    return np.asarray(scale @ found)


def assembled(parts: np.ndarray, nodes: np.ndarray, count: int) -> tuple[sp.csr_matrix, np.ndarray]:
    place = (3 * nodes[:, :, None] + np.arange(3)).reshape(len(nodes), -1)
    n = place.shape[1]
    rows, columns = np.repeat(place, n, 1).ravel(), np.tile(place, (1, n)).ravel()
    return sp.csr_matrix((parts.ravel(), (rows, columns)), (3 * count, 3 * count)), place


def stiffness_of_tetrahedra(x: np.ndarray, elements: np.ndarray) -> float:
    a, b = (5 - np.sqrt(5)) / 20, (5 + 3 * np.sqrt(5)) / 20
    parts = np.zeros((len(elements), 30, 30))
    corner = np.array([[-1, 1, 0, 0], [-1, 0, 1, 0], [-1, 0, 0, 1]], float)
    for r, s, t in ((a, a, a), (b, a, a), (a, b, a), (a, a, b)):
        share = np.array([1 - r - s - t, r, s, t])
        slope = np.zeros((3, 10))
        slope[:, :4] = corner * (4 * share - 1)
        for k, (i, j) in enumerate(((0, 1), (1, 2), (0, 2), (0, 3), (2, 3), (1, 3)), 4):
            slope[:, k] = 4 * (share[i] * corner[:, j] + share[j] * corner[:, i])
        turn = np.einsum("ka,eai->eki", slope, x[elements])
        now = strains(np.linalg.solve(turn, np.broadcast_to(slope, (len(elements), 3, 10))))
        parts += np.einsum("e,eki,kl,elj->eij", np.linalg.det(turn) / 24, now, law(), now, optimize=True)
    table, _ = assembled(parts, elements, len(x))
    # no node leaves its mirror plane, apart from the even strain of the whole cell
    even = np.stack([np.where(np.arange(3 * len(x)) % 3 == d, x.ravel(), 0) for d in range(3)], 1)
    free = np.flatnonzero((np.abs(x) > 1e-7).ravel() & (np.abs(x - 0.5) > 1e-7).ravel())
    ways = sp.hstack([sp.eye(3 * len(x), format="csr")[:, free], sp.csr_matrix(even[:, :2])], format="csr")
    push = table @ even[:, 2]
    move = ways @ solved((ways.T @ table @ ways).tocsr(), -(ways.T @ push)) + even[:, 2]
    return float(move @ (table @ move)) / 0.5**3


def stiffness_of_bricks(m: BrickMesh, average: float = SolidSettings.average) -> float:
    """The bricks work as in our engine: a large share of the volume change is averaged over each brick."""
    x, e = m.corners, len(m.bricks)
    volume = determinants(x)
    slope = np.stack([np.linalg.solve(np.einsum("da,eai->edi", p, x), np.broadcast_to(p, (e, 3, 8)))
                      for p in point_slopes()], 1)  # fmt: skip
    mean = np.einsum("eq,eqda->eda", volume, slope) / volume.sum(1)[:, None, None]
    parts, push, whole = np.zeros((e, 24, 24)), np.zeros((e, 24, 6)), law() * volume.sum()
    for q in range(8):
        now = strains(slope[:, q])
        now[:, :3] += (average / 3 * (mean - slope[:, q])).transpose(0, 2, 1).reshape(e, 1, 24)
        parts += np.einsum("e,eki,kl,elj->eij", volume[:, q], now, law(), now, optimize=True)
        push += np.einsum("e,eki,kl->eil", volume[:, q], now, law(), optimize=True)
    table, place = assembled(parts, m.bricks, len(m.nodes))
    force = np.zeros((len(m.nodes) * 3, 6))
    np.add.at(force, place, push)
    # the load runs along the last direction, and the sides are free: all other strains follow by themselves
    other = [0, 1, 3, 4, 5]
    side = sp.csr_matrix(force[:, other])
    both = sp.bmat([[table, side], [side.T, sp.csr_matrix(whole[np.ix_(other, other)])]], format="csr")
    load = -np.concatenate([force[:, 2], whole[other, 2]])
    return float(whole[2, 2] - load @ solved(both, load)) / float(m.size.prod())


def limits(a: argparse.Namespace) -> None:
    out: dict[str, Any] = {}
    for name in LATTICES:
        lines, radius = eighth(design(name))
        found = []
        for size in a.sizes:
            x, elements, volume = tetrahedra(lines, radius, size)
            found.append(stiffness_of_tetrahedra(x, elements))
            print(name, f"size {size}: {len(elements)} tetrahedra, stiffness {found[-1]:.6f}", flush=True)
        out[name] = {"solid_share": round(8 * volume, 6), "stiffness": [round(v, 7) for v in found]}
    out["sizes_over_radius"], out["poisson"] = a.sizes, POISSON
    a.file.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


def table(a: argparse.Namespace) -> None:
    exact = json.loads(a.file.read_text(encoding="utf-8"))
    rules = {**Recipe.load("crush-solids-3d").settings, "cells": [1, 1, 1], "bricks_along_cell": [2, 400],
             "flaw": {"seed": 1, "share_of_wall": 0.0}}  # fmt: skip
    print(
        "| Lattice | " + " | ".join(f"{n} bricks across" for n in a.across) + " |\n| --- |" + " --- |" * len(a.across)
    )
    for name in LATTICES:
        cells = []
        for across in a.across:
            m = body_mesh(design(name), across, rules)
            cells.append(f"{stiffness_of_bricks(m) / exact[name]['stiffness'][-1] - 1:+.1%}")
        print(f"| {name} | " + " | ".join(cells) + " |", flush=True)


# ---- a crushing test of both -----------------------------------------


def crushed_tetrahedra(name: str, size: float, strain: float, hours: float) -> dict[str, Any]:
    """The curve of CalculiX for the exact struts. Parts that would touch each other pass through each other there."""
    x, elements, volume = tetrahedra(*eighth(design(name)), size)
    faces = [np.flatnonzero(np.abs(x[:, d] - end) < 1e-7) + 1 for end in (0.0, 0.5) for d in range(3)]
    out = ["*HEADING", f"an eighth of {name}", "*NODE, NSET=NALL"]
    out += [f"{k + 1}, {p[0]:.10g}, {p[1]:.10g}, {p[2]:.10g}" for k, p in enumerate(x)]
    out += ["*ELEMENT, TYPE=C3D10, ELSET=CELL"]
    # Gmsh and CalculiX list the last two middle nodes in the opposite order
    out += [
        ", ".join(map(str, (e + 1, *some))) for e, some in enumerate(elements[:, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]] + 1)
    ]
    out += [*plastic_words(Material.load("house-plastic-1")), "*SOLID SECTION, ELSET=CELL, MATERIAL=SOLID"]
    for d in range(2):  # both free sides stay flat
        first, *rest = faces[3 + d]
        for node in rest:
            out += ["*EQUATION", "2", f"{node}, {d + 1}, 1, {first}, {d + 1}, -1"]
    out += ["*NSET, NSET=UP", numbers(faces[5]), "*NSET, NSET=SIDE", str(faces[3][0])]
    out += ["*BOUNDARY"] + [f"{node}, {d + 1}, {d + 1}" for d in range(3) for node in faces[d]]
    out += ["*STEP, NLGEOM, INC=20000", "*STATIC", "0.002, 1., 1e-7, 0.01", "*BOUNDARY"]
    out += [f"{node}, 3, 3, {-0.5 * strain:.10g}" for node in faces[5]]
    out += ["*NODE PRINT, NSET=SIDE, FREQUENCY=1", "U", "*NODE PRINT, NSET=UP, FREQUENCY=1, TOTALS=ONLY", "RF"]
    text, message = solve("\n".join([*out, "*END STEP"]) + "\n", "ccx", 3600 * hours)
    times, forces, side, what = [], [], [], ""
    for line in text.splitlines():
        words = line.split()
        if "displacements" in line or "total force" in line:
            what = "move" if "displacements" in line else "force"
            times += [float(words[-1])] if what == "force" else []
        elif what == "move" and len(words) == 4:
            side.append(float(words[1]) / 0.5)
        elif what == "force" and len(words) == 3:
            forces.append(-float(words[2]) / 0.5**2)
    if not forces:
        raise RuntimeError(message[-400:])
    n = min(len(times), len(forces), len(side))
    return {
        "tetrahedra": len(elements), "solid_share": round(8 * volume, 6), "side": [0.0, *side[:n]],
        "strain": [0.0, *(strain * t for t in times[:n])], "stress": [0.0, *forces[:n]],
    }  # fmt: skip


def crush(a: argparse.Namespace) -> None:
    recipe, solid = Recipe.load("crush-solids-3d"), Material.load("house-plastic-1")
    for name in a.lattices:
        began = time.perf_counter()
        other = crushed_tetrahedra(name, a.size, a.strain, a.hours)
        row = {"cell": name, "size_over_radius": a.size, "tetrahedra": other["tetrahedra"], "recipe": recipe.version,
               "calculix_reached": round(float(other["strain"][-1]), 4),
               "seconds_calculix": round(time.perf_counter() - began)}  # fmt: skip
        for across in a.across:
            began = time.perf_counter()
            own = SolidCrushing().run(design(name), recipe, solid, cells=[1, 1, 1], strain=a.strain, bricks=across,
                                      flaw={"seed": 1, "share_of_wall": 0.0}, speed=a.speed)  # fmt: skip
            x, y = own.history["strain"], own.history["stress_MPa"]
            touch = own.history["contact"] > 1e-4 * own.history["work"].max()
            free = float(x[np.argmax(touch)]) if touch.any() else float(x[-1])
            at = np.linspace(0, min(free, row["calculix_reached"], float(x[-1])), 81)
            p, q = np.interp(at, other["strain"], other["stress"]), np.interp(at, x, y)
            print("EXACT " + json.dumps(row | {
                "bricks_across": across, "bricks": own.health["bricks"], "walls_touch_at": round(free, 4),
                "compared_until": round(float(at[-1]), 4), "error": round(curve_error(q, p), 5),
                "energy_ratio": round(float(np.trapezoid(q, at) / np.trapezoid(p, at)), 5),
                "seconds_own": round(time.perf_counter() - began), "strain": at.round(5).tolist(),
                "own": q.round(5).tolist(), "calculix": p.round(5).tolist(),
            }), flush=True)  # fmt: skip


def report(a: argparse.Namespace) -> None:
    """A table from the saved lines of `crush`. The mirror planes keep the exact struts from buckling sideways, so a
    lattice that could buckle is only compared up to 60% of the strain at which it would do so."""
    solid, rows = Material.load("house-plastic-1"), []
    for line in a.lines.read_text(encoding="utf-8").splitlines():
        if line.startswith("EXACT "):
            r = json.loads(line[6:])
            found = first_buckling(design(r["cell"]), (1, 1, 1), solid, free_sides=True, seed=1)[3]
            end = min(r["compared_until"], 0.6 * found.get("buckling_strain", np.inf))
            at = np.linspace(0, end, 81)
            own, other = (np.interp(at, r["strain"], r[k]) for k in ("own", "calculix"))
            more = np.trapezoid(own, at) / np.trapezoid(other, at) - 1
            rows.append((r["cell"], r["bricks_across"], end, curve_error(own, other), more))
    print("| Lattice | Bricks across a strut | Compared until | Distance between the curves | Energy of our bricks |")
    print("| --- | --- | --- | --- | --- |")
    for cell, across, end, error, more in sorted(rows):
        print(f"| {cell} | {across:g} | {end:.1%} strain | {error:.1%} | {more:+.1%} |")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    c = sub.add_parser("limits")
    c.add_argument("file", type=pathlib.Path)
    c.add_argument("--sizes", nargs="+", type=float, default=[0.4, 0.25, 0.18], help="tetrahedra, over the radius")
    c.set_defaults(act=limits)
    c = sub.add_parser("table")
    c.add_argument("file", type=pathlib.Path)
    c.add_argument("--across", nargs="+", type=float, default=[3, 4, 5, 6])
    c.set_defaults(act=table)
    c = sub.add_parser("crush")
    c.add_argument("lattices", nargs="+")
    c.add_argument("--across", nargs="+", type=float, default=[3, 4, 6])
    c.add_argument("--size", type=float, default=0.5)
    c.add_argument("--strain", type=float, default=0.25)
    c.add_argument("--speed", type=float, default=1e-3)
    c.add_argument("--hours", type=float, default=2.0)
    c.set_defaults(act=crush)
    c = sub.add_parser("report")
    c.add_argument("lines", type=pathlib.Path)
    c.set_defaults(act=report)
    a = p.parse_args()
    a.act(a)


if __name__ == "__main__":
    main()
