"""Compare lattices made of bricks with an exact drawing of the same lattices.

    pip install gmsh                                                           (only for this check, GPL licence)
    python verification/exact_struts.py limits verification/exact_struts.json      the stiffness of the exact struts
    python verification/exact_struts.py table verification/exact_struts.json       how far our bricks are away from it
    python verification/exact_struts.py crush octet-20 kelvin-10            a crushing test, which needs the program ccx
    python verification/exact_struts.py report verification/exact_struts_lines.txt         a table of all crushing tests

Our bricks follow round struts only roughly, and the sharp lines where struts meet are the hardest places. So this check
uses a completely different way. The program Gmsh draws the struts exactly and fills them with curved tetrahedra. Eight
lattices have mirror planes, so an eighth of the cell is enough: its borders stay flat, and nothing has to repeat. The
diamond lattice has no such planes. There, the whole cell is drawn, and each place on one side of the cell moves like
the same place on the opposite side.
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
from scipy.spatial import cKDTree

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
WHOLE = ["diamond-struts-10", "diamond-struts-20"]
MOVED = np.array([0.22, 0.03, 0.17])
"""The whole cell is cut out at another place, so that no side of it runs through a joint."""
POISSON = 0.3


def design(name: str) -> Design:
    family, share = name.rsplit("-", 1)
    return textbook(family, density=int(share) / 100, cell_mm=1.0)


# ---- the exact struts ------------------------------------------------


def eighth(d: Design) -> tuple[np.ndarray, float]:
    """The middle lines of all struts that reach into an eighth of the cell, and their radius."""
    s = d.shape
    assert isinstance(s, Struts)
    radius = float(s.radius_mm[0])
    if not np.allclose(s.radius_mm, radius):
        raise ValueError("All struts must have the same radius.")
    first, last = s.nodes_fraction[s.start], s.nodes_fraction[s.end] + s.shift
    middle = {tuple(m) for m in np.round((first + last) / 2 % 1, 6) % 1}
    for d_ in range(3):
        if {tuple(np.round(np.where(np.arange(3) == d_, -1, 1) * np.array(m) % 1, 6) % 1) for m in middle} != middle:
            raise ValueError("This lattice has no mirror planes, so an eighth of it is not enough.")
    return inside(first, last, radius, 0.5), radius


def whole(d: Design) -> tuple[np.ndarray, float]:
    """The middle lines of all struts that reach into the whole cell, and their radius."""
    s = d.shape
    assert isinstance(s, Struts)
    radius = float(s.radius_mm[0])
    return inside(s.nodes_fraction[s.start] + MOVED, s.nodes_fraction[s.end] + s.shift + MOVED, radius, 1.0), radius


def inside(first: np.ndarray, last: np.ndarray, radius: float, side: float) -> np.ndarray:
    """All struts of the endless lattice that reach into a cube with this side."""
    found = {}
    for step in itertools.product((-2, -1, 0, 1, 2), repeat=3):
        for a, b in zip(first + step, last + step):
            line = a + np.linspace(0, 1, 80)[:, None] * (b - a)
            if np.linalg.norm(line - np.clip(line, 0, side), axis=1).min() < 1.05 * radius:
                found[tuple(sorted((tuple(np.round(a, 6)), tuple(np.round(b, 6)))))] = (a, b)
    return np.array(list(found.values()))


def tetrahedra(
    lines: np.ndarray, radius: float, size: float, side: float = 0.5
) -> tuple[np.ndarray, np.ndarray, float]:
    """Nodes, curved tetrahedra with ten nodes each, and the exact volume of the solid in a cube with this side."""
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        draw = gmsh.model.occ
        balls = {tuple(np.round(p, 6)) for line in lines for p in line}
        parts = [(3, draw.addCylinder(*a, *(b - a), radius)) for a, b in lines]
        parts += [(3, draw.addSphere(*p, radius)) for p in sorted(balls)]
        solid, _ = draw.fuse(parts[:1], parts[1:])
        out, _ = draw.intersect(solid, [(3, draw.addBox(0, 0, 0, side, side, side))])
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


def table_of_tetrahedra(x: np.ndarray, elements: np.ndarray) -> sp.csr_matrix:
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
    return assembled(parts, elements, len(x))[0]


def stiffness_of_an_eighth(x: np.ndarray, elements: np.ndarray) -> float:
    table = table_of_tetrahedra(x, elements)
    # no node leaves its mirror plane, apart from the even strain of the whole cell
    even = np.stack([np.where(np.arange(3 * len(x)) % 3 == d, x.ravel(), 0) for d in range(3)], 1)
    free = np.flatnonzero((np.abs(x) > 1e-7).ravel() & (np.abs(x - 0.5) > 1e-7).ravel())
    ways = sp.hstack([sp.eye(3 * len(x), format="csr")[:, free], sp.csr_matrix(even[:, :2])], format="csr")
    push = table @ even[:, 2]
    move = ways @ solved((ways.T @ table @ ways).tocsr(), -(ways.T @ push)) + even[:, 2]
    return float(move @ (table @ move)) / 0.5**3


def flat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.asarray(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0])


def repeated(x: np.ndarray, elements: np.ndarray) -> sp.csr_matrix:
    """How all nodes follow from those that move freely, if each side of the cell moves like the opposite one.

    The nodes on both sides lie at different places. So a node moves like the same place on the opposite side, which
    lies between the six nodes of a triangle.
    """
    n, way = len(x), sp.identity(len(x), format="csr")
    sides = ((0, 1, 2, 4, 5, 6), (0, 1, 3, 4, 9, 7), (1, 2, 3, 5, 8, 9), (0, 2, 3, 6, 8, 7))
    faces = np.concatenate([elements[:, list(some)] for some in sides])
    for d in range(3):
        left, right = faces[(np.abs(x[faces[:, :3], d]) < 1e-7).all(1)], np.flatnonzero(np.abs(x[:, d] - 1) < 1e-7)
        other = [k for k in range(3) if k != d]
        corner, p = x[left[:, :3]][:, :, other], x[right][:, None, other]
        near = cKDTree(corner.mean(1)).query(p[:, 0], k=min(16, len(left)))[1]
        a, b, c = (corner[near][:, :, k] for k in range(3))
        second, third = flat(p - a, c - a) / flat(b - a, c - a), flat(b - a, p - a) / flat(b - a, c - a)
        share = np.stack([1 - second - third, second, third], -1)
        rows, best = np.arange(len(right)), share.min(-1).argmax(1)
        share = share[rows, best]
        weight = np.concatenate([share * (2 * share - 1), 4 * share * np.roll(share, -1, 1)], 1)
        keep = np.ones(n)
        keep[right] = 0
        place = np.repeat(right, 6), left[near[rows, best]].ravel()
        way = way @ (sp.diags(keep) + sp.csr_matrix((weight.ravel(), place), (n, n)))
    way = (way @ way).tocsr()  # a place on an edge of the cell passes through two or three sides
    way.data[np.abs(way.data) < 1e-12] = 0
    way.eliminate_zeros()
    return way[:, np.flatnonzero(way.getnnz(0) > 0)]


def stiffness_of_a_whole_cell(x: np.ndarray, elements: np.ndarray) -> float:
    table, n = table_of_tetrahedra(x, elements), len(x)
    even = np.zeros((3 * n, 6))
    for column, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))):
        even[i::3, column] += x[:, j] / 2
        even[j::3, column] += x[:, i] / 2
    free = sp.kron(repeated(x, elements), sp.identity(3), format="csr")
    ways = sp.hstack([free, sp.csr_matrix(even[:, [0, 1, 3, 4, 5]])], format="csr")  # the sides are free
    push = table @ even[:, 2]
    move = ways @ solved((ways.T @ table @ ways).tocsr(), -(ways.T @ push)) + even[:, 2]
    return float(move @ (table @ move))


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
    out: dict[str, Any] = json.loads(a.file.read_text(encoding="utf-8")) if a.file.exists() else {}
    for name in a.lattices:
        all_of_it = name in WHOLE
        lines, radius = (whole if all_of_it else eighth)(design(name))
        found = []
        for size in a.sizes:
            x, elements, volume = tetrahedra(lines, radius, size, 1.0 if all_of_it else 0.5)
            found.append((stiffness_of_a_whole_cell if all_of_it else stiffness_of_an_eighth)(x, elements))
            print(name, f"size {size}: {len(elements)} tetrahedra, stiffness {found[-1]:.6f}", flush=True)
        share = volume if all_of_it else 8 * volume
        out[name] = {"solid_share": round(share, 6), "stiffness": [round(v, 7) for v in found]}
    out["sizes_over_radius"], out["poisson"] = a.sizes, POISSON
    a.file.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


def table(a: argparse.Namespace) -> None:
    exact = json.loads(a.file.read_text(encoding="utf-8"))
    rules = {**Recipe.load("crush-solids-3d").settings, "cells": [1, 1, 1], "bricks_along_cell": [2, 400],
             "flaw": {"seed": 1, "share_of_wall": 0.0}}  # fmt: skip
    print(
        "| Lattice | " + " | ".join(f"{n} bricks across" for n in a.across) + " |\n| --- |" + " --- |" * len(a.across)
    )
    for name in a.lattices:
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
    c.add_argument("--lattices", nargs="+", default=LATTICES + WHOLE)
    c.add_argument("--sizes", nargs="+", type=float, default=[0.4, 0.25, 0.18], help="tetrahedra, over the radius")
    c.set_defaults(act=limits)
    c = sub.add_parser("table")
    c.add_argument("file", type=pathlib.Path)
    c.add_argument("--lattices", nargs="+", default=LATTICES + WHOLE)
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
