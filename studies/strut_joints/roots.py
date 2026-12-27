"""How much of a strut is rigid near a joint? The first stiffness of 32 lattices gives the answer.

    python studies/strut_joints/roots.py bricks --part 1/2     first stiffness of 20 random lattices from small bricks
    python studies/strut_joints/roots.py fit                   tries many rules and writes results/roots.csv

The 20 random lattices come from the training part of the data set MR-Truss. Twelve well-known lattices were drawn
exactly (results/stiffness.csv). Each rule says how long the rigid piece at the end of a strut is. The stiffness of the
beams then follows from one set of linear equations, so a rule is tried within a second. README.md explains the result.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import pathlib
import sys
from collections.abc import Callable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

from metareferee.core.cards_in import Material
from metareferee.core.design import Struts
from metareferee.geometry.bricks import brick_mesh
from metareferee.geometry.library import textbook
from metareferee.geometry.struts import normalise
from metareferee.geometry.trusses import truss_cell

HERE = pathlib.Path(__file__).resolve().parent
ROOT, SEED, GROUPS, ACROSS = HERE.parents[1], 42, 10, 5
YOUNG, POISSON = Material.load("house-plastic-1").small_strain
Rule = Callable[[float, float, float], float]
"""Rigid length at one end of a strut, from the length that lies inside of other struts, its radius and its length."""


def older(inside: float, radius: float, length: float) -> float:
    """The rule of the recipe crush-struts-3d 0.4."""
    return min(0.55 * inside, 0.25 * length)


def newer(root: float, firm: float) -> Rule:
    """A strut gives way as if it began `root` radii inside of the joint, but at most `firm` radii are rigid."""
    return lambda inside, radius, length: min(max(inside - root * radius, 0), firm * radius, 0.25 * length)


def beams(shape: Struts, rule: Rule) -> float:
    """Resistance along the last direction of the cell, as a share of the solid. The sides of the cell are free.

    Each strut is one straight beam that can stretch, bend and twist, with a rigid arm at both ends.
    """
    shape = normalise(shape)
    vector = (
        shape.nodes_fraction[shape.end] - shape.nodes_fraction[shape.start] + shape.shift
    )  # the cell has the size 1
    length, r, m, n = np.linalg.norm(vector, axis=1), shape.radius_mm, len(shape.start), len(shape.nodes_fraction)
    way, joint = vector / length[:, None], np.concatenate([shape.start, shape.end])
    out = np.concatenate([way, -way])
    arm = np.zeros(2 * m)
    for k in range(2 * m):
        c = np.clip(out[(joint == joint[k]) & (np.arange(2 * m) != k)] @ out[k], -1, 1)
        inside = r[k % m] * (1 + c) / np.sqrt(np.maximum(1 - c**2, 1e-12))
        arm[k] = rule(float(inside.max(initial=0.0)), r[k % m], length[k % m])
    one, two = arm.reshape(2, m)
    free = length - one - two
    second = np.cross(way, np.eye(3)[np.argmin(np.abs(way), axis=1)])
    second /= np.linalg.norm(second, axis=1)[:, None]
    third = np.cross(way, second)
    area, inertia = np.pi * r**2, np.pi * r**4 / 4
    k = np.zeros((m, 12, 12))  # movement and turning of the first end, then of the second end
    for at, value in ((0, YOUNG * area / free), (3, YOUNG / (2 + 2 * POISSON) * 2 * inertia / free)):
        row = np.zeros((m, 12))
        row[:, at : at + 3], row[:, at + 6 : at + 9] = -way, way
        k += value[:, None, None] * row[:, :, None] * row[:, None, :]
    bend = np.array([[12, 6, -12, 6], [6, 4, -6, 2], [-12, -6, 12, -6], [6, 2, -6, 4]], float)
    for side, turn in ((second, third), (third, -second)):
        rows = np.zeros((m, 4, 12))
        rows[:, 0, :3] = rows[:, 2, 6:9] = side
        rows[:, 1, 3:6] = rows[:, 3, 9:] = turn * free[:, None]
        k += (YOUNG * inertia / free**3)[:, None, None] * np.einsum("eai,ab,ebj->eij", rows, bend, rows)
    # an arm that turns moves the end of its beam, and a strained cell moves the copy of the second joint
    whole = np.tile(np.eye(12, 15), (m, 1, 1))
    for end, lever in ((0, one[:, None] * way), (1, -two[:, None] * way)):
        x, y, z = lever.T
        o = np.zeros(m)
        turned = np.array([[o, z, -y], [-z, o, x], [y, -x, o]]).transpose(2, 0, 1)
        whole[:, 6 * end : 6 * end + 3, 6 * end + 3 : 6 * end + 6] = turned
    whole[:, 6:9, 12:] = np.eye(3) * shape.shift[:, None, :]
    k = np.einsum("eai,eab,ebj->eij", whole, k, whole)
    strains = np.tile(6 * n + np.arange(3), (m, 1))
    dof = np.concatenate([6 * shape.start[:, None] + np.arange(6), 6 * shape.end[:, None] + np.arange(6), strains], 1)
    place = np.repeat(dof, 15, 1).ravel(), np.tile(dof, (1, 15)).ravel()
    table = sp.coo_matrix((k.ravel(), place), (6 * n + 3,) * 2).tocsc()
    unknown, load = np.arange(3, 6 * n + 2), 6 * n + 2  # the first joint stays where it is
    move = np.zeros(6 * n + 3)
    move[load] = 1
    still = 1e-12 * YOUNG * sp.identity(len(unknown), format="csc")
    move[unknown] = -spl.spsolve(table[unknown][:, unknown] + still, table[unknown][:, [load]].toarray().ravel())
    return float(move @ (table @ move)) / YOUNG


def chosen() -> list[tuple[str, int]]:
    """20 random lattices: one from each tenth of both families, sorted by their share of solid."""
    folder, rng, out = ROOT / "datasets/mr_truss", np.random.default_rng(SEED), []
    some = json.loads((folder / "split.json").read_text(encoding="utf-8"))["train"]
    with np.load(folder / "house-plastic-1.npz", allow_pickle=False) as f:
        share = dict(zip(zip(f["family"].tolist(), f["number"].tolist()), f["true_solid_share"].tolist()))
    for family in ("cubic", "mirrored"):
        order = sorted(some[family], key=lambda n: share[family, n])
        out += [(family, int(rng.choice(group))) for group in np.array_split(np.array(order), GROUPS)]
    return out


def bricks(a: argparse.Namespace) -> None:
    sys.path.insert(0, str(ROOT / "verification"))
    import exact_struts

    exact_struts.POISSON = POISSON
    part, parts = map(int, a.part.split("/"))
    for family, number in chosen()[part - 1 :: parts]:
        design = truss_cell(family, number, cell_mm=1.0)
        mesh = brick_mesh(design, int(np.ceil(ACROSS / (2 * float(design.shape.radius_mm.min())))))
        row = {"family": family, "number": number, "bricks": len(mesh.bricks)}
        print("RESULT " + json.dumps(row | {"stiffness": exact_struts.stiffness_of_bricks(mesh)}), flush=True)


def fit(a: argparse.Namespace) -> None:
    cases = []
    with (HERE / "results/stiffness.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            shape = textbook(r["lattice"], density=float(r["density"]), cell_mm=1.0).shape
            cases.append((f"{r['lattice']} {float(r['density']):.0%}", "exact drawing", shape, float(r["exact"])))
    for line in (HERE / "results/roots_lines.txt").read_text(encoding="utf-8").splitlines():
        r = json.loads(line[7:])
        cases.append((f"{r['family']} {r['number']}", f"{ACROSS} bricks across each strut",
                      truss_cell(r["family"], r["number"], cell_mm=1.0).shape, r["stiffness"]))  # fmt: skip
    known = np.array([c[1] == "exact drawing" for c in cases])

    def ratios(rule: Rule) -> np.ndarray:
        return np.array([beams(shape, rule) / fine for _, _, shape, fine in cases])

    def spread(v: np.ndarray) -> float:
        return float(np.sqrt((np.mean(np.log(v[known]) ** 2) + np.mean(np.log(v[~known]) ** 2)) / 2))

    tried = {(root, firm): ratios(newer(root, firm))
             for root, firm in itertools.product((0.5, 0.6, 0.7, 0.8), (0.6, 0.7, 0.8, 0.9, 1.0, 99.0))}  # fmt: skip
    for key in sorted(tried, key=lambda k: spread(tried[k])):
        v = tried[key]
        print(f"root {key[0]} firm {key[1]:4}: spread {spread(v):.1%}, well-known lattices {v[known].min():.2f} to "
              f"{v[known].max():.2f}, random ones {v[~known].min():.2f} to {v[~known].max():.2f}, "
              f"middle error of the random ones {np.median(abs(v[~known] - 1)):.1%}")  # fmt: skip
    old, new = ratios(older), tried[0.7, 0.8]
    print(f"older rule: spread {spread(old):.1%}, random ones {old[~known].min():.2f} to {old[~known].max():.2f}, "
          f"middle error {np.median(abs(old[~known] - 1)):.1%}")  # fmt: skip
    with (HERE / "results/roots.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["lattice", "fine_method", "fine_stiffness", "older_rule", "newer_rule"])
        for (name, way, _, fine), one, two in zip(cases, old, new):
            w.writerow([name, way, f"{fine:.5g}", f"{one:.4f}", f"{two:.4f}"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    c = sub.add_parser("bricks")
    c.add_argument("--part", default="1/1")
    c.set_defaults(act=bricks)
    c = sub.add_parser("fit")
    c.set_defaults(act=fit)
    a = p.parse_args()
    a.act(a)


if __name__ == "__main__":
    main()
