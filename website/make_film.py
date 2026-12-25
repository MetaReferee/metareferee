"""Calculate the crushing test that visitors of the website can move by hand: outlines of the cell, and the curve.

    python website/make_film.py honeycomb 0.15 website/film.json

The rules are those of the recipe crush-cell-2d with the coarser of its two meshes.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.engines.native.crush import Crush, CrushSettings
from metareferee.engines.native.engine import cell_mesh, pace, slow_start, upright
from metareferee.geometry.library import textbook
from metareferee.geometry.quads import QuadMesh

FRAMES = 31
POINTS = 44
"""So many points are kept along the edge of each hole."""
BENT = 0.05
"""Walls with more plastic strain than this are marked."""
Chain = list[tuple[int, int, int, int]]
Shape = tuple[float, np.ndarray, np.ndarray, np.ndarray]
"""Strain, positions of the nodes, size of the block, and largest plastic strain in each element."""


class Film(Crush):
    """The crushing engine, which also keeps the shape at evenly spaced strains."""

    def keep(self, strains: np.ndarray) -> None:
        self.wanted, self.shapes = strains, []

    def _sample(self, *a: Any) -> None:
        super()._sample(*a)
        size = self.clock.size_new.numpy()[0].copy()
        strain = 1 - size[1] / self.size0[0, 1]
        if len(self.shapes) < len(self.wanted) and strain >= self.wanted[len(self.shapes)] - 1e-6:
            if self.quick is not None:
                self.quick.store()
            self.shapes.append((strain, self.w["x_new"].numpy().copy(), size, self.w["plastic"].numpy().max(1)))


def chains(mesh: QuadMesh) -> list[Chain]:
    """The edge of every hole as a closed chain of (node, copy sideways, copy upwards, element)."""
    nodes, shift = mesh.edges()
    owner, after = mesh._free_sides() // 4, mesh.edge_neighbours()[:, 1]
    left, out = set(range(len(nodes))), []
    while left:
        k = min(left)
        chain, move = [], np.zeros(2, int)
        while k in left:
            left.remove(k)
            chain.append((int(nodes[k, 0]), int(move[0]), int(move[1]), int(owner[k])))
            following = int(after[k])
            # the copy of the cell changes where the numbering of the elements jumps from one side to the other
            move = move + shift[k, 1] - shift[k, 0]
            k = following
        out.append(chain)
    return out


def frame(shape: Shape, first: Shape, holes: list[Chain], height: float) -> dict[str, Any]:
    """The outline of all holes at one strain. All lengths are whole numbers, and the height at the start is 3000."""
    (strain, nodes, size, plastic), scale = shape, 3000 / height
    moved = (nodes - nodes.mean(0) + first[1].mean(0) * size / first[2]) if len(nodes) else nodes
    shapes, marks = [], []
    for chain in holes:
        at = np.linspace(0, len(chain), min(POINTS, len(chain)), endpoint=False).astype(int)  # evenly around the hole
        points = np.array([moved[n] + np.array([i, j]) * size for n, i, j, _ in (chain[k] for k in at)])
        points[:, 1] = size[1] - points[:, 1]  # on a screen, down is up
        shapes.append(np.rint(points * scale).astype(int).ravel().tolist())
        every = np.array([plastic[e] > BENT for *_, e in chain])
        marks.append("".join("1" if part.any() else "0" for part in np.split(every, at[1:])))
    return {"strain": round(float(strain), 4), "size": [round(float(v) * scale) for v in size],
            "holes": shapes, "bent": marks}  # fmt: skip


def film_file(film: Film, mesh: QuadMesh, name: str, density: float, x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Everything that the page needs."""
    holes = chains(mesh)
    frames = [frame(shape, film.shapes[0], holes, float(mesh.size[1])) for shape in film.shapes]
    end = min(frames[-1]["strain"], float(x[-1]))
    curve = np.interp(np.linspace(0, end, 241), x, y)
    return {
        "name": name, "density": density, "unit": 1, "recipe": f"crush-cell-2d {Recipe.load('crush-cell-2d').version}",
        "curve": {"strain": round(end, 4), "stress": [round(float(v), 4) for v in curve]}, "frames": frames,
    }  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name")
    p.add_argument("density", type=float)
    p.add_argument("out")
    p.add_argument("--strain", type=float, default=0.6)
    a = p.parse_args()
    rules, solid = {**Recipe.load("crush-cell-2d").settings, "strain": a.strain}, Material.load("house-plastic-1")
    rules |= {k: pace(solid, rules) * rules[k] for k in ("speed", "damping")}
    mesh, facts = cell_mesh(upright(textbook(a.name, density=a.density, cell_mm=10.0)), rules, 4, solid)
    names = ("strain", "friction", "copies", "side", "speed", "damping", "stop_ratio", "stop_filled")
    film = Film([mesh], solid, CrushSettings(**{k: rules[k] for k in names}), slow=[slow_start(facts, rules)])
    film.keep(np.linspace(0, a.strain, FRAMES))
    r = film.run()[0]
    x, y = r.history["strain"], r.history["stress_MPa"]
    data = film_file(film, mesh, a.name, a.density, np.append(0, x), np.append(0, y))
    pathlib.Path(a.out).write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"{r.outcome} {r.reason} {len(film.shapes)} shapes after {r.seconds:.0f} s")


if __name__ == "__main__":
    main()
