"""An animation of the crushing test: the shape on the left, the stress curve on the right.

    pip install matplotlib
    python examples/crushing_film.py honeycomb 0.15 honeycomb.gif

This uses the official rules with the coarser of the two meshes. The honeycomb takes about half an hour on one processor
core. For a quick look, choose a thicker lattice, one cell and less compression:

    python examples/crushing_film.py square 0.3 square.gif --block 1 --strain 0.3

A rubber sheet with round holes suddenly changes its pattern. This one needs patience, because rubber is tested slowly:

    python examples/crushing_film.py holes 0.41 holes.gif --material house-rubber-1 --strain 0.2
"""

from __future__ import annotations

import argparse
import io
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from metareferee.core.cards_in import Material, Recipe
from metareferee.engines.native.crush import Crush, CrushSettings
from metareferee.engines.native.engine import cell_mesh, pace, slow_start
from metareferee.geometry.library import textbook

PICTURES = 73
NOTES = {
    True: "Orange: the plastic is bent for good. The pattern repeats in every direction.",
    False: "The rubber springs back when it is released. The pattern repeats in every direction.",
}
STEEL = LinearSegmentedColormap.from_list("steel", ["#33506E", "#4C7299", "#E08A3C", "#F2B233"])


class Film(Crush):
    """The crushing engine, which also keeps the shape at evenly spaced strains."""

    def keep(self, strains: np.ndarray) -> None:
        self.wanted, self.shapes = strains, []

    def _sample(self, *a: Any) -> None:
        super()._sample(*a)
        size = self.clock.size_new.numpy()[0].copy()
        strain = 1 - size[1] / self.size0[0, 1]
        if len(self.shapes) < len(self.wanted) and strain >= self.wanted[len(self.shapes)] - 1e-6:
            self.shapes.append((strain, self.w["x_new"].numpy().copy(), size, self.w["plastic"].numpy().mean(1)))


def picture(
    mesh: Any, first: tuple, now: tuple, x: np.ndarray, y: np.ndarray, title: str, bent: bool = True
) -> Image.Image:
    strain, nodes, size, plastic = now
    high, wide = first[2][1], 1.36 * first[2][1]
    fig = plt.figure(figsize=(9.6, 4.4), dpi=100, facecolor="#FBFAF7")
    left = fig.add_axes((0.02, 0.105, 0.51, 0.78))
    corners = nodes[mesh.quads] + mesh.shift * size - [nodes[:, 0].mean() - first[1][:, 0].mean(), 0]
    around = [(i, j) for i in range(-1, 2 + int(wide / size[0])) for j in (-1, 0, 1)]
    quads = np.concatenate([corners + np.array(c) * size for c in around])
    walls = PolyCollection(
        quads, array=np.tile(plastic, len(around)), cmap=STEEL, clim=(0, 0.3), edgecolor="face", lw=0.35
    )
    left.add_collection(walls)
    walls.set_clip_path(plt.Rectangle((0, 0), wide, size[1], transform=left.transData))
    left.set(xlim=(0, wide), ylim=(0, high))
    left.set_aspect("equal", anchor="SW")
    left.axis("off")
    for level in (0, size[1]):
        left.plot([0, wide], [level, level], color="#9AA5B4", lw=1.4, ls=(0, (5, 3)), clip_on=False)
    right = fig.add_axes((0.665, 0.19, 0.31, 0.62), facecolor="#FBFAF7")
    right.plot(100 * x, y, color="#D5DAE1", lw=2)
    right.plot(100 * x[x <= strain], y[x <= strain], color="#1F4E79", lw=2.4)
    right.plot([100 * strain], [np.interp(strain, x, y)], "o", color="#C0561C", ms=7, clip_on=False, zorder=5)
    right.set(
        xlim=(0, 101 * x[-1]), ylim=(0, 1.08 * y.max()), xlabel="Height that is squeezed away", ylabel="Stress in MPa"
    )
    right.xaxis.set_major_formatter("{x:.0f}%")
    right.spines[["top", "right"]].set_visible(False)
    fig.text(0.02, 0.945, title, fontsize=13, color="#1D2430", va="center")
    fig.text(0.02, 0.035, NOTES[bent], fontsize=10, color="#5B6575", va="center")
    data = io.BytesIO()
    fig.savefig(data, facecolor=fig.get_facecolor())
    plt.close(fig)
    return Image.open(data).convert("RGB")


def save(pictures: list[Image.Image], out: str) -> None:
    """Save the pictures as one GIF with one common set of colours, so that nothing flickers."""
    wide, high = pictures[0].size
    stages = Image.new("RGB", (wide, 7 * high))
    for k in range(6):
        stages.paste(pictures[k * (len(pictures) - 1) // 5], (0, k * high))
    # the dot, the curve and the bent spots are small, so they get a place of their own among the colours
    shades = (255 * STEEL(np.linspace(0, 1, 16))[:, :3]).astype(int)
    for k, shade in enumerate(["#C0561C", "#1F4E79", *(tuple(int(v) for v in q) for q in shades)]):
        stages.paste(shade, (k * wide // 18, 6 * high, (k + 1) * wide // 18, 7 * high))
    colours = stages.quantize(128, dither=Image.Dither.NONE)
    small = [q.quantize(palette=colours, dither=Image.Dither.NONE) for q in pictures]
    times = [900] + [85] * (len(small) - 2) + [2500]
    small[0].save(out, save_all=True, append_images=small[1:], duration=times, loop=0, disposal=1)


def main() -> None:
    p = argparse.ArgumentParser(description="Make an animation of the crushing test for a textbook lattice.")
    p.add_argument("name", help="for example honeycomb, square, triangle, re-entrant or holes")
    p.add_argument("density", type=float, help="share of the space that is solid")
    p.add_argument("out", help="name of the GIF file")
    p.add_argument("--block", type=int, default=2, help="cells in each direction that move together")
    p.add_argument("--strain", type=float, default=0.6)
    p.add_argument("--material", default="house-plastic-1", help="or house-rubber-1")
    a = p.parse_args()
    rules, solid = Recipe.load("crush-cell-2d").settings, Material.load(a.material)
    rules = {**rules, "cells": [a.block, a.block], "strain": a.strain}
    rules |= {k: pace(solid, rules) * rules[k] for k in ("speed", "damping")}  # rubber needs a slower test
    mesh, facts = cell_mesh(textbook(a.name, density=a.density, cell_mm=10.0), rules, 4, solid)
    names = ("strain", "friction", "copies", "side", "speed", "damping", "stop_ratio", "stop_filled")
    film = Film([mesh], solid, CrushSettings(**{k: rules[k] for k in names}), slow=[slow_start(facts, rules)])
    film.keep(np.linspace(0, a.strain, PICTURES))
    history = film.run()[0].history
    x = np.linspace(0, history["strain"][-1], 700)
    y = np.interp(x, history["strain"], history["stress_MPa"])
    title = f"{a.name.capitalize()}, {a.density:.0%} solid, in the virtual crushing test"
    pictures = [picture(mesh, film.shapes[0], s, x, y, title, solid.law == "plastic") for s in film.shapes]
    save(pictures, a.out)
    print(f"Saved {len(pictures)} pictures as {a.out}")


if __name__ == "__main__":
    main()
