"""Make a film of a crushed lattice of smooth walls, such as a gyroid, or a picture with four moments of the test.

    pip install pillow
    python examples/smooth_walls_film.py gyroid 0.1 gyroid.gif
    python examples/smooth_walls_film.py gyroid 0.1 gyroid.png

The block consists of 2 x 2 x 2 cells of hard plastic. Places that stay bent for good turn yellow. The test is four
times as fast as in the recipe, which hardly changes the curve and saves time. The film needs about 15 minutes.
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np
from PIL import Image

from metareferee.core.cards_in import Material
from metareferee.engines.native.shells import ShellCrush, ShellSettings
from metareferee.geometry.library import textbook
from metareferee.geometry.shells import surface_mesh

PAPER, FRONT, BACK, BENT = (
    np.array(c, float) for c in ((255, 255, 255), (32, 104, 136), (120, 176, 199), (244, 180, 0))
)
LIGHT = np.array([-0.35, -0.7, 0.62]) / np.linalg.norm([-0.35, -0.7, 0.62])


class Watched(ShellCrush):
    """The engine, which keeps the places of all nodes at evenly spaced strains."""

    def keep(self, strains: np.ndarray) -> None:
        self.wanted, self.shapes = list(strains), [self._now()]

    def _now(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = self.c
        bent = self.kept["hard"].reshape(-1, 5).max(1).copy()
        return self.kept["x"].reshape(-1, 3).copy(), np.array([c.new_x, c.new_y, c.new_z]), bent

    def _look(self, strain: float) -> None:
        while self.wanted and strain >= self.wanted[0] - 1e-3:
            self.wanted.pop(0)
            self.shapes.append(self._now())


def picture(crush: Watched, shape: tuple[np.ndarray, np.ndarray, np.ndarray], pixels: int) -> np.ndarray:
    """One view of the block from the front and a little from above. Many points on every triangle fill the picture."""
    x, size, bent = shape
    m, whole, turn, tilt = crush.mesh, crush.size0, np.deg2rad(32), np.deg2rad(24)
    right = np.array([np.cos(turn), np.sin(turn), 0])
    ahead = np.array([-np.sin(turn) * np.cos(tilt), np.cos(turn) * np.cos(tilt), -np.sin(tilt)])
    up = np.cross(right, ahead)
    scale, tall = pixels / (whole[0] * (np.cos(turn) + np.sin(turn)) * 1.06), int(pixels * 1.12)

    corners, before = x[m.triangles] + m.shift * size, m.nodes[m.triangles] + m.shift * whole
    slope = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    smooth, mean, count = np.zeros_like(x), np.zeros(len(x)), np.zeros(len(x))
    for k in range(3):  # the mean direction and the mean bending around every node give smooth shades
        np.add.at(smooth, m.triangles[:, k], slope)
        np.add.at(mean, m.triangles[:, k], bent)
        np.add.at(count, m.triangles[:, k], 1)
    smooth, mean = (smooth / np.linalg.norm(smooth, axis=1)[:, None])[m.triangles], (mean / count)[m.triangles]

    n = int(np.ceil(scale * np.linalg.norm(corners[:, 1] - corners[:, 0], axis=1).max() * 1.6))
    a, b = np.meshgrid((np.arange(n) + 0.5) / n, (np.arange(n) + 0.5) / n, indexing="ij")
    a, b = np.where(a + b > 1, 1 - a, a).ravel(), np.where(a + b > 1, 1 - b, b).ravel()
    share = np.column_stack([1 - a - b, a, b])
    depth, colour = np.full(pixels * tall, np.inf), np.tile(PAPER, (pixels * tall, 1))
    middle = np.array([size[0] / 2, size[1] / 2, 0])
    for step in np.stack(np.meshgrid(*[(-1, 0, 1)] * 3, indexing="ij"), -1).reshape(-1, 3):
        # the block is cut along the borders of its cells, so parts of neighbouring copies fill the gaps
        near = ((before + step * whole).max(1) > 0).all(1) & ((before + step * whole).min(1) < whole).all(1)
        for part in np.array_split(np.flatnonzero(near), max(1, int(near.sum()) * n * n // 1_000_000)):
            first = np.einsum("ka,eai->eki", share, before[part] + step * whole).reshape(-1, 3)
            inside = ((first >= 0) & (first < whole)).all(1)
            p = np.einsum("ka,eai->eki", share, corners[part] + step * size).reshape(-1, 3)[inside] - middle
            i = np.floor(pixels / 2 + scale * (p @ right)).astype(int)
            j = np.floor(0.95 * tall - scale * (p @ up) - scale * whole[0] * 0.72 * np.sin(tilt)).astype(int)
            z = p @ ahead
            normal = np.einsum("ka,eai->eki", share, smooth[part]).reshape(-1, 3)[inside]
            normal /= np.linalg.norm(normal, axis=1)[:, None] + 1e-12
            soft = np.einsum("ka,ea->ek", share, mean[part]).ravel()[inside]
            ok = (i >= 0) & (i < pixels) & (j >= 0) & (j < tall)
            at, z, normal, soft = (j * pixels + i)[ok], z[ok], normal[ok], soft[ok]
            order = np.argsort(-z)
            at, z, normal, soft = at[order], z[order], normal[order], soft[order]
            seen = z < depth[at]
            at, z, normal, soft = at[seen], z[seen], normal[seen], soft[seen]
            front = (normal @ ahead < 0)[:, None]
            bright = 0.42 + 0.62 * np.clip(np.where(front, normal, -normal) @ LIGHT, 0, 1)
            mark = np.clip((soft - 0.03) / 0.2, 0, 1)[:, None]
            shade = (np.where(front, FRONT, BACK) * (1 - mark) + BENT * mark) * bright[:, None]
            far = np.clip((z / whole[0] + 0.75) / 1.5, 0, 1)[:, None] * 0.35
            depth[at], colour[at] = z, np.clip(shade * (1 - far) + PAPER * far, 0, 255)  # the nearest point comes last
    return colour.reshape(tall, pixels, 3).astype(np.uint8)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name")
    p.add_argument("density", type=float)
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--along", type=int, default=16, help="triangles along one cell")
    p.add_argument("--pixels", type=int, default=420)
    p.add_argument("--strain", type=float, default=0.5)
    a = p.parse_args()
    d = textbook(a.name, density=a.density)
    mesh = surface_mesh(d.shape.equation, np.diag(d.cell_mm), d.cell_mm[0, 0] / a.along).tiled((2, 2, 2))
    settings = ShellSettings(strain=a.strain, speed=8e-3)
    crush = Watched(mesh, d.shape.wall_mm, Material.load("house-plastic-1"), settings)
    film = a.out.suffix == ".gif"
    crush.keep(np.linspace(0, a.strain, 41 if film else 4)[1:])
    r = crush.run()
    print(r.outcome, r.reason, f"{r.seconds:.0f} s")
    if film:
        size = (a.pixels, int(a.pixels * 1.12))
        frames = [
            Image.fromarray(picture(crush, s, 2 * a.pixels)).resize(size, Image.Resampling.LANCZOS)
            for s in crush.shapes
        ]
        colours = frames[-1].quantize(128)
        frames = [f.quantize(palette=colours, dither=Image.Dither.NONE) for f in frames]
        order = frames + frames[-1:] * 8 + frames[::-2]
        order[0].save(a.out, save_all=True, append_images=order[1:], duration=70, loop=0)
    else:
        whole = Image.fromarray(np.concatenate([picture(crush, s, 2 * a.pixels) for s in crush.shapes], 1))
        whole.resize((whole.width // 2, whole.height // 2), Image.Resampling.LANCZOS).save(a.out)


if __name__ == "__main__":
    main()
