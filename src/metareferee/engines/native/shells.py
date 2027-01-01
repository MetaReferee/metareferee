"""Crush lattices made of thin smooth walls in space, such as the gyroid. The calculation itself stands in shells.c.

Units: millimetres and megapascals, and the mass density is 1.
"""

from __future__ import annotations

import ctypes
import functools
import pathlib
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from metareferee.core.cards_in import Material
from metareferee.engines.native.compiler import fields, translated
from metareferee.engines.native.struts import StrutCrush, StrutResult
from metareferee.errors import RefereeError, UnsupportedError
from metareferee.geometry.shells import ShellMesh

SOURCE = pathlib.Path(__file__).with_name("shells.c")
LAYERS = 5
SIDES = 0.6
"""Share of the second way to find the curvature, see `ShellCrush._patches`."""


class _Shell(ctypes.Structure):
    _fields_ = fields(SOURCE, "Shell")


def load(path: pathlib.Path) -> ctypes.CDLL:
    lib, pointer = ctypes.CDLL(str(path)), ctypes.POINTER(_Shell)
    lib.shell_bytes.restype = lib.shell_width.restype = ctypes.c_int64
    lib.shell_loading.restype = ctypes.c_double
    lib.shell_loading.argtypes = [pointer, ctypes.c_double]
    lib.shell_steps.argtypes, lib.shell_forces.argtypes = [pointer, ctypes.c_int64], [pointer]
    lib.shell_distances.argtypes = [ctypes.c_int64, *[ctypes.c_void_p] * 7]
    whole, place = ctypes.c_int64, ctypes.c_void_p
    lib.shell_search.argtypes = [whole, place, whole, *[place] * 3, ctypes.c_double, whole, *[place] * 4]
    lib.shell_search.restype = whole
    lib.shell_steps.restype = lib.shell_forces.restype = lib.shell_distances.restype = None
    if lib.shell_bytes() != ctypes.sizeof(_Shell):
        raise OSError(f"{path} belongs to another version of this program")
    return lib


@functools.cache
def library() -> ctypes.CDLL | None:
    return translated(SOURCE, load)


@dataclass(frozen=True)
class ShellSettings:
    """Numerical settings. They are ratios, so they fit every size and every material."""

    strain: float = 0.5
    speed: float = 1e-3  # highest loading speed divided by the speed of sound in a thin bar
    friction: float = 0.4
    damping: float = 0.1  # times the speed of sound divided by the height of the block
    step: float = 0.7  # share of the largest stable time step
    wave: float = 0.05  # the wall is a little wavy from the start, by this share of its thickness
    seed: int = 20260101
    side: str = "free"
    side_mass: float = 0.01
    contact: bool = True
    apart: float = 1.0  # two walls touch when their middle surfaces are this share of the thickness apart
    fold: float = 2.5  # two places of one wall that were closer than so many thicknesses never touch in a sharp fold
    thins: bool = False  # does the wall become thinner where it is stretched, and thicker where it is pressed together?
    margin: float = 0.5  # a node may move by a quarter of this share of the thickness before the next search
    plates: str = (
        "glued"  # if the block ends at two plates: is the wall "glued" or "hinged" to them, or only "touching"?
    )
    plate_friction: float = 0.4


def waviness(places: np.ndarray, size: np.ndarray, seed: int, waves: int = 3) -> np.ndarray:
    """A smooth random movement of every point that repeats with the block. The largest one is 1."""
    rng = np.random.default_rng(seed)
    k = np.stack(np.meshgrid(*[np.arange(-waves, waves + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    k = k[(k != 0).any(1) & (np.linalg.norm(k, axis=1) <= waves)]
    move = np.zeros_like(places)
    for vector, phase, height in zip(k, rng.uniform(0, 2 * np.pi, (len(k), 3)), rng.normal(size=(len(k), 3))):
        move += height * np.cos(2 * np.pi * (places / size @ vector)[:, None] + phase)
    return np.asarray(move / np.linalg.norm(move, axis=1).max())


def to_triangles(p: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Distance of every point p from its own triangle x."""
    a, b, c = x[:, 0], x[:, 1], x[:, 2]
    dot = lambda u, v: np.einsum("ij,ij->i", u, v)
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    inside = np.ones(len(p), bool)
    nearest = np.full(len(p), np.inf)
    for u, v in ((a, b), (b, c), (c, a)):
        side = v - u
        t = np.clip(dot(p - u, side) / dot(side, side), 0, 1)
        nearest = np.minimum(nearest, np.linalg.norm(p - u - t[:, None] * side, axis=1))
        inside &= dot(np.cross(side, p - u), normal) >= 0
    return np.where(inside, np.abs(dot(p - a, normal)), nearest)


def _close(
    p: np.ndarray, q: np.ndarray, size: np.ndarray, far: float, ends: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All pairs of points p and copies of points q that are closer than `far`, and the cell of each copy.

    ends: directions in which the block does not repeat.
    """
    inside = lambda a: np.where(ends, a, np.minimum(a % size, size * (1 - 1e-15)))
    a, b = inside(p), inside(q)
    reach = np.where(ends, 0, np.ceil(far / size)).astype(int)
    steps = np.stack(np.meshgrid(*(np.arange(-k, k + 1) for k in reach), indexing="ij"), -1).reshape(-1, 3)
    tree, found = cKDTree(a), [(np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3), int))]
    for step in steps:
        there = b + step * size
        near = np.flatnonzero((ends | (there > -far) & (there < size + far)).all(1))
        if len(near):
            pairs = tree.sparse_distance_matrix(cKDTree(there[near]), far, output_type="coo_matrix")
            found.append((pairs.row, near[pairs.col], np.tile(step, (len(pairs.row), 1))))
    i, j, step = (np.concatenate(part) for part in zip(*found))
    return i, j, step + np.rint((p[i] - a[i]) / size - (q[j] - b[j]) / size)


def near_triangles(
    p: np.ndarray, corners: np.ndarray, size: np.ndarray, far: float, ends: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """All pairs of a point and a copy of a triangle that are closer than `far`, sorted by the points.

    ends: directions in which the block does not repeat. Returns the points, the triangles, the copy of the block in which
    each triangle lies, and the distances. The search is written in C, and it needs little memory. If a triangle is much
    larger than the whole block, the calculation has become unstable, and an OverflowError tells so.
    """
    lib = library()
    assert lib is not None
    p, corners, size = (np.ascontiguousarray(v, np.float64) for v in (p, corners, size))
    at_end, room = np.ascontiguousarray(ends, np.int64), 16 * len(p) + 1000
    while True:
        node, triangle, copy = np.empty(room, np.int32), np.empty(room, np.int32), np.empty((room, 3), np.int32)
        distance = np.empty(room)
        n = lib.shell_search(len(p), p.ctypes.data, len(corners), corners.ctypes.data, size.ctypes.data,
                             at_end.ctypes.data, far, room,
                             *(v.ctypes.data for v in (node, triangle, copy, distance)))  # fmt: skip
        if n == -2:
            raise OverflowError("A part of the lattice has flown away.")
        if n < 0:
            raise MemoryError("The search for walls that could touch needs more memory than this computer has.")
        if n <= room:
            return node[:n].copy(), triangle[:n].copy(), copy[:n].astype(float), distance[:n].copy()
        room = int(1.1 * n)


def distances(
    node: np.ndarray, triangle: np.ndarray, copy: np.ndarray, p: np.ndarray, corners: np.ndarray, size: np.ndarray
) -> np.ndarray:
    """Distance of each point from its triangle, which lies in this copy of the block."""
    lib = library()
    assert lib is not None
    numbers = [np.ascontiguousarray(v, np.int64) for v in (node, triangle)]
    values = [np.ascontiguousarray(v, np.float64) for v in (copy, p, corners, size)]
    out = np.empty(len(node))
    lib.shell_distances(len(node), *(v.ctypes.data for v in (*numbers, *values, out)))
    return out


class ShellCrush(StrutCrush):
    """One repeating block of thin walls. The load runs along the last direction.

    If the mesh is cut in this direction, the block stands between two rigid plates. If it is cut sideways too, it is a
    single piece, like a printed sample.

    The time steps, the free sides, the samples and the energy account are those of the engine for struts.
    """

    def __init__(
        self,
        mesh: ShellMesh,
        thickness_mm: float,
        material: Material,
        settings: ShellSettings,
        slow: tuple[float, float] | None = None,
    ) -> None:
        lib = library()
        if lib is None:
            raise UnsupportedError(
                "The engine for thin walls needs a C compiler.",
                advice="Install gcc or clang. On Ubuntu: apt install gcc",
            )
        self.s: Any = settings
        self.material, self.mesh, self.thickness = material, mesh, float(thickness_mm)
        self.forces, self.steps, self.width = lib.shell_forces, lib.shell_steps, int(lib.shell_width())
        self.size0, self.slow, self.plane = mesh.size.astype(float), slow or (0.0, 0.0), False
        self.kept: dict[str, np.ndarray] = {}
        self.cell: Any = _Shell()
        self.ends = mesh.cut.any(0)
        if self.ends[:2].any() and not self.ends[2]:
            raise UnsupportedError("A block that ends sideways needs two plates.", source="shell-crush")
        if settings.side == "free" and self.ends.any() and (settings.plates != "touching" or self.ends[:2].any()):
            raise UnsupportedError("Rigid plates that hold the wall keep their width.", advice="Use side='fixed'.")
        wavy = waviness(mesh.nodes, mesh.size, settings.seed) * (mesh.cut[:, 2:] == 0)
        self.x0 = mesh.nodes + settings.wave * self.thickness * wavy
        self._state()
        self.search_after = 0.25 * settings.margin * self.thickness
        self.near = self.thickness * (1 + settings.margin)

    # ---- set-up ---------------------------------------------------------

    def _patches(self) -> dict[str, np.ndarray]:
        """For every triangle: the six nodes around it, and how the slopes of the surface follow from their places."""
        m, t = self.mesh, self.mesh.triangles
        e = np.arange(len(t))[:, None]
        j, k = np.array([1, 2, 0]), np.array([2, 0, 1])
        # At an edge, no neighbour exists. Its place takes a point that lies as far beyond the side as the third corner
        # lies before it. If the side is glued to a plate, this mirror image really counts for the bending.
        edge = m.beside < 0
        glued = edge & (self.s.plates == "glued") & (m.cut[t[e, j], 2] != 0) & (m.cut[t[e, j], 2] == m.cut[t[e, k], 2])
        other, q = np.divmod(np.where(edge, 0, m.beside), 3)  # the triangle beyond each side, and its far corner
        far = np.where(edge, t[:, :1], t[other, q])
        # both triangles share a side. Its first end here is the second end there.
        offset = m.shift[e, k] - m.shift[other, (q + 1) % 3]
        patch = np.concatenate([t, far], 1)
        shift = np.concatenate([m.shift, np.where(edge[..., None], m.shift[:, :1], m.shift[other, q] + offset)], 1)
        x = self.x0[patch] + shift * self.size0
        start, side = x[:, j], x[:, k] - x[:, j]
        foot = start + (np.einsum("eki,eki->ek", x[:, :3] - start, side) / (side**2).sum(2))[..., None] * side
        x[:, 3:] = np.where(edge[..., None], 2 * foot - x[:, :3], x[:, 3:])
        mirror = np.where(glued[..., None], (foot - x[:, :3]) / np.linalg.norm(foot - x[:, :3], axis=2)[..., None], 0)
        # flat coordinates of the triangle itself
        u, v = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]
        normal = np.cross(u, v)
        double = np.linalg.norm(normal, axis=1)
        first = u / np.linalg.norm(u, axis=1)[:, None]
        axes = np.stack([first, np.cross(normal / double[:, None], first)], 1)
        flat = np.einsum("eab,ejb->eja", axes, x[:, :3] - x[:, :1])
        own = _slopes(flat)
        # the neighbour is turned around the common side until it lies in the same plane
        a, b = flat[:, j], flat[:, k]
        side = b - a
        length = np.linalg.norm(side, axis=2)
        along = side / length[..., None]
        out = np.stack([along[..., 1], -along[..., 0]], -1)
        reach = x[:, 3:] - x[:, j]
        real = (x[:, k] - x[:, j]) / length[..., None]
        s = np.einsum("eki,eki->ek", reach, real)
        height = np.linalg.norm(reach - s[..., None] * real, axis=2)
        tip = a + s[..., None] * along + height[..., None] * out
        beside = _slopes(np.stack([a, b, tip], 2).reshape(-1, 3, 2)).reshape(-1, 3, 2, 3)
        mine = double[:, None] / length
        weight = np.where(edge, 0, mine / (mine + height))
        area = 0.5 * double
        # lengths are counted against the average over the three sides, so that the start is free of strain
        slope = (1 - weight)[..., None, None] * np.einsum("eaj,ejb->eab", own, x[:, :3])[:, None]
        rest = np.stack([x[:, j], x[:, k], x[:, 3:]], 2)
        there = np.einsum("ekaj,ekjb->ekab", beside, rest)
        slope = slope + weight[..., None, None] * there
        metric = np.einsum("ekac,ekbc->eab", slope, slope) / 3
        value, vector = np.linalg.eigh(metric)
        even = np.einsum("eai,ei,ebi->eab", vector, 1 / np.sqrt(value), vector)
        own, beside = np.einsum("eab,ebj->eaj", even, own), np.einsum("eab,ekbj->ekaj", even, beside)
        # The curvature follows from the heights of the three outer nodes above the plane of the triangle. First way:
        # the six nodes fix one parabolic surface. This is right for a wall with a given shape, but a wall that finds its
        # shape by itself becomes 7 to 10% too soft. Second way: the sum of the slopes over the three sides. This is right
        # for even meshes, but uneven ones become 11% too stiff. The mixture stays within about 2% for both.
        inside = np.einsum("eaj,eka->ekj", _slopes(flat), tip)  # shares of the corners, without the constant part
        inside[..., 0] += 1  # the first corner lies in the origin
        square = lambda p: np.stack([0.5 * p[..., 0] ** 2, 0.5 * p[..., 1] ** 2, p[..., 0] * p[..., 1]], -1)
        above = square(tip) - np.einsum("ekj,eja->eka", inside, square(flat))
        free = edge & ~glued  # nothing says how the wall bends across a free edge, so the smallest bending is taken
        turn = np.zeros_like(above)
        whole, part = ~free.any(1), free.any(1)
        turn[whole] = np.linalg.inv(above[whole]).transpose(0, 2, 1)  # outer node, component 11, 22, 12
        twice = np.array([1, 1, np.sqrt(0.5)])
        rows = np.where(free[part][..., None], 0, above[part] * twice)
        turn[part] = np.linalg.pinv(rows, rcond=1e-9).transpose(0, 2, 1) * twice
        sides = length * mine / (area[:, None] * height * (mine + height))
        sides = np.where(free, 0, sides)[..., None] * np.stack(
            [out[..., 0] ** 2, out[..., 1] ** 2, out[..., 0] * out[..., 1]], -1
        )
        # In a few triangles, the six nodes lie almost on one ellipse. Then the first way has no clear answer and gives
        # huge numbers, so only the second one counts.
        size = lambda a: np.abs(a).max((1, 2))
        unclear = size(turn) > 3 * size(sides)
        turn = np.where(unclear[:, None, None], sides, SIDES * sides + (1 - SIDES) * turn)
        tensor = np.stack([turn[..., [0, 2]], turn[..., [2, 1]]], -2)
        tensor = np.einsum("eab,ekbc,edc->ekad", even, tensor, even)
        turn = np.stack([tensor[..., 0, 0], tensor[..., 1, 1], tensor[..., 0, 1]], -1)
        up = normal / double[:, None]
        rise = np.einsum("eki,ei->ek", x[:, 3:] - x[:, :1], up)
        curved = np.einsum("eka,ek->ea", turn, rise)
        return {"patch": patch, "shift": shift, "own": own, "beside": beside, "weight": weight, "turn": turn,
                "area": area, "curved": curved, "mirror": mirror}  # fmt: skip

    def _state(self) -> None:
        c, s, m, n, e = self.cell, self.s, self.material, len(self.x0), len(self.mesh.triangles)
        young, poisson = m.small_strain
        yields = np.array(m.hardening, float).reshape(-1, 2)
        parts = self._patches()
        self.sound, self.young, thick = float(np.sqrt(young)), young, self.thickness
        c.nodes, c.elements, c.pairs, c.rubber, c.yields = n, e, 0, int(m.law == "rubber"), int(len(yields) > 0)
        c.youngs, c.poisson, c.shear, c.c1, c.c2, c.thick = (
            young,
            poisson,
            young / (2 + 2 * poisson),
            m.c1_MPa,
            m.c2_MPa,
            thick,
        )
        c.thins = int(s.thins)
        self._loading(c)
        mass = np.bincount(self.mesh.triangles.ravel(), np.repeat(parts["area"] * thick / 3, 3), n)
        self.total_mass = float(mass.sum())
        c.side_mass = s.side_mass * self.total_mass if s.side == "free" else 0.0
        c.side_damping, c.gap = 0.5 * self.sound / self.size0[0], 1.0
        self.parts = parts  # one triangle after the other; the engine works with blocks of several triangles
        self._own("patch", parts["patch"], np.int32)
        self._own("shift", parts["shift"])
        self._blocks("corner", parts["patch"], np.int32)
        self._blocks("offset", parts["shift"])
        for name in ("own", "beside", "weight", "turn", "curved", "mirror"):
            self._blocks(name, parts[name])
        self._blocks("area", parts["area"])
        c.blocks = -(-e // self.width)
        self.kept["area"][e:] = 0  # the triangles that fill up the last block
        for name, source in (("crosses", "offset"), ("glued", "mirror")):
            self._own(name, (self.kept[source].reshape(c.blocks, -1) != 0).any(1), np.uint8)
        for name, values in (
            ("x", self.x0),
            ("xo", self.x0),
            ("mass", mass),
            ("inertia", mass),
            ("stiffness", np.zeros(n)),
        ):
            self._own(name, values)
        for name in ("v", "f", "load"):
            self._own(name, np.zeros((n, 3)))
        ends = self.mesh.cut[:, 2]
        holds = s.plates != "touching"  # a hinge holds the edge too, but the wall can turn there
        self._own("held", np.repeat(((ends != 0) & holds)[:, None], 3, 1))
        # The wall may come as close to a plate as half of its thickness. An edge stands on the plate from the start.
        below = np.column_stack([self.x0[:, 2], self.size0[2] - self.x0[:, 2]])
        touch = np.where(
            np.column_stack([ends == -1, ends == 1]),
            -2.0 if holds else 0.0,
            np.minimum(0.5 * s.apart * thick, 0.9 * below),
        )
        self._own("touch", touch)
        c.plates, c.plate_friction = int(self.ends[2] and s.contact), s.plate_friction
        self._blocks("before", np.tile([1.0, 1.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], (e, 1)))
        self._own("plastic", np.zeros((c.blocks, LAYERS, 3, self.width)))
        self._own("hard", np.zeros((c.blocks, LAYERS, self.width)))
        self._table(yields)
        # for each layer: the stress at which it yields, and how fast this stress grows with the plastic strain
        first = [self.kept[name][0] for name in ("table_stress", "table_slope")] if len(yields) else [0.0, 0.0]
        self._own("yield", np.broadcast_to(np.array(first)[:, None], (c.blocks, LAYERS, 2, self.width)))
        for name in ("begin", "near"):
            self._own(name, np.zeros(n + 1), np.int32)
        self._own("near_shift", np.zeros(3))
        self._own("grip", np.zeros((n, 2, 6)))
        self._own("plate_grip", np.zeros((n, 2, 2)))
        c.reach, c.k = s.apart * thick, 0.5 * young * float(np.median(parts["area"])) / thick
        c.plate_k = 10 * c.k  # the edges carry the whole load, so they must not sink into the plates
        self.c, self.looks = c, 0
        self.swing = np.random.default_rng(1).normal(size=3 * n)
        self.dt = self._stable(60)
        if c.side_mass:
            self.dt = min(self.dt, 0.5 * np.sqrt(s.side_mass) * float(self.size0[:2].min()) / self.sound)

    def _blocks(self, name: str, values: np.ndarray, kind: Any = np.float64) -> None:
        """Rearrange the values of all triangles: blocks of `width` triangles, and in each block one entry after the other."""
        flat = np.asarray(values).reshape(len(values), -1)
        flat = np.concatenate([flat, np.repeat(flat[:1], -len(flat) % self.width, 0)])
        self._own(name, flat.reshape(-1, self.width, flat.shape[1]).transpose(0, 2, 1), kind)

    def hardening(self) -> np.ndarray:
        """The plastic strain in the layers of every triangle (one row for each triangle)."""
        blocks = self.kept["hard"].reshape(-1, LAYERS, self.width)
        return np.asarray(blocks.transpose(0, 2, 1).reshape(-1, LAYERS)[: len(self.mesh.triangles)])

    def _stable(self, rounds: int) -> float:
        """The time step that the fastest swing allows. It is found by shaking the wall again and again."""
        c, x, f = self.c, self.kept["x"], self.kept["f"]
        kept = {k: getattr(c, k) for k in ("yields", "pairs", "plates", "out_x", "out_y", "out_z", "stored", "broken")}
        place, force, mass = x.copy(), f.copy(), np.repeat(self.kept["mass"], 3)
        tiny = 1e-6 * self.thickness
        c.trial, c.yields, c.pairs, c.plates = 1, 0, 0, 0
        f[:] = 0
        self.forces(ctypes.byref(c))
        rest, fastest = f.copy(), 0.0
        for _ in range(rounds):
            u = self.swing / np.abs(self.swing).max()
            x[:], f[:] = place + tiny * u, 0
            self.forces(ctypes.byref(c))
            self.swing = (rest - f) / tiny / mass
            fastest = float(np.sqrt((self.swing * mass) @ self.swing / ((u * mass) @ u)))
        x[:], f[:], c.trial = place, force, 0
        for k, v in kept.items():
            setattr(c, k, v)
        return float(self.s.step * 2 / np.sqrt(fastest)) if fastest > 0 else self.dt

    def _time_step(self) -> float:
        self.looks += 1
        if self.looks % 40 == 0:
            self.now = min(self.dt, self._stable(6))
        return getattr(self, "now", self.dt)

    # ---- walls that could touch -----------------------------------------

    def _pairs(self) -> None:
        """For every node, the triangles that it could touch before the next search.

        A triangle that lies close to the node along the wall from the start is no partner.
        """
        c, m = self.c, self.mesh
        size = np.array([c.new_x, c.new_y, c.new_z])
        x = self.kept["x"].reshape(-1, 3)
        corners = x[m.triangles] + m.shift * size
        c.longest = float(np.linalg.norm(corners - corners.mean(1)[:, None], axis=2).max())
        node, triangle, copy, _ = near_triangles(x, corners, size, self.near, self.ends)
        start = self.x0[m.triangles] + m.shift * self.size0
        ok = distances(node, triangle, copy, self.x0, start, self.size0) > self.s.fold * self.thickness
        node, triangle, copy = node[ok], triangle[ok], copy[ok]
        c.pairs = len(node)
        self._own("begin", np.concatenate([[0], np.cumsum(np.bincount(node, minlength=len(x)))]), np.int32)
        self._own("near", triangle, np.int32)
        self._own("near_shift", copy)
        self.listed = x.copy(), size

    def _shape(self) -> dict[str, np.ndarray]:
        return {
            "nodes_mm": self.kept["x"].reshape(-1, 3).copy(),
            "triangles": self.mesh.triangles,
            "triangle_shift": self.mesh.shift,
            "thickness_mm": np.array([self.thickness]),
            "size_mm": np.array([self.c.new_x, self.c.new_y, self.c.new_z]),
            "nodes_at_start_mm": self.x0,
            "size_at_start_mm": self.size0,
            "ends": self.ends,
            "plastic_strain": self.hardening().max(1),
        }


def share_too_close(shape: dict[str, np.ndarray]) -> float:
    """Share of the solid that lies inside of another wall at the end of a test.

    Two walls touch when their middle surfaces are one thickness apart. The first tenth of this distance belongs to the
    contact itself, which works like a stiff spring. The walls beside a sharp fold count as one wall.
    """
    x, start, size = shape["nodes_mm"], shape["nodes_at_start_mm"], shape["size_mm"]
    triangles, shift, thick = shape["triangles"], shape["triangle_shift"], float(shape["thickness_mm"][0])
    corners = x[triangles] + shift * size
    node, triangle, copy, apart = near_triangles(x, corners, size, thick, shape["ends"])
    first = start[triangles] + shift * shape["size_at_start_mm"]
    ok = distances(node, triangle, copy, start, first, shape["size_at_start_mm"]) > 1.6 * thick
    distance = np.full(len(x), np.inf)
    np.minimum.at(distance, node[ok], apart[ok])
    area = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    weight = np.bincount(triangles.ravel(), np.repeat(area / 3, 3), len(x))
    inside = np.maximum(0.9 - distance / thick, 0) / 2  # each of the two walls counts its own half
    return float(weight @ inside / weight.sum())


def _slopes(flat: np.ndarray) -> np.ndarray:
    """For triangles in a plane: the slope (2 rows) of a linear function follows from its values at the three corners."""
    a, b, c = flat[:, 0], flat[:, 1], flat[:, 2]
    double = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    dx = np.column_stack([b[:, 1] - c[:, 1], c[:, 1] - a[:, 1], a[:, 1] - b[:, 1]])
    dy = np.column_stack([c[:, 0] - b[:, 0], a[:, 0] - c[:, 0], b[:, 0] - a[:, 0]])
    return np.stack([dx, dy], 1) / double[:, None, None]


def crush_shells(mesh: ShellMesh, thickness_mm: float, material: Material, **changes: Any) -> StrutResult:
    """Crush one repeating block of thin walls along its last direction."""
    s = replace(ShellSettings(), **changes)
    if s.side not in ("free", "fixed"):
        raise RefereeError(f"side must be 'free' or 'fixed', not '{s.side}'.")
    if s.plates not in ("glued", "hinged", "touching"):
        raise RefereeError(f"plates must be 'glued', 'hinged' or 'touching', not '{s.plates}'.")
    return ShellCrush(mesh, thickness_mm, material, s).run()
