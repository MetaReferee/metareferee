"""Crush solids in space that are made of small bricks. The calculation itself stands in solids.c.

Units: millimetres and megapascals, and the mass density is 1.
"""

from __future__ import annotations

import ctypes
import functools
import pathlib
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy import sparse

from metareferee.core.cards_in import Material
from metareferee.engines.native.compiler import fields, translated
from metareferee.engines.native.fast import threads_for
from metareferee.engines.native.shells import _close, to_triangles, waviness
from metareferee.engines.native.struts import StrutCrush, StrutResult
from metareferee.errors import RefereeError, UnsupportedError
from metareferee.geometry.bricks import BrickMesh, determinants, openings, point_slopes

SOURCE = pathlib.Path(__file__).with_name("solids.c")
STABLE = 1 / np.sqrt(3)
"""Largest stable time step of a cube, times the speed of sound and divided by its edge."""


class _Solid(ctypes.Structure):
    _fields_ = fields(SOURCE, "Solid")


def load(path: pathlib.Path) -> ctypes.CDLL:
    lib, pointer = ctypes.CDLL(str(path)), ctypes.POINTER(_Solid)
    lib.solid_bytes.restype = ctypes.c_int64
    lib.solid_loading.restype = lib.solid_measure.restype = lib.solid_weigh.restype = ctypes.c_double
    lib.solid_loading.argtypes, lib.solid_weigh.argtypes = [pointer, ctypes.c_double], [pointer, ctypes.c_double]
    lib.solid_measure.argtypes = lib.solid_forces.argtypes = [pointer]
    lib.solid_steps.argtypes = [pointer, ctypes.c_int64]
    lib.solid_steps.restype = lib.solid_forces.restype = None
    if lib.solid_bytes() != ctypes.sizeof(_Solid):
        raise OSError(f"{path} belongs to another version of this program")
    return lib


@functools.cache
def library() -> ctypes.CDLL | None:
    return translated(SOURCE, load)


@dataclass(frozen=True)
class SolidSettings:
    """Numerical settings. They are ratios, so they fit every size and every material."""

    strain: float = 0.5
    speed: float = 1e-3  # highest loading speed divided by the speed of sound in a thin bar
    friction: float = 0.4
    damping: float = 0.1  # times the speed of sound divided by the height of the block
    viscosity: float = 0.06
    step: float = 0.7  # share of the largest stable time step
    average: float = 0.95  # share of the volume change taken from the average of a brick, against locking
    contact_distance: float = 0.1  # surfaces begin to push at this distance, times the edge of a brick
    guard: float = 0.05  # a weak push against bricks that turn inside out, times the side-restrained stiffness
    guard_start: float = 0.2
    slowest_step: float = 0.5  # bricks that would need a step below this share of the first one get more mass
    free_mass: float = (
        0.01  # share of the mass that the smallest bricks may always get, so that they do not slow down all
    )
    flaw: float = 0.05  # the solid is a little wavy from the start, by this share of its thickness
    seed: int = 20260101
    side: str = "free"
    side_mass: float = 0.01
    contact: bool = True
    plates: str = "glued"  # if the block ends at two plates: is the solid "glued" to them, or only "touching"?
    plate_friction: float = 0.4


class SolidCrush(StrutCrush):
    """One block of bricks. The load runs along the last direction.

    If the mesh is cut in this direction, the block stands between two rigid plates. If it is cut sideways too, it is a
    single piece, like a printed sample. The samples and the energy account are those of the engine for struts.
    """

    def __init__(
        self,
        mesh: BrickMesh,
        thickness_mm: float,
        material: Material,
        settings: SolidSettings,
        slow: tuple[float, float] | None = None,
        threads: int | None = None,
    ) -> None:
        lib = library()
        if lib is None:
            raise UnsupportedError(
                "The engine for solids needs a C compiler.", advice="Install gcc or clang. On Ubuntu: apt install gcc"
            )
        self.s: Any = settings
        self.lib, self.material, self.mesh, self.thickness = lib, material, mesh, float(thickness_mm)
        self.forces, self.steps = lib.solid_forces, lib.solid_steps
        self.size0, self.slow, self.plane = mesh.size.astype(float), slow or (0.0, 0.0), False
        self.kept: dict[str, np.ndarray] = {}
        self.cell: Any = _Solid()
        self.ends = mesh.cut.any(0)
        if self.ends[:2].any() and not self.ends[2]:
            raise UnsupportedError("A block that ends sideways needs two plates.", source="solid-crush")
        if settings.side == "free" and self.ends.any() and (settings.plates != "touching" or self.ends[:2].any()):
            raise UnsupportedError("Rigid plates that hold the solid keep their width.", advice="Use side='fixed'.")
        wavy = waviness(mesh.nodes, mesh.size, settings.seed) * (mesh.cut[:, 2:] == 0)
        self.x0 = mesh.nodes + settings.flaw * self.thickness * wavy
        self.threads = threads or threads_for(4 * len(mesh.bricks))
        self._state()

    # ---- set-up ---------------------------------------------------------

    def _state(self) -> None:
        c, s, m, b, n, e = self.cell, self.s, self.material, self.mesh, len(self.x0), len(self.mesh.bricks)
        young, poisson = m.small_strain
        yields = np.array(m.hardening, float).reshape(-1, 2)
        x = self.x0[b.bricks] + b.shift * b.size
        volume, corner0 = determinants(x), openings(x)
        if volume.min() <= 0 or corner0.min() <= 0:
            raise RefereeError("The mesh contains a bad brick.", source="solid-crush")
        self.sound, self.young, stiff = float(np.sqrt(young)), young, m.side_restrained_MPa
        self.fastest = float(np.sqrt(stiff))
        c.nodes, c.elements, c.pairs, c.rubber, c.yields = n, e, 0, int(m.law == "rubber"), int(len(yields) > 0)
        c.threads, self.c = self.threads, c
        c.shear = young / (2 + 2 * poisson)
        c.lam = stiff - 2 * c.shear
        c.c1, c.c2, c.bulk = m.c1_MPa, m.c2_MPa, m.bulk_MPa
        c.average, c.viscosity = s.average, s.viscosity * self.fastest
        c.guard, c.guard_start = s.guard * stiff, s.guard_start
        self._loading(c)
        whole = volume.sum(1)
        self.edge = float(np.cbrt(np.median(whole)))
        mass = np.bincount(b.bricks.ravel(), np.repeat(whole / 8, 8), n)
        self.total_mass = float(mass.sum())
        c.side_mass = s.side_mass * self.total_mass if s.side == "free" else 0.0
        c.side_damping, c.gap = 0.5 * self.sound / self.size0[0], 1.0
        for name, values in (("x", self.x0), ("xo", self.x0), ("mass", mass), ("inertia", mass),
                             ("stiffness", np.zeros(n)), ("shift", b.shift), ("volume", whole), ("corner0", corner0),
                             ("length", np.zeros(e)), ("force", np.zeros((e, 8, 3))), ("hard", np.zeros(e)),
                             ("stress", np.zeros((e, 6, 8))), ("plastic", np.zeros((e, 8))),
                             ("resistance", np.zeros(e))):  # fmt: skip
            self._own(name, values)
        for name in ("v", "f", "load"):
            self._own(name, np.zeros((n, 3)))
        self._own("corner", b.bricks, np.int32)
        self._own("watch", np.zeros(e), np.uint8)
        self._own("limit", np.full((e, 8), yields[0, 0] if len(yields) else np.inf))
        begin = np.zeros(1)
        if c.rubber:
            inverse = np.linalg.inv(np.einsum("qda,eai->eqdi", point_slopes(), x))  # point, axis, direction
            begin = np.concatenate([inverse.transpose(0, 2, 3, 1).reshape(e, 72), volume], 1)
        self._own("begin", begin)
        self._table(yields)
        order = np.argsort(b.bricks.ravel(), kind="stable")
        self._own("slot", order, np.int32)
        self._own("first", np.concatenate([[0], np.cumsum(np.bincount(b.bricks.ravel(), minlength=n))]), np.int32)
        self._contact(c, n)
        self.first_length = self._length()
        c.dt = self._time_step()

    def _code(self, place: np.ndarray, node: np.ndarray, cell: np.ndarray) -> np.ndarray:
        """One number for a node of the surface, a second node, and the copy of the block in which this one lies."""
        return np.asarray((place * len(self.x0) + node) * 27 + (cell + 1) @ np.array([9, 3, 1]))

    def _neighbours(self) -> np.ndarray:
        """All pairs of nodes on the surface that share a brick, as sorted numbers."""
        b, place, found = self.mesh, np.full(len(self.x0), -1), [np.zeros(0, int)]
        place[self.surface] = np.arange(len(self.surface))
        for one in range(8):
            for two in range(8):
                ok = (place[b.bricks[:, one]] >= 0) & (place[b.bricks[:, two]] >= 0)
                step = b.shift[ok, two] - b.shift[ok, one]
                found.append(np.unique(self._code(place[b.bricks[ok, one]], b.bricks[ok, two], step)))
        return np.unique(np.concatenate(found))

    def _contact(self, c: Any, n: int) -> None:
        s, b, ends = self.s, self.mesh, self.mesh.cut[:, 2]
        self.surface = np.unique(b.skin)
        self.beside = self._neighbours()
        bricks = np.arange(0, b.bricks.size + 1, 8)
        table = sparse.csr_matrix((np.ones(b.bricks.size), b.bricks.ravel(), bricks), (len(b.bricks), n))
        self.around = (table.T @ table).tocsr()  # which nodes share a brick
        c.skin = len(self.surface)
        self._own("skin_node", self.surface, np.int32)
        self._own("triangle", b.skin, np.int32)
        self._own("triangle_shift", b.skin_shift)
        self._own("near_first", np.zeros(len(self.surface) + 1), np.int32)
        self._own("near", np.zeros(1), np.int32)
        self._own("near_shift", np.zeros(3))
        self._own("layer", np.zeros(len(self.surface)))
        self._own("grip", np.zeros((len(self.surface), 2, 6)))
        self.reach, c.k = s.contact_distance * self.edge, self.material.side_restrained_MPa * self.edge
        self.search_after, self.near = 0.2 * self.edge, self.reach + 0.8 * self.edge
        holds = s.plates != "touching"
        self._own("held", np.repeat(((ends != 0) & holds)[:, None], 3, 1))
        below = np.column_stack([self.x0[:, 2], self.size0[2] - self.x0[:, 2]])
        at_plate = np.column_stack([ends == -1, ends == 1])
        self._own("touch", np.where(at_plate, -2.0 if holds else 0.0, np.minimum(self.reach, 0.9 * below)))
        self._own("plate_grip", np.zeros((n, 2, 2)))
        c.plates, c.plate_friction = int(self.ends[2] and s.contact), s.plate_friction
        c.plate_k, c.plate_reach = c.k, self.reach

    def _length(self) -> float:
        """The length that limits the time step. The smallest bricks get a little more mass and do not count."""
        shortest = float(self.lib.solid_measure(ctypes.byref(self.cell)))
        length = np.array(self.kept["length"])
        order = np.argsort(length)
        length, volume = length[order], np.array(self.kept["volume"])[order]
        # with the first k bricks at one common length, the added mass is the sum of volume * ((common / length)**2 - 1)
        common = np.sqrt((self.s.free_mass * volume.sum() + np.cumsum(volume)) / np.cumsum(volume / length**2))
        fits = np.append(common[:-1] <= length[1:], True)
        return max(shortest, float(common[np.argmax(fits)]))

    def _time_step(self) -> float:
        c = self.cell
        limit = max(self._length(), self.s.slowest_step * self.first_length)
        if c.side_mass:  # the light free sides may not swing faster than the bricks
            limit = min(limit, 0.5 * np.sqrt(self.s.side_mass) * float(self.size0[:2].min()))
        self.added = float(self.lib.solid_weigh(ctypes.byref(c), limit)) / self.total_mass
        self.most_added = max(getattr(self, "most_added", 0.0), self.added)
        return float(self.s.step * STABLE * limit / self.fastest)

    # ---- walls that could touch -----------------------------------------

    def _pairs(self) -> None:
        """For every node of the surface, the triangles that it could touch before the next search.

        A triangle is no partner if it lies close to the node from the start and one of its corners shares a brick with
        it, because both then belong to the same piece of surface. The distance alone would not be enough: a gap may be
        as narrow as a single brick. In a sharp corner between two struts, the bricks are narrow, so there a node also
        belongs to the triangles that are two bricks away.
        """
        c, b = self.c, self.mesh
        size = np.array([c.new_x, c.new_y, c.new_z])
        x = self.kept["x"].reshape(-1, 3)
        self.listed = x.copy(), size
        if not len(b.skin):
            return  # a full block has no surface
        corners = x[b.skin] + b.skin_shift * size
        middle, p = corners.mean(1), x[self.surface]
        around = float(np.linalg.norm(corners - middle[:, None], axis=2).max())
        c.longest = around
        node, triangle, shift = _close(p, middle, size, self.near + around, self.ends)
        ok = to_triangles(p[node], corners[triangle] + shift[:, None] * size) < self.near
        node, triangle, shift = node[ok], triangle[ok], shift[ok]
        start = (self.x0[b.skin] + b.skin_shift * self.size0)[triangle] + shift[:, None] * self.size0
        apart, last = to_triangles(self.x0[self.surface][node], start), len(self.beside) - 1
        near = apart <= 1.3 * self.edge
        ok = np.ones(len(node), bool)
        for k in range(3):
            cell = b.skin_shift[triangle, k] + np.rint(shift).astype(int)
            code = self._code(node, b.skin[triangle, k], cell)
            same = self.beside[np.minimum(np.searchsorted(self.beside, code), last)] == code
            ok &= ~(near & same & (np.abs(cell) <= 1).all(1))
        corner = np.flatnonzero(ok & (apart <= 0.5 * self.edge))
        for k in range(3):  # do both nodes share a neighbour?
            one, two = self.around[self.surface[node[corner]]], self.around[b.skin[triangle[corner], k]]
            ok[corner[np.asarray(one.multiply(two).sum(1)).ravel() > 0]] = False
        node, triangle, shift = node[ok], triangle[ok], shift[ok]
        layer = np.full(len(p), self.reach)  # nothing may push at the start, however narrow a gap is
        np.minimum.at(layer, node, 0.9 * apart[ok])
        self._own("layer", layer)
        order = np.argsort(node, kind="stable")
        c.pairs = len(node)
        self._own("near_first", np.concatenate([[0], np.cumsum(np.bincount(node, minlength=len(p)))]), np.int32)
        self._own("near", triangle[order], np.int32)
        self._own("near_shift", shift[order])

    def _shape(self) -> dict[str, np.ndarray]:
        n, plastic = len(self.x0), self.kept["plastic"].reshape(-1, 8)
        most = np.zeros(n)
        np.maximum.at(most, self.mesh.bricks.ravel(), plastic.ravel())
        return {
            "nodes_mm": self.kept["x"].reshape(-1, 3).copy(),
            "bricks": self.mesh.bricks,
            "brick_shift": self.mesh.shift,
            "triangles": self.mesh.skin,
            "triangle_shift": self.mesh.skin_shift,
            "size_mm": np.array([self.c.new_x, self.c.new_y, self.c.new_z]),
            "nodes_at_start_mm": self.x0,
            "size_at_start_mm": self.size0,
            "ends": self.ends,
            "plastic_strain": most,
        }


def crush_solid(mesh: BrickMesh, thickness_mm: float, material: Material, **changes: Any) -> StrutResult:
    """Crush one block of bricks along its last direction."""
    s = replace(SolidSettings(), **changes)
    if s.side not in ("free", "fixed"):
        raise RefereeError(f"side must be 'free' or 'fixed', not '{s.side}'.")
    if s.plates not in ("glued", "touching"):
        raise RefereeError(f"plates must be 'glued' or 'touching', not '{s.plates}'.")
    crush = SolidCrush(mesh, thickness_mm, material, s)
    result = crush.run()
    result.health["added_mass_share"] = crush.most_added
    return result
