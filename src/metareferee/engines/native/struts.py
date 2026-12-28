"""Crush lattices made of struts in space, or of walls in the plane. The calculation itself stands in struts.c.

Every strut is a chain of beam elements. Units: millimetres and megapascals, and the mass density is 1.
"""

from __future__ import annotations

import ctypes
import functools
import pathlib
import time
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree

from metareferee.core.cards_in import Material
from metareferee.core.design import Struts
from metareferee.core.progress import roughly, tell
from metareferee.engines.frames import Pattern
from metareferee.engines.native.compiler import fields, translated
from metareferee.errors import RefereeError, UnsupportedError
from metareferee.geometry.struts import normalise

SOURCE = pathlib.Path(__file__).with_name("struts.c")
CHECK_EVERY = 50
"""Steps between two looks at the samples and at the list of struts that could touch."""
FIBRES, TABLE = 24, 2048


class _Lattice(ctypes.Structure):
    _fields_ = fields(SOURCE, "Lattice")


def load(path: pathlib.Path) -> ctypes.CDLL:
    lib, pointer = ctypes.CDLL(str(path)), ctypes.POINTER(_Lattice)
    lib.lattice_bytes.restype, lib.lattice_loading.restype = ctypes.c_int64, ctypes.c_double
    lib.lattice_width.restype = ctypes.c_int64
    lib.lattice_loading.argtypes = [pointer, ctypes.c_double]
    lib.lattice_steps.argtypes, lib.lattice_forces.argtypes = [pointer, ctypes.c_int64], [pointer]
    lib.lattice_steps.restype = lib.lattice_forces.restype = None
    if lib.lattice_bytes() != ctypes.sizeof(_Lattice):
        raise OSError(f"{path} belongs to another version of this program")
    return lib


@functools.cache
def library() -> ctypes.CDLL | None:
    return translated(SOURCE, load)


@dataclass(frozen=True)
class StrutSettings:
    """Numerical settings. They are ratios, so they fit every size and every material."""

    strain: float = 0.5
    speed: float = 1e-3  # highest loading speed divided by the speed of sound in a thin bar
    friction: float = 0.4
    damping: float = 0.1  # times the speed of sound divided by the cell height
    longest: float = 1.25  # length of an element divided by the diameter of the strut, if there are enough elements
    fewest: int = 6  # elements of the shortest strut
    most: int = 24
    step: float = 0.7  # share of the largest stable time step
    bow: float = 0.01  # every strut is bent a little from the start, by this share of its diameter
    pattern: float = 0.05  # second flaw in the shape of the first buckling pattern, as a share of the thinnest diameter
    rigid: float = 0.55  # part of each joint that counts as rigid, times the length on which its struts overlap
    root: float = 0.0  # newer rule instead of `rigid`: a strut gives way as if it began this many radii inside of the
    # surface of the joint. 0: the older rule
    firm: float = 0.8  # with the newer rule, at most this many radii next to the middle of a joint count as rigid
    fold: float = np.inf  # and the strut yields where it leaves the joint, or this many radii away from its middle
    seed: int = 20260101
    side: str = "free"
    side_mass: float = 0.01
    contact: bool = True
    margin: float = 0.5  # reach of the list of struts that could touch, in radii
    twist: bool = False  # can a strut that is twisted yield? In the older rule, only stretching and bending yield
    corner: float = 0.0  # struts of the same joint touch when they have come this much closer; 0 is the older rule
    plates: str = "glued"  # if the block ends at two plates: is every strut "glued" to them, or only "hinged"?


@dataclass
class StrutResult:
    outcome: str
    reason: str
    history: dict[str, np.ndarray]
    shape: dict[str, np.ndarray]
    health: dict[str, Any]
    steps: int
    seconds: float


def round_section() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two rings of twelve fibres for a round strut of radius 1: positions and shares of the area.

    The radii and shares are those of Gauss's rule for a disc. The stiffness in bending is exact. The moment at which the
    whole section yields is right within 1.7% for every direction of bending, and within 0.01% on average.
    """
    r, share = np.array([0.3550510257216822, 0.8449489742783178]), np.array([0.3639172365120645, 0.6360827634879355])
    angle = np.arange(12) * np.pi / 6 + np.array([[0.0], [np.pi / 12]])
    return (r[:, None] * np.cos(angle)).ravel(), (r[:, None] * np.sin(angle)).ravel(), np.repeat(share / 12, 12)


def flat_section() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """24 layers of a flat wall with the half thickness 1. The bending stiffness is exact."""
    y = (np.arange(FIBRES) + 0.5) * 2 / FIBRES - 1
    y *= np.sqrt((1 / 3) / np.mean(y**2))
    return y, np.zeros(FIBRES), np.full(FIBRES, 1 / FIBRES)


def _softer(count: int, more: np.ndarray) -> np.ndarray:
    """How much more easily the first and the last element of a strut give way: against stretch and twist, and against
    bending. The arms at its ends reach further than the rigid part of the joints, namely to the place where the strut
    folds. more: this extra length at both ends, as a share of the length of all elements.

    So a strut stretches and twists as if it were longer by the extra length. It also bends in this way if its ends move
    sideways against each other: then the moment is highest at the ends, and zero in the middle.
    """
    soft = np.ones((count, 2))
    ends = 1 / (1 + ((0.5 + more) ** 3 - 0.5**3) / (0.5**3 - (0.5 - 1 / count) ** 3))
    soft[[0, -1]] = np.column_stack([1 / (1 + more * count), ends])
    return soft


def highest_frequency(
    nodes: np.ndarray, vector: np.ndarray, arm: np.ndarray, resist: np.ndarray, mass: np.ndarray, turning: np.ndarray
) -> float:
    """Highest angular frequency of a set of straight beams that hang on stiff arms at their nodes.

    nodes:  numbers of the two nodes of every beam. vector: from its beginning to its end. arm: from nodes to its ends.
    resist: stiffness of every beam against stretching (E A), bending (E I) and twisting (G J).
    mass, turning: of every node.
    """
    length = np.linalg.norm(vector, axis=1)
    along = vector / length[:, None]
    second = np.cross(along, np.eye(3)[np.argmin(np.abs(along), axis=1)])
    second /= np.linalg.norm(second, axis=1)[:, None]
    third, e = np.cross(along, second), len(length)
    k = np.zeros((e, 12, 12))  # movement and turning of the first end, then of the second end
    pull, bend, twist = (resist / length[:, None] ** [1, 3, 1]).T
    for axis, at, value in ((along, 0, pull), (along, 3, twist)):
        row = np.zeros((e, 12))
        row[:, at : at + 3], row[:, at + 6 : at + 9] = -axis, axis
        k += value[:, None, None] * row[:, :, None] * row[:, None, :]
    shape = np.array([[12, 6, -12, 6], [6, 4, -6, 2], [-12, -6, 12, -6], [6, 2, -6, 4]], float)
    for side, turn in ((second, third), (third, -second)):
        rows = np.zeros((e, 4, 12))
        rows[:, 0, :3] = rows[:, 2, 6:9] = side
        rows[:, 1, 3:6] = rows[:, 3, 9:] = turn * length[:, None]
        k += bend[:, None, None] * np.einsum("eai,ab,ebj->eij", rows, shape, rows)
    move = np.tile(np.eye(12), (e, 1, 1))
    for end in range(2):  # an arm that turns also moves the end of the beam
        x, y, z = arm[:, end].T
        o = np.zeros(e)
        move[:, 6 * end : 6 * end + 3, 6 * end + 3 : 6 * end + 6] = np.array(
            [[o, z, -y], [-z, o, x], [y, -x, o]]
        ).transpose(2, 0, 1)
    k = np.einsum("eai,eab,ebj->eij", move, k, move)
    dof = (6 * nodes[:, :, None] + np.arange(6)).reshape(e, 12)
    light = 1 / np.sqrt(np.column_stack([np.repeat(mass[:, None], 3, 1), np.repeat(turning[:, None], 3, 1)]).ravel())
    k *= light[dof][:, :, None] * light[dof][:, None, :]
    size = 6 * len(mass)
    whole = coo_matrix(
        (k.ravel(), (np.repeat(dof, 12, 1).ravel(), np.tile(dof, (1, 12)).ravel())), (size, size)
    ).tocsr()
    start = np.random.default_rng(1).normal(size=size)
    return float(np.sqrt(eigsh(whole, k=1, which="LA", tol=1e-3, v0=start, return_eigenvectors=False)[0]))


class StrutCrush:
    """One repeating block of a lattice, or any other set of struts when no direction repeats.

    shape: struts with positions as shares of the block. size_mm: the three (or two) edge lengths of the block.
    The load runs along the last direction.
    ends: directions in which the block ends instead of repeating, see `geometry.struts.cut_block`. If it ends in the
    last direction, it stands between two rigid plates, and all struts that reach a plate are fixed to it.
    """

    def __init__(
        self,
        shape: Struts,
        size_mm: np.ndarray,
        material: Material,
        settings: StrutSettings,
        slow: tuple[float, float] | None = None,
        pattern: Pattern | None = None,
        ends: tuple[bool, bool, bool] = (False, False, False),
    ) -> None:
        """slow: strain up to which the test is slow, and its speed. pattern: shape of the second part of the flaw."""
        lib = library()
        if lib is None:
            raise UnsupportedError(
                "The engine for struts needs a C compiler.", advice="Install gcc or clang. On Ubuntu: apt install gcc"
            )
        self.s, self.material = settings, material
        self.forces, self.steps = lib.lattice_forces, lib.lattice_steps
        self.ends = np.asarray(ends, bool)
        if self.ends.any() and not (self.ends[2] and shape.dim == 3 and settings.side == "fixed"):
            raise UnsupportedError(
                "A block of struts that ends needs three dimensions, two plates, and side='fixed'.",
                source="strut-crush",
            )
        shape, size = shape if self.ends.any() else normalise(shape), np.asarray(size_mm, float)
        self.plane = shape.dim == 2
        if self.plane:  # a plane lattice stands upright in space and has the depth 1
            up = lambda a: np.column_stack([a[:, 0], np.zeros(len(a)), a[:, 1]])
            nodes, moved, size = up(shape.nodes_fraction), up(shape.shift), np.array([size[0], 1.0, size[1]])
        else:
            nodes, moved = shape.nodes_fraction, shape.shift.astype(float)
        self.size0, self.joints, self.slow = size, nodes, slow or (0.0, 0.0)
        self.from_to = np.stack([shape.start, shape.end], 1), np.stack([np.zeros_like(moved), moved], 1)
        self.kept: dict[str, np.ndarray] = {}
        self.cell = _Lattice()
        self._build(nodes * size, shape, moved, pattern)
        self._state()
        self.search_after = 0.25 * settings.margin * float(self.radius.min())
        self.near = 2 * float(self.radius.max()) * (1 + settings.margin)  # all pairs that are closer are in the list

    # ---- set-up ---------------------------------------------------------

    def _arms(self, shape: Struts, moved: np.ndarray) -> np.ndarray:
        """Length at both ends of every strut that counts as rigid: for the first stiffness, and for yielding.

        Two struts with the radius r that meet at an angle a overlap up to the distance r / tan(a / 2) from the joint.
        A thin strut leaves a thick one at its side or, if both lie almost in line, at its round end. A thin neighbour
        hardly holds a thick strut, so it counts as if both were thin.
        A joint gives way a little, so less than this length is rigid at first. But the thick joint does not yield, so
        the strut folds only where it leaves the joint.
        """
        vector = (self.joints[shape.end] - self.joints[shape.start] + moved) * self.size0
        length = np.linalg.norm(vector, axis=1)
        joint = np.concatenate([shape.start, shape.end])
        way = np.concatenate([vector, -vector]) / np.tile(length, 2)[:, None]
        radius, arm = np.tile(shape.radius_mm, 2), np.zeros(2 * len(length))
        for k in range(len(joint)):
            others = np.flatnonzero(joint == joint[k])
            others = others[others != k]
            c = np.clip(way[others] @ way[k], -1, 1)
            wide, across = radius[others], np.sqrt(np.maximum(1 - c**2, 1e-12))
            overlap = wide * (1 + c) / across
            if self.s.root:
                thin = np.minimum(radius[k], wide)
                end = np.sqrt(np.maximum(wide**2 - radius[k] ** 2, 0))
                overlap = np.where(radius[k] + wide * c > 0, (wide + thin * c) / across, end)
            arm[k] = overlap.max(initial=0.0)
        arm = arm.reshape(2, -1)
        if not self.s.root:
            return np.tile(np.minimum(self.s.rigid * arm, 0.25 * length), (2, 1, 1))
        r = shape.radius_mm
        surface = np.minimum(np.minimum(arm, self.s.fold * r), 0.25 * length)
        stiff = np.minimum(np.clip(arm - self.s.root * r, 0, self.s.firm * r), surface)
        return np.stack([stiff, surface if len(self.material.hardening) else stiff])

    def _build(self, joints: np.ndarray, shape: Struts, moved: np.ndarray, pattern: Pattern | None) -> None:
        """Cut every strut into elements and bend it a little."""
        s, rng = self.s, np.random.default_rng(self.s.seed)
        x, a, b, shift, radius, strut, arm, soft = [*joints], [], [], [], [], [], [], []
        (stiff, reach), thinnest = self._arms(shape, moved), 2 * float(shape.radius_mm.min())
        for k, (i, j, r) in enumerate(zip(shape.start, shape.end, shape.radius_mm)):
            begin, vector = joints[i], joints[j] + moved[k] * self.size0 - joints[i]
            length = float(np.linalg.norm(vector))
            first, last = reach[0, k] / length, 1 - reach[1, k] / length  # the part that can bend
            count = int(np.clip(round((last - first) * length / (2 * r * s.longest)), s.fewest, s.most))
            aside = rng.normal(size=3) * (np.array([1, 0, 1]) if self.plane else 1)
            aside -= (aside @ vector) * vector / length**2
            aside *= s.bow * 2 * r / max(np.linalg.norm(aside), 1e-300)
            t = np.arange(count + 1) / count
            at = first + t * (last - first)
            line = begin + at[:, None] * vector + np.sin(np.pi * t)[:, None] * aside
            if pattern is not None:
                more = s.pattern * thinnest * pattern.along(k, np.r_[0, at[1:-1], 1])
                if self.plane:
                    more = np.column_stack([more[:, 0], np.zeros(count + 1), more[:, 1]])
                line += more
                x[i], x[j] = joints[i] + more[0], joints[j] + more[-1]  # every strut of a joint moves it alike
            chain = [int(i), *range(len(x), len(x) + count - 1), int(j)]
            x += list(line[1:-1])
            a += chain[:-1]
            b += chain[1:]
            shift += [np.zeros(3)] * (count - 1) + [moved[k]]
            radius += [r] * count
            strut += [k] * count
            arm += [np.zeros((2, 3)) for _ in range(count)]
            arm[-count][0], arm[-1][1] = first * vector, (last - 1) * vector
            soft += [_softer(count, (reach - stiff)[:, k] / ((last - first) * length))]
        self.x0, self.a, self.b = np.array(x), np.array(a), np.array(b)
        self.shift, self.radius, self.strut, self.arm, self.soft = (
            np.array(shift),
            np.array(radius),
            np.array(strut),
            np.array(arm),
            np.concatenate(soft),
        )
        self.vector = self.x0[self.b] - self.x0[self.a] + self.shift * self.size0 + self.arm[:, 1] - self.arm[:, 0]

    def _own(self, name: str, values: Any, kind: Any = np.float64) -> np.ndarray:
        a = np.array(values, kind, order="C").ravel()
        a = a if len(a) else np.zeros(1, kind)
        self.kept[name] = a
        setattr(self.cell, name, a.ctypes.data_as(dict(type(self.cell)._fields_)[name]))
        return a

    def _loading(self, c: Any) -> None:
        """How the block is squeezed: how slowly at first, how fast later, and for how long."""
        s = self.s
        c.friction, c.damping, c.duration = s.friction, s.damping * self.sound / self.size0[2], 0.0
        until, speed = min(self.slow[0], 0.9 * s.strain), self.slow[1] * self.sound / self.size0[2]  # strain per time
        even = until / speed if speed > 0 else 0.0
        c.strain_max, c.slow_strain, c.slow_speed, c.slow_ramp = s.strain, until, speed, 0.1 * even
        c.slow_end = 1.05 * even
        c.duration = c.slow_end + 1.875 * (s.strain - until) * self.size0[2] / (s.speed * self.sound)
        for axis, name in enumerate("xyz"):
            for kind in ("start", "old", "new"):
                setattr(c, f"{kind}_{name}", float(self.size0[axis]))

    def _state(self) -> None:
        c, s, m, n, e = self.cell, self.s, self.material, len(self.x0), len(self.a)
        young, poisson = m.small_strain
        length, r = np.linalg.norm(self.vector, axis=1), self.radius
        yields = np.array(m.hardening, float).reshape(-1, 2)
        if self.plane:  # a wall cannot become wider: it is stiffer, and it yields a little later
            young, yields = young / (1 - poisson**2), yields * [2 / np.sqrt(3), np.sqrt(3) / 2]
            area, inertia = 2 * r, (2 * r) ** 3 / 12
        else:
            area, inertia = np.pi * r**2, np.pi * r**4 / 4
        self.sound, self.young = float(np.sqrt(young)), young
        c.nodes, c.elements, c.pairs, c.rubber, c.yields = n, e, 0, int(m.law == "rubber"), int(len(yields) > 0)
        c.twists = int(s.twist and c.yields and not self.plane)
        c.youngs, c.shear, c.c1, c.c2 = young, young / (2 + 2 * poisson), m.c1_MPa, m.c2_MPa
        if self.plane and m.law == "rubber":
            c.c1, c.c2 = c.c1 * 4 / 3, c.c2 * 4 / 3
        self._loading(c)
        mass, reach = area * length, np.linalg.norm(self.arm, axis=2)
        # at both ends; the turning of an element is a little larger than real, which changes only fast swings
        half = 0.5 * mass[:, None] + area[:, None] * reach
        turning = (mass * (length**2 / 24 + r**2 / 8))[:, None] + area[:, None] * (
            reach**3 / 3 + reach * r[:, None] ** 2 / 4
        )
        count = lambda values: np.bincount(self.a, values[:, 0], n) + np.bincount(self.b, values[:, 1], n)
        heavy, spin = count(half), count(turning)
        self.total_mass = float(heavy.sum())
        c.side_mass = s.side_mass * self.total_mass if s.side == "free" else 0.0
        c.side_damping, c.gap, c.shortest = 0.5 * self.sound / self.size0[0], 1.0, 1.0
        polar = 2 * inertia if not self.plane else inertia
        resist = np.column_stack([young * area, young * inertia, c.shear * polar]) * self.soft[:, [0, 1, 0]]
        nodes = np.column_stack([self.a, self.b])
        self.dt = s.step * 2 / highest_frequency(nodes, self.vector, self.arm, resist, heavy, spin)
        if c.side_mass:
            self.dt = min(self.dt, 0.5 * np.sqrt(s.side_mass) * float(self.size0[:2].min()) / self.sound)
        for name, values in (("x", self.x0), ("xo", self.x0), ("shift", self.shift), ("radius", r)):
            self._own(name, values)
        for name in ("v", "w", "f", "t", "load"):
            self._own(name, np.zeros((n, 3)))
        self._own("q", np.tile([1.0, 0, 0, 0], (n, 1)))
        for name, values in (("mass", heavy), ("turning", spin), ("stiffness", np.zeros(n))):
            self._own(name, values)
        self._own("inertia", self.kept["mass"])
        height = self.x0[:, 2] / self.size0[2]
        foot = self.ends[2] & np.isclose(np.abs(height - 0.5), 0.5) & (np.arange(n) < len(self.joints))
        self._own("held", np.column_stack([foot, foot & (s.plates == "glued")]))
        thick = np.zeros(n)
        np.maximum.at(thick, np.concatenate([self.a, self.b]), np.tile(r, 2))
        room = 0.9 * self.size0[2] * np.column_stack([height, 1 - height])
        self._own("touch", np.where(foot[:, None], 0, np.minimum(thick[:, None], room)))
        self._own("plate_grip", np.zeros((n, 2, 2)))
        c.plates = int(self.ends[2] and s.contact)
        self._own("a", self.a, np.int32)
        self._own("b", self.b, np.int32)
        self._own("area", area)
        self._own("polar", polar)
        self._own("soft", self.soft)
        along = self.vector / length[:, None]
        # the first axis across the strut lies in the plane of a plane lattice
        other = np.tile([0.0, 1.0, 0.0], (e, 1)) if self.plane else np.eye(3)[np.argmin(np.abs(along), axis=1)]
        third = np.cross(along, np.cross(other, along))
        third /= np.linalg.norm(third, axis=1)[:, None]
        triad = np.stack([along, np.cross(third, along), third], 1)
        self._own("blocks", self._blocks(length[:, None]))
        self._own("fixed", self._blocks(np.column_stack([self.arm.reshape(e, 6), triad.reshape(e, 9), self.shift])))
        y, z, share = flat_section() if self.plane else round_section()
        self._own("fibre_y", y)
        self._own("fibre_z", z)
        self._own("fibre_far", np.sqrt(y**2 + z**2))
        self._own("fibre_area", share)
        self._own("stress", np.zeros((e, 2, FIBRES)))
        self._own("side", np.zeros((e, 2, FIBRES)))
        self._own("plastic", np.zeros((e, 2, FIBRES)))
        self._own("before", np.zeros((e, 2, 4)))
        self._own("twisted", np.zeros(e))
        self._own("middle", np.zeros((e, 4)))
        self._table(yields)
        for name in ("limit", "slope"):  # of each fibre: the first entry of the table, because nothing has yielded yet
            self._own(name, np.full((e, 2, FIBRES), self.kept["table_stress" if name == "limit" else "table_slope"][0]))
        c.k = c.plate_k = 0.5 * float((young * area / length).min())
        for name in ("first", "second"):
            self._own(name, np.zeros(1), np.int32)
        self._own("pair_shift", np.zeros(3))
        self._own("pair_distance", np.zeros(1))
        self._own("grip", np.zeros(3))
        self.c = c

    def _blocks(self, values: np.ndarray) -> np.ndarray:
        """Values of all elements in blocks for the wide registers: block, entry, lane. The last block is filled up."""
        lib = library()
        assert lib is not None
        wide = int(lib.lattice_width())
        rows = np.minimum(np.arange(-(-len(values) // wide) * wide), len(values) - 1)
        return values[rows].reshape(-1, wide, values.shape[1]).transpose(0, 2, 1)

    def _table(self, yields: np.ndarray) -> None:
        """The hardening table at evenly spaced plastic strains, which is quick to look up."""
        if not len(yields):
            yields = np.zeros((1, 2))
        end = max(float(yields[-1, 1]), 1e-6) * (1 + 1 / (TABLE - 2))
        at = np.arange(TABLE) * end / (TABLE - 1)
        stress = np.interp(at, yields[:, 1], yields[:, 0])
        self.cell.table_step = end / (TABLE - 1)
        self._own("table_stress", stress)
        self._own("table_slope", np.append(np.diff(stress) / np.diff(at), 0.0))

    # ---- struts that could touch ----------------------------------------

    def _pairs(self) -> None:
        """All pairs of elements that could touch before the next search. Neighbours along a strut never count.

        Struts that meet in a joint overlap there from the start. When the struts of a joint fold together, this overlap
        grows, and the solid gives way. Such a pair therefore only touches when it has lost half of its first distance.
        """
        c, r = self.c, self.radius
        size = np.array([c.new_x, c.new_y, c.new_z])
        x = self.kept["x"].reshape(-1, 3)
        d = x[self.b] - x[self.a] + self.shift * size
        middle, half = x[self.a] + 0.5 * d, 0.5 * np.linalg.norm(d, axis=1)
        reach = 2 * float(r.max()) * (1 + self.s.margin) + 2 * float(half.max())
        turns = [(0,) if end else (0, -1, 1) for end in self.ends]
        turns[1] = (0,) if self.plane else turns[1]
        steps = np.array([(i, j, k) for i in turns[0] for j in turns[1] for k in turns[2]])
        tree, found = cKDTree(middle), []
        for m in steps:
            other = cKDTree(middle + m * size)
            near = tree.sparse_distance_matrix(other, reach, output_type="coo_matrix")
            e, h = near.row, near.col
            keep = (e < h) if not m.any() else (e < h) | ((e == h) & (tuple(m) > (0, 0, 0)))
            found.append(np.column_stack([e[keep], h[keep], np.tile(m, (int(keep.sum()), 1))]))
        e, h, m = (rows := np.concatenate(found))[:, 0], rows[:, 1], rows[:, 2:]
        ok = half[e] + half[h] + (r[e] + r[h]) * (1 + self.s.margin) > np.linalg.norm(
            middle[h] + m * size - middle[e], axis=1
        )
        # no pair shares a node: compare the nodes together with the copy of the cell in which they lie
        for p, ps in ((self.a[e], np.zeros_like(m)), (self.b[e], self.shift[e])):
            for q, qs in ((self.a[h], m), (self.b[h], self.shift[h] + m)):
                ok &= ~((p == q) & (np.abs(ps - qs) < 0.5).all(1))
        e, h, m = e[ok], h[ok], m[ok]
        start = self._distance(self.x0, self.size0, e, h, m)
        # friction remembers how far it is stretched, so pairs that touch already keep this
        name = lambda e, h, m: (
            (e.astype(np.int64) * len(self.a) + h) * 27 + ((np.rint(m) + 1) @ [9, 3, 1]).astype(np.int64)
        )
        grip = np.zeros((len(e), 3))
        if c.pairs:
            old, pull = (
                self.kept["grip"].reshape(-1, 3),
                name(self.kept["first"], self.kept["second"], self.kept["pair_shift"].reshape(-1, 3)),
            )
            order = np.argsort(pull)
            at = order[np.minimum(np.searchsorted(pull[order], name(e, h, m)), len(pull) - 1)]
            same = pull[at] == name(e, h, m)
            grip[same] = old[at[same]]
        self._own("grip", grip)
        c.pairs = len(e)
        self._own("first", e, np.int32)
        self._own("second", h, np.int32)
        self._own("pair_shift", m)
        whole = r[e] + r[h]
        distance = np.where(start > 0.98 * whole, np.minimum(whole, 0.98 * start), 0.5 * start)
        if self.s.corner:
            joined = self._share_a_joint(self.strut[e], self.strut[h], m)
            distance = np.where(joined, np.minimum(whole, self.s.corner * start), distance)
        self._own("pair_distance", distance)
        self.listed = x.copy(), size

    def _share_a_joint(self, one: np.ndarray, two: np.ndarray, m: np.ndarray) -> np.ndarray:
        """Do two struts meet in a joint? m: the copy of the cell in which the second one lies. A strut meets itself."""
        joint, cell = self.from_to
        out = np.zeros(len(one), bool)
        for i in range(2):
            for j in range(2):
                same = (np.abs(cell[one, i] - cell[two, j] - m) < 0.5).all(1)
                out |= (joint[one, i] == joint[two, j]) & same
        return out

    def _distance(self, x: np.ndarray, size: np.ndarray, e: np.ndarray, h: np.ndarray, m: np.ndarray) -> np.ndarray:
        """Shortest distance between the axes of pairs of elements."""
        p, r = x[self.a[e]], x[self.a[h]] + m * size
        d, g = (x[self.b[i]] - x[self.a[i]] + self.shift[i] * size for i in (e, h))
        w = p - r
        dot = lambda u, v: np.einsum("ij,ij->i", u, v)
        a, b, f, pw, q = dot(d, d), dot(d, g), dot(g, g), dot(d, w), dot(g, w)
        det = a * f - b * b
        s = np.where(det > 1e-12 * a * f, np.clip((b * q - f * pw) / np.where(det > 0, det, 1), 0, 1), 0.5)
        u = np.clip((b * s + q) / f, 0, 1)
        s = np.clip((b * u - pw) / a, 0, 1)
        return np.linalg.norm(w + s[:, None] * d - u[:, None] * g, axis=1)

    # ---- the run --------------------------------------------------------

    def run(self, seconds: float | None = None) -> StrutResult:
        c, rows, began, told = self.c, [], time.perf_counter(), time.perf_counter()
        outcome, reason, volume = "completed", "", float(self.size0.prod())
        self.forces(ctypes.byref(c))
        c.stored = 0.0
        while True:
            if self.s.contact and self._moved() > self.search_after:
                try:
                    self._pairs()
                except OverflowError:  # a node has flown away
                    c.broken = 1
            c.dt, c.steps = self._time_step(), 0
            for name in ("mean_out_x", "mean_out_y", "mean_out_z", "mean_x", "mean_y", "mean_strain"):
                setattr(c, name, 0.0)
            self.steps(ctypes.byref(c), CHECK_EVERY)
            n, z = max(c.steps, 1), self.size0
            row = [c.mean_strain / n, c.mean_out_z / n / (z[0] * z[1]), c.mean_out_x / n / (z[1] * z[2]), c.mean_out_y / n / (z[0] * z[2]),
                   c.mean_x / n / z[0] - 1, c.mean_y / n / z[1] - 1,
                   *(v / volume for v in (c.work, c.stored, c.contact, c.motion, c.damped, c.rubbed, c.side_lost)),
                   0.5 * c.side_mass * (c.speed_x**2 + c.speed_y**2) / volume, c.gap]  # fmt: skip
            if c.broken or not np.isfinite(row).all():
                outcome, reason = "failed", "The calculation became unstable."
                break
            rows.append(row)
            self._look(row[0])
            if c.time >= c.duration:
                break
            now = time.perf_counter()
            if seconds is not None and now - began > seconds:
                outcome, reason = "stopped_early", f"The time limit of {seconds:.0f} seconds was reached."
                break
            if now - told > 20:
                told = now
                left = roughly((now - began) * (c.duration / max(c.time, 1e-9) - 1))
                tell(
                    f"{row[0]:.1%} of the height is squeezed away, the goal is {self.s.strain:.0%}. Time left: {left}."
                )
        return self._finish(outcome, reason, rows, time.perf_counter() - began)

    def _look(self, strain: float) -> None:
        """A place for programs that want to see the lattice during the test, for example to make a film."""

    def _time_step(self) -> float:
        """A fibre that became shorter is also thicker, so it swings faster and needs a shorter time step."""
        shortest, self.c.shortest = self.c.shortest, 1.0
        return self.dt * min(1.0, max(shortest, 0.05) / 0.85)

    def _moved(self) -> float:
        """How far a node may have come closer to another part since the last search.

        It can move by itself, and it is also carried along when the whole cell changes its size.
        """
        if not hasattr(self, "listed"):
            return np.inf
        x, size = self.listed
        now = np.array([self.c.new_x, self.c.new_y, self.c.new_z])
        alone = np.linalg.norm(self.kept["x"].reshape(-1, 3) - x * (now / size), axis=1).max()
        return float(alone + self.near * np.abs(now / size - 1).max())

    def _finish(self, outcome: str, reason: str, rows: list, seconds: float) -> StrutResult:
        names = ["strain", "stress_MPa", "side_stress_MPa", "side_stress_2_MPa", "side_strain", "side_strain_2", "work", "stored",
                 "contact", "motion", "damped", "friction", "side_lost", "side_motion", "gap"]  # fmt: skip
        table = np.array(rows).reshape(-1, len(names))
        h = {name: table[:, k].copy() for k, name in enumerate(names)}
        health: dict[str, Any] = {"elements": int(self.c.elements), "nodes": int(self.c.nodes)}
        late = h["strain"] > 0.01
        if late.any():
            work = np.maximum(h["work"], 1e-300)
            inner = h["stored"] + h["contact"] + h["motion"] + h["side_motion"]
            account = np.abs(h["work"] - inner - h["damped"] - h["friction"] - h["side_lost"])
            health |= {
                "motion_energy_share": float(((h["motion"] + h["side_motion"])[late] / work[late]).max()),
                "energy_account_error": float(account[-1] / work[-1]),
                "damping_share": float(((h["damped"] + h["side_lost"])[late] / work[late]).max()),
                "friction_share": float((h["friction"][late] / work[late]).max()),
                "smallest_gap": float(h["gap"][-1]),
            }
        return StrutResult(outcome, reason, h, self._shape(), health, len(rows) * CHECK_EVERY, seconds)

    def _shape(self) -> dict[str, np.ndarray]:
        return {
            "nodes_mm": self.kept["x"].reshape(-1, 3).copy(),
            "elements": np.column_stack([self.a, self.b]),
            "element_shift": self.shift,
            "element_strut": self.strut,
            "radius_mm": self.radius,
            "size_mm": np.array([self.c.new_x, self.c.new_y, self.c.new_z]),
            "nodes_at_start_mm": self.x0,
            "size_at_start_mm": self.size0,
            "ends": self.ends,
            "plastic_strain": self.kept["plastic"].reshape(-1, 2 * FIBRES).max(1),
        }

    def settle(self, clamped: list[int], loads: dict[int, tuple[float, float, float]], swing: float) -> np.ndarray:
        """Resting places of all nodes under single loads, while the block keeps its size. For tests with known answers.

        swing: rough angular frequency of the slowest movement, which sets how strongly and how long it is damped.
        """
        c = self.c
        held, load = self.kept["held"].reshape(-1, 2), self.kept["load"].reshape(-1, 3)
        held[clamped] = 1
        for node, force in loads.items():
            load[node] = force
        c.damping, c.dt, c.strain_max, c.slow_strain, c.slow_speed, c.side_mass = 0.6 * swing, self.dt, 0, 0, 0, 0
        self.forces(ctypes.byref(c))
        self.steps(ctypes.byref(c), int(40 / (swing * self.dt)))
        return self.kept["x"].reshape(-1, 3).copy()


def crush_struts(
    shape: Struts,
    size_mm: np.ndarray,
    material: Material,
    ends: tuple[bool, bool, bool] = (False, False, False),
    **changes: Any,
) -> StrutResult:
    """Crush one block of struts along its last direction."""
    s = replace(StrutSettings(), **changes)
    if s.side not in ("free", "fixed"):
        raise RefereeError(f"side must be 'free' or 'fixed', not '{s.side}'.")
    return StrutCrush(shape, size_mm, material, s, ends=ends).run()
