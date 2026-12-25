"""Engine B: crush flat cells by following their motion in tiny time steps.

The cell is squeezed slowly compared with the speed of sound, so inertia hardly matters and the result is the
same as for a very slow test. Every step costs little, and nothing has to converge. That makes the method robust
when walls buckle, snap and touch.

Units: millimetres and megapascals. The mass density is set to 1, because only the ratio of the loading speed
to the speed of sound matters.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from metareferee.core.cards_in import Material
from metareferee.core.progress import roughly, tell
from metareferee.engines.native import fast, plain
from metareferee.engines.native import kernels as K
from metareferee.errors import RefereeError, UnsupportedError
from metareferee.geometry.quads import QuadMesh

CHECK_EVERY = 50
"""Steps between two looks at time step, contact lists and samples."""
TELL_EVERY = 20.0
"""Seconds between two messages about the progress."""
MOST_NEAR = 48
"""Longest list of nearby edge segments per node."""


@dataclass(frozen=True)
class CrushSettings:
    """Everything that a crushing run needs besides the mesh and the material.

    The numerical settings are ratios, so they fit every cell size and every material.
    """

    strain: float = 0.6
    friction: float = 0.4
    plate_friction: float = 0.0
    contact: bool = True
    copies: bool = True  # contact with neighbouring copies of the cell
    side: str = "free"  # "free": no average stress sideways, "fixed": no average strain sideways
    speed: float = 1e-3  # highest loading speed divided by the speed of sound
    damping: float = 0.1  # times the speed of sound divided by the cell height
    viscosity: float = 0.06
    step: float = 0.62  # share of the largest stable time step, which leaves room for contact
    average: float = 0.95  # share of the volume change taken from the element average, against locking
    contact_distance: float = 0.1  # times the typical element size
    contact_stiffness: float = 1.0  # times the side-restrained stiffness of the solid
    guard: float = 0.05  # times the side-restrained stiffness, against elements that turn inside out
    guard_start: float = 0.2
    slowest_step: float = 0.5  # elements that would need a step below this share of the first one get more mass
    stop_ratio: float = 10.0  # end when the stress exceeds this many times the average up to the second plateau end,
    stop_filled: float = 0.9  # and when the solid fills at least this share of the space that is left
    side_mass: float = 0.01  # inertia of the free side, times the mass of the cell
    device: str = "cpu"
    fast: bool = True  # on an ordinary processor, use the version in fast.c if there is a C compiler
    cycles: int = 1  # after the first loading, the cell is relieved and squeezed again until it has seen so many cycles
    steady: float = 0.0  # end earlier when the energy of a cycle differs by less than this share from the one before
    watch: tuple[
        float, ...
    ] = ()  # note how much of the solid was stretched for good by more than each of these strains
    # only for replicas of published tests, and only in fast.c
    reduced: bool = False  # elements with a single point
    hourglass: float = 0.005  # weak spring against the shape that this point does not feel, times the shear stiffness
    material_damping: float = 0.0  # resistance of the reduced elements to fast stretching, times the length of the test


@dataclass
class CrushResult:
    """One crushed cell. `history` holds average values over 50 time steps each."""

    outcome: str
    reason: str
    history: dict[str, np.ndarray]
    nodes: np.ndarray
    size: np.ndarray
    plastic: np.ndarray
    stress: np.ndarray
    health: dict[str, Any]
    steps: int
    seconds: float
    log: list[str] = field(default_factory=list)
    program: str = ""  # which of the two versions of the engine did the work


wp = K.wp
_started = wp is plain  # plain arrays need no start


def _start_warp() -> None:
    """Start the calculation library quietly. Its real errors still appear."""
    global _started
    if _started:
        return
    if hasattr(wp, "LOG_ERROR"):
        wp.config.log_level = wp.LOG_ERROR  # no greeting, and no warning that there is no graphics card
    else:
        wp.config.quiet = True  # the same switch in older versions
    try:
        screen = os.dup(2)
    except OSError:  # there is no screen, for example in a program with windows
        wp.init()
        _started = True
        return
    # one part of the library ignores the switch and writes a warning about a missing graphics card to the screen
    with tempfile.TemporaryFile() as kept:
        sys.stderr.flush()
        os.dup2(kept.fileno(), 2)
        try:
            wp.init()
        finally:
            os.dup2(screen, 2)
            os.close(screen)
            kept.seek(0)
            lines = kept.read().decode(errors="replace").splitlines(keepends=True)
            sys.stderr.write("".join(line for line in lines if "NVIDIA CUDA driver" not in line))
    _started = True


def _law(material: Material, s: CrushSettings) -> K.Law:
    law = K.Law()
    rubber = material.law == "rubber"
    law.lam, law.shear = (0.0, 0.0) if rubber else (material.lame_MPa, material.shear_MPa)
    law.rows = len(material.hardening)
    law.c1, law.c2, law.bulk, law.log_term = material.c1_MPa, material.c2_MPa, material.bulk_MPa, 0.0
    law.average = s.average
    law.viscosity = s.viscosity * np.sqrt(material.side_restrained_MPa)
    law.guard, law.guard_start = s.guard * material.side_restrained_MPa, s.guard_start
    return law


class Crush:
    """A batch of cells made of the same material that are crushed side by side.

    `start_nodes` moves the nodes of a mesh to a flawed starting shape that is free of stress.
    """

    def __init__(
        self,
        meshes: list[QuadMesh],
        material: Material,
        settings: CrushSettings,
        law: K.Law | None = None,
        slow: list[tuple[float, float] | None] | None = None,
    ) -> None:
        """slow: for each cell the strain up to which it is squeezed slowly, and the speed divided by that of sound."""
        _start_warp()
        self.meshes, self.material, self.s = meshes, material, settings
        self.slow = [(0.0, 0.0) if x is None else x for x in slow or [None] * len(meshes)]
        self.cells = len(meshes)
        self.rubber = material.law == "rubber" or law is not None
        self.law = law or _law(material, settings)
        self.sound = float(np.sqrt(material.side_restrained_MPa))
        self.log: list[str] = []
        self._join_meshes()
        self._allocate()
        self._record()
        self.stretched = np.zeros((len(self.quads), 1 if settings.reduced else 4))
        self.seen = self.stretched.copy()

    # ---- set-up ---------------------------------------------------------

    def _join_meshes(self) -> None:
        """Put all meshes into one set of arrays."""
        m = self.meshes
        n0 = np.cumsum([0] + [len(x.nodes) for x in m])
        self.first_node, self.first_quad = n0, np.cumsum([0] + [len(x.quads) for x in m])
        self.x0 = np.concatenate([x.nodes for x in m])
        self.quads = np.concatenate([x.quads + n for x, n in zip(m, n0)])
        self.shift = np.concatenate([x.shift for x in m]).astype(float)
        self.node_owner = np.repeat(np.arange(self.cells), [len(x.nodes) for x in m])
        self.quad_owner = np.repeat(np.arange(self.cells), [len(x.quads) for x in m])
        self.size0 = np.array([x.size for x in m], float)
        self.plates = np.array([x.plates for x in m])
        side = np.concatenate([x.top.astype(int) - x.bottom.astype(int) for x in m])
        self.held = side
        corner = np.concatenate([x.corners for x in m])
        d1, d2 = corner[:, 2] - corner[:, 0], corner[:, 3] - corner[:, 1]
        self.area0 = 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
        a, b = np.roll(corner, -1, 1) - corner, np.roll(corner, 1, 1) - corner
        self.corner0 = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        if self.corner0.min() <= 0:
            raise RefereeError("The mesh contains an element that is inside out from the start.", source="mesh")
        self.element_size = np.array([np.sqrt(np.mean(x.areas)) for x in m])
        self.solid_share = np.array([x.solid_share for x in m])
        edges = [x.edges() for x in m]
        self.segment = np.concatenate([e + n for (e, _), n in zip(edges, n0)])
        self.segment_shift = np.concatenate([s for _, s in edges]).astype(float)
        self.segment_owner = np.repeat(np.arange(self.cells), [len(e) for e, _ in edges])
        first = np.cumsum([0] + [len(e) for e, _ in edges])
        beside = [x.edge_neighbours() for x in m]
        self.segment_beside = np.concatenate([np.where(b >= 0, b + k, -1) for b, k in zip(beside, first)])
        self.edge_nodes = np.unique(self.segment)

    def _allocate(self) -> None:
        s, d, c = self.s, self.s.device, self.cells
        f8, n, m = wp.float64, len(self.x0), len(self.quads)

        def put(a: np.ndarray, kind: Any) -> wp.array:
            return wp.array(np.ascontiguousarray(a), dtype=kind, device=d)

        def zeros(shape: Any, kind: Any = f8) -> wp.array:
            return wp.zeros(shape, dtype=kind, device=d)

        self.w: dict[str, Any] = {
            "quads": put(self.quads.astype(np.int32), wp.vec4i), "offset": put(self.shift, K.M42),
            "quad_owner": put(self.quad_owner.astype(np.int32), wp.int32), "node_owner": put(self.node_owner.astype(np.int32), wp.int32),
            "area0": put(self.area0, f8), "corner0": put(self.corner0, K.V4),
            "x_start": put(self.x0, K.V2), "x_old": put(self.x0, K.V2), "x_new": put(self.x0, K.V2), "v": zeros(n, K.V2),
            "f": zeros(n, K.V2), "stiffness": zeros(n),
            "inertia": zeros(n), "mass": zeros(n), "force": zeros((m, 4), K.V3), "stress": zeros((m, 4), K.V4),
            "plastic": zeros((m, 4)), "resistance": zeros(m), "length": zeros(m), "element_mass": zeros(m), "shortest": zeros(c), "limit": zeros(c), "added": zeros(c),
            "free": put(np.repeat((self.held == 0).astype(float)[:, None], 2, 1), K.V2), "side": put(self.held.astype(np.int32), wp.int32),
            "damping": put(s.damping * self.sound / self.size0[:, 1], f8), "plates": put(self.plates.astype(np.int32), wp.int32),
        }  # fmt: skip
        order = np.argsort(self.quads.ravel(), kind="stable")
        first = np.concatenate([[0], np.cumsum(np.bincount(self.quads.ravel(), minlength=n))])
        self.w["first"], self.w["corner"] = put(first.astype(np.int32), wp.int32), put(order.astype(np.int32), wp.int32)
        table = np.array(self.material.hardening, float).reshape(-1, 2)
        table = table if len(table) else np.zeros((1, 2))
        self.w["table_stress"], self.w["table_strain"] = put(table[:, 0].copy(), f8), put(table[:, 1].copy(), f8)
        e = len(self.edge_nodes)
        self.w |= {
            "edge_nodes": put(self.edge_nodes.astype(np.int32), wp.int32), "count": zeros(e, wp.int32), "near": zeros((e, MOST_NEAR), wp.int32),
            "near_shift": zeros((e, MOST_NEAR), K.V2), "slip": zeros(e, K.V4), "partner": put(np.full((e, 4), -1, np.int32), wp.vec4i), "plate_slip": zeros(e), "segment": put(self.segment.astype(np.int32), wp.vec2i),
            "segment_shift": put(self.segment_shift.reshape(-1, 4), wp.vec4d),
            "segment_beside": put(self.segment_beside.astype(np.int32), wp.vec2i),
        }  # fmt: skip

        self.sums = K.Sums()
        for name in ("stored", "guard", "viscous", "motion", "damped", "contact", "rubbed", "top", "bottom"):
            setattr(self.sums, name, zeros(c))
        self.sums.out, self.sums.gap, self.sums.broken = zeros(c, K.V2), put(np.ones(c), f8), zeros(c, wp.int32)

        until, speed = np.array(self.slow, float).T
        until = np.minimum(until, 0.9 * s.strain)
        swift = 1.875 * (s.strain - until) * self.size0[:, 1] / (s.speed * self.sound)  # its speed peaks at 1.875 / T
        speed = speed * self.sound / self.size0[:, 1]  # strain per time
        even = np.divide(until, speed, out=np.zeros(c), where=speed > 0)
        ramp = 0.1 * even
        slow_end = even + 0.5 * ramp
        duration = slow_end + swift
        mass = np.bincount(self.quad_owner, weights=self.area0, minlength=c)
        self.clock = k = K.Clock()
        k.time, k.duration, k.dt, k.strain_max = zeros(c), put(duration, f8), zeros(c), put(np.full(c, s.strain), f8)
        k.slow_strain, k.slow_speed, k.slow_ramp, k.slow_end = (put(a, f8) for a in (until, speed, ramp, slow_end))
        k.leg_from, k.leg_to, k.leg_start, k.leg_time = (zeros(c) for _ in range(4))
        self.legs: list[list[int]] = [[0] for _ in range(c)]  # numbers of the samples with which each leg begins
        k.size_start, k.size_old, k.size_new = (put(self.size0, K.V2) for _ in range(3))
        k.side_free = put(np.full(c, int(s.side == "free"), np.int32), wp.int32)
        k.side_mass, k.side_speed, k.side_lost = put(s.side_mass * mass, f8), zeros(c), zeros(c)
        k.side_damping = put(0.5 * self.sound / self.size0[:, 0], f8)
        k.drop, k.last_out, k.work = zeros(c), zeros(c), zeros(c)
        k.mean_out, k.mean_strain, k.mean_width, k.mean_top, k.mean_bottom = (
            zeros(c, K.V2),
            zeros(c),
            zeros(c),
            zeros(c),
            zeros(c),
        )
        k.steps = zeros(c, wp.int32)
        self.duration, self.total_mass = duration, mass

        self.touch = K.Touch()
        self.touch.distance = put(s.contact_distance * self.element_size, f8)
        self.touch.k, self.touch.friction = s.contact_stiffness * self.material.side_restrained_MPa, s.friction
        self.touch.plate_friction = s.plate_friction

    def _record(self) -> None:
        """Prepare the launches once, which makes each later launch very cheap."""
        w, k, n, m = self.w, self.clock, len(self.x0), len(self.quads)
        launch = lambda kernel, dim, inputs: wp.launch(
            kernel, dim=dim, inputs=inputs, device=self.s.device, record_cmd=True
        )
        sizes = [w["x_old"], w["x_new"], k.size_old, k.size_new, k.dt, self.law]
        common = [w["quads"], w["offset"], w["quad_owner"], w["area0"], w["corner0"]]
        if self.rubber:
            elements = launch(
                K.rubber_elements,
                m,
                [*common, w["x_start"], k.size_start, *sizes, w["resistance"], w["force"], self.sums],
            )
        else:
            table = [w["table_strain"], w["table_stress"], w["stress"], w["plastic"]]
            elements = launch(K.plastic_elements, m, [*common, *sizes, *table, w["resistance"], w["force"], self.sums])
        self.step = [
            launch(K.advance_cells, self.cells, [k, self.sums, int(self.rubber)]),
            launch(K.move_nodes, n, [w["node_owner"], w["free"], w["side"], w["mass"], w["stiffness"], w["f"], k, w["damping"], w["inertia"],
                                     w["x_old"], w["x_new"], w["v"], self.sums]),
            elements,
            launch(K.gather_force, n, [w["first"], w["corner"], w["force"], w["f"], w["stiffness"]]),
        ]  # fmt: skip
        if self.s.contact and len(self.edge_nodes):
            self.step.append(launch(K.contact, len(self.edge_nodes), [
                w["edge_nodes"], w["node_owner"], w["count"], w["near"], w["near_shift"], w["segment"], w["segment_shift"], w["segment_beside"], w["x_old"],
                w["x_new"], k.size_old, k.size_new, k.dt, w["plates"], w["free"], self.touch, w["partner"], w["slip"], w["plate_slip"], w["f"], w["stiffness"], self.sums]))  # fmt: skip
        self.measure = launch(
            K.element_size,
            m,
            [w["quads"], w["offset"], w["quad_owner"], w["x_new"], k.size_new, w["length"], w["shortest"]],
        )
        self.weigh = [
            launch(
                K.element_mass, m, [w["area0"], w["quad_owner"], w["length"], w["limit"], w["element_mass"], w["added"]]
            ),
            launch(K.gather_mass, n, [w["first"], w["corner"], w["element_mass"], w["mass"]]),
        ]

    # ---- contact lists --------------------------------------------------

    def _search(self, x: np.ndarray, size: np.ndarray) -> None:
        """List all edge segments that a node could touch before the next search."""
        margin = 0.6 * self.element_size
        near = np.zeros((len(self.edge_nodes), MOST_NEAR), np.int32)
        shift = np.zeros((len(self.edge_nodes), MOST_NEAR, 2))
        count = np.zeros(len(self.edge_nodes), np.int32)
        owner = self.node_owner[self.edge_nodes]
        for c in range(self.cells):
            segments, mine = np.nonzero(self.segment_owner == c)[0], np.nonzero(owner == c)[0]
            if len(segments) == 0:
                continue
            a = x[self.segment[segments, 0]] + self.segment_shift[segments, 0] * size[c]
            b = x[self.segment[segments, 1]] + self.segment_shift[segments, 1] * size[c]
            half = 0.5 * np.linalg.norm(b - a, axis=1)
            reach = self.s.contact_distance * self.element_size[c] + margin[c] + float(half.max())
            points = x[self.edge_nodes[mine]]
            steps = np.array([[i, j] for i in (-1, 0, 1) for j in ((0,) if self.plates[c] else (-1, 0, 1))], float)
            steps = steps if self.s.copies else np.zeros((1, 2))
            middle = (0.5 * (a + b))[None] + steps[:, None] * size[c]
            low, high = points.min(0) - reach, points.max(0) + reach
            which, segment = np.nonzero(((middle >= low) & (middle <= high)).all(-1))
            pairs = cKDTree(points).sparse_distance_matrix(
                cKDTree(middle[which, segment]), reach, output_type="coo_matrix"
            )
            i, j = pairs.row, pairs.col
            s, step = segment[j], steps[which[j]]
            node = self.edge_nodes[mine[i]]
            # a segment that ends at this very node is no partner, but the same segment in another cell is
            own = np.zeros(len(i), bool)
            for end in (0, 1):
                same = self.segment[segments[s], end] == node
                own |= same & (self.segment_shift[segments[s], end] + step == 0).all(1)
            i, s, step = i[~own], s[~own], step[~own]
            order = np.lexsort((step[:, 1], step[:, 0], s, i))
            i, s, step = i[order], s[order], step[order]
            number = np.bincount(i, minlength=len(mine))
            if number.max(initial=0) > MOST_NEAR:
                self.log.append(f"A node has {number.max()} nearby segments and only {MOST_NEAR} are used.")
            place = np.arange(len(i)) - np.repeat(np.concatenate([[0], np.cumsum(number)[:-1]]), number)
            ok = place < MOST_NEAR
            near[mine[i[ok]], place[ok]], shift[mine[i[ok]], place[ok]] = segments[s[ok]], step[ok]
            count[mine] = np.minimum(number, MOST_NEAR)
        self.w["near"].assign(near)
        self.w["near_shift"].assign(shift)
        self.w["count"].assign(count)
        self.listed = x.copy(), size.copy()

    # ---- the run --------------------------------------------------------

    def run(self, seconds: float | None = None) -> list[CrushResult]:
        """Squeeze all cells until they reach the wanted strain, are dense, or cannot go on."""
        began, s, k, w = time.perf_counter(), self.s, self.clock, self.w
        active = np.ones(self.cells, bool)
        ending = [("completed", "")] * self.cells
        rows: list[list[np.ndarray]] = [[] for _ in range(self.cells)]
        first_length = np.zeros(self.cells)
        self.most_added = np.zeros(self.cells)
        looks, told = 0, began
        library = fast.library() if s.fast and s.device == "cpu" and self.cells == 1 else None
        self.quick = quick = fast.FastCell(self, library) if library is not None else None
        if quick is None and wp is plain:
            raise UnsupportedError(
                "This computer has neither Warp nor a C compiler, and the crushing engine needs one of them."
            )
        if quick is None and s.reduced:
            raise UnsupportedError("This replica of a published test needs a C compiler and an ordinary processor.")
        if s.material_damping and not s.reduced:
            raise UnsupportedError("Only elements with a single point can resist fast stretching.")
        while active.any():
            x, size = w["x_new"].numpy(), k.size_new.numpy()
            if s.contact and len(self.edge_nodes):
                moved = np.zeros(1) if looks else np.full(1, np.inf)
                if looks:
                    ratio = (size / self.listed[1])[self.node_owner[self.edge_nodes]]
                    moved = np.linalg.norm(x[self.edge_nodes] - self.listed[0][self.edge_nodes] * ratio, axis=1)
                    moved = moved / self.element_size[self.node_owner[self.edge_nodes]]
                if moved.max() > 0.2:
                    self._search(x, size)
            # time step: sound may not cross the smallest element faster than the calculation
            if quick is not None:
                w["shortest"].fill_(quick.measure())
            else:
                w["shortest"].fill_(np.inf)
                self.measure.launch()
            shortest = np.maximum(w["shortest"].numpy(), 0)
            first_length = first_length if looks else shortest.copy()
            limit = np.maximum(shortest, s.slowest_step * first_length)
            if s.side == "free":  # the light free side swings faster than a coarse mesh
                limit = np.minimum(limit, np.sqrt(s.side_mass) * self.size0[:, 0] / s.step)
            w["limit"].assign(limit)
            w["added"].zero_()
            if quick is not None:
                w["added"].fill_(quick.weigh(float(limit[0])))
            else:
                for part in self.weigh:
                    part.launch()
            self.most_added = np.maximum(self.most_added, w["added"].numpy() / self.total_mass)
            dt = np.where(active, s.step * limit / self.sound, 0.0)
            if quick is not None:
                quick.go(float(dt[0]), CHECK_EVERY)
            else:
                k.dt.assign(dt)
                for _ in range(CHECK_EVERY):
                    for part in self.step:
                        part.launch()
            looks += 1
            self._sample(rows, active, ending, began, seconds)
            if active.any() and time.perf_counter() - told > TELL_EVERY:
                told = time.perf_counter()
                self._tell(rows, active, told - began)
        if quick is not None:
            quick.store()
        out = [self._finish(c, rows[c], ending[c], time.perf_counter() - began) for c in range(self.cells)]
        for r in out:
            r.program = f"C, {quick.width} elements at once" if quick is not None else f"Warp on {s.device}"
        return out

    def _tell(self, rows: list, active: np.ndarray, spent: float) -> None:
        """Say how far the slowest cell is. The time that is left is a guess, because closing walls slow the test down."""
        share = np.where(active, self.clock.time.numpy() / self.duration, np.inf)
        c = int(np.argmin(share))
        left = roughly(spent / max(float(share[c]), 1e-9) - spent)
        tell(
            f"{rows[c][-1][0]:.1%} of the height is squeezed away, the goal is {self.s.strain:.0%}. Time left: {left}."
        )

    def _sample(self, rows: list, active: np.ndarray, ending: list, began: float, seconds: float | None) -> None:
        """Store averages of the last steps and decide which cells are finished."""
        k, t = self.clock, self.sums
        steps = np.maximum(k.steps.numpy(), 1)
        table = np.column_stack([
            k.mean_strain.numpy() / steps, k.mean_out.numpy() / steps[:, None] / self.size0[:, ::-1], k.mean_width.numpy() / steps / self.size0[:, 0] - 1,
            k.mean_top.numpy() / steps / self.size0[:, 0], k.mean_bottom.numpy() / steps / self.size0[:, 0],
            *(a.numpy() / self.size0.prod(1) for a in (k.work, t.stored, t.guard, t.contact, t.motion, t.viscous, t.damped, t.rubbed, k.side_lost)),
            0.5 * k.side_mass.numpy() * k.side_speed.numpy() ** 2 / self.size0.prod(1), t.gap.numpy()])  # fmt: skip
        if self.s.watch:
            table = np.column_stack([table, self._watched()])
        broken, now = t.broken.numpy().copy(), k.time.numpy().copy()
        for c in np.nonzero(active)[0]:
            row = table[c]
            if broken[c] or not np.isfinite(row).all():
                active[c] = False
                ending[c] = (
                    ("stopped_early", "An element turned inside out.")
                    if broken[c]
                    else ("failed", "The calculation became unstable.")
                )
                continue
            rows[c].append(row)
            if self.s.cycles > 1 and (now[c] >= self.duration[c] or self._relieved(c, row[2])):
                ending[c] = self._next_leg(c, rows[c], float(now[c]))
                active[c] = not ending[c][1]
            elif now[c] >= self.duration[c]:
                active[c] = False
            elif len(self.legs[c]) == 1 and self._dense(rows[c], self.solid_share[c]):
                active[c], ending[c] = (
                    False,
                    ("completed", "The holes are closed: the stress has risen far above the plateau."),
                )
            elif seconds is not None and time.perf_counter() - began > seconds:
                active[c], ending[c] = False, ("stopped_early", f"The time limit of {seconds:.0f} seconds was reached.")
        for a in (k.steps, k.mean_out, k.mean_strain, k.mean_width, k.mean_top, k.mean_bottom):
            a.zero_()

    def _watched(self) -> np.ndarray:
        """Share of the solid of each cell that was stretched for good by more than each watched strain.

        Only plastic strain under tension counts, because plastic that is pressed together does not crack.
        """
        if self.quick is not None:
            stress, plastic = self.quick.inside()
        else:
            stress, plastic = self.w["stress"].numpy(), self.w["plastic"].numpy()
        self.stretched += np.where(stress[..., :3].sum(-1) > 0, plastic - self.seen, 0)
        self.seen = plastic.copy()
        out = np.zeros((self.cells, len(self.s.watch)))
        for c in range(self.cells):
            own = slice(self.first_quad[c], self.first_quad[c + 1])
            weight = self.area0[own] / self.area0[own].sum()
            for j, limit in enumerate(self.s.watch):
                out[c, j] = weight @ (self.stretched[own] > limit).mean(1)
        return out

    def _relieved(self, c: int, stress: float) -> bool:
        """On the way back, the test turns around when the cell stops pushing. A real part would then lie loosely."""
        return len(self.legs[c]) % 2 == 0 and stress <= 0

    def _next_leg(self, c: int, rows: list, now: float) -> tuple[str, str]:
        """Turn around: relieve a loaded cell, or squeeze a relieved one. The answer has a reason if the test ends."""
        k, legs, turn = self.clock, self.legs[c], len(rows)
        if len(legs) >= 2 * self.s.cycles:
            return "completed", "All cycles are finished."
        if len(legs) >= 4 and len(legs) % 2 == 0 and self.s.steady > 0:
            a = np.array(rows)
            work = [np.trapezoid(a[i:j, 2], a[i:j, 0]) for i, j in zip(legs, [*legs[1:], turn])]
            before, last = np.array(work[-4:-2]), np.array(work[-2:])  # up and down, in this cycle and the one before
            if np.abs(last - before).max() < self.s.steady * abs(work[-2]):
                return "completed", "The last cycle was the same as the one before, so all others would be, too."
        size, height = k.size_new.numpy()[c][1], self.size0[c, 1]
        here = float(1 - size / height)
        goal = 0.0 if len(legs) % 2 else self.s.strain
        length = max(float(1.875 * abs(goal - here) * height / (self.s.speed * self.sound)), 1e-9)
        self.duration[c] = now + length
        for array, value in ((k.leg_from, here), (k.leg_to, goal), (k.leg_start, now), (k.leg_time, length)):
            values = array.numpy().copy()
            values[c] = value
            array.assign(values)
        if self.quick is not None:
            self.quick.leg(here, goal, now, length)
        legs.append(turn)
        return "completed", ""

    def _dense(self, rows: list, solid_share: float) -> bool:
        """Nearly all holes are closed, and the stress is far above the average up to the second plateau end.

        The stress alone is not enough. A cell that is very soft at first can also become ten times stronger when a
        first gap closes, long before all holes are closed.
        """
        if len(rows) < 100 or len(rows) % 20:
            return False
        a = np.array(rows)
        strain, stress = a[:, 0], a[:, 2]
        energy = np.concatenate([[0], np.cumsum(0.5 * (stress[1:] + stress[:-1]) * np.diff(strain))])
        ratio = np.where(stress > 0.01 * stress.max(), energy / np.maximum(stress, 1e-300), 0)
        end = int(np.argmax(ratio))
        if solid_share < self.s.stop_filled * (1 - strain[-1]) * (1 + a[-1, 3]):
            return False
        return bool(strain[end] > 0.05 and stress[-1] > self.s.stop_ratio * energy[end] / strain[end])

    def _finish(self, c: int, rows: list, ending: tuple[str, str], seconds: float) -> CrushResult:
        names = ["strain", "side_stress_MPa", "stress_MPa", "side_strain", "top_MPa", "bottom_MPa", "work", "stored", "guard",
                 "contact", "motion", "viscous", "damped", "friction", "side_lost", "side_motion", "gap"]  # fmt: skip
        names += [f"stretched_{limit:g}" for limit in self.s.watch]
        table = np.array(rows).reshape(-1, len(names))
        history = {name: table[:, j].copy() for j, name in enumerate(names)}
        if self.s.cycles > 1:
            history["leg"] = np.searchsorted(self.legs[c], np.arange(len(table)), side="right") - 1.0
        nodes = slice(self.first_node[c], self.first_node[c + 1])
        quads = slice(self.first_quad[c], self.first_quad[c + 1])
        return CrushResult(
            *ending, history, self.w["x_new"].numpy()[nodes].copy(), self.clock.size_new.numpy()[c].copy(),
            self.w["plastic"].numpy()[quads].mean(1), self.w["stress"].numpy()[quads].mean(1), self._health(c, history),
            int(len(rows) * CHECK_EVERY), seconds, list(self.log))  # fmt: skip

    def _health(self, c: int, h: dict[str, np.ndarray]) -> dict[str, Any]:
        """Numbers that show whether the run can be trusted. Shares are relative to the work done on the cell."""
        if len(h["strain"]) < 3:
            return {}
        late = h["strain"] > 0.01
        work = np.maximum(h["work"], 1e-300)
        if self.s.cycles > 1:  # on the way back, the cell returns work, so the highest value so far counts
            work = np.maximum.accumulate(work)
        inner = h["stored"] + h["guard"] + h["contact"] + h["motion"] + h["side_motion"]
        lost = h["viscous"] + h["damped"] + h["friction"] + h["side_lost"]
        share = lambda a: float((a[late] / work[late]).max()) if late.any() else float("nan")
        account = np.abs(h["work"] - inner - lost)
        out = {
            "motion_energy_share": share(h["motion"] + h["side_motion"]),
            "energy_account_error": float(account[-1] / work[-1]),
            "guard_energy_share": share(h["guard"]),
            "damping_share": share(h["damped"] + h["viscous"] + h["side_lost"]),
            "friction_share": share(h["friction"]),
            "smallest_gap": float(h["gap"][-1]),
            "added_mass_share": float(self.most_added[c]),
            "largest_side_stress_share": float(np.abs(h["side_stress_MPa"][late]).max() / np.abs(h["stress_MPa"]).max())
            if late.any() and self.s.side == "free" else 0.0,
        }  # fmt: skip
        if self.plates[c]:
            top, bottom = h["top_MPa"][late], h["bottom_MPa"][late]
            out["plate_force_difference"] = (
                float(np.abs(top - bottom).max() / np.abs(top).max()) if late.any() else float("nan")
            )
        return out


def crush(mesh: QuadMesh, material: Material, settings: CrushSettings | None = None, **changes: Any) -> CrushResult:
    """Crush a single cell."""
    s = replace(settings or CrushSettings(), **changes)
    if s.side not in ("free", "fixed"):
        raise UnsupportedError(f"side must be 'free' or 'fixed', not '{s.side}'.")
    return Crush([mesh], material, s).run()[0]
