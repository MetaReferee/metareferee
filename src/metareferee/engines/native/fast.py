"""The fast version of the own engine for ordinary processors. The calculation itself stands in fast.c.

The C compiler of the computer translates fast.c when the engine is used for the first time. This takes about ten
seconds, and the result is kept in the cache folder of the user. Without a compiler, or on a graphics card, the same
calculation runs with kernels.py. It takes about ten times as long on an ordinary processor.

The environment variable METAREFEREE_FAST=0 switches the fast version off, and OMP_NUM_THREADS limits its threads.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import pathlib
import platform
import re
import shutil
import subprocess
import tempfile
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from metareferee.engines.native.crush import Crush

SOURCE = pathlib.Path(__file__).with_name("fast.c")
ALWAYS = ("-O3", "-std=gnu11", "-fno-math-errno", "-fno-trapping-math", "-ffp-contract=fast", "-fPIC", "-shared", "-w")
TRIES = (("-march=native", "-fopenmp"), ("-march=native", "-fopenmp-simd"), ("-fopenmp",), ())
"""Compilers differ in what they know. The first set of switches that works is used."""
PER_THREAD = 2000
"""A thread is only worth its trouble if it has at least so many elements."""


def _fields() -> list[tuple[str, Any]]:
    """The content of the struct Cell, read from the C file, so that both sides can never disagree."""
    text = re.sub(r"/\*.*?\*/", "", SOURCE.read_text(encoding="utf-8"), flags=re.S)
    body = re.search(r"typedef struct \{([^}]*)\} Cell;", text)
    assert body is not None
    kinds = {
        "int64_t": ctypes.c_int64, "double": ctypes.c_double, "int32_t": ctypes.c_int32, "uint8_t": ctypes.c_uint8,
    }  # fmt: skip
    out: list[tuple[str, Any]] = []
    for line in body[1].split(";")[:-1]:
        kind, names = line.split(None, 1)
        for name in names.split(","):
            pointer, plain = "*" in name, name.strip(" *\n")
            out.append((plain, ctypes.POINTER(kinds[kind]) if pointer else kinds[kind]))
    return out


class _Cell(ctypes.Structure):
    _fields_ = _fields()


def _processor() -> str:
    """What this processor can do. A program that was made for another one could fail."""
    try:
        lines = pathlib.Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
        return "".join(sorted({x for x in lines if x.startswith(("model name", "flags", "Features", "CPU part"))}))
    except OSError:
        return f"{platform.machine()} {platform.processor()} {platform.node()}"


def _folder() -> pathlib.Path:
    base = os.environ.get("METAREFEREE_CACHE") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "metareferee"
    )
    folder = pathlib.Path(base)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    return folder


def _compile(compiler: str, extra: tuple[str, ...], goal: pathlib.Path) -> bool:
    """Translate fast.c. The finished file appears at once, so that two programs can do this at the same time."""
    with tempfile.TemporaryDirectory(dir=goal.parent) as work:
        made = pathlib.Path(work) / "fast.so"
        command = [compiler, *ALWAYS, *extra, "-o", str(made), str(SOURCE), "-lm"]
        try:
            done = subprocess.run(command, capture_output=True, timeout=300, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return False
        if done.returncode or not made.exists():
            return False
        os.replace(made, goal)
    return True


def load(path: pathlib.Path) -> ctypes.CDLL:
    """Open a translated program, and say which kinds of numbers its functions take and return."""
    lib = ctypes.CDLL(str(path))
    for name in ("cell_width", "cell_bytes"):
        getattr(lib, name).restype = ctypes.c_int64
    for name in ("cell_measure", "cell_weigh", "cell_loading"):
        getattr(lib, name).restype = ctypes.c_double
    lib.cell_measure.argtypes = [ctypes.POINTER(_Cell)]
    lib.cell_weigh.argtypes = lib.cell_loading.argtypes = [ctypes.POINTER(_Cell), ctypes.c_double]
    lib.cell_steps.argtypes = [ctypes.POINTER(_Cell), ctypes.c_int64]
    lib.cell_steps.restype = None
    if lib.cell_bytes() != ctypes.sizeof(_Cell):
        raise OSError(f"{path} belongs to another version of this program")
    return lib


@functools.cache
def library() -> ctypes.CDLL | None:
    """The translated program, or nothing if this computer has no suitable compiler."""
    if os.environ.get("METAREFEREE_FAST", "1") == "0":
        return None
    found = [os.environ.get("CC"), "cc", "gcc", "clang"]
    compilers = [path for name in found if name and (path := shutil.which(name))]
    source = SOURCE.read_bytes()
    for compiler in dict.fromkeys(compilers):
        for extra in TRIES:
            what = "\0".join((compiler, str(os.path.getmtime(compiler)), *ALWAYS, *extra, _processor()))
            try:
                goal = _folder() / f"fast-{hashlib.sha256(source + what.encode()).hexdigest()[:20]}.so"
                if not goal.exists() and not _compile(compiler, extra, goal):
                    continue
                return load(goal)
            except OSError:
                continue
    return None


def threads_for(elements: int) -> int:
    """Number of threads for one cell: at most as many as the computer has cores, and fewer for a small cell."""
    wanted = os.environ.get("OMP_NUM_THREADS", "").split(",")[0]
    if wanted.isdigit() and int(wanted) > 0:
        cores = int(wanted)
    elif hasattr(os, "sched_getaffinity"):
        cores = len(os.sched_getaffinity(0))
    else:
        cores = os.cpu_count() or 1
    return max(1, min(cores, elements // PER_THREAD))


def _local_slopes() -> tuple[np.ndarray, np.ndarray]:
    """Slopes of the four corner functions at the four points, as in kernels.py."""
    g = 1 / np.sqrt(3)
    a, b = (1 + g) / 4, (1 - g) / 4
    along = np.array([[-a, a, b, -b], [-a, a, b, -b], [-b, b, a, -a], [-b, b, a, -a]])
    across = np.array([[-a, -b, b, a], [-b, -a, a, b], [-b, -a, a, b], [-a, -b, b, a]])
    return along, across


class FastCell:
    """The state of one cell in the order that fast.c needs. It starts from the arrays of a `Crush` and returns to them."""

    def __init__(self, crush: Crush, lib: ctypes.CDLL, threads: int | None = None) -> None:
        self.crush, self.lib, self.width = crush, lib, int(lib.cell_width())
        self.cell, self.kept = _Cell(), {}
        c, w, k, law, s = self.cell, crush.w, crush.clock, crush.law, crush.s
        n, m = len(crush.x0), len(crush.quads)
        lanes, self.blocks = self.width, -(-m // self.width)
        c.nodes, c.quads, c.rubber, c.plates = n, m, int(crush.rubber), int(crush.plates[0])
        c.edges = len(crush.edge_nodes) if s.contact else 0
        c.threads = threads or threads_for(m)
        for name in ("lam", "shear", "c1", "c2", "bulk", "log_term", "average", "viscosity", "guard", "guard_start"):
            setattr(c, name, float(getattr(law, name)))
        c.rows = 0 if c.rubber else int(law.rows)
        c.distance, c.k = float(crush.touch.distance.numpy()[0]), float(crush.touch.k)
        c.friction, c.plate_friction = float(crush.touch.friction), float(crush.touch.plate_friction)
        c.damping, c.side_free = float(w["damping"].numpy()[0]), int(k.side_free.numpy()[0])
        for name in ("duration", "strain_max", "slow_strain", "slow_speed", "slow_ramp", "slow_end", "side_mass",
                     "side_damping", "time", "side_speed", "side_lost", "drop", "last_out", "work"):  # fmt: skip
            setattr(c, name, float(getattr(k, name).numpy()[0]))
        for ours, theirs in (
            ("start", k.size_start),
            ("old", k.size_old),
            ("new", k.size_new),
            ("out", crush.sums.out),
        ):
            pair = theirs.numpy()[0]
            setattr(c, f"{ours}_x", float(pair[0]))
            setattr(c, f"{ours}_y", float(pair[1]))
        for ours, theirs in self._totals():
            setattr(c, ours, float(theirs.numpy()[0]))
        c.broken = int(crush.sums.broken.numpy()[0])
        for name, source in (("x", "x_new"), ("xo", "x_old"), ("vx", "v"), ("fx", "f"), ("free_x", "free")):
            pair, second = w[source].numpy(), name.replace("x", "y")
            self._own(name, pair[:, 0])
            self._own(second, pair[:, 1])
        for name in ("stiffness", "inertia", "mass"):
            self._own(name, w[name].numpy())
        self._share("side", w["side"])
        # elements in blocks; the last block is filled up with copies of the last element, which count nothing
        self.order = np.minimum(np.arange(self.blocks * lanes), m - 1)
        self._own("corner", self._blocks(crush.quads), np.int32)
        shift = self._blocks(crush.shift.transpose(0, 2, 1).reshape(m, 8))
        self._own("offset", shift)
        self._own("crosses", (shift != 0).any((1, 2)), np.uint8)
        self._own("area0", self._blocks(crush.area0[:, None]))
        self._own("corner0", self._blocks(crush.corner0))
        self._own("length", np.zeros(self.blocks * lanes))
        self._own("resistance", self._blocks(w["resistance"].numpy()[:, None]))
        if c.rubber:
            self._own("begin", self._blocks(self._start_slopes()))
        else:
            self._own("stress", self._blocks(w["stress"].numpy().reshape(m, 16)))
            self._yield_state(w["plastic"].numpy())
        if c.threads > 1:
            self._own("force", np.zeros((self.blocks, 12, lanes)))
            self._share("first", w["first"])
            e, corner = np.divmod(w["corner"].numpy(), 4)
            self._own("slot", (12 * (e // lanes) + corner) * lanes + e % lanes, np.int32)
        for name, source in (("edge_node", "edge_nodes"), ("count", "count"), ("near", "near"), ("segment", "segment"),
                             ("beside", "segment_beside"), ("partner", "partner"), ("near_shift", "near_shift"),
                             ("segment_shift", "segment_shift"), ("slip", "slip"), ("plate_slip", "plate_slip")):  # fmt: skip
            self._share(name, w[source])

    # ---- memory ---------------------------------------------------------

    def _own(self, name: str, values: np.ndarray, kind: Any = np.float64) -> None:
        """Give the C program an array of its own."""
        a = np.array(values, kind, order="C").ravel()
        self.kept[name] = a
        setattr(self.cell, name, a.ctypes.data_as(dict(_Cell._fields_)[name]))

    def _share(self, name: str, array: Any) -> None:
        """Let the C program work in the memory of an existing array."""
        a = array.numpy()
        self.kept[name] = a
        setattr(self.cell, name, a.ctypes.data_as(dict(_Cell._fields_)[name]))

    def _blocks(self, a: np.ndarray) -> np.ndarray:
        """Rows of elements become blocks: for each number of a row, the values of several elements stand side by side."""
        return a[self.order].reshape(self.blocks, self.width, -1).transpose(0, 2, 1)

    def _rows(self, name: str, numbers: int) -> np.ndarray:
        """The opposite way."""
        a = self.kept[name].reshape(self.blocks, numbers, self.width).transpose(0, 2, 1)
        return a.reshape(-1, numbers)[: self.cell.quads]

    def _totals(self) -> list[tuple[str, Any]]:
        names = ("stored", "viscous", "motion", "damped", "contact", "rubbed", "top", "bottom", "gap")
        return [*((n, getattr(self.crush.sums, n)) for n in names), ("guarded", self.crush.sums.guard)]

    # ---- starting values ------------------------------------------------

    def _start_slopes(self) -> np.ndarray:
        """For rubber: how the slopes along the local directions become slopes in the starting shape."""
        k = self.crush.clock
        corner = self.crush.w["x_start"].numpy()[self.crush.quads] + self.crush.shift * k.size_start.numpy()[0]
        along, across = _local_slopes()
        j = np.stack([np.einsum("qk,ekd->eqd", s, corner) for s in (along, across)], 2)  # element, point, local, x/y
        area = np.linalg.det(j)
        inverse = np.linalg.inv(j).transpose(0, 1, 3, 2)  # local, x/y
        return np.concatenate([inverse.reshape(len(j), 4, 4), area[..., None]], 2).reshape(len(j), 20)

    def _yield_state(self, plastic: np.ndarray) -> None:
        """The plastic strain of each point, and the row of the hardening table in which it lies."""
        self._own("plastic", self._blocks(plastic))
        stress = np.array(self.crush.w["table_stress"].numpy())
        strain = np.array(self.crush.w["table_strain"].numpy())
        self._own("table_stress", stress)
        self._own("table_strain", strain)
        rise = np.append(np.diff(stress) / np.diff(strain), 0.0)
        row = np.clip(np.searchsorted(strain, plastic, side="right") - 1, 0, len(strain) - 1)
        base = stress - rise * strain
        until = np.append(strain[1:], np.inf)
        for name, values in (("slope", rise), ("base", base), ("until", until)):
            self._own(name, self._blocks(values[row]))
        self._own("yield", self._blocks(base[row] + rise[row] * plastic))

    # ---- work -----------------------------------------------------------

    def measure(self) -> float:
        """The length that limits the time step."""
        return float(self.lib.cell_measure(ctypes.byref(self.cell)))

    def weigh(self, limit: float) -> float:
        """Give mass to the nodes, more to elements that are shorter than the limit. Returns the added mass."""
        return float(self.lib.cell_weigh(ctypes.byref(self.cell), limit))

    def go(self, dt: float, steps: int) -> None:
        """Calculate some time steps, and show the result in the arrays of the `Crush`."""
        c = self.cell
        c.dt, c.steps = dt, 0
        c.mean_out_x = c.mean_out_y = c.mean_width = c.mean_strain = c.mean_top = c.mean_bottom = 0.0
        self.lib.cell_steps(ctypes.byref(c), steps)
        self.show()

    def show(self) -> None:
        """Positions, sizes, times and totals: everything that is needed between two rounds of time steps."""
        c, k, sums, x = self.cell, self.crush.clock, self.crush.sums, self.crush.w["x_new"].numpy()
        x[:, 0], x[:, 1] = self.kept["x"], self.kept["y"]
        for name in ("time", "dt", "side_speed", "side_lost", "drop", "last_out", "work", "mean_width", "mean_strain",
                     "mean_top", "mean_bottom", "steps"):  # fmt: skip
            getattr(k, name).numpy()[0] = getattr(c, name)
        for ours, theirs in (("old", k.size_old), ("new", k.size_new), ("mean_out", k.mean_out), ("out", sums.out)):
            theirs.numpy()[0] = getattr(c, f"{ours}_x"), getattr(c, f"{ours}_y")
        for ours, theirs in self._totals():
            theirs.numpy()[0] = getattr(c, ours)
        sums.broken.numpy()[0] = c.broken

    def store(self) -> None:
        """Return the whole state to the arrays of the `Crush`."""
        w = self.crush.w
        for name, source in (("xo", "x_old"), ("vx", "v"), ("fx", "f")):
            pair = w[source].numpy()
            pair[:, 0], pair[:, 1] = self.kept[name], self.kept[name.replace("x", "y")]
        for name in ("stiffness", "inertia", "mass"):
            w[name].numpy()[:] = self.kept[name]
        w["resistance"].numpy()[:] = self._rows("resistance", 1)[:, 0]
        if not self.cell.rubber:
            w["stress"].numpy()[:] = self._rows("stress", 16).reshape(-1, 4, 4)
            w["plastic"].numpy()[:] = self._rows("plastic", 4)
        self.show()
