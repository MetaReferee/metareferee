"""The design: a shape, how it repeats, and where it came from.

A design never contains solver settings, and no solver ever changes a design.
Lengths are in millimetres. Node positions are fractions of the repeating cell.
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from metareferee.core.encoding import pack_array, unpack_array
from metareferee.core.schema import check_schema
from metareferee.errors import DesignError, FileError

SCHEMA = "metareferee/design/1"
MAX_FILE_BYTES = 200 * 1024 * 1024


def _array(value: Any, dtype: type, ndim: int, name: str) -> np.ndarray:
    try:
        a: np.ndarray = np.array(value, dtype=dtype)
    except (TypeError, ValueError, OverflowError) as problem:
        raise DesignError(f"The field '{name}' does not hold usable numbers: {problem}.", source=name) from None
    if a.ndim != ndim:
        raise DesignError(f"The field '{name}' has {a.ndim} dimensions, but {ndim} are needed.", source=name)
    if a.dtype.kind == "f" and not np.isfinite(a).all():
        raise DesignError(f"The field '{name}' contains values that are not finite numbers.", source=name)
    a.setflags(write=False)
    return a


@dataclass(frozen=True, eq=False)
class Struts:
    """A network of bars (3D) or walls (2D).

    A strut runs from node `start` to node `end` in the cell that lies `shift` cells further on.
    The radius of a wall in 2D is half of its thickness.
    """

    nodes_fraction: np.ndarray
    start: np.ndarray
    end: np.ndarray
    shift: np.ndarray
    radius_mm: np.ndarray

    def __post_init__(self) -> None:
        nodes = _array(self.nodes_fraction, float, 2, "nodes_fraction")
        start, end = _array(self.start, int, 1, "from"), _array(self.end, int, 1, "to")
        shift, radius = _array(self.shift, int, 2, "shift"), _array(self.radius_mm, float, 1, "radius_mm")
        n, d, m = len(nodes), nodes.shape[1], len(start)
        if d not in (2, 3):
            raise DesignError(f"Nodes need 2 or 3 coordinates, not {d}.", source="nodes_fraction")
        if n == 0 or m == 0:
            raise DesignError("A strut design needs at least one node and one strut.", source="struts")
        if len(end) != m or shift.shape != (m, d) or len(radius) != m:
            raise DesignError(
                "The lists 'from', 'to', 'shift' and 'radius_mm' have different lengths.", source="struts"
            )
        if min(start.min(), end.min()) < 0 or max(start.max(), end.max()) >= n:
            raise DesignError(
                f"A strut names a node that does not exist. The design has {n} nodes.",
                source="struts",
                advice="Count nodes from 0.",
            )
        if (radius <= 0).any():
            raise DesignError("Every strut needs a radius above zero.", source="radius_mm")
        if np.abs(shift).max(initial=0) > 1000 or np.abs(nodes).max(initial=0) > 1000:
            raise DesignError(
                "A node or strut lies more than 1,000 cells away.",
                source="shift",
                advice="Give node positions as fractions of the cell, not in millimetres.",
            )
        for name, value in (
            ("nodes_fraction", nodes),
            ("start", start),
            ("end", end),
            ("shift", shift),
            ("radius_mm", radius),
        ):
            object.__setattr__(self, name, value)

    @property
    def dim(self) -> int:
        return int(self.nodes_fraction.shape[1])

    def vectors_mm(self, cell_mm: np.ndarray) -> np.ndarray:
        """The vector from the start to the end of every strut."""
        x = self.nodes_fraction
        return (x[self.end] + self.shift - x[self.start]) @ cell_mm


@dataclass(frozen=True, eq=False)
class Grid:
    """A picture made of squares (2D) or a block made of cubes (3D). True means solid.

    The first index runs along the first repeat direction, the second along the second, and so on.
    """

    solid: np.ndarray

    def __post_init__(self) -> None:
        a = np.asarray(self.solid)
        if a.dtype != bool:
            values = np.unique(a)
            if not np.isin(values, (0, 1)).all():
                raise DesignError(
                    "A pixel or voxel design may contain only 0 (empty) and 1 (solid).",
                    source="solid",
                    advice="Choose a threshold and turn the values into 0 and 1 first.",
                )
            a = a.astype(bool)
        if a.ndim not in (2, 3):
            raise DesignError(f"A grid needs 2 or 3 dimensions, not {a.ndim}.", source="solid")
        if min(a.shape) < 1 or not a.any():
            raise DesignError("The grid contains no solid material.", source="solid")
        a = a.copy()
        a.setflags(write=False)
        object.__setattr__(self, "solid", a)

    @property
    def dim(self) -> int:
        return int(self.solid.ndim)


@dataclass(frozen=True)
class Surface:
    """A thin wall around the surface where an equation in x, y and z equals zero.

    One repeat of the cell is an angle of 2 pi in x, y and z. See metareferee.geometry.equations.
    """

    equation: str
    wall_mm: float

    def __post_init__(self) -> None:
        if not isinstance(self.equation, str) or not self.equation.strip():
            raise DesignError("A surface design needs an equation.", source="equation")
        if not np.isfinite(self.wall_mm) or self.wall_mm <= 0:
            raise DesignError("The wall thickness must be above zero.", source="wall_mm")

    @property
    def dim(self) -> int:
        return 3


@dataclass(frozen=True, eq=False)
class Region:
    """All of the space where an equation in x, y and z is greater than zero.

    So one side of a surface is filled. Papers call such a lattice a solid network, a skeletal or a strut-based one.
    One repeat of the cell is an angle of 2 pi in x, y and z.
    """

    equation: str

    def __post_init__(self) -> None:
        if not isinstance(self.equation, str) or not self.equation.strip():
            raise DesignError("A filled region needs an equation.", source="equation")

    @property
    def dim(self) -> int:
        return 3


@dataclass(frozen=True, eq=False)
class Mesh:
    """A closed surface made of triangles. Corners are counted counter-clockwise seen from outside."""

    vertices_mm: np.ndarray
    triangles: np.ndarray

    def __post_init__(self) -> None:
        v, t = _array(self.vertices_mm, float, 2, "vertices_mm"), _array(self.triangles, int, 2, "triangles")
        if v.shape[1] != 3 or t.shape[1] != 3 or len(t) < 4:
            raise DesignError("A closed mesh needs 3D points and at least four triangles.", source="triangles")
        if t.min() < 0 or t.max() >= len(v):
            raise DesignError("A triangle names a point that does not exist.", source="triangles")
        object.__setattr__(self, "vertices_mm", v)
        object.__setattr__(self, "triangles", t)

    @property
    def dim(self) -> int:
        return 3


Shape = Struts | Grid | Surface | Region | Mesh


def _origin() -> dict[str, Any]:
    return {"method": "unknown", "version": "", "target": None, "tries": 1, "licence": "unknown"}


@dataclass(frozen=True, eq=False)
class Design:
    """One design with its repeating cell and its history.

    cell_mm holds one repeat vector per row. `stated` keeps numbers that the designer claimed, such as
    the relative density. The referee never uses them for a score; it only reports differences.
    """

    name: str
    shape: Shape
    cell_mm: np.ndarray
    periodic: tuple[bool, ...] = ()
    load_direction: tuple[float, ...] = ()
    stated: dict[str, float] = field(default_factory=dict)
    origin: dict[str, Any] = field(default_factory=_origin)

    def __post_init__(self) -> None:
        d = self.shape.dim
        cell = _array(self.cell_mm, float, 2, "cell_mm")
        if cell.shape != (d, d):
            raise DesignError(f"cell_mm must hold {d} repeat vectors with {d} numbers each.", source="cell_mm")
        longest = np.linalg.norm(cell, axis=1).max()
        if abs(np.linalg.det(cell)) < 1e-9 * longest**d or longest <= 0:
            raise DesignError("The repeat vectors do not span a cell with a volume.", source="cell_mm")
        periodic = tuple(bool(p) for p in self.periodic) or (True,) * d
        load = tuple(float(c) for c in self.load_direction) or (0.0,) * (d - 1) + (1.0,)
        if len(periodic) != d or len(load) != d:
            raise DesignError(f"'periodic' and 'load_direction' need {d} entries.", source="periodic")
        if not np.isfinite(load).all() or np.linalg.norm(load) == 0:
            raise DesignError("The load direction must not be zero.", source="load_direction")
        object.__setattr__(self, "cell_mm", cell)
        object.__setattr__(self, "periodic", periodic)
        object.__setattr__(self, "load_direction", load)
        object.__setattr__(self, "stated", {str(k): float(v) for k, v in self.stated.items()})
        object.__setattr__(self, "origin", {**_origin(), **self.origin})

    @property
    def dim(self) -> int:
        return self.shape.dim

    @property
    def kind(self) -> str:
        if isinstance(self.shape, Grid):
            return "pixels" if self.dim == 2 else "voxels"
        return {Struts: "struts", Surface: "surface", Region: "region", Mesh: "mesh"}[type(self.shape)]

    @property
    def cell_volume(self) -> float:
        """Volume of the cell in mm^3, or area in mm^2 for a 2D design."""
        return float(abs(np.linalg.det(self.cell_mm)))

    def with_shape(self, shape: Shape) -> Design:
        return replace(self, shape=shape)

    # ---- files ----------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema": SCHEMA,
            "name": self.name,
            "kind": self.kind,
            "cell_mm": self.cell_mm.tolist(),
            "periodic": list(self.periodic),
            "load_direction": list(self.load_direction),
            "origin": self.origin,
        }
        if self.stated:
            out["stated"] = self.stated
        s = self.shape
        if isinstance(s, Struts):
            out["nodes_fraction"] = s.nodes_fraction.tolist()
            out["struts"] = [
                {"from": int(i), "to": int(j), "shift": [int(c) for c in k], "radius_mm": float(r)}
                for i, j, k, r in zip(s.start, s.end, s.shift, s.radius_mm)
            ]
        elif isinstance(s, Grid):
            out["solid"] = pack_array(s.solid)
        elif isinstance(s, Surface):
            out["equation"], out["wall_mm"] = s.equation, s.wall_mm
        elif isinstance(s, Region):
            out["equation"] = s.equation
        else:
            out["vertices_mm"], out["triangles"] = pack_array(s.vertices_mm), pack_array(s.triangles)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, source: str = "") -> Design:
        check_schema("design", data, source=source)
        kind = data["kind"]
        shape: Shape
        if kind == "struts":
            rows = data["struts"]
            shape = Struts(
                _array(data["nodes_fraction"], float, 2, "nodes_fraction"),
                _array([r["from"] for r in rows], int, 1, "from"),
                _array([r["to"] for r in rows], int, 1, "to"),
                _array([r["shift"] for r in rows], int, 2, "shift"),
                _array([r["radius_mm"] for r in rows], float, 1, "radius_mm"),
            )
        elif kind in ("pixels", "voxels"):
            shape = Grid(unpack_array(data["solid"], source=source))
        elif kind == "surface":
            shape = Surface(data["equation"], float(_array(data["wall_mm"], float, 0, "wall_mm")))
        elif kind == "region":
            shape = Region(data["equation"])
        else:
            shape = Mesh(
                unpack_array(data["vertices_mm"], source=source), unpack_array(data["triangles"], source=source)
            )
        design = cls(
            data["name"],
            shape,
            data["cell_mm"],
            tuple(data.get("periodic", ())),
            tuple(data.get("load_direction", ())),
            data.get("stated", {}),
            data.get("origin", {}),
        )
        if design.kind != kind:
            raise DesignError(f"The file says '{kind}', but the data describes '{design.kind}'.", source=source)
        return design

    def save(self, path: str | pathlib.Path) -> None:
        pathlib.Path(path).write_text(json.dumps(self.to_dict(), indent=1, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | pathlib.Path) -> Design:
        path = pathlib.Path(path)
        return cls.from_dict(read_json(path), source=str(path))


def read_json(path: str | pathlib.Path, limit: int = MAX_FILE_BYTES) -> dict[str, Any]:
    """Read a JSON file with clear errors. The file is data only and nothing in it is run."""
    path = pathlib.Path(path)
    try:
        size = path.stat().st_size
        if size > limit:
            raise FileError(f"The file has {size:,} bytes and the limit is {limit:,}.", source=str(path))
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as problem:
        raise FileError(
            f"The file cannot be opened: {problem.strerror}.",
            source=str(path),
            advice="Check the path and the file name.",
        ) from None
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as problem:
        raise FileError(f"This is not a valid JSON file: {problem}.", source=str(path)) from None
    if not isinstance(data, dict):
        raise FileError("The file must contain one JSON object in curly brackets.", source=str(path))
    return data


def cube(size_mm: float, dim: int = 3) -> np.ndarray:
    """Repeat vectors of a cubic (or square) cell."""
    return np.eye(dim) * float(size_mm)


def struts_from_list(
    nodes: Sequence[Sequence[float]] | np.ndarray,
    rows: Sequence[tuple[int, int, Sequence[int]]],
    radius_mm: float | Sequence[float],
) -> Struts:
    """Short way to write a lattice: rows are (from, to, shift)."""
    r = np.broadcast_to(np.asarray(radius_mm, float), (len(rows),)).copy()
    return Struts(
        np.asarray(nodes, float),
        np.array([a for a, _, _ in rows]),
        np.array([b for _, b, _ in rows]),
        np.array([list(s) for _, _, s in rows], int),
        r,
    )
