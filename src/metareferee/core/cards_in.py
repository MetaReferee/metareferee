"""The input cards: material, printer profile, recipe and target.

Each one is a small file with a published format. The built-in ones live in metareferee/data.
"""

from __future__ import annotations

import functools
import json
import pathlib
from dataclasses import dataclass, field
from importlib import resources
from typing import Any

import numpy as np
import yaml

from metareferee.core.design import read_json
from metareferee.core.encoding import canonical_json, sha256
from metareferee.core.schema import check_schema
from metareferee.errors import FileError

DATA = resources.files("metareferee").joinpath("data")
MAX_YAML_BYTES = 1024 * 1024


class _StrictLoader(yaml.SafeLoader):
    """A safe YAML reader that also refuses repeated keys, which would silently hide a value."""

    def construct_mapping(self, node: Any, deep: bool = False) -> dict:
        seen: set[str] = set()
        for k, _ in node.value:
            name = str(self.construct_object(k, deep=deep))
            if name in seen:
                raise yaml.YAMLError(
                    f"the entry '{name}' appears twice, for the second time in line {k.start_mark.line + 1}"
                )
            seen.add(name)
        return super().construct_mapping(node, deep=deep)


def read_yaml(path: pathlib.Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
        if len(text) > MAX_YAML_BYTES:
            raise FileError(f"The file is larger than {MAX_YAML_BYTES:,} bytes.", source=str(path))
        if "&" in text and "*" in text:  # linked parts can make a tiny file grow without end
            for token in yaml.scan(text, Loader=yaml.SafeLoader):
                if isinstance(token, yaml.AliasToken):
                    raise FileError(
                        "YAML files with linked parts (&name and *name) are not accepted.", source=str(path)
                    )
        data = yaml.load(text, Loader=_StrictLoader)
    except OSError as problem:
        raise FileError(f"The file cannot be opened: {problem.strerror}.", source=str(path)) from None
    except (yaml.YAMLError, UnicodeDecodeError, RecursionError) as problem:
        raise FileError(f"This is not a valid YAML file: {problem}", source=str(path)) from None
    if not isinstance(data, dict):
        raise FileError("The file must contain named fields.", source=str(path))
    return data


def _read(path: str | pathlib.Path) -> dict[str, Any]:
    path = pathlib.Path(path)
    return read_json(path) if path.suffix == ".json" else read_yaml(path)


def _find(folder: str, name: str | pathlib.Path) -> tuple[dict[str, Any], str]:
    """Load a built-in card by its name, or a card from a file path."""
    path = pathlib.Path(str(name))
    if path.suffix in (".yaml", ".yml", ".json"):
        return _read(path), str(path)
    built_in = DATA.joinpath(folder, f"{name}.yaml")
    if not built_in.is_file():
        known = sorted(p.name[:-5] for p in DATA.joinpath(folder).iterdir() if p.name.endswith(".yaml"))
        raise FileError(
            f"There is no built-in entry called '{name}' in {folder}.",
            source=str(name),
            advice=f"Use one of these names, or the path of a file: {', '.join(known)}.",
        )
    with resources.as_file(built_in) as real:
        return read_yaml(real), f"built-in {folder}/{name}"


@dataclass(frozen=True)
class Material:
    """A material law with its constants and its published source."""

    name: str
    law: str  # "elastic", "plastic" or "rubber"
    source: str
    youngs_MPa: float = 0.0
    poisson: float = 0.0
    hardening: tuple[tuple[float, float], ...] = ()  # pairs of true stress and plastic strain
    c1_MPa: float = 0.0
    c2_MPa: float = 0.0
    bulk_MPa: float = 0.0
    licence: str = ""
    valid_strain: float | None = None
    notes: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, source: str = "") -> Material:
        check_schema("material", data, source=source)
        fields = {k: v for k, v in data.items() if k not in ("schema", "density_t_per_mm3")}
        table = tuple((float(a), float(b)) for a, b in fields.pop("hardening", ()))
        if table:
            stress, strain = np.array(table).T
            if strain[0] != 0 or (np.diff(strain) <= 0).any() or (np.diff(stress) < 0).any() or stress[0] <= 0:
                raise FileError(
                    "The hardening table must start at plastic strain 0, and both columns must grow.", source=source
                )
        return cls(hardening=table, **fields)

    @classmethod
    def load(cls, name: str | pathlib.Path) -> Material:
        data, source = _find("materials", name)
        return cls.from_dict(data, source=source)

    @property
    def shear_MPa(self) -> float:
        return 2 * self.c1_MPa if self.law == "rubber" else self.youngs_MPa / (2 * (1 + self.poisson))

    @property
    def lame_MPa(self) -> float:
        """The constant that links volume change to pressure in small deformations."""
        if self.law == "rubber":  # expand the energy for small strain: c2 (I1 - 3)^2 also resists a change of volume
            return self.bulk_MPa + 8 * self.c2_MPa
        return self.youngs_MPa * self.poisson / ((1 + self.poisson) * (1 - 2 * self.poisson))

    @property
    def side_restrained_MPa(self) -> float:
        """Stiffness of a block that cannot move sideways. It also sets the speed of sound."""
        return self.lame_MPa + 2 * self.shear_MPa

    @property
    def small_strain(self) -> tuple[float, float]:
        """Stiffness and Poisson's ratio for small deformations."""
        g, la = self.shear_MPa, self.lame_MPa
        return g * (3 * la + 2 * g) / (la + g), la / (2 * (la + g))


@dataclass(frozen=True)
class Printer:
    """What one printer and material can make. `assumed` means that no measurement stands behind it."""

    name: str
    process: str
    assumed: bool
    source: str
    smallest_strut_mm: float
    smallest_wall_mm: float
    smallest_gap_mm: float
    steepest_overhang_deg: float
    needs_open_pockets: bool
    longest_bridge_mm: float | None = None
    material: str = ""
    build_direction: tuple[float, ...] = (0.0, 0.0, 1.0)
    samples: int | None = None
    defects: dict[str, dict[str, Any]] = field(default_factory=dict)
    notes: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, source: str = "") -> Printer:
        check_schema("printer", data, source=source)
        fields = {k: v for k, v in data.items() if k != "schema"}
        if "build_direction" in fields:
            fields["build_direction"] = tuple(float(c) for c in fields["build_direction"])
        return cls(**fields)

    @classmethod
    def load(cls, name: str | pathlib.Path) -> Printer:
        data, source = _find("printers", name)
        return cls.from_dict(data, source=source)


@dataclass(frozen=True)
class Recipe:
    """One versioned virtual test. The fingerprint changes when any setting changes."""

    name: str
    track: str
    version: str
    status: str  # "experimental", "candidate", "frozen" or "replica"
    test: str  # "stiffness" or "crushing"
    settings: dict[str, Any]
    materials: tuple[str, ...]
    summary: str = ""
    sampling_points: int = 101
    quality_limits: dict[str, float] = field(default_factory=dict)
    source: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, source: str = "") -> Recipe:
        check_schema("recipe", data, source=source)
        fields = {k: v for k, v in data.items() if k != "schema"}
        fields["materials"] = tuple(fields["materials"])
        return cls(**fields)

    @classmethod
    def load(cls, name: str | pathlib.Path) -> Recipe:
        data, source = _find("recipes", name)
        return cls.from_dict(data, source=source)

    @property
    def fingerprint(self) -> str:
        content = {
            "name": self.name,
            "track": self.track,
            "version": self.version,
            "test": self.test,
            "settings": self.settings,
            "materials": list(self.materials),
            "sampling_points": self.sampling_points,
            "quality_limits": self.quality_limits,
        }
        return sha256(canonical_json(content))

    def label(self) -> str:
        return f"Track {self.track}, {self.name} {self.version} ({self.status})"


@dataclass(frozen=True)
class Target:
    """A wanted curve or a wanted stiffness."""

    name: str
    track: str
    public: bool
    strain: tuple[float, ...] = ()
    stress_MPa: tuple[float, ...] = ()
    stiffness_MPa: tuple[tuple[float, ...], ...] = ()
    source: str = ""
    licence: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, source: str = "") -> Target:
        check_schema("target", data, source=source)
        strain, stress = tuple(map(float, data.get("strain", ()))), tuple(map(float, data.get("stress_MPa", ())))
        if len(strain) != len(stress) or (np.diff(strain) <= 0).any():
            raise FileError(
                "A target curve needs as many stress values as strain values, and the strain must grow.", source=source
            )
        return cls(
            data["name"],
            data["track"],
            bool(data["public"]),
            strain,
            stress,
            tuple(tuple(map(float, row)) for row in data.get("stiffness_MPa", ())),
            data.get("source", ""),
            data.get("licence", ""),
        )

    @classmethod
    def load(cls, path: str | pathlib.Path) -> Target:
        return cls.from_dict(_read(path), source=str(path))


@dataclass(frozen=True)
class TargetSet:
    """Many wanted curves for the same strains, material and test."""

    name: str
    public: bool
    recipe: str
    recipe_version: str
    material: str
    strain: np.ndarray
    curves: dict[str, np.ndarray]
    kinds: dict[str, str]  # "cell": the curve of a real design, "wish": drawn by hand
    source: str = ""
    licence: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, source: str = "") -> TargetSet:
        check_schema("target-set", data, source=source)
        strain = np.array(data["strain"], float)
        curves = {t["name"]: np.array(t["stress_MPa"], float) for t in data["targets"]}
        if len(curves) != len(data["targets"]):
            raise FileError("Two targets have the same name.", source=source)
        if strain[0] != 0 or (np.diff(strain) <= 0).any() or any(len(c) != len(strain) for c in curves.values()):
            raise FileError(
                "Every target curve needs one stress for each strain. The strains begin at 0 and grow.", source=source
            )
        kinds = {t["name"]: t["kind"] for t in data["targets"]}
        about = {k: data[k] for k in ("name", "public", "recipe", "recipe_version", "material")}
        return cls(
            **about, strain=strain, curves=curves, kinds=kinds, source=data.get("source", ""),
            licence=data.get("licence", ""),
        )  # fmt: skip

    @classmethod
    def load(cls, name: str | pathlib.Path) -> TargetSet:
        """A file, or the name of a built-in set."""
        path = pathlib.Path(name)
        if path.suffix == ".json":
            return cls.from_dict(read_json(path), source=str(path))
        file = DATA.joinpath("targets", f"{name}.json")
        if not str(name).replace("-", "").replace(".", "").isalnum() or not file.is_file():
            raise FileError(f"There is no target set called '{name}'.", source=str(name))
        return cls.from_dict(json.loads(file.read_text(encoding="utf-8")), source=str(name))


@functools.cache
def built_in(folder: str) -> tuple[str, ...]:
    """Names of the built-in materials, printers or recipes."""
    return tuple(sorted(p.name[:-5] for p in DATA.joinpath(folder).iterdir() if p.name.endswith(".yaml")))
