"""How close is a design to designs that already exist?"""

from __future__ import annotations

import pathlib
from typing import Any

import numpy as np

from metareferee.checks.report import PASS, SKIP, WARN, Report
from metareferee.core.design import Design
from metareferee.core.fingerprint import nearest, shape_vector
from metareferee.errors import FileError
from metareferee.readers.arrays import read_arrays

NEAR_COPY = 0.03
"""Below this distance two designs count as copies.

Moving a design inside its cell changes its vector by at most 0.03, and by less than 0.015 for most shapes. Making a
lattice one fifth denser moves it by about 0.02 for thin walls and by 0.06 to 0.13 for struts.
"""


class Library:
    """Shape vectors of known designs. Only the vectors are stored, not the designs.

    Plane cells and cells in space have vectors of different length and are kept apart.
    """

    def __init__(self, groups: list[tuple[np.ndarray, list[str]]]) -> None:
        self.groups: dict[int, tuple[np.ndarray, list[str]]] = {}
        for vectors, names in groups:
            if vectors.ndim != 2 or len(vectors) != len(names) or vectors.shape[1] in self.groups:
                raise FileError("The library needs one name for each design.", source="library")
            self.groups[vectors.shape[1]] = vectors, names

    @classmethod
    def from_designs(cls, designs: list[Design]) -> Library:
        found: dict[int, tuple[list[np.ndarray], list[str]]] = {}
        for d in designs:
            v = shape_vector(d)
            vectors, names = found.setdefault(len(v), ([], []))
            vectors.append(v)
            names.append(d.name)
        return cls([(np.array(vectors), names) for vectors, names in found.values()])

    def save(self, path: str | pathlib.Path) -> None:
        out: dict[str, Any] = {}
        for k, (vectors, names) in enumerate(self.groups.values()):
            text = "\n".join(n.replace("\n", " ") for n in names)
            out |= {f"vectors_{k}": vectors, f"names_utf8_{k}": np.frombuffer(text.encode("utf-8"), np.uint8)}
        np.savez_compressed(path, **out)

    @classmethod
    def load(cls, path: str | pathlib.Path) -> Library:
        a = read_arrays(path)
        groups: list[tuple[np.ndarray, list[str]]] = []
        while f"vectors_{len(groups)}" in a and f"names_utf8_{len(groups)}" in a:
            text = a[f"names_utf8_{len(groups)}"].astype(np.uint8).tobytes().decode("utf-8", "replace")
            groups.append((a[f"vectors_{len(groups)}"], text.split("\n")))
        if not groups:
            raise FileError("This is not a library of shape vectors.", source=str(path))
        return cls(groups)


def check_copy(design: Design, library: Library | None) -> Report:
    report = Report()
    if library is None or not library.groups:
        report.add(
            "copy check", SKIP, "No library of known designs was given, so the design was not compared with any."
        )
        return report
    v = shape_vector(design)
    if len(v) not in library.groups:
        report.add("copy check", SKIP, "The library holds only designs with another number of dimensions.")
        return report
    vectors, names = library.groups[len(v)]
    i, distance = nearest(v, vectors)
    close = distance < NEAR_COPY
    report.add(
        "copy check",
        WARN if close else PASS,
        f"The most similar known design is '{names[i]}' at a distance of "
        f"{distance:.3f}." + (" This is practically a copy." if close else ""),
        distance,
    )
    return report
