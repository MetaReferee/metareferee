"""How close is a design to designs that already exist?"""

from __future__ import annotations

import pathlib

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
    """Shape vectors of known designs. Only the vectors are stored, not the designs."""

    def __init__(self, vectors: np.ndarray, names: list[str]) -> None:
        if len(vectors) != len(names):
            raise FileError("The library needs one name for each design.", source="library")
        self.vectors, self.names = vectors, names

    @classmethod
    def from_designs(cls, designs: list[Design]) -> Library:
        return cls(np.array([shape_vector(d) for d in designs]), [d.name for d in designs])

    def save(self, path: str | pathlib.Path) -> None:
        text = np.frombuffer("\n".join(n.replace("\n", " ") for n in self.names).encode("utf-8"), np.uint8)
        np.savez_compressed(path, vectors=self.vectors, names_utf8=text)

    @classmethod
    def load(cls, path: str | pathlib.Path) -> Library:
        a = read_arrays(path)
        if "vectors" not in a or "names_utf8" not in a or a["vectors"].ndim != 2:
            raise FileError("This is not a library of shape vectors.", source=str(path))
        return cls(a["vectors"], a["names_utf8"].astype(np.uint8).tobytes().decode("utf-8", "replace").split("\n"))


def check_copy(design: Design, library: Library | None) -> Report:
    report = Report()
    if library is None or len(library.names) == 0:
        report.add(
            "copy check", SKIP, "No library of known designs was given, so the design was not compared with any."
        )
        return report
    v = shape_vector(design)
    if library.vectors.shape[1] != len(v):
        report.add("copy check", SKIP, "The library holds designs with another number of dimensions.")
        return report
    i, distance = nearest(v, library.vectors)
    close = distance < NEAR_COPY
    report.add(
        "copy check",
        WARN if close else PASS,
        f"The most similar known design is '{library.names[i]}' at a distance of "
        f"{distance:.3f}." + (" This is practically a copy." if close else ""),
        distance,
    )
    return report
