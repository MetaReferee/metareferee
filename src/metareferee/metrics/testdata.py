"""Read measured compression tests: force and displacement, or stress and strain."""

from __future__ import annotations

import csv
import pathlib

import numpy as np

from metareferee.errors import FileError, RefereeError

MAX_BYTES = 200_000_000
STRAIN = ("strain", "engineering strain", "eps")
STRESS = ("stress_mpa", "stress", "stress (mpa)", "engineering stress (mpa)")
MOVE = ("displacement_mm", "displacement", "displacement (mm)", "extension (mm)", "extension_mm")
FORCE = ("force_n", "force", "force (n)", "load (n)", "load_n", "load")


def read_table(path: str | pathlib.Path) -> dict[str, np.ndarray]:
    """Read a text table with one header line. Commas, semicolons and tabs work, and so does a decimal comma."""
    path = pathlib.Path(path)
    try:
        if path.stat().st_size > MAX_BYTES:
            raise FileError(f"The table is larger than {MAX_BYTES:,} bytes.", source=str(path))
        lines = [t for t in path.read_text(encoding="utf-8-sig").splitlines() if t.strip() and not t.startswith("#")]
    except (OSError, UnicodeDecodeError) as problem:
        raise FileError(f"The file cannot be read: {problem}.", source=str(path)) from None
    if len(lines) < 3:
        raise FileError("The table needs a header line and at least two rows.", source=str(path))
    mark = max(";\t,", key=lambda m: (lines[0].count(m), m != ","))
    rows = list(csv.reader(lines, delimiter=mark))
    names = [name.strip().lower() for name in rows[0]]
    values = np.full((len(rows) - 1, len(names)), np.nan)
    for i, row in enumerate(rows[1:]):
        if len(row) != len(names):
            raise FileError(f"Row {i + 2} has {len(row)} columns, but the header has {len(names)}.", source=str(path))
        for j, text in enumerate(row):
            text = text.strip().replace(",", ".") if mark != "," else text.strip()
            try:
                values[i, j] = float(text)
            except ValueError:
                raise FileError(
                    f"Row {i + 2} holds '{text[:20]}' where a number is needed.", source=str(path)
                ) from None
    return {name: values[:, j] for j, name in enumerate(names)}


def _pick(table: dict[str, np.ndarray], names: tuple[str, ...]) -> np.ndarray | None:
    return next((table[n] for n in names if n in table), None)


def read_test(
    path: str | pathlib.Path,
    *,
    height_mm: float | None = None,
    area_mm2: float | None = None,
    machine_N_per_mm: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Strain and stress in MPa from one test, with compression as positive.

    height_mm, area_mm2: original size of the sample, needed for force and displacement.
    machine_N_per_mm:    stiffness of the test machine. The part of the movement that the machine itself took up
                         is then removed.
    """
    table = read_table(path)
    strain, stress = _pick(table, STRAIN), _pick(table, STRESS)
    if strain is None or stress is None:
        move, force = _pick(table, MOVE), _pick(table, FORCE)
        if move is None or force is None:
            raise FileError(
                f"The columns were not recognised: {', '.join(table)}.",
                source=str(path),
                advice="Name them 'displacement_mm' and 'force_N', or 'strain' and 'stress_MPa'.",
            )
        if not height_mm or not area_mm2 or height_mm <= 0 or area_mm2 <= 0:
            raise RefereeError(
                "The original height and area of the sample are needed.",
                source=str(path),
                advice="Add --height-mm 30 --area-mm2 900, with the size of your sample.",
            )
        if machine_N_per_mm:
            move = move - force / machine_N_per_mm
        strain, stress = move / height_mm, force / area_mm2
    if not np.isfinite([strain, stress]).all():
        raise FileError("The table contains values that are not finite numbers.", source=str(path))
    if abs(stress.min()) > abs(stress.max()):  # compression was written as negative
        strain, stress = -strain, -stress
    if strain[np.argmax(np.abs(strain))] < 0:
        strain = -strain
    # small backward steps come from noise in the displacement sensor
    back = np.maximum.accumulate(strain) - strain
    if back.max() > 0.01:
        raise RefereeError(
            "The strain falls by more than 1% somewhere, so this is not a single loading curve.",
            source=str(path),
            advice="Keep only the part where the sample is pressed together.",
        )
    keep = np.concatenate([[True], np.diff(np.maximum.accumulate(strain)) > 0])
    return strain[keep], stress[keep]
