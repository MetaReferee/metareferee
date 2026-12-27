"""Write a plain table and a machine-readable description of a data set.

    pip install mlcroissant
    python tools/describe_data.py mr_2d

The table opens in every spreadsheet program and has one row for each cell. The file croissant.json follows the format
Croissant (https://docs.mlcommons.org/croissant). Search engines for data sets and many learning programs read it.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import pathlib
import sys
from collections.abc import Callable, Iterator

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "datasets/mr_2d"))
REPOSITORY = "https://github.com/MetaReferee/metareferee"
RAW = "https://raw.githubusercontent.com/MetaReferee/metareferee/main/datasets"
KINDS = {".npz": "application/zip", ".csv": "text/csv", ".json": "application/json"}

Column = tuple[str, str, Callable[[int], object]]


def part_of(split: dict) -> dict[tuple[str, int], str]:
    """The part of the split to which each cell belongs."""
    names = ("train", "tune", "test", "out", "refused")
    return {(f, k): part for part in names for f, numbers in split.get(part, {}).items() for k in numbers}


def rounded(v: float) -> str:
    return "" if not np.isfinite(v) else f"{v:.4g}"


def curve_columns(strain: np.ndarray, stress: np.ndarray, last: int) -> list[Column]:
    """The stress at 1%, 2%, ... of compression. The field stays empty behind the end of a test."""
    at = np.arange(1, last + 1) / 100
    table = np.array([np.interp(at, strain, y, right=np.nan) for y in stress.astype(float)])
    return [
        (f"stress_{k + 1:02d}", f"Stress at {k + 1}% compression, in MPa", lambda i, k=k: rounded(table[i, k]))
        for k in range(last)
    ]


def mr_2d(folder: pathlib.Path) -> tuple[str, list[Column], int]:
    from generate import energy

    from metareferee.guess.numbers import LOAD, SHAPE

    f = {k: v for k, v in np.load(folder / "house-plastic-1.npz", allow_pickle=False).items()}
    quick = {k: v for k, v in np.load(folder / "numbers.npz", allow_pickle=False).items()}
    row = {(a, int(b)): k for k, (a, b) in enumerate(zip(quick["family"], quick["number"]))}
    names = [(str(a), int(b)) for a, b in zip(f["family"], f["number"])]
    stiffness = np.exp(quick["numbers"][:, len(SHAPE) + LOAD.index("stiffness along the load")])  # kept as logarithms
    part, taken = part_of(json.loads((folder / "split.json").read_text())), energy(f)
    level = (f["strain"] >= 0.2 - 1e-9) & (f["strain"] <= 0.4 + 1e-9)
    plain = {
        "solid_share": "Share of the cell that is solid",
        "buckling_strain": "Compression at which a perfect elastic cell would begin to buckle",
        "buckling_MPa": "Stress at which a perfect elastic cell would begin to buckle, in MPa",
        "strain_reached": "Compression at which the test ended",
        "jump_share": "Share of the test during which the cell snapped into another shape",
    }
    columns: list[Column] = [
        ("family", "Kind of pattern: honeycomb, noise, re-entrant, symmetric or voronoi", lambda i: names[i][0]),
        ("number", "Number of the pattern in its family", lambda i: names[i][1]),
        ("part", "train, tune or test. Cells marked out or refused are left out.", lambda i: part[names[i]]),
        ("stiffness_MPa", "Stiffness along the load, from a quick calculation, in MPa",
         lambda i: rounded(stiffness[row[names[i]]])),
        ("energy_40_MJ_per_m3", "Energy taken in up to 40% compression, in megajoules for each cubic metre",
         lambda i: rounded(taken[i])),
        ("plateau_MPa", "Average stress between 20% and 40% compression, in MPa",
         lambda i: rounded(float(np.nanmean(f["stress_MPa"][i, level])) if f["strain_reached"][i] >= 0.4 else np.nan)),
        ("jumps", "How often the cell snapped into another shape", lambda i: int(f["jumps"][i])),
    ]  # fmt: skip
    columns += [(k, text, lambda i, k=k: rounded(f[k][i])) for k, text in plain.items()]
    return "cells.csv", columns + curve_columns(f["strain"], f["stress_MPa"], 60), len(names)


def mr_truss(folder: pathlib.Path) -> tuple[str, list[Column], int]:
    from metareferee.guess.struts import STRUT_LOAD, STRUT_SHAPE

    f = {k: v for k, v in np.load(folder / "house-plastic-1.npz", allow_pickle=False).items()}
    names = [(str(a), int(b)) for a, b in zip(f["family"], f["number"])]
    part, quick = part_of(json.loads((folder / "split.json").read_text())), (*STRUT_SHAPE, *STRUT_LOAD)
    x, y = f["strain"].astype(float), f["stress_MPa"].astype(float)
    until = (x <= 0.4 + 1e-9) & (x >= 0)
    taken = np.array([np.trapezoid(row[until], x[until]) for row in y])  # it stays empty if the test ended earlier
    level = (x >= 0.2 - 1e-9) & until
    plain = {
        "true_solid_share": "Share of the cell that is solid. Struts overlap at their joints, which counts once.",
        "solid_share": "Summed volume of all struts, as a share of the cell. Places where they overlap count twice.",
        "diameter": "Diameter of all struts, as a share of the width of the cell",
        "buckling_strain": "Compression at which a perfect elastic lattice would begin to buckle",
        "buckling_MPa": "Stress at which a perfect elastic lattice would begin to buckle, in MPa",
        "strain_reached": "Compression at which the test ended",
        "jump_share": "Share of the test during which the lattice snapped into another shape",
    }
    columns: list[Column] = [
        ("family", "mirrored: an eighth of the cell and its mirror images. cubic: the edges also change places.",
         lambda i: names[i][0]),
        ("number", "Number of the lattice in its family", lambda i: names[i][1]),
        ("pattern", "Which joints are linked. Lattices with the same pattern belong together.",
         lambda i: str(f["pattern"][i])),
        ("part", "train, tune or test", lambda i: part[names[i]]),
        ("joints", "Joints in one cell", lambda i: int(f["first_joint"][i + 1] - f["first_joint"][i])),
        ("struts", "Struts in one cell", lambda i: int(f["first_strut"][i + 1] - f["first_strut"][i])),
        ("stiffness_MPa", "Stiffness along the load, in MPa",
         lambda i: rounded(float(f["numbers"][i, quick.index("stiffness along the load")]))),
        ("energy_40_MJ_per_m3", "Energy taken in up to 40% compression, in megajoules for each cubic metre",
         lambda i: rounded(taken[i])),
        ("plateau_MPa", "Average stress between 20% and 40% compression, in MPa",
         lambda i: rounded(float(np.mean(y[i, level])))),
        ("jumps", "How often the lattice snapped into another shape", lambda i: int(f["jumps"][i])),
    ]  # fmt: skip
    columns += [(k, text, lambda i, k=k: rounded(float(f[k][i]))) for k, text in plain.items()]
    return "lattices.csv", columns + curve_columns(x, y, 49), len(names)


SETS: dict[str, dict] = {
    "mr_2d": {
        "table": mr_2d,
        "name": "MR-2D",
        "description": "5,000 random plane cells of a hard plastic with the curve of a virtual crushing test. All "
        "tests follow the same rules. The set also holds 24,536 further cells with a rougher test.",
        "files": {
            "house-plastic-1.npz": "Pictures and complete curves of 4,998 cells, as tables for numpy",
            "house-plastic-1-rough.npz": "The same cells with a very rough and quick test",
            "house-plastic-1-more.npz": "24,536 further cells with the rough test only, for training",
            "numbers.npz": "38 quick numbers for each cell, such as its stiffness and the thickness of its walls",
            "split.json": "Which cells may be used for training, tuning and testing",
            "target_cells.json": "The cells whose curves serve as wanted curves in Track T",
        },
        "keywords": ["mechanical metamaterials", "lattices", "crushing", "energy absorption", "stress-strain curves"],
        "collection": "All values were calculated with the program MetaReferee and its recipe crush-cell-2d-data 0.1. "
        "A block of 2 x 2 cells is pressed together slowly. No measurement and no data of other groups is included.",
        "preparation": "Five programs draw random patterns. A pattern is accepted if it is one piece that repeats, if "
        "15% to 60% of it is solid, and if no wall is thinner than 7.5% of the cell. Similar cells always belong to "
        "the same part of the split.",
        "missing": "Two of 5,000 cells have no curve, because their test failed or took too long. 461 of 25,000 "
        "further cells are missing, because some jobs stopped early. This does not depend on the behaviour of these "
        "cells.",
        "biases": "The cells are random, so really good designs are rare. There is one material only, and with rubber "
        "or metal other cells win. Each of the five families has the same number of cells, which says nothing about "
        "how common they are in practice.",
        "limitations": "These are calculations and not measurements. The mesh is coarser than in the official test: "
        "the curves typically lie 4% apart. The plastic is a simple law without the influence of speed, layers of a "
        "print or damage. Dense cells can fold in several ways, and a tiny change then gives another curve.",
        "uses": "Training programs that predict crushing curves or propose cells for wanted curves, looking for cells "
        "with a wanted behaviour, and questions about shape and strength.",
        "impact": "Better light and protective structures need less material. No value proves that a real product is "
        "safe, because the calculations were not compared with printed parts of this plastic.",
    },
    "mr_truss": {
        "table": mr_truss,
        "name": "MR-Truss",
        "description": "4,766 random lattices of round struts in space with their stiffness in all directions "
        "and the curve of a virtual crushing test. All tests follow the same rules.",
        "files": {
            "house-plastic-1.npz": "All lattices with their stiffness and their curves, as tables for numpy",
            "split.json": "Which lattices may be used for training, tuning and testing",
            "left_out.json": "62 lattices that are not in the tables, and why",
        },
        "keywords": ["mechanical metamaterials", "strut lattices", "trusses", "crushing", "energy absorption"],
        "collection": "All values were calculated with the program MetaReferee and its recipe crush-struts-3d-data. "
        "Each strut is a chain of beams. A block of 2 x 2 x 2 cells is pressed together slowly. No measurement and no "
        "data of other groups is included.",
        "preparation": "One eighth of a cell is drawn at random, and mirror images fill the rest. A lattice is "
        "accepted if it is one piece that carries load in all directions, if its struts are at least 4.5 diameters "
        "long, if neighbouring struts meet at more than 30 degrees, and if 3% to 12% of it is solid. Lattices with the "
        "same pattern of links always belong to the same part of the split.",
        "missing": "62 lattices were calculated and left out, because their energy account does not close or because "
        "the calculation became unstable. The file left_out.json names them. 172 others were lost together with one of "
        "the computers and were not calculated again. Their numbers are spread evenly over both families.",
        "biases": "The lattices are random, so really good designs are rare. There is one material only. All lattices "
        "have three mirror planes, which leaves out many known designs.",
        "limitations": "These are calculations and not measurements. Beams are a rough picture of real struts: "
        "compared with a much finer calculation, their curves were wrong by up to 25%. The plastic is a simple law "
        "without the influence of speed, layers of a print or damage.",
        "uses": "Training programs that predict the behaviour of strut lattices or propose lattices for a wish, and "
        "questions about shape and strength.",
        "impact": "Better light and protective structures need less material. No value proves that a real product is "
        "safe, because the calculations were not compared with printed parts of this plastic.",
    },
}


def write_table(path: pathlib.Path, columns: list[Column], count: int) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow([name for name, _, _ in columns])
        out.writerows([value(i) for _, _, value in columns] for i in range(count))


def kinds(path: pathlib.Path) -> Iterator[str]:
    """What each column of a table holds: whole numbers, numbers or words."""
    with path.open(encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]
    for values in zip(*rows):
        words = [v for v in values if v]
        try:
            known = [float(v) for v in words]
        except ValueError:
            yield "text"
            continue
        yield "whole" if known and all(v.lstrip("-").isdigit() for v in words) else "number"


def describe(name: str, date: str) -> None:
    import mlcroissant as mlc

    s, folder = SETS[name], ROOT / "datasets" / name
    table, columns, count = s["table"](folder)
    write_table(folder / table, columns, count)
    ctx = mlc.Context(conforms_to="http://mlcommons.org/croissant/1.0")
    files = {table: "One row for each cell, for spreadsheets and for programs that do not know numpy"} | s["files"]
    distribution = [
        mlc.FileObject(
            ctx=ctx, id=file, name=file, description=text, content_url=f"{RAW}/{name}/{file}",
            content_size=f"{(folder / file).stat().st_size} B", encoding_formats=[KINDS[pathlib.Path(file).suffix]],
            sha256=hashlib.sha256((folder / file).read_bytes()).hexdigest(),
        )
        for file, text in files.items()
    ]  # fmt: skip
    types = {"whole": mlc.DataType.INTEGER, "number": mlc.DataType.FLOAT, "text": mlc.DataType.TEXT}
    group = pathlib.Path(table).stem
    fields = [
        mlc.Field(
            ctx=ctx, id=f"{group}/{column}", name=column, description=text, data_types=types[kind],
            source=mlc.Source(ctx=ctx, file_object=table, extract=mlc.Extract(ctx=ctx, column=column)),
        )
        for (column, text, _), kind in zip(columns, kinds(folder / table))
    ]  # fmt: skip
    data = mlc.Metadata(
        ctx=ctx, name=s["name"], description=s["description"], url=f"{REPOSITORY}/tree/main/datasets/{name}",
        license=["https://creativecommons.org/licenses/by/4.0/"], version="0.1.0", keywords=s["keywords"],
        date_published=datetime.datetime.fromisoformat(date), in_language=["en"],
        creators=[mlc.Organization(ctx=ctx, name="MetaReferee contributors", url=REPOSITORY)],
        cite_as=f"MetaReferee contributors, {s['name']}, version 0.1, {REPOSITORY}",
        distribution=distribution,
        record_sets=[mlc.RecordSet(ctx=ctx, id=group, name=group, description=f"One row for each of {count} {group}",
                                   fields=fields)],
        data_collection=s["collection"], data_collection_missing_data=[s["missing"]],
        data_preprocessing_protocol=[s["preparation"]], data_biases=[s["biases"]],
        data_limitations=[s["limitations"]], data_use_cases=[s["uses"]], data_social_impact=s["impact"],
        personal_sensitive_information=["None. The set holds no data about people."],
        data_release_maintenance_plan="Corrected data gets a new version number. Known errors are listed in "
        f"{REPOSITORY}/blob/main/project/ERRORS.md",
    )  # fmt: skip
    (folder / "croissant.json").write_text(json.dumps(data.to_json(), indent=1, default=str) + "\n", encoding="utf-8")
    print(f"{table}: {count} rows, {len(columns)} columns, {(folder / table).stat().st_size / 1e6:.1f} MB")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", choices=list(SETS))
    p.add_argument("--date", default="2026-12-27", help="day on which this version was published")
    a = p.parse_args()
    describe(a.name, a.date)


if __name__ == "__main__":
    main()
