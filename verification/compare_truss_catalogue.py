"""Compare the beam method with a published catalogue of 17,000 trusses.

The catalogue of T. S. Lumpe and T. Stankovic (Exploring the property space of periodic cellular structures based on
crystal networks, PNAS 2021, https://doi.org/10.1073/pnas.2003504118) lists trusses together with their stiffness,
calculated by the authors with their own beam program. It was made without any knowledge of this project, so it is a
good outside check. You need your own copy of the table, because it is not part of this repository.

    python verification/compare_truss_catalogue.py data.pkl out.csv --sample 1000
    python verification/compare_truss_catalogue.py data.pkl out.csv --summary         only evaluate a finished table

The file must be the table of plain lists that the MetamatBench collection uses. A Python pickle file can run code when
it is opened, so this script opens it with a reader that refuses everything except numbers, texts, lists and tables.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import pickle

import numpy as np

from metareferee.core.design import Struts
from metareferee.engines.beams import lattice_stiffness
from metareferee.errors import RefereeError
from metareferee.geometry.struts import crossings, normalise, radius_for_density
from metareferee.readers.strut_graphs import cell_from_lengths

DENSITY, YOUNGS, POISSON = 0.01, 1.0, 0.3
"""The catalogue states its values for these numbers."""
VALUES = ("E1", "E2", "E3", "G23", "G13", "G12", "n23", "n13", "n12", "n32", "n31", "n21")


class PlainReader(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> object:
        raise pickle.UnpicklingError(f"refused, because it could run code: {module}.{name}")

    def persistent_load(self, pid: object) -> object:
        raise pickle.UnpicklingError("refused: a link to something outside of the file")


def calculated(row: dict) -> tuple[np.ndarray, int]:
    """Twelve values of one truss, in the order of the catalogue, and the number of crossing struts."""
    cell = cell_from_lengths(np.array(row["lengths"], float), np.array(row["angles"], float))
    nodes = np.array(row["Nodal positions"], float).reshape(-1, 3)
    edges = np.array(row["Edge index"], int).reshape(-1, 2)
    s = Struts(nodes, edges[:, 0], edges[:, 1], np.zeros((len(edges), 3), int), np.ones(len(edges)))
    s = normalise(s)
    r = radius_for_density(s, cell, DENSITY)
    s = Struts(s.nodes_fraction, s.start, s.end, s.shift, np.full(len(s.start), r))
    give = np.linalg.inv(lattice_stiffness(s, cell, YOUNGS, POISSON, beams="slender"))
    youngs, shear = 1 / np.diag(give)[:3], 1 / np.diag(give)[3:]
    poisson = [-give[i, j] / give[i, i] for i, j in ((1, 2), (0, 2), (0, 1), (2, 1), (2, 0), (1, 0))]
    return np.concatenate([youngs, shear, poisson]), crossings(s, cell)


def summary(path: str) -> None:
    """The worst of the six stiffness values decides about each truss."""
    with pathlib.Path(path).open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if not r["problem"]]
    own, stated = (np.array([[float(r[f"{k}_{v}"]) for v in VALUES[:6]] for r in rows]) for k in ("own", "stated"))
    worst = np.abs(own / stated - 1).max(1)
    crossing = np.array([int(r["crossings"]) > 0 or r["stated_overlap"] == "1" for r in rows])
    for name, group in (
        ("all", np.ones(len(rows), bool)),
        ("with crossing struts", crossing),
        ("without crossing struts", ~crossing),
    ):
        w = worst[group]
        if len(w):
            print(
                f"{name:24s} {len(w):6d} trusses, typical difference {np.median(w):.2%}, within 1%: "
                f"{(w <= 0.01).mean():.1%}, more than 5%: {(w > 0.05).sum()}"
            )


def main() -> None:
    p = argparse.ArgumentParser(description="Compare the beam method with a published catalogue of trusses.")
    p.add_argument("catalogue")
    p.add_argument("out")
    p.add_argument("--sample", type=int, help="number of trusses, chosen at random (default: all)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--most-struts", type=int, default=400, help="leave out trusses with more struts than this")
    p.add_argument("--summary", action="store_true", help="only evaluate a finished table")
    a = p.parse_args()
    if a.summary:
        return summary(a.out)
    with pathlib.Path(a.catalogue).open("rb") as f:
        rows = PlainReader(f).load()
    chosen = np.arange(len(rows))
    if a.sample and a.sample < len(rows):
        chosen = np.sort(np.random.default_rng(a.seed).choice(len(rows), a.sample, replace=False))
    names = ["name", "struts", "stated_overlap", "crossings", "problem"]
    names += [f"{kind}_{v}" for v in VALUES for kind in ("own", "stated")]
    with pathlib.Path(a.out).open("w", newline="") as f:
        table = csv.DictWriter(f, names)
        table.writeheader()
        for number, k in enumerate(chosen, 1):
            row = rows[k]
            out = {"name": row["Name"], "struts": len(row["Edge index"]), "problem": ""}
            out["stated_overlap"] = int(bool(row.get("has overlapping bars")))
            stated = [*row.get("Young", []), *row.get("Shear", [])]
            if len(stated) != 6 or out["struts"] > a.most_struts:
                out["problem"] = "no stated values" if len(stated) != 6 else "left out, too many struts"
                table.writerow(out)
                continue
            try:
                own, out["crossings"] = calculated(row)
            except (RefereeError, np.linalg.LinAlgError, RuntimeError) as problem:
                out["problem"] = str(problem).splitlines()[0][:120]
                table.writerow(out)
                continue
            for name, x, y in zip(VALUES, own, [*stated, *row["Poisson"]]):
                out[f"own_{name}"], out[f"stated_{name}"] = f"{x:.6g}", y
            table.writerow(out)
            if number % 500 == 0:
                f.flush()
                print(f"{number} of {len(chosen)}", flush=True)
    summary(a.out)


if __name__ == "__main__":
    main()
