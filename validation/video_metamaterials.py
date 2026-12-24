"""Replica R1: does the crushing engine repeat the published curves of the VideoMetamaterials study?

J.-H. Bastek and D. M. Kochmann published about 53,000 plastic pixel cells with their stress-strain curves (Inverse
design of nonlinear mechanical metamaterials via video denoising diffusion models, Nature Machine Intelligence 2023,
https://doi.org/10.1038/s42256-023-00762-x). Download the data from https://doi.org/10.3929/ethz-b-000629716 (9.9 GB,
CC BY 4.0). Then run three commands:

    python validation/video_metamaterials.py pick geometries.csv stress_strain_data.csv work      choose 50 designs
    python validation/video_metamaterials.py run work                                             crush them
    python validation/video_metamaterials.py report work                                          compare the curves

The choice follows a fixed rule and never looks at a result of ours. The second command can be stopped at any time. It
continues where it ended, and several computers can share the work with --part 1/4, --part 2/4 and so on.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Grid
from metareferee.core.result import RawResult
from metareferee.engines.interface import get_engine
from metareferee.metrics.curves import curve_error, resample
from metareferee.readers.grids import mirror_quarter
from metareferee.tracks.crushing import curve

LIMITS = {"median": 0.08, "error": 0.15, "share": 0.8}
"""The gate: the median error is at most 0.08, and four in five designs lie below 0.15."""


def choose(density: np.ndarray, curves: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Row numbers, spread evenly over the density and over the type of curve.

    The designs are sorted by density and cut into groups of equal size. Each group is sorted by how much the stress
    rises towards the end, and cut again. One design is drawn from each part.
    """
    if count >= len(density):
        return np.arange(len(density))
    points = curves.shape[1]
    rise = curves[:, -1] / np.maximum(curves[:, : points // 2 + 1].max(1), 1e-9)
    groups = max(1, round((2 * count) ** 0.5))
    share = [count // groups + (k < count % groups) for k in range(groups)]
    rng, picked = np.random.default_rng(seed), []
    for rows, wanted in zip(np.array_split(np.argsort(density, kind="stable"), groups), share):
        for part in np.array_split(rows[np.argsort(rise[rows], kind="stable")], wanted):
            picked.append(int(rng.choice(part)))
    return np.array(sorted(picked))


def pick(a: argparse.Namespace) -> None:
    pictures: list[np.ndarray] = []
    with open(a.geometries, encoding="utf-8") as f:
        for line in f:
            pictures.append(np.array(line.split(","), float) > 0.5)
    curves = np.atleast_2d(np.genfromtxt(a.curves, delimiter=","))
    if len(pictures) != len(curves):
        raise SystemExit(f"The files do not belong together: {len(pictures)} designs and {len(curves)} curves.")
    solid = np.array(pictures)
    side = round(solid.shape[1] ** 0.5)
    density = solid.mean(1)
    rows = choose(density, curves, a.count, a.seed)
    folder = pathlib.Path(a.work)
    folder.mkdir(parents=True, exist_ok=True)
    strain = np.linspace(0, a.strain, curves.shape[1])
    np.savez_compressed(
        folder / "picked.npz",
        rows=rows,
        quarter=solid[rows].reshape(-1, side, side),
        strain=strain,
        stress=curves[rows],
        density=density[rows],
    )
    print(f"{len(rows)} of {len(solid)} designs, solid share {density[rows].min():.2f} to {density[rows].max():.2f}")


def run(a: argparse.Namespace) -> None:
    folder = pathlib.Path(a.work)
    recipe, plastic, engine = Recipe.load("replica-r1"), Material.load("house-plastic-1"), get_engine(a.engine)
    options = {k: json.loads(v) for k, v in (t.split("=") for t in a.set)}
    with np.load(folder / "picked.npz", allow_pickle=False) as f:
        rows, quarter = f["rows"], f["quarter"]
    part, parts = map(int, a.part.split("/"))
    for row, q in list(zip(rows, quarter))[part - 1 :: parts]:
        path = folder / f"row{row}.{a.engine}.json"
        if path.exists():
            continue
        r = engine.run(Design(f"row {row}", Grid(mirror_quarter(q)), np.eye(2)), recipe, plastic, **options)
        r.save(path)
        end = curve(r)[0][-1]
        print(f"row {row}: {r.outcome} {r.reason} strain {end:.3f}, {r.seconds:.0f} s", flush=True)


def report(a: argparse.Namespace) -> None:
    folder = pathlib.Path(a.work)
    with np.load(folder / "picked.npz", allow_pickle=False) as f:
        data = dict(f.items())
    rows = []
    for k, row in enumerate(data["rows"]):
        path = folder / f"row{row}.{a.engine}.json"
        if not path.exists():
            continue
        r = RawResult.load(path)
        x, y = curve(r)
        at = data["strain"]
        reached = x[-1] >= at[-1] * (1 - 1e-3)
        # a run that ends too early counts as an error of 1, like every other failure
        error = float(curve_error(resample(x, y, np.minimum(at, x[-1])), data["stress"][k])) if reached else 1.0
        rows.append(
            {
                "row": int(row),
                "solid_share": round(float(data["density"][k]), 3),
                "strain_reached": round(float(x[-1]), 4),
                "published_MPa_at_end": round(float(data["stress"][k][-1]), 3),
                "own_MPa_at_end": round(float(y[-1]), 3) if reached else "",
                "error": round(min(error, 1.0), 4),
            }
        )
    if not rows:
        raise SystemExit("There is no finished run yet.")
    with (folder / "report.csv").open("w", newline="") as f:
        table = csv.DictWriter(f, list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    errors = np.array([r["error"] for r in rows], float)
    middle, good = float(np.median(errors)), float((errors < LIMITS["error"]).mean())
    print(f"{len(rows)} of {len(data['rows'])} designs are finished.")
    print(f"Median curve error {middle:.3f} (limit {LIMITS['median']})")
    print(f"{good:.0%} of the designs lie below {LIMITS['error']} (limit {LIMITS['share']:.0%})")
    if len(rows) < len(data["rows"]) or len(rows) < 50:
        print("This is not enough for the gate, which needs 50 designs.")
    elif middle <= LIMITS["median"] and good >= LIMITS["share"]:
        print("The published curves are matched within the limits of the gate.")
    else:
        print("The published curves are NOT matched within the limits of the gate.")


def main(arguments: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Repeat published crushing curves (replica R1).")
    commands = p.add_subparsers(required=True)
    c = commands.add_parser("pick", help="choose the designs")
    c.add_argument("geometries", help="table with one quarter of a cell per line")
    c.add_argument("curves", help="table with the stresses of one cell per line")
    c.add_argument("work")
    c.add_argument("--count", type=int, default=50)
    c.add_argument("--seed", type=int, default=20261224)
    c.add_argument("--strain", type=float, default=0.2, help="strain at the last stress of each line")
    c.set_defaults(act=pick)
    c = commands.add_parser("run", help="crush the chosen designs")
    c.add_argument("work")
    c.add_argument("--engine", default="native-crush")
    c.add_argument("--part", default="1/1")
    c.add_argument("--set", nargs="*", default=[], help="changed settings, for tests only, such as speed=2e-3")
    c.set_defaults(act=run)
    c = commands.add_parser("report", help="compare the curves")
    c.add_argument("work")
    c.add_argument("--engine", default="native-crush")
    c.set_defaults(act=report)
    a = p.parse_args(arguments)
    a.act(a)


if __name__ == "__main__":
    main()
