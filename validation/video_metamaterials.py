"""Replica R1: does the crushing engine repeat the published curves of the VideoMetamaterials study?

J.-H. Bastek and D. M. Kochmann published about 53,000 plastic pixel cells with their stress-strain curves (Inverse
design of nonlinear mechanical metamaterials via video denoising diffusion models, Nature Machine Intelligence 2023,
https://doi.org/10.1038/s42256-023-00762-x). The data are in the archive of ETH Zurich (9.9 GB, CC BY 4.0,
https://doi.org/10.3929/ethz-b-000629716). The program published_archive.py takes out the parts that are needed: the
folder "topo" with one small picture per cell, and the table with the stresses. Then run three commands:

    python validation/video_metamaterials.py pick topo stress_strain_data.csv work      choose 50 designs
    python validation/video_metamaterials.py run work                                   crush them
    python validation/video_metamaterials.py report work                                compare the curves

The choice follows a fixed rule and never looks at a result of ours. The second command can be stopped at any time. It
continues where it ended, and several computers can share the work with --part 1/4, --part 2/4 and so on.
"""

from __future__ import annotations

import argparse
import base64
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


def shapes(path: pathlib.Path) -> np.ndarray:
    """All cells as yes-or-no tables. The first index is the cell, the second one runs sideways, the third one upwards.

    path: a folder with one picture per cell, named by its number (0.gif, 1.gif and so on), or a table with one quarter
    of a cell per line, as the published scripts write it.
    """
    if path.is_file():
        with path.open(encoding="utf-8") as f:
            quarters = [np.array(line.split(","), float) > 0.5 for line in f]
        side = round(quarters[0].size ** 0.5)
        return np.array([mirror_quarter(q.reshape(side, side)) for q in quarters])
    from PIL import Image

    files = sorted(path.glob("*.gif"), key=lambda f: int(f.stem))
    if not files or [int(f.stem) for f in files] != list(range(len(files))):
        raise SystemExit(f"The pictures in {path} are not numbered from 0 without a gap.")
    out = []
    for f in files:  # each file holds one picture per time step, and the first one shows the cell before the test
        with Image.open(f) as picture:
            out.append(np.asarray(picture.convert("L")) > 127)
    return np.array(out)[:, ::-1].swapaxes(1, 2)  # the first row of a picture is its top


def pick(a: argparse.Namespace) -> None:
    solid = shapes(pathlib.Path(a.shapes))
    curves = np.atleast_2d(np.genfromtxt(a.curves, delimiter=","))
    curves = curves[~np.isnan(curves).all(1)]  # without a line of names, if there is one
    if len(solid) != len(curves):
        raise SystemExit(f"The files do not belong together: {len(solid)} designs and {len(curves)} curves.")
    even = np.mean([(s == s[::-1]).all() and (s == s[:, ::-1]).all() for s in solid[:2000]])
    print(f"{len(solid)} cells of {solid.shape[1]} x {solid.shape[2]} pixels and {curves.shape[1]} stresses each")
    print(f"{even:.1%} of the first cells look the same in a mirror, as the published method demands")
    print(f"first stresses: {curves[:, 0].min():.4g} to {curves[:, 0].max():.4g} MPa, all: {np.nanmax(curves):.4g} MPa")
    density, complete = solid.mean((1, 2)), np.nonzero(np.isfinite(curves).all(1))[0]
    print(f"{len(curves) - len(complete)} curves have gaps and cannot be chosen")
    rows = complete[choose(density[complete], curves[complete], a.count, a.seed)]
    folder = pathlib.Path(a.work)
    folder.mkdir(parents=True, exist_ok=True)
    strain = np.linspace(0, a.strain, curves.shape[1])
    np.savez_compressed(
        folder / "picked.npz", rows=rows, solid=solid[rows], strain=strain, stress=curves[rows], density=density[rows]
    )
    print(f"{len(rows)} of {len(solid)} designs, solid share {density[rows].min():.2f} to {density[rows].max():.2f}")
    print("chosen rows, in the order of --part:", *rows)


def run(a: argparse.Namespace) -> None:
    folder = pathlib.Path(a.work)
    recipe, plastic, engine = Recipe.load("replica-r1"), Material.load("house-plastic-1"), get_engine(a.engine)
    options = {k: json.loads(v) for k, v in (t.split("=") for t in a.set)}
    with np.load(folder / "picked.npz", allow_pickle=False) as f:
        rows, cells = f["rows"], f["solid"]
    part, parts = map(int, a.part.split("/"))
    for row, solid in list(zip(rows, cells))[part - 1 :: parts]:
        path = folder / f"row{row}.{a.engine}.json"
        if path.exists():
            continue
        design = Design(f"row {row}", Grid(solid), np.eye(2))
        r = engine.run(design, recipe, plastic, **options)
        if r.outcome == "failed" and "separate parts" in r.reason:  # a neck is narrower than an element
            r = engine.run(design, recipe, plastic, **{"element_share": recipe.settings["element_share"] / 2} | options)
        r.save(path)
        end = curve(r)[0][-1]
        print(f"row {row}: {r.outcome} {r.reason} strain {end:.3f}, {r.seconds:.0f} s", flush=True)


def report(a: argparse.Namespace) -> None:
    folder = pathlib.Path(a.work)
    with np.load(folder / "picked.npz", allow_pickle=False) as f:
        data = dict(f.items())
    rows, at = [], data["strain"]
    for k, row in enumerate(data["rows"]):
        path = folder / f"row{row}.{a.engine}.json"
        if not path.exists():
            continue
        r = RawResult.load(path)
        x, y = curve(r)
        if len(x) < 2:  # no curve at all
            x, y = np.array([0.0, 1e-9]), np.zeros(2)
        reached = x[-1] >= at[-1] * (1 - 1e-3)
        # a run that ends too early counts as an error of 1, like every other failure
        error = float(curve_error(resample(x, y, np.minimum(at, x[-1])), data["stress"][k])) if reached else 1.0
        now = r.history.get("stress_now_MPa", np.zeros(0))  # without the time weighting of the original solver
        now = resample(r.history["strain"], now, at) if reached and len(now) else resample(x, y, at.clip(max=x[-1]))
        plain = min(float(curve_error(now, data["stress"][k])), 1.0) if reached else 1.0
        rows.append(
            {
                "row": int(row),
                "solid_share": round(float(data["density"][k]), 3),
                "strain_reached": round(float(x[-1]), 4),
                "published_MPa_at_end": round(float(data["stress"][k][-1]), 3),
                "own_MPa_at_end": round(float(y[-1]), 3) if reached else "",
                "error": round(min(error, 1.0), 4),
                "error_without_time_weighting": round(plain, 4),
            }
        )
        if a.curves:
            own = [round(float(v), 4) for v in resample(x, y, at[at <= x[-1] * (1 + 1e-3)].clip(max=x[-1]))]
            both = {"published_MPa": [round(float(v), 4) for v in data["stress"][k]], "own_MPa": own}
            health = {n: float(f"{v:.3g}") for n, v in r.health.items() if isinstance(v, (int, float))}
            picture = base64.b64encode(np.packbits(data["solid"][k])).decode()  # so that a run can be looked into later
            print("RESULT " + json.dumps({**rows[-1], "engine": a.engine, "outcome": f"{r.outcome} {r.reason}", **both,
                                          "health": health, "picture": picture}))  # fmt: skip
    if not rows:
        raise SystemExit("There is no finished run yet.")
    if a.curves:
        print("RESULT " + json.dumps({"strain": [round(float(v), 5) for v in at]}))
    with (folder / "report.csv").open("w", newline="") as f:
        table = csv.DictWriter(f, list(rows[0]))
        table.writeheader()
        table.writerows(rows)
    errors = np.array([r["error"] for r in rows], float)
    middle, good = float(np.median(errors)), float((errors < LIMITS["error"]).mean())
    print(f"{len(rows)} of {len(data['rows'])} designs are finished.")
    print(f"Median curve error {middle:.3f} (limit {LIMITS['median']})")
    now = float(np.median([r["error_without_time_weighting"] for r in rows]))
    print(f"Without the time weighting of the original solver, the median error is {now:.3f}.")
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
    c.add_argument("shapes", help="folder with one picture per cell, or table with one quarter of a cell per line")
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
    c.add_argument("--curves", action="store_true", help="print both curves of each design in one line")
    c.set_defaults(act=report)
    a = p.parse_args(arguments)
    a.act(a)


if __name__ == "__main__":
    main()
