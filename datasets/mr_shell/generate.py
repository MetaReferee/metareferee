"""Make the data set MR-Shell: random smooth walls in space, and how they behave when they are crushed.

    python datasets/mr_shell/generate.py show --each 3                           some random walls, without any test
    python datasets/mr_shell/generate.py run --part 3/160 --each 700             a part of the runs
    python datasets/mr_shell/generate.py run --part 3/160 --each 30 --kind fine  some walls again with the finer mesh
    python datasets/mr_shell/generate.py run --part 3/160 --each 30 --kind cell  some walls again as a single cell
    python datasets/mr_shell/generate.py collect lines.txt datasets/mr_shell     put the printed lines together

A wall is the place where a sum of waves is zero, such as cos(x) + cos(y) + cos(z) = 0. There are three families:

- cubic: the waves are the same along x, y and z, and the wall has the mirror planes of a cube.
- twisted: the same, but without mirror planes. The gyroid and the diamond surface belong here.
- uneven: every direction has waves of its own.

Each run prints one line that begins with RESULT. It holds the equation, the thickness, the stiffness and the curve.
Like the official test, it crushes a block of 2 x 2 x 2 cells, but only with the coarser one of its two meshes.
"""

from __future__ import annotations

import argparse
import base64
import json
import pathlib
import time
import zlib

import numpy as np

from metareferee.checks import check_design
from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Surface
from metareferee.engines.interface import get_engine
from metareferee.engines.native.shells import ShellCrush, ShellSettings
from metareferee.engines.native.walls import wall_mesh
from metareferee.errors import RefereeError
from metareferee.geometry.equations import Equation
from metareferee.readers.surfaces import surface_design
from metareferee.tracks import run_track
from metareferee.tracks.crushing import curve, jumps, lost_by_speed, run_slow_enough

FAMILIES = ("cubic", "twisted", "uneven")
MIRRORED = (
    "cos(x) + cos(y) + cos(z)",
    "cos(x)*cos(y) + cos(y)*cos(z) + cos(z)*cos(x)",
    "cos(x)*cos(y)*cos(z)",
    "cos(2*x) + cos(2*y) + cos(2*z)",
    "cos(2*x)*(cos(y) + cos(z)) + cos(2*y)*(cos(z) + cos(x)) + cos(2*z)*(cos(x) + cos(y))",
)
TWISTED = (
    "sin(x)*cos(y) + sin(y)*cos(z) + sin(z)*cos(x)",
    "sin(x)*sin(y)*sin(z) + sin(x)*cos(y)*cos(z) + cos(x)*sin(y)*cos(z) + cos(x)*cos(y)*sin(z)",
    "sin(2*x)*cos(y)*sin(z) + sin(2*y)*cos(z)*sin(x) + sin(2*z)*cos(x)*sin(y)",
)
STRAIN = np.linspace(0, 0.5, 101)
"""The curves are printed at these strains. Behind the end of a test stands not-a-number."""
KEPT = slice(0, 100)
"""The data set leaves out the last strain of 50%, because many tests end a hair before it."""
HEALTH = ("energy_account_error", "motion_energy_share", "triangles", "thickness_over_radius")
NUMBERS = ("wall", "solid_share", "strain_reached", "jump_share", "lost_by_speed", "times_slower", "seconds", *HEALTH)
SEED, SHARES = 20270101, {"test": 0.1, "tune": 0.1}
SOLID, THICKEST, THINNEST, CELL_MM = (0.05, 0.15), 0.57, 0.04, 10.0
"""Share of solid of a new wall, its largest thickness as a share of its smallest radius, and its smallest share of
solid, if it has to become thinner because of a sharp bend."""


def _values(equation: str, n: int = 24) -> np.ndarray:
    """The sum of waves at n x n x n even places of the cell. One cell is one full turn of x, y and z."""
    x, y, z = np.meshgrid(*[2 * np.pi * (np.arange(n) + 0.5) / n] * 3, indexing="ij")
    return np.asarray(Equation.parse(equation).value(x, y, z), float).ravel()


def equation(family: str, rng: np.random.Generator) -> str:
    """A random sum of waves, each with a similar weight. The wall divides the space between 30:70 and 70:30."""
    if family == "uneven":
        waves: list[str] = []
        while len(waves) < 3 or (len(waves) < 5 and rng.random() < 0.6):
            a, b = sorted(rng.choice(list("xyz"), 2, replace=False))
            one, two = (f"{rng.choice(['sin', 'cos'])}({'2*' if rng.random() < 0.25 else ''}{v})" for v in (a, b))
            new = str(rng.choice([one, two])) if rng.random() < 0.35 else f"{one}*{two}"
            if new not in waves:
                waves.append(new)
    elif family == "cubic":
        waves = list(rng.choice(MIRRORED, rng.integers(2, 4), replace=False))
    else:
        others = [*MIRRORED, *TWISTED]
        first = TWISTED[rng.integers(len(TWISTED))]
        others.remove(first)
        waves = [first, *rng.choice(others, rng.integers(1, 3), replace=False)]
    weight = rng.uniform(0.3, 1.0, len(waves)) * rng.choice([-1, 1], len(waves))
    if family == "twisted":  # the twisted wave leads
        weight[0], weight[1:] = 1.0, 0.8 * weight[1:]
    parts = [f"{w / _values(f).std():+.2f}*({f})" for w, f in zip(weight, waves)]
    text = " ".join(parts).lstrip("+")
    level = -float(np.quantile(_values(text), rng.uniform(0.3, 0.7)))
    return f"{text} {level:+.2f}"


def random_wall(family: str, number: int, recipe: Recipe, solid: Material) -> Design:
    """The wall with this number. Sums of waves whose wall falls apart or is bent too sharply are drawn again."""
    rng = np.random.default_rng([SEED, FAMILIES.index(family), number])
    for _ in range(500):
        text, share = equation(family, rng), float(rng.uniform(*SOLID))
        try:
            for _ in range(2):  # a wall that is too thick for its bends gets thinner once
                design = surface_design(text, cell_mm=CELL_MM, density=share, name=f"{family} {number}")
                if not check_design(design).ok:
                    break
                mesh = wall_mesh(design, recipe.settings["triangle_over_thickness"][-1], recipe.settings)
                assert isinstance(design.shape, Surface)
                bent = ShellCrush(mesh, design.shape.wall_mm, solid, ShellSettings()).parts["curved"]
                sharp = design.shape.wall_mm * float(np.abs(np.linalg.eigvalsh(bent[:, [[0, 2], [2, 1]]])).max())
                if sharp <= THICKEST:
                    return design
                share *= 0.95 * THICKEST / sharp
                if share < THINNEST:
                    break
        except (RefereeError, np.linalg.LinAlgError):
            continue
    raise RuntimeError(f"No wall was found for {family} {number}.")


def pack(a: np.ndarray) -> str:
    return base64.b85encode(zlib.compress(np.asarray(a, "<f4").tobytes(), 9)).decode()


def unpack(text: str) -> np.ndarray:
    return np.frombuffer(zlib.decompress(base64.b85decode(text)), "<f4")


def at_strains(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    out = np.interp(STRAIN, x, y)
    out[STRAIN > x[-1] + 1e-9] = np.nan
    return out


def crush(family: str, number: int, material: str, kind: str) -> dict:
    data, solid = Recipe.load("crush-shells-3d-data"), Material.load(material)
    began, design = time.perf_counter(), random_wall(family, number, data, solid)
    recipe = Recipe.load("crush-shells-3d") if kind == "fine" else data
    assert isinstance(design.shape, Surface)
    row = {"family": family, "number": number, "material": material, "kind": kind,
           "recipe": f"{recipe.name} {recipe.version}", "equation": design.shape.equation,
           "wall": round(design.shape.wall_mm / CELL_MM, 6)}  # fmt: skip
    if kind == "normal":  # as a share of the stiffness of the solid
        card, _ = run_track("L", design)
        stiff = np.asarray(card.results["stiffness_MPa"], float)
        row |= {"stiffness": pack(stiff[np.triu_indices(6)]), "stiffness_doubt": card.uncertainty["numerical"]}
    cells = [1, 1, 1] if kind == "cell" else recipe.settings["cells"]
    r, slower = run_slow_enough(get_engine("shell-crush"), design, recipe, solid, cells=cells)
    row |= {"engine": r.engine_version, "outcome": r.outcome, "reason": r.reason,
            "seconds": round(time.perf_counter() - began, 1)}  # fmt: skip
    if len(r.history.get("strain", ())) > 2:
        x, y = curve(r)
        begins, share = jumps(r, recipe.quality_limits["motion_energy_share"])
        row |= {"strain_reached": round(float(x[-1]), 5), "solid_share": round(r.health["solid_share"], 5),
                "stress_MPa": pack(at_strains(x, y)), "jumps": len(begins), "jump_share": round(share, 4),
                "lost_by_speed": round(lost_by_speed(r, recipe), 4),
                "times_slower": round(recipe.settings["speed"] / slower["speed"], 2) if slower else 1}  # fmt: skip
        for name in ("side_strain", "side_strain_2"):
            if name in r.history:
                row[name] = pack(at_strains(x, np.interp(x, r.history["strain"], r.history[name])))
        row |= {k: float(f"{r.health[k]:.5g}") for k in HEALTH if np.isfinite(r.health.get(k, np.nan))}
    return row


def run(a: argparse.Namespace) -> None:
    part, parts = map(int, a.part.split("/"))
    chosen = [(family, number) for number in range(a.first, a.first + a.each) for family in FAMILIES]
    for family, number in chosen[part - 1 :: parts]:
        print("RESULT " + json.dumps(crush(family, number, a.material, a.kind)), flush=True)


def show(a: argparse.Namespace) -> None:
    recipe, solid = Recipe.load("crush-shells-3d-data"), Material.load("house-plastic-1")
    for family in FAMILIES:
        for number in range(a.first, a.first + a.each):
            began, d = time.perf_counter(), random_wall(family, number, recipe, solid)
            assert isinstance(d.shape, Surface)
            took = time.perf_counter() - began
            print(
                f"{family} {number}: wall {d.shape.wall_mm / CELL_MM:.4f} of a cell, {took:.1f} s: {d.shape.equation}"
            )


def flaw(r: dict, limit: float) -> str:
    """Why the curve of this wall cannot be trusted. Empty if nothing speaks against it."""
    if r["outcome"] != "completed" or "stress_MPa" not in r:
        return r["reason"] or "The test ended early."
    wrong = r.get("energy_account_error", 0.0)
    return f"The energy account of the test is wrong by {wrong:.1%}." if wrong > limit else ""


def collect(a: argparse.Namespace) -> None:
    rows, left_out = {}, []
    limit = Recipe.load("crush-shells-3d-data").quality_limits["energy_account_error"]
    for line in pathlib.Path(a.lines).read_text(encoding="utf-8").splitlines():
        if not line.startswith("RESULT "):
            continue
        r = json.loads(line[7:])
        try:  # GitHub puts stars where a log seems to hold a password
            for name in ("stiffness", "stress_MPa", "side_strain", "side_strain_2"):
                if name in r:
                    r[name] = unpack(r[name])
        except (ValueError, zlib.error):
            print("This line is damaged, calculate it again:", r["family"], r["number"])
            continue
        rows[r["material"], r["kind"], r["family"], r["number"]] = r
    a.out.mkdir(parents=True, exist_ok=True)
    for material, kind in sorted({k[:2] for k in rows}):
        every = [rows[k] for k in sorted(k for k in rows if k[:2] == (material, kind))]
        some = [r for r in every if not flaw(r, limit)]
        if kind != "normal":  # a sharp bend at the limit could make another computer draw another wall
            usual = {k[2:]: (r["equation"], r["wall"]) for k, r in rows.items() if k[:2] == (material, "normal")}
            some = [r for r in some if usual.get((r["family"], r["number"])) == (r["equation"], r["wall"])]
        if kind == "normal":
            left_out += [{**{k: r[k] for k in ("material", "family", "number")}, "reason": flaw(r, limit)}
                         for r in every if flaw(r, limit)]  # fmt: skip
        seconds = np.array([r["seconds"] for r in every])
        print(f"{material}, {kind}: {len(every)} walls, {len(every) - len(some)} of them left out", end=", ")
        print(f"{seconds.sum() / 3600:.0f} hours, middle {np.median(seconds) / 60:.0f} minutes", end=", ")
        print(f"longest {seconds.max() / 60:.0f} minutes")
        nothing = np.full(len(STRAIN), np.nan, np.float32)
        table = {n: np.array([r.get(n, np.nan) for r in some], np.float32) for n in NUMBERS}
        if kind == "normal":
            table["stiffness"] = np.array([r["stiffness"] for r in some])
        np.savez_compressed(
            a.out / f"{material}{'' if kind == 'normal' else '-' + kind}.npz",
            family=np.array([r["family"] for r in some]), number=np.array([r["number"] for r in some]),
            equation=np.array([r["equation"] for r in some]), strain=STRAIN[KEPT],
            stress_MPa=np.array([r["stress_MPa"][KEPT] for r in some]),
            side_strain=np.array([[r.get(n, nothing)[KEPT] for n in ("side_strain", "side_strain_2")] for r in some]),
            jumps=np.array([r["jumps"] for r in some]), **table,
        )  # fmt: skip
        if kind == "normal":
            parts = divide([(r["family"], r["number"]) for r in some], a.out / "split.json")
            print({p: {n: len(v) for n, v in t.items()} for p, t in parts.items()})
    (a.out / "left_out.json").write_text(json.dumps(left_out, indent=1) + "\n", encoding="utf-8")


def divide(walls: list[tuple[str, int]], out: pathlib.Path) -> dict[str, dict[str, list[int]]]:
    """Training, tuning and testing. A wall that already has a part keeps it in a later version."""
    parts: dict[str, dict[str, list[int]]] = {p: {f: [] for f in FAMILIES} for p in ("train", "tune", "test")}
    old = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
    for family, number in walls:
        known = [p for p in parts if number in old.get(p, {}).get(family, ())]
        chance = np.random.default_rng([SEED, 7, FAMILIES.index(family), number]).random()
        new = "test" if chance < SHARES["test"] else "tune" if chance < SHARES["test"] + SHARES["tune"] else "train"
        parts[known[0] if known else new][family].append(number)
    out.write_text(json.dumps({"seed": SEED, **parts}), encoding="utf-8")
    return parts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    for name, act, each in (("run", run, 700), ("show", show, 3)):
        c = sub.add_parser(name)
        c.add_argument("--part", default="1/1")
        c.add_argument("--each", type=int, default=each, help="walls of each family")
        c.add_argument("--first", type=int, default=0, help="number of the first wall")
        c.add_argument("--material", default="house-plastic-1")
        c.add_argument("--kind", choices=("normal", "fine", "cell"), default="normal")
        c.set_defaults(act=act)
    c = sub.add_parser("collect")
    c.add_argument("lines", type=pathlib.Path)
    c.add_argument("out", type=pathlib.Path)
    c.set_defaults(act=collect)
    a = p.parse_args()
    a.act(a)


if __name__ == "__main__":
    main()
