"""Make the data set MR-Truss: random lattices of struts in space, and how they behave when they are crushed.

    python datasets/mr_truss/generate.py run --part 3/160 --each 2500            a part of the runs
    python datasets/mr_truss/generate.py run --part 3/160 --each 50 --fine       some lattices again with a finer mesh
    python datasets/mr_truss/generate.py collect lines.txt datasets/mr_truss     put the printed lines together

Each run prints one line that begins with RESULT. It holds the lattice, its stiffness and its curve. `collect` also
divides the lattices into parts for training, tuning and testing. Lattices with the same pattern of joints and struts
always go to the same part. A lattice whose test ended early, or whose energy account does not close, is left out and
named in `left_out.json`. A lattice that already has a part in `split.json` keeps it, so a new version of the data set
never moves a lattice from the test part into the training part.
"""

from __future__ import annotations

import argparse
import base64
import json
import pathlib
import time
import zlib

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.engines.beams import lattice_stiffness
from metareferee.engines.interface import get_engine
from metareferee.geometry.trusses import TRUSS_FAMILIES, truss_cell
from metareferee.guess.struts import strut_numbers
from metareferee.tracks.crushing import curve, jumps, lost_by_speed, run_slow_enough

STRAIN = np.linspace(0, 0.5, 101)
"""The curves are printed at these strains. Behind the end of a test stands not-a-number."""
KEPT = slice(0, 100)
"""The data set leaves out the last strain of 50%, because many tests end a hair before it."""
HEALTH = ("energy_account_error", "motion_energy_share", "elements", "buckling_strain", "buckling_MPa")
NUMBERS = (
    "diameter",
    "solid_share",
    "strain_reached",
    "jump_share",
    "lost_by_speed",
    "times_slower",
    "seconds",
    *HEALTH,
)
SEED = 20261227
SHARES = {"test": 0.1, "tune": 0.1}
TYPES = {"f": "<f4", "i": "<i2"}


def pack(a: np.ndarray, kind: str = "f") -> str:
    return base64.b85encode(zlib.compress(np.asarray(a, TYPES[kind]).tobytes(), 9)).decode()


def unpack(text: str, kind: str = "f") -> np.ndarray:
    return np.frombuffer(zlib.decompress(base64.b85decode(text)), TYPES[kind])


def at_strains(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    out = np.interp(STRAIN, x, y)
    out[STRAIN > x[-1] + 1e-9] = np.nan
    return out


def true_share(joints: np.ndarray, struts: np.ndarray, diameter: float, n: int = 64) -> float:
    """Share of the cell that is really solid. Struts overlap at their joints, and here such a place counts only once.

    The lattices have three mirror planes, so an eighth of the cell is enough. It is divided into n x n x n small cubes.
    A cube at the surface counts by the part of it that lies inside, estimated from the distance to the surface.
    """
    h, radius, middle = 0.5 / n, diameter / 2, (np.arange(n) + 0.5) * 0.5 / n
    nearest = np.full((n, n, n), 1e9, np.float32)
    first, vector = joints[struts[:, 0]], joints[struts[:, 1]] + struts[:, 2:] - joints[struts[:, 0]]
    copies = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij"), -1).reshape(-1, 3)
    start, way = (first[:, None] + copies).reshape(-1, 3), np.repeat(vector, len(copies), 0)
    low, high = np.minimum(start, start + way) - radius - h, np.maximum(start, start + way) + radius + h
    for k in np.flatnonzero(((high > 0) & (low < 0.5)).all(1)):
        a, b = np.maximum(np.floor(low[k] / h), 0).astype(int), np.minimum(np.ceil(high[k] / h), n).astype(int)
        w = [(middle[a[i] : b[i]] - start[k, i]).reshape([-1 if i == j else 1 for j in range(3)]) for i in range(3)]
        t = np.clip(sum(w[i] * way[k, i] for i in range(3)) / (way[k] @ way[k]), 0, 1)
        box = tuple(slice(a[i], b[i]) for i in range(3))
        nearest[box] = np.minimum(nearest[box], sum((w[i] - t * way[k, i]) ** 2 for i in range(3)))
    return float(np.clip((radius - np.sqrt(nearest)) / h + 0.5, 0, 1).mean())


def crush(family: str, number: int, material: str, fine: bool) -> dict:
    recipe, solid = Recipe.load("crush-struts-3d" if fine else "crush-struts-3d-data"), Material.load(material)
    began, design = time.perf_counter(), truss_cell(family, number)
    s = design.shape
    size, stiff = float(design.cell_mm[0, 0]), lattice_stiffness(s, design.cell_mm, *solid.small_strain)
    row = {"family": family, "number": number, "material": material, "kind": "fine" if fine else "normal",
           "recipe": f"{recipe.name} {recipe.version}", "pattern": design.origin["pattern"],
           "joints": pack(s.nodes_fraction), "struts": pack(np.column_stack([s.start, s.end, s.shift]), "i"),
           "diameter": float(2 * s.radius_mm[0] / size), "stiffness_MPa": pack(stiff[np.triu_indices(6)]),
           "numbers": pack(strut_numbers(design, solid))}  # fmt: skip
    r, slower = run_slow_enough(get_engine("strut-crush"), design, recipe, solid)
    row |= {"engine": r.engine_version, "outcome": r.outcome, "reason": r.reason,
            "seconds": round(time.perf_counter() - began, 1)}  # fmt: skip
    if len(r.history.get("strain", ())) > 2:
        x, y = curve(r)
        sides = [np.interp(x, r.history["strain"], r.history[k]) for k in ("side_strain", "side_strain_2")]
        begins, share = jumps(r, recipe.quality_limits["motion_energy_share"])
        row |= {"strain_reached": round(float(x[-1]), 5), "solid_share": round(r.health["solid_share"], 5),
                "stress_MPa": pack(at_strains(x, y)), "side_strain": pack(at_strains(x, sides[0])),
                "side_strain_2": pack(at_strains(x, sides[1])), "jumps": len(begins), "jump_share": round(share, 4),
                "lost_by_speed": round(lost_by_speed(r, recipe), 4),
                "times_slower": round(recipe.settings["speed"] / slower["speed"], 2) if slower else 1}  # fmt: skip
        row |= {k: float(f"{r.health[k]:.5g}") for k in HEALTH if np.isfinite(r.health.get(k, np.nan))}
    return row


def run(a: argparse.Namespace) -> None:
    part, parts = map(int, a.part.split("/"))
    chosen = [(family, number) for number in range(a.first, a.first + a.each) for family in TRUSS_FAMILIES]
    for family, number in chosen[part - 1 :: parts]:
        print("RESULT " + json.dumps(crush(family, number, a.material, a.fine)), flush=True)


def divide(patterns: list[str], family: list[str]) -> np.ndarray:
    """One word for each lattice: train, tune or test. All lattices with the same pattern go to the same part."""
    names, side = np.array(patterns), np.full(len(patterns), "train", dtype="<U5")
    order = np.random.default_rng(SEED).permutation(sorted(set(patterns)))
    for one in sorted(set(family)):
        mine = np.array(family) == one
        for part, share in SHARES.items():
            for name in order:
                if (side[mine] == part).sum() >= share * mine.sum():
                    break
                group = names == name
                if group[mine].any() and (side[group] == "train").all():
                    side[group] = part
    return side


def keep_parts(old: pathlib.Path, rows: list[dict], side: np.ndarray) -> np.ndarray:
    """The parts of an earlier version stay. A new lattice goes to the part of its pattern, or else to the training."""
    if not old.is_file():
        return side
    table = json.loads(old.read_text(encoding="utf-8"))
    known = {(f, n): part for part in ("train", "tune", "test") for f, all_ in table[part].items() for n in all_}
    pattern = {r["pattern"]: known[r["family"], r["number"]] for r in rows if (r["family"], r["number"]) in known}
    return np.array([known.get((r["family"], r["number"]), pattern.get(r["pattern"], "train")) for r in rows])


def flaw(r: dict, limit: float) -> str:
    """Why the curve of this lattice cannot be trusted. Empty if nothing speaks against it."""
    if r["outcome"] != "completed" or "stress_MPa" not in r:
        return r["reason"] or "The test ended early."
    wrong = r.get("energy_account_error", 0.0)
    return f"The energy account of the test is wrong by {wrong:.1%}." if wrong > limit else ""


def collect(a: argparse.Namespace) -> None:
    rows, damaged, left_out = {}, [], []
    limit = Recipe.load("crush-struts-3d-data").quality_limits["energy_account_error"]
    for line in pathlib.Path(a.lines).read_text(encoding="utf-8").splitlines():
        if not line.startswith("RESULT "):
            continue
        r = json.loads(line[7:])
        try:  # GitHub puts stars where a log seems to hold a password
            for name in ("joints", "struts", "stiffness_MPa", "numbers", "stress_MPa", "side_strain", "side_strain_2"):
                if name in r:
                    r[name] = unpack(r[name], "i" if name == "struts" else "f")
        except (ValueError, zlib.error):
            damaged.append(f"{r['family']} {r['number']}")
            continue
        rows[r["material"], r["kind"], r["family"], r["number"]] = r
    if damaged:
        print("These lines are damaged, calculate them again:", ", ".join(damaged))
    a.out.mkdir(parents=True, exist_ok=True)
    for material, kind in sorted({k[:2] for k in rows}):
        every = [rows[k] for k in sorted(k for k in rows if k[:2] == (material, kind))]
        some = [r for r in every if not flaw(r, limit)]
        if kind == "normal":
            left_out += [{**{k: r[k] for k in ("material", "family", "number")}, "reason": flaw(r, limit)}
                         for r in every if flaw(r, limit)]  # fmt: skip
        seconds = np.array([r["seconds"] for r in every])
        time_used = (
            f"{seconds.sum() / 3600:.1f} hours, typical {np.median(seconds):.0f} s, longest {seconds.max():.0f} s"
        )
        print(f"{material}, {kind}: {len(every)} lattices, {len(every) - len(some)} of them left out, {time_used}")
        joints, struts = [r["joints"].reshape(-1, 3) for r in some], [r["struts"].reshape(-1, 5) for r in some]
        numbers = {n: np.array([r.get(n, np.nan) for r in some], np.float32) for n in NUMBERS}
        numbers["true_solid_share"] = np.array(
            [true_share(j, s, r["diameter"]) for j, s, r in zip(joints, struts, some)], np.float32
        )
        np.savez_compressed(
            a.out / f"{material}{'' if kind == 'normal' else '-' + kind}.npz",
            family=np.array([r["family"] for r in some]), number=np.array([r["number"] for r in some]),
            pattern=np.array([r["pattern"] for r in some]), strain=STRAIN[KEPT],
            joints=np.concatenate(joints), first_joint=np.cumsum([0, *map(len, joints)]),
            struts=np.concatenate(struts), first_strut=np.cumsum([0, *map(len, struts)]),
            stiffness_MPa=np.array([r["stiffness_MPa"] for r in some]), numbers=np.array([r["numbers"] for r in some]),
            stress_MPa=np.array([r["stress_MPa"][KEPT] for r in some]),
            side_strain=np.array([np.stack([r[n][KEPT] for n in ("side_strain", "side_strain_2")]) for r in some]),
            jumps=np.array([r["jumps"] for r in some]), **numbers,
        )  # fmt: skip
        if kind == "normal":
            family = [r["family"] for r in some]
            side = keep_parts(a.out / "split.json", some, divide([r["pattern"] for r in some], family))
            table = {part: {n: [r["number"] for r, s in zip(some, side) if s == part and r["family"] == n]
                            for n in TRUSS_FAMILIES} for part in ("train", "tune", "test")}  # fmt: skip
            (a.out / "split.json").write_text(json.dumps({"seed": SEED, **table}), encoding="utf-8")
            print({p: {n: len(v) for n, v in t.items()} for p, t in table.items()},
                  f"{len(set(r['pattern'] for r in some))} patterns")  # fmt: skip
    (a.out / "left_out.json").write_text(json.dumps(left_out, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    c = sub.add_parser("run")
    c.add_argument("--part", default="1/1")
    c.add_argument("--each", type=int, default=1000, help="lattices of each family")
    c.add_argument("--first", type=int, default=0, help="number of the first lattice")
    c.add_argument("--material", default="house-plastic-1")
    c.add_argument("--fine", action="store_true", help="with the finer mesh of the official recipe")
    c.set_defaults(act=run)
    c = sub.add_parser("collect")
    c.add_argument("lines", type=pathlib.Path)
    c.add_argument("out", type=pathlib.Path)
    c.set_defaults(act=collect)
    a = p.parse_args()
    a.act(a)


if __name__ == "__main__":
    main()
