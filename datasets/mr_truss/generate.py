"""Make the data set MR-Truss: random lattices of struts in space, and how they behave when they are crushed.

    python datasets/mr_truss/generate.py run --part 3/80 --each 1000             a part of the runs
    python datasets/mr_truss/generate.py run --part 3/80 --each 50 --fine        some lattices again with a finer mesh
    python datasets/mr_truss/generate.py collect lines.txt datasets/mr_truss     put the printed lines together

Each run prints one line that begins with RESULT. It holds the lattice, its stiffness and its curve. `collect` also
divides the lattices into parts for training, tuning and testing. Lattices with the same pattern of joints and struts
always go to the same part.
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
"""The curves are stored at these strains. Behind the end of a test stands not-a-number."""
HEALTH = ("energy_account_error", "motion_energy_share", "elements", "buckling_strain", "buckling_MPa", "overlap_share")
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


def collect(a: argparse.Namespace) -> None:
    rows, damaged = {}, []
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
        some = [r for r in every if "stress_MPa" in r]
        seconds = np.array([r["seconds"] for r in every])
        time_used = (
            f"{seconds.sum() / 3600:.1f} hours, typical {np.median(seconds):.0f} s, longest {seconds.max():.0f} s"
        )
        print(f"{material}, {kind}: {len(every)} lattices, {len(every) - len(some)} without a curve, {time_used}")
        for r in every:
            if r["outcome"] != "completed":
                print(f"  {r['family']} {r['number']}: {r['outcome']} {r['reason']}")
        joints, struts = [r["joints"].reshape(-1, 3) for r in some], [r["struts"].reshape(-1, 5) for r in some]
        numbers = {n: np.array([r.get(n, np.nan) for r in some], np.float32) for n in NUMBERS}
        np.savez_compressed(
            a.out / f"{material}{'' if kind == 'normal' else '-' + kind}.npz",
            family=np.array([r["family"] for r in some]), number=np.array([r["number"] for r in some]),
            pattern=np.array([r["pattern"] for r in some]), strain=STRAIN,
            joints=np.concatenate(joints), first_joint=np.cumsum([0, *map(len, joints)]),
            struts=np.concatenate(struts), first_strut=np.cumsum([0, *map(len, struts)]),
            stiffness_MPa=np.array([r["stiffness_MPa"] for r in some]), numbers=np.array([r["numbers"] for r in some]),
            stress_MPa=np.array([r["stress_MPa"] for r in some]),
            side_strain=np.array([np.stack([r["side_strain"], r["side_strain_2"]]) for r in some]),
            jumps=np.array([r["jumps"] for r in some]), **numbers,
        )  # fmt: skip
        if kind == "normal":
            family = [r["family"] for r in some]
            side = divide([r["pattern"] for r in some], family)
            table = {part: {n: [r["number"] for r, s in zip(some, side) if s == part and r["family"] == n]
                            for n in TRUSS_FAMILIES} for part in ("train", "tune", "test")}  # fmt: skip
            (a.out / "split.json").write_text(json.dumps({"seed": SEED, **table}), encoding="utf-8")
            print({p: {n: len(v) for n, v in t.items()} for p, t in table.items()},
                  f"{len(set(r['pattern'] for r in some))} patterns")  # fmt: skip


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
