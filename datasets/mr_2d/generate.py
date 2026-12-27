"""Make the data set MR-2D: random plane cells from five families, and how they behave when they are crushed.

    python datasets/mr_2d/generate.py run --part 3/800 --each 1000        a part of the coarse runs
    python datasets/mr_2d/generate.py run --part 3/800 --each 200 --fine  a fifth of the cells again with a finer mesh
    python datasets/mr_2d/generate.py run --part 3/800 --each 1000 --rough    all cells with the test of the guesser
    python datasets/mr_2d/generate.py run --only datasets/mr_2d/again.json    only the cells of a list
    python datasets/mr_2d/generate.py run --part 3/800 --first 1000 --each 5000 --rough --whole   more cells, only rough
    python datasets/mr_2d/generate.py pictures pictures.npz               only the pictures, which takes half an hour
    python datasets/mr_2d/generate.py collect lines.txt out               put the printed lines together

Each run prints one line that begins with RESULT. The line only holds a check sum of the picture of the cell. `collect`
takes the picture with this check sum from the files of `pictures`, or draws it again.

The finished files beside this program hold the pictures that were really tested. Later runs take their pictures from
there. For about one in thirty cells of the family "symmetric", the drawing depends on the processor in one to six
pixels, see project/ERRORS.md.
"""

from __future__ import annotations

import argparse
import base64
import functools
import hashlib
import json
import pathlib
import time
import zlib

import numpy as np

from metareferee.checks.validity import carries_load
from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Grid, cube
from metareferee.engines.interface import get_engine
from metareferee.geometry.families import FAMILIES, PIXELS, family_cell
from metareferee.guess.numbers import for_network, load_numbers, shape_numbers
from metareferee.tracks.crushing import curve, jumps

POINTS = 121
"""The curves are stored at strains from 0 to 0.6 in steps of 0.005. Behind the end of a test stands not-a-number."""
STRAIN = np.linspace(0, 0.6, POINTS)
HEALTH = ("energy_account_error", "motion_energy_share", "elements", "buckling_strain", "buckling_MPa")


def pack(a: np.ndarray) -> str:
    return base64.b85encode(zlib.compress(np.asarray(a, "<f4").tobytes(), 9)).decode()


def unpack(text: str) -> np.ndarray:
    return np.frombuffer(zlib.decompress(base64.b85decode(text)), "<f4")


def damaged(row: dict) -> bool:
    """Whether a packed list of a printed line is broken. GitHub puts stars where a log seems to hold a password."""
    try:
        for name in ("stress_MPa", "side_strain", "numbers", "pixels"):
            zlib.decompress(base64.b85decode(row.get(name, "")) or zlib.compress(b""))
    except (ValueError, zlib.error):
        return True
    return False


def shorter(a: np.ndarray, bits: int = 13) -> np.ndarray:
    """The same numbers, rounded to about four digits, so that the file becomes smaller."""
    share, power = np.frexp(a.astype(float))
    return np.ldexp(np.round(share * 2**bits) / 2**bits, power).astype(np.float32)


def check_sum(packed: np.ndarray) -> str:
    return hashlib.sha256(packed.tobytes()).hexdigest()[:16]


def at_strains(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    out = np.interp(STRAIN, x, y)
    out[STRAIN > x[-1] + 1e-9] = np.nan
    return out


def energy(f, up_to: float = 0.4) -> np.ndarray:
    """Energy per volume of each cell of a file, in MJ per cubic metre. Behind the end, the last stress counts."""
    x, out = np.linspace(0, up_to, 161), []
    for y in f["stress_MPa"].astype(float):
        known = np.isfinite(y)
        out.append(np.trapezoid(np.interp(x, f["strain"][known], y[known]), x))
    return np.array(out)


def jobs(each: int, first: int = 0) -> list[tuple[str, int]]:
    """The families take turns, so that every part of the work holds all of them."""
    return [(family, number) for number in range(first, first + each) for family in FAMILIES]


RECIPES = {"coarse": "crush-cell-2d-data", "fine": "crush-cell-2d", "rough": "crush-cell-2d-rough"}


@functools.cache
def finished() -> dict[tuple[str, int], np.ndarray]:
    """The pictures of all cells of the data set, if the finished file lies here."""
    path = pathlib.Path(__file__).with_name("house-plastic-1.npz")
    if not path.exists():
        return {}
    with np.load(path, allow_pickle=False) as f:
        return {(str(n), int(k)): p for n, k, p in zip(f["family"], f["number"], f["picture"])}


def data_cell(family: str, number: int) -> Design:
    """A cell of the data set, with the picture that was tested."""
    packed = finished().get((family, number))
    if packed is None:
        return family_cell(family, number)
    solid = np.unpackbits(packed).reshape(PIXELS, PIXELS).astype(bool)
    return Design(f"{family} {number}", Grid(solid), cube(1.0, 2), load_direction=(0.0, 1.0),
                  origin={"method": "MR-2D", "version": "0.1", "licence": "CC-BY-4.0"})  # fmt: skip


def crush(family: str, number: int, material: str, kind: str, whole: bool = False) -> dict:
    recipe, fine = Recipe.load(RECIPES[kind]), kind == "fine"
    began, design = time.perf_counter(), data_cell(family, number)
    options = {"across": recipe.settings["elements_across_wall"][1]} if fine else {}
    engine, solid = get_engine("native-crush"), Material.load(material)
    r = engine.run(design, recipe, solid, **options)
    picture = check_sum(np.packbits(design.shape.solid))
    row = {"family": family, "number": number, "material": material, "kind": kind, "picture": picture,
           "recipe": f"{recipe.name} {recipe.version}", "engine": r.engine_version, "outcome": r.outcome,
           "reason": r.reason, "seconds": round(time.perf_counter() - began, 1)}  # fmt: skip
    if whole:
        drawn = design.shape.solid
        row["pixels"] = base64.b85encode(zlib.compress(np.packbits(drawn).tobytes(), 9)).decode()
        if carries_load(drawn):
            row["numbers"] = pack(for_network(shape_numbers(drawn), load_numbers(drawn, solid)))
    if len(r.history.get("strain", ())) > 2:
        x, y = curve(r)
        side = np.interp(x, r.history["strain"], r.history["side_strain"])
        begins, share = jumps(r, recipe.quality_limits["motion_energy_share"])
        row |= {"strain_reached": round(float(x[-1]), 5), "solid_share": round(r.health["solid_share"], 5),
                "stress_MPa": pack(at_strains(x, y)), "side_strain": pack(at_strains(x, side)),
                "jump_strains": [round(v, 4) for v in begins], "jump_share": round(share, 4)}  # fmt: skip
        row |= {k: float(f"{r.health[k]:.5g}") for k in HEALTH if np.isfinite(r.health.get(k, np.nan))}
    return row


def run(a: argparse.Namespace) -> None:
    part, parts = map(int, a.part.split("/"))
    chosen = jobs(a.each, a.first)
    if a.only:
        listed = {(family, number) for family, number in json.loads(pathlib.Path(a.only).read_text())["cells"]}
        chosen = [c for c in chosen if c in listed]
    for family, number in chosen[part - 1 :: parts]:
        print("RESULT " + json.dumps(crush(family, number, a.material, a.kind, a.whole)), flush=True)


def draw(a: argparse.Namespace) -> None:
    """All pictures in one file, so that they are made only once."""
    names, cells = jobs(a.each), []
    for k, (family, number) in enumerate(names, 1):
        cells.append(np.packbits(family_cell(family, number).shape.solid))
        if k % 500 == 0:
            print(f"{k} of {len(names)} pictures", flush=True)
    family, number = zip(*names)
    np.savez_compressed(a.out, picture=np.array(cells), family=np.array(family), number=np.array(number))


def known_pictures(paths: list[str]) -> dict[str, np.ndarray]:
    """All pictures in some files, by their check sums."""
    out: dict[str, np.ndarray] = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            out |= {check_sum(p): p for p in f["picture"]}
    return out


def collect(a: argparse.Namespace) -> None:
    rows = {}
    for line in pathlib.Path(a.lines).read_text().splitlines():
        if line.startswith("RESULT "):
            r = json.loads(line[7:])
            if damaged(r):
                print(f"  {r['family']} {r['number']}: this line is damaged; calculate the cell again")
                continue
            r.setdefault("kind", "fine" if r.get("fine") else "coarse")  # the first runs had no third kind
            key = r["material"], r["kind"], r["family"], r["number"]
            if key not in rows or r["engine"] >= rows[key]["engine"]:  # a cell that was calculated again
                rows[key] = r
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pictures = known_pictures(a.pictures)
    for material, kind in sorted({k[:2] for k in rows}):
        chosen = [rows[k] for k in sorted(k for k in rows if k[:2] == (material, kind))]
        save(chosen, out / f"{material}{'' if kind == 'coarse' else '-' + kind}.npz", pictures)
        failed = [r for r in chosen if "stress_MPa" not in r]
        seconds = np.array([r["seconds"] for r in chosen])
        print(
            f"{material}, {kind}: {len(chosen)} cells, {len(failed)} without a curve, "
            f"{seconds.sum() / 3600:.1f} hours, typical {np.median(seconds):.0f} s, longest {seconds.max():.0f} s"
        )
        for r in failed:
            print(f"  {r['family']} {r['number']}: {r['outcome']} {r['reason']}")


def save(rows: list[dict], path: pathlib.Path, known: dict[str, np.ndarray]) -> None:
    """Pictures, curves and other numbers of all cells that have a curve."""
    rows = [r for r in rows if "stress_MPa" in r]
    pictures = []
    for r in rows:
        packed = known.get(r["picture"])
        if "pixels" in r:
            packed = np.frombuffer(zlib.decompress(base64.b85decode(r["pixels"])), np.uint8)
        elif packed is None:
            packed = np.packbits(family_cell(r["family"], r["number"]).shape.solid)
        if check_sum(packed) != r["picture"]:
            raise SystemExit(f"The picture of {r['family']} {r['number']} is not the one that was tested.")
        pictures.append(packed)
    more = {}
    if any("numbers" in r for r in rows):  # the quick numbers for the fast guesser
        size = max(len(unpack(r["numbers"])) for r in rows if "numbers" in r)
        more["numbers"] = np.array([unpack(r["numbers"]) if "numbers" in r else np.full(size, np.nan) for r in rows])
    names = ("jump_share", "solid_share", "strain_reached", "energy_account_error", "motion_energy_share",
             "buckling_strain", "buckling_MPa", "elements", "seconds")  # fmt: skip
    np.savez_compressed(
        path,
        picture=np.array(pictures),
        strain=STRAIN,
        family=np.array([r["family"] for r in rows]),
        number=np.array([r["number"] for r in rows]),
        stress_MPa=shorter(np.array([unpack(r["stress_MPa"]) for r in rows])),
        side_strain=shorter(np.array([unpack(r["side_strain"]) for r in rows])),
        jumps=np.array([len(r["jump_strains"]) for r in rows]),
        **{name: np.array([r.get(name, np.nan) for r in rows], np.float32) for name in names},
        **more,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("run")
    c.add_argument("--part", default="1/1")
    c.add_argument("--each", type=int, default=1000, help="cells of each family")
    c.add_argument("--first", type=int, default=0, help="number of the first cell of each family")
    c.add_argument("--whole", action="store_true", help="also print the picture and the quick numbers of each cell")
    c.add_argument("--material", default="house-plastic-1")
    c.add_argument("--only", help="a file with the names of single cells, such as again.json")
    how = c.add_mutually_exclusive_group()
    how.add_argument("--fine", action="store_const", const="fine", dest="kind", help="mesh and speed of the recipe")
    how.add_argument("--rough", action="store_const", const="rough", dest="kind", help="the test of the fast guesser")
    c.set_defaults(run=run, kind="coarse")
    c = sub.add_parser("pictures")
    c.add_argument("out")
    c.add_argument("--each", type=int, default=1000, help="cells of each family")
    c.set_defaults(run=draw)
    c = sub.add_parser("collect")
    c.add_argument("lines")
    c.add_argument("out")
    c.add_argument("--pictures", nargs="*", default=[], help="files with pictures, to save time")
    c.set_defaults(run=collect)
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
