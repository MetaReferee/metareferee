"""Calculate the crushing tests of lattices in space that visitors of the website can turn and squeeze.

    python website/make_space.py run gyroid-10 gyroid.npz                 one official test, from minutes to an hour
    python website/make_space.py join lines.txt gyroid.npz               the same from GitHub's computers
    python website/make_space.py pack gyroid.npz octet.npz website/space.bin

Every film is one run of the official recipe: a block of 2 x 2 x 2 cells of hard plastic. Thin walls use the coarser one of
the two official meshes, because the finer one would make the page slow.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import pathlib
from typing import Any

import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Struts
from metareferee.engines.native.lattice import StrutCrushing
from metareferee.engines.native.struts import StrutCrush
from metareferee.engines.native.walls import ShellCrushing
from metareferee.geometry.library import textbook
from metareferee.tracks.crushing import curve, run_slow_enough

FRAMES = 26
STRONGEST = 0.3
"""Plastic strain that gets the strongest colour."""
WIDEST = 1.5
"""Largest movement of a node besides the even squeezing, as a share of the block."""


def run(a: argparse.Namespace) -> None:
    name, density = a.lattice.rsplit("-", 1)
    design, solid = textbook(name, density=int(density) / 100, cell_mm=10.0), Material.load("house-plastic-1")
    struts = isinstance(design.shape, Struts)
    engine: Any = StrutCrushing() if struts else ShellCrushing()
    recipe = Recipe.load("crush-struts-3d" if struts else "crush-shells-3d")
    if a.quick:  # only to try the page
        recipe.settings.update(cells=[1, 1, 1], speed=1.5e-2, triangles_along_cell=[10, 12])
    wanted, shapes = np.linspace(0, recipe.settings["strain"], FRAMES), []

    def look(crush: StrutCrush, strain: float) -> None:
        """The engine calls this after every few steps. If the test begins again more slowly, so does the film."""
        if shapes and strain < shapes[-1][0] - 0.01:
            shapes.clear()
        if len(shapes) < FRAMES and (not shapes or strain >= wanted[len(shapes)] - 1e-3):
            shapes.append((strain, crush._shape()))

    StrutCrush._look = look  # type: ignore[method-assign]
    size = {} if struts or a.quick else {"coarseness": recipe.settings["triangle_over_thickness"][0]}
    r, slower = run_slow_enough(engine, design, recipe, solid, **size)
    x, y = curve(r)
    first = shapes[0][1]
    kept = {"nodes_at_start": first["nodes_at_start_mm"], "size_at_start": first["size_at_start_mm"]}
    if struts:
        kept |= {"parts": first["elements"], "shift": first["element_shift"], "radius": first["radius_mm"]}
    else:
        kept |= {"parts": first["triangles"], "shift": first["triangle_shift"]}
    np.savez_compressed(
        a.out, **kept, nodes=np.array([s["nodes_mm"] for _, s in shapes], np.float32),
        size=np.array([s["size_mm"] for _, s in shapes]), strains=np.array([e for e, _ in shapes]),
        bent=np.array([s["plastic_strain"] for _, s in shapes], np.float32), strain=np.linspace(0, x[-1], 101),
        stress=np.interp(np.linspace(0, x[-1], 101), x, y),
        about=json.dumps({"lattice": name, "density": int(density) / 100, "recipe": f"{recipe.name} {recipe.version}",
                          "outcome": r.outcome, "slower": bool(slower), "solid_share": r.health["solid_share"]}),
    )  # fmt: skip
    print(a.lattice, r.outcome, len(shapes), "frames,", round(r.seconds), "s,", {k: v.shape for k, v in kept.items()})


def film(path: pathlib.Path) -> tuple[dict[str, Any], bytes]:
    """The head and the numbers of one film. Every part is moved to the copy of the block in which its middle lies."""
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    parts, shift, x0, size0 = d["parts"], d["shift"].astype(int), d["nodes_at_start"], d["size_at_start"]
    struts = parts.shape[1] == 2
    if struts:
        shift = np.stack([np.zeros_like(shift), shift], 1)  # the first end lies at home
    middle = (x0[parts] + shift * size0).mean(1) / size0
    shift = shift - np.floor(middle).astype(int)[:, None]
    corner = np.column_stack([parts.ravel(), shift.reshape(-1, 3)])
    if struts:  # both ends of every element
        points, number = corner, np.zeros(0, int)
        bent = np.repeat(d["bent"], 2, axis=1)
    else:  # triangles share their corners, and the colour of a corner is the mean of its triangles
        points, number = np.unique(corner, axis=0, return_inverse=True)
        number = number.ravel()
        count = np.bincount(parts.ravel(), minlength=len(x0))
        mean = np.array([np.bincount(parts.ravel(), np.repeat(b, 3), len(x0)) for b in d["bent"]]) / count
        bent = mean[:, points[:, 0]]
    if len(points) > 65535:
        raise SystemExit("This film has too many points for the page.")
    moved = d["nodes"] / d["size"][:, None] - x0 / size0  # what is left besides the even squeezing
    if np.abs(moved).max() > WIDEST:
        raise SystemExit("A node moves too far.")
    steps = np.diff(np.round(moved * 32767 / WIDEST), axis=0, prepend=0)  # small numbers can be packed well
    colour = np.round(np.clip(bent / STRONGEST, 0, 1) * 255).astype(np.uint8)
    start = np.round(x0 / size0 * 65535 / 2 + 65535 / 4)  # from -0.5 to 1.5 of the block
    if start.min() < 0 or start.max() > 65535:
        raise SystemExit("A node lies far outside of the block.")
    about = json.loads(str(d["about"]))
    head = about | {
        "kind": "struts" if struts else "walls", "nodes": len(x0), "points": len(points), "corners": len(number),
        "frames": len(moved), "strains": np.round(d["strains"], 5).tolist(), "size": np.round(d["size"], 5).tolist(),
        "end": round(float(d["strain"][-1]), 5), "stress": [float(f"{v:.4g}") for v in d["stress"]],
    }  # fmt: skip
    if struts:
        head["radius"] = round(float(d["radius"][0]), 5)
    numbers = [
        start.T.astype("<u2"), steps.transpose(0, 2, 1).astype("<i2"), points[:, 0].astype("<u2"), number.astype("<u2"),
        points[:, 1:].astype(np.int8), colour,
    ]  # fmt: skip
    return head, b"".join(n.tobytes() for n in numbers)


def pack(a: argparse.Namespace) -> None:
    films = [film(p) for p in a.films]
    text = json.dumps({"widest": WIDEST, "films": [head for head, _ in films]}, separators=(",", ":")).encode()
    text += b" " * (-(len(text) + 4) % 4)
    raw = len(text).to_bytes(4, "little") + text
    for _, numbers in films:
        raw += numbers + b"\0" * (-len(numbers) % 4)  # every film begins at an even place
    a.out.write_bytes(gzip.compress(raw, 9, mtime=0))
    print(f"{len(films)} films, {a.out.stat().st_size / 1e6:.1f} MB")


def join(a: argparse.Namespace) -> None:
    """The lines that the workflow website-films.yml prints."""
    lines = sorted(line.split()[1:3] for line in a.lines.read_text().splitlines() if line.startswith("FILM "))
    if [int(k) for k, _ in lines] != list(range(1, len(lines) + 1)):
        raise SystemExit("Some lines of the film are missing.")
    a.out.write_bytes(base64.b64decode("".join(text for _, text in lines), validate=True))
    with np.load(a.out, allow_pickle=False) as f:
        print(json.loads(str(f["about"])), f["nodes"].shape)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    c = sub.add_parser("run")
    c.add_argument("lattice", help="for example gyroid-10: a gyroid with 10%% solid")
    c.add_argument("out", type=pathlib.Path)
    c.add_argument("--quick", action="store_true", help="a single cell and a fast test, only to try the page")
    c.set_defaults(act=run)
    c = sub.add_parser("pack")
    c.add_argument("films", type=pathlib.Path, nargs="+")
    c.add_argument("out", type=pathlib.Path)
    c.set_defaults(act=pack)
    c = sub.add_parser("join")
    c.add_argument("lines", type=pathlib.Path)
    c.add_argument("out", type=pathlib.Path)
    c.set_defaults(act=join)
    a = p.parse_args()
    a.act(a)


if __name__ == "__main__":
    main()
