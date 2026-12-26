"""Two baselines that search with the fast guesser. They never see an answer of the referee.

    python baselines/search.py pool pool.npz --cells 4000 --part 1/8        guess the curves of many new random cells
    python baselines/search.py random POOL... --targets mr-2d-dev --out out/random-1 --tries 1
    python baselines/search.py evolve POOL... --targets mr-2d-dev --out out/evolution-1 --tries 1 --part 1/20
    python baselines/search.py join out/evolution-1 LINES                   makes a submission from printed lines

random:  the best cells of the pool, according to the guesser.
evolve:  begins with the best cells of the pool and changes their outline again and again in small random steps. A
         change stays if the guesser likes it. Then a very rough crushing test checks the best candidates.

Both show what plain search can do. A method that was trained at great cost should do better.
"""

from __future__ import annotations

import argparse
import base64
import json
import pathlib
import sys
import zlib

import numpy as np
from scipy import ndimage

from metareferee.checks.validity import carries_load
from metareferee.core.cards_in import TargetSet
from metareferee.core.design import Design, Grid
from metareferee.errors import RefereeError
from metareferee.geometry.families import FAMILIES, _noise, _usable, family_cell
from metareferee.guess import about, guess
from metareferee.metrics.curves import curve_error

sys.path.insert(0, str(pathlib.Path(__file__).parent))
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "datasets/mr_2d"))
from lookup import WIDTH, write
from split import distances, waves

FIRST = 100_000
"""Numbers of the random cells begin here. MR-2D uses the numbers below 1,000, so no cell is known from there."""
APART = 0.1
"""Two tries for the same target must differ at least this much, or the second one is wasted."""
CODE = "https://github.com/MetaReferee/metareferee/blob/main/baselines/search.py"


def cell(solid: np.ndarray, name: str, method: str) -> Design:
    origin = {"method": method, "version": "0.1", "licence": "CC0-1.0"}
    return Design(name, Grid(solid), np.eye(2) * WIDTH, load_direction=(0.0, 1.0), origin=origin)


def trained() -> int:
    """Number of crushing tests behind the fast guesser."""
    facts = about("instant")
    return int(facts["training_cells"] + facts.get("more_cells", 0) + facts["tune"]["cells"])


def expected(solid: np.ndarray, level: str = "instant") -> tuple[np.ndarray, np.ndarray]:
    g = guess(cell(solid, "candidate", "search"), level)
    return g.strain, g.stress_MPa


def make_pool(a: argparse.Namespace) -> None:
    part, parts = map(int, a.part.split("/"))
    names = list(FAMILIES)
    pictures, curves = [], []
    for k in range(FIRST + part - 1, FIRST + a.cells, parts):
        solid = family_cell(names[k % len(names)], k).shape.solid
        try:
            x, y = expected(solid)
        except RefereeError:
            continue
        pictures.append(np.packbits(solid))
        curves.append(y)
    np.savez_compressed(a.out, picture=np.array(pictures), strain=x, stress_MPa=np.array(curves))
    print(f"{len(pictures)} cells")


def read_pool(paths: list[pathlib.Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pictures, curves = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            strain = f["strain"]
            pictures.append(f["picture"])
            curves.append(f["stress_MPa"])
    bits = np.unpackbits(np.concatenate(pictures), axis=1)
    n = round(np.sqrt(bits.shape[1]))
    return bits.reshape(-1, n, n).astype(bool), strain, np.concatenate(curves)


def different(solids: list[np.ndarray], count: int) -> list[int]:
    """The first cells of a list, but no two that are nearly the same."""
    looks, out = waves(np.array(solids)), []
    for k in range(len(solids)):
        if not out or distances(looks[k : k + 1], looks[out])[0].min() > APART:
            out.append(k)
        if len(out) == count:
            break
    return out


def errors(targets: TargetSet, name: str, strain: np.ndarray, curves: np.ndarray) -> np.ndarray:
    wanted = targets.curves[name]
    return np.array([curve_error(np.interp(targets.strain, strain, y), wanted) for y in curves])


def pick(pool, targets: TargetSet, name: str, tries: int) -> list[Design]:
    solids, strain, curves = pool
    order = np.argsort(errors(targets, name, strain, curves), kind="stable")[: 5 * tries + 20]
    chosen = [solids[k] for k in order]
    return [cell(chosen[k], f"random cell for {name}", "random search") for k in different(chosen, tries)]


def changed(solid: np.ndarray, size: float, rng: np.random.Generator) -> np.ndarray | None:
    """Move the outline by a smooth random distance. size: typical movement as a share of the cell."""
    n = len(solid)
    wide = np.pad(solid, n // 2, mode="wrap")
    depth = ndimage.distance_transform_edt(wide) - ndimage.distance_transform_edt(~wide)
    depth = depth[n // 2 : -(n // 2), n // 2 : -(n // 2)] / n
    push = _noise(n, rng.uniform(4, 8), rng)
    if (solid == solid[::-1]).mean() > 0.99:  # a symmetric cell stays symmetric
        push = push + push[::-1]
    if (solid == solid[:, ::-1]).mean() > 0.99:
        push = push + push[:, ::-1]
    new = ndimage.gaussian_filter(depth + size * push / push.std() + rng.normal(0, size / 2), 0.7, mode="wrap") > 0
    return new if _usable(new) and carries_load(new) else None


def evolve(pool, targets: TargetSet, name: str, tries: int, steps: int, seed: int) -> list[Design]:
    rng, (solids, strain, curves) = np.random.default_rng([seed, *name.encode()]), pool
    first = np.argsort(errors(targets, name, strain, curves), kind="stable")[:200]
    start = [first[k] for k in different([solids[k] for k in first], 24)]
    crowd = [(float(e), solids[k]) for k, e in zip(start, errors(targets, name, strain, curves[start]))]
    for step in range(steps):
        size = 0.02 * (0.25 ** (step / steps))
        k = min(int(rng.exponential(6)), len(crowd) - 1)  # good parents are chosen more often
        child = changed(crowd[k][1], size * rng.uniform(0.3, 2), rng)
        if child is None:
            continue
        try:
            x, y = expected(child)
        except RefereeError:
            continue
        e = float(errors(targets, name, x, y[None])[0])
        if e < crowd[k][0]:
            crowd[k] = (e, child)  # a child replaces its parent, so the crowd stays varied
        elif e < crowd[-1][0]:
            crowd[-1] = (e, child)
        crowd.sort(key=lambda c: c[0])
    checked = []
    for e, solid in crowd[: max(12, 2 * tries)]:
        try:
            x, y = expected(solid, "rough")
            e = float(errors(targets, name, x, y[None])[0])
        except RefereeError:
            pass
        checked.append((e, solid))
    checked.sort(key=lambda c: c[0])
    best = [s for _, s in checked]
    return [cell(best[k], f"evolved cell for {name}", "evolution") for k in different(best, tries)]


def search(a: argparse.Namespace) -> None:
    pool, targets = read_pool(a.pool), TargetSet.load(a.targets)
    part, parts = map(int, a.part.split("/"))
    names = list(targets.curves)[part - 1 :: parts]
    designs = {}
    for name in names:
        if a.how == "random":
            designs[name] = pick(pool, targets, name, a.tries)
        else:
            designs[name] = evolve(pool, targets, name, a.tries, a.steps, a.seed)
        print(f"{name}: {len(designs[name])} designs", flush=True)
    summary = {
        "random": f"The best of {len(pool[0])} random cells, chosen by the fast guesser.",
        "evolve": f"Small random changes of good cells: {a.steps} steps with the fast guesser for each target.",
    }[a.how]
    about = {
        "method": {"name": {"random": "Random search", "evolve": "Evolution"}[a.how], "summary": summary, "code": CODE},
        "submitted_by": "MetaReferee", "targets": targets.name, "tries": a.tries,
        "training": {"data": "MR-2D 0.1, training and tuning part, through the fast guesser", "simulations": trained()},
    }  # fmt: skip
    if a.out:
        write(a.out, about, designs)
    show(designs, about)


def show(designs: dict[str, list[Design]], about: dict) -> None:
    """Print a search in lines that `join` can read, because a computer far away may only send its log."""
    print("ABOUT " + json.dumps(about))
    for name, some in designs.items():
        for k, d in enumerate(some):
            picture = base64.b85encode(zlib.compress(np.packbits(d.shape.solid).tobytes(), 9)).decode()
            row = {"target": name, "try": k, "name": d.name, "method": d.origin["method"], "picture": picture}
            print("DESIGN " + json.dumps(row), flush=True)


def join(a: argparse.Namespace) -> None:
    """Put the printed parts of a search together into one submission."""
    rows: dict[str, dict[int, Design]] = {}
    about: dict = {}
    for line in a.lines.read_text(encoding="utf-8").splitlines():
        if line.startswith("ABOUT "):
            about = json.loads(line[6:])
        elif line.startswith("DESIGN "):
            r = json.loads(line[7:])
            bits = np.unpackbits(np.frombuffer(zlib.decompress(base64.b85decode(r["picture"])), np.uint8))
            n = round(np.sqrt(len(bits)))
            solid = bits.reshape(n, n).astype(bool)
            rows.setdefault(r["target"], {})[r["try"]] = cell(solid, r["name"], r["method"])
    designs = {name: [some[k] for k in sorted(some)] for name, some in sorted(rows.items())}
    write(a.out, about, designs)
    print(f"{len(designs)} targets, {sum(map(len, designs.values()))} designs")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="how", required=True)
    c = sub.add_parser("pool")
    c.add_argument("out", type=pathlib.Path)
    c.add_argument("--cells", type=int, default=4000)
    c.add_argument("--part", default="1/1")
    c.set_defaults(act=make_pool)
    for how in ("random", "evolve"):
        c = sub.add_parser(how)
        c.add_argument("pool", nargs="+", type=pathlib.Path)
        c.add_argument("--targets", required=True)
        c.add_argument("--out", type=pathlib.Path)
        c.add_argument("--tries", type=int, choices=(1, 10), default=1)
        c.add_argument("--part", default="1/1")
        c.add_argument("--steps", type=int, default=1500)
        c.add_argument("--seed", type=int, default=20261225)
        c.set_defaults(act=search)
    c = sub.add_parser("join")
    c.add_argument("out", type=pathlib.Path)
    c.add_argument("lines", type=pathlib.Path)
    c.set_defaults(act=join)
    a = p.parse_args()
    a.act(a)


if __name__ == "__main__":
    main()
