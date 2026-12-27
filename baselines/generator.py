"""A trained baseline: a network that draws a cell for a wanted curve.

    pip install jax optax
    python baselines/generator.py train datasets/mr_2d model.npz --minutes 330
    python baselines/generator.py draw model.npz --targets mr-2d-dev --tries 10 --part 1/20
    python baselines/search.py join out/generator-1 LINES                   makes a submission from the printed lines

How it works: take the picture of a cell and add noise, until nothing but noise is left. A network learns to take away a
little of this noise, and it also sees the curve of the cell. Afterwards, it begins with pure noise and with a wanted
curve, and takes the noise away in 50 steps. What remains is a new cell that should have this curve. The usual name of
this method is "conditional diffusion model". Several published programs generate metamaterials in this way.

For each wanted curve, the network draws many cells. The fast guesser looks at all of them, and a very rough crushing
test checks the best ones, exactly as for the baseline "evolution" in search.py. So a comparison of both tells what the
network adds to plain search.
"""

from __future__ import annotations

import argparse
import base64
import itertools
import json
import pathlib
import sys
import time
import zlib

import numpy as np
from scipy import ndimage

ROOT = pathlib.Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "baselines"), str(ROOT / "datasets/mr_2d"), str(ROOT / "training/fast_guesser")]

PIXELS, SMALL = 96, 48
EDGE = 0.06
"""The picture changes from -1 to 1 over this distance on both sides of an outline, as a share of the cell."""
CHANNELS = (48, 96, 144)
HEADS = 4
INNER = 192
"""Length of the list of numbers that tells each layer the amount of noise and the wanted curve."""
FORGET = 0.1
"""Share of the training cells whose curve is hidden. The network then also learns what cells look like in general."""
CODE = "https://github.com/MetaReferee/metareferee/blob/main/baselines/generator.py"


# ---- pictures: from black and white to a smooth field and back ----


def field(solid: np.ndarray) -> np.ndarray:
    """Distance from the outline in 48 x 48 squares, positive inside of the solid, cut off at -1 and 1."""
    n = len(solid)
    wide, middle = np.pad(solid, n // 4, mode="wrap"), (slice(n // 4, -(n // 4)),) * 2
    depth = (ndimage.distance_transform_edt(wide) - ndimage.distance_transform_edt(~wide))[middle] / n
    depth = np.clip(depth / EDGE, -1, 1)
    return np.asarray(depth.reshape(SMALL, 2, SMALL, 2).mean((1, 3)), np.float32)


def solid_of(small: np.ndarray) -> np.ndarray:
    """Black and white again, with 96 x 96 pixels. The picture repeats, so its waves can be drawn on a finer grid."""
    at = (np.arange(PIXELS) + 0.5) / 2 - 0.5
    a, b = np.meshgrid(at + 4, at + 4, indexing="ij")
    return np.asarray(ndimage.map_coordinates(np.pad(small, 4, mode="wrap"), [a, b], order=3, mode="nearest") > 0)


# ---- the network ----


def start(key, conditions: int) -> dict:
    """Random first weights. Names: a layer of the size 24, 12 or 6, on the way down (d), at the bottom or up (u)."""
    import jax

    p, keys = {}, iter(jax.random.split(key, 200))

    def dense(name, a, b, scale=1.0):
        p[name] = jax.random.normal(next(keys), (a, b)) * scale / np.sqrt(a)

    def block(name, c):
        p[f"{name}.a"] = jax.random.normal(next(keys), (3, 3, c, c)) / np.sqrt(9 * c)
        p[f"{name}.b"] = jax.random.normal(next(keys), (3, 3, c, c)) * 1e-3 / np.sqrt(9 * c)
        dense(f"{name}.c", INNER, 2 * c, 1e-2)

    def look(name, c, n):
        dense(f"{name}.q", c, 3 * c)
        dense(f"{name}.o", c, c, 1e-3)
        p[f"{name}.r"] = np.zeros((HEADS, n, n), np.float32)  # how much a place matters, by its distance

    c0, c1, c2 = CHANNELS
    dense("c.0", 2 * 32 + conditions, INNER)
    dense("c.1", INNER, INNER)
    dense("in", 4, c0)
    for k in (0, 1):
        block(f"d24.{k}", c0)
        block(f"d12.{k}", c1)
        block(f"d6.{k}", c2)
        block(f"u12.{k}", c1)
        block(f"u24.{k}", c0)
    look("d12.l", c1, 12)
    look("d6.l", c2, 6)
    look("u12.l", c1, 12)
    dense("down12", 4 * c0, c1)
    dense("down6", 4 * c1, c2)
    dense("up12", c2, 4 * c1)
    dense("up24", c1, 4 * c0)
    dense("join12", 2 * c1, c1)
    dense("join24", 2 * c0, c0)
    dense("out", c0, 4, 1e-2)
    return p


def network(p: dict, x, t, c):
    """Which part of a noisy picture is noise? x: (n, 48, 48) pictures, t: amount of noise from 0 to 1, c: conditions"""
    import jax
    import jax.numpy as jnp

    def even(h):
        return (h - h.mean(-1, keepdims=True)) / (h.std(-1, keepdims=True) + 1e-5)

    def conv(h, w):  # the picture repeats, so a filter at the border sees the other side
        h = jnp.pad(h, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="wrap")
        return jax.lax.conv_general_dilated(h, w, (1, 1), "VALID", dimension_numbers=("NHWC", "HWIO", "NHWC"))

    def block(h, name):
        size, shift = jnp.split((e @ p[f"{name}.c"])[:, None, None], 2, -1)
        u = conv(jax.nn.gelu(even(h)), p[f"{name}.a"])
        return h + conv(jax.nn.gelu(even(u) * (1 + size) + shift), p[f"{name}.b"])

    def look(h, name):  # each place looks at all other places. What counts is their distance, never their position.
        m, n, _, ch = h.shape
        mixed = even(h).reshape(m, n * n, ch) @ p[f"{name}.q"]
        q, k, v = jnp.split(mixed.reshape(m, n * n, HEADS, -1), 3, -1)
        i = np.arange(n * n)
        row, column = i // n, i % n
        near = p[f"{name}.r"][:, (row[:, None] - row) % n, (column[:, None] - column) % n]
        share = jax.nn.softmax(jnp.einsum("mahc,mbhc->mhab", q, k) / np.sqrt(ch / HEADS) + near, -1)
        return h + (jnp.einsum("mhab,mbhc->mahc", share, v).reshape(m, n * n, ch) @ p[f"{name}.o"]).reshape(h.shape)

    def smaller(h):
        m, n, _, ch = h.shape
        return h.reshape(m, n // 2, 2, n // 2, 2, ch).transpose(0, 1, 3, 2, 4, 5).reshape(m, n // 2, n // 2, 4 * ch)

    def larger(h):
        m, n, _, ch = h.shape
        return h.reshape(m, n, n, 2, 2, ch // 4).transpose(0, 1, 3, 2, 4, 5).reshape(m, 2 * n, 2 * n, ch // 4)

    wave = t[:, None] * jnp.exp(jnp.linspace(0, np.log(500), 32))
    e = jnp.concatenate([jnp.sin(wave), jnp.cos(wave), c], 1) @ p["c.0"]
    e = jax.nn.gelu(jax.nn.gelu(e) @ p["c.1"])
    h24 = smaller(x[..., None]) @ p["in"]
    for k in (0, 1):
        h24 = block(h24, f"d24.{k}")
    h12 = smaller(h24) @ p["down12"]
    for k in (0, 1):
        h12 = block(h12, f"d12.{k}")
    h12 = look(h12, "d12.l")
    h = smaller(h12) @ p["down6"]
    h = block(look(block(h, "d6.0"), "d6.l"), "d6.1")
    h = jnp.concatenate([larger(even(h) @ p["up12"]), h12], -1) @ p["join12"]
    h = block(look(block(h, "u12.0"), "u12.l"), "u12.1")
    h = jnp.concatenate([larger(even(h) @ p["up24"]), h24], -1) @ p["join24"]
    for k in (0, 1):
        h = block(h, f"u24.{k}")
    return larger(even(h) @ p["out"])[..., 0]


# ---- training ----


def training_cells(folder: pathlib.Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pictures, curves, and whether a curve comes from the very rough test. No cell resembles one of the tests."""
    from split import SIMILAR, distances, waves
    from train import curves, pictures

    split = json.loads((folder / "split.json").read_text(encoding="utf-8"))
    with np.load(folder / "house-plastic-1.npz", allow_pickle=False) as f:
        names = list(zip(f["family"].tolist(), f["number"].tolist()))
        cells, known = pictures(f["picture"]), curves(f)
    side = {(n, int(k)): part for part in ("train", "tune", "test") for n, v in split[part].items() for k in v}
    where = np.array([side.get(n, "none") for n in names])
    with np.load(folder / "house-plastic-1-more.npz", allow_pickle=False) as f:
        more, rough = pictures(f["picture"]), curves(f)
    a, b = waves(more > 0.5), waves(cells[np.isin(where, ("tune", "test"))] > 0.5)
    good = np.ones(len(more), bool)
    for some in np.array_split(np.arange(len(a)), max(1, len(a) // 500)):
        good[some] = (distances(a[some], b) >= SIMILAR).all(1)
    first = where == "train"
    print(f"{first.sum()} cells with the full test and {good.sum()} cells with the rough test", flush=True)
    kind = np.concatenate([np.zeros(first.sum()), np.ones(good.sum())])
    return np.concatenate([cells[first], more[good]]) > 0.5, np.concatenate([known[first], rough[good]]), kind


def conditions(curve: np.ndarray, rough: np.ndarray, m: dict) -> np.ndarray:
    """What the network is told: ten numbers for the curve, whether it is a rough one, and that it is not hidden."""
    from train import FLOOR

    level = np.log(np.maximum(curve, 0) + FLOOR)
    parts = np.clip((level - m["curve_middle"]) @ m["curve_shapes"].T / m["curve_sizes"], -5, 5)
    return np.concatenate([parts, rough[:, None], np.ones((len(curve), 1))], 1).astype(np.float32)


def train(a: argparse.Namespace) -> None:
    import jax
    import jax.numpy as jnp
    import optax
    from train import FLOOR

    began = time.time()
    solids, curve, rough = training_cells(a.folder)  # rough: 1 if the curve comes from the very rough test
    level = np.log(np.maximum(curve, 0) + FLOOR)
    middle = level[rough == 0].mean(0)
    shapes = np.linalg.svd(level[rough == 0] - middle, full_matrices=False)[2][:10]
    m = {"curve_middle": middle, "curve_shapes": shapes, "curve_sizes": ((level - middle) @ shapes.T).std(0)}
    wanted, fields = conditions(curve, rough, m), np.array([field(s) for s in solids])
    spread = fields.std()
    fields = fields / spread
    p = {k: jnp.asarray(v, jnp.float32) for k, v in start(jax.random.PRNGKey(a.seed), wanted.shape[1]).items()}
    print(f"{sum(v.size for v in p.values())} weights, pictures ready after {time.time() - began:.0f} s", flush=True)

    def setup(steps):
        plan = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(
            optax.cosine_onecycle_schedule(steps, a.rate, 0.05, 25, 200), b2=0.99, weight_decay=0.01))  # fmt: skip

        @jax.jit
        def step(p, slow, state, x, c, key):
            keys = jax.random.split(key, 3)
            t = jax.random.uniform(keys[0], (len(x),))
            c = c * (jax.random.uniform(keys[1], (len(x), 1)) >= FORGET)
            noise = jax.random.normal(keys[2], x.shape)
            clear, dirty = (f(t * np.pi / 2)[:, None, None] for f in (jnp.cos, jnp.sin))

            def loss(p):
                return ((network(p, clear * x + dirty * noise, t, c) - (clear * noise - dirty * x)) ** 2).mean()

            value, slope = jax.value_and_grad(loss)(p)
            change, state = plan.update(slope, state, p)
            p = optax.apply_updates(p, change)
            keep = jnp.minimum(0.9995, (1 + state[1][0].count) / (10 + state[1][0].count))
            return p, jax.tree.map(lambda s, q: keep * s + (1 - keep) * q, slow, p), state, value

        return plan, step

    rng = np.random.default_rng(a.seed)
    heavy = np.where(rough == 0, 3.0, 1.0)  # cells with the full test count three times
    heavy /= heavy.sum()

    def some():
        k = rng.choice(len(fields), a.batch, p=heavy)
        x = np.roll(fields[k], tuple(rng.integers(0, SMALL, 2)), (1, 2))
        x = x[:, ::-1] if rng.random() < 0.5 else x
        x = x[:, :, ::-1] if rng.random() < 0.5 else x
        return x, wanted[k]

    steps = a.steps
    if not steps:  # how fast is this computer?
        plan, step = setup(1000)
        q, s, state = p, p, plan.init(p)
        for i in range(12):
            if i == 2:
                clock = time.time()
            q, s, state, value = step(q, s, state, *some(), jax.random.PRNGKey(i))
            value.block_until_ready()
        each = (time.time() - clock) / 10
        steps = int((a.minutes * 60 - (time.time() - began)) / each / 1.03)
        print(f"{each:.2f} s for each step, so there are {steps} steps", flush=True)
    plan, step = setup(steps)
    slow, state, sums = p, plan.init(p), []
    for i in range(steps):
        p, slow, state, value = step(p, slow, state, *some(), jax.random.PRNGKey(a.seed + 1000 + i))
        sums.append(value)
        if (i + 1) % max(1, steps // 40) == 0:
            print(
                f"step {i + 1}, {(time.time() - began) / 60:.0f} minutes, error {np.mean(sums[-200:]):.4f}", flush=True
            )
    about = {"steps": steps, "batch": a.batch, "rate": a.rate, "seed": a.seed, "full_tests": int((rough == 0).sum()),
             "rough_tests": int((rough == 1).sum()), "minutes": round((time.time() - began) / 60, 1),
             "error": float(np.mean(sums[-500:]))}  # fmt: skip
    np.savez_compressed(a.out, about=json.dumps(about), spread=spread, **m,
                        **{f"w.{k}": np.asarray(v, np.float16) for k, v in slow.items()})  # fmt: skip
    print("TRAINED " + json.dumps(about), flush=True)
    if a.show:  # a computer far away may only send its log
        text = base64.b85encode(a.out.read_bytes()).decode()
        for i in [*range(0, len(text), 60000)] * 2:  # twice, because a log can lose a line
            piece = text[i : i + 60000]
            row = {"at": i, "of": len(text), "sum": zlib.crc32(piece.encode()), "text": piece}
            print("MODEL " + json.dumps(row), flush=True)


# ---- drawing ----


def load(path: pathlib.Path) -> dict:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def draw(m: dict, curve: np.ndarray, count: int, strength: float, seed: int, steps: int = 50) -> np.ndarray:
    """Draw some cells with this curve. strength: how much the wish counts. 0 ignores it, 1 is what was learned."""
    import jax
    import jax.numpy as jnp

    p = {k[2:]: jnp.asarray(v, jnp.float32) for k, v in m.items() if k.startswith("w.")}
    c = jnp.asarray(np.repeat(conditions(curve[None], np.zeros(1), m), count, 0))
    run = jax.jit(lambda x, t, c: network(p, x, t, c))
    x = jax.random.normal(jax.random.PRNGKey(seed), (count, SMALL, SMALL))
    times = np.linspace(1, 0, steps + 1)
    for now, then in itertools.pairwise(times):
        t = jnp.full(count, now)
        v = strength * run(x, t, c) + ((1 - strength) * run(x, t, 0 * c) if strength != 1 else 0)
        clear, dirty = np.cos(now * np.pi / 2), np.sin(now * np.pi / 2)
        picture, noise = clear * x - dirty * v, dirty * x + clear * v
        picture = jnp.clip(picture, -1.05 / m["spread"], 1.05 / m["spread"])
        noise = (x - clear * picture) / max(dirty, 1e-3)
        x = np.cos(then * np.pi / 2) * picture + np.sin(then * np.pi / 2) * noise
    return np.array([solid_of(s) for s in np.asarray(x, float)])


def propose(a: argparse.Namespace) -> None:
    from search import cell, different, errors, expected, show, trained
    from train import GRID

    from metareferee.checks.validity import carries_load
    from metareferee.core.cards_in import TargetSet
    from metareferee.errors import RefereeError
    from metareferee.geometry.families import _usable

    m, targets = load(a.model), TargetSet.load(a.targets)
    part, parts = map(int, a.part.split("/"))
    designs = {}
    for number, name in list(enumerate(targets.curves))[part - 1 :: parts]:
        wanted, found, drawn = np.interp(GRID, targets.strain, targets.curves[name]), [], 0
        while len(found) < a.cells // 2 and drawn < 4 * a.cells:
            for solid in draw(m, wanted, a.cells, a.strength, 1000 * number + drawn):
                drawn += 1
                if not _usable(solid) or not carries_load(solid):
                    continue
                try:
                    x, y = expected(solid)
                except RefereeError:
                    continue
                found.append((float(errors(targets, name, x, y[None])[0]), solid))
        found.sort(key=lambda c: c[0])
        checked = []
        for e, solid in found[: max(12, 2 * a.tries)]:
            if not a.quick:
                try:
                    x, y = expected(solid, "rough")
                    e = float(errors(targets, name, x, y[None])[0])
                except RefereeError:
                    pass
            checked.append((e, solid))
        checked.sort(key=lambda c: c[0])
        best = [s for _, s in checked]
        chosen = different(best, a.tries) if best else []
        designs[name] = [cell(best[k], f"drawn cell for {name}", "diffusion model") for k in chosen]
        typical = np.median([e for e, _ in found]) if found else np.nan
        row = {"target": name, "drawn": drawn, "usable": len(found), "typical": typical,
               "best": found[0][0] if found else np.nan, "checked": checked[0][0] if checked else np.nan}  # fmt: skip
        print("DRAWN " + json.dumps(row), flush=True)
    facts = json.loads(str(m["about"]))
    about = {
        "method": {"name": "Diffusion model", "summary": f"A network draws {a.cells} cells for each wanted curve. "
                   "The fast guesser and a rough test pick the best.", "code": CODE},
        "submitted_by": "MetaReferee", "targets": targets.name, "tries": a.tries,
        "training": {"data": "MR-2D 0.1, training part and additional cells. The guesser also used the tuning part",
                     "simulations": max(trained(), facts["full_tests"] + facts["rough_tests"])},
    }  # fmt: skip
    show(designs, about)


def join(a: argparse.Namespace) -> None:
    """Make the file of a model from its printed lines."""
    parts = {}
    for line in a.lines.read_text(encoding="utf-8").splitlines():
        if line.startswith("MODEL "):
            r = json.loads(line[6:])
            if zlib.crc32(r["text"].encode()) == r["sum"]:
                parts[r["at"]] = r["text"]
    text = "".join(parts[k] for k in sorted(parts))
    if len(text) != r["of"]:
        raise SystemExit("Some lines of the model are missing.")
    a.out.write_bytes(base64.b85decode(text))
    print(str(load(a.out)["about"]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    c = sub.add_parser("train")
    c.add_argument("folder", type=pathlib.Path)
    c.add_argument("out", type=pathlib.Path)
    c.add_argument("--minutes", type=float, default=330)
    c.add_argument("--steps", type=int, default=0, help="instead of a number of minutes")
    c.add_argument("--batch", type=int, default=64)
    c.add_argument("--rate", type=float, default=1e-3)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--show", action="store_true", help="also print the finished model")
    c.set_defaults(act=train)
    c = sub.add_parser("join")
    c.add_argument("lines", type=pathlib.Path)
    c.add_argument("out", type=pathlib.Path)
    c.set_defaults(act=join)
    c = sub.add_parser("draw")
    c.add_argument("model", type=pathlib.Path)
    c.add_argument("--targets", required=True)
    c.add_argument("--tries", type=int, choices=(1, 10), default=1)
    c.add_argument("--part", default="1/1")
    c.add_argument("--cells", type=int, default=64)
    c.add_argument("--strength", type=float, default=2.0)
    c.add_argument("--quick", action="store_true", help="leave out the rough test")
    c.set_defaults(act=propose)
    a = p.parse_args()
    a.act(a)


if __name__ == "__main__":
    main()
