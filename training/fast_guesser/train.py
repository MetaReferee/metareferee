"""Train the fast guesser with the data set MR-2D.

    pip install jax optax
    python training/fast_guesser/train.py datasets/mr_2d model.npz --level instant
    python training/fast_guesser/train.py datasets/mr_2d model.npz --level rough

The folder holds the data set, the same cells with the rough test, additional cells with the rough test only, the quick
numbers of the cells (prepare.py makes them), and the division into cells for training, tuning and testing.

There are two levels. The instant one looks at the picture and at quick numbers. The rough one also gets the curve of a
very rough crushing test (recipe crush-cell-2d-rough), and it learns how such curves must be corrected.

Options for experiments: --share 0.25 uses a quarter of the training cells, --few leaves out the additional ones,
--shuffle mixes up the answers (the model must then fail, or the data leaks), --without voronoi leaves out a whole
family, --blind picture|shape|load hides one input.

README.md in this folder describes the finished model, its limits and its tests.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from metareferee.guess.numbers import LOAD, SHAPE

sys.path.insert(0, str(pathlib.Path(__file__).parents[2] / "datasets/mr_2d"))
from split import SIMILAR, distances, waves

GRID = np.linspace(0.01, 0.4, 40)
"""Strains at which the network learns the curve."""
PARTS = 10
"""A curve is described by the strength of so many typical shapes."""
FLOOR = 0.05
"""MPa. It is added to every stress before the logarithm, so that tiny stresses do not dominate."""
WIDTH, STEPS = {"instant": 40, "rough": 24}, {"instant": 10000, "rough": 6000}
"""Number of filters in the first layer, and steps of the training. They were chosen with the tuning cells."""
BATCH = 64
SAVE_EVERY = 500
"""Steps after which the state of a training is saved, if a folder for it was named."""
PIXELS = 96


def pictures(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed, axis=1)[:, : PIXELS**2].reshape(-1, PIXELS, PIXELS)


def curves(f) -> np.ndarray:
    """Stress at the strains of GRID. Behind the end of a test, the last stress counts."""
    out = []
    for y in f["stress_MPa"].astype(float):
        known = np.isfinite(y)
        out.append(np.interp(GRID, f["strain"][known], y[known]))
    return np.array(out)


def quick_numbers(store: pathlib.Path, family: np.ndarray, number: np.ndarray) -> np.ndarray:
    """The quick numbers of all cells, from the file that prepare.py made."""
    with np.load(store, allow_pickle=False) as f:
        at = {(n, int(k)): v for n, k, v in zip(f["family"], f["number"], f["numbers"])}
    return np.array([at[n, int(k)] for n, k in zip(family, number)])


def more_cells(path: pathlib.Path, others: np.ndarray, without: str | None, share: float) -> dict[str, np.ndarray]:
    """Cells of which only the rough test is known. None of them resembles a cell for the tuning or for the test."""
    with np.load(path, allow_pickle=False) as f:
        found = {"cells": pictures(f["picture"]), "numbers": f["numbers"].astype(float), "curves": curves(f)}
        good = np.isfinite(found["numbers"]).all(1) & (f["family"] != (without or ""))
    a, b = waves(found["cells"] > 0.5), waves(others > 0.5)
    for some in np.array_split(np.arange(len(a)), max(1, len(a) // 500)):
        good[some] &= (distances(a[some], b) >= SIMILAR).all(1)
    good &= np.random.default_rng(2).random(len(good)) < share
    print(f"{good.sum()} of {len(good)} more cells are used", flush=True)
    return {k: v[good] for k, v in found.items()}


def start(key, inputs: int, outputs: int, sees: bool, width: int) -> dict:
    keys, p = jax.random.split(key, 8), {}
    if sees:
        channels = [1, width, 2 * width, 3 * width, 4 * width]
        for k in range(4):
            a, b, n = channels[k], channels[k + 1], 5 if k == 0 else 3
            p[f"w{k}"] = jax.random.normal(keys[k], (n, n, a, b)) * np.sqrt(2 / (n * n * a))
            p[f"b{k}"] = jnp.zeros(b)
        inputs += 2 * channels[-1]
    sizes = [inputs, 192, 192, outputs]
    for k in range(3):
        scale = np.sqrt(2 / sizes[k]) if k < 2 else 0.01
        p[f"d{k}"] = jax.random.normal(keys[4 + k], (sizes[k], sizes[k + 1])) * scale
        p[f"e{k}"] = jnp.zeros(sizes[k + 1])
    return p


def answer(p: dict, a, z, key=None):
    """The same calculation as in metareferee/guess/network.py, for many cells at once."""
    parts = []
    bend = lambda x: jax.nn.gelu(x, approximate=False)  # noqa: E731
    if "w0" in p:
        h = a[..., None] - 0.45
        for k, step in enumerate((2, 2, 2, 1)):
            n = p[f"w{k}"].shape[0] // 2
            h = jnp.pad(h, ((0, 0), (n, n), (n, n), (0, 0)), mode="wrap")
            h = jax.lax.conv_general_dilated(
                h, p[f"w{k}"], (step, step), "VALID", dimension_numbers=("NHWC", "HWIO", "NHWC")
            )
            h = bend(h + p[f"b{k}"])
        parts = [h.mean((1, 2)), h.max((1, 2))]
    h = jnp.concatenate([*parts, z], 1)
    if key is not None:  # some values are hidden during the training, so that no single one becomes too important
        h = h * jax.random.bernoulli(key, 0.9, h.shape) / 0.9
    h = bend(h @ p["d0"] + p["e0"])
    h = bend(h @ p["d1"] + p["e1"])
    return h @ p["d2"] + p["e2"]


def train(seed: int, sources: list[tuple], basis, steps: int, rate: float, sees: bool, width: int, saved=None) -> dict:
    """sources: pictures, numbers and wanted curves of some cells, and how many of them each step looks at.

    saved: a file that holds the state of the training. If it exists, the training goes on from there.
    """
    p = start(jax.random.PRNGKey(seed), sources[0][1].shape[1], len(basis), sees, width)
    plan = optax.adamw(optax.cosine_onecycle_schedule(steps, rate, 0.1), weight_decay=0.03)
    state, rng, basis = plan.init(p), np.random.default_rng(seed), jnp.array(basis, jnp.float32)

    @jax.jit
    def step(p, state, a, z, t, key):
        def loss(p):
            off = answer(p, a, z, key) @ basis - t
            return (off**2).mean() + 0.1 * (jnp.diff(off, axis=1) ** 2).mean() * len(GRID)  # level and slope

        value, slope = jax.value_and_grad(loss)(p)
        change, state = plan.update(slope, state, p)
        return optax.apply_updates(p, change), state, value

    first = 0
    if saved is not None and saved.is_file():
        values, structure = jax.tree_util.tree_flatten((p, state))
        with np.load(saved, allow_pickle=False) as f:
            values = [jnp.asarray(f[str(k)]) for k in range(len(values))]
            first, rng.bit_generator.state = int(f["step"]), json.loads(str(f["rng"]))
        p, state = jax.tree_util.tree_unflatten(structure, values)
    for i in range(first, steps):
        some = [rng.choice(len(s[1]), min(s[3], len(s[1])), replace=False) for s in sources]
        z, t = (np.concatenate([s[j][k] for s, k in zip(sources, some)]) for j in (1, 2))
        z = z + 0.03 * rng.normal(size=z.shape).astype(np.float32)
        a = np.zeros((len(z), 1, 1), np.float32)
        if sees:  # a shifted or mirrored cell behaves in the same way
            a = np.concatenate([s[0][k] for s, k in zip(sources, some)])
            a = np.roll(a, tuple(rng.integers(0, PIXELS, 2)), (1, 2))
            a = a[:, ::-1] if rng.random() < 0.5 else a
            a = a[:, :, ::-1] if rng.random() < 0.5 else a
            a = a.reshape(len(a), 48, 2, 48, 2).sum((2, 4)).astype(np.float32) / 4
        p, state, _ = step(p, state, a, z, t, jax.random.PRNGKey(i))
        if saved is not None and ((i + 1) % SAVE_EVERY == 0 or i + 1 == steps):
            values = {str(k): np.asarray(v) for k, v in enumerate(jax.tree_util.tree_leaves((p, state)))}
            new = saved.with_suffix(".new.npz")
            np.savez(new, step=i + 1, rng=json.dumps(rng.bit_generator.state), **values)
            new.replace(saved)  # so the file is always complete, even if the computer stops now
    return {n: np.asarray(v) for n, v in p.items()}


def goal_level(stress: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(stress, 0) + FLOOR)


def errors(guess: np.ndarray, real: np.ndarray) -> np.ndarray:
    return np.sqrt(((guess - real) ** 2).sum(1) / (real**2).sum(1))


def learn_difficulty(x: np.ndarray, needed: np.ndarray, copies: int = 3, steps: int = 3000) -> dict:
    """A tiny network that says how far off the guess for a cell will probably be, as a logarithm.

    needed: how wide the range of each cell had to be, for cells that the network had not seen.
    """
    goal = np.log(needed)
    middle, size = float(goal.mean()), float(goal.std())
    goal = jnp.array((goal - middle) / size, jnp.float32)
    plan, out = optax.adamw(optax.cosine_onecycle_schedule(steps, 3e-3, 0.1), weight_decay=0.3), {}

    @jax.jit
    def step(p, state, z, t, key):
        def loss(p):
            h = jax.nn.gelu(z @ p["s0"] + p["t0"], approximate=False)
            h = h * jax.random.bernoulli(key, 0.8, h.shape) / 0.8
            return (((h @ p["s1"] + p["t1"])[:, 0] - t) ** 2).mean()

        change, state = plan.update(jax.grad(loss)(p), state, p)
        return optax.apply_updates(p, change), state

    for c in range(copies):
        keys, rng = jax.random.split(jax.random.PRNGKey(100 + c)), np.random.default_rng(100 + c)
        p = {"s0": jax.random.normal(keys[0], (x.shape[1], 48)) * np.sqrt(1 / x.shape[1]), "t0": jnp.zeros(48),
             "s1": jax.random.normal(keys[1], (48, 1)) * 0.01, "t1": jnp.zeros(1)}  # fmt: skip
        state = plan.init(p)
        for i in range(steps):
            k = rng.choice(len(x), min(256, len(x)), replace=False)
            z = x[k] + 0.05 * rng.normal(size=x[k].shape).astype(np.float32)
            p, state = step(p, state, z, goal[k], jax.random.PRNGKey(i))
        out |= {f"{c}.{n}": np.asarray(v) for n, v in p.items()}
    return {"middle": middle, "size": size, "weights": out}


def difficulty(d: dict, x: np.ndarray) -> np.ndarray:
    """The same calculation as in metareferee/guess/network.py, for many cells at once."""
    w, found = d["weights"], []
    for c in sorted({k.split(".")[0] for k in w}):
        h = np.asarray(jax.nn.gelu(x @ w[f"{c}.s0"] + w[f"{c}.t0"], approximate=False))
        found.append((h @ w[f"{c}.s1"] + w[f"{c}.t1"])[:, 0])
    return np.exp(np.mean(found, 0) * d["size"] + d["middle"])


def needed_width(off: np.ndarray, typical: np.ndarray) -> np.ndarray:
    """How often the typical error fits into the largest error of each curve."""
    return np.abs(off / typical).max(1)


def honest_range(each: np.ndarray, real: np.ndarray, typical: np.ndarray, hard: np.ndarray, promised=0.9) -> dict:
    """How wide must a range be, so that it holds the promised share of whole curves?

    Each cell gets its own width. It is wider for cells of a difficult kind (`hard`), and where the copies of the
    network disagree (`power` says how much this counts). The common factor `width` is then chosen on cells that were
    not used for the training. This method is called conformal prediction.
    """
    off = np.log(np.maximum(real, 0) + FLOOR) - each.mean(0)
    doubt = np.sqrt((each.std(0) ** 2).mean(1)) + 1e-6
    middle, needed = float(np.median(doubt)), needed_width(off, typical) / hard
    power = float(np.clip(np.polyfit(np.log(doubt / middle), np.log(needed), 1)[0], 0, 2)) if len(each) > 1 else 0.0
    needed = np.sort(needed / (doubt / middle) ** power)
    k = min(int(np.ceil(promised * (len(needed) + 1))), len(needed)) - 1
    return {"middle": middle, "power": power, "width": float(needed[k]), "promised": promised}


def widths(each: np.ndarray, hard: np.ndarray, r: dict) -> np.ndarray:
    """Width of the range of each cell, as a multiple of the typical error."""
    doubt = np.sqrt((each.std(0) ** 2).mean(1)) + 1e-6
    return r["width"] * hard * (doubt / r["middle"]) ** r["power"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=pathlib.Path, help="datasets/mr_2d, or another folder with files of the same names")
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--level", choices=("instant", "rough"), default="instant")
    p.add_argument("--copies", type=int, default=5)
    p.add_argument("--steps", type=int, help="default: 10,000 for the instant level and 6,000 for the rough one")
    p.add_argument("--rate", type=float, default=1e-3)
    p.add_argument("--width", type=int, help="number of filters in the first layer")
    p.add_argument("--share", type=float, default=1.0)
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--without")
    p.add_argument("--few", action="store_true", help="do not use the additional cells that only have a rough test")
    p.add_argument("--blind", action="append", default=[], choices=("picture", "shape", "load"))
    p.add_argument(
        "--keep", type=pathlib.Path, help="also write the guess for each tuning and test cell into this file"
    )
    p.add_argument("--work", type=pathlib.Path, help="folder for unfinished trainings, which can go on from there")
    p.add_argument("--only", type=int, action="append", help="train only this copy into the folder --work, then stop")
    a = p.parse_args()
    if a.only and not a.work:
        p.error("--only needs a folder --work.")
    a.steps, a.width = a.steps or STEPS[a.level], a.width or WIDTH[a.level]
    began = time.time()

    split = json.loads((a.folder / "split.json").read_text())
    with np.load(a.folder / "house-plastic-1.npz", allow_pickle=False) as f:
        family, number, packed, real = f["family"], f["number"], f["picture"], curves(f)
    side = np.full(len(family), "none", dtype="<U7")
    for part in ("train", "tune", "test"):
        for n, numbers_of in split[part].items():
            side[(family == n) & np.isin(number, numbers_of)] = part
    cells = pictures(packed)
    quick = quick_numbers(a.folder / "numbers.npz", family, number)
    keep = np.isfinite(quick).all(1)
    if a.level == "rough":
        with np.load(a.folder / "house-plastic-1-rough.npz", allow_pickle=False) as f:
            at = {(n, int(k)): i for i, (n, k) in enumerate(zip(f["family"], f["number"]))}
            rough_curves = curves(f)
        index = np.array([at.get((n, int(k)), -1) for n, k in zip(family, number)])
        keep &= index >= 0
        rough = rough_curves[index]
    more = None
    if a.level == "instant" and not a.few:
        others = cells[np.isin(side, ("tune", "test"))]
        more = more_cells(a.folder / "house-plastic-1-more.npz", others, a.without, a.share)
    training = np.flatnonzero((side == "train") & keep & (family != (a.without or "")))
    rng = np.random.default_rng(0)
    if a.share < 1:
        training = np.sort(rng.permutation(training)[: round(a.share * len(training))])
    if a.shuffle:
        real[training] = real[rng.permutation(training)]
        if more is not None:
            more["curves"] = more["curves"][rng.permutation(len(more["curves"]))]

    # what the network learns: the logarithm of the stress, or its distance from the rough curve
    goal = goal_level(real)
    blind = np.zeros(quick.shape[1], bool)
    blind[: len(SHAPE)] = "shape" in a.blind
    blind[len(SHAPE) :] = "load" in a.blind
    inputs = [np.where(blind, 0, quick)]
    if a.level == "rough":
        level = np.log(np.maximum(rough, 0) + FLOOR)
        goal = goal - level
        middle = level[training].mean(0)
        shapes = np.linalg.svd(level[training] - middle, full_matrices=False)[2][:PARTS]
        inputs.append((level - middle) @ shapes.T)
    x = np.concatenate(inputs, 1)
    mean, spread = x[training].mean(0), x[training].std(0) + 1e-9
    x = np.clip((x - mean) / spread, -5, 5).astype(np.float32)
    centre, size = goal[training].mean(0), goal[training].std()
    wanted = ((goal - centre) / size).astype(np.float32)
    basis = np.linalg.svd(wanted[training], full_matrices=False)[2][:PARTS]
    sees = "picture" not in a.blind
    # each copy leaves out its own share of the cells, so that its errors on them are honest
    left_out = np.random.default_rng(1).permutation(np.arange(len(training)) % max(a.copies, 5))
    if a.work:
        a.work.mkdir(parents=True, exist_ok=True)
    settings = [a.level, a.steps, a.rate, a.width, a.share, a.copies, a.shuffle, a.without, a.few, *sorted(a.blind)]
    copies = []
    for s in range(a.copies):
        if a.only and s not in a.only:
            continue
        k = training[left_out != s]
        saved = a.work / ("-".join(map(str, [*settings, "copy", s])) + ".npz") if a.work else None
        if more is None:
            sources = [(cells[k], x[k], wanted[k], BATCH)]
            copies.append(train(s, sources, basis, a.steps, a.rate, sees, a.width, saved))
            continue
        # one more input says whether a curve comes from the rough test. It is 0 in the finished guesser.
        scaled = np.clip((np.where(blind, 0, more["numbers"]) - mean) / spread, -5, 5).astype(np.float32)
        flag = lambda z, v: np.concatenate([z, np.full((len(z), 1), v, np.float32)], 1)  # noqa: E731
        curves_too = ((goal_level(more["curves"]) - centre) / size).astype(np.float32)
        sources = [
            (cells[k], flag(x[k], 0), wanted[k], BATCH // 2),
            (more["cells"], flag(scaled, 1), curves_too, BATCH),
        ]
        w = train(s, sources, basis, a.steps, a.rate, sees, a.width, saved)
        copies.append(w | {"d0": w["d0"][:-1]})
    if a.only:
        print(f"Trained the copies {a.only} in {(time.time() - began) / 60:.0f} minutes.")
        return

    def guess(chosen: np.ndarray, of=None) -> np.ndarray:
        """Logarithm of the stress for each copy, as the average over a few shifted and mirrored pictures."""
        of = copies if of is None else of
        out = np.zeros((len(of), len(chosen), len(GRID)))
        views = [(0, 0, 1), (1, 1, 1), (3, 2, -1), (2, 3, -1)] if sees else [(0, 0, 1)]
        run = jax.jit(answer)
        for i, w in enumerate(of):
            for dx, dy, turn in views:
                for some in np.array_split(np.arange(len(chosen)), max(1, len(chosen) // 256)):
                    k = chosen[some]
                    small = np.roll(cells[k], (2 * dx, 2 * dy), (1, 2))[:, ::turn].reshape(len(k), 48, 2, 48, 2)
                    found = np.asarray(run(w, small.mean((2, 4)), x[k])) @ basis
                    out[i, some] += found / len(views)
        out = out * size + centre
        return out + level[chosen] if a.level == "rough" else out

    # how large are the errors for cells that a copy has not seen, and in which kinds of cells are they large?
    unseen = [training[left_out == s] for s in range(a.copies)]
    off = np.concatenate([goal_level(real[k]) - guess(k, [w])[0] for k, w in zip(unseen, copies)])
    typical = np.sqrt((off**2).mean(0))
    hard = learn_difficulty(x[np.concatenate(unseen)], needed_width(off, typical))

    rows, kept = {}, {}
    for part in ("tune", "test"):
        chosen = np.flatnonzero((side == part) & keep)
        each = guess(chosen)
        e = errors(np.exp(each.mean(0)) - FLOOR, real[chosen])
        kept |= {f"{part}_family": family[chosen], f"{part}_number": number[chosen], f"{part}_real": real[chosen],
                 f"{part}_each": np.exp(each) - FLOOR, f"{part}_difficulty": difficulty(hard, x[chosen])}  # fmt: skip
        rows[part] = {
            "cells": len(chosen), "median_error": float(np.median(e)), "nine_in_ten_below": float(np.quantile(e, 0.9)),
            "by_family": {n: float(np.median(e[family[chosen] == n])) for n in sorted(set(family.tolist()))},
        }  # fmt: skip
        if part == "tune":
            reach = honest_range(each, real[chosen], typical, difficulty(hard, x[chosen]))
            rows["range"] = reach | {"hard_middle": hard["middle"], "hard_size": hard["size"]}
        else:
            check = {"check_pictures": packed[chosen[:3]], "check_answers": each.mean(0)[:3]}
            if a.level == "rough":
                check["check_rough"] = rough[chosen[:3]]
            width, of = widths(each, difficulty(hard, x[chosen]), reach), family[chosen]
            ok = needed_width(goal_level(real[chosen]) - each.mean(0), typical) <= width
            factor = np.exp(
                width * np.sqrt((typical**2).mean())
            )  # the range reaches from stress / factor to stress * factor
            energy = [np.trapezoid(y, GRID, axis=1) / cells[chosen].mean((1, 2))
                      for y in (real[chosen], np.exp(each.mean(0)) - FLOOR)]  # fmt: skip
            tenth = max(1, len(chosen) // 10)
            best, picked = (set(np.argsort(-v)[:tenth].tolist()) for v in energy)
            rows[part] |= {
                "inside_range": float(ok.mean()), "best_tenth_found": len(best & picked) / tenth,
                "inside_range_by_family": {n: float(ok[of == n].mean()) for n in sorted(set(of.tolist()))},
                "typical_factor_by_family": {n: float(np.median(factor[of == n])) for n in sorted(set(of.tolist()))},
            }  # fmt: skip
    about = {"level": a.level, "copies": a.copies, "steps": a.steps, "rate": a.rate, "width": a.width,
             "share": a.share,
             "more_cells": 0 if more is None else len(more["cells"]), "shuffled": a.shuffle, "without": a.without,
             "blind": a.blind, "training_cells": len(training),
             "minutes": round((time.time() - began) / 60, 1), **rows}  # fmt: skip
    model = {f"{k}.{n}": v.astype(np.float16 if v.ndim > 1 else np.float32) for k, w in enumerate(copies)
             for n, v in w.items()}  # fmt: skip
    if a.level == "rough":
        model |= {"rough_middle": middle, "rough_shapes": shapes}
    np.savez_compressed(
        a.out, about=json.dumps(about), strain=GRID, floor=FLOOR, mean=mean, spread=spread, blind=blind, centre=centre,
        size=size, basis=basis, typical=typical, names=np.array([*SHAPE, *LOAD]), **check, **model,
        **{f"hard.{k}": v.astype(np.float32) for k, v in hard["weights"].items()},
    )  # fmt: skip
    if a.keep:
        np.savez_compressed(a.keep, strain=GRID, **kept)
    print("TRAINED " + json.dumps(about), flush=True)


if __name__ == "__main__":
    main()
