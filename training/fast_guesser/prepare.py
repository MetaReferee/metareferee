"""Calculate the quick numbers of all cells once, because they take about half a second per cell.

    python training/fast_guesser/prepare.py PICTURES.npz numbers.npz --part 1/2
    python training/fast_guesser/prepare.py PICTURES.npz numbers.npz --join part1.npz part2.npz

PICTURES.npz is the file that `datasets/mr_2d/generate.py pictures` makes, or the data set itself.
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np

from metareferee.checks.validity import carries_load
from metareferee.core.cards_in import Material
from metareferee.guess.numbers import LOAD, SHAPE, for_network, load_numbers, shape_numbers

PIXELS = 96


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pictures", type=pathlib.Path)
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--part", default="1/1")
    p.add_argument("--join", nargs="+", type=pathlib.Path)
    a = p.parse_args()
    if a.join:
        parts = [np.load(path, allow_pickle=False) for path in a.join]
        np.savez_compressed(
            a.out, **{k: np.concatenate([f[k] for f in parts]) for k in ("family", "number", "numbers")}
        )
        return
    part, parts_all = map(int, a.part.split("/"))
    with np.load(a.pictures, allow_pickle=False) as f:
        family, number, packed = (f[k][part - 1 :: parts_all] for k in ("family", "number", "picture"))
    material, rows = Material.load("house-plastic-1"), []
    for k, bits in enumerate(packed, 1):
        solid = np.unpackbits(bits)[: PIXELS**2].reshape(PIXELS, PIXELS).astype(bool)
        if carries_load(solid):
            rows.append(for_network(shape_numbers(solid), load_numbers(solid, material)))
        else:
            rows.append(np.full(len(SHAPE) + len(LOAD), np.nan))
        if k % 250 == 0:
            print(f"{k} of {len(packed)} cells", flush=True)
    np.savez_compressed(a.out, family=family, number=number, numbers=np.array(rows))


if __name__ == "__main__":
    main()
