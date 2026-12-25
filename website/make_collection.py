"""Energy and weight of all cells of the data set MR-2D in the rough test, for the page on which visitors draw a cell.

    python website/make_collection.py house-plastic-1-rough.npz website/collection.json

The file comes from `python datasets/mr_2d/generate.py collect` for the rough recipe, see datasets/mr_2d.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

from metareferee.core.cards_in import Recipe

STRAIN, RECIPE = 0.4, "crush-cell-2d-rough"


def collection(share: np.ndarray, energy: np.ndarray) -> dict:
    good = np.isfinite(share) & np.isfinite(energy)
    order = np.argsort(share[good])
    recipe = Recipe.load(RECIPE)
    return {
        "recipe": f"{recipe.name} {recipe.version}", "strain": STRAIN,
        "density": np.round(share[good][order], 4).tolist(),
        "energy": [float(f"{v:.4g}") for v in energy[good][order]],
    }  # fmt: skip


def main() -> None:
    source, out = map(pathlib.Path, sys.argv[1:3])
    with np.load(source, allow_pickle=False) as f:
        strain, stress, share = f["strain"], f["stress_MPa"], f["solid_share"]
    at = np.linspace(0, STRAIN, 201)
    energy = np.array([np.trapezoid(np.interp(at, strain, s, right=np.nan), at) for s in stress])
    out.write_text(json.dumps(collection(share, energy), separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{np.isfinite(energy).sum()} of {len(energy)} cells")


if __name__ == "__main__":
    main()
