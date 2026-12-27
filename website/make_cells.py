"""Pictures and curves of all cells of the data set MR-2D in one small file, for the page where visitors draw a curve.

    python website/make_cells.py datasets/mr_2d/house-plastic-1.npz website/cells.bin

The file is packed with gzip. It begins with the length of a short text in four bytes. The text (JSON) names the cells.
Then follow the pictures, 1,152 bytes for each cell, row by row from the top, and the stress at 1% to 40% strain in
steps of 1%, as whole thousandths of a megapascal with two bytes each.
"""

from __future__ import annotations

import gzip
import json
import pathlib
import sys

import numpy as np

STEPS = 40
MOST = 65.535
"""MPa. Higher stresses do not fit into two bytes. They only occur when all holes are closed."""


def cells(f) -> bytes:
    pictures = np.unpackbits(f["picture"], axis=1).reshape(-1, 96, 96)
    seen = np.packbits(pictures.transpose(0, 2, 1)[:, ::-1].reshape(len(pictures), -1), axis=1)
    curves = []
    for y in f["stress_MPa"].astype(float):
        known = np.isfinite(y)  # behind the end of a test, the last stress counts
        curves.append(np.interp(np.arange(1, STEPS + 1) / 100, f["strain"][known], y[known]))
    names = list(dict.fromkeys(f["family"].tolist()))
    head = {
        "families": names,
        "family": [names.index(n) for n in f["family"].tolist()],
        "number": f["number"].tolist(),
        "solid": np.round(pictures.mean((1, 2)), 3).tolist(),
        "steps": STEPS,
    }
    text = json.dumps(head, separators=(",", ":")).encode()
    text += b" " * (-(len(text) + 4) % 4)  # the numbers behind it then begin at an even place
    stress = np.round(np.clip(curves, 0, MOST) * 1000).astype("<u2")
    return len(text).to_bytes(4, "little") + text + seen.tobytes() + stress.tobytes()


def main() -> None:
    with np.load(sys.argv[1], allow_pickle=False) as f:
        data = cells(f)
    out = pathlib.Path(sys.argv[2])
    out.write_bytes(gzip.compress(data, 9, mtime=0))
    print(f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
