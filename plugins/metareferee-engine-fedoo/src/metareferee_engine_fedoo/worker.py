# SPDX-License-Identifier: GPL-3.0-or-later
"""Run one job in a separate process: python worker.py folder. Reads job.npz and writes result.npz."""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np


def main(folder: str) -> None:
    here = pathlib.Path(folder)
    with np.load(here / "job.npz", allow_pickle=False) as f:
        job = {k: (v.item() if v.ndim == 0 else v) for k, v in f.items()}
    limit = job.pop("limit_seconds", 0) or None
    if "bricks" in job:  # fedoo is loaded only here, never in the main program
        from solver3d import crush_block as crush
    else:
        from solver import crush

    out = crush(job, limit)
    arrays = {k: v for k, v in out.items() if isinstance(v, np.ndarray)}
    np.savez(here / "result.npz", **arrays)
    (here / "result.json").write_text(json.dumps({k: v for k, v in out.items() if k not in arrays}))


if __name__ == "__main__":
    main(sys.argv[1])
