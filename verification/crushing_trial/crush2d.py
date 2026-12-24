"""Crush a 2D plastic cell with the trial solver (explicit2d.c).

Examples
    python crush2d.py --seed 0                    random cell of 96 x 96 pixels, 20% strain
    python crush2d.py --seed 0 --quarter 16       small cell, finishes in seconds
    python crush2d.py --seed 0 --plain-elements   shows what locking does to the result
    python crush2d.py --seed 0 --strain 0.6 --speed 2e-3 --copies    squeeze it until the holes have closed

Needs numpy, scipy and gcc. The C file is compiled on first use.

The material table and the recipe for random cells follow the public script of
Bastek and Kochmann, "Inverse design of nonlinear mechanical metamaterials via
video denoising diffusion models" (github.com/jhbastek/VideoMetamaterials, MIT
licence, copyright 2023 Jan-Hendrik Bastek). This is a re-implementation and not
their simulation: it uses square pixels instead of smoothed edges.
"""
import argparse
import ctypes
import pathlib
import subprocess
import time

import numpy as np
import scipy.fft
from scipy.ndimage import distance_transform_edt, label

HERE = pathlib.Path(__file__).resolve().parent
YOUNG, POISSON = 2306.0, 0.35                      # MPa, dimensionless
TABLE = np.array([                                 # true stress in MPa, plastic strain
    (40.62, 0.0), (45.24, 0.001133), (52.62, 0.004183), (58.00, 0.0080645), (61.87, 0.012557), (65.81, 0.020035),
    (69.19, 0.030689), (71.06, 0.038873), (72.61, 0.047114), (73.54, 0.052610), (74.82, 0.06083), (76.74, 0.074477),
    (78.46, 0.08799), (81.58, 0.11457), (83.00, 0.1276)])
OUTCOME = {0: "completed", 1: "stopped: an element collapsed", 2: "stopped: blew up", 3: "stopped: an element turned inside out"}


def smooth_noise(n, power, rng):
    """Smooth random pattern of n x n values with average 0 and standard deviation 1."""
    k = scipy.fft.fftshift(np.mgrid[:n, :n] - int((n + 1) / 2))
    size = np.power(k[0]**2 + k[1]**2 + 1e-10, -power / 4.0)
    size[0, 0] = 0
    g = np.fft.ifft2((rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) * size).real
    return (g - g.mean()) / g.std()


def random_cell(seed, quarter=48):
    """Smooth random pattern on one quarter, mirrored twice. True = solid."""
    rng = np.random.default_rng(seed)
    threshold, least = rng.uniform() * 0.5, int(quarter * 0.1)
    while True:
        q = smooth_noise(quarter, 6, rng) > threshold
        if min(q[0].sum(), q[-1].sum(), q[:, 0].sum(), q[:, -1].sum()) >= least and label(q)[1] == 1:
            top = np.hstack([q, q[:, ::-1]])
            return np.vstack([top, top[::-1]])


def rough_edges(solid, seed, pixels=0.9):
    """A first model of printing flaws: move every edge by a smooth random distance.

    pixels is the standard deviation of that distance. Loose pieces are removed.
    """
    signed = np.where(solid, distance_transform_edt(solid) - 0.5, 0.5 - distance_transform_edt(~solid))
    s = signed + pixels * smooth_noise(len(solid), 4, np.random.default_rng(seed)) > 0
    s[:, -1] = s[:, 0]                                 # the left and right sides must still match
    pieces = label(s)[0]
    return pieces == np.argmax(np.bincount(pieces.ravel())[1:]) + 1


def mesh_from_pixels(solid, refine=1):
    """One square element per pixel (or refine x refine), plus one row for each plate."""
    s = np.kron(solid, np.ones((refine, refine), bool))
    n = s.shape[1]
    s = np.vstack([np.ones((1, n), bool), s, np.ones((1, n), bool)])
    iy, ix = np.nonzero(s)
    number = -np.ones((s.shape[0] + 1, n + 1), int)
    for a, b in ((0, 0), (0, 1), (1, 1), (1, 0)):
        number[iy + a, ix + b] = 0
    used = np.argwhere(number >= 0)
    number[used[:, 0], used[:, 1]] = np.arange(len(used))
    nodes = np.c_[used[:, 1], used[:, 0] - 1.0] / n
    quads = np.c_[number[iy, ix], number[iy, ix + 1], number[iy + 1, ix + 1], number[iy + 1, ix]]
    return nodes, quads, 1.0 / n


def library():
    source, target = HERE / "explicit2d.c", HERE / "explicit2d.so"
    if not target.exists() or target.stat().st_mtime < source.stat().st_mtime:
        subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-fopenmp", "-shared", "-fPIC",
                        "-o", str(target), str(source), "-lm"], check=True)
    lib = ctypes.CDLL(str(target))
    D, I, U = (np.ctypeslib.ndpointer(t, flags="C") for t in (np.float64, np.int32, np.uint8))
    d, i = ctypes.c_double, ctypes.c_int
    lib.run.argtypes = [i, i, D, I, i, I, I, U, d, d, i, D, D] + [d] * 9 + [i, i, i, D, D, D, D]
    return lib


def crush(solid, refine=1, strain=0.2, friction=0.4, speed=1e-3, locking_free=True, copies=False, contact=True,
          table=TABLE, points=51, damping=0.02, viscosity=0.06, cfl=0.45, contact_distance=0.1, contact_stiffness=1.0):
    """Returns a dictionary with strain, stress (MPa), energies, final shape and outcome."""
    nodes, quads, h = mesh_from_pixels(solid, refine)
    x, y, eps, nn = nodes[:, 0], nodes[:, 1], 1e-9, len(nodes)
    fix = np.zeros(nn, np.uint8)
    fix[y >= y.max() - h - eps] = 2
    fix[y <= y.min() + h + eps] = 1
    left, right = np.where(x < eps)[0], np.where(x > 1 - eps)[0]
    left, right = left[np.argsort(y[left])], right[np.argsort(y[right])]
    if len(left) != len(right) or not np.allclose(y[left], y[right]):
        raise ValueError("the left and right sides of the cell do not match")
    tie = -np.ones(nn, np.int32)
    tie[right] = left
    sides = np.vstack([quads[:, [a, (a + 1) % 4]] for a in range(4)])
    _, inverse, uses = np.unique(np.sort(sides, 1), axis=0, return_inverse=True, return_counts=True)
    edge = sides[uses[inverse.ravel()] == 1]
    on_cut = (x[edge] < eps).all(1) | (x[edge] > 1 - eps).all(1)       # the cut sides are not real surfaces
    edge = edge[~on_cut].astype(np.int32)
    modulus = YOUNG * (1 - POISSON) / (1 + POISSON) / (1 - 2 * POISSON)
    sound = np.sqrt(modulus)                                           # density is set to 1
    out, final, plastic, info = np.zeros((points, 6)), np.zeros((nn, 2)), np.zeros(len(quads)), np.zeros(8)
    tp, ts = (table[:, 1].copy(), table[:, 0].copy()) if table is not None else (np.zeros(1), np.zeros(1))
    start = time.time()
    library().run(nn, len(quads), np.ascontiguousarray(nodes), np.ascontiguousarray(quads, np.int32), len(edge),
                  np.ascontiguousarray(edge), tie, fix, YOUNG, POISSON, len(tp) if table is not None else 0, tp, ts, 1.0,
                  speed, strain, friction, contact_distance * h, contact_stiffness if contact else 0.0, damping * sound,
                  viscosity, cfl, int(locking_free), int(copies), points, out, final, plastic, info)
    done = int(info[4])
    e = out[:done]
    motion = float(np.max(e[3:, 2] / e[3:, 3])) if done > 3 else float("nan")
    account = float((e[-1, 4] - e[-1, 3] - e[-1, 5]) / e[-1, 4]) if done > 1 else float("nan")
    return dict(strain=e[:, 0], stress=e[:, 1], energies=e[:, 2:], outcome=OUTCOME[int(info[3])], steps=int(info[0]),
                seconds=time.time() - start, elements=len(quads), solid_share=float(solid.mean()),
                motion_energy_share=motion, energy_account_error=account, final_nodes=final, plastic_strain=plastic, quads=quads)


def curve_difference(a, b):
    """Relative distance between two results on the same strain points."""
    n = min(len(a["stress"]), len(b["stress"]))
    x, y = np.asarray(a["stress"])[:n], np.asarray(b["stress"])[:n]
    return float(np.sqrt(((x - y)**2).sum() / (y**2).sum()))


def report(r):
    print(f"{r['outcome']}; {r['elements']} elements, {r['steps']} steps, {r['seconds']:.1f} s; solid share {r['solid_share']:.3f}")
    print(f"motion energy at most {r['motion_energy_share']:.2%} of material energy; energy account error {r['energy_account_error']:.2%}")
    for target in (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60):
        if len(r["strain"]) and target <= r["strain"][-1] + 1e-6:
            print(f"  strain {target:4.0%}   stress {np.interp(target, r['strain'], r['stress']):8.3f} MPa")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Crush a random 2D plastic cell")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quarter", type=int, default=48, help="pixels along one quarter of the cell")
    p.add_argument("--refine", type=int, default=1, help="elements along one pixel")
    p.add_argument("--strain", type=float, default=0.2, help="final shortening divided by the height")
    p.add_argument("--speed", type=float, default=1e-3, help="peak loading speed divided by the sound speed")
    p.add_argument("--friction", type=float, default=0.4)
    p.add_argument("--plain-elements", action="store_true")
    p.add_argument("--copies", action="store_true", help="add contact with the neighbouring cells")
    p.add_argument("--rough-edges", type=int, metavar="FLAW_SEED", help="add random edge flaws with this seed")
    p.add_argument("--csv", default="", help="file for the curve and the energies")
    a = p.parse_args()
    cell = random_cell(a.seed, a.quarter)
    if a.rough_edges is not None:
        cell = rough_edges(cell, a.rough_edges)
    result = crush(cell, refine=a.refine, strain=a.strain, speed=a.speed, friction=a.friction, locking_free=not a.plain_elements,
                   copies=a.copies, points=round(250 * a.strain) + 1)
    report(result)
    if a.csv:
        np.savetxt(a.csv, np.c_[result["strain"], result["stress"], result["energies"]], delimiter=",", comments="", fmt="%.8g",
                   header="strain,stress_MPa,motion_energy,material_energy,work_of_the_plates,damping_loss")
