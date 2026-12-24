"""Reference checks for MetaReferee (Appendix A of the build brief).

Run:  python reference_checks.py            (needs numpy and scipy, takes seconds)
      python reference_checks.py --large    (also checks the 40-cube voxel grids)

Every line prints the value calculated here, the value printed in the brief and
PASS or FAIL. The results are saved in reference_run.json. Use this file only to
test other code. Do not copy it into either simulation engine, because the
engines must stay independent of the tests.
"""

import json
import pathlib
import sys

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq, linprog
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import LinearOperator, cg
from scipy.special import ellipk

RESULTS = []


def check(name, value, expected, limit):
    """Compare one number with the brief. Limits are relative, or absolute for zero."""
    scale = abs(expected) if expected else 1.0
    error = abs(value - expected) / scale
    ok = error <= limit
    RESULTS.append(dict(name=name, value=float(value), expected=float(expected), limit=limit, ok=bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'}  {name:58s} {value: .9g}   brief {expected: .9g}   diff {error:.1e}")


def lame(E, nu):
    return E * nu / (1 + nu) / (1 - 2 * nu), E / 2 / (1 + nu)


# --------------------------------------------------------------------------
# A1. Stiffness of periodic beam lattices
# --------------------------------------------------------------------------
VOIGT = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]


def beam_stiffness(E, nu, A, Iy, Iz, J, L, kappa=None):
    """12 x 12 stiffness of a straight beam in its own axes. kappa=None: slender beam."""
    G = E / (2 * (1 + nu))
    K = np.zeros((12, 12))
    phi_y = 12 * E * Iz / (G * kappa * A * L**2) if kappa else 0.0
    phi_z = 12 * E * Iy / (G * kappa * A * L**2) if kappa else 0.0
    for a, b, k in ((0, 6, E * A / L), (3, 9, G * J / L)):
        K[a, a] += k
        K[b, b] += k
        K[a, b] -= k
        K[b, a] -= k
    for dofs, I, phi, s in (([1, 5, 7, 11], Iz, phi_y, 1.0), ([2, 4, 8, 10], Iy, phi_z, -1.0)):
        c = E * I / (L**3 * (1 + phi))
        K[np.ix_(dofs, dofs)] += c * np.array(
            [
                [12, 6 * s * L, -12, 6 * s * L],
                [6 * s * L, (4 + phi) * L * L, -6 * s * L, (2 - phi) * L * L],
                [-12, -6 * s * L, 12, -6 * s * L],
                [6 * s * L, (2 - phi) * L * L, -6 * s * L, (4 + phi) * L * L],
            ]
        )
    return K


def axes(d):
    x = d / np.linalg.norm(d)
    h = np.array([0, 0, 1.0]) if abs(x[2]) < 0.9 else np.array([1.0, 0, 0])
    y = np.cross(h, x)
    y /= np.linalg.norm(y)
    R = np.vstack([x, y, np.cross(x, y)])
    T = np.zeros((12, 12))
    for k in range(4):
        T[3 * k : 3 * k + 3, 3 * k : 3 * k + 3] = R
    return T


def lattice_stiffness(nodes, struts, section, cell=np.eye(3), kappa=None, pinned=False, E=1.0, nu=0.3):
    """Average 6 x 6 stiffness. struts = (from, to, (n1, n2, n3)) with a cell shift."""
    nodes, cell = np.asarray(nodes, float), np.asarray(cell, float)
    n, volume = len(nodes), abs(np.linalg.det(cell))
    K, F, C0, solid = np.zeros((6 * n, 6 * n)), np.zeros((6 * n, 6)), np.zeros((6, 6)), 0.0
    strains = []
    for i, j in VOIGT:
        e = np.zeros((3, 3))
        e[i, j] += 0.5
        e[j, i] += 0.5
        strains.append(e)
    for i, j, shift in struts:
        xi, xj = nodes[i], nodes[j] + np.array(shift) @ cell
        L = np.linalg.norm(xj - xi)
        A, Iy, Iz, J = section
        solid += A * L
        if pinned:
            Iy = Iz = J = 0.0
        T = axes(xj - xi)
        ke = T.T @ beam_stiffness(E, nu, A, Iy, Iz, J, L, kappa) @ T
        dof = np.r_[6 * i : 6 * i + 6, 6 * j : 6 * j + 6]
        # add.at adds repeated entries: a strut may join a node to its own copy
        np.add.at(K, (dof[:, None], dof[None, :]), ke)
        D = np.zeros((12, 6))
        for m, e in enumerate(strains):
            D[0:3, m], D[6:9, m] = e @ xi, e @ xj
        np.add.at(F, dof, ke @ D)
        C0 += D.T @ ke @ D
    U = -np.linalg.pinv(K, rcond=1e-12) @ F
    return (C0 + F.T @ U) / volume, solid / volume


def rod(r):
    return np.pi * r**2, np.pi * r**4 / 4, np.pi * r**4 / 4, np.pi * r**4 / 2


def a1():
    print("\nA1. Stiffness cases with exact answers")
    la, mu = lame(1, 0.3)
    check("solid block C11", la + 2 * mu, 1.3461538, 1e-6)
    check("solid block C12", la, 0.5769231, 1e-6)
    check("solid block C44", mu, 0.3846154, 1e-6)
    (l1, m1), (l2, m2) = lame(1, 0.3), lame(0.1, 0.3)
    av = lambda a, b: 0.5 * (a + b)
    M1, M2 = l1 + 2 * m1, l2 + 2 * m2
    C33 = 1 / av(1 / M1, 1 / M2)
    C11 = av(4 * m1 * (l1 + m1) / M1, 4 * m2 * (l2 + m2) / M2) + av(l1 / M1, l2 / M2) ** 2 * C33
    for name, v, e in (
        ("C11", C11, 0.6493506),
        ("C12", C11 - 2 * av(m1, m2), 0.2262737),
        ("C13", av(l1 / M1, l2 / M2) * C33, 0.1048951),
        ("C33", C33, 0.2447552),
        ("C44", 1 / av(1 / m1, 1 / m2), 0.0699301),
        ("C66", av(m1, m2), 0.2115385),
    ):
        check(f"layered block {name}", v, e, 1e-6)
    cubic = [(0, 0, (1, 0, 0)), (0, 0, (0, 1, 0)), (0, 0, (0, 0, 1))]
    C, _ = lattice_stiffness([[0, 0, 0]], cubic, rod(0.05))
    check("simple cubic struts C11", C[0, 0], 0.007853982, 1e-6)
    check("simple cubic struts C12", C[0, 1], 0.0, 1e-9)
    check("simple cubic struts C44", C[3, 3], 0.00002945243, 1e-6)
    fcc = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    octet = []
    for i in range(4):
        for j in range(4):
            for s in np.ndindex(3, 3, 3):
                s = tuple(int(v) - 1 for v in s)
                if abs(np.linalg.norm(fcc[j] + s - fcc[i]) - np.sqrt(0.5)) < 1e-9:
                    if (j, i, tuple(-v for v in s)) not in octet:
                        octet.append((i, j, s))
    C, rho = lattice_stiffness(fcc, octet, rod(0.02), pinned=True)
    check("octet, pinned: density", rho, 0.0213258, 1e-5)
    check("octet, pinned: C11 / density", C[0, 0] / rho, 1 / 6, 1e-6)
    check("octet, pinned: C12 / density", C[0, 1] / rho, 1 / 12, 1e-6)
    check("octet, pinned: C44 / density", C[3, 3] / rho, 1 / 12, 1e-6)
    for kappa, name, e in (
        (None, "slender", (0.02254763, 0.01094060, 0.01127382)),
        (6 * 1.3 / (7 + 6 * 0.3), "shear-flexible", (0.02253359, 0.01094762, 0.01126679)),
    ):
        C, _ = lattice_stiffness(fcc, octet, rod(0.05), kappa=kappa)
        for c, v, x in zip(("C11", "C12", "C44"), (C[0, 0], C[0, 1], C[3, 3]), e):
            check(f"octet, rigid joints, {name}: {c}", v, x, 1e-5)
    t, s3 = 0.1, np.sqrt(3)
    C, _ = lattice_stiffness(
        [[0, 0, 0], [0, 1, 0]],
        [(0, 1, (0, 0, 0)), (1, 0, (0, 1, 0)), (1, 0, (-1, 1, 0))],
        (t, t**3 / 12, t**3 / 12, 1e-3),
        cell=[[s3, 0, 0], [s3 / 2, 1.5, 0], [0, 0, 1]],
    )
    S = np.linalg.inv(C[np.ix_([0, 1, 5], [0, 1, 5])])
    check("honeycomb stiffness, direction 1", 1 / S[0, 0], 0.002242137, 1e-6)
    check("honeycomb stiffness, direction 2", 1 / S[1, 1], 0.002242137, 1e-6)
    check("honeycomb Poisson's ratio", -S[0, 1] / S[0, 0], 0.961165, 1e-6)
    t = 0.01  # very thin walls: the stiffness follows the cube of the thickness
    C, _ = lattice_stiffness(
        [[0, 0, 0], [0, 1, 0]],
        [(0, 1, (0, 0, 0)), (1, 0, (0, 1, 0)), (1, 0, (-1, 1, 0))],
        (t, t**3 / 12, t**3 / 12, 1e-3),
        cell=[[s3, 0, 0], [s3 / 2, 1.5, 0], [0, 0, 1]],
    )
    S = np.linalg.inv(C[np.ix_([0, 1, 5], [0, 1, 5])])
    check("honeycomb, thickness 0.01: stiffness / thickness^3", 1 / S[0, 0] / t**3, 2.308708, 1e-6)
    K, G, rho = 1 / 3 / 0.4, 1 / 2.6, 0.1
    Km = 4 * G * K * rho / (4 * G + 3 * K * (1 - rho))
    Gm = G * rho * (9 * K + 8 * G) / (20 * G + 15 * K - 6 * (K + 2 * G) * rho)
    check("stiffness limit at density 0.1: bulk", Km, 0.03384095, 1e-6)
    check("stiffness limit at density 0.1: shear", Gm, 0.02115385, 1e-6)
    check("stiffness limit at density 0.1: stiffness", 9 * Km * Gm / (3 * Km + Gm), 0.05251850, 1e-6)
    nodes = [[0, 0, 0], [0.5, 0.5, 0.5]]
    diagonal = [(1, 0, (a, b, c)) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    E = []
    for struts in (diagonal, diagonal + cubic):
        r = brentq(lambda r: lattice_stiffness(nodes, struts, rod(r))[1] - 0.05, 1e-3, 0.3)
        C, _ = lattice_stiffness(nodes, struts, rod(r))
        E.append(1 / np.linalg.inv(C)[0, 0])
    check("same nodes: diagonal struts only", E[0], 0.000228670, 1e-5)
    check("same nodes: diagonal and edge struts", E[1], 0.00664698, 1e-5)
    check("same nodes: ratio", E[1] / E[0], 29.0, 0.01)


# --------------------------------------------------------------------------
# A2. Voxel cells
# --------------------------------------------------------------------------
CORNERS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])


def brick(h, E=1.0, nu=0.3):
    la, mu = lame(E, nu)
    D = np.zeros((6, 6))
    D[:3, :3] = la
    D[range(3), range(3)] += 2 * mu
    D[range(3, 6), range(3, 6)] = mu
    s, g, K = 2.0 * CORNERS - 1, np.array([-1, 1]) / np.sqrt(3), np.zeros((24, 24))
    for a in g:
        for b in g:
            for c in g:
                f = 1 + s * np.array([a, b, c])
                dN = (
                    np.c_[s[:, 0] * f[:, 1] * f[:, 2], s[:, 1] * f[:, 0] * f[:, 2], s[:, 2] * f[:, 0] * f[:, 1]]
                    / 8
                    * 2
                    / h
                )
                B = np.zeros((6, 24))
                for n, (x, y, z) in enumerate(dN):
                    B[:, 3 * n : 3 * n + 3] = [[x, 0, 0], [0, y, 0], [0, 0, z], [0, z, y], [z, 0, x], [y, x, 0]]
                K += B.T @ D @ B * (h / 2) ** 3
    return K


def voxel_stiffness(solid):
    N = solid.shape[0]
    h, K = 1 / N, brick(1 / N)
    ijk = (np.argwhere(solid)[:, None, :] + CORNERS[None]) % N
    node = ijk[..., 0] * N * N + ijk[..., 1] * N + ijk[..., 2]
    used, node = np.unique(node.ravel(), return_inverse=True)
    dof = (3 * node.reshape(-1, 8)[..., None] + np.arange(3)).reshape(-1, 24)
    n = 3 * len(used)
    A = coo_matrix(
        (np.tile(K.ravel(), len(dof)), (np.repeat(dof, 24, 1).ravel(), np.tile(dof, (1, 24)).ravel())), (n, n)
    ).tocsr()
    M = LinearOperator((n, n), lambda v, d=A.diagonal(): v.ravel() / d)
    full = []
    for i, j in ((0, 0), (1, 1), (1, 2)):
        e = np.zeros((3, 3))
        e[i, j] += 0.5
        e[j, i] += 0.5
        u0 = (CORNERS * h @ e).ravel()
        b = -np.bincount(dof.ravel(), np.tile(K @ u0, len(dof)), n)
        u, info = cg(A, b, rtol=1e-11, maxiter=20000, M=M)
        assert info == 0
        full.append(u[dof] + u0)
    W = lambda a, b: float(np.einsum("ei,ij,ej->", a, K, b, optimize=True))
    return W(full[0], full[0]), W(full[0], full[1]), W(full[2], full[2])


def rule(name, N):
    x = (np.arange(N) + 0.5) / N
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    if name == "crossing cylinders":
        a, b, c = (X - 0.5) ** 2, (Y - 0.5) ** 2, (Z - 0.5) ** 2
        return (b + c <= 0.0225) | (a + c <= 0.0225) | (a + b <= 0.0225)
    s, c = (lambda t: np.sin(2 * np.pi * t)), (lambda t: np.cos(2 * np.pi * t))
    if name == "primitive sheet":
        return np.abs(c(X) + c(Y) + c(Z)) <= 0.4
    return np.abs(s(X) * c(Y) + s(Y) * c(Z) + s(Z) * c(X)) <= 0.3


VOXELS = {
    ("crossing cylinders", 20): (0.194, 0.09010711, 0.00816346, 0.00517149),
    ("crossing cylinders", 40): (0.17225, 0.07769511, 0.00655273, 0.00375272),
    ("primitive sheet", 20): (0.216, 0.08737776, 0.05447590, 0.04118930),
    ("primitive sheet", 40): (0.235, 0.10330096, 0.06218392, 0.04683022),
    ("gyroid sheet", 20): (0.198, 0.09188203, 0.04279876, 0.02811483),
    ("gyroid sheet", 40): (0.1925, 0.09190472, 0.04339321, 0.02732360),
}


def a2(large):
    print("\nA2. Voxel cells")
    for (name, N), e in VOXELS.items():
        if N > 20 and not large:
            continue
        solid = rule(name, N)
        check(f"{name}, N = {N}: density", solid.mean(), e[0], 1e-9)
        for c, v, x in zip(("C11", "C12", "C44"), voxel_stiffness(solid), e[1:]):
            check(f"{name}, N = {N}: {c}", v, x, 2e-6)


# --------------------------------------------------------------------------
# A3 and A4. Large deformation, buckling and vibration
# --------------------------------------------------------------------------
def grid_matrices(n, EA, kx, ky):
    """One cell of a square beam grid with Bloch waves; EI = strut length = mass per length = 1."""
    N, L = 2 * n - 1, 1 / n
    K, Kg, M = (np.zeros((3 * N, 3 * N), complex) for _ in range(3))
    ax, be = [0, 3], [1, 2, 4, 5]
    k, g, m = np.zeros((6, 6)), np.zeros((6, 6)), np.zeros((6, 6))
    k[np.ix_(ax, ax)] = EA / L * np.array([[1, -1], [-1, 1]])
    m[np.ix_(ax, ax)] = L / 6 * np.array([[2, 1], [1, 2]])
    k[np.ix_(be, be)] = (
        np.array(
            [
                [12, 6 * L, -12, 6 * L],
                [6 * L, 4 * L * L, -6 * L, 2 * L * L],
                [-12, -6 * L, 12, -6 * L],
                [6 * L, 2 * L * L, -6 * L, 4 * L * L],
            ]
        )
        / L**3
    )
    g[np.ix_(be, be)] = np.array(
        [
            [36, 3 * L, -36, 3 * L],
            [3 * L, 4 * L * L, -3 * L, -L * L],
            [-36, -3 * L, 36, -3 * L],
            [3 * L, -L * L, -3 * L, 4 * L * L],
        ]
    ) / (30 * L)
    m[np.ix_(be, be)] = (
        L
        / 420
        * np.array(
            [
                [156, 22 * L, 54, -13 * L],
                [22 * L, 4 * L * L, 13 * L, -3 * L * L],
                [54, 13 * L, 156, -22 * L],
                [-13 * L, -3 * L * L, -22 * L, 4 * L * L],
            ]
        )
    )
    for d in (0, 1):
        c, s = (1, 0) if d == 0 else (0, 1)
        T = np.kron(np.eye(2), np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]))
        number = lambda i: 0 if i == 0 else i + d * (n - 1)
        for i in range(n):
            B = np.zeros((6, 3 * N), complex)
            a, b = number(i), number((i + 1) % n)
            B[:3, 3 * a : 3 * a + 3] = np.eye(3)
            B[3:, 3 * b : 3 * b + 3] += np.eye(3) * (1 if i < n - 1 else np.exp(1j * (kx, ky)[d]))
            H = T @ B
            K += H.conj().T @ k @ H
            M += H.conj().T @ m @ H
            if d == 1:  # only the struts along the load carry compression
                Kg += H.conj().T @ g @ H
    return K, Kg, M


def strut(n):
    """Bending and load stiffness of one straight strut of length 1 with EI = 1 (n beam pieces)."""
    L, K, Kg = 1 / n, np.zeros((2 * n + 2, 2 * n + 2)), np.zeros((2 * n + 2, 2 * n + 2))
    k = (
        np.array(
            [
                [12, 6 * L, -12, 6 * L],
                [6 * L, 4 * L * L, -6 * L, 2 * L * L],
                [-12, -6 * L, 12, -6 * L],
                [6 * L, 2 * L * L, -6 * L, 4 * L * L],
            ]
        )
        / L**3
    )
    g = np.array(
        [
            [36, 3 * L, -36, 3 * L],
            [3 * L, 4 * L * L, -3 * L, -L * L],
            [-36, -3 * L, 36, -3 * L],
            [3 * L, -L * L, -3 * L, 4 * L * L],
        ]
    ) / (30 * L)
    for i in range(n):
        K[2 * i : 2 * i + 4, 2 * i : 2 * i + 4] += k
        Kg[2 * i : 2 * i + 4, 2 * i : 2 * i + 4] += g
    return K, Kg


def honeycomb_collapse(t, direction):
    """First plastic collapse of a regular honeycomb (wall length 1, thickness t, yield stress 1).

    Finds the largest stress for which wall forces in balance exist and no wall end passes
    its plastic bending limit t^2/4. Direction 0 or 1, across or along the upright walls.
    """
    walls = [np.array([0.0, 1.0]), np.array([np.sqrt(3) / 2, -0.5]), np.array([-np.sqrt(3) / 2, -0.5])]
    strains = [np.array([[1, 0], [0, 0]]), np.array([[0, 0], [0, 1]]), np.array([[0, 0.5], [0.5, 0]])]
    joints, average = np.zeros((9, 6)), np.zeros((9, 3))
    for w, e in enumerate(walls):
        normal = np.array([-e[1], e[0]])
        for i, sign in ((0, -1), (1, 1)):
            joints[3 * w, 3 * i : 3 * i + 2] = sign * e  # stretch of the wall
            joints[3 * w + 1, 3 * i : 3 * i + 2] = -sign * normal  # bending at its first end
            joints[3 * w + 2, 3 * i : 3 * i + 2] = -sign * normal  # bending at its second end
        joints[3 * w + 1, 2] = joints[3 * w + 2, 5] = 1
        for j, E in enumerate(strains):
            average[3 * w : 3 * w + 3, j] = [e @ E @ e, -normal @ E @ e, -normal @ E @ e]
    balance = np.zeros((9, 10))
    balance[:6, :9] = joints.T
    balance[6:, :9] = average.T / (1.5 * np.sqrt(3))
    balance[6 + direction, 9] = -1
    limits = [(None, None), (-t * t / 4, t * t / 4), (-t * t / 4, t * t / 4)] * 3 + [(0, None)]
    return linprog(np.r_[np.zeros(9), -1], A_eq=balance, b_eq=np.zeros(9), bounds=limits).x[-1]


def a3():
    print("\nA3. Large-deformation cases")
    K, Kg = strut(16)
    pinned, clamped = np.r_[1:32, 33], np.r_[2:34]
    check(
        "straight strut, pinned ends: buckling load",
        eigh(K[np.ix_(pinned, pinned)], Kg[np.ix_(pinned, pinned)], eigvals_only=True)[0],
        9.869604,
        1e-5,
    )
    check(
        "straight strut, one clamped end: buckling load",
        eigh(K[np.ix_(clamped, clamped)], Kg[np.ix_(clamped, clamped)], eigvals_only=True)[0],
        2.467401,
        1e-5,
    )
    check("clamped beam, small end load: tip movement", np.linalg.solve(K[2:, 2:], np.eye(32)[30])[30], 0.333333, 2e-6)
    for d in (0, 1):
        check(
            f"plastic honeycomb, thickness 0.1, direction {d + 1}: collapse",
            honeycomb_collapse(0.1, d),
            0.00666667,
            1e-6,
        )
    la, mu = lame(1, 0.3)
    for eps, stretch, stress in ((0.05, 1.021947, 0.0574395), (0.20, 1.094876, 0.2686315), (0.40, 1.214426, 0.7146352)):
        a = 1 - eps
        b = brentq(lambda b: mu * (b - 1 / b) + la * np.log(a * b) / b, 0.3, 4)
        check(f"rubber block at {eps:.0%}: sideways stretch", b, stretch, 1e-6)
        check(f"rubber block at {eps:.0%}: stress", -(mu * (a - 1 / a) + la * np.log(a * b) / a), stress, 1e-6)
    for sig, ep, strain, stress in (
        (52.62, 0.004183, 0.026640, 53.691),
        (65.81, 0.020035, 0.047413, 68.497),
        (73.54, 0.05261, 0.081029, 79.262),
    ):
        el = sig / 2306
        check(f"plastic bar at true stress {sig}: strain", 1 - np.exp(-(el + ep)), strain, 2e-5)
        check(f"plastic bar at true stress {sig}: stress", sig * np.exp(2 * (0.35 * el + 0.5 * ep)), stress, 2e-5)
    for deg, load, side in (
        (20, 1.015397, 0.219413),
        (60, 1.151720, 0.593208),
        (90, 1.393204, 0.762760),
        (120, 1.884801, 0.803171),
    ):
        k = np.sin(np.radians(deg) / 2)
        check(f"bent column, tip angle {deg}: load", (2 * ellipk(k * k) / np.pi) ** 2, load, 2e-6)
        check(f"bent column, tip angle {deg}: sideways movement", 2 * k / ellipk(k * k), side, 2e-6)
    for h, load, drop in ((0.10, 0.000381087, 0.0423607), (0.25, 0.00565914, 0.107123)):
        L0 = np.hypot(1, h)
        z = np.sqrt(L0 ** (2 / 3) - 1)
        check(f"two-bar truss, rise {h}: peak load", 2 * z * (L0 ** (-1 / 3) - 1 / L0), load, 1e-5)
        check(f"two-bar truss, rise {h}: drop at the peak", h - z, drop, 1e-5)
    S = lambda p: p * (1 - np.cos(np.sqrt(p))) / (2 - 2 * np.cos(np.sqrt(p)) - np.sqrt(p) * np.sin(np.sqrt(p)))
    check(
        "square grid buckling, sway, closed formula", brentq(lambda p: p - 12 * S(p) / (S(p) + 6), 1, 9), 5.687832, 1e-6
    )

    def critical(kx, ky):
        K, Kg, _ = grid_matrices(12, 1e6, kx, ky)
        return 1 / eigh(Kg, K, eigvals_only=True).max()

    check("square grid buckling, long wave on the axis", critical(0.0, 0.02), 5.687832, 1e-3)
    check("square grid buckling, chequerboard", critical(np.pi, np.pi), 16.4636, 1e-4)
    F = 4 / 3 / (1 - 0.09) * 0.01**1.5
    check("ball on a rigid plate: force", F, 0.00146520, 1e-5)
    check("ball on a rigid plate: peak pressure", 3 * F / (2 * np.pi * 0.01), 0.0699582, 1e-5)


def a4():
    print("\nA4. Vibration cases")
    check("chain of two masses: lower edge", np.sqrt(2 * 1 / 2), 1.0, 1e-9)
    check("chain of two masses: upper edge", np.sqrt(2 * 1 / 1), 1.414214, 1e-6)
    f = lambda w: np.cos(w / 2) * np.cos(w) - 0.5 * (2 + 0.5) * np.sin(w / 2) * np.sin(w)
    w = np.linspace(1e-6, 5, 500001)
    v = np.abs(f(w)) - 1
    edges = [brentq(lambda t: abs(f(t)) - 1, w[i], w[i + 1]) for i in np.where(np.diff(np.sign(v)) != 0)[0]]
    for value, e in zip(edges, (1.682137, 2.461919, 3.821266, 4.601048)):
        check("layered rod: edge of a blocked range", value, e, 1e-6)
    for name, k, e in (
        ("(pi, 0)", (np.pi, 0.0), (0.575257, 1.562195, 2.227515)),
        ("(pi, pi)", (np.pi, np.pi), (1.000001, 2.266900, 5.899358)),
    ):
        K, _, M = grid_matrices(16, 2500.0, *k)
        for i, x in enumerate(e):
            value = np.sqrt(eigh(K, M, eigvals_only=True)[i]) / np.pi**2
            check(f"beam grid, wave vector {name}, frequency {i + 1}", value, x, 1e-5)


# --------------------------------------------------------------------------
# A5. Measurements
# --------------------------------------------------------------------------
def energy_figures(strain, stress):
    """Plateau stress, plateau end, energy absorbed and efficiency, as in Section 12."""
    inside = (strain >= 0.2 - 1e-12) & (strain <= 0.4 + 1e-12)
    plateau = stress[inside].mean()
    after = np.where((stress >= 1.3 * plateau - 1e-12) & (strain > 0.4))[0]
    if len(after) == 0:
        return plateau, None, None, None  # flag the curve, never force a number
    i = after[0]
    energy = np.trapezoid(stress[: i + 1], strain[: i + 1])
    return plateau, strain[i], energy, energy / (stress[: i + 1].max() * strain[i])


def second_plateau_end(strain, stress):
    """Strain at which (energy absorbed so far) / (current stress) is highest, and the average stress up to there."""
    energy = np.r_[0.0, np.cumsum(np.diff(strain) * (stress[1:] + stress[:-1]) / 2)]
    ratio = np.divide(energy, stress, out=np.zeros_like(energy), where=stress > 0)
    i = int(np.argmax(ratio))
    return strain[i], energy[i] / strain[i]


def curve_error(stress, target):
    return float(np.sqrt(((stress - target) ** 2).sum() / (target**2).sum()))


def shape_error(stress, target):
    return curve_error(stress * (stress @ target) / (stress @ stress), target)


def a5():
    print("\nA5. Measurement cases")
    e = np.linspace(0, 0.6, 60001)
    s = np.where(e < 0.05, e / 0.05, np.where(e <= 0.5, 1.0, 1 + 10 * (e - 0.5)))
    for name, v, x in zip(
        ("plateau stress", "plateau end", "energy", "efficiency"), energy_figures(e, s), (1.0, 0.53, 0.5095, 0.7395)
    ):
        check(f"energy figures: {name}", v, x, 1e-4)
    half = e <= 0.5 + 1e-12
    check("energy figures: energy up to 50% strain", np.trapezoid(s[half], e[half]), 0.475, 1e-6)
    end, average = second_plateau_end(e, s)
    check("energy figures: second plateau end", end, 0.5, 1e-4)
    check("energy figures: average stress up to it", average, 0.95, 1e-4)
    t = np.linspace(0, 1, 101) ** 0.5
    check("curve error of a curve that is 10% too high", curve_error(1.1 * t, t), 0.1, 1e-9)
    check("shape error of the same curve", shape_error(1.1 * t, t), 0.0, 1e-9)


if __name__ == "__main__":
    a1()
    a2("--large" in sys.argv)
    a3()
    a4()
    a5()
    failed = [r["name"] for r in RESULTS if not r["ok"]]
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed")
    for name in failed:
        print("FAILED:", name)
    pathlib.Path("reference_run.json").write_text(json.dumps(RESULTS, indent=1))
    sys.exit(bool(failed))
