"""The idea of MetaReferee in one small file: is a lattice stiff for its weight?

This program reads nothing and installs nothing. It needs only Python and NumPy. It shows the four steps of the real
package in their simplest form: describe a lattice, check it, calculate its stiffness, and compare it with a limit that
no material can exceed. Read it from top to bottom, then change the lattices at the end.

    python examples/referee_in_200_lines.py

The full package does the same with many more checks, with a second method, and with an honest uncertainty.
"""

import numpy as np

STIFFNESS, POISSON = 1.0, 0.3  # of the solid material; a stiffness of 1 makes every result a share of the solid's

# ---- step 1: describe a lattice -----------------------------------------
# A lattice is a small cell that repeats in all directions, like a tile. The cell is a cube with edges of length 1.
# Joints are points in the cell. A strut joins two of them. Its end may lie in a neighbouring cell.


def struts_between_neighbours(joints, distance):
    """All struts of one length: rows with the first joint, the second joint, and the cell of the second joint."""
    joints, found = np.array(joints, float), []
    cells = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    for i, first in enumerate(joints):
        for j, second in enumerate(joints):
            for cell in cells:
                length = np.linalg.norm(second + cell - first)
                if abs(length - distance) < 1e-6 and (j, i, tuple(-c for c in np.array(cell))) not in found:
                    found.append((i, j, cell))
    return joints, found


# ---- step 2: check it ---------------------------------------------------


def is_one_piece(joints, struts):
    """Does the lattice hang together in every direction, or does it fall into separate parts?

    Three copies of the cell are placed side by side in every direction. If all joints of this block can be reached
    from one of them, the lattice is one piece.
    """
    n, block = len(joints), 3

    def number(j, cell):
        return j + n * (cell[0] % block * block**2 + cell[1] % block * block + cell[2] % block)

    label = list(range(n * block**3))

    def root(k):
        while label[k] != k:
            k = label[k]
        return k

    for a in range(block):
        for b in range(block):
            for c in range(block):
                for i, j, cell in struts:
                    first, second = number(i, (a, b, c)), number(j, (a + cell[0], b + cell[1], c + cell[2]))
                    label[root(first)] = root(second)
    return len({root(k) for k in range(len(label))}) == 1


# ---- step 3: calculate the stiffness ------------------------------------
# Every strut is a round beam. It resists being stretched, bent and twisted. Its two ends can move and turn, which
# makes twelve numbers per strut. A matrix with 12 x 12 entries says how large the forces for these movements are.


def beam_matrix(vector, radius):
    length = np.linalg.norm(vector)
    along = vector / length
    side = np.cross(along, [0, 0, 1] if abs(along[2]) < 0.9 else [1, 0, 0])
    side = side / np.linalg.norm(side)
    third = np.cross(along, side)
    area, bend = np.pi * radius**2, np.pi * radius**4 / 4
    shear = STIFFNESS / (2 + 2 * POISSON)
    k = np.zeros((12, 12))

    def add(amount, row):  # energy = amount / 2 * (row . movement)^2
        k[:] += amount * np.outer(row, row)

    zero = np.zeros(3)
    add(STIFFNESS * area / length, np.concatenate([-along, zero, along, zero]))  # stretching
    add(shear * 2 * bend / length, np.concatenate([zero, -along, zero, along]))  # twisting
    for sideways, axis in ((side, third), (third, -side)):  # bending in two directions
        # turning of both ends, measured from the straight line between them
        first = np.concatenate([sideways / length, axis, -sideways / length, zero])
        second = np.concatenate([sideways / length, zero, -sideways / length, axis])
        add(STIFFNESS * bend / length, first - second)
        add(3 * STIFFNESS * bend / length, first + second)
    return k


def stiffness(joints, struts, radius):
    """Average stiffness matrix of the lattice (6 x 6).

    Six kinds of small strain are applied to the whole lattice, one after the other. The joints then move until all
    forces are in balance. The energy that is left in the struts gives the stiffness.
    """
    size = 6 * len(joints)
    whole = np.zeros((size, size))
    strains = np.zeros((6, 3, 3))
    for n, (a, b) in enumerate([(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]):
        strains[n, a, b] += 0.5
        strains[n, b, a] += 0.5
    parts, load = [], np.zeros((size, 6))
    for i, j, cell in struts:
        vector = joints[j] + cell - joints[i]
        k = beam_matrix(vector, radius)
        places = np.concatenate([6 * i + np.arange(6), 6 * j + np.arange(6)])
        np.add.at(whole, (places[:, None], places[None, :]), k)
        # the far end follows the average strain, the near end stays: this is the movement before the joints react
        movement = np.zeros((12, 6))
        movement[6:9] = (strains @ vector).T
        np.add.at(load, places, -k @ movement)
        parts.append((k, places, movement))
    answer = np.linalg.pinv(whole, rcond=1e-10) @ load  # the lattice as a whole may float, hence "pinv"
    c = np.zeros((6, 6))
    for k, places, movement in parts:
        total = movement + answer[places]
        c += total.T @ k @ total
    return c  # the cell has the volume 1


# ---- step 4: compare with the limit -------------------------------------


def average_stiffness(c):
    """One number for all directions: the mean of an upper and a lower estimate (Voigt, Reuss and Hill)."""
    s = np.linalg.pinv(c)
    bulk = (c[:3, :3].sum() / 9 + 1 / s[:3, :3].sum()) / 2
    own, mixed = np.trace(c[:3, :3]), c[0, 1] + c[0, 2] + c[1, 2]
    upper = (own - mixed) / 15 + np.trace(c[3:, 3:]) / 5
    lower = 15 / (4 * np.trace(s[:3, :3]) - 4 * (s[0, 1] + s[0, 2] + s[1, 2]) + 3 * np.trace(s[3:, 3:]))
    shear = (upper + lower) / 2
    return 9 * bulk * shear / (3 * bulk + shear)


def highest_possible(density):
    """No material with equal stiffness in all directions can be stiffer (Hashin and Shtrikman, 1963)."""
    k, g = STIFFNESS / (3 - 6 * POISSON), STIFFNESS / (2 + 2 * POISSON)
    bulk = 4 * g * k * density / (4 * g + 3 * k * (1 - density))
    shear = g * density * (9 * k + 8 * g) / (20 * g + 15 * k - 6 * (k + 2 * g) * density)
    return 9 * bulk * shear / (3 * bulk + shear)


def referee(name, joints, struts, density):
    """All four steps for one lattice."""
    joints = np.array(joints, float)
    total_length = sum(np.linalg.norm(joints[j] + cell - joints[i]) for i, j, cell in struts)
    radius = np.sqrt(density / (np.pi * total_length))  # overlap of the struts at the joints is ignored
    if not is_one_piece(joints, struts):
        print(f"{name:28s} REJECTED: the lattice falls into separate parts")
        return None
    share = average_stiffness(stiffness(joints, struts, radius)) / highest_possible(density)
    print(f"{name:28s} {len(struts):3d} struts, radius {radius:.4f}, reaches {share:6.1%} of the possible stiffness")
    return share


if __name__ == "__main__":
    corner_and_centre = [(0, 0, 0), (0.5, 0.5, 0.5)]
    faces = [(0, 0, 0), (0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)]
    print("Lattices in which 5% of the space is solid:")
    referee("simple cubic", *struts_between_neighbours([(0, 0, 0)], 1.0), 0.05)
    diagonals = struts_between_neighbours(corner_and_centre, 0.75**0.5)
    edges = struts_between_neighbours([(0, 0, 0)], 1.0)
    referee("body-centred", *diagonals, 0.05)
    referee("body-centred with edges", corner_and_centre, diagonals[1] + edges[1], 0.05)
    referee("octet", *struts_between_neighbours(faces, 0.5**0.5), 0.05)
    referee("two cubic lattices", *struts_between_neighbours(corner_and_centre, 1.0), 0.05)
    print("The last one looks like a lattice, but its two halves never touch. This is why the check comes first.")
