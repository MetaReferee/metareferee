"""Random lattices of struts in space, for data sets and for tests.

One eighth of a cell is drawn at random, and its mirror images fill the rest. So every lattice repeats along all edges.
The same family and number always give the same lattice. A lattice is only accepted if it is one piece that carries load
in all directions, if no strut ends in the air or runs through another one, and if its struts are slender.
"""

from __future__ import annotations

import itertools

import numpy as np

from metareferee.core.design import Design, Struts, cube, struts_from_list
from metareferee.errors import DesignError, UnsupportedError
from metareferee.geometry.struts import clearance, degrees, normalise, radius_for_density, strut_pieces

TRUSS_FAMILIES = {"mirrored": 1, "cubic": 6}
"""Name of the family: how often the eighth is used. A cubic lattice behaves in the same way along all three edges."""
DENSITY = (0.03, 0.12)
"""Share of solid, counted without correcting for the pieces of struts that lie inside of each other at a joint."""
SHORTEST = 4.5
"""Length of the shortest strut, in diameters. A shorter one is no beam any more."""
SHARPEST = 30.0
"""Smallest angle between two struts at a joint, in degrees. Below it, they would melt together along their length."""
STRUTS = (6, 120)
"""Smallest and largest number of struts in a cell."""


Links = list[tuple[int, int]]


def _eighth(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, Links]:
    """Some joints in a cube with the edge length 1, and struts between them that keep everything together.

    Each joint has a place: 0 and 2 are the two ends of an edge of the cube, and 1 is somewhere in the middle.
    """
    places = np.array(list(itertools.product((0, 1, 2), repeat=3)))
    chosen = places[rng.choice(len(places), rng.integers(3, 8), replace=False)]
    joints = np.where(chosen == 1, rng.uniform(0.3, 0.7, chosen.shape), chosen / 2)
    far = np.linalg.norm(joints[:, None] - joints[None], axis=-1) * rng.uniform(1, 1.6, (len(joints),) * 2)
    far, rows, tied = far + far.T, [], [{k} for k in range(len(joints))]
    pairs = sorted(itertools.combinations(range(len(joints)), 2), key=lambda p: far[p])
    spare = int(rng.integers(0, 4))  # struts more than needed to keep the piece together
    for i, j in pairs:
        if tied[i] is not tied[j]:
            tied[i] |= tied[j]
            for k in tied[j]:
                tied[k] = tied[i]
        elif spare == 0:
            continue
        else:
            spare -= 1
        rows.append((i, j))
    return chosen, joints, rows


def pattern(places: np.ndarray, rows: Links, ways: int) -> str:
    """A name for the way in which the joints are linked. Mirrored and turned lattices of one kind share it.

    Two lattices with the same name differ only in the exact position of their joints and in the thickness of their
    struts, so they must never stand on both sides of a division into training and test.
    """
    names = []
    for order in ((0, 1, 2), (1, 0, 2)) if ways == 1 else itertools.permutations(range(3)):
        for turned in itertools.product((False, True), repeat=3):
            code = np.where(turned, 2 - places, places)[:, order] @ [9, 3, 1]
            names.append(sorted(tuple(sorted((int(code[i]), int(code[j])))) for i, j in rows))
    return " ".join(f"{i}-{j}" for i, j in min(names))


def _whole(joints: np.ndarray, rows: Links, ways: int) -> Struts:
    """The eighth and all of its mirror images. For a cubic lattice, the three edges also change places."""
    nodes: list[np.ndarray] = []
    struts: list[tuple[int, int, tuple[int, ...]]] = []
    for order in list(itertools.permutations(range(3)))[:ways]:
        for sign in itertools.product((1, -1), repeat=3):
            struts += [(i + len(nodes), j + len(nodes), (0, 0, 0)) for i, j in rows]
            nodes += list(joints[:, order] / 2 * sign)
    return normalise(struts_from_list(np.array(nodes), struts, 1.0))


def sharpest_angle(s: Struts, cell_mm: np.ndarray) -> float:
    """Smallest angle between two struts that meet at a joint, in degrees."""
    v = s.vectors_mm(cell_mm)
    v /= np.linalg.norm(v, axis=1)[:, None]
    node, way = np.concatenate([s.start, s.end]), np.concatenate([v, -v])
    best = 180.0
    for k in range(len(s.nodes_fraction)):
        some = way[node == k]
        cosine = (some @ some.T)[np.triu_indices(len(some), 1)]
        if len(cosine):
            best = min(best, float(np.degrees(np.arccos(np.clip(cosine.max(), -1, 1)))))
    return best


def _usable(s: Struts, cell_mm: np.ndarray, density: float) -> Struts | None:
    """The lattice with struts of the right thickness, or nothing if it breaks one of the rules."""
    if not STRUTS[0] <= len(s.start) <= STRUTS[1] or degrees(s).min() < 2:
        return None
    found = strut_pieces(s)
    if found.count != 1 or not all(found.endless(0, d) for d in range(3)):
        return None
    radius = radius_for_density(s, cell_mm, density)
    if np.linalg.norm(s.vectors_mm(cell_mm), axis=1).min() < SHORTEST * 2 * radius:
        return None
    s = Struts(s.nodes_fraction, s.start, s.end, s.shift, np.full(len(s.start), radius))
    if sharpest_angle(s, cell_mm) < SHARPEST or clearance(s, cell_mm) < radius:
        return None
    return s


def truss_cell(family: str, number: int, cell_mm: float = 10.0) -> Design:
    """Lattice with a number from one of the families. The load runs along the third direction."""
    if family not in TRUSS_FAMILIES:
        raise UnsupportedError(
            f"There is no family of trusses called '{family}'.", advice=f"Known: {', '.join(TRUSS_FAMILIES)}."
        )
    rng, cell = np.random.default_rng([20261227, list(TRUSS_FAMILIES).index(family), number]), cube(cell_mm)
    for tries in range(100_000):
        if tries % 1000 == 0:  # light lattices pass the rules more often, so the same density is wanted many times
            density = float(rng.uniform(*DENSITY))
        places, joints, rows = _eighth(rng)
        try:
            s = _usable(_whole(joints, rows, TRUSS_FAMILIES[family]), cell, density)
        except DesignError:
            continue
        if s is not None:
            origin = {"method": f"trusses {family}", "version": "1", "licence": "CC0-1.0", "seed": number,
                      "tries": tries + 1, "pattern": pattern(places, rows, TRUSS_FAMILIES[family])}  # fmt: skip
            return Design(f"{family} truss {number}", s, cell, load_direction=(0.0, 0.0, 1.0), origin=origin)
    raise UnsupportedError(f"No usable lattice was found for the family '{family}' and the number {number}.")
