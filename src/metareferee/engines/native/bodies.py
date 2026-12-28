"""Track C for thick lattices in space: from the recipe to the bricks in solids.py, and back."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from metareferee import __version__
from metareferee.checks.printability import thinnest
from metareferee.core.cards_in import Material, Recipe
from metareferee.core.design import Design, Grid, Struts, Surface, cube
from metareferee.core.result import RawResult
from metareferee.engines.interface import Budget, CaseResult, Support
from metareferee.engines.native.engine import slow_start
from metareferee.engines.native.lattice import first_buckling, ready_to_buckle
from metareferee.engines.native.shells import _close
from metareferee.engines.native.solids import SolidCrush, SolidSettings, crush_solid
from metareferee.engines.native.walls import between_plates, open_sides
from metareferee.errors import RefereeError, UnsupportedError
from metareferee.geometry.bricks import BrickMesh, brick_mesh
from metareferee.geometry.raster import to_grid


def thinnest_part(design: Design) -> float:
    """Diameter of the thinnest strut, or thickness of the thinnest wall, in millimetres. A full block counts as a cell."""
    s = design.shape
    if isinstance(s, Struts):
        return 2 * float(s.radius_mm.min())
    if isinstance(s, Surface):
        return s.wall_mm
    solid = to_grid(design, 64).solid if not isinstance(s, Grid) else s.solid
    edges = np.diag(design.cell_mm)
    return min(thinnest(solid, edges / solid.shape, (True, True, True)), float(edges.min()))


def body_mesh(design: Design, across: float, rules: dict[str, Any]) -> BrickMesh:
    """Bricks for all cells of the test, turned so that the load runs along the third direction.

    across: bricks across the thinnest part. The recipe also limits their number along the cell. These limits are meant
    for the standard mesh, the last one of the recipe, and other meshes get them in proportion. The recipe can also put
    the block between two plates (support: plates), and let it end at the sides, like a printed sample (sides: open).
    An endless lattice of struts that could buckle gets the first buckling pattern as a small flaw.
    """
    load = np.abs(np.asarray(design.load_direction, float))
    axis = int(np.argmax(load))
    if np.delete(load, axis).max() > 1e-9 * load[axis]:
        raise UnsupportedError("The load must run along an edge of the cell.", source=design.name)
    share = across / rules["bricks_across_wall"][-1]
    fewest, most = (max(1, round(share * k)) for k in rules["bricks_along_cell"])
    side = float(np.diag(design.cell_mm).min())
    n = int(np.clip(np.ceil(across * side / thinnest_part(design) - 1e-9), fewest, most))
    order = np.roll(np.arange(3), 2 - axis)  # a turn, not a mirror image
    cells, cut = np.ones(3, int), np.zeros(3, bool)
    cells[order] = rules["cells"]
    if between_plates(rules):
        cut[order] = [open_sides(rules)] * 2 + [True]
    m = brick_mesh(design, n, tuple(cells.tolist()), tuple(cut.tolist()))
    nodes, pattern = m.nodes[:, order], rules["flaw"].get("buckling_share_of_wall", 0)
    if pattern and isinstance(design.shape, Struts) and not cut.any():
        free, seed = rules.get("side", "free") == "free", rules["flaw"]["seed"]
        nodes = nodes + pattern * thinnest_part(design) * ready_to_buckle(
            design, rules["cells"], nodes, below=rules["strain"], free_sides=free, seed=seed
        )
    return BrickMesh(
        nodes, m.bricks, m.shift[..., order], m.size[order], m.cut[:, order], m.skin,
        m.skin_shift[..., order],
    )  # fmt: skip


PORTION = 20000


def share_inside_bricks(shape: dict[str, np.ndarray]) -> float:
    """Share of the solid that lies inside of another part at the end of a test.

    A brick counts if its centre lies inside of another brick with which it shares no corner.
    """
    x, size, bricks, cell = shape["nodes_mm"], shape["size_mm"], shape["bricks"], shape["brick_shift"]
    corners = x[bricks] + cell * size
    centre = corners.mean(1)
    faces = np.array([[0, 4, 7, 3], [1, 2, 6, 5], [0, 1, 5, 4], [3, 7, 6, 2], [0, 3, 2, 1], [4, 5, 6, 7]])
    quad = corners[:, faces]
    middle, out = quad.mean(2), np.cross(quad[:, :, 2] - quad[:, :, 0], quad[:, :, 3] - quad[:, :, 1])
    volume = np.einsum("efi,efi->e", middle - centre[:, None], out) / 6
    # A few bricks can be stretched to many times their size, and each search looks as far as its largest brick. So bricks
    # of similar size are searched together, and the centres come in portions. Otherwise, the pairs would fill the memory.
    radius = np.linalg.norm(corners - centre[:, None], axis=2).max(1)
    level = np.maximum(np.ceil(np.log(radius / np.median(radius)) / np.log(1.5)), 0).astype(int)
    pairs = []
    for k in np.unique(level):
        some = np.flatnonzero(level == k)
        for begin in range(0, len(centre), PORTION):
            a, b, step = _close(centre[begin : begin + PORTION], centre[some], size, radius[some].max(), shape["ends"])
            a, b = a + begin, some[b]
            p = centre[a] - step * size
            inside = (np.einsum("nfi,nfi->nf", p[:, None] - middle[b], out[b]) < 0).all(1)
            pairs.append((a[inside], b[inside], np.rint(step[inside]).astype(int)))
    a, b, step = (np.concatenate(v) for v in zip(*pairs))
    same = bricks[a][:, :, None] == bricks[b][:, None]
    same &= (cell[a][:, :, None] == cell[b][:, None] + step[:, None, None]).all(-1)
    return float(volume[np.unique(a[~same.any((1, 2))])].sum() / volume.sum())


class SolidCrushing:
    """Any solid in space, filled with bricks: plastic or rubber-like material, self-contact and friction."""

    name = "solid-crush"
    version = __version__

    def supports(self, design: Design, recipe: Recipe) -> Support:
        if recipe.test != "crushing":
            return Support(False, "This engine only crushes cells.")
        if design.dim != 3:
            return Support(False, "This engine only knows solids in space.")
        if not all(design.periodic):
            return Support(False, "This engine needs a cell that repeats in every direction.")
        if not np.allclose(design.cell_mm, np.diag(np.diag(design.cell_mm))):
            return Support(False, "This engine needs a cell with right angles.")
        if open_sides(recipe.settings) and not between_plates(recipe.settings):
            return Support(False, "A block with open sides needs two plates.")
        if recipe.settings.get("plates", "glued") == "hinged":
            return Support(False, "In this engine, a solid is glued to the plates or only touches them.")
        return Support(True)

    def run(
        self, design: Design, recipe: Recipe, material: Material, budget: Budget | None = None, **options: Any
    ) -> RawResult:
        """Options replace single settings of the recipe, for example bricks=6 for more bricks across the wall."""
        from metareferee.core.fingerprint import exact_fingerprint

        began, code = time.perf_counter(), exact_fingerprint(design)
        result = RawResult(code, recipe.fingerprint, self.name, self.version, "unsupported", material=material.name)
        support = self.supports(design, recipe)
        if not support.ok:
            result.reason = support.reason
            return result
        rules = {**recipe.settings, **options}
        bricks, flaw = rules.pop("bricks", rules["bricks_across_wall"][-1]), rules["flaw"]
        ends = rules.get("plates", "glued")
        still = between_plates(rules) and (ends != "touching" or open_sides(rules))  # the block keeps its width
        settings = SolidSettings(
            strain=rules["strain"], speed=rules["speed"], friction=rules["friction"], damping=rules["damping"],
            side="fixed" if still else rules.get("side", "free"), seed=flaw["seed"], flaw=flaw["share_of_wall"],
            plates=ends, plate_friction=rules.get("plate_friction", rules["friction"]),
        )  # fmt: skip
        kept = ("cells", "strain", "speed", "friction", "damping", "side", "flaw", "bricks_along_cell",
                "swings_before_buckling", "support", "sides", "plates", "plate_friction")  # fmt: skip
        result.settings = {k: rules[k] for k in kept if k in rules} | {"bricks": bricks, "program": "solids.c"}
        try:
            thick, mesh = thinnest_part(design), body_mesh(design, bricks, rules)
            edge = float(np.cbrt(np.median(mesh.volumes)))
            facts = {
                "solid_share": float(mesh.volumes.sum() / mesh.size.prod()),
                "bricks": len(mesh.bricks),
                "brick_mm": edge,
                "bricks_across_wall": thick / edge,
            }
            if isinstance(design.shape, Struts) and rules.get("swings_before_buckling"):
                free, seed = settings.side == "free", flaw["seed"]
                facts |= first_buckling(design, rules["cells"], material, free_sides=free, seed=seed)[3]
            crush = SolidCrush(mesh, thick, material, settings, slow_start(facts, rules))
            r = crush.run(budget.seconds if budget else None)
        except (RefereeError, np.linalg.LinAlgError) as problem:
            result.outcome, result.reason = "failed", getattr(problem, "problem", str(problem))
            return result
        result.outcome, result.reason, result.history = r.outcome, r.reason, r.history
        result.health = {**facts, **r.health, "added_mass_share": crush.most_added}
        result.final_shape = r.shape
        result.steps, result.seconds = r.steps, time.perf_counter() - began
        return result

    def self_test(self) -> list[CaseResult]:
        """Full blocks of plastic and of rubber, for which exact answers exist."""
        block = brick_mesh(Design("block", Grid(np.ones((3, 3, 3), bool)), cube(1.0, 3)), 3)
        plastic, rubber = Material.load("house-plastic-1"), Material.load("house-rubber-1")
        h = crush_solid(block, 0.1, plastic, strain=0.3, side="free", flaw=0.0).history
        true, bent = h["stress_MPa"] / ((1 + h["side_strain"]) * (1 + h["side_strain_2"])), -np.log(1 - h["strain"])
        table = np.array(plastic.hardening)
        at = 0.2
        found = float(np.interp(at, bent, true))
        exact = float(np.interp(at - found / plastic.small_strain[0], table[:, 1], table[:, 0]))
        out = [CaseResult("block of plastic: true stress at a true strain of 0.2", found, exact, 0.002)]
        h = crush_solid(block, 0.1, rubber, strain=0.3, side="fixed", flaw=0.0).history
        w = 0.75
        slope = 2 * (rubber.c1_MPa + 2 * rubber.c2_MPa * (w * w - 1)) * w
        exact = -(slope - 2 * rubber.c1_MPa / w + rubber.bulk_MPa * (w - 1))
        out.append(CaseResult("block of rubber between rigid sides: stress at 25% strain",
                              float(np.interp(1 - w, h["strain"], h["stress_MPa"])), exact, 0.002))  # fmt: skip
        return out
