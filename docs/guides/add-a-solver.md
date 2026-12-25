# Connect another solver

MetaReferee trusts no single solver, not even its own ones. If you have a simulation program, you can connect it in about a hundred lines. Every result can then be checked against your program, and your program can prove itself with the reference cases.

## The three functions

A solver is a class with a name, a version and three functions:

| Function | What it does |
| --- | --- |
| `supports(design, recipe)` | Says whether the solver can do this job, and why not |
| `run(design, recipe, material, budget, **options)` | Does the job and returns a `RawResult`. It never raises an error for a failed simulation, but reports the outcome. |
| `self_test()` | Calculates reference cases with known answers |

## A complete example

This small solver uses a rule of thumb: the stiffness of a lattice that carries load by stretching is one third of its density. It is not a good solver, but it is a complete one.

```python
import numpy as np

from metareferee.core.design import Struts
from metareferee.core.fingerprint import exact_fingerprint
from metareferee.core.result import RawResult
from metareferee.engines.interface import CaseResult, Support
from metareferee.geometry.struts import relative_density


class RuleOfThumb:
    name = "rule-of-thumb"
    version = "1.0"

    def supports(self, design, recipe):
        if recipe.test != "stiffness":
            return Support(False, "This solver only estimates stiffness.")
        if not isinstance(design.shape, Struts) or design.dim != 3:
            return Support(False, "This solver needs struts in space.")
        return Support(True)

    def run(self, design, recipe, material, budget=None, **options):
        result = RawResult(
            exact_fingerprint(design),
            recipe.fingerprint,
            self.name,
            self.version,
            "unsupported",
            material=material.name,
        )
        support = self.supports(design, recipe)
        if not support.ok:
            result.reason = support.reason
            return result
        youngs, _ = material.small_strain
        stiffness = youngs * relative_density(design.shape, design.cell_mm) / 3
        c = np.diag([stiffness] * 3 + [stiffness / 4] * 3)
        result.outcome, result.stiffness_MPa = "completed", c
        return result

    def self_test(self):
        return [CaseResult("simple cubic: stiffness / density", 1 / 3, 1 / 3, 1e-9)]
```

## Make it known

Add an entry point to the `pyproject.toml` of your own package. MetaReferee finds it after installation.

```toml
[project.entry-points."metareferee.engines"]
rule-of-thumb = "my_package:RuleOfThumb"
```

```bash
metareferee selftest rule-of-thumb
```

## Compare your program with ours

You can compare results without writing any plug-in. The study [plane_calibration](../../studies/plane_calibration) crushed 20 plane cells with two separate programs. Its file [round_3_curves.csv](../../studies/plane_calibration/results/round_3_curves.csv) holds all curves. This short script gives you one of the cells, with the same mesh and the same small flaw that both programs used:

```python
import numpy as np

from metareferee.core.cards_in import Material, Recipe
from metareferee.engines.native.engine import cell_mesh
from metareferee.geometry.library import random_cell

design = random_cell(103)  # design.shape.solid holds the cell as a table of 96 x 96 pixels
rules = Recipe.load("crush-cell-2d").settings | {"cells": [1, 1]}
material = Material.load("house-plastic-1")  # material.hardening is its table of true stress and plastic strain
mesh, facts = cell_mesh(design, rules, 4, material)
np.savez("cell_103.npz", corners=mesh.corners)  # the four corners of each element
print(facts["elements"])
```

The rules of the test are in [section 7 of the design document](../design.md). Please tell us if your curves differ from ours. An error that somebody finds helps us more than praise.

## Rules for engines

1. **Never change the design.** An engine may cut it into elements, but it may not move joints or thicken struts.
2. **Never guess.** If a job is not possible, return "unsupported" with the reason. If a simulation breaks off, return "stopped_early" together with the part of the curve before that point.
3. **Report the health of the run.** For crushing, this means at least the energy account, the smallest contact gap and the number of elements.
4. **Keep the licence apart.** A solver under the GPL belongs into a package of its own and should run in a separate process. The [plug-in for fedoo](../../plugins/metareferee-engine-fedoo) shows how.

A crushing engine returns a `history` with the arrays `strain` and `stress_MPa`. Stress and strain refer to the original size, and compression counts as positive.
