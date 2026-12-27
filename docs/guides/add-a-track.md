# Add a new kind of test

A test of MetaReferee is called a **track**. Each track answers one question about a design, by fixed rules, and always in the same way. This guide builds a small new track from the first idea to a finished card. You need to know a little Python.

## 1. Ask one question that has one number as its answer

Our example asks: **how evenly does a lattice carry load?** Pull at a lattice in every possible direction, and note how stiff it is. Divide the largest value by the smallest one. A result of 1 means that the lattice is equally stiff in all directions. A result of 10 means that it has a weak side.

A good question for a track passes four checks:

- **Somebody needs the answer.** An evenly stiff core is useful when nobody knows from where the load will come.
- **One number is enough**, and it is clear whether a large or a small one is better.
- **The rules do not favour one family of designs.** Think of the designs that you like least, and ask whether they get a fair chance.
- **There is a case with a known answer.** Without one, nobody can find out whether the program is right.

## 2. Write down the rules

All settings of a test stand in a small file, the **recipe**. Its name, its version and its settings are part of every card. If somebody changes a single setting, the card shows it.

```python
from pathlib import Path

RULES = """
schema: metareferee/recipe/1
name: even-stiffness
track: X
version: "0.1"
status: experimental
test: stiffness
summary: Largest stiffness of a lattice in any direction, divided by the smallest one.
materials: [unit-elastic]
settings:
  directions: 2000   # directions in which the lattice is pulled
  seed: 1            # they are drawn at random, but always the same ones
quality_limits:
  numerical: 0.10    # above this uncertainty, the card says "unresolved"
"""
Path("even-stiffness.yaml").write_text(RULES)
```

## 3. Calculate the number

The referee already knows how to find the stiffness of a lattice. So our function only has to look at it from all sides.

```python
import numpy as np


def evenness(stiffness_MPa, directions=2000, seed=1):
    """Largest stiffness in any direction, divided by the smallest one. A value of 1 is perfectly even."""
    n = np.random.default_rng(seed).normal(size=(directions, 3))
    n = np.concatenate([np.eye(3), np.ones((1, 3)), n])  # the edges and the diagonal of the cell always take part
    x, y, z = (n / np.linalg.norm(n, axis=1)[:, None]).T
    pull = np.stack([x * x, y * y, z * z, y * z, x * z, x * y], axis=1)  # a pull of 1 MPa along each direction
    stretch = np.einsum("ni,ij,nj->n", pull, np.linalg.inv(stiffness_MPa), pull)
    return float(stretch.max() / stretch.min())
```

## 4. Fill in a card

A track is a function that takes a design and returns a **card** together with the raw results. The card is the document that people see. Its verdict is one of four words:

| Verdict | Meaning |
| --- | --- |
| `scored` | There is a result, and it is certain enough |
| `rejected` | A check failed before the test, for example because the lattice falls into two pieces |
| `unresolved` | There is a result, but the doubt about it is too large |
| `failed` | No program gave a result |

```python
from metareferee.cards.card import Card
from metareferee.checks import check_design
from metareferee.core.cards_in import Material, Recipe
from metareferee.tracks import run_track


def run_evenness(design, quick=False):
    recipe = Recipe.load("even-stiffness.yaml")
    report = check_design(design)  # one piece? carries load? repeats without gaps?
    card = Card.begin(design, recipe, Material.load(recipe.materials[0]), report, None)
    if not report.ok:
        return card, []
    stiff, raw = run_track("L", design, quick=quick)  # beams and small cubes, two separate methods
    for r in raw:
        card.add_engine(r)
    card.uncertainty = dict(stiff.uncertainty)
    if stiff.verdict != "scored":
        card.verdict, card.reasons = stiff.verdict, list(stiff.reasons)
        return card, raw
    value = evenness(stiff.results["stiffness_MPa"], **recipe.settings)
    card.results = {"stiffest_over_softest_direction": value}
    if card.uncertainty["numerical"] > recipe.quality_limits["numerical"]:
        card.verdict = "unresolved"
        card.reasons.append("The stiffness is not certain enough for this comparison.")
    return card, raw
```

## 5. Prove that it is right

Look for a case that can be solved on paper. The octet lattice is such a case. If its struts are very thin, each of them only becomes longer or shorter. The theory then says that the lattice is 1.8 times as stiff along the diagonal of the cell as along its edges. The program must find this number.

```python
from metareferee.geometry.library import textbook

card, _ = run_evenness(textbook("octet", density=0.01, cell_mm=10.0), quick=True)
found = card.results["stiffest_over_softest_direction"]
print(card.verdict, round(found, 2))
assert abs(found - 1.8) < 0.02
```

One case is not enough. Add at least one where the answer is something else, one that must be rejected, and one that is only just possible. Then plant an error in your own function, for example a plus instead of a minus, and see whether your tests notice it.

## 6. Bring it into the project

1. Put the recipe into `src/metareferee/data/recipes`, and the function into a file of its own in `src/metareferee/tracks`.
2. Add one line to the table `TRACKS` in `src/metareferee/tracks/__init__.py`. Then `metareferee score design.json --track X` works.
3. Put your exact cases into a file in `tests`.
4. Describe the test in [design.md](../design.md): the question, the rules, the reason for each rule, and what the test does not know.
5. Open a pull request. [CONTRIBUTING.md](../../CONTRIBUTING.md) explains how.

A new track always begins as **experimental**. Its rules may still change, and nobody should build a ranking on it. It becomes a **candidate** when two separate methods agree, a published result has been matched, and two outside groups have commented. At the end, it is **frozen**: from then on, its rules never change again, because a comparison over years needs the same test every year. [GOVERNANCE.md](../../GOVERNANCE.md) says who decides this.
