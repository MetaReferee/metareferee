# A second engine for MetaReferee, based on fedoo

MetaReferee asks two separate programs for every crushing result. Its own engine follows the motion of a cell in tiny time steps. This plug-in adds the other way: it finds the balance of all forces, one load step after the other. It uses [fedoo](https://github.com/3MAH/fedoo), a finite element library by other authors.

Both engines use the same mesh and the same material table. They share no code for elements, materials, contact or friction.

The plug-in crushes plane cells, and lattices in space that are filled with small bricks. A plane cell takes from minutes to hours. In space, a single cell with a few thousand bricks takes from some minutes to several hours. A block of 2 × 2 × 2 cells, as in the official test, would take days. So the referee does not ask the second engine by itself there. This is how you ask it:

```python
from metareferee.core.cards_in import Material, Recipe
from metareferee.engines.interface import get_engine
from metareferee.geometry.library import textbook

design = textbook("simple-cubic", density=0.2, cell_mm=10.0)
recipe, plastic = Recipe.load("crush-solids-3d"), Material.load("house-plastic-1")
for name in ("solid-crush", "fedoo-crush"):
    r = get_engine(name).run(design, recipe, plastic, cells=[1, 1, 1], bricks=3)
    print(name, r.outcome, r.history["stress_MPa"].max())
```

## Licence

fedoo is under the GNU General Public License 3, and so is this folder. The main package of MetaReferee is under the Apache License 2.0. It contains nothing from this folder and works without it. fedoo always runs as a separate process.

## Installation

```bash
pip install .                    # the plug-in itself, in the environment of MetaReferee
pip install ".[solver]"          # also fedoo and the packages that it needs
```

fedoo can also live in an environment of its own. Tell the plug-in where to find it:

```bash
export METAREFEREE_FEDOO_PYTHON=/path/to/that/environment/bin/python
metareferee selftest fedoo-crush
```

From then on, `metareferee score --track C` uses both engines automatically.

## What this plug-in adds to fedoo 1.3.0

- **Yield limit for the true stress.** fedoo applies the stiffness and the yield limit to the Kirchhoff stress, which is the true stress times the change of volume. Material tables, and the program Abaqus, use the true stress. For a plastic block that is squeezed by 20% with free sides, the difference is 1.9%. This also explained most of an open difference between our first trial program and fedoo.
- **A stress that stays level in strong shear.** When a piece of material turns, its stress has to turn with it, and there are several rules for this. The preset rule of fedoo adds up elastic and plastic parts of the logarithmic strain. If one element is sheared by 200%, its shear stress then falls by 3% although the material does not become weaker, and the stress sideways becomes four times too high. Walls of dense cells fail in narrow shear bands, so this matters. The plug-in chooses the rule of Jaumann, which fedoo also offers.
- **Contact with neighbouring copies.** A cell in a repeating lattice can touch its neighbours. fedoo only looks for contact within the cell. An earlier version of this plug-in missed some of these contacts near the border of the cell, see [ERRORS.md](../../project/ERRORS.md). Every node of the outline is now compared with every edge in all nine positions. In space, every node meets every triangle in all 27 positions, and every pair of edges appears exactly once.
- **Outlines that cross the cell border.** Elements may reach into the neighbouring cell.
- **A rubber law.** The stress follows from the stored energy of the material `house-rubber-1`. A squeezed block of this rubber gives the exact answer in all six digits. The law also gave our [first comparison with a measured test](../../studies/holes_in_rubber).
- **Rigid plates.** The upper and the lower edge can be held by two plates, as in a testing machine. With an empty strip beside it, a whole sample with free sides can be pressed.
- **A barrier against elements that turn inside out.** fedoo averages the change of volume over each element, because a plastic solid would become too stiff otherwise. In places of strong squeezing, one corner of an element can then shrink to nothing, and the calculation stops. A barrier now holds every corner that has lost 80% of its area. The card states how much energy it takes. Before this addition, most cells with thick walls stopped at a strain of 4% to 25%.
- **No damping by default.** Artificial damping makes the search for balance easier, but it also delays the buckling of thin walls. An earlier version of this plug-in used it, and the first peak of a re-entrant cell became three times too high. Now the first run has no damping. If it finds no balance at some point, a second run with weak damping adds the rest of the curve. This only happens if both runs differ by less than 5% where they are joined, and the card says at which strain that is.

## Known limits

- In space, only a block that repeats in every direction is possible, and the barrier against flat corners is missing.
- Between plates, a run stops as soon as a wall inside the cell reaches a plate, because this contact is still missing. The card says so.
- The search for balance can still stop early when many walls snap or rub at the same time. The card then says how far the run came.
