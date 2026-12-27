# MR-Truss: lattices of struts in space and how they behave when they are crushed

**In preparation.** Computers of GitHub have been calculating 5,000 lattices since 27 December 2026. This page already explains the data set. The files will follow when all calculations are complete.

A strut lattice looks like a tiny scaffold: round struts meet at joints, and one cell repeats in all directions. Such lattices are printed as light cores, as shock absorbers and as implants. This data set will hold about 5,000 random ones. For each lattice, it gives the stiffness in all directions and the curve of a virtual crushing test. All tests follow the same rules, so they can be compared with each other.

| | |
| --- | --- |
| Version | 0.1, December 2026 |
| Licence | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). You may use it for every purpose, also a commercial one, if you name the source. |
| Name to cite | MetaReferee contributors, *MR-Truss*, version 0.1, https://github.com/MetaReferee/metareferee |
| Made with | MetaReferee 0.1.0.dev4 on the free computers of GitHub |

**Please read this first.** The curves come from a quick test that treats each strut as a chain of beams. [Our study](../../studies/strut_joints) compared such curves with a much finer calculation: they are wrong by 6% to 25%. This is good enough to train a program and to look for promising lattices. It is not good enough to decide between two lattices that are close to each other.

## The files

| File | Contents |
| --- | --- |
| `house-plastic-1.npz` | All lattices with their stiffness and their curves, for one hard plastic |
| `split.json` | Which lattices may be used for training, for tuning and for testing |

```python
import numpy as np

data = np.load("datasets/mr_truss/house-plastic-1.npz", allow_pickle=False)
k = 0  # the first lattice
joints = data["joints"][data["first_joint"][k] : data["first_joint"][k + 1]]  # positions, as shares of the cell
struts = data["struts"][data["first_strut"][k] : data["first_strut"][k + 1]]  # from, to, and the cell in which it ends
strain, stress = data["strain"], data["stress_MPa"][k]
print(len(joints), "joints,", len(struts), "struts, diameter", data["diameter"][k], "of the cell")
```

| Name | Meaning |
| --- | --- |
| `family`, `number` | The name of the lattice. `metareferee.geometry.trusses.truss_cell(family, number)` draws it again. |
| `pattern` | Which joints are linked. Two lattices with the same pattern differ only in the exact position of their joints and in the thickness of their struts. |
| `joints`, `first_joint` | Positions of all joints of all lattices, one list after the other, and where each lattice begins |
| `struts`, `first_strut` | Each row holds five whole numbers: the first joint, the second joint, and how many cells further on the second joint lies in the three directions |
| `diameter` | Thickness of all struts, as a share of the width of the cell |
| `stiffness_MPa` | The 21 numbers of the stiffness matrix, row by row from the diagonal on. They come from beams that do not yield. |
| `numbers` | 30 quick numbers that a computer finds in less than a second, such as the stiffness along the load, the stress in the struts and the stress at which the lattice buckles. [struts.py](../../src/metareferee/guess/struts.py) lists them. |
| `strain`, `stress_MPa` | 101 values from 0 to 50% compression, and force divided by the full area of the cell |
| `side_strain` | How much the block became wider (positive) or narrower (negative) in the two other directions |
| `buckling_strain`, `buckling_MPa` | When a perfect elastic lattice would begin to buckle |
| `jumps`, `jump_share` | How often the lattice snapped from one shape into another, and during which share of the test |
| `lost_by_speed`, `times_slower` | How much too high the stress is because the test has a speed, and how much more slowly the test was repeated for this reason |
| `energy_account_error`, `motion_energy_share`, `overlap_share`, `elements`, `seconds` | Checks of the calculation, its size and its time |

## Where the lattices come from

One eighth of a cell is drawn at random: three to seven joints, and enough struts to hold them together. Mirror images fill the other seven eighths. So the lattice repeats in all directions.

| Family | How it is drawn |
| --- | --- |
| `mirrored` | The eighth and its mirror images. The lattice can behave differently along its three edges. |
| `cubic` | The three edges also change places, so the lattice behaves in the same way along each of them |

A lattice is only accepted if it is one piece that carries load in all directions, if no strut ends in the air or runs through another one, if all struts are at least 4.5 diameters long, and if neighbouring struts meet at more than 30 degrees. Its solid share lies between 3% and 12%. [trusses.py](../../src/metareferee/geometry/trusses.py) holds the exact rules.

<!-- facts -->
A table with the facts about both families will follow.
<!-- end -->

## The test

The recipe is [`crush-struts-3d-data`](../../src/metareferee/data/recipes/crush-struts-3d-data.yaml): a block of 2 × 2 × 2 cells of a hard plastic is pressed by 50% of its height, slowly and between the same blocks on all sides. The struts can bend, yield, buckle, touch and rub. It is the official recipe with one mesh instead of two.

<!-- errors -->
A table will tell how far the curves lie from those of the official recipe.
<!-- end -->

## Training, tuning and testing

Lattices with the same pattern behave alike, so they always stand on the same side. A tenth of each family is kept for tuning and a tenth for testing.

## What to be careful about

- **These are calculations and not measurements,** and quick ones, as said above. The plastic is a simple law without the influence of speed, layers of a print or damage.
- **One material only.**
- **Small and random.** Really good designs are rare among random lattices.

## Make it again

```bash
python datasets/mr_truss/generate.py run --part 1/80 --each 2500 >> lines.txt     # one of 80 parts
python datasets/mr_truss/generate.py collect lines.txt datasets/mr_truss          # put all parts together
```
