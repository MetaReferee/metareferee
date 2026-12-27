# MR-Truss: lattices of struts in space and how they behave when they are crushed

A strut lattice looks like a tiny scaffold: round struts meet at joints, and one cell repeats in all directions. Such lattices are printed as light cores, as shock absorbers and as implants. This data set holds 4,766 random ones. For each lattice, it gives the stiffness in all directions and the curve of a virtual crushing test. All tests follow the same rules, so they can be compared with each other.

| | |
| --- | --- |
| Version | 0.1, December 2026 |
| Licence | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). You may use it for every purpose, also a commercial one, if you name the source. |
| Name to cite | MetaReferee contributors, *MR-Truss*, version 0.1, https://github.com/MetaReferee/metareferee |
| Made with | MetaReferee 0.1.0.dev4 on the free computers of GitHub, in 257 hours of computing time |

**Version 0.1 has a known error. A new version will follow.** In our quick test, two struts of the same joint sometimes pushed each other too early. The mesh decided whether they did, so the error looks like noise in the curves. We repeated 47 random lattices of this data set with a better rule. The curve of a typical lattice changes by 2%, one in ten changes by more than 12%, and the largest change is 22%. The energy was up to 20% too high. The stiffness, the struts and the split are right. [ERRORS.md](../../project/ERRORS.md) explains what went wrong.

**Please also read this.** The curves come from a quick test that treats each strut as a chain of beams. [Our study](../../studies/strut_joints) compared such curves with a much finer calculation: for nine well-known lattices, they are wrong by 5% to 23%. This is good enough to train a program and to look for promising lattices. It is not good enough to decide between two lattices that are close to each other.

## The files

| File | Contents |
| --- | --- |
| `lattices.csv` | A plain table for spreadsheets: one row for each lattice with its solid share, stiffness, energy, plateau and the stress at every percent of compression. It does not hold the struts. |
| `house-plastic-1.npz` | All lattices with their struts, their stiffness and their curves, for one hard plastic |
| `house-plastic-1-fine.npz` | 95 of these lattices again, with the finer mesh of the official test |
| `split.json` | Which lattices may be used for training, for tuning and for testing |
| `left_out.json` | 62 lattices that are not in the tables, and why |
| `croissant.json` | A description of the data set for machines, in the format [Croissant](https://docs.mlcommons.org/croissant) |

A `.npz` file is a packed set of tables. Python reads it with one command, and no program code hides in it:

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
| `strain`, `stress_MPa` | 100 values from 0 to 49.5% compression, and force divided by the full area of the cell |
| `side_strain` | How much the block became wider (positive) or narrower (negative) in the two other directions |
| `buckling_strain`, `buckling_MPa` | When a perfect elastic lattice would begin to buckle |
| `jumps`, `jump_share` | How often the lattice snapped from one shape into another, and during which share of the test |
| `lost_by_speed`, `times_slower` | How much too high the stress is because the test has a speed, and how much more slowly the test was repeated for this reason |
| `strain_reached` | Where the test ended |
| `solid_share` | Summed volume of all struts, as a share of the cell. This is the usual way to give the density of a strut lattice, but struts overlap at their joints, and these places count twice or more. |
| `true_solid_share` | Share of the cell that is really solid. It is 8% to 17% smaller. Use it to compare weights. |
| `energy_account_error`, `motion_energy_share`, `elements`, `seconds` | Checks of the calculation, its size and its time |

## Where the lattices come from

One eighth of a cell is drawn at random: three to seven joints, and enough struts to hold them together. Mirror images fill the other seven eighths. So the lattice repeats in all directions.

| Family | How it is drawn |
| --- | --- |
| `mirrored` | The eighth and its mirror images. The lattice can behave differently along its three edges. |
| `cubic` | The three edges also change places, so the lattice behaves in the same way along each of them |

A lattice is only accepted if it is one piece that carries load in all directions, if no strut ends in the air or runs through another one, if all struts are at least 4.5 diameters long, and if neighbouring struts meet at more than 30 degrees. The summed volume of its struts lies between 3% and 12% of the cell. [trusses.py](../../src/metareferee/geometry/trusses.py) holds the exact rules.

| | `mirrored` | `cubic` |
| --- | --- | --- |
| Lattices | 2,415 | 2,351 |
| Different patterns of links | 1,260 | 138 |
| Joints in one cell | 3 to 24, typically 7 | 3 to 55, typically 7 |
| Struts in one cell | 6 to 64, typically 24 | 12 to 114, typically 26 |
| Summed volume of the struts | 3% to 12%, typically 7.5% | 3% to 12%, typically 7.6% |
| True share of solid | 2.7% to 10.3%, typically 6.6% | 2.8% to 10.4%, typically 6.7% |
| Energy up to 40% compression (middle 80% of the lattices) | 0.028 to 0.29 MJ/m³, typically 0.10 | 0.049 to 0.41 MJ/m³, typically 0.17 |
| A perfect elastic lattice would buckle before 5% compression | 37% | 89% |
| With a snap | 1.2% | 0.2% |
| Tested again more slowly, because the normal test was too fast | 8.3% | 1.3% |

"Typically" stands for the middle value: half of the lattices lie above it. A snap means that the lattice jumped into another shape.

**What is missing.** We calculated 4,828 lattices and left out 62 of them. For 58 lattices, the energy account of the test does not close: a strut folded so sharply that the beams could no longer describe it. Seven in ten of them are very light, with less than 5% solid. For four lattices, the calculation became unstable. The file `left_out.json` names all of them. 172 further lattices were lost together with one of GitHub's computers, and we did not repeat them. Their numbers are spread evenly, so nothing speaks against the rest.

## The test

The recipe is [`crush-struts-3d-data`](../../src/metareferee/data/recipes/crush-struts-3d-data.yaml): a block of 2 × 2 × 2 cells of a hard plastic is pressed by 50% of its height, slowly and between the same blocks on all sides. The struts can bend, yield, buckle, touch and rub. It is the official recipe with one mesh instead of two.

**How much does the coarser mesh change?** We crushed the first 50 lattices of each family again with the finer mesh of the official recipe. In five of these 100 runs, the calculation became unstable or its energy account did not close, and one lattice is not in the data set. The other 94 give this table:

| Compared with the finer mesh | Typical (middle value) | Nine of ten lattices stay below | Largest |
| --- | --- | --- | --- |
| Distance between both curves | 8.9% | 21% | 118% |
| Difference in energy up to 40% compression | 4.5% | 11% | 40% |

Up to 10% compression, both meshes agree within 1% in a typical lattice. The difference grows when struts fold sharply and touch each other. The coarser mesh gives too little energy in 77% of the lattices. The order of the lattices changes little: of two lattices whose weights differ by less than 10%, the same one takes in more energy in 97% of all pairs. The five largest distances belong to heavy lattices with 8% to 11% solid.

**This also shows a weak point of our official test for struts.** It compares the same two meshes and refuses a result if they differ by more than 10%. This would happen to 35 of the 94 lattices.

This table only shows the influence of the mesh. Beams themselves are a rough picture of a strut, as the notice at the top says.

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
