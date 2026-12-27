# MR-2D: 5,000 plane cells and how they behave when they are crushed

This data set holds pictures of 5,000 small patterns, and for each one the curve of a virtual crushing test. All curves come from the same test, so they can be compared with each other. That is the purpose of the data set: older collections use different test rules, and then nobody knows whether a difference comes from the pattern or from the rules.

You can use it to train a program that predicts curves or proposes patterns, to look for patterns with a wanted behaviour, or to ask questions about shapes and strength. [This notebook](../../examples/first_steps_mr_2d.ipynb) shows the first steps in a few minutes: it looks at some patterns, finds the best ones, and trains a small program.

| | |
| --- | --- |
| Version | 0.1, December 2026 |
| Licence | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). You may use it for every purpose, also a commercial one, if you name the source. |
| Name to cite | MetaReferee contributors, *MR-2D*, version 0.1, https://github.com/MetaReferee/metareferee |
| Made with | MetaReferee 0.1.0.dev2 to 0.1.0.dev4 on the free computers of GitHub |

## The files

| File | Contents |
| --- | --- |
| `cells.csv` | A plain table for spreadsheets: one row for each cell with its solid share, stiffness, energy, plateau and the stress at every percent of compression. It holds no pictures. |
| `house-plastic-1.npz` | 4,998 cells with the "coarse" test, which is close to the official one. Two cells have no curve: the mesh of one was faulty (Voronoi 857), and the test of the other one took too long (re-entrant 306). |
| `house-plastic-1-rough.npz` | All 5,000 cells with a very rough and quick test. It feeds the [fast guesser](../../training/fast_guesser). |
| `house-plastic-1-more.npz` | 24,536 further cells of the same families with the very rough test only. A program can learn from them before it learns from the better curves. Their quick numbers are in the column `numbers`. |
| `numbers.npz` | 38 quick numbers for each of the 5,000 cells, such as its stiffness and the thickness of its walls. [numbers.py](../../src/metareferee/guess/numbers.py) explains them. |
| `split.json` | Which cells may be used for training, for tuning and for testing |
| `croissant.json` | A description of the data set for machines, in the format [Croissant](https://docs.mlcommons.org/croissant) |
| `target_cells.json` | The cells whose curves serve as wanted curves in Track T. They belong to the tuning and testing parts. |

A `.npz` file is a packed set of tables. Python reads it with one command, and no program code hides in it:

```python
import numpy as np

data = np.load("datasets/mr_2d/house-plastic-1.npz", allow_pickle=False)
cell = np.unpackbits(data["picture"][0]).reshape(96, 96).astype(bool)  # True is solid
strain, stress = data["strain"], data["stress_MPa"][0]  # not-a-number behind the end of a test
print(data["family"][0], data["number"][0], cell.mean())
```

The load presses along the second direction of the picture. Each cell repeats in all directions.

| Name | Meaning |
| --- | --- |
| `picture` | 96 × 96 pixels, packed into 1,152 bytes |
| `family`, `number` | The name of the cell. `metareferee.geometry.families.family_cell(family, number)` draws it again. For some symmetric cells, only the picture in the file is exact (see [our errors](../../project/ERRORS.md)). |
| `strain` | 121 values from 0 to 0.6 |
| `stress_MPa` | Force divided by the full width of the cell, in megapascals |
| `side_strain` | How much the cell became wider (positive) or narrower (negative) |
| `strain_reached` | Where the test ended. It ends early when nearly all holes are closed, or when the stress is ten times as high as at the first peak. |
| `solid_share` | Share of the cell that is solid, after the outline was made smooth |
| `jumps`, `jump_share` | How often the cell snapped from one shape into another, and how much energy this released |
| `buckling_strain`, `buckling_MPa` | When a perfect elastic cell would begin to buckle |
| `energy_account_error` | How well the energy account of the calculation closes. The official test refuses a run above 0.02. |
| `motion_energy_share`, `elements`, `seconds` | Energy of the movement, size of the mesh and computing time |

## Where the cells come from

Five programs draw random patterns. None of the patterns was copied from another group. A pattern is only accepted if it is one piece that repeats in both directions, if 15% to 60% of it is solid, and if no wall is thinner than 7.5% of the width of the cell.

| Family | How it is drawn |
| --- | --- |
| `noise` | Smooth random spots that are mirrored twice |
| `symmetric` | Smooth random spots that follow one of the twelve symmetries of a square wallpaper |
| `honeycomb` | Honeycombs with random angles and wall thicknesses, lying or standing |
| `re-entrant` | The same with walls that bend inwards. Such cells become narrower when they are pressed. |
| `voronoi` | Foams: random points, and a wall halfway between every two neighbours |

| Family | Cells | Solid share | Energy up to 40% strain (middle half of the cells) | Test ended before 60% strain | With a snap |
| --- | --- | --- | --- | --- | --- |
| `honeycomb` | 1,000 | 21% to 60% | 1.9 to 6.2 MJ/m³ | 51 | 3 |
| `noise` | 1,000 | 38% to 60% | 4.6 to 9.4 MJ/m³ | 326 | 5 |
| `re-entrant` | 999 | 25% to 60% | 1.8 to 6.4 MJ/m³ | 310 | 57 |
| `symmetric` | 1,000 | 17% to 60% | 1.0 to 5.1 MJ/m³ | 261 | 67 |
| `voronoi` | 999 | 23% to 60% | 3.2 to 7.1 MJ/m³ | 0 | 0 |

A test ends early when nearly all holes are closed, or when the stress has become ten times as high as at the first peak. A snap means that the cell jumped into another shape.

## The test

The recipe is [`crush-cell-2d-data`](../../src/metareferee/data/recipes/crush-cell-2d-data.yaml). A block of 2 × 2 cells of a hard plastic is pressed by 60% of its height, slowly and between the same blocks on all sides. The walls may touch, rub and fold. Compared with the official recipe, the mesh is coarser and the test is twice as fast. This saves about nine tenths of the time.

**How exact are the curves?** We compared three kinds of test. The numbers are typical distances between two curves up to 40% strain ([formula](../../docs/design.md#16-measurements)).

| Compared | Cells | Typical distance | Nine in ten below |
| --- | --- | --- | --- |
| Coarse test against the official rules | 239 | 4% | 9% |
| Rough test against the coarse test | 4,998 | 6% | 21% |

The rough test is worst for the family `re-entrant` (typically 13%). There, narrow gaps close early, and large elements cannot show them well.

One cell (noise 651) misses the official limit for the energy account: 3.6% of the energy are unexplained. Its curve is in the file, and the column `energy_account_error` marks it.

All tests together took 437 hours of one processor core.

## Training, tuning and testing

Two honeycombs with nearly the same angles behave nearly the same. If one of them stands in the training part and the other one in the testing part, a program can simply remember the answer. So similar cells form groups, and a whole group always goes to the same part. [split.py](split.py) explains the measure.

| Part | Cells | What it is for |
| --- | --- | --- |
| `train` | 3,853 | Learn from these cells |
| `tune` | 495 | Choose settings, and check while you work |
| `test` | 504 | Look at the result once, at the very end |
| `out` | 96 | Left out, because they are too close to a cell for tuning or testing |
| `refused` | 52 | Left out, because the referee refuses them: they consist of slanted bands only and carry no load |

The further cells in `house-plastic-1-more.npz` are not divided. Before you train with them, leave out those that resemble a cell for tuning or testing. The function `more_cells` in [train.py](../../training/fast_guesser/train.py) does this.

To see how a program copes with something new, leave out one whole family in the training and test with this family.

## What to be careful about

- **These are calculations and not measurements.** The plastic is a simple law without the influence of speed, layers of a print or damage.
- **One material only.** With rubber or metal, other cells will win.
- **Small and random.** The cells are random patterns, so really good designs are rare among them.
- **Some cells are chaotic.** Dense cells whose walls touch early can fold in several ways. A tiny change then gives another curve. When we repeated 99 cells with an improved engine, 97 curves changed by at most 2%, and two changed by 44% and 71%.
- **A few of the further cells are missing.** We planned 25,000. Five of 80 jobs stopped early because of a cell that the program could not handle, and 461 cells were lost. Which ones are missing does not depend on their behaviour.
- **The first engine versions had errors.** They are listed in [ERRORS.md](../../project/ERRORS.md). All cells for which they mattered were calculated again.

## Make it again

```bash
python datasets/mr_2d/generate.py run --part 1/160 --each 1000 >> lines.txt     # one of 160 parts
python datasets/mr_2d/generate.py collect lines.txt out                         # put all parts together
python datasets/mr_2d/split.py out/house-plastic-1.npz split.json
python datasets/mr_2d/describe.py                                               # the facts of this page
python tools/describe_data.py mr_2d                                             # cells.csv and croissant.json
```

Our own runs are listed in [RUNS](../../project/RUNS/README.md).
