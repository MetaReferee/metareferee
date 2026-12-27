# MR-2D: 5,000 plane cells with crushing curves that can be compared

*A draft of 27 December 2026 for a data journal. Nobody has submitted it. An AI assistant wrote the text, so named people must read every sentence, repeat the main numbers and take responsibility before it goes anywhere.*

## Abstract

Programs that propose or judge cells for lattices learn from calculated examples. The published collections of such examples use different solids, different meshes and different rules for the test, so their curves cannot be compared, and a program that learned from one collection cannot be judged with another one. MR-2D holds the pictures of 5,000 random plane cells and the curve of a virtual crushing test for 4,998 of them. All tests follow one published recipe with permanent bending, contact and friction. A coarser test for the same cells and for 24,536 further ones is included for training. We state how far the curves lie from the official test of the referee MetaReferee, from which they were made: the typical distance is 4%, and nine in ten cells stay below 9%. The cells are divided into parts for training, tuning and testing such that similar cells never stand on both sides. The data set, all programs and the complete record of the calculation are free to use for every purpose.

## 1. Why another collection?

A lattice can be crushed on the computer before anybody prints it. This is how most programs for the design of lattices learn: they see thousands of cells together with their calculated curves. Such a curve depends on the cell, but also on the rules of the test. In [our own comparison](../rules/paper.md), a block of 2 × 2 cells took in 34% to 86% less energy than a single repeating cell for eleven of 19 cells, although nothing else had changed. So a curve is only useful together with its rules, and two curves can only be compared if the rules are the same.

MR-2D was made for three purposes:

1. **To train programs** that predict the crushing curve of a cell, or that propose a cell for a wanted curve.
2. **To compare such programs.** The test part of the data set and the rules of the test are fixed, and every result can be calculated again with a free program.
3. **To ask questions about shape and strength** that need many cells with the same test.

## 2. How the cells were drawn

Five programs draw random patterns on a square cell that repeats in both directions. None of the patterns comes from another collection.

| Family | How it is drawn | Cells with a curve | Solid share |
| --- | --- | --- | --- |
| Noise | Smooth random spots that are mirrored twice | 1,000 | 38% to 60% |
| Symmetric | Smooth random spots that follow one of the twelve symmetries of a square wallpaper | 1,000 | 17% to 60% |
| Honeycomb | Honeycombs with random angles and wall thicknesses, lying or standing | 1,000 | 21% to 60% |
| Re-entrant | The same with walls that bend inwards | 999 | 25% to 60% |
| Voronoi | Foams: random points, and a wall halfway between every two neighbours | 999 | 23% to 60% |

A pattern is accepted if it is one piece that repeats in both directions, if 15% to 60% of it is solid, and if no wall is thinner than 7.5% of the width of the cell. The last rule makes sure that a cell of 10 mm can be printed with walls of at least 0.75 mm. Each cell has a name and a number, and a function of the program draws it again.

## 3. The test

A block of 2 × 2 cells is squeezed along one direction by 60% of its height, or until nearly all holes are closed. The average force sideways is zero, so the block can become wider or narrower. Walls bend, yield, touch each other and rub with a friction of 0.4. The solid is a hard plastic with a yield stress of about 41 MPa. The outline of each cell carries a tiny flaw, so that symmetric cells can buckle to one side. The recipe is a file with all settings, and its fingerprint stands in every result.

The official test of the referee uses at least two finer meshes. It took about 42 minutes of one processor core for each of 310 cells, so 5,000 cells would have needed about 3,500 hours. The data set therefore uses one coarser mesh and twice the speed (recipe `crush-cell-2d-data`). A second recipe, `crush-cell-2d-rough`, has a still coarser mesh and takes only seconds. All calculations of the data set together took 437 hours of one processor core, on computers that GitHub offers to public projects free of charge.

## 4. What the files hold

The curves are stored as plain tables that every program can read without running code from the file.

| File | Contents |
| --- | --- |
| `cells.csv` | One row for each cell: solid share, stiffness, energy, plateau and the stress at every percent of compression |
| `house-plastic-1.npz` | Pictures of 96 × 96 pixels, complete curves of stress and widening at 121 strains, the stress at which the cell would buckle, and checks of the calculation |
| `house-plastic-1-rough.npz` | The same cells with the rough test |
| `house-plastic-1-more.npz` | 24,536 further cells with the rough test only |
| `numbers.npz` | 38 quick numbers for each cell, such as the thickness of its walls |
| `split.json` | The parts for training, tuning and testing |
| `croissant.json` | A description of all files for machines |

## 5. How far can the curves be trusted?

**Against the official test.** 239 cells also went through the official test with finer meshes. The typical distance between both curves up to 40% strain is 4%, and nine in ten cells stay below 9%. The distance is the square root of the average squared difference, divided by the square root of the average squared stress.

**Against a second program.** The official test itself was compared with a separately written program for 60 designs in three solids. In 57 of them, the curves were less than 8% apart ([study](../../studies/two_engines_three_materials)).

**The energy account.** Each run adds up the work that goes into the block, and the energy that is stored, moving or lost. Both sums must agree. In all cells but one, they agree within 2%. The one exception is marked in the file.

**Repeated cells.** During the work, an error in the program was found and corrected. 99 cells were calculated again. 97 curves changed by at most 2%, and two changed by 44% and 71%. These are dense cells whose walls touch early and can fold in several ways, so a tiny change leads to another curve. No collection of such curves can be more certain than that, and a program that predicts them should be allowed to say so.

**What is missing.** Two of 5,000 cells have no curve: the mesh of one was faulty, and the test of the other one took too long. Of the further cells, 461 of 25,000 are missing because some jobs stopped early.

## 6. Training, tuning and testing

Two honeycombs with nearly the same angles behave nearly the same. If one of them stands in the training part and the other one in the test part, a program can simply remember the answer. So all cells were first sorted into groups of similar pictures, and a whole group always goes to the same part. 96 cells that lie too close to a cell for tuning or testing are left out completely.

| Part | Cells |
| --- | --- |
| Training | 3,853 |
| Tuning | 495 |
| Testing | 504 |
| Left out: too close to a cell for tuning or testing | 96 |
| Left out: slanted bands that carry no load | 52 |

## 7. What the data set shows already

- **Stiffness is a weak guide to crushing.** In groups of cells with the same weight, the stiffness puts 72% of all pairs into the right order of energy, and it finds a third of the best tenth. A very rough crushing test reaches 94% and 83% ([study](../../studies/stiffness_and_crushing)).
- **Many tries flatter a program.** If a program may propose many cells for one wanted curve and only the best one counts, its error falls, whatever it has learned. A program without any skill reached the result of a very good single guess after about 160 tries ([study](../../studies/best_of_many)).

## 8. What a program can learn from it

We trained six simple or small programs with the training part. They had to foresee the curves of 160 cells of the testing part, and the official test then calculated the real curves. The error of one cell is the distance described in section 5, and it counts as 1 if it is larger.

| Program | Typical error (median) | Average error |
| --- | --- | --- |
| The average curve of the 50 cells with the most similar weight | 0.349 | 0.412 |
| The curve of the most similar cell | 0.173 | 0.244 |
| Boosted decision trees with 38 quick numbers for each cell | 0.118 | 0.152 |
| A weighted mixture of all curves, with the same numbers | 0.102 | 0.135 |
| Five small networks that see the picture and the same numbers | 0.079 | 0.104 |
| Five small networks that correct a very rough crushing test | 0.060 | 0.077 |

The training curves come from the coarse test, whose typical distance from the official one is 0.04. So no program that only learns from this data set can be expected to do much better than that. The networks also give a range in which the whole curve should lie in nine of ten cells. For these 160 cells, it was right in 94% and 96% of all cases. For a family that was left out of the training, it was right far less often: in half of all cases for re-entrant cells ([model card](../../training/fast_guesser)).

## 9. What to be careful about

- The curves are calculations. No printed cell of this plastic was tested.
- There is one solid only. With rubber or metal, other cells win.
- The cells are random, so really good designs are rare among them.
- Dense cells can fold in several ways, as described above.

## 10. Where to find it

The data set is in the [repository of MetaReferee](../../datasets/mr_2d) under the licence CC BY 4.0. The programs that drew the cells, crushed them and divided them are beside it, with the tests of the program and the record of all runs. Before a submission, the files must also be stored in a public archive with a permanent identifier.

## Who did what

An AI assistant (Claude by Anthropic) planned the calculation, wrote the programs and this text on behalf of the owner of the project. The people who submit this paper must state their own part here.
