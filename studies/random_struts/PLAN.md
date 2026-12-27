# Plan: how far is the quick test for lattices of struts from a much finer calculation?

Written on 27 December 2026, before the study started. The plan must not change after the first result. Anything that is added later is marked as an extra.

## Question

Our quick test for lattices of struts treats each strut as a chain of beams. A test takes one or two minutes, so it could be done for the 4,766 random lattices of the data set [MR-Truss](../../datasets/mr_truss). How wrong are such curves? The study [strut_joints](../strut_joints) gives an answer for nine well-known lattices. Random lattices have other angles, struts of different lengths and more kinds of joints.

There is a second reason. The official form of the quick test compares two meshes, with 6 and with 9 beams along the shortest strut, and it refuses a result if both differ by more than 10%. This would happen to 35 of 94 random lattices. More beams do not simply mean a better answer: a strut that folds bends mostly inside of a single beam, and a real strut cannot fold more sharply than its own thickness allows. So which number of beams comes closest to the truth?

## The lattices

48 lattices from the test part of MR-Truss, 24 of each family. The lattices of each family are sorted by the true share of solid and cut into 12 equal groups. From each group, chance picks two lattices: the first one for **set A**, the second one for **set B** (random seed 20261228). The program `run.py chosen` lists them.

- **Set A** (24 lattices) may be used to choose the number of beams and to repair the quick test.
- **Set B** (24 lattices) is used only once, at the end, for the final numbers.

## What is calculated

Each lattice is crushed twice by 50%, as a single endless cell of the hard plastic `house-plastic-1`, with the same small flaw:

- **The fine calculation:** small bricks, five across each strut, with the engine and the rules of the recipe `crush-solids-3d` 0.5. For textbook lattices, its curves lie 1% to 2% from those with six bricks, and its stiffness lies within 2% of an exact drawing for eight of ten lattices ([design.md](../../docs/design.md#thick-lattices-and-voxels-in-space)). Each run may take 75 minutes on a computer of GitHub. A run that is stopped counts up to the strain that it reached.
- **The quick test:** beams, with the rules of the recipe `crush-struts-3d` 0.4, but with 4, 6, 9 and 12 beams along the shortest strut.

## Main results

1. The curve distance between the quick test and the fine calculation up to 50% strain, for each number of beams: the middle value and the value that nine of ten lattices stay below.
2. The number of beams with the smallest middle value in set A. If it is not 9, we propose a new recipe, and set B shows whether the choice was right.
3. The final uncertainty of the quick test: the value that nine of ten lattices of set B stay below. It replaces the number `expected_error` of the recipe, which is 25% today and comes from nine lattices.

## Further results

- The energy up to 40% strain, and how often both methods agree on the better one of two lattices with a similar weight (less than 10% apart).
- The distance of the part of the curve before the first contact, and of the part behind it.

## Rules

- No lattice is left out. A lattice whose fine calculation fails, or ends before 20% strain, is named and counts as missing in both sets. A lattice whose quick test fails counts as a distance of 100%.
- If the study shows an error of one of the engines, it is corrected, everything is calculated again, and both rounds are published.

## What this study cannot show

A single cell can fold in fewer ways than a block of 2 × 2 × 2 cells. Both methods use the same table of the material, so agreement with real tests is another question. The fine calculation has its own error of some percent.

## What we expect

A middle distance of 10% to 15%, larger values for heavy lattices with short struts, and the best agreement with 6 beams.
