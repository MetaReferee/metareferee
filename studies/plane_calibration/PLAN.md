# Plan: do both crushing engines and two meshes agree on 20 plane cells?

Written on 24 December 2026, before the study started. The plan must not change after the first result. Anything that is added later is marked as an extra.

Two of the cells, the honeycomb and the square with 30% solid, were calculated beforehand to test the program. This trial showed that a coarse mesh filled the inner corners too much: the square cell became 4% too heavy, and its two meshes differed by 17%. The program that builds the meshes was repaired before the study started, and the limits below were not changed. A first start of the study ended after a few minutes, before any cell was calculated, because the plug-in for fedoo did not pass its own reference cases: its weak damping also acted on blocks that deform evenly. This was repaired as well.

## Question

Track C gives a result only if two engines and two meshes agree. How often is that the case for ordinary plane cells?

## The 20 cells

The choice is fixed now, without looking at pictures or results.

- **Twelve random pixel cells** of 96 × 96 pixels: `random_cell(101)` to `random_cell(112)`. About half of their area is solid.
- **Eight textbook cells:** honeycomb, square, triangle and re-entrant honeycomb, each with 15% and with 30% solid.

They cover low and high density, walls that bend and walls that are pressed, and early and late contact.

## What is calculated

| | Setting |
| --- | --- |
| Recipe | `crush-cell-2d`, version 0.1 (second round: 0.2, third round: 0.3), with two changes that save time: one cell instead of a block of 2 × 2, and 40% strain instead of 60% |
| Material | The hard plastic `house-plastic-1` |
| Runs for each cell | Own engine with 4 and with 6 elements across the thinnest wall; fedoo with 4 elements |
| Longest time | Three hours for each run. A run that is stopped then counts up to the strain that it reached. |

## Main results

1. **Engine against engine:** the curve distance between both engines on the same mesh, up to the strain that both reached. The written plan of the project asks for a median of at most 0.03, and for less than 0.08 in 19 of 20 cells.
2. **Mesh against mesh:** the curve distance between 4 and 6 elements across the wall. The plan asks for less than 0.05 in 16 of 20 cells, and for less than 0.10 in 19 of 20 cells.

## Rules

- No cell is left out. A cell with a failed run, or with a run that ends before 5% strain, counts as not fulfilled.
- Cells whose walls are too thin for the smallest element of the recipe are listed separately. Track C refuses to score them.
- The distance is calculated by the function that also decides about the cards (`tracks/crushing.py::distance`).

## What this study cannot show

Both engines use the same mesh and the same material table, so an error in either of them stays hidden. Agreement with real tests is another question.

## Added later on the same day: a second round

The first round used recipe 0.1. It was stopped after 11 of 20 cells, because these had already shown three faults of the recipe:

1. **Too few elements for narrow holes.** The mesh followed only the thickness of the walls. Thick walls got large elements, and narrow holes between them were badly shown.
2. **Meshes that fall apart.** In one cell, a very narrow connection was thinner than an element. The mesh fell into separate parts and carried no stress, without any warning.
3. **Long swinging after a snap.** Cells that snap to a new shape went on swinging for a long time, because the damping was very weak.

Recipe 0.2 corrects all three. The cells, the material, the limits and the main results stay as planned above. All 20 cells are calculated again. The results of the first round are kept in `results/round_1.csv`.

## Added later on the same day: a third round

The second round looked good, but one number in it was wrong for a reason that the comparison of two engines cannot show. The study [speed_and_contact](../speed_and_contact) gave the hint: in cells with thin walls, the first peak of the stress fell by up to 49% when the cell was squeezed at half the speed. A check against classical buckling theory then showed the full size of the error. For the re-entrant cell with 15% solid, the walls should buckle at about 0.22 MPa. The own engine gave 0.65 MPa and fedoo gave 0.64 MPa. **Both engines agreed, and both were wrong by a factor of three.**

The two reasons were different, and their equal size was a coincidence:

1. The own engine squeezed the cell so fast that the walls had no time to bend sideways.
2. The plug-in for fedoo used weak artificial damping, which also holds the walls back. Without damping, fedoo gives 0.224 MPa.

The own damping had earlier been chosen so that a snapping cell agrees with fedoo. This choice had the same fault.

Recipe 0.3 corrects this in three ways:

1. **A slow start.** Before each test, the program calculates at which strain the walls begin to buckle and how fast this pattern swings. The cell is then squeezed so slowly that the pattern could swing ten times before it is reached.
2. **A flaw in the shape of the buckling pattern.** Its size is 5% of the wall thickness. It decides in the same way for every engine and every mesh to which side a wall bends.
3. **No damping in fedoo.** Only if fedoo finds no balance of forces, a second run with ten times weaker damping than before adds the rest of the curve. The card says where this happened.

The cells, the material, the limits and the main results stay as planned above. All 20 cells are calculated again. One result is added as an extra: the first peak of both engines beside the buckling stress of the theory. The results of the second round are kept in `results/round_2.csv`. One cell of that round, random-104, had not finished after three hours, when the third round replaced it.

During the third round, the second engine was improved three times. In ten of the twelve random cells, it had stopped at a strain of 4% to 25%, because single elements turned inside out. A barrier against this was added. The complete curves then showed that the second engine was up to 13% softer than the own engine in some random cells. This had two reasons, and both were mistakes in our plug-in ([ERRORS](../../project/ERRORS.md)). It missed some contacts between neighbouring cells, so that walls passed through each other. It also used a rule for turning the stress that becomes wrong in narrow shear bands. After these repairs, the runs of the second engine were repeated for all 20 cells. The runs of the own engine did not change. As another extra, the second engine now also runs with 6 elements across the wall. This shows whether the two engines come closer to each other when the mesh becomes finer.

The distance between two curves is also calculated in a corrected way since the second round, see `project/DECISIONS.md`. The table of the first round was made again from its stored curves with this corrected rule.
