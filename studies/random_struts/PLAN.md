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

## Addition of 27 December 2026, 19:20 UTC, before any result of this study was opened

While the computers of GitHub were still busy, we looked for weak points of the quick test with well-known lattices, for which a fine calculation exists since the study [strut_joints](../strut_joints). We found three:

- **Contact near a joint.** The mesh decided when two struts of the same joint begin to push each other ([ERRORS.md](../../project/ERRORS.md)). In the better rule, such struts touch when a fixed share of their first distance is left. This share is the setting `corner`. For the well-known lattices, 0.5 and 0.7 give nearly the same curves, and with 0.85 some lattices jam.
- **The place of the fold.** The beams folded inside of a joint. In the better rule, a strut gives way as if it began a certain depth inside of the joint, but it yields only where it leaves the joint. This depth is the setting `root`, counted in radii of the strut. The value 0.6 comes only from the first stiffness of twelve lattices that were drawn exactly, and not from any crushing curve.
- **Twisted struts.** A strut that is twisted stayed springy, even if it was already yielding because it was bent. In the better rule (setting `twist`), each fibre of a strut yields under stretch and twist together, by the same law as the bricks. A formula from a textbook confirms it.

With all three rules and 9 beams along each strut, the curve distance for the body-centred, the octet and the Kelvin lattices with long enough struts is between 1% and 6%. For the simple cubic lattice, whose upright struts fold completely, it is 2% with 10% solid and 19% with 5% solid.

So the quick test is calculated again on our own computer, with these candidates:

| Setting | Candidates |
| --- | --- |
| `root` and `twist` | 0.6 and on. Both follow from physics that we can check without a crushing curve, so there is nothing to choose. |
| `corner` | 0 (the rule of recipe 0.4), 0.5, 0.7 and 0.85 |
| Beams along the shortest strut | 4, 6, 9 and 12 |

**How we choose.** Only set A counts. We take the combination with the smallest middle distance. If others are at most half a percentage point worse, we take the one of them with the smaller value that nine of ten lattices stay below, and if this is no clear answer either, the faster one. For the chosen combination, we also switch off each of the three better rules alone, to see what each one brings. Then set B is calculated once with the rules of recipe 0.4 and once with the chosen ones, and both numbers are published. The fine calculations do not change.

## Second addition, 27 December 2026, 19:30 UTC, after the first two lattices of set A were opened

In one of the first two lattices, the beams were 20% too stiff from the start with the rule `root` = 0.6. Its struts meet at small angles, and no well-known lattice of our table has such joints. So we looked at the first stiffness alone, which needs no crushing test. We took 20 random lattices from the training part of MR-Truss, so none of them belongs to this study, and calculated their first stiffness with five small bricks across each strut. Together with the twelve lattices that were drawn exactly, they gave a better rule:

- A strut gives way as if it began 0.7 radii inside of the surface of the joint (`root` = 0.7), but **never more than 0.8 radii next to the middle of a joint count as rigid** (`firm` = 0.8).
- With this rule, the first stiffness of the 20 random lattices is right within 14%, and typically within 2%. With the rule of recipe 0.4, it was up to 47% too high, and typically 6%.

One question stays open, and set A decides it: **how far from the middle of a joint does a strut fold, if two struts meet at a small angle?** They lie inside of each other for a long way there, and this part is not as strong as a thick joint. The setting `fold` limits this distance. The candidates are 1.75 radii, which is just enough for all well-known lattices, and no limit.

The table of candidates becomes:

| Setting | Candidates |
| --- | --- |
| `root`, `firm` and `twist` | 0.7, 0.8 and on |
| `fold` | 1.75 radii, and no limit |
| `corner` | 0.5, 0.7 and 0.85. The value 0 is left out, because the mesh would decide when struts touch. |
| Beams along the shortest strut | 4, 6, 9 and 12 |

We choose one setting after the other, by the rule above: first `fold`, then `corner`, and then the number of beams.

## Third addition, 27 December 2026, 21:35 UTC, after twelve lattices of set A were opened

**How exact is the fine calculation itself?** For well-known lattices, six bricks across each strut give up to 5% more stress behind the peak than nine bricks. The error of small bricks falls with the square of their size, so five bricks may be wrong by about 5% there. This is as large as the differences that this study has to judge. In the twelve lattices of set A that are ready, the beams with the better rules take in typically 7% less energy than the five bricks, and nobody can say yet how much of this belongs to the bricks.

So all lattices whose fine calculation took less than 45 minutes, in both sets, are calculated again with **eight bricks across each strut** and nothing else changed. From both curves, we estimate where ever smaller bricks would end: the curve of eight bricks, plus 25/39 of the step from five to eight bricks. This is the usual rule for an error that falls with the square of the size. For the other lattices, the middle correction at each strain is used.

The choice in set A and the final numbers of set B are then given against this estimate, and also against the five bricks, as the plan said.

## Fourth addition, 28 December 2026, 00:25 UTC, after one lattice of set A was calculated with eight bricks

The third addition takes for granted that the error of small bricks falls with the square of their size. The older table for well-known lattices ([design.md](../../docs/design.md#thick-lattices-and-voxels-in-space)) lets us doubt this: with the square, the distance of four bricks from six should be 2.8 times as large as the distance of five bricks from six. In the middle of eleven lattices, it is only 2.3 times as large. If the error falls more slowly, the true curve lies further below the curve of eight bricks than we assume.

So the four quickest lattices of set A (cubic 670, mirrored 31, mirrored 563 and mirrored 1224) are also crushed with 4, 6.4 and 10 bricks across each strut. Together with 5 and 8 bricks, five sizes then show how fast the error falls: we fit the energy up to 40% strain with E = E0 + c h^p, where h is the size of a brick. The middle value of p over the four lattices replaces the square in the estimate, but it may not leave the range from 1 to 2.

## The choice, 1 January 2027, before set B was opened

All calculations of set A are finished. By the rule above, and against the estimate for ever smaller bricks:

1. **`fold`: no limit.** With 9 beams, the middle distance is 9.0% without a limit and 10.3% to 10.5% with 1.75 radii.
2. **`corner`: 0.5.** The values 0.5, 0.7 and 0.85 give the same three numbers (9.0%, 24.5% and 32.4%). The computing times differ only by chance, because other programs ran on the same computer. So we keep the value that the recipe already uses for struts that lie inside of each other at the start.
3. **12 beams along the shortest strut.** The middle distance is 9.1%, and 9.0% with 9 beams. This is less than half a percentage point, so the second number decides: nine of ten lattices stay below 20.5% with 12 beams, and below 24.5% with 9 beams.

Set B is now calculated with these rules, and with the rules of recipe 0.4. As an extra, it is also calculated with the new rules and 9 beams, because the official test compares two numbers of beams.
