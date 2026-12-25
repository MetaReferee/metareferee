# Plan: how much do the rules of a crushing test change its result?

Written on 24 December 2026, before the study started. A first start with recipe 0.2 was cancelled after a few minutes, because an error in the recipe had been found (see the third round of the study [plane_calibration](../plane_calibration/PLAN.md)). No result of it was used. The rules about the flaw were added then.

## Question

Every group crushes its designs under its own rules. Can such numbers be compared at all? If a harmless-looking rule changes the energy that a cell takes in, or even the order of two cells, then a common set of rules is needed. This is the reason why MetaReferee exists, so it should be tested and not only claimed.

The rules differ in published work. For example, the friction between walls is 0.4 in [VideoMetamaterials](https://doi.org/10.1038/s42256-023-00762-x), 0.6 in [DiffuMeta](https://arxiv.org/abs/2507.15753), and zero in [GraphMetaMat](https://arxiv.org/abs/2408.06300).

## Sample

The same 20 plane cells as in the study [plane_calibration](../plane_calibration). No cell is left out.

## Calculation

Recipe `crush-cell-2d` 0.3 with the check mesh, 40% strain and the own engine. The normal rules are: one cell that repeats in all directions, free sides, friction 0.4, and contact with neighbouring copies. Then one rule is changed at a time:

| Name | Change |
| --- | --- |
| no friction | Friction 0 instead of 0.4 |
| more friction | Friction 0.6 instead of 0.4 |
| fixed sides | The cell cannot become wider or narrower on average |
| no neighbours | Walls pass through the walls of neighbouring copies |
| two plates | One cell between two smooth, rigid plates, instead of endless copies above each other |
| hardly any flaw | A random waviness of 1% of the wall thickness, without the flaw of 5% in the shape of the buckling pattern |
| larger flaw | The flaw in the shape of the buckling pattern has a size of 20% of the wall thickness instead of 5% |
| four cells | A block of 2 × 2 cells that repeats, as the official recipe asks |
| sixteen cells | A block of 4 × 4 cells that repeats. Only for the 14 cells that have fewer than 4,000 elements, because the others would take longer than the time limit. |

## Main results

1. For each rule: the change of the energy taken up to 40% strain and of the plateau stress, as the median and the largest value of all cells.
2. The share of the 190 pairs of cells whose order changes. Cells are ordered by this energy divided by the solid share.
3. For comparison, the same numbers for the finer mesh of the study plane_calibration. A change by a rule only matters if it is larger than the numerical doubt.
4. **Is the official block large enough?** The change of the energy from four to sixteen cells.

## What was known beforehand

One cell, the square with 15% solid, was calculated to test the program. The block of four cells took in 59% less energy than the single cell. A single repeating cell can only fold in a pattern that is the same in every cell, while a larger block may also use patterns that alternate from cell to cell. The block of sixteen cells was added to the plan because of this trial, before any other cell was calculated.

A small mirror-symmetric cell of the test suite showed the influence of the flaw. At 20% strain, its stress was 25.9 MPa without the flaw in the shape of the buckling pattern, 21.4 MPa with the official size of 5%, 18.0 MPa with 10%, and 10.3 MPa with 20% of the wall thickness. A perfectly symmetric cell folds in a symmetric way, which costs more energy than the way that a real part finds.

## Rules

- A run that ends early has no energy up to 40%. It is counted and listed.
- The longest time for each run is five hours.

## Added on 25 December 2026

- **Version of the recipe.** The runs use version 0.5 instead of 0.3. The later versions only added checks for unusual cases. We compared the curves of the normal rules with those of the study plane_calibration, and they are exactly the same.
- **The rule "two plates" was calculated twice.** In the first calculation, a cell between plates had no slow start and no flaw in the shape of its first buckling pattern, because the buckling analysis did not work between plates yet. Thin walls can then be squeezed too fast, an error that we know from the study [plane_calibration](../plane_calibration/PLAN.md). The analysis was extended on this day, and the rule was repeated for all 20 cells. Only the second calculation counts.
- **Runs that ended a hair before 40% strain**, for example at 39.99%, count as complete.
- **An extra: a quick buckling calculation.** The first results showed that a block of cells takes in far less energy than a single cell in about half of the cells. So we asked whether this can be known beforehand. The command `run.py patterns` calculates at which stress one cell, a block and an endless sheet begin to buckle. This question was asked after the first results were known, so its answer is a finding and not a test of a prediction.
