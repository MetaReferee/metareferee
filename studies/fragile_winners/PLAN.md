# Plan: are the best cells fragile?

Written on 27 December 2026, before the calculation. Anything that is added later is marked as an extra.

## Question

A search for the best design always looks at perfect cells. A printed cell is never perfect. It could be that the winners of a search are special: perhaps they are so good only because everything in them fits perfectly, and a small flaw takes their lead away. Do the best cells lose more energy through small flaws than ordinary cells do? And do they stay among the best?

## Cells

All cells come from the data set [MR-2D](../../datasets/mr_2d): 5,000 plane cells of one hard plastic with their crushing curves. Heavy cells take in more energy, so all cells are sorted by their share of solid and cut into 20 groups of about 250 cells, as in the study [stiffness_and_crushing](../stiffness_and_crushing). From each group, we take

- **two winners:** the cells with the most energy up to 40% strain;
- **two ordinary cells:** drawn at random (seed 20261227) from the other cells that do not belong to the best tenth.

This gives 40 winners and 40 ordinary cells. Cells whose test ended before 40% strain take part as well. Behind the end of a test, the last stress counts, as in the data set.

## Flaws

The outline of a block of 2 × 2 cells moves in and out by a smooth random distance. Its standard deviation is 1% of the width of a cell, and it changes over 10% of the width. So all four cells of a block are different. These are the flaws of the study [imperfect_crushing](../imperfect_crushing). Each cell gets one perfect copy and eight flawed ones, 720 runs in total.

## Test

The recipe `crush-cell-2d-data` of the data set, up to 40% strain. The perfect copy goes through the same steps as the flawed ones. If its energy differs by more than 5% from the value in the data set, the cell is listed, but it stays in the study.

## Main results

1. **The typical loss.** For each cell, the median change of the energy over its eight flawed copies, compared with the perfect copy. Then the median over the 40 winners and over the 40 ordinary cells, and the difference of both. The range of 95% comes from drawing the cells of both kinds again, 2,000 times.
2. **Do they stay winners?** The share of the 40 winners whose typical flawed copy still has more energy than the limit of the best tenth in its group of perfect cells.

A run that ends before 20% strain has no result. A cell with fewer than five flawed copies with a result is left out and named.

## How we will read the answer

| Result | Our words |
| --- | --- |
| The winners lose at least 3 percentage points more, and the range of the difference lies on one side of zero | The best cells are fragile. A search must test flawed copies. |
| The range contains zero | We see no sign that the best cells are more fragile than others. |
| Anything else | There is a difference, but it is small. |

## What we expect

The winners lose about 5% in a typical flawed copy and the ordinary cells about 2%. Three in four winners stay in the best tenth.

## Further results

- The spread of the copies: how far the best and the worst copy of a cell lie apart, for both kinds.
- Cells that snap or whose energy account is off by more than 2% are counted.
