# Plan: is a stiff cell also good at taking in energy?

Written on 27 December 2026, before the calculation. Anything that is added later is marked as an extra.

## Question

The stiffness of a cell can be calculated in a second. A crushing test takes minutes to hours. So it is tempting to search for the stiffest cell and to hope that it also takes in the most energy when it is crushed. How often is this hope right?

## Data

Only the data set [MR-2D](../../datasets/mr_2d), so no new crushing test is needed. It holds the crushing curves of 5,000 plane cells of one hard plastic, from five families. Their stiffness along the load is one of the quick numbers in `numbers.npz`. It comes from a separate calculation that knows nothing of the crushing test. Cells without a curve are left out, and no others.

At the time of writing, both columns exist, but nobody has compared them.

## Main results

Heavier cells are both stiffer and better at taking in energy, so cells of different weight say little. We sort all cells by their share of solid, and cut the list into 20 groups of about 250 cells.

1. **Pairs.** Take two cells from the same group. How often does the stiffer one also take in more energy up to 40% strain? A coin would be right in 50% of all pairs. We count all pairs of a group and average over the 20 groups. (In statistics, this number is `(1 + tau) / 2`, where tau is the rank agreement of Kendall.)
2. **The best tenth.** Pick the stiffest tenth of each group. What share of the tenth with the most energy is among them? Blind luck finds 10%.

The range of 95% comes from drawing the cells of each group again, with repetition, 500 times.

## How we will read the answer

| Pairs in the right order | Our words |
| --- | --- |
| Above 85% | Stiffness can replace the crushing test in a first search. |
| 70% to 85% | Stiffness helps to sort out bad cells, but it does not find the best ones. |
| Below 70% | Stiffness is a poor stand-in for the crushing test. |

## Further results

- The same two numbers for each of the five families, because one family could hide the others.
- The same two numbers for other quick guesses: the stress at which the walls begin to buckle, the stress at which a tenth of the solid begins to yield, and the smaller one of both. These also come from the quick numbers.
- The same for a very rough crushing test (recipe `crush-cell-2d-rough`), which takes about ten seconds.

## What we expect

Stiffness puts about three quarters of the pairs into the right order, and it finds less than half of the best tenth. The smaller one of buckling stress and yield stress does better, because walls that buckle early take in little energy.

## Added on 27 December 2026, before the second data set existed

The same question for lattices of struts in space, with the 5,000 lattices of [MR-Truss](../../datasets/mr_truss). Stiffness means the resistance against pressing along the load while the sides are free, from the stiffness matrix of the data set. Everything else stays the same: 20 groups of equal weight, energy up to 40% strain, both main numbers, and the two families one by one. The other quick guess is the stress at which the lattice begins to buckle. We expect the same answer as for the plane cells.
