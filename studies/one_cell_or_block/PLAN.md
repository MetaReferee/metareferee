# Plan: can a quick calculation tell whether a single repeating cell is enough?

Written on 25 December 2026, before any of these cells was crushed. The predictions below are already calculated and stored in `results/prediction.csv`. The plan must not change after the first result. Anything that is added later is marked as an extra.

## Question

The study [rules_matter](../rules_matter) crushed 20 plane cells, once as a single cell that repeats and once as a block of 2 × 2 cells. When this plan was written, 16 of them had a result. In eight cells, the block took in 34% to 86% less energy. In the other eight, the change was below 5%. A quick calculation of the first buckling separated the two groups perfectly. In the first group, the walls of the block begin to buckle at 16% to 59% of the stress of the single cell, and in the second group at 70% to 100%.

This was found after looking at the results. Such a rule can be a coincidence, so it needs a test with new cells.

## The twelve new cells

`random_cell(113)` to `random_cell(124)`, twelve random pixel cells of 96 × 96 pixels. Their numbers follow directly after those of the earlier studies. Nobody has crushed them before.

## The rule and its predictions

- **"The block is weaker":** the block begins to buckle below 65% of the stress of the single cell. Then the block takes in at least 25% less energy.
- **"One cell is enough":** the block begins to buckle at 65% or more. Then the energy changes by less than 10%.

The limit of 65% lies in the middle of the gap between the two groups of the first study.

| Cell | Buckling stress of the block, as a share of the single cell | Prediction |
| --- | --- | --- |
| 113 | 57% | The block is weaker |
| 114 | 24% | The block is weaker |
| 115 | 63% | The block is weaker |
| 116 | 44% | The block is weaker |
| 117 | 47% | The block is weaker |
| 118 | 98% | One cell is enough |
| 119 | 35% | The block is weaker |
| 120 | 77% | One cell is enough |
| 121 | 61% | The block is weaker |
| 122 | 42% | The block is weaker |
| 123 | 66% | One cell is enough |
| 124 | 87% | One cell is enough |

Three cells (115, 121 and 123) lie close to the limit, so mistakes are most likely there.

## Calculation

The crushing test is the one of the study rules_matter: recipe `crush-cell-2d`, own engine, coarser mesh, up to 40% strain. Each cell is crushed once alone and once as a block of 2 × 2 cells. The energy up to 40% strain counts.

## When does the rule pass?

At least 80% of the cells with a result must be sorted correctly. A change between 10% and 25% counts as wrong for both predictions.

A run that does not reach 40% strain within five hours has no result. This is likely for cell 119, whose mesh is ten times larger than those of most other cells.

## What this study cannot show

It tests one kind of cell, one plastic and one size of the block. It does not show that a block of 2 × 2 cells is large enough.
