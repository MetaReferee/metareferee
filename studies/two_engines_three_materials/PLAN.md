# Plan: do two separate crushing programs agree in three materials?

Written on 25 December 2026, before the study started. The plan must not change after the first result. Anything that is added later is marked as an extra.

## Question

Track C trusts a curve only if two separately written programs agree about it. The study [plane_calibration](../plane_calibration) compared both programs for 20 cells of hard plastic. Rubber and steel behave very differently: rubber springs back and hardly changes its volume, and steel is stiff and gets harder while it is bent. Do the programs also agree there?

## The 60 designs

| Material | Designs | State |
| --- | --- | --- |
| Hard plastic, `house-plastic-1` | The 20 cells of plane_calibration, with the random cells 101 to 112 | Known before this plan was written: the typical distance is 1.4%, and 18 of 20 cells stay below 8%. They were calculated with recipe 0.3. The changes since then do not touch these runs. |
| Rubber, `house-rubber-1` | Twelve new random cells, `random_cell(201)` to `random_cell(212)`, and eight textbook cells | New |
| Steel, `house-steel-1` | Twelve new random cells, `random_cell(301)` to `random_cell(312)`, and eight textbook cells | New |

The eight textbook cells are the honeycomb, the square, the triangle and the re-entrant honeycomb, each with 15% and with 30% solid. They are the same in all three materials. Nobody has looked at pictures or results of the new random cells.

## What is calculated

Each cell is crushed once with the own engine and once with the engine fedoo, on the same mesh with at least four elements across the thinnest wall. The recipe is `crush-cell-2d`, version 0.8, with the same two changes as in plane_calibration: one cell instead of a block of 2 × 2, and 40% strain instead of 60%. Each run may take three hours. A run that is stopped counts up to the strain that it reached.

## Main result

The curve distance between both programs, up to the strain that both reached, as defined in `tracks/crushing.py::distance`. The written plan of the project asks for two limits over all 60 designs:

1. The median is at most 3%.
2. At least 57 of 60 designs stay below 8%.

Two cells of hard plastic miss the second limit already: cell 108 is 20% apart, and cell 107 has no result on the coarse mesh. So the second limit only allows one more in the 40 new designs.

## Rules

- No cell is left out. A cell with a failed run, or with a run that ends before 5% strain, counts as not fulfilled.
- If a cell misses the limit, we look for the reason. If the reason is an error, it is corrected, all cells of this material are calculated again, and both rounds are published.

## What this study cannot show

Both programs use the same mesh and the same table of the material, so an error in one of these stays hidden. Agreement with real tests is another question.
