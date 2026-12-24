# Plan: does the result depend on the speed of the test and on the stiffness of the contact?

Written on 24 December 2026, before the study started. One result was known beforehand: for the triangle cell with 15% solid, the first peak of the stress depends strongly on the speed. This was found while the results of the study [plane_calibration](../plane_calibration) were read, and it is the reason for this study.

## Question

The own crushing engine follows the motion of the cell. A real test is far slower than the simulated one, and two real surfaces do not push each other away with springs. The results are only useful if these two simplifications hardly matter.

## Sample

The same 20 plane cells as in the study plane_calibration. No cell is left out.

## Calculation

Recipe `crush-cell-2d` 0.2 with one cell instead of 2 × 2, a strain of 40% and the check mesh (4 elements across the thinnest wall). Three runs for each cell:

1. as the recipe says;
2. with **half the loading speed**;
3. with **contact springs that are twice as stiff**.

## Main results

1. The curve distance between run 1 and each of the other two. The written plan of the project asks for less than 5% in four of five cells, and for less than 10% in 19 of 20 cells.
2. The change of the first peak and of the plateau stress.

## Rules

- A run that ends early counts up to the strain that it reached. A cell without a curve counts as not fulfilled.
- Run 1 repeats a run of the study plane_calibration, probably on another computer. Any difference between both is reported.
