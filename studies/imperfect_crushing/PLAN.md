# Plan: do small flaws of the outline change which cell takes in the most energy?

Written on 24 December 2026, before the study started. To test the program, two cells were squeezed by 3% beforehand.

## Question

Generators of designs are often ranked by the crushing curve of a perfect model. A printed outline is never perfect. How much does the energy that a cell takes in change when its outline is slightly uneven, and does the ranking of cells survive?

## Sample

The twelve random pixel cells `random_cell(101)` to `random_cell(112)`, the same as in the study [plane_calibration](../plane_calibration). No cell is left out.

## Calculation

- Recipe `crush-cell-2d` 0.2 with one cell instead of 2 × 2, a strain of 40%, and the check mesh. The own engine is used alone.
- The check mesh of cell 107 is too coarse for a very narrow connection and falls into separate parts. This was seen before the start. All copies of such a cell get the next finer mesh.
- One perfect copy and eight flawed ones of each cell. In a flawed copy, the outline moves in and out by a smooth random distance with a standard deviation of 1% of the cell width. The shift changes over a distance of 10% of the cell width. Copy number k of every cell uses the same random numbers.
- The perfect copy still has the tiny shape error of the recipe, which makes sure that buckling is not missed.

## Main results

1. The curve distance between each flawed copy and the perfect one: median and largest value.
2. The energy taken up to 40% strain, divided by the solid share: retention, which is the value that nine in ten copies exceed, divided by the perfect value. With eight copies, this is close to the lowest one.
3. The share of the 66 pairs of cells whose order by this energy changes when the median flawed copy takes the place of the perfect one, and when the retention is used.

## Rules

- A run that ends early counts up to the strain that it reached. A cell whose perfect copy does not reach 40% is listed as failed.
- The size of the flaws is an assumption. It does not describe a certain printer.
- The numerical uncertainty of this mesh is about 5%, as the study plane_calibration shows. Smaller changes of single curves prove nothing.

## Added on 25 December 2026: a second round

The first round, with recipe 0.2, is finished. Two things in it were wrong. Nine flawed copies of the cells 107 and 108 ended too early, because the program took a first closed gap for the end of the test. Another 29 runs reached the time limit of one hour, among them the perfect copies of the cells 101, 104 and 111. The recipe was also improved in the meantime: every cell now gets a small flaw in the shape in which its walls bend first ([DECISIONS](../../project/DECISIONS.md)).

The second round repeats everything with recipe 0.4 and a time limit of 100 minutes. The cells, the flaws, the questions and the rules stay the same. Cell 104 has very thin walls beside thick ones and would need about four hours for each run, so it will probably fail again. The table of the first round is kept in `results/round_1.csv`.
