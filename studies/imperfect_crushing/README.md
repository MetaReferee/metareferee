# Do small flaws of the outline change which cell takes in the most energy?

**Question.** A computer model is perfect, and a printed part is not. How much does the energy that a cell takes up change when its outline is slightly uneven? Does the ranking of cells survive?

**Answer.** It depends on the cell, and the energy of the perfect cell does not tell how sensitive it is. The same small flaws changed the typical energy by less than 3% in six of eleven cells, but cell 108 lost 26%. Single copies took up between 39% less and 38% more energy than the perfect cell.

The order of two cells changed in 2 of 55 pairs. In both of them, the lead was small, about 5%. With a lead above 10%, no pair changed its order. The study of [flawed lattices](../imperfect_lattices) found a similar rule for the stiffness, with many more designs.

![Change of the energy for eight flawed copies of each cell. The copies of cell 102 stay within 5% of the perfect cell. Most copies of cell 108 lose 24% to 39%.](energy_of_flawed_cells.png)

*Each circle is one flawed copy. The energy is counted up to a compression of 40% and divided by the share of solid material.*

## Result

| Cell | Energy of the perfect cell | Change in a typical flawed copy | Energy kept by nine in ten copies | Typical change of the curve | Largest change of the curve |
| --- | --- | --- | --- | --- | --- |
| 111 | 23.9 MJ/m³ | +1% | 96% | 4% | 7% |
| 105 | 23.6 MJ/m³ | −1% | 95% | 8% | 11% |
| 102 | 19.1 MJ/m³ | 0% | 98% | 4% | 7% |
| 101 | 18.6 MJ/m³ | −1% | 96% | 4% | 6% |
| 110 | 17.3 MJ/m³ | −6% | 89% | 10% | 18% |
| 103 | 16.6 MJ/m³ | −4% | 90% | 8% | 13% |
| 106 | 14.7 MJ/m³ | +5% | 95% | 13% | 21% |
| 109 | 12.6 MJ/m³ | −11% | 85% | 14% | 26% |
| 112 | 12.0 MJ/m³ | +3% | 93% | 5% | 14% |
| 108 | 8.7 MJ/m³ | −26% | 65% | 29% | 40% |
| 107 | 8.3 MJ/m³ | −1% | 81% | 14% | 31% |

"Energy kept by nine in ten copies" compares the perfect cell with the value that only one flawed copy in ten falls below. With eight copies, this number is rough. The "change of the curve" is the typical gap between two stress curves, as a share of their typical height ([formula](../../docs/design.md)).

**Cell 104 has no result.** Its walls are so thin that one run takes far longer than the limit of 100 minutes. All nine runs ended early, at 0% to 25% strain.

## What this means

- **A small lead proves little.** If two cells differ by a few percent in a perfect model, their printed versions may come out in the other order.
- **Sensitivity is a property of its own.** Cells 107 and 108 take up almost the same energy when they are perfect. With flaws, a typical copy of cell 107 keeps 99% of it, and one of cell 108 only 74%.
- **Weak cells suffer most.** The two weakest cells also have the widest spread. This is only a hint, because eleven cells are few.

## How it was calculated

Twelve random plastic cells from the study [plane_calibration](../plane_calibration) were squeezed by 40% with the own crushing engine: one perfect copy and eight flawed ones of each cell. In a flawed copy, the outline moves in and out by a smooth random distance. Its standard deviation is 1% of the cell width, and it changes over a distance of 10% of the cell width. The [plan](PLAN.md) was written before the first calculation.

This is the second round. In the first one, nine copies ended too early because of an error in the recipe, and other runs were stopped by the time limit. `results/round_1.csv` keeps that table. After a [correction of the engine](../../project/ERRORS.md), all 108 runs were repeated with version 0.1.0.dev1 of the software. The largest change of a curve was 0.23%. The table still shows the numbers of the second round.

## Limits

- The size of the flaws is an assumption. It does not describe a certain printer.
- The mesh is the coarser one of the recipe. In cells 106, 108 and 109, a finer mesh changes the curve by 8% to 12%, so small changes of these cells prove nothing.
- In 9 of 99 runs, the cell snapped to a new shape, and the energy of motion exceeded the limit of 1%. Just after such a point, the stress depends on the speed of the test.
- One plastic and one cell instead of a block of 2 × 2 cells.

## Repeat it

```bash
python studies/imperfect_crushing/run.py run out --cell 102
python studies/imperfect_crushing/run.py report out
```

The first command takes from five minutes to several hours for each cell. [RUNS](../../project/RUNS/README.md) leads to the complete printed output.
