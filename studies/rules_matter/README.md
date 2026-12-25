# How much do the rules of a crushing test change its result?

**Question.** Every group crushes its designs under its own rules. Can the numbers be compared at all?

**Answer.** Only if the rules are the same. One rule matters far more than all others: **how many cells are calculated together.** In eight of 16 plane cells, a block of 2 × 2 cells took in 34% to 86% less energy than a single cell that repeats. In eight other cells, the change was below 5%. The order of two cells changed in 20 of 120 pairs.

A quick calculation of the buckling stress gives a hint beforehand. The referee now makes it for every design, and the card warns if a large part may be weaker than the tested block.

![A square grid and a random cell after 20% strain, each calculated once as a single repeating cell and once as a block of 2 × 2 cells. In the single cell of the square grid, all walls bulge in the same way. In the block, the upper row leans to one side and the lower row to the other. The diagrams show that the block bears far less stress.](one_cell_or_block.png)

*Left: a single cell, drawn four times. Middle: a block of 2 × 2 cells. Both are shown after 20% strain. Right: the curves of both.*

## Why is a single cell not enough?

In a single cell that repeats, every copy must do the same thing at the same time. In a block, one row can lean to the left and the next one to the right. This needs much less force. A real part consists of many cells, so it can also find the easier way.

Two checks speak against an error of the program:

- **The theory says the same.** Classical buckling theory gives the stress at which the walls begin to bend sideways. In the cells with a large change, this stress is only 16% to 59% of the one for a single cell. In the cells with a small change, it is 70% to 100%.
- **The second engine confirms the loss.** We repeated five blocks with the separately written engine, among them the most extreme one. In the block of random cell 106, it finds 86% less energy than our own engine finds in the single cell. The curves of both engines differ by 1.2% to 9.1% (`results/second_engine.csv`).

## All rules

![Left: the change of the energy for each cell and each changed rule. For the block of cells, the points form two groups, one near zero and one between 34% and 86% below. For all other rules, most points lie near zero. Right: the energy of the block against its buckling stress, both as a share of the single cell. Cells whose buckling stress stays the same also keep their energy.](rules.png)

*Left: each circle is one cell. Right: the same cells as in the first row on the left.*

| Changed rule | Cells | Typical size of the change | Largest change | Pairs of cells that change their order |
| --- | --- | --- | --- | --- |
| A block of 2 × 2 cells instead of one cell | 16 | 19.2% | −86% (random cell 106) | 20 of 120 |
| A block of 4 × 4 cells instead of one cell | 10 | 32.2% | −86% (random cell 106) | 8 of 45 |
| One cell between two smooth plates | 18 | 13.8% | +46% (re-entrant honeycomb, 15% solid) | 5 of 153 |
| The cell cannot become wider or narrower | 18 | 8.5% | +22% (random cell 109) | 5 of 153 |
| The flaw in the shape of the first pattern has 20% of the wall thickness instead of 5% | 18 | 2.7% | −25% (random cell 106) | 4 of 153 |
| Only a random flaw of 1%, and none in the shape of the first pattern | 18 | 1.4% | +14% (random cell 106) | 2 of 153 |
| No friction | 18 | 1.6% | −42% (random cell 108) | 4 of 153 |
| Friction of 0.6 instead of 0.4 | 18 | 0.2% | +5% (random cell 108) | 0 of 153 |
| Walls can pass through neighbouring copies | 18 | 0.1% | −20% (random cell 106) | 7 of 153 |

*The energy is counted up to 40% strain and divided by the share of solid material. The typical size is the median, without the sign. For the first two rules, it says little, because the cells form two groups.*

**Without a result for the block:** random cells 104, 107, 108 and 111. The walls of cell 104 are so thin that its mesh is very fine, and the time limit ended its runs too early. The coarse mesh of cell 107 falls into separate parts. A block of cell 108 begins to buckle at 0.1% strain already, so its slow start alone takes more than five hours. A block of cell 111 needs more than five hours, because its mesh is fine as well.

- **Friction** hardly matters for most of these cells. In four of them, the energy changes by more than 5% without it. The random cell 108 even loses 42%.
- **Contact with the neighbours** matters in cells that fold far enough to touch their copies. In four cells, the energy changes by more than 5% if walls can pass through the neighbours.
- **Two plates** make a single cell stronger, by 14% in the typical case. They hold the walls at the top and at the bottom, so these cannot turn.
- **The size of the flaw** changes the energy by 3% in the typical case, but by up to 25% in one cell.

## Is the official block of 2 × 2 cells large enough?

Often, but not always. In 10 cells, a block of 4 × 4 cells could be calculated within five hours. It changed the energy by −20% to +13%, compared with 2 × 2 cells. The largest loss was in the square, 15% solid, and the largest gain in the triangle, 30% solid.

The quick calculation can go further than any block. It looks for the first buckling pattern of an endless sheet, which may repeat after 1, 2, 3, 4 or 8 cells ([explanation](../../docs/design.md)). In 9 of 20 cells, an endless sheet would begin to buckle at less than 95% of the stress of the official block. The card of such a cell now says so. The square grid with 15% solid is an extreme case: its columns lean to and fro in waves of eight cells or more, and it begins to buckle at 64% of the stress of the block.

## What this means

- **Compare only numbers that were made under the same rules,** and ask for the number of cells first.
- **Data made with single cells can teach a computer the wrong thing.** A program that learns from them may prefer cells that look strong only because the calculation forbids their weak pattern. This is our conclusion from the numbers above. We have not tested it with a learning program.
- **A rule that hardly matters for one cell can decide the result of another one.** Nobody can leave out a rule because it did not matter in a first example.

## Limits

- The runs use only the own engine and its coarser mesh. In the study [plane_calibration](../plane_calibration), a finer mesh changed the curve by less than 5% in 15 of 20 cells.
- All cells are plane, and the material is one hard plastic.
- The quick calculation treats the material as elastic and all strains before buckling as small. For thick walls, it is only a hint.
- The connection between the quick calculation and the energy was found after the first results were known. A [test with twelve new cells](../one_cell_or_block) then showed that it is real, but gradual. A sharp border between "one cell is enough" and "one cell is not enough" does not exist.

## Some runs were repeated

On 25 December 2026, we found a fault in our own engine: stressed walls that swing quickly gained or lost energy from nothing ([our own errors](../../project/ERRORS.md)). Each run keeps an energy account, so we could tell which runs may be wrong. It was off by more than 0.2% in eight runs of this study. We calculated them again with the corrected engine, and this page shows the new results.

- **Results that changed:** in the block of 4 × 4 cells of the re−entrant honeycomb, 15% solid, the energy changed by +4.2% and the curve by 14.5%; in the block of 4 × 4 cells of the square, 15% solid, the energy changed by +1.6% and the curve by 9.7%.
- **Results that stayed the same:** in the other six runs, the curves moved by less than 0.25%.
- **A control:** we also repeated nine runs whose account had been in order. Their curves moved by less than 0.02%.

## Repeat it

```bash
python studies/rules_matter/run.py run out --cell square-15
python studies/rules_matter/run.py report out
python studies/rules_matter/run.py patterns out
python studies/rules_matter/run.py run out --cell square-15 --rule "four cells" --engine fedoo-crush
```

The first command takes from half an hour to many hours for each cell. The last one asks the second engine, which needs its [plug-in](../../plugins/metareferee-engine-fedoo). The [plan](PLAN.md) was written before the calculation, and it says what was added later. `results/` holds the energies, all curves and the buckling patterns. [RUNS](../../project/RUNS/README.md) leads to the complete printed output.
