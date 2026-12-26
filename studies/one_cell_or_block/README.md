# Can a quick calculation tell whether a single repeating cell is enough?

**Question.** The study [rules_matter](../rules_matter) showed that a single repeating cell can take in far more energy than a block of 2 × 2 cells. A quick calculation of the first buckling seemed to tell the two kinds of cells apart. Does this also work for cells that nobody has seen before?

**Answer.** Not as a simple yes or no. Our rule was right for eight of twelve new cells. We had asked for 80%, so **the rule failed.** But the calculation is still useful, because it roughly tells how much energy is lost: the lower the buckling stress of the block, the larger the loss.

![Energy of the block against its buckling stress, both as a share of the single cell. Most cells of the first study form two groups. The new cells fill the space between them. The lower the buckling stress, the lower the energy, but the points scatter widely around the line. Four new cells lie outside of the area that the rule predicted.](prediction.png)

*Each point is one cell. The grey areas show what the rule predicted. On the dashed line, the energy falls in the same proportion as the buckling stress.*

## Result

The predictions were [published](PLAN.md) before the first cell was crushed.

| Cell | Buckling stress of the block, as a share of the single cell | Prediction | Change of the energy in the crushing test | Right? |
| --- | --- | --- | --- | --- |
| 113 | 57% | The block is weaker | −37% | Yes |
| 114 | 24% | The block is weaker | −66% | Yes |
| 115 | 63% | The block is weaker | −16% | **No** |
| 116 | 44% | The block is weaker | −51% | Yes |
| 117 | 47% | The block is weaker | −36% | Yes |
| 118 | 98% | One cell is enough | +10% | **No** |
| 119 | 35% | The block is weaker | −37% | Yes |
| 120 | 77% | One cell is enough | −24% | **No** |
| 121 | 61% | The block is weaker | −27% | Yes |
| 122 | 42% | The block is weaker | −48% | Yes |
| 123 | 66% | One cell is enough | −32% | **No** |
| 124 | 87% | One cell is enough | −10% | Yes |

"The block is weaker" means at least 25% less energy, and "One cell is enough" means a change below 10%.

## Why did the rule fail?

When we wrote down the rule, 16 cells of the first study were finished. None of them lay between 59% and 70% of the buckling stress. So the cells seemed to form two separate groups, and we drew a sharp border through the empty space. The new cells fill this gap. There is no border, only a gradual change.

Three more cells of the first study were finished later, and one of them breaks the rule as well. For random cell 104, the theory sees no difference between the block and the single cell, but the block takes in 44% less energy.

This is a common trap: a rule that fits old results perfectly can still be wrong. It only takes a dozen new cases to find out, if the prediction is written down first.

## What remains

- **The size of the loss follows the buckling stress.** In a typical new cell, the energy of the block, as a share of the single cell, lies 10 percentage points above the buckling stress. The largest difference is 29 points. We saw this only after the results, so it is again an observation and not a tested rule.
- **The card uses the calculation as a warning and not as a verdict.** It compares the tested block with an endless sheet and warns below 95% of the buckling stress. Eleven of the twelve new cells lie below this limit, and the energy of their blocks was 10% to 66% lower.

## How it was calculated

Twelve random plane cells were squeezed by 40% with the own engine and its coarser mesh, once as a single cell and once as a block of 2 × 2 cells. Everything else is as in the study [rules_matter](../rules_matter). The material is one hard plastic.

## Repeat it

```bash
python studies/one_cell_or_block/run.py predict out
python studies/one_cell_or_block/run.py run out --cell random-114
```

The first command takes about a minute, and the second one from ten minutes to many hours. [RUNS](../../project/RUNS/README.md) leads to the complete printed output.
