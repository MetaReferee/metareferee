# Sets of target curves

Each file is one set of wanted curves for Track T, in the format that is explained in [Files and formats](../../../../docs/formats.md#a-set-of-target-curves-metarefereetarget-set1). All curves belong to hard plastic and to the recipe `crush-cell-2d` 0.9.

| Set | Curves of real cells | Wishes | Use it for |
| --- | --- | --- | --- |
| `mr-2d-dev` | 80 | 20 | Developing a method. You may look at the answers and tune your method with them. |
| `mr-2d-test` | 160 | 40 | The scoreboard. Please use it once, when your method is finished. |

**Curves of real cells.** Four in five targets are official crushing curves of cells from [MR-2D](../../../../datasets/mr_2d), so somebody can reach them. The cells of `mr-2d-dev` come from the tuning part of the data set, and those of `mr-2d-test` from its testing part. No method may train with these two parts. The five families of cells took turns.

**Wishes.** One in five targets was drawn by rule: a level, rising or falling stress, or two levels. Their strength lies in the range of the data set. Nobody knows whether a cell can fulfil them.

**Left out.** We chose 312 cells at random and took the first 240 whose official result was certain. Five cells did not take part: two calculations were cut off twice before they had ended, and the drawing of three cells depended a little on the processor. The others are spare cells, or their result was not certain enough by the rules of the recipe. [`tools/make_targets.py`](../../../../tools/make_targets.py) makes both files again.

The same 240 cells and their curves form the sets of Track P, see [the pictures and curves for predictions](../predictions/README.md). So a method that used the answers of one track must say so in the other one.
