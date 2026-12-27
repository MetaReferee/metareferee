# Sets of cells for predictions

Each file holds pictures of cells and their official crushing curves, for Track P. The format is explained in [Files and formats](../../../../docs/formats.md#a-set-of-cells-for-predictions-metarefereeprediction-set1), and the guide [Predict a curve](../../../../docs/guides/predict-a-curve.md) shows how to use them.

| Set | Cells | Use it for |
| --- | --- | --- |
| `predict-2d-dev` | 80 | Developing a method. You may look at the answers and tune your method with them. |
| `predict-2d-test` | 160 | The scoreboard. Please use it once, when your method is finished. |

These are the cells of the [target sets](../targets/README.md) `mr-2d-dev` and `mr-2d-test`. The answers are public, because everybody can calculate them. So the rule is simple: do not train with these cells, and not with any cell from the tuning or testing part of [MR-2D](../../../../datasets/mr_2d).
