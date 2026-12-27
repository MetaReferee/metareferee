# Predict a curve

You have a program that looks at a cell and says how it will behave when it is crushed. This guide shows how the referee scores such a program. No crushing test is needed for that, so the whole guide takes a few minutes.

## 1. Get the pictures

A set of cells holds pictures and their official crushing curves. There are two sets, and [this page](../../src/metareferee/data/predictions/README.md) explains where they come from:

- `predict-2d-dev` has 80 cells. Look at its answers as often as you like while you build your program.
- `predict-2d-test` has 160 cells. Use it once, when your program is finished.

```bash
metareferee prediction pictures predict-2d-dev pictures.npz
```

The file `pictures.npz` holds the array `solid` with one picture per cell, `name` with the names, and `strain` with the 41 strains at which your program should state a stress. True means solid. The load runs along the second direction of each picture, and the pattern repeats in both directions.

**One rule.** Your program must not be trained with these cells. If you train with [MR-2D](../../datasets/mr_2d), use only the training part that is listed in `split.json`. The other two parts hold these cells and cells that resemble them.

## 2. Write down your curves

This small program uses a rule instead of a trained network: the stress grows with the solid share to the power 3.3, and it stays level. The two numbers of the rule come from the training part of MR-2D.

```python
import json

import numpy as np

from metareferee.prediction import PredictionSet

cells = PredictionSet.load("predict-2d-dev")


def my_program(picture):
    """Put your own program here. This one only looks at how much of the cell is solid."""
    level = 148 * picture.mean() ** 3.3  # MPa
    stress = level * np.minimum(cells.strain / 0.02, 1)
    return stress, 0.1 * stress, 3 * stress


curves = {}
for name, picture in cells.pictures.items():
    stress, low, high = my_program(picture)
    curves[name] = {"stress_MPa": stress.tolist(), "low_MPa": low.tolist(), "high_MPa": high.tolist()}

answer = {
    "schema": "metareferee/predictions/1",
    "set": cells.name,
    "method": {"name": "Weight rule", "summary": "The stress depends only on the solid share."},
    "submitted_by": "Your name or group",
    "training": {"data": "MR-2D 0.1, training part", "simulations": 3852},
    "stated_share": 0.9,
    "curves": curves,
}
with open("predictions.json", "w") as file:
    json.dump(answer, file)
```

`low_MPa` and `high_MPa` are optional. They are the range in which the whole real curve should lie, and `stated_share` says how often you expect that. In this example, nine in ten curves should lie between a tenth of the predicted stress and three times this stress.

## 3. Get your score

```bash
metareferee prediction score predictions.json
```

It prints and saves:

- **The average capped error.** The error of one cell is the typical distance between your curve and the official one, as a share of the official stress. (To be exact: square all distances and add them up, divide by the same sum for the official stresses, and take the square root.) So 0 is perfect. Predicting no stress at all gives 1, and larger errors also count as 1, just like a cell without a curve.
- **The median error.** Half of the cells have a smaller error.
- **The best tenth.** The share of the most energy-absorbing cells that your program would have picked as well. For a program that searches for good cells, this matters more than the error.
- **The ranges.** The share of the real curves that lie completely inside your ranges. It should be close to the share that you stated. The score also says how wide the ranges are, because very wide ones are easy to get right and of little use.

## 4. Compare it with simple methods

The [baselines](../../baselines/README.md#track-p-predict-the-curve-of-a-cell) were scored in the same way. If your program is not better than the average curve of cells with the same weight, it has learned nothing about the shape. Even a perfect program keeps an error of about 4% if it was trained with MR-2D, because the curves of this data set come from a slightly simpler test than the official ones.

To share your score, add a folder with your `predictions.json` to [submissions](../../submissions), and say in the pull request which set of cells you used for your last decision. The rules are the same as for [designs](submit-a-method.md).
