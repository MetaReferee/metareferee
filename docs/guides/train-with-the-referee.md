# Let a program learn from the referee

A program that proposes cells can learn by trial and error: it proposes a cell, hears how good it was, and tries again. It needs thousands of such answers. The official test takes from ten minutes to four hours for one cell, so it cannot be the teacher for every step.

This guide shows a teacher with three levels:

| Level | What happens | Time for one answer |
| --- | --- | --- |
| `instant` | The [fast guesser](../../training/fast_guesser) looks at the cell | About half a second |
| `rough` | A very rough crushing test, corrected by the guesser | About ten seconds |
| `official` | The real test of the referee | From ten minutes to four hours |

[This notebook](../../examples/design_a_cell.ipynb) shows the simplest use of the teacher in five minutes: a plain search for a cell with a wanted curve, without any training.

## A first lesson

```python
import numpy as np

from metareferee.teacher import Teacher

teacher = Teacher("mr-2d-dev")  # 100 wanted curves
name = teacher.names[0]

cell = np.zeros((96, 96), bool)  # a picture that repeats in both directions, True is solid
cell[:12] = cell[:, :12] = True  # one upright wall and one flat wall

lesson = teacher.judge(name, cell)
print(lesson.reward, lesson.reason)
```

The reward is 1 if the curve is exactly the wanted one, and 0 if it is useless. More precisely, it is 1 minus the [curve error](../design.md#16-measurements). A cell that falls apart or carries no load gets 0, and `lesson.reason` says why. The load presses along the second direction of the picture.

## A small program that learns

This one changes a cell at random and keeps every change that brings a higher reward. After some hundred steps, the cell is usually much better than at the start.

```python
from scipy import ndimage

rng = np.random.default_rng(1)
best = teacher.judge(name, cell)
for step in range(20):  # a real search needs some hundred steps
    push = ndimage.gaussian_filter(rng.normal(size=cell.shape), 6, mode="wrap")  # a smooth random field
    depth = ndimage.gaussian_filter(cell.astype(float), 1.5, mode="wrap")  # the outline becomes a slope
    changed = depth + 0.15 * push / push.std() > 0.5
    lesson = teacher.judge(name, changed)
    if lesson.reward > best.reward:
        cell, best = changed, lesson
        print(step, round(best.reward, 3))
print(teacher.spent, round(teacher.seconds), "seconds")
```

## Three rules for honest learning

1. **Learn with your own wanted curves, and look at a set of the referee at the end.** `Teacher` also accepts a `TargetSet` that you made yourself.
2. **Do not trust the guesser alone.** A program that learns long enough finds cells that please the guesser and disappoint the referee. Check the best proposals with `level="rough"`, and the final ones with `level="official"`.
3. **Count the answers.** `teacher.spent` holds their number. A [submission](submit-a-method.md) must state how many simulations its training needed.
