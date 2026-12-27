# The fast guesser: what would the crushing test say?

A complete crushing test of one cell takes from ten minutes to four hours. Whoever searches for good cells has to look at thousands of them. The fast guesser helps with the first look: it expects a whole stress curve in a moment, and it says how sure it is.

**A guess never gives a score.** It only tells which cells are worth a real test.

```bash
metareferee guess my-cell.json                  # about half a second
metareferee guess my-cell.json --level rough    # about ten seconds
```

```python
from metareferee.guess import guess

g = guess(design, level="rough")
g.strain, g.stress_MPa  # the expected curve up to 40% strain
g.low_MPa, g.high_MPa  # the whole real curve lies in this range in about nine of ten cells
```

## Two levels

| Level | How it works | Time |
| --- | --- | --- |
| `instant` | Five small networks look at the picture of the cell and at 38 quick numbers. Such a number is, for example, the thickness of the walls, or the stress at which the walls begin to buckle. | About half a second |
| `rough` | First, the cell is crushed with a very rough mesh and too fast. Five networks have learned how such a curve must be corrected. | About ten seconds |

A network is a long chain of simple calculations whose numbers were set by examples. Here, the examples are the cells of the data set [MR-2D](../../datasets/mr_2d).

## How good is it?

![Five cells and their curves](guesses.png)

*The picture shows typical guesses of the instant level. Each cell comes from the testing part of the data set, so the networks have never seen it. For each of the five families, we show the cell with the middle error: half of the cells of this family have a smaller error, and half have a larger one.*

<!-- quality -->
| Against the official test, 160 cells | `instant` | `rough` |
| --- | --- | --- |
| Typical error of the curve (median) | 7.9% | 6.0% |
| Average error | 10% | 7.7% |
| Complete curves inside the stated range (promised: 90%) | 94% | 96% |
| Cells of the best tenth for energy that the guess also puts into its best tenth | 94% | 88% |
| Time for one cell | 0.6 s | 8 s |

| Against the coarser test of the data set, 504 cells | `instant` | `rough` |
| --- | --- | --- |
| Typical error of the curve (median) | 7.9% | 5.1% |
| Nine in ten cells stay below | 22% | 15% |
| Typical error, honeycomb | 5.4% | 4.6% |
| Typical error, re-entrant | 9.6% | 12% |
| Typical error, noise | 8.5% | 4.8% |
| Typical error, symmetric | 12% | 4.7% |
| Typical error, voronoi | 6.0% | 3.6% |
| Cells of the best tenth for energy that the guess also puts into its best tenth | 86% | 92% |
<!-- end -->

**What the error means.** An error of 8% means that the distance between the guess and the real curve is typically 8% of the real stress. [This guide](../../docs/guides/predict-a-curve.md#3-get-your-score) gives the exact rule. For comparison: whoever only knows the weight of a cell and expects the average curve for this weight is typically wrong by 35%. The table of all [baselines](../../baselines/README.md#track-p-predict-the-curve-of-a-cell) shows more simple methods.

**What we wanted to reach.** These limits stood in the plan of the project before the first network was trained:

<!-- requirements -->
| What we asked for | `instant` | `rough` |
| --- | --- | --- |
| The typical error is at most 8% for families that the network knows | **Yes.** 7.9% | **Yes.** 5.1% |
| It is at most 15% for a family that the network has never seen | **No.** At worst 41% (symmetric) | **Yes.** At worst 15% (re-entrant) |
| 87% to 93% of all complete curves lie inside the stated range | **No.** 94% | **No.** 96% |
<!-- end -->

The answers have three consequences.

- **Do not trust the instant level for a new kind of cell.** Its small errors only hold for cells that resemble the cells of the training. For a family that it has never seen, the errors are two to three times as large (at worst 41%), and many curves then leave the stated range (see the last table under [Experiments](#experiments)). The rough level is much safer there, because it has seen a real crushing test of the cell, even if it was a very rough one.
- **The stated ranges are a little too wide.** More curves lie inside than we promise. This is the safe side, but it is not exact. Part of the difference can be chance: with 160 cells, the share can easily be two or three points higher or lower.
- **The guesser remains experimental,** like the crushing tests from which it has learned.

## What it cannot do

- **It only knows what it has seen:** square cells of one hard plastic that repeat in all directions, between 15% and 60% solid, with walls that are thicker than 7.5% of the cell. For rubber or steel, there is no guesser yet.
- **It follows the test and not reality.** The examples are calculated curves.
- **The examples come from a coarser mesh than the official test.** Between the two lies a typical distance of 4%, so even a perfect guesser could not do better.
- **Sudden snaps are hard to foresee.** Some cells fold in several ways, and a tiny change decides which one happens.

## How it was trained

1. **Data.** 3,852 cells with the coarse crushing test, which takes about three minutes of computing for each of them. The instant level also learns from 19,367 further cells of which only the very rough test is known. This test takes eight seconds. Another 494 cells served for choosing the settings.
2. **What the networks learn.** The logarithm of the stress at 40 strains, described as a mixture of ten typical shapes. The rough level learns the correction of the rough curve.
3. **Pictures.** In each step of the training, the pictures are shifted and mirrored at random, because this changes nothing about a cell that repeats.
4. **Honest ranges.** Each of the five copies leaves out a fifth of the cells. Its errors on these cells teach a tiny extra network which kinds of cells are difficult. The width of all ranges is then chosen with the tuning cells, so that nine in ten complete curves lie inside. This method is known as conformal prediction.
5. **The step to the official test.** The examples come from the coarser test, so the ranges were still too narrow for the official test: only 84% (`instant`) and 85% (`rough`) of 80 official curves lay completely inside. These 80 cells belong to the set `predict-2d-dev`. We made all ranges wider by one common factor, 1.10 for `instant` and 1.23 for `rough`, so that nine in ten of these curves lie inside.
6. **Test.** The numbers above come from 504 cells that played no part in any of these steps, and from 160 of them that also went through the official test. They do not resemble any cell of the training, see [split.py](../../datasets/mr_2d/split.py).

## Experiments

We trained the networks again and again with one change at a time. All numbers are typical errors against the coarser test, for the 504 cells of the testing part. A dash means that this training was not done or is still running. These experiments ran on the free computers of GitHub. To save time, each one used three copies of the network in place of five, and shorter trainings. So their errors are a little larger than in the tables above, and they should only be compared with each other.

<!-- studies -->
| Share of the training cells | `instant` | `rough` |
| --- | --- | --- |
| 10% | 10% | 6.1% |
| 25% | 9.0% | 5.6% |
| 50% | 8.9% | 5.2% |
| 100% | 9.0% | 5.1% |

| What is changed | `instant` | `rough` |
| --- | --- | --- |
| Nothing | 9.0% | 5.1% |
| The network does not see the picture | 12% | 5.0% |
| It does not see the numbers for the shape | 9.2% | 5.0% |
| It does not see the stiffness, the stress and the buckling | 9.4% | 5.1% |
| The answers are mixed up | 55% | 54% |

| Family that is left out of the training | `instant` | `rough` |
| --- | --- | --- |
| honeycomb | 14%, 76% inside the range | 5.6%, 94% inside the range |
| re-entrant | 28%, 52% inside the range | 15%, 82% inside the range |
| noise | 27%, 72% inside the range | 6.4%, 87% inside the range |
| symmetric | 41%, 57% inside the range | 7.5%, 91% inside the range |
| voronoi | 14%, 75% inside the range | 4.4%, 98% inside the range |
<!-- end -->

- **More cells of the same kinds hardly help any more.** From a quarter of the training cells on, the error of the quick level stays at about 9%. The last table suggests that more *kinds* of cells would help more.
- **The picture matters, and the quick numbers hardly do.** Without the picture, the error of the quick level rises from 9% to 12%. Without some of the numbers, it stays nearly the same. At the rough level, none of this makes a difference, because the rough crushing test already tells nearly everything.
- **The test can fail.** In the row "The answers are mixed up", every training cell got the curve of another cell. A network cannot learn anything about shapes from such data, and indeed the errors become huge. If this row had shown small errors, our test would be worthless.
- **A new family is hard.** In the last table, the networks had never seen a single cell of the family for which the number is given. The second number says how many of its curves lay completely inside the stated range. We promise 90%, and for a new family this promise does not hold.

## Repeat the training

One command does everything: it trains both levels, makes their ranges right, scores them and writes the tables of this page. It takes about four hours.

```bash
pip install -e ".[test]" jax optax
bash training/fast_guesser/everything.sh
```

These are the single steps:

```bash
python training/fast_guesser/prepare.py datasets/mr_2d/house-plastic-1.npz numbers.npz     # 40 minutes
python training/fast_guesser/train.py datasets/mr_2d rough.npz --level rough                            # 25 minutes
python training/fast_guesser/train.py datasets/mr_2d instant.npz --level instant --work unfinished      # 3 hours

# make the ranges right for the official test (for the instant level in the same way)
python baselines/predict.py guesser - - predict-2d-dev guess.json --level rough
python training/fast_guesser/calibrate.py rough.npz guess.json

python training/fast_guesser/report.py      # write the tables of this page
```

The first command is only needed for new data, because the numbers of MR-2D come with the data set. The times belong to an ordinary computer with two processor cores and without a graphics card. With `--work`, a training that was interrupted goes on where it stopped.

Nearly all of the computing went into the examples and not into the networks: the crushing tests took 437 hours of one processor core, and both trainings together less than seven.

The finished networks are in [src/metareferee/data/guess](../../src/metareferee/data/guess). They are used with numpy only. A test compares their answers with those of the training program.
