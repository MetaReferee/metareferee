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

<!-- results -->
The finished networks are being trained. Their numbers will follow here.
<!-- end -->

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
5. **Test.** The numbers above come from 504 cells that played no part in any of these steps. They do not resemble any cell of the training, see [split.py](../../datasets/mr_2d/split.py).

<!-- experiments -->
Experiments with less data, with fewer inputs and with families that the network has never seen are running. Their numbers will follow here.
<!-- end -->

## Repeat the training

```bash
pip install jax optax
python training/fast_guesser/prepare.py datasets/mr_2d/house-plastic-1.npz numbers.npz     # 40 minutes
python training/fast_guesser/train.py datasets/mr_2d rough.npz --level rough                            # 25 minutes
python training/fast_guesser/train.py datasets/mr_2d instant.npz --level instant --work unfinished      # 3 hours
```

The first command is only needed for new data, because the numbers of MR-2D come with the data set. The times belong to an ordinary computer with two processor cores and without a graphics card. With `--work`, a training that was interrupted goes on where it stopped.

Nearly all of the computing went into the examples and not into the networks: the crushing tests took 437 hours of one processor core, and both trainings together less than seven.

The finished networks are in [src/metareferee/data/guess](../../src/metareferee/data/guess). They are used with numpy only. A test compares their answers with those of the training program.
