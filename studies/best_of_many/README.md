# How much does "best of many" flatter a method?

**Question.** A program that proposes designs can make many proposals for the same wish. A paper can then show the best one of ten, a hundred or a thousand. How much does this improve the result, if the program itself stays the same?

**Answer.** A lot. With ten proposals instead of one, the typical error of our imagined programs falls by 34% to 64%. A program that draws at random, without any skill, looks as good as an expert with one try, as soon as it may try 159 times. **So a table must never compare methods with different numbers of tries.**

![Four falling lines. The typical curve error of a program without skill falls from 75% with one proposal to 14% with 100 proposals. The expert reaches 12.5% with a single proposal.](best_of_many.png)

## How we found out

No new crushing test was needed. The data set [MR-2D](../../datasets/mr_2d) holds the curves of thousands of plane cells. The curves of its 504 test cells play the wanted curves, and its 3,852 training cells with a curve are the possible proposals. Four imagined programs draw from them at random. The better the program, the smaller the group from which it draws:

| Program | It draws from | One try | Best of 10 | Best of 100 | Best of 1,000 |
| --- | --- | --- | --- | --- | --- |
| Without skill | all training cells | 75.4% | 26.9% | 14.0% | 8.2% |
| Beginner | the 10% whose curves lie closest to the wanted one | 22.2% | 13.9% | 8.2% | – |
| Advanced | the closest 3% | 16.3% | 10.3% | 6.6% | – |
| Expert | the closest 1% | 12.5% | 8.2% | – | – |

*Typical curve error (median over the 504 wanted curves). A dash means that the group is smaller than the number of tries.*

This is an artificial picture of skill. But here we know for certain which program is better, and in a real comparison nobody knows.

**How many tries make up for missing skill?**

| Weaker program | Tries that it needs to look as good as the next better one with one try |
| --- | --- |
| Without skill | 18, to look like the beginner |
| Beginner | 6, to look like the advanced program |
| Advanced | 5, to look like the expert |

## Were our expectations right?

Not quite. In the [plan](PLAN.md), we expected that ten tries halve the error of every program. For the three programs with skill, the error only falls by about a third. We also expected that a program without skill needs fewer than 100 tries to beat the expert. It needs 159.

## What follows

- **MetaReferee keeps separate tables** for one try, for ten tries and for a hundred tries. A submission names its number of tries, and the referee tests every proposed design.
- **When you read a paper,** look for the number of proposals behind each result. An error of 14% can mean a good program with one try, or no skill at all with a hundred tries.
- **More tries are not cheating.** They cost simulations. If they are counted openly, everybody can judge whether they were worth it.

## Limits

- The errors come from the coarse test of the data set and not from the official one.
- Real programs do not draw at random from a group. Their proposals often resemble each other, and then more tries help less than here.
- The results depend on the wanted curves. All of ours belong to real cells, so each of them can be reached.

## Repeat it

```bash
python studies/best_of_many/run.py out
```

This takes some seconds. `results/` holds both tables.
