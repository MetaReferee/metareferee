# Plan: how much does "best of many" flatter a method?

Written on 27 December 2026, before the calculation. Anything that is added later is marked as an extra.

## Question

Programs that propose designs can propose many of them for the same wish. Papers often show the best one of ten, a hundred or a thousand. More tries give a better best design, even if the program itself has not become better. How large is this effect, and can it turn the order of two methods around?

## Data

Only the data set [MR-2D](../../datasets/mr_2d), so no new crushing test is needed. The curves of its 504 test cells are the wanted curves. The 3,853 training cells are the designs that can be proposed. No training cell resembles a test cell. Curves are compared up to 40% strain with the usual curve error. Behind the end of a test, the last stress counts.

## The methods

Four imagined programs with different skill. Each one proposes designs at random from a group of training cells:

| Program | Group from which it draws |
| --- | --- |
| Without skill | All training cells |
| Beginner | The 10% of the training cells whose curves lie closest to the wanted one |
| Advanced | The closest 3% |
| Expert | The closest 1% |

This is an artificial picture of skill, but it has an advantage: we know exactly which program is better.

## Main results

1. The typical error (median over all wanted curves) of the best of 1, 2, 5, 10, 30, 100, 300 and 1,000 proposals, for each program. The average over all possible draws is calculated exactly and not by trial. A program whose group is smaller than the number of tries proposes its whole group.
2. For each pair of neighbouring programs: how many tries does the weaker one need to reach the error of the better one with a single try?

## What we expect

Ten tries halve the error of every program. The program without skill needs fewer than 100 tries to beat the expert with one try. If so, a table must never mix methods with different numbers of tries.
