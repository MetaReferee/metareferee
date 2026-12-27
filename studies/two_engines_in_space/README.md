# Do two separate crushing programs agree for lattices in space?

**Question.** For plane cells, two separately written programs crush every design, and their curves agree in 57 of 60 cases. Lattices in space are harder: struts bend in all directions, and they touch each other in many places. Do both programs agree there as well?

**Answer.** Nearly always. In a typical design, the two curves are 1.1% apart, and 18 of 20 designs stay below our limit of 8%. Our plan asked for 19, so one design is missing. Two lattices with very thick plastic struts are 9% and 12% apart. The mesh of this study is too coarse for them: with five small bricks across each strut instead of three, the distance falls to 2% and 0.3%. The study also led us to two errors in our own program.

![Each row is one of 20 lattices. In the first round, two lattices lay above the limit of 8%: the octet lattice of plastic with 10% solid and the body-centred lattice of rubber. After the corrections, both lie below 2%, but the simple cubic lattice and the diamond lattice of plastic with 20% solid lie above the limit. With four and five bricks across a strut, they also fall below it.](distances.png)

*Each row is one design. The distance is the typical gap between both curves, divided by their typical height ([formula](../../docs/design.md#16-measurements)).*

## What was done

The [plan](PLAN.md) was written before the first run. It names 20 designs: lattices of struts and smooth walls with 10% to 30% solid, 14 of hard plastic, three of rubber and three of steel. Our own engine and the second program, which uses the free library fedoo, crush the same small bricks with the same flaw by up to 50%. The two programs share no line of code that calculates forces. Our own engine follows the motion in very small time steps. The second program looks for the balance of forces after each step.

## Result

| What the plan asked for | Found in the second round | Met? |
| --- | --- | --- |
| The median distance is at most 3%. | 1.1% (0.9% without the simple cubic lattice with 20% solid, which had served as a trial) | Yes |
| At least 19 of 20 designs stay below 8%. | 18 of 20 (18 of 19 without the trial) | **No, one design is missing** |

- **After the first contact:** walls or struts touch each other in 17 of the 20 designs. The part of the curve behind this point is 1.3% apart in a typical design, and 15 of the 17 stay below 8%.
- **Energy:** up to 40% strain, both programs give the same energy within 3% for 18 designs. For the other two, it is 6% and 11%.
- **Reached strain:** the second program found no balance of forces beyond 31%, 45% and 49% strain for three designs. They count up to there.
- **Time:** our own engine needs between 4 seconds and 3 minutes for one test, and the second program between 2 and 28 minutes.

## Why two designs miss the limit

Both lattices have thick, short struts: the simple cubic one and the diamond one, each with 20% solid plastic. The two programs use the same bricks, but not the same rule for bricks that are bent. Such a brick must change its shape without changing its volume, and each program has its own way to allow this. With enough bricks, both ways give the same result. With only three bricks across a strut, they do not.

As an extra that was not part of the plan, we calculated both lattices again with more bricks:

| Distance between both programs | 3 bricks across a strut | 4 bricks | 5 bricks |
| --- | --- | --- | --- |
| Simple cubic, 20% solid | 9.4% | 5.9% | 2.1% |
| Diamond, 20% solid | 11.5% | 0.6% | 0.3% |

The official test uses four and five bricks. Its results suffer much less from this error, but they are not free of it: the stiffness of the diamond lattice is still 6% to 10% too low there ([table](../../docs/design.md#thick-lattices-and-voxels-in-space)).

## Why there are two rounds

In the first round, two designs missed the limit of 8%, and one had no result. The plan says what happens then: we look for the reason, and if it is an error, we correct it and calculate all designs again. Both rounds are published.

| Design | First round | Second round | What we found |
| --- | --- | --- | --- |
| Rubber, body-centred struts, 20% solid | 12.4% | 0.9% | **An error in our own engine.** Our bricks of rubber were too stiff when a strut bends. Another check, against an [exact drawing](../../verification/exact_struts.py) of the struts, showed that the stress of such a lattice was about 30% too high. |
| Hard plastic, octet struts, 10% solid | 9.1% | 1.9% | **Our test was too fast.** The struts of a perfect lattice stay straight until a small flaw grows into a bend, and this needs time. Now the test starts slowly and with a small flaw in the shape in which the lattice buckles first. |
| Rubber, octet struts, 20% solid | no result | 0.8% | GitHub's computer stopped twice during this run, without a message. We believe that its memory was full. In the second round, the run ended normally. |

The same search showed a third weakness, which both programs shared, because they use the same bricks: the bricks filled the sharp corners between struts, and this made lattices too stiff. Two programs with the same mesh can never notice such an error. It took a [third program](../../verification/exact_struts.py) to see it. The new bricks leave these corners open. So the shape of all lattices of struts changed between both rounds, and struts touch each other earlier. This is why some distances grew, although nothing else changed for these designs.

All corrections are described in [ERRORS.md](../../project/ERRORS.md) and [design.md](../../docs/design.md#thick-lattices-and-voxels-in-space).

## Limits

- **The mesh is coarse:** three bricks across each strut and two across each wall, so that the second program ends in time. This is good enough to compare two programs, but not to judge a design.
- Agreement between two programs with the same mesh says nothing about the error of the mesh itself. A table in [design.md](../../docs/design.md#thick-lattices-and-voxels-in-space) shows how large this error is.
- A single cell can fold in fewer ways than a large block.
- Both programs use the same table for the material. Agreement with real tests is another question.

## Files

- [`PLAN.md`](PLAN.md): what was fixed beforehand.
- [`results/round_1`](results/round_1), [`results/round_2`](results/round_2): the distances (`distances.csv`) and all curves (`curves.csv`) of both rounds.
- [`results/finer`](results/finer): the extra with four and five bricks across a strut.
- [`run.py`](run.py): the program.
