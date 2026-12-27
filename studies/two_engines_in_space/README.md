# Do two separate crushing programs agree for lattices in space?

**Question.** For plane cells, two separately written programs crush every design, and their curves agree in 57 of 60 cases. Lattices in space are harder: struts bend in all directions, and they touch each other in many places. Do both programs agree there as well?

**Answer.** ANSWER

![FIGURETEXT](distances.png)

*Each row is one design. The distance is the typical gap between both curves, divided by their typical height ([formula](../../docs/design.md#16-measurements)).*

## What was done

The [plan](PLAN.md) was written before the first run. It names 20 designs: lattices of struts and smooth walls with 10% to 30% solid, 14 of hard plastic, three of rubber and three of steel. Our own engine and the second program, which uses the free library fedoo, crush the same small bricks with the same flaw by up to 50%. The two programs share no line of code that calculates forces. Our own engine follows the motion in very small time steps. The second program looks for the balance of forces after each step.

## Result

RESULT

## Why there are two rounds

In the first round, two designs missed the limit of 8%, and one had no result. The plan says what happens then: we look for the reason, and if it is an error, we correct it and calculate all designs again. Both rounds are published.

| Design | First round | What we found |
| --- | --- | --- |
| Rubber, body-centred struts, 20% solid | 12.4% | **An error in our own engine.** Our bricks of rubber were too stiff when a strut bends. Another check, against an [exact drawing](../../verification/exact_struts.py) of the struts, showed that the stress of such a lattice was about 30% too high. |
| Hard plastic, octet struts, 10% solid | 9.1% | Both programs agree within 1.7% until the thin struts touch each other at 43% strain. OCTET |
| Rubber, octet struts, 20% solid | no result | The second program needed more memory than GitHub's computers have (16 GB). MEMORY |

The same search showed a second weakness, which both programs shared, because they use the same bricks: the bricks filled the sharp corners between struts, and this made lattices too stiff. Two programs with the same mesh can never notice such an error. It took a [third program](../../verification/exact_struts.py) to see it. Both corrections are described in [ERRORS.md](../../project/ERRORS.md) and [design.md](../../docs/design.md#thick-lattices-and-voxels-in-space).

## Limits

- **The mesh is coarse:** three bricks across each strut and two across each wall, so that the second program ends in time. This is good enough to compare two programs, but not to judge a design. The official test uses four and five bricks.
- A single cell can fold in fewer ways than a large block.
- Both programs use the same table for the material. Agreement with real tests is another question.
- LIMITS

## Files

- [`PLAN.md`](PLAN.md): what was fixed beforehand.
- [`results/round_1`](results/round_1), [`results/round_2`](results/round_2): the distances (`distances.csv`) and all curves (`curves.csv`) of both rounds.
- [`run.py`](run.py): the program.
