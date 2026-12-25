# Does the crushing result depend on the speed of the test and on the contact?

**Question.** The own crushing engine follows the motion of a cell. It squeezes the cell far faster than a real testing machine, and two walls that touch push each other away like springs. Do these two simplifications change the result?

**Answer.** Hardly, with the present recipe. At half the speed, the curve changes by at most 1.8% in all 19 cells with a result, and the first peak by at most 2.5%. A contact that is twice as stiff changes the curve by at most 0.6%.

**This was not true at first.** With an earlier recipe, half the speed lowered the first peak of a triangle cell by 49% and that of a re-entrant honeycomb by 25%. This study uncovered the error. It led to a new recipe, which squeezes cells with thin walls slowly until they buckle.

## Result

The "change of the curve" is the typical gap between two curves, as a share of their typical height ([formula](../../docs/design.md)).

| Cell | Before: change of the curve at half the speed | Before: change of the first peak | Now: change of the curve at half the speed | Now: change of the first peak | Now: change of the curve with a stiffer contact |
| --- | --- | --- | --- | --- | --- |
| Random cell 101 | 0.1% | −0.1% | 0.1% | −0.1% | 0.0% |
| Random cell 102 | 0.1% | 0.0% | 0.1% | 0.0% | 0.2% |
| Random cell 103 | 0.1% | 0.0% | 0.1% | 0.0% | 0.1% |
| Random cell 104 | – | – | 0.2% | −0.4% | 0.4% |
| Random cell 105 | 0.0% | – | 0.1% | – | 0.1% |
| Random cell 106 | 0.0% | −0.1% | 0.2% | −0.1% | 0.6% |
| Random cell 107 | no result | | | | |
| Random cell 108 | 1.0% | −2.4% | 0.7% | −0.3% | 0.2% |
| Random cell 109 | 0.2% | – | 0.1% | – | 0.2% |
| Random cell 110 | 0.2% | −0.2% | 0.1% | 0.0% | 0.1% |
| Random cell 111 | – | – | 0.0% | – | 0.1% |
| Random cell 112 | 0.1% | −0.1% | 0.1% | −0.1% | 0.1% |
| Honeycomb, 15% solid | 1.8% | −3.4% | 0.7% | −2.0% | 0.0% |
| Honeycomb, 30% solid | 0.5% | −0.7% | 0.2% | −0.3% | 0.0% |
| Square, 15% solid | 2.6% | −2.1% | 1.0% | −2.1% | 0.0% |
| Square, 30% solid | 0.2% | −0.3% | 0.1% | −0.1% | 0.0% |
| Triangle, 15% solid | 14.7% | −48.9% | 0.4% | −0.8% | 0.0% |
| Triangle, 30% solid | 3.9% | −1.5% | 0.4% | −2.5% | 0.1% |
| Re-entrant honeycomb, 15% solid | 37.9% | −25.2% | 1.8% | +0.9% | 0.0% |
| Re-entrant honeycomb, 30% solid | 12.3% | −14.6% | 0.5% | −0.6% | 0.0% |

*"Before" is recipe 0.2, and "now" is recipe 0.3. A dash means that the curve has no clear first peak, or that the cell was not finished in the first round.*

The first peak of the square cell with 15% solid still falls by 2.1% at half the speed. Its walls buckle very suddenly. No cell loses more than 2.5%.

The average stress between 20% and 40% compression, called the plateau, never depended much on the speed: it changed by at most 1.1% before and by 0.8% now.

**The limits of the plan are met.** It asked for a change below 5% in 16 of 20 cells, and for a change below 10% in 19 of 20. We found 19 and 19. The cell without a result counts as not fulfilled.

## Why did the speed matter so much?

A thin wall under pressure can suddenly bend sideways. This is called buckling. The wall needs some time for this movement. If the cell is squeezed quickly, the pressure keeps rising meanwhile, and the first peak becomes too high. Real tests are thousands of times slower, so their walls have enough time.

The present recipe first calculates at which strain the walls begin to buckle, and how fast this movement swings. It then squeezes the cell so slowly at first that the movement could swing ten times before the walls buckle. Cells with thick walls do not need this.

## Limits

- One cell (107) gives no result, because its mesh falls into separate parts at the resolution of this study. It counts as not fulfilled.
- Cell 104 has very thin walls beside thick ones. The time limit stopped its run at half the speed at a strain of 25.5%, and its run with a stiffer contact at 37.5%. The curves are compared up to there.
- The study uses one hard plastic, a compression of 40%, and one cell instead of the block of 2 × 2 cells that the recipe asks for.
- The real speed of a testing machine also changes the plastic itself: most plastics become a little stronger when they are deformed faster. This effect is not part of the material card.

## Repeat it

```bash
python studies/speed_and_contact/run.py run out --cell square-15
python studies/speed_and_contact/run.py report out
```

The first command takes from one minute to several hours for each cell. The [plan](PLAN.md) was written before the calculation. `results/` holds the tables of both rounds, and [RUNS](../../project/RUNS/README.md) leads to the complete printed output.
