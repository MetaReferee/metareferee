# Do two separate crushing programs agree in three materials?

**Question.** The crushing test trusts a curve only if two separately written programs agree about it. In an earlier study with 20 cells of hard plastic, they did. Do they also agree for rubber, which springs back, and for steel, which is stiff and gets harder while it is bent?

**Answer.** Yes, in 57 of 60 designs. In a typical design, the two curves are 2.9% apart. The programs agree best for hard plastic (1.4%) and for steel (2.0%), and less well for rubber (4.2%). In each material, one design misses our limit of 8%. For the design of steel, the reason was our own test, which was too fast. We corrected this, and now 58 of 60 designs agree.

![Above, one row of dots for each group of 20 designs shows how far the curves of both programs lie apart. Nearly all dots lie below 8%. Below, three diagrams show the curves of the three designs that miss this limit.](distances.png)

*Each dot is one design. The distance is the typical gap between both curves, divided by their typical height ([formula](../../docs/design.md)).*

## Result

| Material | Designs | Typical distance (median) | Below 8% | Largest distance |
| --- | --- | --- | --- | --- |
| Hard plastic, first round | 20 | 1.4% | 18 | 20.4%, and one design without a result |
| Hard plastic, second round | 20 | 1.4% | 19 | 20.4% |
| Rubber | 20 | 4.2% | 19 | 17.3% |
| Steel | 20 | 2.0% | 19 | 17.4% |
| **All 60, with the first round for plastic** | 60 | 2.9% | 56 | |
| **All 60, with the second round for plastic** | 60 | 2.9% | 57 | |

| Limit, fixed in the [plan](PLAN.md) beforehand | First round | Second round |
| --- | --- | --- |
| The median is at most 3% | Met | Met |
| At least 57 of 60 designs stay below 8% | **Missed by one** | Met |

**Why are there two rounds?** In the earlier study, the mesh of random cell 107 had a fault: a thin wall was lost, and the cell fell into separate parts. The program that makes the meshes was corrected on 25 December 2026 ([ERRORS.md](../../project/ERRORS.md)). The plan says what to do in such a case: all cells of this material are calculated again, and both rounds are published. In the second round, cell 107 has a result, with a distance of 6.9%. The other cells changed little.

So the limit is met, but only just. One more design above 8% would break it.

## Why do three designs miss the limit?

We calculated these designs again with smaller elements and with slower tests.

**Steel, re-entrant honeycomb with 15% solid: our own test was too fast.** This is a fault of our recipe, and the most important result of the study.

| Speed of our test | Distance to the second program |
| --- | --- |
| Normal | 17.4% |
| Half | 9.3% |
| A quarter | 4.8% |
| An eighth | 3.9% |

The second program finds the balance of forces and knows no speed. Our own engine follows the motion, and a weak artificial resistance against movement calms it. In most cells, this resistance takes less than 2% of the work. In this cell, it took 14%, and the stress was 17% too high on average. The reason is the steel: sound runs fast in it, so our test is fast too, but steel yields at a very small strain. No limit on the card noticed the fault.

**So we changed the recipe.** Since version 0.9, the program measures how much work each cell loses in this way. If it is more than 2%, the whole test is repeated more slowly ([design.md](../../docs/design.md#when-the-normal-speed-is-too-high)). The next section shows the effect.

**Rubber, random cell 202: a snap at another moment.** Both programs agree up to 13% strain. Then the cell snaps to a new shape. In the second program, this happens at 13.0% to 13.5% strain, and in our own engine at 14.5% to 15.5%. Smaller elements and slower tests hardly change this. We do not know yet which program is right. Afterwards, both curves come together again.

**Hard plastic, random cell 108: another way to fold.** This cell is known from the earlier study. From about 17% strain on, its walls fold in another order in each program. Neither smaller elements nor a slower test brings the curves together.

## An extra: the same cells with the new recipe

This part was not planned beforehand. We repeated the 13 cells in which our own engine lost the most work, now with recipe 0.9. In eleven of them, the program slowed the test down, by a factor between 1.1 and 12. The other two only lose energy when they snap, and there the recipe changes nothing.

| Cell | Slower by a factor of | Lost work before | Lost work now | Distance before | Distance now |
| --- | --- | --- | --- | --- | --- |
| Steel, re-entrant honeycomb, 15% solid | 12 | 13.6% | 2.0% | 17.4% | 2.6% |
| Steel, re-entrant honeycomb, 30% solid | 4.5 | 4.6% | 2.1% | 5.4% | 2.3% |
| Hard plastic, re-entrant honeycomb, 15% solid | 2.8 | 4.4% | 2.6% | 3.5% | 1.5% |
| Hard plastic, random cell 108 | 2.9 | 3.6% | 2.2% | 20.4% | 20.2% |
| Steel, random cell 308 | 2.1 | 4.1% | 2.0% | 5.4% | 3.3% |
| Rubber, re-entrant honeycomb, 15% solid | 2.1 | 3.6% | 2.3% | 7.7% | 6.7% |
| Steel, random cell 309 | 1.9 | 3.7% | 2.0% | 5.5% | 4.5% |
| Steel, triangle, 15% solid | 1.9 | 3.6% | 2.0% | 3.6% | 2.0% |
| Steel, honeycomb, 15% solid | 1.3 | 2.6% | 2.0% | 3.8% | 2.8% |
| Steel, square, 15% solid | 1.1 | 2.2% | 2.0% | 4.4% | 3.9% |
| Steel, triangle, 30% solid | 1.1 | 2.2% | 2.0% | 3.4% | 3.1% |

With the new recipe, all 20 designs of steel stay below 8%. The typical distance of all 60 designs falls from 2.9% to 2.4%, and 58 of them stay below 8%.

## Why is the distance larger for rubber?

In all 20 rubber designs, our own engine gives a slightly higher stress than the other program. A part of this comes from the size of the elements. Rubber hardly changes its volume, and the simple elements of our engine are then a little too stiff when a thin wall bends. We checked this with the light honeycomb at 2% strain:

| Elements across a wall | Our engine lies higher by |
| --- | --- |
| 4 (as in this study) | 5.2% |
| 8 | 2.6% |
| 12 | 1.9% |

The official test calculates every cell with two meshes, so this error is visible on the card.

## Limits

- **Both programs use the same mesh and the same table of the material.** An error in one of these stays hidden. A [third program](../../verification) and classical theory look for such errors.
- **The second program sometimes stops early.** It has to find a balance of forces in every step, and when a wall snaps, it sometimes finds none. This happened in eight designs of rubber (between 12.5% and 38% strain), in one of steel (34%) and in two of hard plastic (12.5% and 20%). These curves are compared up to that point only.
- **One cell instead of a block, and 40% strain instead of 60%.** This saves time. Both programs calculated the same thing.
- **This is not a comparison with real tests.** Two programs can agree with each other and still be wrong about the real part.

## Repeat it

```bash
python studies/two_engines_three_materials/run.py run --cells rubber:honeycomb-15
python studies/two_engines_three_materials/run.py report out --lines saved_output.txt
```

The second program needs the plug-in in [plugins/metareferee-engine-fedoo](../../plugins/metareferee-engine-fedoo). One design takes from one minute to two and a half hours. `results/summary.csv` holds the table of all designs, and `results/curves.csv` all curves. `smaller_and_slower.csv` and `recipe_0_9.csv` belong to the two last sections. The first round for hard plastic is `round_3.csv` of the study [plane_calibration](../plane_calibration).
