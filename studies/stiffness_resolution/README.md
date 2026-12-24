# How many cubes does a lattice need?

**Question.** Track L builds a lattice from small cubes. Thin struts need many cubes, and many cubes need much time. How large is the error for a given grid, and can the card state it honestly?

**Answer.** The error depends on how many cubes lie across the thinnest strut or wall. It is smaller than 50% divided by that number for struts and flat walls, and smaller than 15% divided by that number for curved walls. With 10 cubes across a strut, the card therefore states an uncertainty of 5%.

![Scatter plot with logarithmic axes: the error of the stiffness against the number of cubes across the thinnest strut or wall. Two straight lines show the stated uncertainty. Nearly all points lie below their line.](grid_rule.png)

*Each point is one lattice on one grid. Filled points were used to choose the rule. Open points were calculated afterwards, to test it.*

## What was done

1. Eight lattices in space (simple cubic, body-centred, octet, Kelvin, diamond made of struts, and the curved surfaces gyroid, primitive and diamond) were calculated with 5%, 10% and 20% solid on grids of 24 to 128 cubes per side.
2. The finest grid served as the reference. Its own error is not zero: going from 96 to 128 cubes still changed the result by 0.6% in the middle and by 1.5% at most.
3. The rule was chosen from these 24 lattices.
4. The rule was then tested on 24 lattices that had played no part in the choice: four plane cells (honeycomb, square, triangle, re-entrant) and four more cells in space (body-centred with edges, I-WP, Neovius and F-RD), each with three densities.

## What was found

| Finding | Numbers |
| --- | --- |
| The rule holds for the lattices that were not used to choose it | 108 of 108 points lie below the stated line |
| It holds for nearly all points that were used | 116 of 120 points. The four exceptions exceed the line by at most 16%. |
| Partly filled cubes help much | With 64 cubes per side, the largest error was 6.9%. With cubes that are either full or empty it was 19.7%. |
| The change between two neighbouring grids is a poor warning sign | It was smaller than the real error in half of all cases for the grids of 48 and 64 cubes |
| Beams ignore the solid joints | Their error is smaller than 1.1 times the diameter divided by the length of the stoutest strut, in all 30 cases |

The third finding explains why border cubes may be partly filled in this project. The fourth one matters for everybody who uses such calculations: a small change from one grid to the next does not prove that the result is exact, because the error jumps up and down with the position of the grid.

## The rule in the recipe

The recipe `stiffness` calculates grids of 48 and 64 cubes per side, and one of 96 cubes when the stated uncertainty is still above 5%. In the plane, the grids are 128, 192 and 384. The stated numerical uncertainty is the larger one of two numbers: the change between the last two grids, and the rule above. The card uses beams instead of cubes when their stated uncertainty is smaller. Above 10%, it says "unresolved".

## Limits

- The base material has a Poisson's ratio of 0.3. Other values were not tested.
- All lattices are regular textbook shapes. Irregular ones may behave differently.
- The reference is a fine grid and not an exact answer, so errors below about 1% are uncertain themselves.

## Repeat it

```bash
python studies/stiffness_resolution/run.py solid out.csv
python studies/stiffness_resolution/run.py plane out.csv
python studies/stiffness_resolution/run.py unseen out.csv
```

The first and the last command need about half an hour each on one processor core. The folder `results` holds the original tables. `solid.csv` was made with the first version of the program (`first_script.py`), which stored only three stiffness numbers per lattice. `grid_rule_points.csv` holds the points of the picture.
