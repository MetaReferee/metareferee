# Do both crushing engines and two meshes agree on 20 plane cells?

**Question.** The crushing test gives a result only if two separately written programs and two meshes agree. How often is that the case for ordinary plane cells?

**Answer.** The two programs agree well. In a typical cell, their curves differ by 1.4%, and in 18 of 20 cells by at most 3.5%. In one cell, they fold the walls in different ways from 27% strain on, and end up 20% apart. The fineness of the mesh matters more. It changes the curve by less than 5% in 15 cells, and by 8% to 12% in three others.

**It took four repairs to get there.** All four errors were our own. The comparison of the two programs uncovered three of them, and classical theory uncovered the fourth one, which both programs had made alike.

## Result

![Twenty small diagrams of stress against strain up to 40%, one for each cell. In nearly all of them, the curve of the own engine and the dashed curve of the second engine lie on top of each other. In random cell 108, they part after 27% strain.](all_cells.png)

The numbers give the typical gap between two curves, as a share of their typical height ([formula](../../docs/design.md)).

| Cell | Solid | Own engine against fedoo | The same with a finer mesh | Coarse against fine mesh | First peak, own engine (MPa) | First peak, fedoo (MPa) | Buckling stress of theory (MPa) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Random cell 101 | 43% | 0.4% | 0.4% (up to 30% strain) | 0.8% | 22.6 | 22.5 | 59 |
| Random cell 102 | 56% | 1.8% | 3.6% | 1.2% | 19.9 | 19.6 | 45.9 |
| Random cell 103 | 49% | 0.6% | 0.7% | 1.8% | 7.48 | 7.46 | 16.1 |
| Random cell 104 | 40% | 2.9% (up to 12% strain) | 2.9% (up to 12% strain) | – | 11.2 | – | 3.8 |
| Random cell 105 | 52% | 1.5% | 0.9% | 1.6% | – | – | 73 |
| Random cell 106 | 43% | 1.5% | 6.5% | 11.5% | 11.1 | 11 | 37.4 |
| Random cell 107 | 49% | – | 6.9% | – | – | – | – |
| Random cell 108 | 40% | 20.4% | 11.9% (up to 19% strain) | 8.3% | 2.53 | 2.5 | 3.76 |
| Random cell 109 | 52% | 2.9% | 3.6% | 8.3% | – | 15.8 | 22.3 |
| Random cell 110 | 42% | 0.7% | 0.9% | 1.1% | 10.4 | 10.3 | 30.4 |
| Random cell 111 | 57% | 0.3% (up to 20% strain) | 0.7% (up to 25% strain) | 0.5% | – | – | 44 |
| Random cell 112 | 55% | 1.2% | 2.3% | 4.1% | 7.99 | 7.97 | 41.6 |
| Honeycomb, 15% solid | 14% | 1.4% | 1.4% | 1.1% | 0.862 | 0.835 | 1.27 |
| Honeycomb, 30% solid | 28% | 0.4% | 0.4% | 0.8% | 4.39 | 4.36 | 9.82 |
| Square, 15% solid | 14% | 2.3% | 1.9% | 3.1% | 3.37 | 3.2 | 3.72 |
| Square, 30% solid | 28% | 0.2% | 0.2% | 1.0% | 10.8 | 10.8 | 26.7 |
| Triangle, 15% solid | 14% | 0.8% | 0.8% | 0.3% | 0.694 | 0.684 | 0.699 |
| Triangle, 30% solid | 28% | 1.9% | 2.0% | 4.4% | 5.42 | 5.24 | 6.35 |
| Re-entrant honeycomb, 15% solid | 14% | 3.5% | 3.5% | 1.2% | 0.224 | 0.22 | 0.221 |
| Re-entrant honeycomb, 30% solid | 28% | 1.0% | 0.9% | 0.3% | 1.9 | 1.88 | 2.13 |

*The two programs are compared on the same mesh, with at least four elements across the thinnest wall. The finer mesh has at least six. A dash means that there is no result, or that the curve has no clear first peak.*

- **Cell 107** gives no result with the coarse mesh, because the mesh falls into separate parts there.
- **Cell 104** has walls that are thinner than the smallest element that the recipe allows. Both of its meshes are therefore the same, and nothing can be said about the influence of the mesh. A card of this cell says "unresolved". Its walls begin to buckle at 1% strain, as the theory says, but the stress goes on rising there, and the first real peak comes much later.
- **Cell 108** is very soft and folds in several steps. The study [imperfect_crushing](../imperfect_crushing) shows that small flaws change it more than any other cell.
- **In cells 104 and 111,** the second engine found no balance of forces after 13% and 20% strain. The curves are compared up to there.
- **The theory** gives the stress at which a perfect elastic cell begins to buckle. Cells with thick walls yield long before.

## Are the limits of the plan met?

| Limit of the plan | Result | Met? |
| --- | --- | --- |
| The engines differ by at most 3% in the typical cell (median) | 1.4% | Yes |
| The engines differ by less than 8% in 19 of 20 cells | 18 of 20 | **No** |
| The two meshes differ by less than 5% in 16 of 20 cells | 15 of 20 | **No** |
| The two meshes differ by less than 10% in 19 of 20 cells | 17 of 20 | **No** |

A cell without a result counts as not fulfilled. So this study supports a careful statement and no more: most plane cells give a reliable curve with this recipe, and some do not. The card says for each cell which kind it is.

## Four errors that this study uncovered

| Error | Effect | How it was found |
| --- | --- | --- |
| The own engine squeezed thin walls too fast, and the second engine used too much artificial damping. | Both gave a first peak that was up to three times too high, and both agreed | A comparison with classical buckling theory |
| In the second engine, single elements turned inside out. | Ten of twelve random cells stopped at 4% to 25% strain | Reading why the runs ended |
| The second engine missed some contacts between a cell and its neighbours. | Walls passed through each other, and dense cells became up to 13% too soft | Asking why the two engines differ, and drawing both shapes on top of each other |
| The second engine used a rule for turning the stress that fails in narrow shear bands. | Dense cells became a few percent too soft | Asking why the engines still differed after the third repair |

![Two diagrams of stress against compression for a re-entrant honeycomb. Before the repair, both engines rise to about 0.65 MPa and fall steeply. After the repair, both stay close to the 0.22 MPa of the theory.](first_peak.png)

The first error is the most instructive one. **Two programs that agree can both be wrong.** Since then, every card compares the first peak with the theory, and the referee itself looks for walls that lie on top of each other.

## Why does a small difference remain?

The second engine finds the balance of forces, as in an endlessly slow test. The own engine follows the motion and needs some speed. The study [speed_and_contact](../speed_and_contact) measured how much its curve changes at half the speed. In the thin-walled cells of the textbook, the remaining gap between the engines is about twice this change. This is what one expects if the speed is the reason. Only the triangle with 30% solid does not fit, so something else must play a part there.

| Cell | Gap between the engines | Change of the own engine at half the speed |
| --- | --- | --- |
| Honeycomb, 15% solid | 1.4% | 0.7% |
| Honeycomb, 30% solid | 0.4% | 0.2% |
| Square, 15% solid | 2.3% | 1.0% |
| Square, 30% solid | 0.2% | 0.1% |
| Triangle, 15% solid | 0.8% | 0.4% |
| Triangle, 30% solid | 1.9% | 0.4% |
| Re-entrant honeycomb, 15% solid | 3.5% | 1.8% |
| Re-entrant honeycomb, 30% solid | 1.0% | 0.5% |

## Limits

- Both engines use the same mesh and the same material table. An error in one of these stays hidden.
- To save time, the study uses one cell instead of a block of 2 × 2 cells, and 40% strain instead of 60%. The [example cards](../../examples/cards) use the complete recipe. Many cells take in far less energy in a block, as the study [rules_matter](../rules_matter) shows. For the comparison on this page, it only matters that both programs calculate the same thing.
- The material is one hard plastic. For rubber, see the [comparison with a measured test](../holes_in_rubber).
- The second engine does not always repeat its own result exactly on another computer. In cell 102, the curves of two computers are the same up to 27% strain, and then differ by up to 3%. Tiny rounding differences decide there which walls touch first. The own engine gave the same curve on both computers.

## Repeat it

```bash
python studies/plane_calibration/run.py run out --cell square-15
python studies/plane_calibration/run.py report out
```

The first command takes from a few minutes to several hours for each cell. The [plan](PLAN.md) was written before the calculation, and it tells the history of the three rounds. `results/` holds the tables of all rounds. The table above is `round_3.csv`, and `round_3_curves.csv` holds all curves. If you write a simulation program, you can compare your own curves with them. [RUNS](../../project/RUNS/README.md) leads to the complete printed output.
