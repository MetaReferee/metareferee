# How much of a virtual crushing test belongs to the design, and how much to its rules?

*A draft of 27 December 2026. Nobody has submitted it. An AI assistant wrote the text, so named people must read every sentence, repeat the main numbers and take responsibility before it goes anywhere.*

## Abstract

Computers now propose thousands of cells for lattices and other architected materials, and a virtual crushing test decides which of them are good. Each research group uses its own test. We ask how much of such a result belongs to the design, and how much to the rules of the test. We crushed plane cells with an open test and changed one rule at a time. The number of cells that are calculated together matters far more than friction, contact or small flaws: in eleven of 19 cells, a block of 2 × 2 cells took in 34% to 86% less energy than a single repeating cell. The order of two cells changed in 27 of 171 pairs. Two separately written programs agreed within 8% in 57 of 60 designs made of plastic, rubber and steel, with a typical distance of 2.9%. For one design, the reason of the disagreement was our own test, which was too fast for a light cell of steel. A quick calculation of the buckling stress tells roughly how much energy a larger block will lose, but a sharp rule that we had derived from it failed for four of twelve new cells. Finally, a program without any skill looks as good as an expert if it may show the best one of about 160 proposals. We conclude that curves of different groups cannot be compared at present, and we offer a test, its data and its programs under free licences, so that everybody can apply the same rules.

## 1. Why this question matters

A sheet with a pattern of holes, or a lattice of thin walls, can be soft, tough or springy although the solid itself is always the same. Such structures are called architected materials or metamaterials. A useful one for shock absorption keeps a nearly level stress while it is squeezed to half of its height. Several research groups train programs that propose a cell for a wanted stress-strain curve [1]. Their success is measured with a simulation, because printing and crushing thousands of cells would take too long.

A simulation of crushing is not a simple calculation. Walls bend, buckle, yield and touch each other. The one who runs it must decide how many cells to include, what happens at the edges, how strong the friction is, which small flaw is added, how fast the test runs and how fine the mesh is. Classical theory explains which walls bend and when [2], but it does not say how a whole test must be set up. Each group makes these choices in its own way. So nobody knows whether two published numbers differ because of the designs or because of the rules.

We therefore ask three questions. How far do two separate programs agree if they follow the same rules? How much does the result change if a single rule changes? And how much can the number of proposals flatter a method?

## 2. The test

**The task.** A plane cell repeats in both directions. A block of cells is squeezed along one direction up to a chosen strain, while the average force sideways stays zero. Walls can touch each other and the neighbouring copies, with friction. The stress is the force divided by the full width of the block. The energy is the area below the curve up to 40% strain.

**The solids.** We use three invented but realistic solids: a hard plastic, a rubber and a stainless steel whose law was measured on printed samples. Their data are public.

**The first program** follows the motion of the block in tiny steps of time, with plane elements of four corners. A weak artificial resistance calms swinging parts. Because the test is much faster than a real one, the program first calculates when the walls will buckle and starts slowly enough for that. **The second program** is fedoo [4], an independent free program. It looks for the balance of all forces in each step and knows no speed. Both get the same mesh. **A third program**, CalculiX [5], uses bricks instead of plane elements. It gets the cell through a file, without contact, so it can only check the beginning of each curve.

**The distance between two curves** is the square root of the average squared difference, divided by the square root of the average squared stress.

**Plans before results.** For each study, a plan with the sample, the main measure and the limits was published before the first calculation. Everything that was added later is marked.

## 3. Two programs, three solids

We crushed 20 cells in each solid: 12 random ones and 8 textbook lattices. The plan asked for a median distance of at most 3%, and for a distance below 8% in at least 57 of the 60 designs.

| Solid | Typical distance | Below 8% | Largest distance |
| --- | --- | --- | --- |
| Hard plastic | 1.4% | 19 of 20 | 20.4% |
| Rubber | 4.2% | 19 of 20 | 17.3% |
| Steel | 2.0% | 19 of 20 | 17.4% |
| All | 2.9% | 57 of 60 | |

This is the second round. In the first one, a thin wall of one cell was lost in the mesh, so 56 designs stayed below 8%, one too few. Both rounds are published.

The three designs that miss the limit have three different reasons, and each of them teaches something.

- **A test that is too fast.** For a light re-entrant honeycomb of steel, the artificial resistance took 14% of the work, and the stress was 17% too high on average. Sound runs fast in steel, so a test whose speed is a share of the speed of sound is fast too, but steel yields at a very small strain. At an eighth of the speed, the distance falls from 17.4% to 3.9%. None of the usual checks, such as the share of kinetic energy, had noticed this.
- **A snap at another moment.** A rubber cell jumps to a new shape at 13.0% to 13.5% strain in one program and at 14.5% to 15.5% in the other one. Finer meshes and slower tests hardly change this.
- **Another way to fold.** The walls of one plastic cell fold in another order in each program from 17% strain on. Neither a finer mesh nor a slower test brings the curves together. For such a cell, a single curve is not a property of the design.

After the first finding we changed the test: it now measures how much work each cell loses to the artificial resistance, and repeats itself more slowly if this is more than 2%. With this rule, 58 of the 60 designs agree within 8%, and the typical distance falls to 2.4%. This part was not planned beforehand.

CalculiX agrees with the first program within 0.2% to 3.6% in 14 cases, up to the first contact. In one of them, a block of cells that buckles slowly, the first program had been 34% off before it slowed down.

## 4. One rule at a time

For 20 plastic cells, we started from a single repeating cell and changed one rule at a time. Between 14 and 19 of them have a result for each rule.

| Changed rule | Typical size of the change of the energy | Largest change | Pairs that change their order |
| --- | --- | --- | --- |
| Block of 2 × 2 cells instead of one cell | 42.3% | −86% | 27 of 171 |
| Block of 4 × 4 cells instead of one cell | 23.2% | −86% | 17 of 91 |
| One cell between two smooth plates | 13.4% | +46% | 5 of 171 |
| No change of the width allowed | 8.5% | +22% | 5 of 153 |
| Larger flaw in the shape of the first buckling pattern | 2.7% | −25% | 4 of 153 |
| Only a random flaw | 1.4% | +14% | 2 of 153 |
| No friction | 1.6% | −42% | 4 of 153 |
| Friction of 0.6 instead of 0.4 | 0.2% | +5% | 0 of 153 |
| No contact with neighbouring copies | 0.1% | −20% | 7 of 153 |

**The number of cells dominates.** With a block of 2 × 2 cells, the 19 cells form two groups. Eight change by less than 5%, and eleven lose between 34% and 86% of their energy. The reason is simple. In a single repeating cell, all copies must do the same at the same time. In a block, one row can lean to the left and the next one to the right, and this needs far less force. The second program confirms the loss in the five blocks that we repeated.

**The typical change says little.** Friction changes the typical cell by 1.6%, but one cell by 42%. A rule that did not matter in a first example can decide the next one.

**Even 2 × 2 cells are not always enough.** In 14 cells, we could also calculate 4 × 4 cells. The energy changed by −35% to +13% compared with 2 × 2 cells.

## 5. Can a quick calculation replace the larger block?

The stress at which an endless sheet of cells begins to buckle can be calculated in about a minute. In the first study, the ratio of this stress between block and single cell seemed to separate the two groups perfectly. So we wrote down a rule with two borders, published its predictions for twelve new random cells, and crushed them afterwards.

The rule was right for eight of the twelve cells. We had asked for 80%, so it failed. The new cells fill the space between the two groups: there is no border, only a gradual change. What remains is a rough guide. In a typical new cell, the energy of the block, as a share of the single cell, lies 10 percentage points above the ratio of the buckling stresses.

Two lessons follow. Any published curve of a single repeating cell should come with this ratio. And a rule that fits all old results can fail at the first dozen new ones, so predictions should be written down before the test.

## 6. Small flaws

Eight copies of each of eleven plastic cells got a slightly uneven outline, with a standard deviation of 1% of the cell width. Six of the eleven cells changed their typical energy by less than 3%. One lost 26%. Two cells took in almost the same energy when they were perfect, but with flaws one kept 99% of it and the other one 74%. The order changed in 2 of 55 pairs, and in both of them the lead had been about 5%. For the stiffness of 120 lattices in space, we found the same rule with many more pairs: a lead below 5% changes the order in about one of five cases, and a lead above 10% hardly ever does.

Earlier work measured how strongly the stiffness of trusses reacts to flaws [6]. The new point here is the ranking: sensitivity is a property of its own, and the energy of the perfect cell does not reveal it.

## 7. Best of many

A program that proposes designs can make many proposals for the same wish, and a paper can show the best one. We measured this effect with imagined programs whose skill we know exactly. They draw at random from the 100%, 10%, 3% or 1% of 3,852 plane cells whose curves lie closest to the wanted one. The wanted curves are those of 504 other cells.

| Program | One try | Best of 10 | Best of 100 | Best of 1,000 |
| --- | --- | --- | --- | --- |
| Without skill | 75.4% | 26.9% | 14.0% | 8.2% |
| Beginner (closest 10%) | 22.2% | 13.9% | 8.2% | – |
| Advanced (closest 3%) | 16.3% | 10.3% | 6.6% | – |
| Expert (closest 1%) | 12.5% | 8.2% | – | – |

The program without skill needs 159 tries to look as good as the expert with one try. The advanced program needs five. So a table must never mix methods with different numbers of tries.

## 8. A comparison with a measured test

Agreement between programs does not prove that they are right. K. Bertoldi and colleagues pressed five sheets of rubber with holes and measured when the holes change their pattern [3]. We rebuilt the whole samples, with 90 to 204 holes each. In all six tests, the calculated strain lies within 20% of the measured one, which was the limit of our plan. This needed a tiny flaw in the shape of the first pattern. With the random flaw that we had planned at first, two samples changed their pattern too late, one of them by 41%. The choice of the flaw can decide a crushing test.

This is one kind of test with one kind of rubber. A comparison with printed plastic or metal is still missing.

## 9. What follows

1. **Curves from different groups cannot be compared unless the rules are the same.** The first question should be how many cells were calculated together.
2. **Data made with single repeating cells may teach a program the wrong thing.** It may learn to prefer cells that look strong only because the calculation forbids their weak pattern. We have not tested this with a trained program.
3. **A result needs its doubts beside it.** The distance between two meshes, the work that is lost to the speed of the test, the buckling stress of a larger block and the spread of flawed copies all cost little compared with the test itself.
4. **A lead below about 5% is no lead.** Flaws, meshes and programs each move results by this much.
5. **The number of tries belongs into every table.**

We turned these points into an open program that applies one set of rules to every design. It refuses a score if its checks fail, and it prints the doubts on the same card as the result.

## 10. Limits

- All cells of this paper are plane, and most of them consist of one hard plastic.
- Both main programs use the same mesh and the same table of the solid. An error there stays hidden, except where the third program or the theory would find it.
- Random and textbook cells are not optimised cells. Designs that were pushed to their limits may react more strongly.
- Real solids also creep, tear and depend on the speed. None of this is part of the test.

## Data and programs

Everything is public at https://github.com/MetaReferee/metareferee. The programs have the licence Apache 2.0 and the data CC BY 4.0. Each section belongs to one folder with its plan, its program and all curves:

| Section | Folder |
| --- | --- |
| 3 | [two_engines_three_materials](../../studies/two_engines_three_materials), [plane_calibration](../../studies/plane_calibration), [other solvers](../../docs/guides/other-solvers.md) |
| 4 | [rules_matter](../../studies/rules_matter) |
| 5 | [one_cell_or_block](../../studies/one_cell_or_block) |
| 6 | [imperfect_crushing](../../studies/imperfect_crushing), [imperfect_lattices](../../studies/imperfect_lattices) |
| 7 | [best_of_many](../../studies/best_of_many), [MR-2D](../../datasets/mr_2d) |
| 8 | [holes_in_rubber](../../studies/holes_in_rubber) |

## References

1. J.-H. Bastek and D. M. Kochmann, *Inverse design of nonlinear mechanical metamaterials via video denoising diffusion models*, Nature Machine Intelligence 5, 1466–1475 (2023), https://doi.org/10.1038/s42256-023-00762-x
2. L. J. Gibson and M. F. Ashby, *Cellular Solids: Structure and Properties*, 2nd edition, Cambridge University Press (1997), https://doi.org/10.1017/CBO9781139878326
3. K. Bertoldi, M. C. Boyce, S. Deschanel, S. M. Prange and T. Mullin, *Mechanics of deformation-triggered pattern transformations and superelastic behavior in periodic elastomeric structures*, Journal of the Mechanics and Physics of Solids 56, 2642–2668 (2008), https://doi.org/10.1016/j.jmps.2008.03.006
4. fedoo, a free finite element library, version 1.3.0, https://github.com/3MAH/fedoo
5. CalculiX, a free finite element program, http://www.calculix.de
6. R. N. Glaesener, S. Kumar, C. Lestringant, T. Butruille, C. M. Portela and D. M. Kochmann, *Predicting the influence of geometric imperfections on the mechanical response of 2D and 3D periodic trusses*, Acta Materialia 254, 118918 (2023), https://doi.org/10.1016/j.actamat.2023.118918
