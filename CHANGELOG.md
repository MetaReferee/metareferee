# Changes

The newest changes come first. Recipe versions are independent of the version of the software.

## Not yet released

- Version 0.1.0.dev2 of the software: the own crushing engine has a second version, written in C. On an ordinary processor it is about nine times as fast with one core, and it can use all cores. The C compiler of the computer translates it at the first use. Without a compiler, and on graphics cards, the version in Warp does the same work. Both versions agree in every single time step up to rounding.
- The check of the load path refuses a cell that consists only of slanted bands, because they tilt to the side instead of carrying the load.
- New engine `strut-crush` for lattices of struts in space, and the recipe `crush-struts-3d` (experimental): every strut is a chain of beams that bends, yields, buckles and touches other struts with friction. A block of 2 × 2 × 2 cells takes a few minutes.
- New Track R (experimental): a plane cell is squeezed by 40% and relieved, up to ten times. The card says how much height comes back and how much energy is lost.
- A first [security review](project/SECURITY_REVIEW.md) closed three small gaps: an assistant could name a file instead of a material, waiting tests could exceed the time of a session, and a cache folder that others can write into was accepted.
- New command `metareferee guess` (in preparation): a trained network guesses the crushing curve of a square plane cell in a moment. The program is ready, and the network will follow when its training data is complete.
- Submissions can arrive as a pull request. An automatic check reads the files, but never runs anything from them. See [submissions](submissions).
- New command `metareferee export`: writes the crushing test of a plane cell as an input file for CalculiX, Abaqus or LS-DYNA. See the guide [Repeat a test in your own solver](docs/guides/other-solvers.md).
- New Track F (experimental): warns at which compression the solid could begin to crack, for several values of the elongation at break.
- New Track G (experimental): a part with four layers of different density against an even part of the same weight, for several allowed stresses.
- New Track P (experimental): `metareferee prediction` gives out pictures of cells and scores predicted curves, their ranges and the order of the cells.
- The diagrams of cards name the parts that are compared, for example the blocks of Track S.
- New Track S (experimental): blocks of 1, 2 and 4 cells in each direction between two plates, compared with an endless pattern.
- New Track W (experimental): the ranges of frequencies that cannot travel through a lattice, and how strongly each cell weakens them. Two methods, as in Track B.
- New Track T, target curves: `metareferee submission` checks a folder with designs for wanted stress-strain curves, tests them and writes a report. See the guide [Submit a method](docs/guides/submit-a-method.md).
- `metareferee assistant` lets an AI assistant on your own computer check designs, run tests and read cards. See [Ask with an assistant](docs/guides/ask-with-an-assistant.md).
- Programs that calculate the data set MR-2D: random plane cells of five families with their crushing curves.
- Recipe `replica-r1` 0.4 loads more slowly and has a tiny flaw, so that symmetric cells can buckle to one side as they do in the original.
- Recipe `replica-r1` 0.3 repeats more settings of the original test: smooth curves through the middles of the pixel edges, damping in the solid, elements with a single point, and the time weighting of the original solver.
- New Track B (experimental): the stress at which an endless lattice buckles, in patterns that repeat after up to eight cells or that are much longer, and whether the solid yields before that. Two methods: small elements for plane cells, and slender beams for struts in the plane and in space.
- New Track E (experimental): the useful energy of a plane cell, compared with the best textbook lattice of the same weight.
- New command `metareferee density`: makes the walls of a design thinner or thicker until it has the wanted density.
- New generators for five families of random plane cells (`metareferee.geometry.families`).
- Recipe `crush-cell-2d` 0.7 also limits the slow start of a test to ten times the length of a normal test. Before, a cell whose parts only hang together by narrow necks would have needed weeks.
- Recipe `crush-cell-2d` 0.7: a cell may snap to a new shape if all its fast movement takes less than a tenth of the tested strain. The card then names each strain at which it snaps. Before, such a cell was always "unresolved". All curves and figures stay the same. The owner of the project approved this change.
- Version 0.1.0.dev1 of the software: in the own crushing engine, a stressed wall that swings quickly no longer gains or loses energy from nothing. Slow tests keep their results: in a square grid with thin walls, the stress changed by about one part in 100,000. In three of about 290 runs of our studies, the energy account was wrong by more than the permitted 2%, and in six more by 0.2% to 1.1%. All nine were repeated, and the energy changed by at most 4.2%. See [our own errors](project/ERRORS.md).
- A drop of the stress after the holes have closed no longer counts as the first peak. A rubber sheet had got a "first peak" at 47% strain. No published result changes.
- The card of a crushing test says in which pattern a large part would buckle first, and after how many cells this pattern repeats. It warns if the tested block of 2 × 2 cells is too small to show it.
- Recipe `crush-cell-2d` 0.6: rubber is squeezed more slowly, because its walls bend more slowly than its high speed of sound suggests. All results for the plastic stay the same.
- A crushing test tells every 20 seconds how far it is, and roughly how much time is left.
- The new guide [Crush a plane cell](docs/guides/crush-a-cell.md) explains the crushing test step by step. The first [complete cards](examples/cards) of this test are published.
- New textbook cell `holes`: a plane sheet with round holes. In rubber, it suddenly changes its pattern when it is pressed.
- The check of opposite faces no longer warns about a flat wall that ends at the border of a picture.
- First comparison with a measured test: rubber sheets with holes that were pressed in a testing machine, see `studies/holes_in_rubber`.
- The plug-in for fedoo also calculates rubber, and it can hold a cell or a whole sample between two rigid plates.
- Cells between two plates now start slowly as well, until their walls have buckled, and they can get a flaw in the shape of their first buckling pattern. Before, the buckling analysis worked only for cells that repeat in all directions. The replica recipe `replica-r1` 0.2 uses the slow start.
- `examples/crushing_film.py` makes an animation of a crushing test.
- Recipe `crush-cell-2d` 0.5: a card is "unresolved" if walls lie on top of each other at the end of a run. The referee measures this itself, for every engine. No result changes.
- The plug-in for fedoo turns the stress by the rule of Jaumann and uses load steps of half the size. Before, narrow shear bands in dense cells became too soft.
- The plug-in for fedoo now sees every contact between a cell and its neighbours. Before, some walls near the border of a cell passed through each other, and dense random cells became up to 13% too soft in the second engine.
- Recipe `crush-cell-2d` 0.4: a test ends early only when the solid fills at least 90% of the space that is left. Before, cells that are very soft at first could end after 5% strain. All other cells give the same result as with version 0.3.
- Recipe `crush-cell-2d` 0.3: thin walls are squeezed slowly until they buckle, and every cell gets a small flaw in the shape in which its walls bend first. The first peaks of thin-walled cells become much lower. Versions 0.1 and 0.2 gave peaks that were up to three times too high.
- The plug-in for fedoo holds elements that would turn inside out. Most cells with thick walls now reach the end of the test, instead of stopping at 4% to 25% strain.
- The plug-in for fedoo uses no artificial damping any more, except for the end of a curve that it cannot reach otherwise.
- The card compares the first peak with the buckling stress of classical theory.
- The thickness of walls in long, narrow cells is measured correctly. Before, the program did not look far enough beyond the cell border. In a test, 3 of 300 random cells got a value that was up to a quarter too small.
- The web page of a crushing card shows the curve as a picture only. Before, its points filled a row of the table and pushed all other numbers out of sight.
- The web page of a stiffness card also shows how much a design widens sideways when it is squeezed (Poisson's ratio).
- First version of the core objects, file formats and fingerprints.
- Safe readers for strut graphs, pixel tables, voxel arrays, surface equations, STL and OBJ files.
- Checks for connection, load paths, thickness, gaps, closed pockets, overhangs and copies.
- Track L (stiffness), experimental version 0.1, with a beam method and a cube method.
- Curve errors, energy figures, stiffness figures, paired comparisons and rank ranges.
