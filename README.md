<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/brand/logo-on-dark.svg"><img src="docs/brand/logo-on-light.svg" alt="MetaReferee" width="560"></picture></p>

# MetaReferee

**MetaReferee is a free, open and independent referee for mechanical metamaterials.** It takes a design from anyone, checks that the design makes sense, tests it in a virtual test with fixed rules, and returns a small report called a card. The rules are the same for every design and every method, so that results from different groups can finally be compared.

**[Try it in your browser](https://metareferee.github.io/metareferee/)**, without installing anything: [draw a lattice and crush it](https://metareferee.github.io/metareferee/own.html), [squeeze a lattice in space](https://metareferee.github.io/metareferee/space.html), [draw a curve and find a cell](https://metareferee.github.io/metareferee/find.html), or [guess which of two lattices wins](https://metareferee.github.io/metareferee/guess.html).

*New to the topic?* A mechanical metamaterial, also called an architected material, is a material with a designed inner structure, such as a lattice of thin struts. Its stiffness, strength and energy absorption come mostly from that structure and not from the base material alone. Computers can now propose thousands of such structures. Somebody has to check them, and that is the job of this project.

![An animation of the virtual crushing test. Left: a honeycomb is pressed together until 60% of its height is gone. Its rows fold one after the other, and the bent corners turn orange. Right: the stress rises to a first peak, falls, and stays at a lower level.](docs/pictures/crushing.gif)

*A honeycomb in the virtual crushing test. The curve on the right shows how much force the material bears while it folds. The area below this curve is the energy that it takes in.*

## Why a referee is needed

These two lattices have the same corner points and the same weight. Only the way in which the points are joined differs. The second one is 29 times stiffer along its edges.

| | Struts along the diagonals only | Diagonal and edge struts |
| --- | --- | --- |
| Share of the space that is solid | 5% | 5% |
| Strut radius, as a share of the cell size | 0.0479 | 0.0400 |
| Stiffness, as a share of the solid's stiffness | 0.000229 | 0.00665 |

A comparison of the points alone would call these designs almost equal. Only a calculation with real mechanics shows the difference. The test `test_same_nodes_but_29_times_stiffer` repeats this example each time the code changes.

## What works today

This project is young. The table is kept honest: nothing is listed as working unless a test proves it.

| Part | State |
| --- | --- |
| Read strut graphs, pixel tables, voxel arrays, surface equations (thin walls, or one side filled with solid), STL and OBJ files | Works. No file can run code on your computer. |
| Check that a design is connected, carries load and repeats | Works |
| Check that a printer can make it | Works for right-angled cells. The two printer profiles are assumed values, not measurements. |
| Track L: stiffness, calculated with two separate methods | Works, still open for changes ("experimental") |
| Track B: the stress at which a lattice buckles, in patterns that repeat after up to eight cells | Works, experimental. Plane cells of every kind, and slender struts in space. |
| Track C: crushing of plane cells of plastic, rubber or printed steel, with permanent bending, friction and contact | Works, experimental. A full test takes from ten minutes to a few hours on an ordinary computer. |
| Track D: how much stiffness is left when a strut lattice is printed imperfectly | Works, experimental. The size of the flaws is partly assumed. |
| Second crushing engine, based on the free program fedoo | Works as a [separate plug-in](plugins/metareferee-engine-fedoo). Its curves differ by less than 8% from those of our own engine in 57 of 60 designs of plastic, rubber and steel. In very dense cells, it can stop before the end of a test. |
| Comparison with measured tests | Six tests of rubber sheets, 30 lattices of printed plastic and two of printed steel, all measured and published by others. For printed plastic, the referee picks the better one of two similar lattices in 86% of all pairs, but its stress is typically a fifth too high, see below. |
| Energy figures from measured curves, curve errors and fair rankings | Works |
| Track E: energy of a plane cell, compared with the best textbook lattice of the same weight | Works, experimental |
| Track T: how close a method comes to wanted stress-strain curves | Works, experimental. The first set of [100 wanted curves](src/metareferee/data/targets) is ready, and our own [simple methods](baselines) are being tested with it. |
| Access for AI assistants on your own computer | Works |
| Track C for lattices of struts in space, calculated with beams | Works, experimental. A test typically takes some minutes, but lattices with very short or very slender struts can need hours. No second engine confirms it yet, but we compared it with a much finer calculation: for random lattices, [nine of ten curves](studies/random_struts) are less than 22% away. In seven of 47 random lattices, its two meshes differ too much, and then it gives no clear result. |
| Track C for thin smooth walls in space, such as gyroids, calculated with triangles | Works, experimental. A test takes one to two hours. For single cells of four lattices, the separate program CalculiX finds [curves](docs/guides/other-solvers.md#a-lattice-in-space) that lie 2.8% to 5.4% away from ours, up to a compression of 25%. The same walls made of [small bricks](verification/README.md#thin-walls-and-small-bricks) differ by less than 10% in nine of ten lattices. |
| Track C for thick lattices and voxels in space, calculated with small bricks | Works, experimental. A test takes from minutes to many hours. The [second engine](plugins/metareferee-engine-fedoo) can check single cells. In [20 designs](studies/two_engines_in_space), both curves are typically 1.1% apart, and less than 8% in 18 of them. |
| Track R: how much height and strength a plane cell keeps when it is squeezed again and again | Works, experimental |
| Track S: how many cells a real block needs before the result of an endless pattern holds | Works, experimental |
| Track F: at which compression the solid could begin to crack | Works as a warning, experimental. It does not simulate the cracks themselves. |
| Track G: does a part whose layers have different densities take in more energy than an even part of the same weight? | Works, experimental |
| Track P: how well a program predicts crushing curves from pictures | Works, experimental. Two sets with [80 and 160 cells](src/metareferee/data/predictions) are ready, and [six methods of our own](baselines/README.md#track-p-predict-the-curve-of-a-cell) have been scored. |
| [Fast guesser](training/fast_guesser): what would the crushing test say? | Works for square plane cells of one hard plastic, experimental. The guess takes half a second and is typically wrong by 8%. With eight seconds, it is typically wrong by 6%. Each guess says how sure it is. For kinds of cells that it does not know, its errors are larger. |
| [Guesser for lattices of struts in space](training/strut_guesser) | Works, experimental. It is typically wrong by 15%, and it finds the better one of two lattices with a similar weight in 91% of all pairs. |
| Track W: frequencies that cannot travel through a lattice | Works, experimental |
| [Data set MR-2D](datasets/mr_2d): 5,000 plane cells with their crushing curves, all by the same rules | Ready. Everybody may use it. |
| [Data set MR-Truss](datasets/mr_truss): 4,766 lattices of struts in space with their stiffness and the curve of a quick crushing test | Version 0.1 is open for everybody. It has a [known error](project/ERRORS.md) in some of its curves, and a new version will follow. |
| Files of the same test for Abaqus, LS-DYNA and CalculiX | Works. We could try only CalculiX. |
| [Website](https://metareferee.github.io/metareferee/) with [scoreboards](https://metareferee.github.io/metareferee/scoreboards.html) | Online since 27 December 2026. A quick version of the crushing test runs inside the browser. Our own simple methods stand on the scoreboards, and published methods follow when their authors have agreed. |

[project/STATE.md](project/STATE.md) lists what comes next, and [project/GATES.md](project/GATES.md) shows which requirements are met, with the evidence for each.

## Compared with a real test

In 2008, K. Bertoldi and four colleagues published a [test of rubber sheets with holes](https://doi.org/10.1016/j.jmps.2008.03.006). When such a sheet is pressed together, all its holes suddenly change their pattern at a certain point. We rebuilt all five samples on the computer, with up to 204 holes, and used the rubber law from the paper. In the six published tests, the virtual test finds this point at 3.2%, 7.8%, 3.2%, 1.7%, 11.5% and 16.1% strain. The testing machine found it at 4%, 7%, 3%, 1.5%, 11% and 15%.

![Top: three rubber sheets with holes before the test. Middle: the same sheets after the change. In sample 1, the round holes become ovals that point up and sideways in turn. Sample 3 bends in one long wave. In sample 5, the holes of neighbouring rows lean in opposite directions. Bottom: stress against strain. The measured points lie close to the calculated curves.](studies/holes_in_rubber/samples.png)

*Top: before the test. Middle: the calculated shapes. Bottom: the calculated curves. Circles and triangles mark the measured start of the change.*

[The study](studies/holes_in_rubber) explains the details, and it also tells what went wrong at first.

**Printed plastic is harder.** L. Doyle and two colleagues printed 30 lattices from a tough plastic, crushed three samples of each, and published [all curves](https://zenodo.org/records/14725395). We calculated the same samples and stored our curves before we opened theirs. Eight of the lattices hang on necks that are thinner than two printed lines, and there a calculation is of no use. In the other 22, our curve is typically 22% away from the measured one, and our lattices always take in more energy than the real ones, typically 1.2 times as much. But of two lattices with a similar weight, we picked the better one in 86% of all pairs. So the referee is good for comparing lattices, and **its stress is no promise for a printed part**. [This study](studies/printed_lattices) shows every single curve, also for two lattices of printed steel.

## A first finding: small leads do not survive printing

Papers often call one lattice stiffer than another one because it is a few percent ahead in a perfect computer model. We gave 130 lattices realistic flaws: uneven struts, displaced joints and missing struts. With a lead below 5%, the order changed in about one of five cases. With a lead above 10%, it hardly ever changed.

![Left: the share of pairs that change their order falls from 29% for leads below 2% to almost zero for leads above 10%. Right: the simple cubic lattice is ahead of the body-centred one when both are perfect, and behind when both have flaws and little solid material.](studies/imperfect_lattices/order_changes.png)

[The study](studies/imperfect_lattices) explains the calculation and its limits.

## A second finding: one repeating cell is not enough

To save time, a crushing test can calculate a single cell and let it repeat in all directions. We crushed 19 plane cells in this way, and then again as a repeating block of 2 × 2 cells. In eleven of them, the block took in 34% to 86% less energy. In the other eight, hardly anything changed.

![A square grid and a random cell after 20% strain, each calculated once as a single repeating cell and once as a block of 2 × 2 cells. In the single cell of the square grid, all walls bulge in the same way. In the block, the upper row leans to one side and the lower row to the other. The diagrams show that the block bears far less stress.](studies/rules_matter/one_cell_or_block.png)

*Left: a single cell, drawn four times. Middle: a block of 2 × 2 cells.*

In a single cell that repeats, every copy must fold in the same way at the same time. In a block, one row can lean to the left and the next one to the right, which needs much less force. A real part finds this easier way.

[The study](studies/rules_matter) shows how much eight other rules matter. A quick buckling calculation gives a first hint which cells are concerned. The referee now makes it for every design, and its card warns if a large part may be weaker than the tested block. At first, we believed that this calculation could say yes or no. So we wrote down predictions for twelve new cells and [tested them](studies/one_cell_or_block). **Our rule failed:** it was right for only eight of the twelve cells. What remains is a gradual connection: the lower the buckling stress of the block, the more energy it loses.

## How it works

1. **A reader** turns the file into one common description. Struts, pixels, voxels, equations and meshes are all welcome.
2. **Checks** find designs that fall apart, carry no load, or cannot be printed. A failed design is never deleted. It gets a card with the reason.
3. **A recipe** fixes everything about the virtual test: material, loading, friction, mesh and limits. Each recipe has a version and a fingerprint.
4. **Two separate engines** calculate the answer in different ways. If they disagree too much, the card says "unresolved" instead of giving a number.
5. **The card** holds the result, its uncertainty, every setting and all versions, so that anybody can repeat it.

[docs/design.md](docs/design.md) explains every step in plain English, with all formulas.

## A third finding: two programs can agree and still be wrong

MetaReferee never trusts a single program. Two separate engines crush each cell, and they share no physics code. That is not enough, as we learned from our own work.

In an early version, both engines said that the walls of a re-entrant honeycomb buckle at 0.65 MPa. Classical theory says 0.22 MPa. The first engine squeezed the cell too fast, so its walls had no time to bend. The second one used too much artificial damping, a common trick that makes the calculation easier. By chance, both errors had the same size.

![Two diagrams of stress against compression. Before the repair, both engines rise to about 0.65 MPa and fall steeply. After the repair, both stay close to the 0.22 MPa of the theory.](studies/plane_calibration/first_peak.png)

Both engines are repaired, and each card now compares the first peak with the theory as well.

The two engines still differed a little after this repair. We asked why, and this uncovered two more errors of our own. [The study](studies/plane_calibration) tells the whole story.

Later, both engines crushed [60 designs of plastic, rubber and steel](studies/two_engines_three_materials). In 57 of them, the curves differ by less than 8%. A light honeycomb of steel was 17% apart, and again our own test was too fast: steel yields at such a small strain that the normal speed is too high for it. Now the program measures in every test how much work is lost because of the speed, and it repeats the test more slowly if needed. The difference in this honeycomb fell to 2.6%.

In each run, our own engine also keeps an energy account: all the work that is put into a cell must be found again as stored, moving or lost energy. One card said "unresolved", because this account did not close, although the curve looked normal. The reason was one more [fault in our own engine](examples/cards), which is now repaired. [ERRORS.md](project/ERRORS.md) lists every error that we found in our own work. [All studies](studies) are listed on one page.

## A fourth finding: the stiffest lattice is rarely the best bumper

The stiffness of a lattice takes a second to calculate, and a crushing test takes much longer. So many people search for a stiff lattice and hope that it also takes in much energy. We crushed 5,000 random plane cells by the same rules and compared cells of about the same weight. In 72% of all pairs, the stiffer cell also took in more energy. But the stiffest tenth holds only about a third of the cells that are really best.

![Left: 247 cells of about the same weight. The energy grows with the stiffness, but the points scatter widely, and many of the best cells are not among the stiffest. Right: how well six quick guesses find the right order and the best tenth. The very rough crushing test is far ahead of all others.](studies/stiffness_and_crushing/guesses.png)

A very rough crushing test, which takes about ten seconds, is a much better guide. It puts 94% of the pairs into the right order. [The study](studies/stiffness_and_crushing) explains why. All 5,000 cells and their curves are [free to use](datasets/mr_2d).

## Try it

You need Python 3.12 or newer. A graphics card is not needed. With a C compiler, crushing tests run about nine times as fast. Linux and macOS computers often have one, for example gcc or clang.

```bash
git clone https://github.com/MetaReferee/metareferee
cd metareferee
pip install .
metareferee textbook octet --density 0.1 --cell-mm 10 --out octet.json
metareferee score octet.json --html
```

After about a minute, the folder `cards` holds a report that you can open in your web browser. It looks like this:

<img src="docs/pictures/card_octet.png" width="640" alt="The card of an octet lattice. It shows the verdict, scored, a picture of the lattice, and a table with the relative density, the stiffness in several directions and what each number means.">

Below this part, the card lists how certain the result is, all checks, all calculations and the settings that are needed to repeat them. [Complete cards of the crushing test](examples/cards) with the curves of both engines are in the folder of examples.

| Guide | For whom |
| --- | --- |
| [Your first score in ten minutes](docs/guides/first-score.md) | Everybody |
| [Test your own design](docs/guides/own-design.md) | People who design lattices |
| [Crush a plane cell](docs/guides/crush-a-cell.md) | People who care about energy absorption |
| [Turn a measured test into energy figures](docs/guides/measured-curve.md) | People with a testing machine |
| [Compare methods that create designs](docs/guides/compare-methods.md) | People who train computer models |
| [First steps with the data set](examples/first_steps_mr_2d.ipynb) (a notebook) | People who look for good patterns, or who want to train a program |
| [Design a cell for a wanted curve](examples/design_a_cell.ipynb) (a notebook) | People who know which behaviour they want and look for a pattern that has it |
| [Predict a curve](docs/guides/predict-a-curve.md) | People whose program says how a cell will behave |
| [Submit a method](docs/guides/submit-a-method.md) | People whose program designs cells for a wanted curve |
| [Let an AI assistant ask the referee](docs/guides/ask-with-an-assistant.md) | People who design with an AI assistant |
| [Repeat a test in your own solver](docs/guides/other-solvers.md) | People who use Abaqus, LS-DYNA or CalculiX |
| [Connect another solver](docs/guides/add-a-solver.md) | People who write simulation programs |
| [Add a new kind of test](docs/guides/add-a-track.md) | People who miss a question that the referee should answer |
| [Solver round 1](rounds/solvers_1) (prepared, not open yet) | People who can crush a part with their own simulation program |
| [Printed round 1](rounds/printed_1) (prepared, not open yet) | Laboratories with a printer and a testing machine, and everybody who wants to foresee a real test |
| [Check a paper on lattices: nine questions](docs/guides/for-reviewers.md) | People who review papers or choose a lattice for a product |
| [A referee in 200 lines](examples/referee_in_200_lines.py) | People who want to see the idea without the package |
| [Make an animation of a crushing test](examples/crushing_film.py) | People who want to show how a cell folds |

## In research and in teaching

Research groups can test their designs by the same rules as everybody else, check a result with a second program before they publish it, and train their methods with two open data sets, [MR-2D](datasets/mr_2d) and [MR-Truss](datasets/mr_truss). In a course on architected materials, students can crush lattices in the browser without installing anything. Later, they test their own designs and learn to read a card critically. [Your first score](docs/guides/first-score.md) and [nine questions for a paper on lattices](docs/guides/for-reviewers.md) are good first exercises.

## A result is not a safety certificate

All results are simulations. Do not use them as proof that a helmet, a vehicle, a building or an implant is safe.

## How this project is made

MetaReferee was created, directed and built by [Dr Farooq Azam](https://profiles.ucl.ac.uk/79004-farooq-azam), Department of Mechanical Engineering, University College London, with assistance from AI agents. Nothing here asks for blind trust. The physics is tested against exact answers from textbooks, against values from a separate script, and by two methods that share no physics code. [project/CLAIMS.md](project/CLAIMS.md) links every claim to its evidence. Critical reviews by people are very welcome, and an issue on this page is the best way to give one.

## Taking part

You do not need to be a programmer. Reports of wrong or confusing results are the most valuable contribution. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to begin.

## Licence and citation

The main package is free under the [Apache License 2.0](LICENSE). A separate plug-in for the solver fedoo is under the GNU General Public License 3, because fedoo is. [CITATION.cff](CITATION.cff) tells you how to cite the project, and [THIRD_PARTY.md](THIRD_PARTY.md) lists the work of others that it builds on.
