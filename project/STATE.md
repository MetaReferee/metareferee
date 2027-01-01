# State of the project

Updated on 1 January 2027.

**Done.** Stages 1 and 2 of the plan, most of Stage 3, and large parts of Stages 4, 5 and 6: twelve kinds of test (all of them still experimental), crushing engines for plane cells, for struts, thin walls and thick parts in space, blocks between two plates, files for three other solvers, two open data sets, a fast guesser with its model card, scores of simple methods, access for assistants on the user's own computer, a path for submissions, and two prepared rounds for other groups: one for simulation programs and one with printed parts. The [website](https://metareferee.github.io/metareferee/) is online since 27 December 2026 and crushes a cell inside the browser. Two separate programs agree for 57 of 60 plane designs in three materials, and for 18 of 20 lattices in space. The test was compared with measured rubber sheets, and since 1 January 2027 also with [32 printed lattices](../studies/printed_lattices) of plastic and steel. [GATES.md](GATES.md) lists every requirement and its evidence.

**New since 1 January 2027.** Better rules for [lattices of struts](../studies/random_struts) and for [dense thin walls](../verification/README.md#thin-walls-and-small-bricks) are in force (recipes `crush-struts-3d` 0.5 and `crush-shells-3d` 0.5).

**Where to continue.** GitHub keeps the logs of its computers for 90 days.

1. **The data set of strut lattices, [MR-Truss](../datasets/mr_truss) 0.2.** All 4,766 lattices are calculated again with the new rules in run [53133367920](https://github.com/MetaReferee/metareferee/actions/runs/53133367920). When it is finished: collect the lines with `generate.py collect`, calculate a sample with `--fine`, renew the page of the data set, train the [guesser for struts](../training/strut_guesser) again, and repeat [stiffness_and_crushing](../studies/stiffness_and_crushing) for lattices in space.
2. **A new data set of smooth walls, [MR-Shell](../datasets/mr_shell).** The calculation of about 1,200 random walls runs in [53138306640](https://github.com/MetaReferee/metareferee/actions/runs/53138306640). When it is finished: `generate.py collect`, a sample with `--kind fine` and `--kind cell`, a page with facts and pictures, and the description for data search engines (`tools/describe_data.py`).
3. **A new sample of planted errors** is a part of the long checks in run [53128777749](https://github.com/MetaReferee/metareferee/actions/runs/53128777749).
4. **The first release,** after the owner's yes ([RELEASE.md](RELEASE.md)). It is best to wait for point 1.
5. **Why is the calculated stress of printed plastic too high?** The [comparison](../studies/printed_lattices) names three possible reasons. The quickest way to an answer is the measured law of a printed solid, for example from the [round with printed parts](../rounds/printed_1).

The replicas of published shells (R2) and of published rubber sheets (R4) are in a private repository of the organisation. Both are finished. Their results stay private until the authors have seen them.

**Waiting for people.** The owner has answered all questions, and all settings of GitHub and Zenodo are done. Five things remain that only a person can do, see [QUESTIONS.md](QUESTIONS.md). Also needed are the interest of outside groups, the first scores of published methods with a reply period for their authors, laboratories that crush printed parts, and an [independent check](INDEPENDENT_CHECK.md).

**Known weak points.**

- **The calculated stress of printed plastic is too high.** For 22 lattices, the calculated energy is typically 1.2 times the measured one. Our bricks explain only about 3% of this, and the main reason is not known yet. The order of two lattices is right in 86% of all pairs. For lattices with necks that are thinner than two printed lines, the calculation is of no use. Only one plastic and one steel were compared.
- **The quick test for lattices of struts describes struts as beams.** For random lattices, its curve is typically 8% and in nine of ten cases less than 22% away from a much finer calculation. Most of this error begins when struts touch each other. In seven of 47 random lattices, its two meshes differ by more than the allowed 10%, so the card gives no clear result. The data set MR-Truss 0.1 was still made with the older rules.
- **Thin walls are a little too soft.** Compared with the same walls made of small bricks, nine of ten lattices are less than 10% away, and very light or strongly curved walls take in up to 12% less energy. An option lets a wall change its thickness, but it brought no clear gain, so the official test does not use it.
- In space, the second engine can only check single cells that are filled with small bricks, because a block would take days. Struts as beams and thin walls still have one engine of our own each. CalculiX has confirmed single cells of four lattices with thin walls and of two with thick walls, up to 25% compression. So no result there is more than experimental.
- At the start of a test, our small bricks are 6% to 10% too soft for the diamond lattice, and right to 3% for the four other kinds of strut lattices that we checked against an exact drawing, see [design.md](../docs/design.md#thick-lattices-and-voxels-in-space). The whole curve suffers less.
- The official block of 2 × 2 cells is too small for some cells. The card warns about it, but it cannot correct the number.
- Some cells can fold in several ways. For two of 60 designs, the two engines end up 17% and 20% apart.
- Only Tracks C, E and T slow a test down when a cell needs it. Tracks F, G, R and S still use one fixed speed. For most cells of hard plastic, this matters little.
- The second engine stops early in some very dense cells and in some soft sheets, so it confirms only a part of these curves.
- The mesh of a crushing test follows the thinnest wall, but some cells have a short neck that is much narrower. In the data set MR-2D, 84 of 4,998 cells have a neck of at most 3 of 96 pixels, although no wall is that thin. A check with 16 cells found no harm in the usual case: with the official mesh, a typical curve is 2.3% away from one with a mesh twice as fine, with and without such necks. But the worst case is larger with a neck (7.8% instead of 5.0%). The check for printers finds such necks now.
- The plane engine is slow without a graphics card, and it has never been tried on one. A complete crushing test of a plastic cell takes from ten minutes to four hours on one processor core, and rubber or steel can take longer.
- The solids are laws from data sheets and papers. They leave out the speed of the test, the layers of a print, and damage.
- The fast guesser is only reliable for kinds of cells that it knows. For a kind that was left out of its training, the quick level was typically wrong by 14% to 41%, and only half to three quarters of the curves lay in its stated range.
- One author built the code and the tests, with assistance from AI agents. No second person has checked them yet.
