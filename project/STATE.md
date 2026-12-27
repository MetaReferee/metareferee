# State of the project

Updated on 27 December 2026.

**Done.** Stages 1 and 2 of the plan, most of Stage 3, and large parts of Stages 4, 5 and 6: twelve kinds of test (all of them still experimental), crushing engines for plane cells, for struts, thin walls and thick parts in space, blocks between two plates, files for three other solvers, two open data sets, a fast guesser with its model card, scores of eight simple methods, access for assistants on the user's own computer, a path for submissions, and two prepared rounds for other groups: one for simulation programs and one with printed parts. The [website](https://metareferee.github.io/metareferee/) is online since 27 December 2026 and crushes a cell inside the browser. Two separate programs agree for 57 of 60 plane designs in three materials, and for 18 of 20 lattices in space. [GATES.md](GATES.md) lists every requirement and its evidence.

**Running on GitHub's computers.** The calculations for the first [comparison with printed lattices](../studies/printed_lattices), and the study with [48 random lattices of struts](../studies/random_struts), with a check of its small bricks. The replica of published curves of shells (R2) runs in a private repository of the organisation. The replica of published rubber sheets (R4) is finished. Both results stay private until the authors have seen them.

**Next.** The official tests of our three other methods for designs, and a new sample of planted errors. A better quick test for lattices of struts, see the weak points.

**Waiting for people.** The owner has answered all questions, and all settings of GitHub and Zenodo are done. Five things remain that only a person can do, see [QUESTIONS.md](QUESTIONS.md). Also needed are the interest of outside groups, the first scores of published methods with a reply period for their authors, laboratories that crush printed parts, and an [independent check](INDEPENDENT_CHECK.md).

**Known weak points.**

- Only one kind of measured test was compared so far, with rubber sheets from the literature. No printed plastic or metal part has been compared with a measurement. This comparison is running.
- **The quick test for lattices of struts often gives no clear result.** In 35 of 94 random lattices, its two meshes differ by more than the allowed 10%. On 27 December, we found the main reason: near a joint, the mesh decided when two struts begin to push each other ([ERRORS.md](ERRORS.md)). With a better rule, no lattice of a sample of 47 is above 10%. The rule is in the program, but it is not in force yet.
- **The same test had two more weak points.** Its beams folded inside of a joint, but a real strut folds where it leaves the joint, because the thick joint does not yield. And a strut that was bent until it yielded could still resist a twist like new. With better rules, the distance from a much finer calculation falls from between 5% and 23% to between 1% and 7% for eight of nine well-known lattices ([strut_joints](../studies/strut_joints)). Only an upright strut that folds completely, as in the light simple cubic lattice, is still too weak (19%). [random_struts](../studies/random_struts) checks all three rules with 48 random lattices. The first six show larger differences once struts begin to touch each other. Then the recipe changes, and the data set [MR-Truss](../datasets/mr_truss) is calculated again.
- In space, the second engine can only check single cells that are filled with small bricks, because a block would take days. Struts as beams and thin walls still have one engine of our own each. CalculiX has confirmed single cells of four lattices with thin walls and of two with thick walls, up to 25% compression. So no result there is more than experimental.
- At the start of a test, our small bricks are 6% to 10% too soft for the diamond lattice, and right to 3% for the four other kinds of strut lattices that we checked against an exact drawing, see [design.md](../docs/design.md#thick-lattices-and-voxels-in-space). The whole curve suffers less.
- The official block of 2 × 2 cells is too small for some cells. The card warns about it, but it cannot correct the number.
- Some cells can fold in several ways. For two of 60 designs, the two engines end up 17% and 20% apart.
- Only Tracks C, E and T slow a test down when a cell needs it. Tracks F, G, R and S still use one fixed speed. For most cells of hard plastic, this matters little.
- The second engine stops early in some very dense cells and in some soft sheets, so it confirms only a part of these curves.
- The mesh of a crushing test follows the thinnest wall, but some cells have a short neck that is much narrower. In the data set MR-2D, 84 of 4,998 cells have a neck of at most 3 of 96 pixels, although no wall is that thin. A check whether this spoils their curves is running. The check for printers finds such necks now.
- The plane engine is slow without a graphics card, and it has never been tried on one. A complete crushing test of a plastic cell takes from ten minutes to four hours on one processor core, and rubber or steel can take longer.
- The solids are laws from data sheets and papers. They leave out the speed of the test, the layers of a print, and damage.
- The fast guesser is only reliable for kinds of cells that it knows. For a kind that was left out of its training, the quick level was typically wrong by 14% to 41%, and only half to three quarters of the curves lay in its stated range.
- One author wrote the code and the tests, with an AI model.
