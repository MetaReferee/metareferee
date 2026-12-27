# State of the project

Updated on 27 December 2026.

**Done.** Stages 1 and 2 of the plan, most of Stage 3, and large parts of Stages 4, 5 and 6: twelve kinds of test (all of them still experimental), crushing engines for plane cells, for struts, thin walls and thick parts in space, blocks between two plates, files for three other solvers, a fast guesser with its model card, scores of six simple methods, a website that crushes a cell inside the browser, access for assistants on the user's own computer, a path for submissions, and two prepared rounds for other groups: one for simulation programs and one with printed parts. Two separate programs agree for 57 of 60 designs in three materials. [GATES.md](GATES.md) lists every requirement and its evidence.

**Running on GitHub's computers.** The official tests of our own simple methods for designs, two searches for good designs, the data set MR-Truss with 5,000 lattices of struts in space, experiments with the fast guesser, the textbook lattices with recipe 0.9, a comparison of [two programs in space](../studies/two_engines_in_space), a comparison with CalculiX for struts and thick walls in space, and a study of [winners with small flaws](../studies/fragile_winners).

**Next.** The results of these calculations, and a guesser for lattices of struts. Then the replicas of published curves of shells (R2) and of rubber sheets (R4). Their results stay private until the authors have seen them.

**Waiting for people.** Ten questions wait for the owner, see [QUESTIONS.md](QUESTIONS.md). Also needed are the interest of outside groups, the first scores of published methods with a reply period for their authors, laboratories that crush printed parts, and an [independent check](INDEPENDENT_CHECK.md).

**Known weak points.**

- Only one kind of measured test was compared so far, with rubber sheets from the literature. No printed plastic or metal part has been compared with a measurement.
- In space, the second engine can only check single cells that are filled with small bricks, because a block would take days. Struts as beams and thin walls still have one engine of our own each. For thin walls, CalculiX has confirmed single cells of four lattices up to 25% compression. So no result there is more than experimental.
- Struts are chains of beams. Where they are short and thick, a joint is stiffer or softer than the solid part. [strut_joints](../studies/strut_joints) measures how much.
- The official block of 2 × 2 cells is too small for some cells. The card warns about it, but it cannot correct the number.
- Some cells can fold in several ways. For two of 60 designs, the two engines end up 17% and 20% apart.
- Only Tracks C, E and T slow a test down when a cell needs it. Tracks F, G, R and S still use one fixed speed. For most cells of hard plastic, this matters little.
- The second engine stops early in some very dense cells and in some soft sheets, so it confirms only a part of these curves.
- The check for the thinnest wall can miss a neck that is shorter than about four pixels.
- The plane engine is slow without a graphics card, and it has never been tried on one. A complete crushing test of a plastic cell takes from ten minutes to four hours on one processor core, and rubber or steel can take longer.
- The solids are laws from data sheets and papers. They leave out the speed of the test, the layers of a print, and damage.
- The fast guesser is only reliable for kinds of cells that it knows. For a kind that was left out of its training, the quick level was typically wrong by 14% to 41%, and only half to three quarters of the curves lay in its stated range.
- One author wrote the code and the tests, with an AI model.
