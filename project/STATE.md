# State of the project

Updated on 27 December 2026.

**Done.** Stages 1 and 2 of the plan, most of Stage 3, and large parts of Stages 4, 5 and 6: twelve kinds of test (all of them still experimental), crushing engines for plane cells, for struts, thin walls and thick parts in space, blocks between two plates, files for three other solvers, a website that crushes a cell inside the browser, access for assistants on the user's own computer, and a path for submissions. Two separate programs agree for 57 of 60 designs in three materials. [GATES.md](GATES.md) lists every requirement and its evidence.

**Running on GitHub's computers.** The textbook lattices with recipe 0.9, and a part of the target curves.

**Next.** The first public tables with our own simple baselines, and the study of [two programs in space](../studies/two_engines_in_space). Then the replica of published curves of shells.

**Waiting for people.** The questions to the owner are answered, see [QUESTIONS.md](QUESTIONS.md). Still needed are the interest of outside groups, the first scores of published methods with a reply period for their authors, laboratories that crush printed parts, and an [independent check](INDEPENDENT_CHECK.md).

**Known weak points.**

- Only one kind of measured test was compared so far, with rubber sheets from the literature. No printed plastic or metal part has been compared with a measurement.
- In space, the second engine can only check single cells that are filled with small bricks, because a block would take days. Struts as beams and thin walls still have one engine of our own each. So no result there is more than experimental.
- Struts are chains of beams. Where they are short and thick, a joint is stiffer or softer than the solid part. [strut_joints](../studies/strut_joints) measures how much.
- The official block of 2 × 2 cells is too small for some cells. The card warns about it, but it cannot correct the number.
- Some cells can fold in several ways. For two of 60 designs, the two engines end up 17% and 20% apart.
- Only Tracks C, E and T slow a test down when a cell needs it. Tracks F, G, R and S still use one fixed speed. For most cells of hard plastic, this matters little.
- The second engine stops early in some very dense cells and in some soft sheets, so it confirms only a part of these curves.
- The check for the thinnest wall can miss a neck that is shorter than about four pixels.
- The plane engine is slow without a graphics card, and it has never been tried on one. A complete crushing test of a plastic cell takes from ten minutes to four hours on one processor core, and rubber or steel can take longer.
- The solids are laws from data sheets and papers. They leave out the speed of the test, the layers of a print, and damage.
- One author wrote the code and the tests, with an AI model.
