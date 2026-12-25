# State of the project

Updated on 25 December 2026, late in the evening (UTC).

**Done.** Stages 1 and 2 of the plan, and large parts of Stages 3, 5 and 6: twelve kinds of test (all of them still experimental), crushing engines for plane cells, for struts in space and for thin walls in space, blocks between two plates, files for three other solvers, a website that crushes a cell inside the browser, access for assistants on the user's own computer, and a path for submissions. [GATES.md](GATES.md) lists every requirement and its evidence.

**Running on GitHub's computers.** The crushing curves of 5,000 plane cells for the data set MR-2D, the 312 target curves, and repeated runs of some studies.

**Next.** Stage 4: the baselines and the fast guesser, as soon as the data are complete. Then the first public table with our own simple baselines, and the studies that need the data. After that, the replica of published curves of shells.

**Waiting for people.** The questions to the owner are answered, see [QUESTIONS.md](QUESTIONS.md). Still needed are the interest of outside groups, the first scores of published methods with a reply period for their authors, laboratories that crush printed parts, and an [independent check](INDEPENDENT_CHECK.md).

**Known weak points.**

- Only one kind of measured test was compared so far, with rubber sheets from the literature. No printed plastic or metal part has been compared with a measurement.
- Lattices in space have only one crushing engine. A second, independent one is missing, so no result there is more than experimental.
- Struts are chains of beams. Where they are short and thick, a joint is stiffer or softer than the solid part. [strut_joints](../studies/strut_joints) measures how much.
- The official block of 2 × 2 cells is too small for some cells. The card warns about it, but it cannot correct the number.
- Some cells can fold in several ways. For one of 20 cells, the two engines end up 20% apart.
- The second engine stops early in some very dense cells and in some soft sheets, so it confirms only a part of these curves.
- The check for the thinnest wall can miss a neck that is shorter than about four pixels.
- Without friction, the tip of a tight fold can rattle in the plane engine, because the contact there switches on and off. This created up to 0.5% of the energy in one of our studies. The official test has friction, and the same cells then closed their energy account to within 0.004%.
- The plane engine is slow without a graphics card, and it has never been tried on one. A complete crushing test takes from some minutes to many hours.
- The solids are laws from data sheets and papers. They leave out the speed of the test, the layers of a print, and damage.
- One author wrote the code and the tests, with an AI model.
