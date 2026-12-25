# State of the project

Updated on 25 December 2026.

**Done.** Stage 1 of the plan: core objects, safe readers, checks, two stiffness methods, energy figures, fair statistics, cards and the command line. Most of Stage 2: two separate crushing engines for plane cells of plastic and rubber, a track for imperfect lattices, complete [example cards](../examples/cards), a first comparison with a [measured test](../studies/holes_in_rubber), and [ten other studies](../studies). [GATES.md](GATES.md) lists the evidence.

**Next.** The owner decides at the gate of Stage 2. Two of its three requirements need people: the comparison with 50 published curves (a download of 9.9 GB), and the interest of three outside groups. The questions are in [QUESTIONS.md](QUESTIONS.md).

**After that, if the answer is yes.** Stage 3: all 60 calibration designs in three materials, crushing of lattices in space, the tracks for target curves and energy absorption, and the first public ranking.

**Known weak points.**

- Only one kind of measured test was compared so far, with rubber sheets from the literature. No printed plastic part has been compared with a measurement.
- The official block of 2 × 2 cells is too small for some cells. The card warns about it, but it cannot correct the number.
- Some cells can fold in several ways. For one of 20 cells, the two engines end up 20% apart.
- The second engine stops early in some very dense cells and in some soft sheets, so it confirms only a part of these curves.
- Without friction, the tip of a tight fold can rattle in the own engine, because the contact there switches on and off. This created up to 0.5% of the energy in one of our studies. The official test has friction, and the same cells then closed their energy account to within 0.004%.
- The own engine is slow without a graphics card, and it has never been tried on one. A complete crushing test takes from half an hour to many hours.
- One author wrote the code and the tests. [INDEPENDENT_CHECK.md](INDEPENDENT_CHECK.md) describes the check by somebody else that is still missing.
