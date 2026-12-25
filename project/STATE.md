# State of the project

Updated on 25 December 2026.

**Done.** Stage 1 of the plan: core objects, safe readers, checks, two stiffness methods, energy figures, fair statistics, cards and the command line. Most of Stage 2: two separate crushing engines for plane cells of plastic and rubber, a track for imperfect lattices, complete [example cards](../examples/cards), a first comparison with a [measured test](../studies/holes_in_rubber), and [ten other studies](../studies). [GATES.md](GATES.md) lists the evidence.

**Now.** On 25 December 2026, the owner approved the open decisions and asked for the remaining stages. The comparison with 50 published curves is running. Work on Stage 3 has begun: the tracks for buckling, energy absorption and target curves, and the first public table.

**Still open from Stage 2.** The interest of three outside groups. Only people can do this. The questions are in [QUESTIONS.md](QUESTIONS.md).

**Known weak points.**

- Only one kind of measured test was compared so far, with rubber sheets from the literature. No printed plastic part has been compared with a measurement.
- The official block of 2 × 2 cells is too small for some cells. The card warns about it, but it cannot correct the number.
- Some cells can fold in several ways. For one of 20 cells, the two engines end up 20% apart.
- The second engine stops early in some very dense cells and in some soft sheets, so it confirms only a part of these curves.
- Without friction, the tip of a tight fold can rattle in the own engine, because the contact there switches on and off. This created up to 0.5% of the energy in one of our studies. The official test has friction, and the same cells then closed their energy account to within 0.004%.
- The own engine is slow without a graphics card, and it has never been tried on one. A complete crushing test takes from half an hour to many hours.
- One author wrote the code and the tests. [INDEPENDENT_CHECK.md](INDEPENDENT_CHECK.md) describes the check by somebody else that is still missing.
