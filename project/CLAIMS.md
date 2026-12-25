# Claims and their evidence

Every claim in the texts of this project has a line here. If the evidence disappears, the claim must go.

| Claim | Where it is made | Evidence |
| --- | --- | --- |
| Two lattices with the same nodes and the same weight differ in stiffness by a factor of 29 | README | `tests/test_stiffness_engines.py::test_same_nodes_but_29_times_stiffer` and `verification/reference_checks.py`, which use different formulas |
| No file can run code on the user's computer | README, SECURITY | `tests/test_readers.py`, section "dangerous and broken files". Two runs with a million damaged files for each of eight readers ended without a failure ([RUNS](RUNS/README.md)). |
| The way in which a lattice is written never changes the verdict | docs/design.md | `tests/test_checks.py::test_the_way_a_lattice_is_written_never_changes_the_verdict` |
| No similar referee for crushing was found | docs/related_work.md | Web search on 24 December 2026. A search cannot prove absence. |
| With a lead below 5%, printing flaws change the order of two lattices in about one of five cases. With a lead above 10%, they hardly ever do. | README | [studies/imperfect_lattices](../studies/imperfect_lattices), 7,140 pairs of 120 lattices. The size of two of the three flaws is assumed. |
| The beam method agrees with a published catalogue within 1% for 95 in 100 trusses | studies/README.md | [studies/truss_catalogue](../studies/truss_catalogue), 17,204 trusses |
| The stated uncertainty of the stiffness covers the real error | docs/design.md | [studies/stiffness_resolution](../studies/stiffness_resolution), 48 lattices |
| Two separate crushing engines differ by 1.4% in a typical cell, and by 20% in one of 20 cells | README, docs/design.md | [studies/plane_calibration](../studies/plane_calibration), 20 plane cells. One of them has a result only with the finer mesh. |
| The virtual test finds the change of the pattern in measured rubber sheets at 3.2%, 7.8%, 3.2%, 1.7%, 11.5% and 16.1% strain instead of 4%, 7%, 3%, 1.5%, 11% and 15% | README | [studies/holes_in_rubber](../studies/holes_in_rubber), second engine. The measured numbers come from the text of the paper. These runs with a tiny flaw in the shape of the first pattern were added to the plan after the first result. |
| In eight of 16 plane cells, a block of 2 × 2 cells takes in 34% to 86% less energy than a single repeating cell, and in the other eight the change is below 5% | README, studies/README.md | [studies/rules_matter](../studies/rules_matter), own engine |
| The lower the buckling stress of a block, the more energy it loses against a single cell | README | [studies/one_cell_or_block](../studies/one_cell_or_block): rank correlation 0.90 in nine new cells. The sharper rule that we had predicted beforehand failed there. |
| The first pattern of an endless sheet is found with a single cell | docs/design.md | `tests/test_modes.py`: the same stress as in direct calculations with 4 and 16 cells, and beam theory for long waves |
| Both engines once agreed on a first peak that was three times too high | README, docs/design.md, [ERRORS](ERRORS.md) | `studies/plane_calibration/results/round_2.csv` and `round_3.csv`, and the buckling calculation that is tested in `tests/test_modes.py` |
| An energy account that did not close led us to a fault in our own engine, although the curve looked normal | README, docs/design.md | The old card in [examples/cards/history](../examples/cards/history), and `test_a_stressed_wall_gains_no_energy_while_it_swings`, which fails with the former version of the engine |
| The tests notice nine in ten planted errors | verification/README.md | Third random sample, run 51676396383: 262 of 285 errors in calculations (91.9%), and 305 of 339 in all parts (90.0%). Fourth sample, on the development computer: 193 of 206 (93.7%) and 238 of 253 (94.1%). `tools/harmless_changes.json` lists the changes that do not count, because they have no effect, with a reason for each. The author of the code judged them, not an independent person. |
