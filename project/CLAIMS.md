# Claims and their evidence

Every claim in the texts of this project has a line here. If the evidence disappears, the claim must go.

| Claim | Where it is made | Evidence |
| --- | --- | --- |
| Two lattices with the same nodes and the same weight differ in stiffness by a factor of 29 | README | `tests/test_stiffness_engines.py::test_same_nodes_but_29_times_stiffer` and `verification/reference_checks.py`, which use different formulas |
| No file can run code on the user's computer | README, SECURITY | `tests/test_readers.py`, section "dangerous and broken files". The search with a million random files per reader has not been run yet. |
| The way in which a lattice is written never changes the verdict | docs/design.md | `tests/test_checks.py::test_the_way_a_lattice_is_written_never_changes_the_verdict` |
| No similar referee for crushing was found | docs/related_work.md | Web search on 24 December 2026. A search cannot prove absence. |
