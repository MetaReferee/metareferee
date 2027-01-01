# Stage gates

Each stage of the plan ends at a gate. A gate is passed only when a person has approved it. "Met" means that the evidence exists.

**About the order.** The plan asks for a person's approval between the stages. The owner asked for the tool to be built without a pause. On 25 December 2026, the owner approved the open decisions and asked for the remaining stages, although two requirements of Stage 2 were still open. The owner can still reject any result below.

## Stage 0: foundations

| Requirement | State | Evidence |
| --- | --- | --- |
| Repository, records and automatic checks exist | Met | This repository, `.github/workflows/checks.yml` |
| Every dataset has a licence entry | Met | `docs/datasets.md` |
| The search for similar projects was repeated | Met | `docs/related_work.md`, 24 December 2026 |
| Letters to other groups are drafted | Met | Seven letters are ready for the owner to read, change and send. Nobody has been contacted. |
| Name approved by a person | Met | The owner created the organisation MetaReferee |
| Licence approved by a person | Met | The owner approved Apache-2.0 on 25 December 2026 |
| Budget approved by a person | Not needed yet | Nothing has been spent |

## Stage 1: reference cases and the stiffness track

| Requirement | State | Evidence |
| --- | --- | --- |
| Every linear reference case passes | Met | [verification/README.md](../verification/README.md) lists every case with its test. The quick ones run with each change, the larger ones in the [long checks](RUNS/README.md). |
| At least 90% of planted errors are noticed | Met | In the latest random sample of 360 errors, the tests noticed 93.5% of the ones in calculations and 90.9% of all. The two samples before gave 93.7% and 91.9% in calculations, and the first two gave 75.7% and 78.2%. Tests were added after each one. Two parts were then checked on their own. In the buckling calculation, the tests first noticed 37 of 42 errors. In the lines of the [last correction](ERRORS.md) of the own engine, all 98 possible errors were planted, and the tests first noticed 95. With new tests, they notice all of them. Changes without any effect do not count, see `tools/harmless_changes.json`. |
| No hostile file crashes a reader | Met | Two runs with a million damaged files for each of eight readers |

## Stage 2: go or stop

| Requirement | State | Evidence |
| --- | --- | --- |
| Median curve error at most 0.08 for 50 published curves, and below 0.15 for four in five | Calculated, the result is not public yet | [validation/](../validation) holds the programs and the recipe. The comparison has been made. Our rule gives the authors of the published curves at least 30 days before we write about the result. |
| At least one finding beyond the original papers | Evidence exists | [studies/imperfect_lattices](../studies/imperfect_lattices): small leads in a ranking do not survive printing flaws. [studies/rules_matter](../studies/rules_matter): a single repeating cell can take in several times as much energy as a block of cells. |
| At least three outside groups would use the tool | **Open** | Only people can do this. The letters are ready. |

The work of Stage 2 itself:

| Task | State |
| --- | --- |
| Plug-in for the second engine fedoo | Done |
| Own crushing engine on an ordinary processor | Done, also for graphics cards in principle, but never tried on one |
| Replica R1 (VideoMetamaterials) | Done for the 50 designs that the plan asks for, and for 100 further designs, which were not used to correct the recipe. The authors get the result first, and it appears here at least 30 days later. |
| Replica R4 (stretched rubber sheets) | The comparison was finished on 27 December 2026. Its rules were written before any result, and the program that stretches and shears a sheet at the same time agrees with our crushing engine within 1% for a first sheet. The authors get the result first, and it appears here at least 30 days later. |
| Ten designs with small flaws, a finer mesh and other rules | Done, with 12 to 20 designs each: [imperfect_crushing](../studies/imperfect_crushing), [plane_calibration](../studies/plane_calibration), [speed_and_contact](../studies/speed_and_contact) and [rules_matter](../studies/rules_matter) |
| A first comparison with a measured test (not asked for by the plan) | [holes_in_rubber](../studies/holes_in_rubber): rubber sheets with holes |

**The owner decided to go on** on 25 December 2026.

## Stage 3: second engine and version 0.1

| Requirement | State | Evidence |
| --- | --- | --- |
| Own engine for plane solids, for struts and for thin walls in space | Done for ordinary processors. The plane engine could also use a graphics card, but nobody has tried it. | [design.md](../docs/design.md), `tests/test_fast_engine.py`, `tests/test_strut_engine.py` |
| Tracks B, C, T and E, the library of textbook lattices and the defect in wall thickness | Done, as experimental tracks, with yardsticks from textbook lattices for buckling and for energy. | `src/metareferee/tracks` |
| Do two engines agree on 60 designs in three materials? (S2) | Done. The typical distance is 2.9% (limit 3%). In the first round, 56 of 60 designs stayed below 8%, one too few. After the correction of a fault in our mesh, it is 57 of 60. | [two_engines_three_materials](../studies/two_engines_three_materials), [plane_calibration](../studies/plane_calibration) |
| Which settings are safe? (S3) | Part of it: 20 designs, three meshes, two speeds, and different contact settings | [plane_calibration](../studies/plane_calibration), [speed_and_contact](../studies/speed_and_contact) |
| How much do the rules matter? (S8) | Done with 20 designs | [rules_matter](../studies/rules_matter) |
| A public table with a simple baseline and one published method | Half done. The table for predicted curves (Track P) holds our own simple methods. The table for designed cells (Track T) holds two of our own simple methods, whose official tests are complete. The tests of three further ones wait for free computers. A published method needs the approval of the owner and a reply period of 30 days. | [baselines/](../baselines), [submissions/](../submissions), [website/](../website) |
| Three tutorials and a version in 200 lines | Done, there are 13 guides and two notebooks | [docs/guides](../docs/guides), [examples](../examples) |
| **Gate:** both engines agree on the 60 designs | **Met in the second round**, with no design to spare. Both rounds are published. | [two_engines_three_materials](../studies/two_engines_three_materials) |
| **Gate:** a new user gets a first score within ten minutes | The commands take about a minute on a clean computer. No new user has tried it yet. | [first-score.md](../docs/guides/first-score.md) |

## Stage 4: data, baselines and the fast guesser

| Requirement | State | Evidence |
| --- | --- | --- |
| Data set of plane cells (MR-2D) | Done, version 0.1: 5,000 cells in one material, and 24,536 further cells with a rougher test. The plan asks for 50,000 cells and more materials in later versions. | [datasets/mr_2d](../datasets/mr_2d) |
| Data set of lattices of struts in space (MR-Truss) | Version 0.1 is done: 4,766 lattices in one material. Some of its curves have a [known error](ERRORS.md), so it will be calculated again. The curves come from a quick test with beams, which is less certain than the test for plane cells. The plan asks for more lattices in later versions. | [datasets/mr_truss](../datasets/mr_truss) |
| Other data sets of the plan | **Running:** about 1,200 random smooth walls in space ([MR-Shell](../datasets/mr_shell)). Not started: cells with measured flaws. | [datasets/mr_shell](../datasets/mr_shell) |
| Simple methods for comparison (baselines) | Done for Track P: six methods, scored with 80 and 160 cells. For Track T, two of five methods have their official score. The tests of the other three wait for free computers. | [baselines/](../baselines) |
| The fast guesser | Done for plane cells, as an experimental part. It is good enough for the kinds of cells that it knows (typical error 7.9% and 5.1%, wanted: at most 8%). For a kind that it has never seen, the quick level misses the wanted 15% clearly. A second guesser knows lattices of struts in space. It misses both limits, with a typical error of 15% for known families and up to 37% for an unknown one. | [model card](../training/fast_guesser), [struts](../training/strut_guesser) |
| Tracks D and P | Done, as experimental tracks | [design.md](../docs/design.md) |
| How much does "best of N" flatter a method? (S7) | Done | [best_of_many](../studies/best_of_many) |
| Does stiffness predict crushing performance? (S5, planned for Stage 6) | Done for plane cells and for lattices of struts in space | [stiffness_and_crushing](../studies/stiffness_and_crushing) |
| **Gate:** training with shuffled answers fails, the stated ranges are right, one command trains everything again | **Mostly met.** Training with shuffled answers fails as it should (typical error 55%). One command trains everything again. The stated ranges hold 94% and 96% of all curves in place of the promised 90%, so they are a little too wide. | [model card](../training/fast_guesser), `training/fast_guesser/everything.sh` |

## Stage 5: three dimensions and more tracks

| Requirement | State | Evidence |
| --- | --- | --- |
| Crushing of lattices of slender struts in space | Done with one engine of our own, experimental. Against a much finer calculation of random lattices, nine of ten curves are less than 22% away, and the order was right in all 41 pairs with a similar weight. In seven of 47 random lattices, the two official meshes still differ by more than the allowed 10%, so the card gives no clear result. | `tests/test_strut_engine.py`, [random_struts](../studies/random_struts), [strut_joints](../studies/strut_joints) |
| Crushing of thick lattices in space | Done with small bricks, experimental. Two separate programs can crush them. The stiffness of ten lattices of struts was compared with an exact drawing. With the bricks of the official recipe, it is right to 3% for eight of them and 6% to 10% too low for the diamond lattice. | `tests/test_solid_engine.py`, [design.md](../docs/design.md#thick-lattices-and-voxels-in-space), [exact_struts.py](../verification/exact_struts.py) |
| Do two separate programs agree on 20 lattices in space? (an addition to S2) | Done in two rounds. The typical distance is 1.1% (limit 3%). **One limit is missed by one design:** 18 of 20 designs stay below 8%, and the plan asked for 19. The other two need a finer mesh. | [two_engines_in_space](../studies/two_engines_in_space) |
| Crushing of smooth surfaces in space | Done for thin walls with one engine of our own, experimental. In four lattices, CalculiX agrees with it within 5.4% up to 25% compression. In nine of ten lattices, the same walls made of small bricks give a curve that is less than 10% away, up to 50% compression. | `tests/test_shell_engine.py`, [other-solvers.md](../docs/guides/other-solvers.md#a-lattice-in-space), [walls_of_bricks.py](../verification/walls_of_bricks.py) |
| Replica R2 (published curves of shells, DiffuMeta) | The calculations are finished since 1 January 2027, in a private repository of the organisation. The publication does not state the complete law of the plastic, so it was found from 40 of the published curves and then tested once with 100 others. The authors see the result first, and it appears here at least 30 days later. | [validation/](../validation) |
| Replica R3 (published curves of struts, GraphMetaMat) | **Waiting.** We could not find out under which licence the data may be used. | [validation/](../validation) |
| Tracks W, R, S and G, and an experimental Track F | Done, as experimental tracks | `src/metareferee/tracks` |
| Does a cell represent a block? (S9) | Part of it: 32 designs with blocks of 1, 2 and sometimes 4 cells | [rules_matter](../studies/rules_matter), [one_cell_or_block](../studies/one_cell_or_block) |
| Contact with laboratories | A letter is ready. Only the owner can send it. | |
| **Gate:** every new track matches a replica or a textbook case | Each track has tests against exact answers. The tests of Tracks S and G only cover special cases, because no textbook answer exists. | `tests/test_waves.py`, `tests/test_reuse.py`, `tests/test_size.py`, `tests/test_graded.py`, `tests/test_cracks.py` |

## Stage 6: comparing published methods, and version 1.0

| Requirement | State | Evidence |
| --- | --- | --- |
| Scores of at least eight published methods (S4) | Not started. It needs the approval of the owner, and the authors must be asked first. | [GOVERNANCE.md](../GOVERNANCE.md) |
| Does stiffness predict crushing performance? (S5) | Done, see Stage 4 | [stiffness_and_crushing](../studies/stiffness_and_crushing) |
| Do printing flaws change the winners? (S6) | Done for plane cells of MR-2D: 40 winners and 40 ordinary cells with eight flawed copies each. We see no sign that the winners are more fragile. The plan asks for more copies, and for the winners of each published method. | [fragile_winners](../studies/fragile_winners) |
| Does the referee match real tests? (S10) | Done with the published measurements that everybody may use: rubber sheets with holes, 30 lattices of printed plastic and two of printed steel. The calculations were stored before the measurements were opened. For printed plastic, the order is right in 86% of all pairs, but the stress is typically a fifth too high. A test with parts that are printed for this purpose is [prepared](../rounds/printed_1) and needs laboratories. | [holes_in_rubber](../studies/holes_in_rubber), [printed_lattices](../studies/printed_lattices) |
| Can AI assistants design well with a referee? (S11) | Not started. It would cost money for the use of the assistants. | |
| A service on the web | A quick crushing test runs inside the browser of the visitor, so it needs no server. A full test still needs an installation. | [website/](../website) |
| Access for AI assistants | Works on the user's own computer | [ask-with-an-assistant.md](../docs/guides/ask-with-an-assistant.md) |
| Security review | Our own review is done. An independent one is missing. | [SECURITY_REVIEW.md](SECURITY_REVIEW.md) |
| Files for Abaqus, LS-DYNA and CalculiX | Done. CalculiX and our own engine were compared in 14 cases. Their curves are 0.2% to 3.6% apart. | [other-solvers.md](../docs/guides/other-solvers.md) |
| Drafts of the papers | Three drafts: on the software, on the rules of crushing tests, and on the data set MR-2D. The paper on the benchmark is a plan, because its main results do not exist yet. | [papers/](../papers) |
| Freeze Tracks L, C, T, E and D | Not yet. Only Track L is close to it. | |
| **Gate:** the replies of the authors are published beside the results, and a stranger has repeated ten cards | **Open** | [INDEPENDENT_CHECK.md](INDEPENDENT_CHECK.md) |

## Stage 7: community

| Requirement | State | Evidence |
| --- | --- | --- |
| Solver round | Prepared: four parts, the task, a check of the answers and their evaluation. The owner decides when it opens and invites the participants. | [rounds/solvers_1](../rounds/solvers_1) |
| Blind challenge with printed parts | Prepared: four parts as files for the printer, the task for the laboratory, a seal which proves that no curve was changed, a program that turns the simple tests into the law of the plastic, and the evaluation. It needs a laboratory, and the owner decides when it opens. | [rounds/printed_1](../rounds/printed_1), `tests/test_rounds.py` |
| New hidden targets every year, and outside groups that lead tracks | Not started. This begins when other groups use the tool. | [GOVERNANCE.md](../GOVERNANCE.md) |
