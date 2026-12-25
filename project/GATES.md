# Stage gates

Each stage of the plan ends at a gate. A gate is passed only when a person has approved it. "Met" means that the evidence exists.

**An open point about the order.** The plan asks for a person's approval between the stages. The owner asked for the tool to be built without a pause, so the work on Stage 1 and Stage 2 began before the earlier gates were approved. No later stage has been started. The owner can still reject any result below.

## Stage 0: foundations

| Requirement | State | Evidence |
| --- | --- | --- |
| Repository, records and automatic checks exist | Met | This repository, `.github/workflows/checks.yml` |
| Every dataset has a licence entry | Met | `docs/datasets.md` |
| The search for similar projects was repeated | Met | `docs/related_work.md`, 24 December 2026 |
| Letters to other groups are drafted | Met | Seven letters are ready for the owner to read, change and send. Nobody has been contacted. |
| Name approved by a person | Met | The owner created the organisation MetaReferee |
| Licence approved by a person | **Open** | Question 1 in `QUESTIONS.md` |
| Budget approved by a person | Not needed yet | Nothing has been spent |

## Stage 1: reference cases and the stiffness track

| Requirement | State | Evidence |
| --- | --- | --- |
| Every linear reference case passes | Met | [verification/README.md](../verification/README.md) lists every case with its test. The quick ones run with each change, the larger ones in the [long checks](RUNS/README.md). |
| At least 90% of planted errors are noticed | Met | In the latest random sample of 268 errors, the tests noticed 93.7% of the ones in calculations and 94.1% of all. The sample before gave 91.9% and 90.0%, and the first two gave 75.7% and 78.2% in calculations. Tests were added after each one. Two parts were then checked on their own. In the buckling calculation, the tests first noticed 37 of 42 errors. In the lines of the [last correction](ERRORS.md) of the own engine, all 98 possible errors were planted, and the tests first noticed 95. With new tests, they notice all of them. Changes without any effect do not count, see `tools/harmless_changes.json`. |
| No hostile file crashes a reader | Met | Two runs with a million damaged files for each of eight readers |

## Stage 2: go or stop

| Requirement | State | Evidence |
| --- | --- | --- |
| Median curve error at most 0.08 for 50 published curves, and below 0.15 for four in five | **Not run** | Everything is prepared in [validation/](../validation). The owner has to decide about the download of 9.9 GB, see question 4 in `QUESTIONS.md`. |
| At least one finding beyond the original papers | Evidence exists | [studies/imperfect_lattices](../studies/imperfect_lattices): small leads in a ranking do not survive printing flaws. [studies/rules_matter](../studies/rules_matter): a single repeating cell can take in several times as much energy as a block of cells. |
| At least three outside groups would use the tool | **Open** | Only people can do this. The letters are ready. |

The work of Stage 2 itself:

| Task | State |
| --- | --- |
| Plug-in for the second engine fedoo | Done |
| Own crushing engine on an ordinary processor | Done, also for graphics cards in principle, but never tried on one |
| Replica R1 (VideoMetamaterials) | Recipe and programs ready, not run with the published data |
| Replica R4 (stretched rubber sheets) | Not started. The engine cannot stretch and shear a cell at the same time yet. |
| Ten designs with small flaws, a finer mesh and other rules | Done, with 12 to 20 designs each: [imperfect_crushing](../studies/imperfect_crushing), [plane_calibration](../studies/plane_calibration), [speed_and_contact](../studies/speed_and_contact) and [rules_matter](../studies/rules_matter) |
| A first comparison with a measured test (not asked for by the plan) | [holes_in_rubber](../studies/holes_in_rubber): rubber sheets with holes |

**The decision to go on, to change course or to stop belongs to the owner.** Stages 3 to 7 (more materials and lattices in space, the leaderboard, datasets and training, the web service) have not been started.
