# Stage gates

Each stage ends at a gate. A gate is passed only when a person has approved it. "Met" means that the evidence exists.

## Stage 0: foundations

| Requirement | State | Evidence |
| --- | --- | --- |
| Repository, records and automatic checks exist | Met | This repository, `.github/workflows/checks.yml` |
| Every dataset has a licence entry | Met | `docs/datasets.md` |
| The search for similar projects was repeated | Met | `docs/related_work.md`, 24 December 2026 |
| Name approved by a person | Met | The owner created the organisation MetaReferee |
| Licence approved by a person | **Open** | Question 1 in `QUESTIONS.md` |
| Budget approved by a person | Not needed yet | Nothing has been spent |

## Stage 1: reference cases and the stiffness track

| Requirement | State | Evidence |
| --- | --- | --- |
| Every linear reference case passes | In progress | `tests/test_stiffness_engines.py` |
| At least 90% of planted errors are caught | Not run | |
| No hostile file crashes a reader | In progress | `tests/test_readers.py` |

## Stage 2: go or stop

| Requirement | State | Evidence |
| --- | --- | --- |
| Median curve error at most 0.08 for 50 published curves, and below 0.15 for four in five | Not run | Needs the published dataset (9.9 GB) |
| At least one finding beyond the original papers | Not run | |
| At least three outside groups would use the tool | **Open** | Only people can do this |
