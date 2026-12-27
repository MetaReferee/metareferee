# How to make a release

A release is a state of the project with a name, for example "version 0.1.0". Zenodo, a public archive for research, then stores a copy and gives it a permanent identifier (a DOI). Papers can cite exactly this state for ever. **Nobody can take such a copy back.** So a person decides when a release is made, and an assistant never does it alone.

The connection between GitHub and Zenodo is switched on since 27 December 2026. From then on, every release on GitHub creates an entry at Zenodo by itself.

## What a person has to do once, before the first release

1. **Name the authors.** At the moment, [CITATION.cff](../CITATION.cff) says "The MetaReferee contributors". Zenodo copies the names from this file. For each person, it needs the family name, the given names and, if possible, the ORCID number and the institute. An AI model is not an author. The README says that one was used.
2. **Say yes to the release itself,** with its version number.

Zenodo reads the title, the names, the licence and the keywords from `CITATION.cff` ([its own explanation](https://help.zenodo.org/docs/github/describe-software/)). If this file has a mistake, the entry fails. A second file for Zenodo is not needed.

## What must be true for version 0.1.0

| Condition | State on 27 December 2026 |
| --- | --- |
| The names of the authors are known | Open, needs the owner |
| The better rules for lattices of struts are in force, and the data set MR-Truss is calculated again. A permanent copy should not hold curves with a [known error](ERRORS.md). | In work |
| The first comparison with printed lattices is finished, whatever its result is | In work |
| All tests pass on GitHub's computers, and the example in the README runs on a fresh computer | Checked with every upload |
| No file holds a result that other groups must see first | True, to be checked again |

## The steps

1. Write the version number without "dev" into `src/metareferee/__init__.py` and into `CITATION.cff`. A test compares both.
2. In [CHANGELOG.md](../CHANGELOG.md), turn "Not yet released" into the version and the date.
3. Look through [STATE.md](STATE.md), [CLAIMS.md](CLAIMS.md) and the README. Does every sentence still hold?
4. Upload, and wait until all checks have passed.
5. A person creates the release on GitHub, with the text of the changelog.
6. A few minutes later, Zenodo shows the entry. Write its identifier into `CITATION.cff`, the README and the pages of the data sets.
7. Raise the version number again, with "dev" behind it.

The data sets [MR-2D](../datasets/mr_2d) and [MR-Truss](../datasets/mr_truss) have versions of their own. They are part of the same archive. If a journal wants them as separate entries, a person uploads their folders to Zenodo by hand.
