# Security review

**Date:** 25 December 2026. **Reviewer:** the AI assistant that also wrote the code. This is a weak point, because an author easily overlooks his own mistakes. A person who did not write the code has to repeat this review before a public service opens.

The question was: what could a stranger do with a file, a pull request or a message to an AI assistant? For each way in, the table names the danger, the protection and the evidence.

## Files that the referee opens

| Way in | What could go wrong | Protection | Evidence |
| --- | --- | --- | --- |
| Python pickle files, and NumPy files with Python objects | They can run any program when they are opened. | They are never opened. | `tests/test_readers.py`, section "dangerous and broken files" |
| Compressed arrays (`.npz`, stored arrays in `.json`) | A tiny file can unpack to an enormous one and fill the memory. | The size is checked before anything is unpacked. The limit is 512 MB. | The same tests, and two runs with a million damaged files for each reader |
| Surface equations | Other programs often start such text as a program. | A small parser of our own knows only numbers, x, y, z, sin, cos and five signs. | `tests/test_equations.py` |
| Recipes, materials and printers (`.yaml`) | Linked parts can make a small file grow without end. Repeated entries can hide a value. | Only the safe reader is used. Links and repeated entries are refused, and the file may have 1 MB. | `tests/test_yaml_files.py`, written during this review |
| Names inside of files | A name could contain commands for a web page or for another solver. | Web pages write all foreign text as plain text. Exported solver files keep only letters, digits and a few signs of a name. | `tests/test_website.py`, `tests/test_exchange.py` |
| Cards | Somebody could change a result. | The name of a card is calculated from its content, and a card can be signed. | `tests/test_cards.py` |

## Submissions

| Way in | What could go wrong | Protection | Evidence |
| --- | --- | --- | --- |
| Design files of a submission | A path such as `../../private` could lead out of the folder. | Every path must stay inside the folder, also through links. | `tests/test_targets_and_energy.py` |
| Pull requests | The change could contain a program that the automatic check starts. | The check uses the program of the main branch and reads the new files only as data. It has no passwords and may not change anything. | `.github/workflows/submission-check.yml`, `tests/test_submission_check.py` |
| Links to a paper or to code | A link could start a script in the reader's browser. | Only addresses that begin with `https://` become links. | `tests/test_website.py` |

## AI assistants

The connection for assistants (`metareferee assistant`) runs on the user's own computer and talks only to the program that started it. It opens no network port.

| Way in | What could go wrong | Protection | Evidence |
| --- | --- | --- | --- |
| Names of printers, materials and target sets | A path instead of a name could make the referee read a private file, and an error message could show a part of it. | **Found in this review and closed:** only the names of built-in entries are accepted. | `tests/test_assistant.py` |
| Many expensive tests at once | They could keep the computer busy for days. | Every session has a budget of computing time. **Found in this review and closed:** tests that were already waiting could exceed it. | `tests/test_assistant.py` |
| Text inside of a design | It could contain orders for the assistant. | The referee never follows any text. But an assistant sees the names of designs, so users should not let it act on them. | Explained in the [guide](../docs/guides/ask-with-an-assistant.md) |

## The computer of the user

| Way in | What could go wrong | Protection | Evidence |
| --- | --- | --- | --- |
| Translated engine programs in the cache folder | On a computer with several users, somebody else could replace them. | **Found in this review and closed:** a folder that others can write into is not used. | `tests/test_fast_engine.py` |
| Other programs that are started | Unusual file names could change the command. | Programs are always started with a list of separate words and never through a command line. | `engines/native/compiler.py`, `exchange.py`, `assistant.py`, the plug-in for fedoo |
| Building blocks from other people | A new version could contain harmful code. | GitHub's actions are fixed to exact versions by their check sums. The Python packages for our own runs are fixed in `constraints.txt`. | `.github/workflows` |

## What this review does not cover

- **A public web service.** There is none. It needs sealed containers without network access, limits for time, memory and storage, and a stop for the costs. Another review has to come first.
- **The second engine.** The programs fedoo and simcoon come from other groups. We start them as a separate program, but we have not looked for weaknesses in their code.
- **Damaged files on purpose for the C code.** The engines written in C only get meshes that our own program made. A stranger cannot hand over a mesh directly.

Please report a weakness as described in [SECURITY.md](../SECURITY.md).
