# Submissions

Each folder here holds the designs that one method proposes for a set of target curves. The guide [Submit a method](../docs/guides/submit-a-method.md) explains the files.

## Two ways to submit

| Way | Who sees your designs and your result |
| --- | --- |
| **Pull request.** Add one folder with your method's name to this place. An automatic check looks at the files within minutes and says what is wrong. | Your designs are public from the first moment. Your result is not. |
| **Link.** Open an issue with a link to your folder, or write to the maintainers. | Your designs and your result stay private until you agree. |

In both cases, the maintainers test all designs again with the official recipe. Curves that you calculated yourself are not used. You see the result first and have 14 days to report a mistake. Then it is published, or you withdraw it. The number of withdrawn attempts stays visible.

## Rules

- Two submissions per method, set of targets and month.
- Files of the types `.json`, `.npz`, `.npy`, `.csv`, `.md` and `.txt`, at most 2 MB each. Nobody runs a program that comes with a submission.
- Name all simulations that your method needed, also those for training.
- The folder names use small letters, digits and hyphens, for example `my-method-10-tries`.

A person who has an interest in a method does not decide about its result. [GOVERNANCE.md](../GOVERNANCE.md) holds the full rules.
