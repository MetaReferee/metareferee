# Submissions

Each folder here holds the answers of one method to one set of questions. There are two kinds:

| Kind | The folder holds | Guide |
| --- | --- | --- |
| **Track T:** design a cell for a wanted curve | `submission.json` and the designs | [Submit a method](../docs/guides/submit-a-method.md) |
| **Track P:** predict the curve of a cell | `predictions.json` | [Predict a curve](../docs/guides/predict-a-curve.md) |

The first folders are our own [simple methods](../baselines/README.md), which every new method should beat.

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
