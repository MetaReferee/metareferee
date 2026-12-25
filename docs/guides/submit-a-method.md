# Submit a method

You have a program that designs plane cells for a wanted stress-strain curve. This guide shows how the referee scores it, from a set of wanted curves to a number that can be compared with other methods.

You can do everything on your own computer. Nobody else sees your designs or your score unless you decide to share them.

## 1. Get the wanted curves

A set of targets is one JSON file. The sets that come with MetaReferee are listed in [this folder](../../src/metareferee/data/targets). Each file names the material, the test, and one stress for each strain and target. Its format is explained in [Files and formats](../formats.md#a-set-of-target-curves-metarefereetarget-set1).

Use the development set while you build your method. Use the test set only for the final score. If you adjust your method until the score on the test set is good, the score means nothing.

## 2. Let your method design

Your method may propose 1, 10 or 100 designs per target. The referee tests all of them, and the best one counts. A method that may try 100 times has an easier task, so there is a separate table for each number.

Your method may use any simulation of its own. It must not use the referee's results for these targets to choose among its designs.

## 3. Write one file about your method

Put your design files into a folder, together with a file named `submission.json`:

```json
{
  "schema": "metareferee/submission/1",
  "method": {
    "name": "My method",
    "summary": "A network that turns a wanted curve into a picture of a cell.",
    "code": "https://example.org/my-method"
  },
  "submitted_by": "Your name or group",
  "targets": "plane-dev-1",
  "tries": 1,
  "training": {"data": "MR-2D 0.1", "simulations": 5000, "hours": 2.5, "computer": "one graphics card"},
  "designs": {
    "cell-001": ["designs/cell-001.json"],
    "cell-002": ["designs/cell-002.json"]
  }
}
```

The design files can have any format that the referee reads. The simplest one is a table of pixels, saved with `numpy.save` as a file that ends with `.npy`. True means solid, the load runs along the second direction of the table, and the size of a pixel does not matter. The other formats are listed in [Files and formats](../formats.md).

## 4. Check, test and score

```bash
metareferee submission check my-method
metareferee submission test my-method
metareferee submission report my-method
```

The first command takes seconds. It finds broken files, cells that fall apart, and targets without a design. The second command crushes every design. This takes a few minutes per design on an ordinary computer. It can be stopped at any time and then continues where it ended, and several computers can share the work with `--part 1/4`, `--part 2/4` and so on. Add `--quick` for a first look with a coarse mesh. The third command prints the score:

- the **average capped error**: 0 is perfect, and 1 is as bad as no design at all. A target without a design counts as 1.
- the range in which this average would lie for other, equally good sets of targets
- the median error, and the share of targets with an error below 0.10
- the number of designs that were refused or gave no certain result

## 5. Share your score

Scores on the public table must be repeatable, so we test all designs again with the same recipe. You can send your folder in two ways: as a pull request that adds it to [submissions](../../submissions), or with a link in an [issue](https://github.com/MetaReferee/metareferee/issues). A pull request is checked automatically within minutes. You see our result first and have 14 days to report a mistake, before anything is published. The full rules are in [GOVERNANCE.md](../../GOVERNANCE.md).
