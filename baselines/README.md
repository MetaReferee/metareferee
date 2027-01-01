# Baselines: simple methods that every new method should beat

A score means little on its own. So we tested a few simple tricks with the same rules that apply to everybody. If a trained program does worse than one of them, its training was not worth the effort.

## Track T: propose a cell with a wanted curve

The task: here is a wanted curve of stress against compression, propose a cell that behaves like this. The referee then crushes the proposed cell and compares both curves.

| Baseline | Idea | Program |
| --- | --- | --- |
| Textbook | Take the triangle, re-entrant, honeycomb or square lattice whose curve comes closest, pressed along the better direction and with the best weight. This is what a person with a catalogue would do. | [textbook.py](textbook.py) |
| Lookup | Search the 3,852 training cells of [MR-2D](../datasets/mr_2d) for the curve that lies closest to the wanted one, and propose this cell again | [lookup.py](lookup.py) |
| Random search | Draw 8,000 new random cells, let the [fast guesser](../training/fast_guesser) look at all of them, and propose the best one | [search.py](search.py) |
| Evolution | Begin with good random cells and change their outline a little, again and again. A change stays if the fast guesser likes it. At the end, a rough crushing test checks the best candidates. | [search.py](search.py) |
| Diffusion model | A trained network draws 64 new cells for each wanted curve. The fast guesser and a rough crushing test pick the best ones. Several published programs work in this way. | [generator.py](generator.py) |

![Two wanted curves, and four cells that the network drew for each of them. For the level stress, the guessed curves lie close to the wish. For the curve with two steps, they lie further away.](drawn_cells.png)

*What the trained network draws. The dashed line is the wanted curve, and the blue lines are the guesses for four drawn cells. These errors are only guesses. The table below shows what the official tests found.*

<!-- designs -->
The set `mr-2d-dev` with 100 targets:

| Baseline | Tries for each target | Average error (95% range) | Median error | Errors below 0.1 |
| --- | --- | --- | --- | --- |
| Lookup | 1 | **0.089** (0.080 to 0.099) | 0.077 | 61% |
| Diffusion model | 1 | **0.104** (0.087 to 0.128) | 0.078 | 66% |
| Evolution | 1 | **0.110** (0.097 to 0.126) | 0.094 | 57% |
| Textbook | 1 | **0.190** (0.165 to 0.216) | 0.141 | 32% |
<!-- end -->

**What the first table says.** Looking up a known cell is hard to beat. Our trained network comes close to more wishes than any other method, but when it misses, it misses by far. So its average is no better. The evolution can only be as good as the fast guesser that guides it. The random search is still being tested. All of these methods used the data set MR-2D, and none of them is a published one.

## Track P: predict the curve of a cell

The task: here is the picture of a cell, say what the crushing test will find.

| Baseline | Idea |
| --- | --- |
| Average of equal weight | The average curve of the 50 training cells that are about as heavy. This uses nothing but the weight. |
| Nearest neighbour | The curve of the most similar training cell |
| Weighted mixture | The curves of all training cells are mixed. Cells whose 38 quick numbers are similar count more. The [notebook for beginners](../examples/first_steps_mr_2d.ipynb) builds the same program step by step. |
| Boosted trees | Many small decision trees that look at 38 quick numbers of the cell, such as the thickness of its walls |
| Fast guesser, instant level | Five small networks that look at the picture and at the same 38 numbers |
| Fast guesser, rough level | A very rough crushing test, corrected by five small networks |

An error of 0 is perfect, and 1 is as bad as predicting no stress at all. "Best tenth found" says how many of the most energy-absorbing cells the method would have picked as well.

<!-- predictions -->
The set `predict-2d-dev` with 80 cells:

| Baseline | Average error (95% range) | Median error | Best tenth found | Curves inside the stated range | Time per cell |
| --- | --- | --- | --- | --- | --- |
| Fast guesser, rough level | **0.091** (0.075 to 0.108) | 0.067 | 100% | 91% (promised: 90%) | 8.1 s |
| Fast guesser, instant level | **0.117** (0.101 to 0.136) | 0.097 | 88% | 91% (promised: 90%) | 0.56 s |
| Boosted trees | **0.147** (0.123 to 0.175) | 0.118 | 88% | none | 0.68 s |
| Weighted mixture | **0.151** (0.124 to 0.183) | 0.119 | 75% | none | 0.56 s |
| Nearest neighbour | **0.268** (0.219 to 0.320) | 0.186 | 62% | none | less than 0.1 s |
| Average of equal weight | **0.404** (0.352 to 0.459) | 0.356 | 25% | none | less than 0.1 s |

The set `predict-2d-test` with 160 cells:

| Baseline | Average error (95% range) | Median error | Best tenth found | Curves inside the stated range | Time per cell |
| --- | --- | --- | --- | --- | --- |
| Fast guesser, rough level | **0.077** (0.067 to 0.088) | 0.060 | 88% | 96% (promised: 90%) | 8.1 s |
| Fast guesser, instant level | **0.104** (0.093 to 0.115) | 0.079 | 94% | 94% (promised: 90%) | 0.56 s |
| Weighted mixture | **0.135** (0.119 to 0.151) | 0.102 | 88% | none | 0.56 s |
| Boosted trees | **0.152** (0.133 to 0.173) | 0.118 | 94% | none | 0.59 s |
| Nearest neighbour | **0.244** (0.211 to 0.280) | 0.173 | 81% | none | less than 0.1 s |
| Average of equal weight | **0.412** (0.377 to 0.450) | 0.349 | 50% | none | less than 0.1 s |
<!-- end -->

All of them learned only from the training part of MR-2D. None of them saw a cell that resembles a cell of the test. The ranges of the fast guesser were adjusted with the first set, so only the second table shows whether they are right. The program is [predict.py](predict.py).

## Repeat them

```bash
python baselines/lookup.py datasets/mr_2d/house-plastic-1.npz datasets/mr_2d/split.json mr-2d-dev out/lookup-1
python baselines/predict.py average datasets/mr_2d/house-plastic-1.npz datasets/mr_2d/split.json predict-2d-dev average.json
metareferee prediction score average.json
python baselines/tables.py  # writes the tables above from the reports in results/
```

The two searches need some hours of computing, so they run on GitHub's computers: [search-baselines.yml](../.github/workflows/search-baselines.yml). The official tests of the proposed cells take about 40 minutes each: [score-submission.yml](../.github/workflows/score-submission.yml). The proposed cells and the predicted curves lie in [submissions](../submissions), and the reports in [results](../results).
