# Baselines: simple methods that every new method should beat

A score means little on its own. So we tested a few simple tricks with the same rules that apply to everybody. If a trained program does worse than one of them, its training was not worth the effort.

## Track T: propose a cell with a wanted curve

The task: here is a wanted curve of stress against compression, propose a cell that behaves like this. The referee then crushes the proposed cell and compares both curves.

| Baseline | Idea | Program |
| --- | --- | --- |
| Lookup | Search the 3,853 training cells of [MR-2D](../datasets/mr_2d) for the curve that lies closest to the wanted one, and propose this cell again | [lookup.py](lookup.py) |
| Random search | Draw 8,000 new random cells, let the [fast guesser](../training/fast_guesser) look at all of them, and propose the best one | [search.py](search.py) |
| Evolution | Begin with good random cells and change their outline a little, again and again. A change stays if the fast guesser likes it. At the end, a rough crushing test checks the best candidates. | [search.py](search.py) |

TARGETTABLE

## Track P: predict the curve of a cell

The task: here is the picture of a cell, say what the crushing test will find.

| Baseline | Idea |
| --- | --- |
| Average of equal weight | The average curve of the 50 training cells that are about as heavy. This uses nothing but the weight. |
| Nearest neighbour | The curve of the most similar training cell |
| Boosted trees | Many small decision trees that look at 38 quick numbers of the cell, such as the thickness of its walls |
| Fast guesser, instant level | Five small networks that look at the picture and at the same 38 numbers |
| Fast guesser, rough level | A very rough crushing test, corrected by five small networks |

PREDICTIONTABLE

All of them learned only from the training part of MR-2D. None of them saw a cell that resembles a cell of the test. The program is [predict.py](predict.py).

## Repeat them

```bash
python baselines/lookup.py datasets/mr_2d/house-plastic-1.npz datasets/mr_2d/split.json mr-2d-dev out/lookup-1
python baselines/predict.py average datasets/mr_2d/house-plastic-1.npz datasets/mr_2d/split.json predict-2d-dev average.json
metareferee prediction score average.json
```

The two searches need some hours of computing, so they run on GitHub's computers: [search-baselines.yml](../.github/workflows/search-baselines.yml). The official tests of the proposed cells take about half an hour each: [score-submission.yml](../.github/workflows/score-submission.yml).
