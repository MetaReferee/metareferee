# The guesser for lattices of struts in space

How will the crushing curve of this lattice look? A complete quick test of a strut lattice takes one or two minutes. This guesser needs about half a second. It helps to sort many lattices before the best ones are tested.

**The guesser will be taught again.** It learned from version 0.1 of the data set MR-Truss, and we found an error in these curves on 27 December 2026. For one in ten lattices, the curve changes by more than 12%. See the [notice of the data set](../../datasets/mr_truss/README.md).

**A guess never gives a score.** It only tells which lattices are worth a test. And its examples come from a quick test that treats struts as beams and is itself uncertain ([how much](../../datasets/mr_truss/README.md#the-test)).

```bash
metareferee guess my-lattice.json     # a cubic cell with struts, 3% to 12% solid
```

## How it works

A short calculation finds 30 numbers of the lattice, for example how steep its struts are, how stiff it is, how strongly its struts are loaded, and at which stress it buckles ([struts.py](../../src/metareferee/guess/struts.py)). The guess is then a mixture of the curves of 3,616 known lattices from the data set [MR-Truss](../../datasets/mr_truss). The more similar a known lattice is in these numbers, the more it counts. The usual name of this method is kernel ridge regression.

Five such guessers each leave out a fifth of the known patterns. How far they are apart shows how uncertain a guess is.

We first tried small neural networks, like those of the [fast guesser](../fast_guesser) for plane cells. With so few examples, the simple mixture was better, and it learns in a minute.

## How good is it?

583 lattices were kept back for this test. None of them has the same pattern of links as a lattice that the guesser knows.

| | Guesser | Curve of the most similar known lattice | Average curve for this weight |
| --- | --- | --- | --- |
| Typical error of the curve (median) | **15%** | 26% | 45% |
| Nine in ten lattices stay below | 37% | 57% | 65% |
| Typical error, family `cubic` | 12% | 20% | 33% |
| Typical error, family `mirrored` | 22% | 32% | 51% |

- **Order:** of two lattices whose weights differ by less than 10%, the guesser finds the one that takes in more energy in 91% of all pairs. Stiffness alone finds it in [78%](../../studies/stiffness_and_crushing/README.md#lattices-of-struts-in-space).
- **Best tenth:** of the tenth with the most energy for its weight, the guesser finds 53%.
- **Range:** 89% of the complete curves lie inside of the stated range. We promise 90%.

## Experiments

| What was changed | Typical error | Curves inside the range | What it shows |
| --- | --- | --- | --- |
| Nothing | 15% | 89% | |
| Half of the examples | 18% | 90% | More examples would still help. |
| A quarter of the examples | 21% | 80% | |
| The answers were mixed up at random | 63% | 87% | The test is honest. A guesser that learns nonsense must fail. |
| It never saw the family `cubic` | 16% for this family | 100% | It can deal with new lattices of this kind. |
| It never saw the family `mirrored` | 37% for this family | 85% | **Do not trust it for lattices that are very different from its examples.** |

## What it cannot do

- It only knows cubic cells with struts of one thickness, three mirror planes and 3% to 12% solid, made of one hard plastic. It says so in a note if the weight does not fit. It does not notice other differences.
- It was not compared with real tests.
- It is an experiment, like the quick test from which it has learned.

## Make it again

```bash
pip install jax optax
python training/strut_guesser/train.py datasets/mr_truss src/metareferee/data/guess/house-plastic-1-struts.npz
```

This takes about a minute. The options `--share`, `--shuffle` and `--without` repeat the experiments.
