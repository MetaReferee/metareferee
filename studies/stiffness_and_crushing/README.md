# Is a stiff cell also good at taking in energy?

**Question.** The stiffness of a cell can be calculated in a second. A crushing test takes minutes to hours. So it is tempting to search for the stiffest cell and to hope that it also takes in the most energy when it is crushed. How often is this hope right?

**Answer.** Only in part. Take two plane cells of about the same weight: in 72% of all pairs, the stiffer one also takes in more energy. A coin would be right in 50%. But whoever picks the stiffest tenth of all cells finds only 35% of the tenth that really takes in the most energy. Blind luck finds 10%. So stiffness helps to sort out bad cells, but it does not find the best ones.

A very rough crushing test, which takes about ten seconds, is a far better guide: it puts 94% of the pairs into the right order and finds 83% of the best tenth.

[Lattices of struts in space](#lattices-of-struts-in-space) show the same even more clearly. The stiffer lattice wins in 78% of all pairs, but the stiffest tenth holds only 14% of the best tenth. This is hardly better than blind luck.

![Left: 247 cells of about the same weight. The energy grows with the stiffness, but the points scatter widely, and many of the best cells are not among the stiffest. Right: how well six quick guesses find the right order and the best tenth. The very rough crushing test is far ahead of all others.](guesses.png)

*Left: one group of cells with about the same weight. Right: averages over all 20 groups, with ranges of 95%.*

## Result

| Quick guess | Pairs in the right order | Best tenth that is found |
| --- | --- | --- |
| Weight alone | 53% | 16% |
| **Stiffness** | **72%** | **35%** |
| Stress at which the walls begin to buckle | 72% | 34% |
| Stress at which a tenth of the solid begins to yield | 73% | 35% |
| The smaller one of both stresses | 75% | 38% |
| Very rough crushing test | 94% | 83% |

*4,946 cells in 20 groups of about the same weight. The ranges of 95% reach about one percentage point to both sides for the pairs, and about four points for the best tenth.*

**The answer depends on the kind of cell.** The random spots of the family `noise` stand out: there, stiffness is hardly better than a coin (60%), but the buckling stress is a good guide (82%). In the other four families, stiffness gets 75% to 84% of the pairs right.

| Family | Stiffness | Buckling stress | Yield stress | Very rough crushing test |
| --- | --- | --- | --- | --- |
| Honeycomb | 84% | 80% | 83% | 95% |
| Noise | 60% | 82% | 65% | 96% |
| Re-entrant honeycomb | 80% | 78% | 79% | 92% |
| Symmetric | 75% | 71% | 73% | 97% |
| Voronoi | 82% | 74% | 84% | 93% |

*Pairs in the right order, in five groups of about the same weight for each family.*

## Why is stiffness not enough?

Stiffness tells how a cell reacts to the first tiny push. Crushing is something else: walls bend, buckle, yield and pile up. A straight upright wall makes a cell very stiff, but it can buckle early, and then the cell gives way. A cell without any straight wall is softer, but it can bear a steady load for a long way.

## Were our expectations right?

Yes. In the [plan](PLAN.md), we expected that stiffness gets about three quarters of the pairs right, that it finds less than half of the best tenth, and that the smaller one of buckling and yield stress does better.

## What follows

- **A ranking by stiffness is no ranking by energy.** The referee keeps separate tracks for both, and so should every comparison.
- **For a first search, a rough crushing test is worth its ten seconds.** This is why the second level of our [fast guesser](../../training/fast_guesser) starts with one.

## An extra: cells of any weight

If cells of different weight are compared, the weight alone gets 84% of the pairs right, and stiffness 79%. So a comparison without equal weight mostly tells which cell is heavier.

## Lattices of struts in space

*The curves of this part come from version 0.1 of the data set MR-Truss, which has a [known error](../../project/ERRORS.md): the energy of some lattices was up to 20% too high. We will repeat this part with the next version.*

We asked the same question for the 4,766 lattices of the data set [MR-Truss](../../datasets/mr_truss).

| Quick guess | Pairs in the right order | Best tenth that is found |
| --- | --- | --- |
| Weight alone | 53% | 13% |
| **Stiffness** | **78%** | **14%** |
| Stress at which the lattice begins to buckle | 71% | 28% |

*20 groups of about the same weight, which means the true share of solid. The ranges of 95% reach about one percentage point to both sides for the pairs, and three to five points for the best tenth.*

**The stiffest lattices are good, but seldom the best.** Of the stiffest tenth, 93% lie in the better half. Their typical energy is 1.4 times as high as that of a typical lattice of the same weight. The best tenth reaches 1.8 times. The curves show why. Both groups typically bear the same highest stress. But the struts of the stiffest lattices begin to buckle earlier, typically at 1.6% compression instead of 2.5%, and behind the peak, their stress falls to 45% of its highest value. The best lattices keep 55%.

| Family | Stiffness: pairs, best tenth | Buckling stress: pairs, best tenth |
| --- | --- | --- |
| Three equal edges (`cubic`) | 76%, 17% | 81%, 38% |
| Three different edges (`mirrored`) | 78%, 40% | 64%, 36% |

We had expected the same answer as for the plane cells. For the pairs, this was right. For the best tenth, stiffness did worse than we expected.

These curves come from a quick test that treats struts as beams. It is less certain than the test for plane cells ([how much](../../datasets/mr_truss/README.md#the-test)).

## Limits

- The curves come from the coarse test of the data set, for one hard plastic. For rubber, which springs back, stiffness may tell more.
- The cells are random. Among cells that were already optimised, the differences are smaller, and the order may be harder to guess.
- The rough test and the test of the data set come from the same program, so they share its possible mistakes.

## Repeat it

```bash
python studies/stiffness_and_crushing/run.py datasets/mr_2d studies/stiffness_and_crushing/results
python studies/stiffness_and_crushing/run.py datasets/mr_truss studies/stiffness_and_crushing/results --struts
```

This takes about a minute. `results/pairs.csv` and `results/pairs_in_space.csv` hold all numbers with their ranges.
