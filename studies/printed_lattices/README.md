# Does the virtual crushing test agree with real tests of printed lattices?

**Question.** So far, this project has compared its virtual crushing test with other programs and with rubber sheets. Most people print their lattices from plastic or metal. How close does the virtual test come to a real one, if nobody adjusts any number afterwards? And does it put printed lattices into the right order?

**Answer.** It finds the right order much better than the right stress. For 22 lattices of printed plastic, the calculated curve is typically 22% away from the measured one, and the calculated lattices take in too much energy in all 22 cases, typically 1.2 times as much as the real ones. But of two lattices with a similar weight, the calculation picks the better one in 86% of all pairs. Both numbers are close to what we expected when we wrote the [plan](PLAN.md). For two lattices of printed steel, the distance is 26% and 29%, which is worse than we expected.

![Small charts of all 32 lattices. Each one shows the calculated stress and the measured stress against the strain. In most charts, both curves have the same shape, and the calculated one lies higher.](curves.png)

*Every calculated curve (blue) and every measured one (grey). The eight charts with grey titles belong to lattices with very narrow necks, which do not count in the main results. Measured data: L. Doyle, H. Terrones and C. González ([plastic](https://zenodo.org/records/14725395)) and P. Koudelka and others ([steel](https://zenodo.org/records/21704689)), both under the licence CC BY 4.0. We moved the measured curves sideways, as the plan says.*

## What we did

Two other groups have published the measured curves of their printed lattices. Everybody who names the authors may use them. We drew the same lattices from their descriptions and crushed the complete samples on the computer. All calculated curves were stored in this repository on 1 January 2027, **before we opened the first measured curve**. The plan is older than all of this, and no number was changed afterwards.

To **crush** a lattice means to press it together between two plates. The **strain** is the share of its height that is gone. The **stress** is the force divided by the area of the sample. The **distance** of two curves is the typical difference between them, divided by the typical height of the measured curve ([formula](../../docs/design.md#distance-between-two-curves)).

## The main results

| | What the plan expected | What we found |
| --- | --- | --- |
| Typical distance, 22 plastic lattices | about 20% | **21.7%** (smallest 12%, largest 115%) |
| Plastic lattices less than 10% away | | 0 of 22 |
| Plastic lattices less than 20% away | | 10 of 22 |
| Pairs of plastic lattices with a similar weight in the right order | about 85% | **86%** of 42 pairs |
| Is the calculated energy too high or too low? | More often too high | Too high in all 22, typically 1.20 times the measured one |
| The two steel lattices | less than 15% | **26% and 29%**, and the energy is 1.13 times the measured one in both |

- **Chance in the laboratory is not the reason.** The three plastic samples of the same lattice are typically only 2.0% apart.
- **The order.** In three of the six wrong pairs, the two measured energies differ by less than 5%.
- **Steel.** The authors give a spread of 16% and 13% for their own samples, so a part of our distance may be chance here. They do not say if their strain counts the two thin end plates. If it does not, the distances are 23% and 29%.
- **Behind 20% strain,** the difference is larger. Between 20% and 30% strain, the calculated stress of the plastic lattices is typically 1.26 times the measured one.

## The official test

A card of the referee does not show a small sample between two plates. It shows a lattice that repeats without end. We compared this curve with the measured ones as well. The typical distance is 21.1%, two lattices are less than 10% away, nine are less than 20% away, and the largest distance is 88%. Of the pairs, 88% are in the right order, and the energy is typically 1.20 times the measured one. So for these samples with 5 × 5 × 5 cells, it hardly matters which of the two tests is calculated.

## Lattices with very narrow necks

In eight lattices, the force must pass through necks that are thinner than two printed lines. The plan leaves them out of the main results, because the true strength of such a neck is mostly chance. Their distances lie between 18% and 429%. In six of them, the real lattice was weaker than the calculated one, and in two it was stronger. **For such a lattice, the calculated curve is of no use.** Our [check for printers](../../docs/design.md#can-it-be-printed) finds them. If a wall needs at least two printed lines, it complains about all eight of these lattices, and about two of the other 22 ([`results/printer_check.csv`](results/printer_check.csv)).

## Looks that the plan does not have

We added them, and the check of our bricks in the next part, after we had seen the measured curves. So they explain something, but they prove nothing.

![Chart with the calculated energy against the measured one for 30 plastic lattices. The 22 lattices of the main results form a narrow band a little above the line on which both are equal.](energy.png)

*Energy up to 30% strain. Each dot is one plastic lattice. Measured data: L. Doyle, H. Terrones and C. González, CC BY 4.0.*

**One common step explains most of the distance.** If all calculated stresses are multiplied by 0.85, the typical distance falls from 21.7% to 6.6%, and 14 of the 22 lattices are less than 10% away. We chose the number 0.85 with the help of the measured curves, so this is not a better test. But it shows that the calculation gets the shape of most curves right, and that it is the strength of the solid that is too high.

**The step is larger for light lattices.** With less than 35% solid, the calculated energy is typically 1.36 times the measured one. Between 35% and 50%, it is 1.19 times, and above 50%, it is 1.14 times.

## Why is the calculated stress too high?

**The size of our bricks is not the main reason.** Large bricks make a lattice a little too strong. So we crushed one endless cell of eight of these lattices again, with 1.5 and with 2 times as many bricks along the cell ([finer.py](finer.py)). Twice as many bricks change the energy by less than 3%, and by 7% in the lightest of them. If the trend goes on to ever smaller bricks, our bricks add about 3% to the energy in the middle, and 9% at most ([`results/finer_bricks.csv`](results/finer_bricks.csv)). This is a small part of the 20%.

These other reasons are possible, and none of them has been tested:

- **The law of the solid.** The authors name the stiffness and the yield stress of their plastic, but not what follows. We assumed that it keeps flowing at the same stress. Real PLA gets a little weaker first. In the heaviest lattices, the calculated energy is still 1.14 times the measured one, although small gaps should matter least there. This points to the solid.
- **Small gaps between the printed lines.** A thin wall consists of few lines, so gaps weaken it more. This would fit to the larger step in light lattices.
- **Cracks.** Our programs do not know them. In two lattices, Primitive (+) with 29% and Neovius (+) with 38% solid, the measured stress fell by more than half during the test, as if the samples had broken. The first of them has the largest distance of the main results.

## What this means for you

- **Use the referee to compare lattices.** For a similar weight, it mostly picks the better one, also for printed plastic.
- **Do not read the stress of a card as a promise** for a printed part. Expect that a part of printed plastic carries about a sixth less, and a light lattice about a quarter less.
- **If you need the true stress,** measure the solid from your own printer first, and test at least one of your lattices. The guide for [measured curves](../../docs/guides/measured-curve.md) helps with the table of your machine.

## Limits

- One plastic, one steel, and one printer for each of them.
- Eight of the 30 plastic calculations ended shortly before the planned 35% strain: in seven, a brick had been crushed too far, and one became unstable. Only PJxs (+) with 48% solid ended before 30%, at 27.6%, and it is compared up to there.
- The testing machine gives way a little itself, so the stiffness at the start is not compared.
- The shapes come from the equations and the share of solid that the authors name. We did not measure the real samples.

## Repeat it

```bash
python studies/printed_lattices/run.py --help      # the calculations, many hours
python tools/fetch_open_data.py --help             # fetch the measured files from Zenodo
python studies/printed_lattices/convert.py --help  # one table for each plastic lattice
python studies/printed_lattices/evaluate.py studies/printed_lattices/results/calculated.csv MEASURED studies/printed_lattices/results
python studies/printed_lattices/steel.py studies/printed_lattices/results/calculated.csv STEEL studies/printed_lattices/results
python studies/printed_lattices/extra.py studies/printed_lattices/results/calculated.csv MEASURED studies/printed_lattices/results
python studies/printed_lattices/finer.py run LINES    # one hour
```

`results/calculated.csv` holds all calculated curves. `sample_against_test.csv`, `endless_against_test.csv` and `steel_against_test.csv` hold one line for each comparison. The measured files belong to their authors and are not copied into this repository.
