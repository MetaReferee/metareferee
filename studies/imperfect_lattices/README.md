# Do printing flaws change which lattice is the stiffest?

**Question.** Papers often rank lattices by the stiffness of a perfect computer model. Real prints have uneven struts, displaced joints and missing struts. Which part of such a ranking survives?

**Answer.** Large leads survive, small ones often do not. If one perfect lattice is less than 5% stiffer than another one, flaws turn the order round in about one of five cases. With a lead of more than 10%, this happened once in 6,014 comparisons. Even two textbook lattices change places: the simple cubic lattice is ahead of the body-centred one when both are perfect, and behind when both are printed badly with 5% or 10% solid material.

![Left: the share of pairs that change their order falls from 29% for leads below 2% to almost zero for leads above 10%. With twice the flaws, it falls more slowly. Right: the simple cubic lattice is ahead of the body-centred one when both are perfect. With flaws, it is behind at 5% and 10% solid material, and level at 20%.](order_changes.png)

*Left: random lattices. The bars show the range that contains the true share with a probability of 95%. Right: two textbook lattices with 1,000 flawed copies each.*

## What was calculated

Each lattice was copied 100 times. In each copy, chance changed three things:

| Flaw | Size | Where the number comes from |
| --- | --- | --- |
| Uneven strut thickness | Spread of 19% | Measured by other researchers on laser-cut plastic sheets ([source](https://arxiv.org/abs/1904.10362)) |
| Joints out of place | Spread of 2% of the strut length | Our assumption |
| Missing struts | Each strut is missing with a chance of 1% | Our assumption |

A flawed lattice then counts with the stiffness that nine in ten of its copies reach or exceed. An engineer who has to rely on a part would ask for such a number, and not for the average.

The sample holds ten textbook lattices at three densities, and 120 random lattices with 5% solid material. The [plan](PLAN.md) was written before the calculation.

## Result 1: when does an order change?

| Lead of the better perfect lattice | Pairs that change their order | With half of the flaws | With twice the flaws |
| --- | --- | --- | --- |
| Under 2% | 29% of 239 | 10% of 49 | 29% of 49 |
| 2% to 5% | 17% of 333 | 1% of 91 | 33% of 91 |
| 5% to 10% | 2.3% of 554 | 0% of 140 | 18% of 140 |
| 10% to 20% | 0.1% of 935 | 0% of 224 | 5% of 224 |
| Over 20% | 0% of 5,079 | 0% of 1,266 | 0.1% of 1,266 |

**A simple rule follows:** do not call one lattice stiffer than another one if the difference is below 5%. A difference of 10% is safe for flaws of this size. If your printer makes flaws twice as large, ask for 20%.

## Result 2: two textbook lattices change places

| Solid share | Lead of the simple cubic lattice when both are perfect | Lead when both have flaws | 95% range |
| --- | --- | --- | --- |
| 5% | +1.5% | −2.7% | −3.5% to −1.8% |
| 10% | +2.5% | −1.5% | −2.2% to −0.5% |
| 20% | +3.8% | −0.5% | −1.2% to +0.3%, so undecided |

A likely reason is the number of struts at each joint. It is six in the simple cubic lattice and eight in the body-centred one, so the latter has more neighbours that can take over the load of a weak strut.

## Result 3: how much stiffness is left?

The number is the stiffness that nine in ten copies reach, divided by the stiffness of the perfect lattice, at a density of 10%. The last three columns show each flaw alone.

| Lattice | All flaws | Uneven thickness | Displaced joints | Missing struts |
| --- | --- | --- | --- | --- |
| Octet | 0.93 | 0.95 | 1.00 | 0.97 |
| Body-centred with edges | 0.91 | 0.94 | 1.00 | 0.96 |
| Body-centred | 0.88 | 0.92 | 0.99 | 0.95 |
| Simple cubic | 0.84 | 0.90 | 0.98 | 0.93 |
| Kelvin | 0.83 | 0.87 | 1.00 | 0.95 |
| Diamond | 0.80 | 0.85 | 1.00 | 0.94 |
| Triangle (plane) | 0.89 | 0.95 | 1.00 | 0.94 |
| Square (plane) | 0.74 | 0.93 | 0.84 | 0.83 |
| Honeycomb (plane) | 0.70 | 0.82 | 1.00 | 0.86 |
| Re-entrant (plane) | 0.49, uncertain | 0.79 | 0.97 | 0.66, uncertain |

Uneven thickness does the most damage in the lattices in space. The square grid is a special case. It is stiff only because its walls run in perfectly straight lines, so displaced joints hurt it, and thin walls suffer more than thick ones (0.56 at a density of 5%, 0.85 at 20%). For the re-entrant cell, 100 copies are too few: the track itself calls this result "unresolved".

## Is this new?

The sensitivity of single lattices is well known. [R. N. Glaesener and colleagues](https://doi.org/10.1016/j.actamat.2023.118918) studied eleven of them with larger flaws in 2023. Their results fit to ours: square and cubic lattices react strongly to displaced joints, triangle and octet lattices hardly at all, and lattices with few struts per joint lose the most when struts are missing. We did not find an answer there, or elsewhere, to the question of how large a lead must be to survive. A search cannot prove that there is none, so please open an issue if you know of one.

## Limits

- **The size of the flaws does not belong to a certain printer.** The table shows how much the answer depends on it.
- The planned measure, called "safe lead", turned out to be of little use. It asked above which lead fewer than 5% of all remaining pairs change their order. Most random lattices differ by far more than 5%, so only 2% of all pairs change their order, and the measure gives 0%. The table by classes says more.
- **The recipe was corrected in between.** The first calculation removed a fixed, rounded number of struts, which was unfair to small blocks. It gave nearly the same first table, but a clearer change of order in the second one (−1.3% instead of −0.5% at 20% solid material). Both results are stored.
- The calculation treats struts as beams. It ignores the extra material in the joints, which matters for thick struts.
- The stiffness is an average over all directions. A single direction can be more sensitive.
- One block holds 3 × 3 × 3 cells. A larger part averages out more flaws, and a smaller one fewer.
- A round strut with an uneven thickness holds 3.6% more material on average. This is the same for all lattices in space, and it was not corrected.
- Everything here is a calculation. No printed lattice was tested.

## Repeat it

```bash
python studies/imperfect_lattices/run.py calculate out     # about 45 minutes on one processor core
python studies/imperfect_lattices/run.py report out        # tables 1 and 3
python studies/imperfect_lattices/run.py two out           # table 2, about 2 minutes
```

The numbers above come from a [run on GitHub](https://github.com/MetaReferee/metareferee/actions/runs/51673129079). `results/` holds all of them: `retention.csv` for each lattice, `pairs.csv` for table 1, `two_lattices.csv` for table 2, and the raw output in the files that begin with `part`. The first calculation is in `results/recipe_0.1`.
