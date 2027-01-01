# How far is the quick test for lattices of struts from a much finer calculation?

**Question.** Our quick test describes each strut of a lattice as a chain of beams. A beam is a line with a thickness, so a test takes minutes and not hours. How wrong are its curves for lattices that nobody has seen before?

**Answer.** With better rules for the joints, which are in force since 1 January 2027, the curve of a typical random lattice is 8% away from the much finer calculation, and nine of ten lattices stay within 21%. With the older rules, it was 13% and 38%. The quick test is much better at comparing: of two lattices with a similar weight, it picked the one that takes in more energy in all 41 pairs.

![Chart with one line for each of 23 random lattices. It shows the distance from the finer calculation with the old and with the new rules. In 18 lattices, the new rules are closer.](distances.png)

*The 23 lattices of the final test. The further left a dot lies, the closer the quick test is to the finer calculation.*

The [plan](PLAN.md) was written before the study began. It has four additions, each with its date and its reason.

## What we did

We took 48 random lattices from the test part of the data set [MR-Truss](../../datasets/mr_truss), 24 of each family, from light to heavy ones. Chance divided them into two sets. **Set A** was used to choose the rules of the quick test. **Set B** was used only once, at the very end, to measure how good these rules are.

One endless cell of each lattice was crushed by 50% in two ways:

- **The fine calculation** fills the struts with small bricks, five across each strut. For 24 of the lattices, we also used eight.
- **The quick test** describes the struts as beams.

Both ways use the same hard plastic, the same small starting flaw and the same rules for contact. The **distance** of two curves is the typical difference between them, divided by the typical height of the finer one ([formula](../../docs/design.md#distance-between-two-curves)).

## How exact is the fine calculation itself?

Small bricks make a strut a little too strong. For four lattices, we used five sizes of bricks, from 4 to 10 across each strut. The error fell with the square of the size of the bricks (power 2.0 to 2.3). With five bricks, the energy up to 40% strain is 4% to 5% too high, and with eight it is about 1% too high.

So the curves with five and with eight bricks together tell where ever smaller bricks would end. **This estimate is what we compare the quick test with.** For comparison, we also give the distance from the five bricks alone, as the first version of the plan had it.

## The rules

| | Old rules (recipe 0.4) | New rules (recipe 0.5) |
| --- | --- | --- |
| How much of a joint is rigid? | 55% of the length on which the struts lie inside of each other | A strut gives way as if it began 0.7 of its radii inside of the surface of the joint, but never more than 0.8 radii next to the middle count as rigid. |
| Where does a strut fold? | Inside of the joint | Where it leaves the joint |
| A strut that is bent and twisted | It yields under both separately. | Each fibre yields under both together. |
| When do two struts of one joint touch? | The mesh decides | When half of their first distance is left |
| Beams along the shortest strut | 9 | 12 |

Set A chose the last two rows and the question if the place of the fold needs a limit. The rule for this choice was written before.

## The results

| | Lattices | Middle distance | Nine of ten are below | Largest |
| --- | --- | --- | --- | --- |
| Set A, old rules | 24 | 18.2% | 35.3% | 40.7% |
| Set A, new rules | 24 | 9.1% | 20.6% | 31.4% |
| **Set B, old rules** | 23 | 12.7% | 37.5% | 41.2% |
| **Set B, new rules** | 23 | **8.3%** | **21.1%** | 24.2% |
| Set B, old rules, against five bricks alone | 23 | 13.4% | 39.0% | 40.4% |
| Set B, new rules, against five bricks alone | 23 | 9.0% | 20.5% | 26.5% |

More about set B, the lattices that took no part in the choice:

- **The new rules are closer in 18 of the 23 lattices.** In the other five, they are further away. The worst step back is from 10% to 22%.
- **Most of the error begins when struts touch each other.** Before this moment, the middle distance is 3.5% (old rules: 6.9%). Behind it, it is 11.4% (18.3%).
- **The energy is right.** Up to 40% strain, the quick test finds 0.94 to 1.06 times the energy of the fine calculation (old rules: 0.89 to 1.17 times).
- **The order is right.** In all 41 pairs of lattices whose shares of solid differ by less than a tenth, the quick test picks the lattice that takes in more energy. The old rules managed this as well.
- **Two meshes.** In three of the 23 lattices, the two meshes of the official test differ by more than 10%. For them, a card gives no result.

## What does each of the better rules bring?

After the choice, we switched off one rule after the other in set A, always with 12 beams:

| | Middle distance | Nine of ten are below | Largest |
| --- | --- | --- | --- |
| All rules | 9.1% | 20.5% | 31.4% |
| Without the rule for the fold and the rigid part | 9.4% | 16.0% | 25.7% |
| Without the rule for bent and twisted struts | 11.7% | 29.8% | 35.1% |
| Without the rule for touching struts | 10.8% | 26.1% | 35.8% |
| With a limit for the place of the fold (1.75 radii) | 9.7% | 20.5% | 23.4% |

The rules for twist and for touching struts clearly help. **The rule for the fold does not help these random lattices.** The worst of them even come out better without it. We keep it, because the plan had fixed it before, because it makes the first stiffness of random lattices right (typically within 2%), and because [well-known lattices](../strut_joints) with thick joints need it. Who wants to improve the quick test further should begin here.

Fewer beams are worse: with 9, nine of ten lattices stay below 24.5%, with 6 below 37.8%, and with 4 below 41.2%.

## What follows

- **The recipe `crush-struts-3d` 0.5 uses the new rules.** Its cards state an expected error of 22%. The older cards had promised 25%. For random lattices, this was not true ([ERRORS.md](../../project/ERRORS.md)).
- **The data set MR-Truss is calculated again** with the same rules and 9 beams. 12 beams would need 2.4 times as long, and the middle distance would hardly change.
- **Use the quick test to compare lattices,** and a finer calculation if the shape of the curve matters.

## Limits

- One repeating cell of each lattice and one hard plastic. A block of 2 × 2 × 2 cells can fold in more ways, and the official test uses such a block.
- Both ways use the same table of the material and similar rules for contact. So this study says nothing about the distance from a laboratory. A [comparison with printed lattices](../printed_lattices) does.
- The fine calculation has an error of its own. The estimate removes most of it, but not all.
- One lattice of set B is missing (cubic, number 2046). Its fine calculation became unstable at 46% strain.

## Repeat it

```bash
python studies/random_struts/run.py chosen                                            # the 48 lattices
python studies/random_struts/run.py crush --lattices A:cubic:670 --across 5 8         # one lattice, for hours
python studies/random_struts/run.py order --lines studies/random_struts/results/bricks.jsonl
python studies/random_struts/run.py choose OUT --lines studies/random_struts/results/bricks.jsonl --candidates studies/random_struts/results/beams_A.jsonl
python studies/random_struts/run.py final OUT --lines studies/random_struts/results/bricks.jsonl --beams-a studies/random_struts/results/beams_A.jsonl --beams-b studies/random_struts/results/beams_B.jsonl
```

`results/` holds all curves, and `distances.csv` holds one line for each comparison.
