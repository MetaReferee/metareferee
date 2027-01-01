# How well can beams describe a lattice of struts?

**Question.** Our quick test for lattices in space replaces each strut by a chain of beams. A beam is a line with a thickness, so a calculation takes minutes instead of hours. But at a joint, several struts melt together into one solid piece, and a line knows nothing about that. How large is the mistake, and can we repair it?

**Answer.** We can repair most of it. With the rules of the recipe `crush-struts-3d` 0.4, the curve of the beams lies 5% to 23% away from the curve of a much finer calculation, if the struts are at least four diameters long. With three better rules, it is 1% to 7% for eight of nine lattices. One case stays difficult: an upright strut that folds completely, as in the light simple cubic lattice, is still too weak (19%). For shorter struts, beams can fail completely.

**The better rules are not in force yet.** They first have to pass a test with [48 random lattices](../random_struts).

![Twelve small diagrams of stress against strain, one for each lattice and amount of solid. The curves of the beams with the better rules follow the curves of the bricks closely for slender struts, and leave them for the shortest struts.](space.png)

## 1. The first stiffness

At the start of a test, nothing yields. So the stiffness of a lattice can be calculated very precisely, and beams must give the same number. A separate program, Gmsh, drew twelve lattices exactly and filled them with curved tetrahedra, and we calculated the stiffness from this mesh.

Near a joint, the struts lie inside of each other. The question is how much of this piece is rigid.

- **The rule of the recipe 0.4:** 55% of this piece is rigid.
- **The better rule:** a strut gives way as if it began 0.7 radii inside of the surface of the joint, and never more than 0.8 radii next to the middle of the joint are rigid. This makes sense: a rod that is glued into a large block also gives way a little at its root, as if it were longer.

| Lattice | Solid (counted without overlaps) | Length of a strut, in diameters | Error with the older rule | Error with the better rule |
| --- | --- | --- | --- | --- |
| Body-centred | 3% | 11.7 | 0% | −1% |
| Body-centred | 6% | 8.2 | 0% | −2% |
| Body-centred | 10% | 6.4 | 0% | −3% |
| Octet | 3% | 14.9 | 0% | −1% |
| Octet | 6% | 10.5 | 0% | −1% |
| Octet | 10% | 8.2 | 0% | −2% |
| Simple cubic | 3% | 8.9 | +3% | 0% |
| Simple cubic | 6% | 6.3 | +5% | 0% |
| Simple cubic | 10% | 4.9 | +6% | 0% |
| Kelvin | 3% | 5.3 | +13% | −3% |
| Kelvin | 6% | 3.7 | +21% | −3% |
| Kelvin | 10% | 2.9 | +32% | −1% |

In these four lattices, all struts meet at angles of 60 degrees or more. Random lattices also have small angles, and there two struts lie inside of each other for a long way without becoming rigid. So we also took 20 random lattices from the training part of the data set [MR-Truss](../../datasets/mr_truss) and calculated their stiffness with small bricks, five across each strut. With the older rule, the beams were up to 47% too stiff, and typically 6%. With the better rule, they are right within 14%, and typically within 2%. All numbers stand in `results/roots.csv`, and [roots.py](roots.py) repeats the search for the rule.

## 2. A whole crushing test in the plane

A plane lattice can be crushed with six small elements across each wall, which is precise, and with beams.

| Lattice | Solid | Distance of the curves, rigid share 0% | Rigid share 55% | Rigid share 100% |
| --- | --- | --- | --- | --- |
| Honeycomb | 10% | 4.5% | 2.1% | 2.7% |
| Honeycomb | 15% | 7.4% | 5.2% | 4.8% |
| Square | 10% | 6.5% | 3.3% | 1.5% |
| Triangle | 10% | 8.0% | 4.4% | 1.4% |
| Triangle | 15% | 16.2% | 10.3% | 3.7% |
| Re-entrant honeycomb | 10% | 11.6% | 5.3% | 1.5% |

For walls in the plane, completely rigid joints would be best. This was a hint that we understood only later: a strut folds where it leaves the joint (part 4).

## 3. A whole crushing test in space

Here, the struts are filled with small bricks, 6 or 9 across each strut. Beams and bricks get the same starting flaw, and the beams use nine elements along each strut.

| Lattice | Solid | Length of a strut, in diameters | Older rules: distance of the curves | Older rules: energy, as a share of the bricks | Better rules: distance of the curves | Better rules: energy |
| --- | --- | --- | --- | --- | --- | --- |
| Body-centred | 5% | 9.0 | 5% | 96% | 1% | 99% |
| Body-centred | 10% | 6.4 | 8% | 93% | 1% | 100% |
| Body-centred | 20% | 4.5 | 14% | 87% | 2% | 101% |
| Octet | 5% | 11.5 | 7% | 97% | 4% | 97% |
| Octet | 10% | 8.2 | 11% | 104% | 2% | 100% |
| Octet | 20% | 5.8 | 8% | 106% | 7% | 95% |
| Simple cubic | 5% | 6.9 | 23% | 79% | 19% | 82% |
| Simple cubic | 10% | 4.8 | 13% | 103% | 4% | 97% |
| Kelvin | 5% | 4.1 | 5% | 97% | 5% | 104% |

The struts of three more lattices are too short: simple cubic with 20% solid, and Kelvin with 10% and 20%. With the older rules, the beams jam in the first one at 15% strain, long before the real struts touch, and they are up to 40% too strong in the last one.

*Up to 40% strain, compared with 9 bricks across each strut. For the octet lattice with 5% solid, 6 bricks are used, because the finer calculation reached its time limit at 14% strain, and for the one with 10% solid, the comparison ends at 39%. The percentage in the second column counts the overlap of struts at the joints twice.*

The bricks themselves are not exact. With 6 bricks instead of 9, the curve changes by 0.3% to 4.6%.

*This table was calculated again on 27 December 2026. The bricks of the first version filled the sharp corners between the struts, which made the lattices too stiff ([ERRORS.md](../../project/ERRORS.md)).*

## 4. What the three better rules say

1. **Struts of the same joint touch later, and the mesh no longer decides when.** Such struts lie inside of each other from the start. With the older rule, short pieces just beside this place pushed each other as soon as the angle between the struts became a little smaller. Whether such pieces existed depended on the mesh. Now, struts of a joint touch when half of their first distance is left. In 47 random lattices, the curves of the two official meshes are then 1.5% apart, and no longer 5.7% ([lines](../../verification/contact_near_joints.jsonl)).
2. **A strut folds where it leaves the joint.** The older beams folded inside of the joint. But a thick joint does not yield. So the real strut is shorter than the beam was, and a short strut is harder to fold. This rule alone brings the body-centred lattice with 20% solid from 14% to 2%. The plane lattices of part 2 had already pointed to it: there, completely rigid joints fitted best.
3. **A strut yields under stretch and twist together.** In the older rule, a strut that was already yielding, because it was bent, still resisted a twist like new. Now each fibre of the strut yields under both, by the law that the bricks use too. This matters when struts leave the plane in which they began to fold. It brings the octet lattice with 10% solid from 5% to 2%.

`results/rules.csv` holds the distances for each step.

**What did not help.** Three more ideas failed, and we left them out. If the cross-section of a strut may change its shape in a fold, the light simple cubic lattice becomes better (from 19% to 13%), but the heavier one becomes far too strong. If the fold may lie inside of the joint, and the solid is made stronger there instead, the lattices become 5% to 26% too weak. And a softer contact between two struts changes almost nothing.

## What follows for the recipe

- **A lattice whose struts are shorter than four diameters gets no score** in the quick test, because a strut like this is no beam any more. The test with bricks can crush it.
- **The recipe 0.5 uses the better rules** since 1 January 2027, after a [test with random lattices](../random_struts). Its cards state an uncertainty of 22%. The recipe 0.4 had promised 25% for the old rules, and this was too good: for random lattices, nine of ten of its curves only stayed within 38%.
- The card says that no second engine has confirmed the result.

## Limits

- One repeating cell of each lattice, one hard plastic, up to 40% strain. The random lattices are crushed by 50%, and there the struts touch each other much more.
- The cross-section of a beam stays round. It cannot be squashed where two struts press on each other.
- The rule for the first stiffness was made for struts of equal thickness. For struts of different thickness, only the geometry was worked out, and nothing was compared.

## Repeat it

```bash
python studies/strut_joints/run.py stiffness --lattice kelvin --density 0.1
python studies/strut_joints/run.py crush --lattice honeycomb --density 0.1
python studies/strut_joints/run.py space --lattice octet --density 0.2
python studies/strut_joints/run.py report out --lines saved_output.txt
python studies/strut_joints/run.py rules out                  # the better rules, one after the other
python studies/strut_joints/roots.py fit                      # the rule for the first stiffness
```

`results/stiffness.csv`, `results/roots.csv`, `results/curves.csv`, `results/space.csv`, `results/space_curves.csv`, `results/rules.csv` and `results/rules_curves.csv` hold all numbers.
