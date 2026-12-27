# How well can beams describe a lattice of struts?

**Question.** Our quick test for lattices in space replaces each strut by a chain of beams. A beam is a line with a thickness, so a calculation takes minutes instead of hours. But at a joint, several struts melt together into one solid piece, and a line knows nothing about that. How large is the mistake?

**Answer.** Well enough for a quick look, and not well enough for a verdict. If the struts are at least four diameters long, the curve of the beams lies 6% to 25% away from the curve of a much finer calculation, and the energy is between 23% too low and 3% too high. For shorter struts, beams can fail completely.

![Twelve small diagrams of stress against strain, one for each lattice and amount of solid. The curves of the beams follow the curves of the bricks closely for slender struts, and leave them for the shortest struts.](space.png)

## 1. The first stiffness

At the start of a test, nothing yields. So the stiffness of a lattice can be calculated very precisely, and beams must give the same number. A separate program, Gmsh, drew the struts exactly and filled them with curved tetrahedra, and we calculated the stiffness from this mesh. The struts lie inside of each other near a joint. We let a share of this piece be rigid, and tried which share fits best.

| Lattice | Solid (counted without overlaps) | Length of a strut, in diameters | Best rigid share | Error of the stiffness with a rigid share of 55% |
| --- | --- | --- | --- | --- |
| Body-centred | 3% | 11.7 | 52% | +1% |
| Body-centred | 6% | 8.2 | 54% | +1% |
| Body-centred | 10% | 6.4 | 54% | +1% |
| Octet | 3% | 14.9 | 54% | 0% |
| Octet | 6% | 10.5 | 55% | 0% |
| Octet | 10% | 8.2 | 55% | 0% |
| Simple cubic | 3% | 8.9 | 32% | +3% |
| Simple cubic | 6% | 6.3 | 31% | +4% |
| Simple cubic | 10% | 4.9 | 30% | +6% |
| Kelvin | 3% | 5.3 | 36% | +12% |
| Kelvin | 6% | 3.7 | 33% | +21% |
| Kelvin | 10% | 2.9 | 30% | +32% |

**The best share belongs to the lattice, and not to its weight.** In the body-centred and the octet lattice, whose struts meet at a slant, it is about 54% for thin and for thick struts. The recipe uses 55%, and there the stiffness is right to 1.3%. In the simple cubic and the Kelvin lattice, a share between 30% and 36% would be better.

*This table was corrected on 27 December 2026. The first version used small cubes in place of the exact drawing. For the thinnest struts, their result was up to 11% off, and so the best share seemed to jump from lattice to lattice.*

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

For walls in the plane, completely rigid joints would be best. We still use the same rule everywhere, because this engine is made for lattices in space.

## 3. A whole crushing test in space

Here, the struts are filled with small bricks, 6 or 9 across each strut. Beams and bricks get the same starting flaw.

| Lattice | Solid | Length of a strut, in diameters | Energy of the beams, as a share of the energy of the bricks | Distance between the curves |
| --- | --- | --- | --- | --- |
| Body-centred | 5% | 9.0 | 85% | 15% |
| Body-centred | 10% | 6.4 | 88% | 12% |
| Body-centred | 20% | 4.5 | 85% | 16% |
| Octet | 5% | 11.5 | 88% | 14% |
| Octet | 10% | 8.2 | 95% | 12% |
| Octet | 20% | 5.8 | 102% | 6% |
| Simple cubic | 5% | 6.9 | 77% | 25% |
| Simple cubic | 10% | 4.8 | 102% | 13% |
| Simple cubic | 20% | 3.4 (too short) | the beams jam | – |
| Kelvin | 5% | 4.1 | 85% | 16% |
| Kelvin | 10% | 2.9 (too short) | 97% | 6% |
| Kelvin | 20% | 2.0 (too short) | 136% | 37% |

*Energy up to 40% strain, compared with 9 bricks across each strut. For the octet lattice with 5% solid, 6 bricks are used, because the finer calculation reached its time limit at 27% strain. The percentage in the second column counts the overlap of struts at the joints twice.*

- **The beginning is good.** Up to the first peak, both curves nearly coincide for most lattices.
- **Later, the beams are often too weak.** In seven of the nine lattices with long enough struts, they take in 5% to 23% less energy. In a real lattice, the solid piece at a joint grows together while it is squeezed, and the bent struts next to it become shorter. Beams cannot show this. This explanation is our guess and was not tested.
- **The simple cubic lattice is the hardest case.** Its upright struts buckle, and how they fold afterwards depends on their ends.
- **Struts below four diameters are no beams any more.** In the simple cubic lattice with 20% solid, the beams jam at 15% strain, long before the real struts touch. In the Kelvin lattice with 20% solid, they are 36% too strong.

## What follows for the recipe

- **A lattice whose struts are shorter than four diameters gets no score** in the quick test, because a strut like this is no beam any more. The test with bricks can crush it.
- **The result of the quick test is uncertain by up to about 25%.** This is good enough to find promising lattices, but not to decide between two that are close to each other. The card says that no second engine has confirmed the result.

## Limits

- One repeating cell of each lattice, one hard plastic, up to 40% strain.
- The bricks are not exact either. They follow the round struts in small steps, so the amount of solid differs from the real one by up to 5%. With 9 instead of 6 bricks across a strut, the energy changes by −6% to +9%.

## Repeat it

```bash
python studies/strut_joints/run.py stiffness --lattice kelvin --density 0.1
python studies/strut_joints/run.py crush --lattice honeycomb --density 0.1
python studies/strut_joints/run.py space --lattice octet --density 0.2
python studies/strut_joints/run.py report out --lines saved_output.txt
```

`results/stiffness.csv`, `results/curves.csv`, `results/space.csv` and `results/space_curves.csv` hold all numbers.
