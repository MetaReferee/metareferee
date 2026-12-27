# How well can beams describe a lattice of struts?

**Question.** Our quick test for lattices in space replaces each strut by a chain of beams. A beam is a line with a thickness, so a calculation takes minutes instead of hours. But at a joint, several struts melt together into one solid piece, and a line knows nothing about that. How large is the mistake?

**Answer.** ANSWER

![Twelve small diagrams of stress against strain, one for each lattice and amount of solid. The curves of the beams follow the curves of the bricks closely for slender struts, and leave them for the shortest struts.](space.png)

## 1. The first stiffness

At the start of a test, nothing yields. So the stiffness of a lattice can be calculated very precisely with small cubes, and beams must give the same number. The struts lie inside of each other near a joint. We let a share of this piece be rigid, and tried which share fits best.

| Lattice | Solid (counted without overlaps) | Length of a strut, in diameters | Best rigid share | Error of the stiffness with a rigid share of 55% |
| --- | --- | --- | --- | --- |
| Body-centred | 3% | 11.7 | 20% | +14% |
| Body-centred | 6% | 8.2 | 57% | −1% |
| Body-centred | 10% | 6.4 | 56% | 0% |
| Octet | 3% | 14.9 | 68% | −2% |
| Octet | 6% | 10.5 | 67% | −2% |
| Octet | 10% | 8.2 | 50% | +1% |
| Simple cubic | 3% | 8.9 | 13% | +5% |
| Simple cubic | 6% | 6.3 | 26% | +5% |
| Simple cubic | 10% | 4.9 | 28% | +6% |
| Kelvin | 3% | 5.3 | 48% | +5% |
| Kelvin | 6% | 3.7 | 36% | +18% |
| Kelvin | 10% | 2.9 | 31% | +31% |

No single share fits all lattices. The recipe uses 55%, which is right for lattices whose struts meet at a slant. The limit of the small cubes is itself uncertain by some percent for the thinnest struts.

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

SPACETABLE

SPACETEXT

## What follows for the recipe

- **A lattice whose struts are shorter than four diameters gets no score** in the quick test, because a strut like this is no beam any more. The test with bricks can crush it.
- **The result of the quick test is uncertain by about 10% to 25%.** This is good enough to find promising lattices, but not to decide between two that are close to each other. The card says that no second engine has confirmed the result.

## Limits

- One repeating cell of each lattice, one hard plastic, up to 40% strain.
- The bricks are not exact either. They follow the round struts in small steps, so the amount of solid differs from the real one by up to 5%. With 9 instead of 6 bricks across a strut, the energy changes by CHANGE.

## Repeat it

```bash
python studies/strut_joints/run.py stiffness --lattice kelvin --density 0.1
python studies/strut_joints/run.py crush --lattice honeycomb --density 0.1
python studies/strut_joints/run.py space --lattice octet --density 0.2
python studies/strut_joints/run.py report out --lines saved_output.txt
```

`results/stiffness.csv`, `results/curves.csv`, `results/space.csv` and `results/space_curves.csv` hold all numbers.
