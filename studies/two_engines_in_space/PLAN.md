# Plan: do two separate crushing programs agree for lattices in space?

Written on 27 December 2026, before the study started. The plan must not change after the first result. Anything that is added later is marked as an extra.

## Question

For plane cells, two separately written programs crush every design, and their curves agree in 57 of 60 cases. For lattices in space, only our own programs existed so far. Now the second program, which uses the library fedoo, can also crush small bricks in space. Do both programs agree there as well, and also after the struts have begun to touch each other?

## What was known before

While the new part of the second program was written, one lattice served as a trial: the simple cubic lattice with 20% solid. Its curves were 0.2% apart up to 45% strain. This lattice stays in the study, and the summary is also given without it. The trials also showed an error in our own program: two surfaces with a gap as narrow as one brick passed through each other. It is corrected, and the study uses the corrected program.

## The 20 designs

| Material | Designs |
| --- | --- |
| Hard plastic, `house-plastic-1` | Struts: simple cubic, body-centred, octet, Kelvin and diamond, each with 10% and 20% solid. Smooth walls: gyroid and primitive surface, each with 20% and 30% solid. |
| Rubber, `house-rubber-1` | Body-centred and octet with 20% solid, gyroid with 30% solid |
| Steel, `house-steel-1` | The same three |

## What is calculated

Each design is crushed once with each program, on the same mesh and with the same small flaw. The recipe is `crush-solids-3d`, version 0.3, with one cell instead of a block of 2 × 2 × 2 cells, because the second program would need days for a block. The mesh has three bricks across each strut and two across each wall. The test goes up to 50% strain. Each run may take five and a half hours. A run that is stopped counts up to the strain that it reached.

## Main result

The curve distance between both programs up to the strain that both reached, as defined in `tracks/crushing.py::distance`. The limits are those of the plane study:

1. The median is at most 3%.
2. At least 19 of 20 designs stay below 8%.

## Further results

- The strain at which the first surfaces touch in our own program. A second distance counts only the part of the curve behind this point. It shows whether the contact is right.
- The strain that the second program reached.
- The energy up to 40% strain, or up to the strain that both reached.

## Rules

- No design is left out. A design with a failed run, or with a run that ends before 5% strain, counts as not fulfilled.
- If a design misses the limit, we look for the reason. If the reason is an error, it is corrected, all designs are calculated again, and both rounds are published.

## What this study cannot show

Both programs use the same mesh, so its error stays hidden: with two or three bricks across a wall, a curve can still be some percent wrong. Both use the same table of the material. A single cell can fold in fewer ways than a large block. Agreement with real tests is another question.

## What we expect

A typical distance of 1%, larger values where many struts touch at the same time, and some runs of the second program that end early.
