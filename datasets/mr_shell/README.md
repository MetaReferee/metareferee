# MR-Shell: random smooth walls in space

**In preparation since 1 January 2027.** The calculations are running on GitHub's computers, and this folder does not hold any data yet.

The data set will hold about 1,200 thin smooth walls that wind through space, such as the gyroid. Each wall is the place where a random sum of waves is zero. For each one, the data set will give its equation, its thickness, its stiffness, and the stress while a block of 2 × 2 × 2 cells is pressed together by 50%. There are three families:

| Family | What it looks like |
| --- | --- |
| cubic | The waves are the same along all three directions, and the wall has the mirror planes of a cube. |
| twisted | The same, but without mirror planes. The gyroid and the diamond surface belong here. |
| uneven | Every direction has waves of its own. |

All walls are made of the same hard plastic and follow the rules of the recipe `crush-shells-3d-data` 0.1. This is the official test of thin walls with one mesh instead of two. Some walls will also be calculated with the finer mesh and as a single cell, so that everybody can see how much these choices matter.

The program is [generate.py](generate.py).
