# Plan: does the virtual crushing test agree with real tests of printed lattices?

Written on 27 December 2026. At this moment, we have not opened any of the measured curves below. We know only how the samples look, what they are made of, and how they were pressed. The calculations will be finished and stored in this repository before the measured curves are downloaded. The history of the repository shows this order. The plan must not change after the first measured curve was opened. Anything that is added later is marked as an extra.

## Question

So far, this project has compared its virtual test with other programs, and with one kind of real test, a rubber sheet with holes. Most people print their lattices from plastic or metal. How close does the virtual test come to a real test of such a printed lattice, if nobody adjusts any number afterwards? And does it put printed lattices into the right order?

## The measured tests

Two groups have published their tests with a licence that allows everybody to use them (CC BY 4.0).

| | Plastic | Steel |
| --- | --- | --- |
| Data | [L. Doyle, H. Terrones and C. González](https://zenodo.org/records/14725395), 2025, with a [paper](https://doi.org/10.1002/adem.202402495) | [P. Koudelka and others](https://zenodo.org/records/21704689), 2026 |
| Lattices | 30 lattices, each with one filled side of a surface equation, 13% to 70% solid | Two plane lattices with about 42% solid: a re-entrant honeycomb and a "missing rib" pattern. A third one in space would need too many small elements and is left out. |
| Sample | A cube of 30 mm with 5 × 5 × 5 cells, printed line by line from a tough kind of the plastic PLA | 12 × 13 mm with 6 × 7 cells and a solid plate at both ends, 12 mm deep, printed with a laser from powder of the steel 316L |
| Tests | Three samples of each lattice, pressed slowly | The average curve of several samples and its spread. Here we use the slow test. |

## What is calculated

**Shape, plastic.** The lattices are drawn from the equations in Table 1 of the paper. The files name the side that is filled, (+) or (−), and the share of solid. A number is added to each equation until this share is reached. We met two questions while drawing, and we answer them now:

1. *Which side is (+)?* The text of the paper says that (+) stands for the side where the equation is above a level. We drew both sides of all nine surfaces and compared them with the small pictures in the table. In every case, the pictures show the opposite. We follow the pictures. The connections support this: with the pictures, all 30 lattices hang together, and with the text, some of them would fall into pieces.
2. *Diamond.* The last term of the printed equation is cos·cos·cos. In textbooks it is cos·cos·sin, and only this one gives the lattice in the picture. We use the textbook.

If tiny pieces of a drawing touch nothing else, they are left out. This concerns 2% of the solid in one lattice, PPJ-Jx (−) with 22%.

**Shape, steel.** We use the drawings that come with the data.

**The solid, plastic.** The paper names a stiffness of 1,980 MPa and a yield stress of 49.0 MPa, both measured with printed solid cubes. Its law beyond this point is not in the paper. We assume that the plastic keeps flowing at 49.0 MPa. For Poisson's ratio we use 0.3, like the authors.

**The solid, steel.** We use the steel of our own library, `house-steel-1`. Its law comes from a third group, which measured solid bars of the same kind of steel from another laser printer.

**The test.** The complete sample is pressed between two plates, with open sides. The plastic cubes only touch the plates, with a friction of 0.4. The steel samples are one piece with their end plates. Everything else follows our official recipes `crush-solids-3d` 0.5 and `crush-cell-2d` 0.9: the speed, the small flaws, and the contact. In the plastic lattices, there are four bricks across the narrowest neck, but at least 12 and at most 20 along a cell, and at most 18 if more than half of the lattice is solid. The test goes to 35% strain. The steel samples are calculated with four and with six elements across a wall, and the second one counts.

As a second result, we calculate the official test of an endless lattice with the same plastic. This is what a card of the referee would say.

## Main results

The measured curves are force divided by the outer area of the sample, against the change of height divided by the height. At the start, a real sample first has to settle between the plates. So each measured curve is shifted sideways until the straight line through its steepest part goes through zero, as standards for plastics do it. The steepest part is the steepest piece of 1% strain before the first peak.

1. **Distance of the curves** between 0% and 30% strain, or up to the end of the measured curve if it ends earlier. It is the typical difference between the calculated curve and the average of the measured ones, divided by the typical height of the measured one ([formula](../../docs/design.md#distance-between-two-curves)). Next to it, we show how far the three samples of the same lattice are apart.
2. **Order.** Of all pairs of plastic lattices whose shares of solid differ by less than a tenth, how many does the calculation put into the right order by the energy that they take in up to 30% strain?

**Lattices with very narrow necks.** The usual nozzle of this printer is 0.4 mm wide. If the force must pass through a neck that is narrower than two such lines (0.8 mm), the true strength of this neck is mostly chance, and our bricks are too large for it as well. Such lattices are calculated, but they are listed separately and do not count in the main results. The narrowest neck is the diameter of the largest ball that can roll through the solid from one cell to the next one ([`results/shapes.csv`](results/shapes.csv)). This concerns eight of the 30 plastic lattices: FRD (−) with 27%, 30% and 38%, IWP (+) with 13%, IWP (−) with 14%, Neovius (+) with 38%, OCTO (+) with 24%, and PPJ-Jx (−) with 22% solid. **22 plastic lattices remain for the main results.**

## Further results

- The energy up to 30% strain, calculated and measured.
- The average stress between 20% and 30% strain.
- The same comparison for the endless lattice of the official recipe.

The stiffness at the start is not compared. The published curves come from the testing machine, which gives way a little itself.

## Rules

- No number of the calculation is adjusted after the measured curves have been opened. If we find an error in a program or in the drawing, we correct it, say so, and show the first result as well.
- Every lattice of the list appears in the results, also a failed calculation.
- There is no limit that decides about success. We say how many lattices lie within 10%, within 20% and further away, and we show every single curve.

## What we expect

A typical distance of about 20%. We expect that the calculated stress is too high more often than too low, because printed plastic holds small gaps between its lines. For the order of the lattices, we expect that about 85% of the pairs are right. For the steel samples, we expect less than 15%.

## What this study cannot show

- One plastic, one steel, and one printer for each of them.
- The law of the plastic is a rough guess behind the yield stress. Real PLA first gets a little weaker and later stronger again.
- The programs do not know cracks.

## Details added on 27 December 2026, before any measured curve was opened

The program for the comparison, [evaluate.py](evaluate.py), was written and tested with made-up curves. While writing it, we had to fix some details that the plan leaves open:

- If a measured curve has no first peak, the steepest piece is looked for in the first 15% of strain.
- A peak only counts as the first one if it is at least a tenth as high as the highest stress up to 30% strain. Otherwise, the noise of the sensors at the start could be taken for a peak.
- If one of the three samples ends early, the average curve ends there.
- The scatter of the samples is the average distance of each single sample from the average curve.
- If a lattice was calculated with several meshes, the finest one counts.
