# Plan: does the crushing test agree with a measured one?

Written on 25 December 2026, before any of these shapes was calculated. The plan must not change after the first result. Anything that is added later is marked as an extra.

## Question

Until now, MetaReferee was compared only with theory, with other programs and with itself. Does it also give the numbers that a real testing machine gave?

## The measured test

K. Bertoldi, M. C. Boyce, S. Deschanel, S. M. Prange and T. Mullin cut round and oval holes into rubber sheets and pressed the sheets together in a testing machine. At a certain load, the holes suddenly change their pattern: every second one becomes flat in one direction, and its neighbours become flat in the other direction. The paper is "Mechanics of deformation-triggered pattern transformations and superelastic behavior in periodic elastomeric structures", Journal of the Mechanics and Physics of Solids 56 (2008), pages 2642 to 2668, <https://doi.org/10.1016/j.jmps.2008.03.006>.

This test suits us well for two reasons. The rubber follows exactly the law of our material `house-rubber-1`. And the start of the change depends mostly on the shape, so a small error in the wall thickness or in the calculation shows at once.

| Sample | Holes | Size of the holes | Distance between holes, up and sideways | Number of holes | Width × height |
| --- | --- | --- | --- | --- | --- |
| 1 | Round, in a square pattern | 8.67 mm | 9.97 mm, 9.97 mm | 10 × 10 | 101 × 101 mm |
| 2 | Round, in a square pattern | 8.67 mm | 10.97 mm, 10.97 mm | 10 × 10 | 112 × 112 mm |
| 3 | Oval, in a rectangular pattern | 10.02 × 5.34 mm | 5.99 mm, 11.02 mm | 12 × 17 | 133.2 × 102.5 mm |
| 4 | Round, every second row shifted by half a distance | 8.67 mm | 9.47 mm, 10.97 mm | 9.5 × 10 | 104 × 98.5 mm |
| 5 | Round, every second row shifted by half a distance | 8.67 mm | 10.42 mm, 11.97 mm | 9.5 × 10 | 114 × 109 mm |

**What we had to deduce.** We read the text of the paper, but we could not see its pictures. The text does not say how the rows of samples 4 and 5 are shifted and how they end at the sides. A shift by half a distance fits the width of 9.5 distances, and it makes all distances between neighbours almost equal. We use nine holes in each row and place the pattern in the middle of the sample. The long axis of the oval holes must lie sideways, because the holes would overlap otherwise.

## The published numbers

The strain is the share of the height that is squeezed away. The stress is the force divided by the area before the test.

| Sample | Measured start of the change | Calculated by the authors for an endless sheet |
| --- | --- | --- |
| 1 | 4% strain, 37 kPa | 3% strain, 30 kPa |
| 2 | 7% strain, 120 kPa | 8% strain, 114 kPa in the text and 116 kPa in the table |
| 3, squeezed across the long axis of the holes | 3% strain | 3.3% strain |
| 3, squeezed along the long axis of the holes | 1.5% strain | 1.7% strain, as a wave that is much longer than a cell |
| 4 | 11% strain | 13% strain, 91 kPa |
| 5 | 15% strain | 18% strain, 204 kPa |

## Part A: the endless sheet

We repeat the calculation of the authors with our official recipe.

| | Setting |
| --- | --- |
| Recipe | `crush-cell-2d`, version 0.5, but only up to 10% strain (samples 1 and 3), 15% (sample 2) or 25% (samples 4 and 5) |
| Material | `house-rubber-1`: c1 = 0.55 MPa, c2 = 0.3 MPa, bulk stiffness 55 MPa |
| Shape | One repeat of the pattern as a picture with at least 400 pixels along each side, in a block of 2 × 2 repeats. For samples 4 and 5, the smallest rectangle that repeats holds two holes. |
| Runs | Own engine and fedoo with 4 elements across the thinnest wall, and own engine with 6 |
| Starting flaw | 0.5% of the wall thickness in the shape of the buckling pattern, which gives a sharp corner in the curve. The official flaw of 5% is calculated as well. |

Sample 3, squeezed along the long axis, is left out of Part A. Its instability is a wave much longer than two cells, so no small cell can show it. **This is a real limit of every test with a small cell.**

**Rule for the start of the change.** It is the strain at which the slope of the curve has fallen to half of its first value. The first value is measured between 0.2% and 1% strain.

**When does it count as agreement?** The stress differs by at most 5% from the published one. The strain differs by at most 5%, plus the uncertainty from the rounding of the published number.

## Part B: the real samples

We rebuild the whole samples with all their holes. The upper and the lower edge are held by two rigid plates, and the sides are free. The random flaw of the recipe (1% of the wall thickness) stays, and no buckling pattern is added. Everything else is as in Part A. All six tests are calculated, also sample 3 along the long axis.

**When does it count as agreement?** The strain, and for samples 1 and 2 also the stress, differ by at most 20% from the measured ones. The authors read the start from a curve with a rounded corner and give one or two digits, so a stricter limit would make no sense.

## What this study cannot show

- The rubber law was fitted by the authors to the same rubber. So this study tests the shapes and the solution method, and not the choice of the material.
- Rubber does not bend for good. The test says nothing about plastic.
- Friction between the rubber and the glass-like plates in front and behind is ignored, as in the paper.

## Added later on the same day

The first whole sample showed that one choice in Part B was wrong. Its random flaw is a smooth, long wave, and the walls between the holes buckle in very short waves. So the flaw did not lead the sample into its first pattern. It went on past the right point and then found the second pattern: the upper and the lower half changed their holes in opposite ways, with a line between them. The start of the change came too late, at 4.2% strain. In the real test, the pattern runs through the whole sample.

The authors avoided this with a tiny flaw in the shape of the first pattern. We do the same as an **extra**: all six tests are repeated with a flaw of 0.5% of the wall thickness in this shape, which is the same as in Part A. For this, our buckling analysis was extended to samples between two plates. The planned runs are kept and shown as well.

**A second extra: long waves.** Part A left out sample 3, squeezed along the long axis of its holes, because no small cell can show a wave that is much longer than a cell. On the same day, the referee learned to look for such waves with a quick calculation (`first_pattern` in `engines/modes.py`). It was then used for all six cases. The published numbers were known before.
