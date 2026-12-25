# Does the crushing test agree with a measured one?

**Question.** Until now, MetaReferee was compared only with theory, with other programs and with itself. Does it also give the numbers that a real testing machine gave?

**Answer.** Yes, for rubber sheets with holes. K. Bertoldi and four colleagues published [such a test in 2008](https://doi.org/10.1016/j.jmps.2008.03.006). When a sheet is pressed together, its holes suddenly change their pattern at a certain point. We rebuilt the whole samples on the computer, one of them in two directions. Our test finds this point at 3.2%, 7.8%, 3.2%, 1.7%, 11.5% and 16.1% strain, and the testing machine found it at 4%, 7%, 3%, 1.5%, 11% and 15%. All six points lie within 20% of the measured ones, which is the limit that we had set beforehand.

This is one kind of test with one kind of rubber. It says nothing about printed plastic, which bends for good and can break.

![Top: three rubber sheets with holes before the test. Middle: the same sheets after the change. In sample 1, the round holes become ovals that point up and sideways in turn. Sample 3 bends in one long wave. In sample 5, the holes of neighbouring rows lean in opposite directions. Bottom: stress against strain. The measured points lie close to the calculated curves.](samples.png)

*Top: three samples before the test. Middle: their calculated shapes at the end of the test. Bottom: calculated curves, and the measured start of the change. A circle marks a measured strain and stress. A triangle marks a measured strain, because the text of the paper gives no stress for it. The strain is the share of the height that is squeezed away.*

## The whole samples

Each sample has between 90 and 204 holes. Two rigid plates hold its upper and lower edge, and its sides are free. These runs use the second engine, which is based on the free program fedoo. By our estimate, our own engine would need longer for a sample than the six hours that GitHub allows.

| Sample | Measured | Calculated, with a tiny flaw in the shape of the first pattern | Calculated as planned, with a random flaw |
| --- | --- | --- | --- |
| 1 | 4%, 37 kPa | 3.2% (−19%), 34 kPa (−9%) | 4.2% (+6%), 45 kPa (+22%) |
| 2 | 7%, 120 kPa | 7.8% (+12%), 126 kPa (+5%) | 9.9% (+41%), 166 kPa (+38%) |
| 3, across the long axis of the holes | 3% | 3.2% (+7%), 23 kPa | – |
| 3, along the long axis of the holes | 1.5% | 1.7% (+11%), 15 kPa | 1.7% (+12%), 16 kPa |
| 4 | 11% | 11.5% (+5%), 87 kPa | 11.5% (+5%), 87 kPa |
| 5 | 15% | 16.1% (+7%), 203 kPa | 16.1% (+7%), 204 kPa |

*The percentages in brackets compare with the measurement. The paper gives its numbers with one or two digits, so 4% can stand for anything between 3.5% and 4.5%. For samples 3 to 5, its text gives no measured stress.*

**Still being calculated:** the planned runs of sample 3 (across the long axis), for the last column.

**Our plan was not good enough.** It asked for a random flaw only, a smooth and long wave of the outline. In samples 1 and 2, this flaw led the sheet past the right point and into another pattern, with a line in the middle where the two halves meet. So the start of the change came too late. The authors avoided this with a tiny flaw in the shape of the first pattern, and we then did the same: 0.5% of the wall thickness. These extra runs were added after the first result, and the [plan](PLAN.md) says so. In samples 3 (along the long axis), 4 and 5, both flaws give the same point.

This shows once more that **the choice of the flaw can decide a crushing test.** For this reason, the official recipe always includes a flaw in the shape of the first pattern.

## The endless sheet

The authors also calculated a sheet without end. This compares program with program, on exactly the same task.

| Sample | Calculated by the authors | fedoo | Own engine | fedoo, with the larger official flaw |
| --- | --- | --- | --- | --- |
| 1 | 3%, 30 kPa | 3.0%, 29 kPa | 3.1%, 31 kPa | 2.8%, 25 kPa |
| 2 | 8%, 114 to 116 kPa | 7.5%, 111 kPa | 7.8%, 116 kPa | 7.3%, 96 kPa |
| 3, across the long axis of the holes | 3.3% | 3.1%, 21 kPa | 3.3%, 23 kPa | 2.9%, 19 kPa |
| 4 | 13%, 91 kPa | 13.1%, 88 kPa | 13.1%, 89 kPa | 12.5%, 79 kPa |
| 5 | 18%, 204 kPa | 17.7%, 198 kPa | 17.6%, 197 kPa | 17.2%, 177 kPa |

Our own engine and fedoo give nearly the same curves. On the same mesh, they differ by 0.5% to 3.0%. The plan had set these limits for the difference from the numbers of the authors:

| Sample | Engine | Strain | Stress | Limit met? |
| --- | --- | --- | --- | --- |
| 1 | fedoo | −0.7% (at most 21.7%) | −2.8% (at most 5%) | Yes |
| 1 | Own engine | +3.3% (at most 21.7%) | +2.4% (at most 5%) | Yes |
| 2 | fedoo | −5.8% (at most 11.2%) | −3.1% (at most 5%) | Yes |
| 2 | Own engine | −2.5% (at most 11.2%) | +1.1% (at most 5%) | Yes |
| 3, across the long axis of the holes | fedoo | −7.3% (at most 6.5%) | – | **No** |
| 3, across the long axis of the holes | Own engine | 0.0% (at most 6.5%) | – | Yes |
| 4 | fedoo | +0.6% (at most 8.8%) | −3.0% (at most 5%) | Yes |
| 4 | Own engine | +0.9% (at most 8.8%) | −2.5% (at most 5%) | Yes |
| 5 | fedoo | −1.9% (at most 7.8%) | −3.0% (at most 5%) | Yes |
| 5 | Own engine | −2.4% (at most 7.8%) | −3.3% (at most 5%) | Yes |

A part of the difference comes from our rule for the start: it is the point where the slope has fallen to half. Even a tiny flaw rounds the corner of the curve, so this point comes a little early. One percent of strain further on, fedoo gives a stress of 30, 113, 90 and 201 kPa for samples 1, 2, 4 and 5. The authors give 30, 114 to 116, 91 and 204 kPa.

**Sample 3, squeezed along the long axis of its holes,** is missing in these tables. It fails in one long wave, which no small cell can show. For such cases, the referee has a quick calculation that looks for waves over many cells ([formula and limits](../../docs/design.md)). It finds the first pattern at 1.5% strain, as a wave that repeats after 16 cells or more. The authors calculated 1.7% for a wave that is much longer than a cell, and they measured 1.5%.

## An error that this study uncovered

Our own engine follows the motion of the material, so it must be slow enough. Its speed was set as a share of the speed of sound. But sound runs about 3.4 times faster in this rubber than in a plastic of the same stiffness, because rubber hardly changes its volume. So rubber was squeezed 3.4 times too fast. Behind the first peak, the stress was 4% higher than that of the second engine. Version 0.6 of the recipe repairs this, and 2% remain. Tests of plastic were never affected. [ERRORS.md](../../project/ERRORS.md) lists all errors that we found.

## Limits

- **The authors fitted the law of the rubber themselves.** So this study tests the shapes and the calculation, and not the choice of the material.
- **We read the text of the paper, but not its pictures.** How the rows of samples 4 and 5 end at the sides is our own guess. The [plan](PLAN.md) explains it.
- In our calculation, the rubber cannot become thicker or thinner from front to back. A real sheet can bulge a little there, which may make it softer.
- Friction between the rubber and the plates in front and behind it is ignored.

## Repeat it

```bash
pip install "./plugins/metareferee-engine-fedoo[solver]"
python studies/holes_in_rubber/run.py sheet --sample 2 --engine fedoo-crush
python studies/holes_in_rubber/run.py sample --sample 2 --engine fedoo-crush --flaw sharp
python studies/holes_in_rubber/run.py waves
```

The first run takes a few minutes, and the second one about half an hour. The last line looks for long waves in all sheets. `results/` holds the starts and all curves. [RUNS](../../project/RUNS/README.md) leads to the complete printed output.
