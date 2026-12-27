# Printed round 1: who can foresee a real test?

**This round is prepared, but it is not open yet.** It needs a laboratory with a printer and a testing machine. If you have both and would like to take part, please open an [issue](https://github.com/MetaReferee/metareferee/issues). The owner of the project will announce the start and the last day.

Every paper about new lattices shows simulations, and many show one or two real tests that fit them well. But the authors usually know the test before they finish the simulation. Then nobody can tell how good the simulation would have been without this knowledge. This round turns the order around: **everybody predicts first, and only then the laboratory shows its curves.**

## The four parts

![Four printed parts with different patterns between two plates: a honeycomb, a re-entrant honeycomb, an irregular foam, and squares with small holes at their corners.](designs/parts.svg)

Each part is 60 mm wide, 64.06 mm high and 20 mm deep. It has 4 × 4 cells between two solid plates of 2.03 mm, which are printed together with it. No wall is thinner than 1.1 mm. The pattern is the same at every depth. It is random, and it belongs to no published data set.

| File | What it is |
| --- | --- |
| [part_A.stl](designs/part_A.stl), [B](designs/part_B.stl), [C](designs/part_C.stl), [D](designs/part_D.stl) | The parts for the printer, in millimetres. If a cubic centimetre of the plastic weighs one gram, a part weighs between 24 and 28 g. |
| [part_A.dxf](designs/part_A.dxf), [B](designs/part_B.dxf), [C](designs/part_C.dxf), [D](designs/part_D.dxf) | The outlines as closed lines, for simulations |
| [part_A.json](designs/part_A.json), [B](designs/part_B.json), [C](designs/part_C.json), [D](designs/part_D.json) | The same parts in the format of MetaReferee |
| [bar.stl](designs/bar.stl), [block.stl](designs/block.stl) | Two simple bodies that show how the plastic itself behaves when it is pulled and pressed |

## How the round works

1. **The laboratory prints everything** and tests the simple bodies first. It publishes these curves, the weights and the measured thickness of the walls.
2. **The laboratory crushes the parts and tells nobody the result.** It only publishes a *fingerprint* of the file with the curves. This is a long number that a small program calculates from the file. If a single digit in the file changes, the fingerprint changes too. So everybody can check later that nothing was altered.
3. **Everybody who wants to take part predicts the curves** until the last day. Any way is welcome: a simulation, a trained network, a formula, or a good feeling.
4. **The laboratory opens its file,** and the evaluation compares every prediction with the real tests.

## For the laboratory

These are suggestions. If you have to do something in another way, please write it down.

**Printing**

- Choose a plastic that bends for a long time before it breaks. A bar should stretch by at least 5%. Our programs do not simulate cracks, so a brittle plastic would test something else.
- Lay all parts flat on the bed, as they are in the files. The load then acts along the layers and never across them. This is true for the bar and the block as well.
- Fill everything completely (100%), and use the same spool, the same settings and the same day for all bodies.
- Print **five copies of each part** and three of each simple body. Mix the order, so that a slow change of the printer does not hit a single pattern.
- Let everything rest for two days in the room of the testing machine.

**Measuring before the test**

- Weigh each part. The weight shows at once whether the walls are too thick or too thin.
- Measure the thickness of ten walls of each part with a caliper or, better, under a microscope.

**Testing**

- Pull the bars until they break, and press the blocks by 30%. Measure the stretch of the bar on the bar itself and not through the movement of the machine.
- Press each part between two flat steel plates, by 26 mm or until the force becomes too high for the machine. A speed of 2 mm per minute is slow enough for most plastics, and a test takes 13 minutes then. For our reference plastic, the [fast guesser](../../training/fast_guesser) expects between 3 and 8 kN up to 40% compression.
- Press the two steel plates directly against each other once, without a part. This shows how much the machine itself gives way. Subtract this movement from all tests.
- Film each test from the front. A film explains more than a curve.
- Wear eye protection, because pieces can fly off.

**Writing it down**

| File | Columns |
| --- | --- |
| `solid.csv` | `test` (tension or compression), `copy`, `strain`, `stress_MPa`: force divided by the first cross section, and stretch divided by the first length, both as positive numbers |
| `parts.csv` | `part`, `copy`, `weight_g`, `width_mm`, `height_mm`, `depth_mm`, `wall_mm` |
| `curves.csv` | `part`, `copy`, `strain`, `stress_MPa`: movement divided by 64.06 mm, and force divided by 1,200 mm² |

Two commands do the rest:

```bash
python rounds/printed_1/evaluate.py solid solid.csv solid.yaml    # the law of the plastic, for everybody's simulation
python rounds/printed_1/evaluate.py seal curves.csv               # the fingerprint
```

The second command writes a secret line into your file, so that nobody can find your curves by trying many possibilities. Keep this file safe. If it is lost, nobody can prove anything.

## For everybody who predicts

You get the shape of the parts, the curves of the simple bodies and the weights. You hand in one table with the stress at 0%, 0.5%, 1% and so on up to 40% compression. [prediction.csv](prediction.csv) shows the form. The first lines say which program you used and what you had looked at before.

```bash
python rounds/printed_1/evaluate.py check my-prediction.csv
```

Send the table as a pull request or attach it to an issue before the last day. You may hand in several predictions if you say what is different, for example "with the measured thickness of the walls". Please do not change a prediction after you have heard anything about the tests.

**Our own prediction** follows the same rules. It will be public before the file of the laboratory is opened:

```bash
python rounds/printed_1/make.py own solid.yaml A B C D > predictions/metareferee.csv
```

## How the predictions are compared

For each part, the curves of the five copies are averaged. The *distance* tells how far a prediction lies from this average: 0% is perfect, and 100% is as bad as predicting no stress at all. ([evaluate.py](evaluate.py) shows the formula.) If a prediction stops early, the rest counts as zero.

Five equal parts never give five equal curves. So the table also shows how far one copy typically lies from the average of the others. **A prediction that comes as close as this is as good as another real test,** and nobody can ask for more.

```bash
python rounds/printed_1/evaluate.py open curves.csv FINGERPRINT       # is this still the sealed file?
python rounds/printed_1/evaluate.py compare curves.csv predictions/   # the table of the report
```

Everybody who took part sees the complete result 30 days before it is published, and can correct a mistake in the evaluation. All files are published with the report under the licence CC BY 4.0. The laboratory and the participants are named, if they want it.

## What this round can show, and what it cannot

- It shows for the first time how far our own test is from a printed plastic part. Until now, the referee was only compared with [rubber sheets](../../studies/holes_in_rubber) from the literature.
- Four parts and one plastic are a beginning. A good result does not prove that other plastics, metals or lattices in space work as well.
- If all predictions miss the test in the same direction, the reason is probably the printed plastic: its layers, its small holes or the true thickness of its walls. The simple bodies and the weights help to find it.
