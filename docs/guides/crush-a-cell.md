# Crush a plane cell

This guide shows the crushing test, which is the heart of MetaReferee. A plane cell is pressed together until 60% of its height is gone. The program calculates how its walls bend, buckle, touch each other and rub, and how much energy this takes.

You need a little patience. The quick version of the test takes 10 to 30 minutes for a simple cell on a normal computer. The complete version can take hours.

## 1. Get a cell

A square grid is a good start. In the next command, 30% of the space is solid, and the cell is 10 mm wide.

```bash
metareferee textbook square --density 0.3 --cell-mm 10 --out square.json
```

You can also draw a cell yourself. Write a table of 0 (empty) and 1 (solid) into a text file, with all rows of the picture behind each other in one line, separated by commas. Then turn it into a design:

```bash
metareferee convert my_cell.csv my_cell.json --row 0 --cell-mm 10 --full-cell
```

The picture must fit together with its own copies on all sides, because the test repeats the cell in every direction. [Test your own design](own-design.md) shows more ways.

## 2. Start with the quick version

```bash
metareferee score square.json --track C --quick --html
```

The program tells you every 20 seconds how far it is:

```text
A crushing test takes from a few minutes to an hour for each design. You can stop it with Ctrl+C.
Test 1 of square: own engine, at least 4 elements across the thinnest wall.
14.2% of the height is squeezed away, the goal is 60%. Time left: about 9 minutes.
```

At the end, it lists the result:

```text
square: scored  (track C, recipe crush-cell-2d 0.6, experimental)
  Relative density: 0.2794
  Strain reached: 0.6
  Plateau stress: 2.196 MPa
  Energy taken up to 50% strain: 1.381 MJ/m³
  First peak: 6.814 MPa
  Strain at the first peak: 0.01865
  First peak / plateau: 3.103
  ...
```

The page in the folder `cards` also shows the curve and the shape of the cell.

## 3. Read the numbers

| Number | What it means | In this example |
| --- | --- | --- |
| **First peak** | The stress at which the walls give way for the first time | High: straight walls stand along the load and buckle suddenly |
| **Plateau stress** | The average stress between 20% and 40% strain, while the cell folds | Three times lower than the peak |
| **First peak / plateau** | How uneven the test is. A good energy absorber has a value near 1. | 3.1, which is a poor value: the part would first pass on a hard blow |
| **Energy taken up to 50% strain** | The area below the curve. This is the energy that one cubic metre of the cell takes in. | 1.381 megajoule |

The strain is the share of the height that is squeezed away. The stress is the force divided by the area of the whole cell, not only of its walls.

### Is the tested block large enough?

The test presses a block of 2 × 2 cells together. Some cells need more company to show their weakest pattern. The card of the square grid therefore ends with this note:

```text
note: A large part may be weaker than this card says. Its walls would begin to buckle at 5.64 MPa, in a pattern
that repeats only after 1 × 8 cells or more (sideways × along the load). The tested block of 2 × 2 cells cannot
show this pattern and begins to buckle at 8.31 MPa.
```

In this pattern, whole columns of cells lean to and fro in a long wave. A part with many rows can do this, and the small block cannot. So the numbers on the card are too high for a large part. A honeycomb gets no such note, because its first pattern repeats after a single cell. The study [rules_matter](../../studies/rules_matter) shows how much the number of cells can matter.

## 4. Ask for a second opinion

The quick version uses a coarse mesh and only one program, so it is never valid for a comparison. The complete test repeats the calculation with a finer mesh and then with a second, separately written program:

```bash
pip install "./plugins/metareferee-engine-fedoo[solver]"
metareferee score square.json --track C --html
```

This can take hours. If the meshes or the two programs differ by more than 10%, the card says "unresolved" and gives the reason. This is not a mistake. It means that nobody should trust a single number for this cell.

This is the page of a complete card. The solid line comes from the own engine, and the dashed line comes from the second one. [More finished cards](../../examples/cards) are in the folder of examples.

<img src="../pictures/card_honeycomb.png" width="640" alt="The card of a honeycomb with the verdict scored, a picture of the cell, and a diagram of stress against strain up to 60%. The curves of both engines lie nearly on top of each other. A table below lists plateau stress, energy and first peak.">

These are the most frequent reasons for "unresolved":

| Reason on the card | What it means | What you can do |
| --- | --- | --- |
| A coarser mesh changes the curve | Even the finest mesh is not fine enough | Nothing at present. Such cells need more computing time than the recipe allows. |
| The two engines disagree | The cell probably has several ways to fold, and tiny differences decide which one it takes | Look at both curves on the page. The part up to the first difference can still be useful. |
| The cell snapped to a new shape | The cell flips over like a bent ruler, and the movement lasts for more than a tenth of the test. A shorter snap is only a note on the card. | Use the numbers before the snap |
| The thinnest wall is only … elements thick | Some wall is very thin compared with the cell | Make this wall thicker |

## 5. Try rubber instead of plastic

The recipe knows three materials. The standard one is a hard plastic that bends for good. The second one is a rubber that would spring back, and the third one is stainless steel from a laser printer (`house-steel-1`). The best cell for it is a sheet with round holes:

```bash
metareferee textbook holes --density 0.41 --cell-mm 10 --out holes.json
metareferee score holes.json --track C --quick --material house-rubber-1
```

At first, all holes become a little flatter. At about 3% strain, the sheet suddenly changes its pattern: every second hole becomes flat, and its neighbours stand upright. From then on, the stress hardly rises any more. This change was measured on a testing machine, and [a study](../../studies/holes_in_rubber) shows how well our test repeats it.

The test of a rubber cell takes about three times longer than that of a plastic one, because rubber walls need more time to bend.

## 6. Show it to others

This program makes an animation like the one on the front page:

```bash
pip install matplotlib
python examples/crushing_film.py square 0.3 square.gif --block 1 --strain 0.3
```

With `holes 0.41 holes.gif --material house-rubber-1 --strain 0.2`, it shows how the rubber sheet changes its pattern.

## Good to know

- The test works for plane cells only. Lattices in space come later.
- All rules of the test are fixed in one file, the recipe [crush-cell-2d](../../src/metareferee/data/recipes/crush-cell-2d.yaml). [How the test works](../design.md) explains them in plain English.
- The result is a simulation. It says nothing about the safety of a real part.
