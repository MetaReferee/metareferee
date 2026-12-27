# Solver round 1: one part, many programs

**This round is prepared, but it is not open yet.** The owner of the project will announce the start and the last day for answers. You can already look at the parts and try the files.

Many programs can calculate what happens when a lattice is crushed: Abaqus, LS-DYNA, Ansys, COMSOL, CalculiX, programs of universities, and our own ones. Each of them has its own elements, its own contact and its own way through time. How far do their answers lie apart if everybody calculates the same part? We would like to find out together with you.

**Nobody can win or lose.** The result of the round is not a ranking. It is one number that every author of a paper can use: how much of a simulated crushing curve depends on the program and on the person who runs it.

## The four parts

![Four sheets with different patterns between two plates: a honeycomb, a re-entrant honeycomb, an irregular foam, and a pattern of twisted squares.](designs/parts.svg)

Each part is a sheet that consists of 3 × 3 cells. It is 30 mm high and 30 mm wide. In the files, there are 6.25 mm of free space on its left and on its right side, because the part can become wider. The patterns are random, and they belong to no published data set.

| File | What it is |
| --- | --- |
| [part_A.dxf](designs/part_A.dxf), [B](designs/part_B.dxf), [C](designs/part_C.dxf), [D](designs/part_D.dxf) | The outlines as closed lines in millimetres. Nearly every simulation program reads this format. |
| [part_A.json](designs/part_A.json), [B](designs/part_B.json), [C](designs/part_C.json), [D](designs/part_D.json) | The same parts in the format of MetaReferee |

Ready-made meshes for Abaqus, CalculiX and LS-DYNA are too large for this page. One command makes them:

```bash
python rounds/solvers_1/make.py meshes my_folder --across 6    # six elements across the thinnest wall
```

You may use these meshes, or make your own one. Please tell us which. If everybody used the same mesh, a part of the differences would stay hidden.

## The task

1. **The part stands between two flat, rigid plates.** Everything that touches a plate at the start is glued to it.
2. **The lower plate stands still. The upper plate moves down by 12 mm,** which is 40% of the height. It moves so slowly that speed does not matter. If your program calculates with motion, its energy of motion should stay below 1% of the work.
3. **The sheet is very wide,** so it keeps its thickness (engineers call this *plane strain*). Count the force for a sheet that is 1 mm thick.
4. **Walls can touch each other and the plates.** They slide with a friction of 0.4. Do not leave this out: it decides about the second half of the curve.
5. **Add no flaw.** Use the outline as it is.

### The solid

A hard plastic that springs back up to a stress of about 41 MPa and then bends for good. Its stiffness is 2,306 MPa and its Poisson's ratio 0.35. The table holds the true stress (force divided by the present area) and the plastic strain. Behind the last row, the stress stays at 83 MPa. There is no damage, and speed and temperature have no influence.

| True stress (MPa) | Plastic strain |
| --- | --- |
| 40.62 | 0 |
| 45.24 | 0.001133 |
| 52.62 | 0.004183 |
| 58.00 | 0.0080645 |
| 61.87 | 0.012557 |
| 65.81 | 0.020035 |
| 69.19 | 0.030689 |
| 71.06 | 0.038873 |
| 72.61 | 0.047114 |
| 73.54 | 0.052610 |
| 74.82 | 0.06083 |
| 76.74 | 0.074477 |
| 78.46 | 0.08799 |
| 81.58 | 0.11457 |
| 83.00 | 0.1276 |

## What you send

One table with the stress at 0%, 0.5%, 1% and so on up to 40% compression. The **stress** is the force on the upper plate in newtons, divided by 30 mm² (30 mm of width and 1 mm of thickness). The **compression** is the way of the upper plate, divided by 30 mm. If a run stops early, send the curve up to this point. You can also send only some of the parts.

[template.csv](template.csv) shows the form. The first lines describe your program, your elements and how you treated contact. Check your file before you send it:

```bash
python rounds/solvers_1/evaluate.py --check my-answer.csv
```

Send it as a pull request that adds your file to the folder `results`, or attach it to an [issue](https://github.com/MetaReferee/metareferee/issues). By sending it, you agree that it may be published under the licence CC BY 4.0. You can stay anonymous: write "anonymous" behind "who".

**Please calculate first and compare later.** The program of the referee is open, so everybody can ask it for its own answer. If you look at it before you have finished, your answer is worth less.

## What happens with the answers

For each part, we take the middle of all curves at each strain (the median) and measure how far every answer lies from it. [evaluate.py](evaluate.py) does this, and anybody can repeat it.

1. Everybody who took part sees the complete result 30 days before it is published, and can correct a mistake or withdraw.
2. The report says how far the answers lie apart, where in the curve this happens, and which choices explain it: the size of the elements, the contact, or the way through time.
3. No program is called good or bad. One answer says as much about the person and the settings as about the program.
4. Everybody who took part is named in the report, if they want it. The owner of the project will say before the start who can become a co-author.

The names of the programs belong to their owners, who have nothing to do with this round.
