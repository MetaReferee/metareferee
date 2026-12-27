# Your first score in ten minutes

This guide takes you from an empty folder to a finished card. You do not need any knowledge of simulation, and you do not need a graphics card.

## 1. Install the program

You need Python 3.12 or newer. Type these lines into a terminal:

```bash
git clone https://github.com/MetaReferee/metareferee
cd metareferee
pip install .
```

Now ask the program to test itself. It calculates several cases whose exact answers are known.

```bash
metareferee selftest
```

The last line must be "All reference cases pass."

## 2. Get a design

We use a lattice from the textbook, the octet lattice. Its struts connect the corners of a cube with the middles of its faces. The next command writes it into a file. A tenth of the space is solid, and the cell is 10 mm wide.

```bash
metareferee textbook octet --density 0.1 --cell-mm 10 --out octet.json
```

`metareferee textbook list` shows all lattices that are built in.

## 3. Check the design

```bash
metareferee check octet.json --printer resin-desktop-assumed
```

The program lists what it found:

```text
octet: can be tested  (sha256:241bd1f86145...)
  ok      connected: Everything is one single piece when the cell is repeated.
  ok      carries load: The solid runs through the cell along the load.
  ...
  warning overhang: The longest unsupported bridge is 5.56 mm and the printer spans 5 mm.
```

A line with "ok" is a passed check. A "warning" is something that you should know, but the design can still be tested. "FAIL" means that a test makes no sense, for example because the lattice falls apart. The printer is a made-up one with typical values, which is why its name ends with "assumed".

## 4. Test the design

```bash
metareferee score octet.json --html
```

This takes about a minute. The program calculates the stiffness in two different ways and compares them:

```text
octet: scored  (track L, recipe stiffness 0.2, experimental)
  Method: cubes
  Relative density: 0.08589
  Lowest stiffness: 0.01295 MPa
  Highest stiffness: 0.02221 MPa
  Average stiffness: 0.018 MPa
  ...
  Share of the theoretical limit: 0.4019
  uncertainty, numerical uncertainty of the main result: 6.0%
```

## 5. Read the card

The folder `cards` now holds three kinds of files. Open the one that ends with `.html` in your web browser. It is the card.

| On the card | What it means |
| --- | --- |
| **scored** | The design passed all checks, and the result is precise enough. The other verdicts are "rejected", "unresolved" and "failed". |
| **Average stiffness: 0.018 MPa** | The solid material counts as 1 MPa. The lattice therefore has 1.8% of the stiffness of the solid. |
| **Relative density: 0.0859** | Only 8.6% of the space is solid. We asked for 10%, but struts overlap at their joints, and the overlap counts only once here. |
| **Share of the theoretical limit: 0.40** | No material with this weight and equal stiffness in all directions can be more than 2.5 times stiffer. |
| **Numerical uncertainty: 6%** | The calculation may be wrong by about this much, because the lattice was built from small cubes. |

Two lattices whose stiffness differs by less than their uncertainties should be called equal.

## 6. Prove that the card is honest

```bash
metareferee card cards/ID.card.json
metareferee rerun cards/ID.card.json octet.json
```

Replace `ID` with the name of your file. The first command shows that nobody has changed the card. The second one repeats the whole test and compares every number.

## Where to go next

- [Test your own design](own-design.md)
- [Crush a plane cell](crush-a-cell.md)
- [Compare methods that create designs](compare-methods.md)
- [Turn a measured test into energy figures](measured-curve.md)
- [Connect another solver](add-a-solver.md)
- [Add a new kind of test](add-a-track.md)
