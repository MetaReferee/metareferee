# Turn a measured test into energy figures

You pressed a printed lattice together in a testing machine. This guide turns the table of the machine into figures that can be compared with other tests and with simulations.

## 1. Prepare the table

Save the data as a text file with one header line. Two columns are enough:

```text
displacement_mm,force_N
0.000,0.0
0.075,9.0
0.150,18.0
```

Commas, semicolons and tabs work, and so does a decimal comma. Compression may be positive or negative. Keep only the part in which the sample is pressed together, without unloading.

## 2. Calculate the figures

```bash
metareferee curve test.csv --height-mm 30 --area-mm2 900
```

The height and the area are those of the whole sample before the test, including the empty space. The answer looks like this:

```text
test.csv: 141 points up to a strain of 0.700
  Plateau stress: 0.2 MPa
  End of the plateau: 0.5366
  Energy taken up to the end of the plateau: 0.104 MJ/m³
  Energy taken up to 50% strain: 0.09534 MJ/m³
  Efficiency: 0.7458
  First peak: not reached
```

| Figure | Meaning |
| --- | --- |
| Plateau stress | Average stress between 20% and 40% strain |
| End of the plateau | Strain at which the holes have closed and the stress rises steeply |
| Energy taken | Area under the curve. One MJ/m³ is one joule per cubic centimetre. |
| Efficiency | 1 would be a perfectly level stress until the end |
| First peak | Highest stress before the first real drop. "Not reached" means that the stress never dropped by 2% or more. |

Some curves have no level part, or their holes close before 40% strain. The program then says so. Use "End of the plateau, from efficiency" in such cases.

## 3. Two traps

- **The machine is not perfectly stiff.** Part of the measured movement is the machine and not the sample, which makes the sample look too soft at the beginning. If you know the stiffness of your machine, add `--machine-n-per-mm 50000`, for example.
- **One sample is not enough.** Print at least three, better five. Differences between equal samples are often larger than differences between two similar designs.

## 4. Compare two curves

```bash
metareferee compare simulation.csv test.csv
```

Both files need the columns `strain` and `stress_MPa`. A curve error of 0 is a perfect match, and 1 is as bad as predicting no stress at all. The shape error is what remains after the best scaling. A small shape error with a large curve error usually means that the shape of the lattice is right, but the stiffness of the material is not.
