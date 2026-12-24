# The first crushing trial

Before the real engine was written, a small C program tested whether a careful program of a few hundred lines can crush a cell in a believable way. It is kept here for two reasons. Its curves are a reference for the real engine, and its code shares nothing with it.

| File | Contents |
| --- | --- |
| `explicit2d.c` | The simulation program |
| `crush2d.py` | Makes random plastic cells, starts the program and reports the curve |
| `curves/` | One table per run: strain, stress and energies |
| `index.csv` | Settings, command and main figures of every run |

```bash
cd verification/crushing_trial
python crush2d.py --seed 0 --quarter 16      # a small cell, a few seconds
python crush2d.py --seed 0                   # a full-size cell, a few minutes on one processor core
```

The program is compiled on first use, which needs the free compiler gcc. NumPy and SciPy are needed as well.

The files `cell*_fedoo.csv` were calculated with [fedoo](https://github.com/3MAH/fedoo), a separate program by other authors.

## What this program cannot do

- It handles only plane cells made of square pixels, with one plastic material.
- It holds the average sideways strain at zero.
- Its elements can turn inside out at large strain. The real engine has a guard against this.

## Credits

The hardening table and the recipe for random cells follow the public script of J.-H. Bastek and D. M. Kochmann ([VideoMetamaterials](https://github.com/jhbastek/VideoMetamaterials), MIT licence, copyright 2023 Jan-Hendrik Bastek). This program is a new implementation and not their simulation.
