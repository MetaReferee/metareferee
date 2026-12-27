# Can MetaReferee repeat published results?

A referee must first prove that it can reproduce the work of others. This folder holds one program for each published study that is repeated. The recipes for this purpose are called **replicas**. They copy the original test as exactly as possible, and they are never used for a ranking.

| Replica | Published study | State |
| --- | --- | --- |
| R1 | [VideoMetamaterials](https://doi.org/10.1038/s42256-023-00762-x): about 53,000 plastic pixel cells, squeezed by 20% between two plates | The recipe and the program are ready and tested with made-up data, and both crushing engines can run it. The comparison ran on 25 December 2026 on computers of GitHub, first with 50 designs and then with 100 others. The authors see the result first, at least 30 days before we write about it. |
| R2 | [DiffuMeta](https://doi.org/10.1038/s42256-026-01218-8): 23,534 thin smooth walls, one cell squeezed by 30% between two plates | Begun on 25 December 2026. The engine for thin walls can put a cell between plates, and [shell_metamaterials.py](shell_metamaterials.py) has chosen 140 designs by a fixed rule. The paper does not say how the plastic hardens, so 40 designs serve to find this out. The other 100 are the test. |
| R3 | [GraphMetaMat](https://arxiv.org/abs/2408.06300): trusses of 2 × 2 × 2 cells | Not started. The engine for struts can now put a block between plates. The licence of the data still has to be confirmed. |
| R4 | [Wallpaper dataset](https://zenodo.org/records/15849549): perforated rubber sheets, stretched in twelve ways | Begun on 27 December 2026 with [perforated_sheets.py](perforated_sheets.py), which reads the published files. Our engines cannot stretch and shear a cell at the same time yet, so this replica needs a small program of its own. The rubber law itself exists already. |

Published test results of real parts are used as well. The first ones are [rubber sheets with holes](../studies/holes_in_rubber), pressed by a testing machine in 2008.

## Replica R1, step by step

You need a computer with several processor cores, but no graphics card. The program that reads the pictures also needs the package Pillow (`pip install pillow`).

1. The data are in the [archive of ETH Zurich](https://doi.org/10.3929/ethz-b-000629716), and they are free to use under the licence CC BY 4.0. The file `lagrangian.zip` has 9.9 GB. This program takes out only what is needed: one small picture per cell, and the table with the stresses.

   ```bash
   python validation/published_archive.py 20.500.11850/629716 --look lagrangian.zip
   python validation/published_archive.py 20.500.11850/629716 --to data --take lagrangian.zip "*training/gifs/topo/*.gif" "*training/stress_strain_data.csv"
   ```

2. Choose 50 designs. They are spread evenly over the density and over the type of curve, and the choice never looks at our own results. Give the folder `topo` and the table that the first step has saved.

   ```bash
   python validation/video_metamaterials.py pick data/training/gifs/topo data/training/stress_strain_data.csv work
   ```

3. Crush them. Each design takes about a quarter of an hour on one processor core. The program continues where it stopped.

   ```bash
   python validation/video_metamaterials.py run work
   ```

4. Compare the curves. The table `work/report.csv` lists every design, also the failed ones.

   ```bash
   python validation/video_metamaterials.py report work
   ```

**The same steps with one click.** The workflow [published-curves.yml](../.github/workflows/published-curves.yml) does all of this on computers of GitHub, free of charge. It was started for the first time on 25 December 2026, after the owner of the project had agreed.

The gate of Stage 2 was fixed before any result existed: the median curve error is at most 0.08, and four in five designs lie below 0.15. A run that stops too early counts as an error of 1.

## Known differences to the original

| Topic | Original | Replica |
| --- | --- | --- |
| Program | Abaqus 2020, which finds the balance at each step, with some damping | The own engine follows the motion. With `--engine fedoo-crush`, the second engine finds the balance at each step, but it stops as soon as a wall inside the cell reaches a plate. |
| Element size | 0.015 of the cell width, and smaller elements at curved edges | 0.0075 everywhere, because our mesh has one size |
| Symmetric cells | They can buckle to one side, because the mesh is irregular | A tiny flaw takes the place of the irregular mesh: 0.2% of the wall thickness |
| Reported force | The solver mixes the forces at the two ends of each long time step | The recipe repeats this mixture |
| Smooth outline, friction, plates, sides, material, elements with one calculation point | | The same as in the original |
