# Repeat a test in your own solver

You do not have to trust our crushing engine. This guide shows how to calculate the same cell with another program, for example Abaqus, LS-DYNA or the free solver CalculiX. The file that you get holds the same mesh, the same starting flaw, the same material and the same loading, so you do not have to draw anything again.

## 1. Write the file

```bash
metareferee textbook honeycomb --density 0.3 --cell-mm 10 --out honeycomb.json
metareferee export honeycomb.json --to abaqus --cells 1 --out honeycomb.inp
```

| Format | Program | What we know about it |
| --- | --- | --- |
| `calculix` | [CalculiX](http://www.calculix.de), free | We calculate cells with it and compare the results, see below. |
| `abaqus` | Abaqus/Standard | It uses the same words as the file for CalculiX. We do not own Abaqus, so please tell us if something has to be changed. |
| `lsdyna` | LS-DYNA | Only for a part between two plates. We could never try it. |

These names belong to their owners, who have nothing to do with this project.

A lattice in space can be written for CalculiX only:

```bash
metareferee textbook octet --density 0.2 --cell-mm 10 --out octet.json
metareferee export octet.json --to calculix --cells 1 --out octet.inp
ccx octet    # starts CalculiX, which reads octet.inp
```

Struts and thick parts become small bricks, and a smooth wall such as a gyroid becomes one layer of wedges. Begin with a single cell. A block of 2 × 2 × 2 cells has eight times as many elements, and CalculiX needs far more than eight times as long for it.

## 2. Understand the model

- **Units.** Millimetres, newtons and MPa.
- **Thickness.** The sheet is very wide, so it keeps its thickness. Engineers call this plane strain.
- **Repeating cell.** (For a lattice in space, see below.) Equations tie the right border to the left one and the upper border to the lower one. Two extra points carry the stretch of the cell. One of them is free, so the cell can become wider. The other one is pressed down.
- **Result.** Divide the force on the pressed point by the width of the cell to get the stress. Divide its movement by the height of the cell to get the strain. The first lines of the file repeat this.
- **In space,** a single extra point carries the stretch of the block in all three directions. Its third direction is pressed down. The stress is the sum of all forces on the set of points `UP`, divided by the width and the depth of the block.
- **Starting flaw.** The nodes are already moved a little, exactly as in our test. Do not add another flaw.

**One limit is important.** In a repeating cell, a wall cannot touch the copy of another wall across the border. Our engine knows this contact, and the exported file does not. So compare the curves only until the first walls touch. For a comparison of the whole test, use `--support plates` with a design that has empty space on its left and right side.

## 3. Compare the curves

Calculate the same cell with the referee, and compare the stress at the same strains. The error between two curves is explained in [section 16 of the design document](../design.md#16-measurements).

A small difference is normal. Use smaller elements in both programs, for example `--across 8`, and see whether the curves come closer together. If they do not, please open an issue with your file. A real difference between two solvers is a finding, not a nuisance.

## What we found with CalculiX

The program [verification/third_solver.py](../../verification/third_solver.py) compares both programs for textbook cells and random cells. CalculiX calculates in another way: with bricks instead of plane elements, and without any speed. The kind of brick matters a lot:

| Brick | What we saw |
| --- | --- |
| `C3D8`, the simplest one | Too stiff when a thin wall bends and yields. In one random cell, its stress was up to 24% too high. |
| `C3D8I`, a simple brick that can bend | Right at the beginning. When the solid is squeezed a lot, it gives way too early: in a square lattice, the stress fell to almost half of the right value. |
| `C3D20R`, with a node in the middle of each side | In the same square lattice, it agrees with our own engine within 1% up to 18% strain. Our files ask for this one. |

With these bricks, we compared 14 cases of hard plastic. The curves are 0.2% to 3.6% apart, measured with the [curve error](../design.md#16-measurements). In most cases, our own engine is slightly stiffer.

| Cell | Block | Compared until this strain | Distance between the curves | Highest stress, CalculiX and own engine |
| --- | --- | --- | --- | --- |
| Honeycomb, 30% solid | 1 × 1 | 23.5% | 0.4% | 4.31 and 4.33 MPa |
| Random cell 101 | 1 × 1 | 15.9% | 0.9% | 22.5 and 22.5 MPa |
| Random cell 102 | 1 × 1 | 7.5% | 0.4% | 16.6 and 16.8 MPa |
| Random cell 103 | 1 × 1 | 5.7% | 1.3% | 7.04 and 7.02 MPa |
| Random cell 105 | 1 × 1 | 10.2% | 2.0% | 24.4 and 25.2 MPa |
| Random cell 106 | 1 × 1 | 9.1% | 2.6% | 10.6 and 10.8 MPa |
| Re-entrant honeycomb, 30% solid | 1 × 1 | 25.0% | 2.1% | 1.87 and 1.9 MPa |
| Square lattice, 30% solid | 1 × 1 | 18.1% | 0.2% | 10.7 and 10.8 MPa |
| Triangular lattice, 30% solid | 1 × 1 | 25.0% | 3.3% | 5.17 and 5.31 MPa |
| Honeycomb, 30% solid | 2 × 2 | 25.0% | 0.6% | 4.45 and 4.47 MPa |
| Random cell 101 | 2 × 2 | 11.3% | 0.4% | 18.1 and 18.3 MPa |
| Random cell 108 | 2 × 2 | 12.0% | 2.1% | 0.204 and 0.215 MPa |
| Re-entrant honeycomb, 15% solid | 2 × 2 | 20.0% | 3.6% | 0.218 and 0.225 MPa |
| Square lattice, 30% solid | 2 × 2 | 25.0% | 0.6% | 6.48 and 6.39 MPa |

**Random cell 108 was far off at first.** As a block of 2 × 2 cells, it buckles slowly and softly, and our own test was too fast for that: its first peak was twice as high as in CalculiX, and the curves were 34% apart. This finding led to a new rule: [a test that is too fast is repeated more slowly](../design.md#when-the-normal-speed-is-too-high). For this block, the program now takes 20 times as long, and the distance is 2.1%.

The comparison ends when the first walls touch, because the file does not know that walls can touch each other. All curves are in [verification/third_solver_lines.txt](../../verification/third_solver_lines.txt).

### A lattice in space

**Thin smooth walls.** A gyroid and its relatives consist of one thin wall. Our engine covers this wall with flat triangles. CalculiX fills it with small wedges that know how thick the wall is. Both programs pressed one cell of four such lattices together by 25%. No walls touch each other up to there.

| Lattice | Distance between the curves | The same with our old mesh | Highest stress, CalculiX and own engine |
| --- | --- | --- | --- |
| Schwarz P surface, 10% solid | 3.1% | 4.4% | 1.83 and 1.78 MPa |
| Gyroid, 10% solid | 2.8% | 12.5% | 2.7 and 2.67 MPa |
| Diamond surface, 10% solid | 5.3% | 11.3% | 3.05 and 3.11 MPa |
| Gyroid, 20% solid | 5.4% | 6.8% | 6.75 and 6.38 MPa |

**This comparison showed a weak point of our own engine.** The official triangles were twice as large as the wall is thick. Such large triangles cannot show the sharp folds of a crushed wall. They smear them out, and then the stress behind the first peak is too low. With smaller triangles, our curves rise towards those of CalculiX:

![Four small diagrams, one for each lattice: stress over the share of the height that is gone. Our curves rise when the triangles become smaller. With triangles as large as the wall is thick, they lie close to the dashed curve of CalculiX.](../pictures/thin_wall_mesh.png)

So the triangles are now as large as the wall is thick (recipe `crush-shells-3d` 0.4). CalculiX depends much less on its mesh: with twice as many wedges, its curves for the Schwarz P surface and for the denser gyroid changed by 0.5% and 1.1%. The program of this test is [thin_wall_mesh.py](../../verification/thin_wall_mesh.py), and all curves are in [third_solver_space_lines.txt](../../verification/third_solver_space_lines.txt).

**Struts in space.** Here we went one step further, because two programs can share the same weakness if they use the same mesh. A separate program, Gmsh, drew eight lattices exactly: round struts with sharp corners where they meet. It filled them with curved tetrahedra, and CalculiX crushed this model by 25%. Our own engine filled the same lattices with small bricks, five across each strut, as in the official test.

| Lattice, solid counted without overlaps | Compared until | Distance between the curves | Energy of our bricks, compared with the exact struts |
| --- | --- | --- | --- |
| Body-centred, 10% | 25.0% strain | 0.2% | 0.0% |
| Body-centred, 20% | 25.0% strain | 0.4% | 0.0% |
| Kelvin, 10% | 24.1% strain | 2.1% | +1.8% |
| Kelvin, 20% | 21.6% strain | 4.0% | +3.3% |
| Octet, 10% | 3.2% strain | 0.4% | +0.4% |
| Octet, 20% | 6.3% strain | 0.3% | −0.2% |
| Simple cubic, 10% | 6.3% strain | 0.6% | +0.6% |
| Simple cubic, 20% | 12.6% strain | 0.6% | +0.6% |

The comparison ends when the first struts touch each other. In the octet and the simple cubic lattice, it ends earlier. Their struts can buckle, and the exact model cannot show this: it is only an eighth of a cell with mirrors around it, and a mirror keeps an upright strut straight. So these lattices are compared up to 60% of the strain at which they would buckle.

**This comparison showed another weak point of our own engine.** The old bricks filled the sharp corners between the struts with a little extra material. This made each strut shorter, and a short strut bends much less. The first stiffness of a body-centred lattice was 12% too high with four bricks across a strut, and even eight bricks did not cure it. The bricks now follow the true surface ([how](../design.md#thick-lattices-and-voxels-in-space)). With four bricks across, the distances in the table are 0.7% to 3.7%, and with three bricks up to 9.0%. The program is [exact_struts.py](../../verification/exact_struts.py), and all curves are in [exact_struts_lines.txt](../../verification/exact_struts_lines.txt).

**Thick smooth walls.** If a smooth wall is thick, our engine fills it with small bricks, just like thick struts. CalculiX got its own bricks. They are fewer, but each one has twenty nodes and can bend. Both programs pressed one cell by 25%, and no walls touch each other up to there.

| Lattice | Bricks of CalculiX across the wall | Compared until | Distance between the curves | Highest stress up to there, CalculiX and own engine |
| --- | --- | --- | --- | --- |
| Schwarz P surface, 30% solid | 3 | 25% strain | 2.9% | 9.21 and 9.47 MPa |
| Schwarz P surface, 30% solid | 4 | 25% strain | 2.3% | 9.26 and 9.47 MPa |
| Gyroid, 30% solid | 3 | 25% strain | 1.5% | 10.70 and 10.85 MPa |
| Gyroid, 30% solid | 4 | 4.5% strain | 1.3% | 8.19 and 8.29 MPa |

The last calculation reached its time limit after five hours. With more bricks, CalculiX comes a little closer to our curve. All curves are in [third_solver_space_lines.txt](../../verification/third_solver_space_lines.txt).
