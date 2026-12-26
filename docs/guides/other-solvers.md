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

## 2. Understand the model

- **Units.** Millimetres, newtons and MPa.
- **Thickness.** The sheet is very wide, so it keeps its thickness. Engineers call this plane strain.
- **Repeating cell.** Equations tie the right border to the left one and the upper border to the lower one. Two extra points carry the stretch of the cell. One of them is free, so the cell can become wider. The other one is pressed down.
- **Result.** Divide the force on the pressed point by the width of the cell to get the stress. Divide its movement by the height of the cell to get the strain. The first lines of the file repeat this.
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
