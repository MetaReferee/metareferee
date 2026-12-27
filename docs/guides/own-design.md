# Test your own design

You can bring a design in almost any form. The program turns it into one common description, checks it, and tests it.

## Which file do you have?

| You have | Command |
| --- | --- |
| Joints and struts from another program | See "Write the file yourself" below |
| A strut graph in a `.npz` file | `metareferee convert graph.npz design.json --density 0.1` |
| A voxel array in a `.npy` file | `metareferee convert part.npy design.json --voxel-mm 0.1` |
| A picture made of 0 and 1 in a `.csv` file | `metareferee convert cells.csv design.json --row 0 --cell-mm 10` |
| The equation of a surface in a `.txt` file, for a thin wall along it | `metareferee convert surfaces.txt design.json --density 0.1` |
| The same, for a lattice that fills one side of the surface | `metareferee convert surfaces.txt design.json --density 0.3 --filled` |
| A closed STL or OBJ mesh of one cell | `metareferee convert part.stl design.json` |

[File formats](../formats.md) describes every option.

## Write the file yourself

A strut design is a short text. This Python program writes a simple cubic lattice:

```python
from metareferee.core.design import Design, cube, struts_from_list

joints = [[0, 0, 0]]  # positions as fractions of the cell
struts = [
    (0, 0, (1, 0, 0)),  # from joint 0 to joint 0 of the next cell along the first direction
    (0, 0, (0, 1, 0)),
    (0, 0, (0, 0, 1)),
]
design = Design("my first lattice", struts_from_list(joints, struts, radius_mm=0.5), cube(10))
design.save("my_lattice.json")
```

## Check it, then test it

```bash
metareferee check my_lattice.json
metareferee score my_lattice.json --html
```

A plane cell can also be crushed. Friction, contact and permanent bending are included:

```bash
metareferee score my_plane_cell.json --track C --quick --html
```

Without `--quick`, this test uses finer meshes and can take hours on a normal computer. It is still marked as experimental. [Crush a plane cell](crush-a-cell.md) explains it step by step.

## What to do when a check fails

| Message | Usual reason | What helps |
| --- | --- | --- |
| The lattice falls into separate parts | Joints on opposite faces are not joined, or struts miss a joint by a little | Give the `shift` of struts that leave the cell |
| Nothing carries the load | The struts lie only in planes across the load | Turn the design, or change `load_direction` |
| Struts end in empty space | A strut has no partner in the next cell | Remove it, or connect it |
| Struts cross without a joint | Two struts pass through each other | Add a joint at the crossing |
| The stated density is wrong | Overlap at the joints was counted differently | Nothing. The calculated value is used. |
| Too thin for the printer | The cell is too small for this printer | The report names the smallest cell that works |

## Compare your design with known ones

A library of known designs shows whether your design is really new:

```python
from metareferee.checks import Library
from metareferee.geometry.library import NAMES, textbook

Library.from_designs([textbook(name, density=0.1) for name in NAMES]).save("known.npz")
```

```bash
metareferee check my_lattice.json --library known.npz
```

The distance is zero for a copy, even if the copy was shifted, mirrored or turned by a quarter.
