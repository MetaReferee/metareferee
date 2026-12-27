# File formats

This page shows every file that MetaReferee can read or write, with a small example of each. The examples are tested automatically, so you can copy them. The complete rules are in the folder [src/metareferee/schemas](../src/metareferee/schemas).

Three rules hold everywhere:

- Lengths are in millimetres, stresses in megapascals (MPa) and forces in newtons. The unit is part of the field name, as in `cell_mm`.
- A file that can run code when it is opened is never opened. This concerns Python's pickle files (`.pkl`, `.pt`, `.pth`, `.joblib`) and arrays of Python objects.
- Extra fields are refused, so that a spelling mistake is found at once and not ignored.

## Files that you may bring

| Your design | File | What you must add | Example |
| --- | --- | --- | --- |
| Anything, in our own format | `.json` | Nothing | `metareferee check design.json` |
| Struts as a graph | `.npz` | A density or a strut radius, because these files hold no thickness | `metareferee check graph.npz --density 0.1` |
| Voxels or pixels | `.npy`, `.npz` | The edge length of one cube | `metareferee check part.npy --voxel-mm 0.1` |
| Many pixel cells in one table | `.csv` | The line, counted from 0 | `metareferee check cells.csv --row 5` |
| Walls along a surface equation | `.txt` | A density or a wall thickness | `metareferee check surfaces.txt --line 0 --density 0.1` |
| One filled side of a surface equation | `.txt` | `--filled`, and a density if you want to change it | `metareferee check surfaces.txt --line 0 --density 0.3 --filled` |
| A triangle mesh | `.stl`, `.obj` | The size of one length unit, if it is not a millimetre | `metareferee check part.stl --unit-mm 1` |

`metareferee convert` turns any of these files into our own format, which stores the thickness and the cell size as well:

```bash
metareferee convert graph.npz design.json --density 0.1
```

Some details are worth knowing:

- **Struts as a graph.** The arrays are `frac_coords` (nodes as fractions of the cell), `edge_index` (two rows with the numbers of the start and end nodes), `lengths` and `angles` (edges and angles of the cell). A node on a face is usually listed again on the opposite face. Such nodes are joined automatically.
- **Density of struts.** It is the summed volume of all struts divided by the volume of the cell. Struts overlap at their joints, and this is not corrected. The true share of solid is therefore a little smaller, for example 0.087 instead of 0.100.
- **Pixel tables.** One line holds one flat picture made of 0 (empty) and 1 (solid). By default, the picture is taken as one quarter of the cell and mirrored twice, as in the VideoMetamaterials dataset. Add `--full-cell` if it holds the whole cell.
- **Voxels.** The first index runs along the first repeat direction.
- **Equations.** One line holds one equation in `x`, `y` and `z`, for example `sin(x)*cos(y) + sin(y)*cos(z) + sin(z)*cos(x)`. One cell is one full turn (2π) of each variable. Only `sin`, `cos`, numbers, `+`, `-`, `*` and brackets are understood, so write a square as a product. Nothing is ever run as a program.
- **Meshes.** The surface must be closed. The outer box of the part is taken as its cell.

## A design (`metareferee/design/1`)

A design is one JSON file. This one is a cube with one joint and three struts that lead to the joints of the neighbouring cells:

```json
{
  "schema": "metareferee/design/1",
  "name": "simple cubic",
  "kind": "struts",
  "cell_mm": [[10, 0, 0], [0, 10, 0], [0, 0, 10]],
  "nodes_fraction": [[0, 0, 0]],
  "struts": [
    {"from": 0, "to": 0, "shift": [1, 0, 0], "radius_mm": 0.5},
    {"from": 0, "to": 0, "shift": [0, 1, 0], "radius_mm": 0.5},
    {"from": 0, "to": 0, "shift": [0, 0, 1], "radius_mm": 0.5}
  ]
}
```

| Field | Meaning |
| --- | --- |
| `kind` | `struts`, `pixels`, `voxels`, `surface`, `region` or `mesh` |
| `cell_mm` | The two or three repeat directions, one per row |
| `nodes_fraction` | Joints as fractions of the cell. 0 and 1 are the same place in neighbouring cells. |
| `shift` | The strut ends at the joint `to` of the cell that lies this many cells further |
| `periodic` | Optional. For each direction: does the cell repeat? Everything repeats if you say nothing. |
| `load_direction` | Optional. The direction in which the part is pressed. By default it is the last axis. |
| `stated` | Optional. Values that somebody claims, such as `{"relative_density": 0.1}`. They are compared, never trusted. |
| `origin` | Optional. Where the design comes from: `method`, `version`, `source`, `licence`, `target`, `tries` |

A plane cell has two repeat directions. A wall along a surface needs only an equation and a thickness:

```json
{
  "schema": "metareferee/design/1",
  "name": "gyroid wall",
  "kind": "surface",
  "cell_mm": [[10, 0, 0], [0, 10, 0], [0, 0, 10]],
  "equation": "sin(x)*cos(y) + sin(y)*cos(z) + sin(z)*cos(x)",
  "wall_mm": 0.32,
  "stated": {"relative_density": 0.1},
  "origin": {"method": "textbook"}
}
```

A surface divides the space into two parts. Many printed lattices fill one of them completely. Papers call this a solid network, a skeletal or a strut-based lattice. Such a design is solid wherever its equation is greater than zero, so the last number sets how much solid there is:

```json
{
  "schema": "metareferee/design/1",
  "name": "gyroid with one filled side",
  "kind": "region",
  "cell_mm": [[10, 0, 0], [0, 10, 0], [0, 0, 10]],
  "equation": "sin(x)*cos(y) + sin(y)*cos(z) + sin(z)*cos(x) - 0.6135",
  "stated": {"relative_density": 0.3}
}
```

Pixels, voxels and meshes hold large arrays. They are packed into text: the numbers are compressed with zlib and written in base64. The easiest way to make such a file is `metareferee convert`.

## A recipe (`metareferee/recipe/1`)

A recipe fixes everything about a virtual test. The built-in recipes are in [src/metareferee/data/recipes](../src/metareferee/data/recipes). `metareferee score design.json --recipe my_recipe.yaml` uses your own one. Its fingerprint appears on every card, so nobody can mistake it for the official recipe.

```yaml
schema: metareferee/recipe/1
name: my-coarse-stiffness
track: L
version: "0.1"
status: experimental
test: stiffness
materials: [unit-elastic]
settings:
  struts: {beams: shear-flexible, slender_if_longer_than: 5, expected_error: 1.1}
  grid:
    solid: {quick: 24, check: 24, standard: 32, finest: 48}
    plane: {quick: 64, check: 64, standard: 96, finest: 128}
    finest_above: 0.05
    least_share: 0.2
    tolerance: 1.0e-7
    expected_error: {struts: 0.5, surface: 0.15, mesh: 0.5}
quality_limits:
  numerical: 0.10
```

## A material (`metareferee/material/1`)

There are three laws. `elastic` needs `youngs_MPa` and `poisson`. `plastic` also needs `hardening`, a list of pairs of true stress and plastic strain. `rubber` needs `c1_MPa`, `c2_MPa` and `bulk_MPa`. Every material must name its source.

```yaml
schema: metareferee/material/1
name: my-plastic
law: plastic
youngs_MPa: 2000.0
poisson: 0.35
hardening:
  - [40.0, 0.0]
  - [55.0, 0.05]
  - [60.0, 0.15]
valid_strain: 0.15
source: Example values for this page, not a real material
licence: CC0-1.0
```

## A printer (`metareferee/printer/1`)

```yaml
schema: metareferee/printer/1
name: my-printer
process: resin printer
assumed: true
source: Example values for this page, not a measurement
smallest_strut_mm: 0.4
smallest_wall_mm: 0.4
smallest_gap_mm: 0.5
steepest_overhang_deg: 45.0
longest_bridge_mm: 5.0
needs_open_pockets: true
```

`assumed: true` tells everybody that the numbers were not measured. Every report repeats this.

## A target (`metareferee/target/1`)

A target is a curve or a stiffness that somebody wants. It is used to compare methods that design lattices.

```yaml
schema: metareferee/target/1
name: level-stress
track: T
public: true
strain: [0.0, 0.05, 0.10, 0.20, 0.30]
stress_MPa: [0.0, 1.0, 1.0, 1.0, 1.0]
source: Example for this page
```

## A set of target curves (`metareferee/target-set/1`)

Track T needs many wanted curves at once. All curves of a set belong to the same strains, the same material and the same test, so these are written only once. `kind` is `cell` for the curve of a real design, which can therefore be reached, and `wish` for a curve that somebody drew.

```json
{
  "schema": "metareferee/target-set/1",
  "name": "two-examples",
  "track": "T",
  "public": true,
  "recipe": "crush-cell-2d",
  "recipe_version": "0.7",
  "material": "house-plastic-1",
  "strain": [0, 0.1, 0.2, 0.3, 0.4],
  "targets": [
    {"name": "flat", "kind": "wish", "stress_MPa": [0, 5, 5, 5, 5]},
    {"name": "rising", "kind": "wish", "stress_MPa": [0, 2, 4, 6, 8]}
  ]
}
```

A folder with designs for such a set, and the file `submission.json` inside it, are explained in the guide [Submit a method](guides/submit-a-method.md).

## A set of cells for predictions (`metareferee/prediction-set/1`)

Track P asks a program for the crushing curves of cells that it has never seen. A set holds the picture of each cell, packed in the same way as the pictures of [designs](#a-design-metarefereedesign1), and its official curve. All curves belong to the same strains, material and test. You do not need to unpack the pictures yourself, because `metareferee prediction pictures predict-2d-dev pictures.npz` writes them as an ordinary table.

## Predicted curves (`metareferee/predictions/1`)

The answer of a program for such a set. `low_MPa` and `high_MPa` are optional. They are the range in which the whole real curve should lie, and `stated_share` says how often the program expects that. The guide [Predict a curve](guides/predict-a-curve.md) explains the score. In this example, the set has only three strains:

```json
{
  "schema": "metareferee/predictions/1",
  "set": "two-cells",
  "method": {"name": "My method", "summary": "A network that looks at the picture of a cell."},
  "submitted_by": "Your name or group",
  "training": {"data": "MR-2D 0.1, training part", "simulations": 3852, "hours": 2.5, "computer": "one graphics card"},
  "seconds_per_cell": 0.01,
  "stated_share": 0.9,
  "curves": {
    "cell-001": {"stress_MPa": [0, 5, 6], "low_MPa": [0, 4, 4], "high_MPa": [0, 6, 8]},
    "cell-002": {"stress_MPa": [0, 2, 1], "low_MPa": [0, 1, 0.5], "high_MPa": [0, 3, 2]}
  }
}
```

## A measured test

`metareferee curve` and `metareferee compare` read a text table with one header line. Commas, semicolons and tabs work, and so does a decimal comma. The columns are either `strain` and `stress_MPa`, or `displacement_mm` and `force_N`. In the second case, add the original size of the sample:

```bash
metareferee curve test.csv --height-mm 30 --area-mm2 900
```

If you know the stiffness of your test machine, add `--machine-n-per-mm`. The part of the movement that the machine itself took up is then removed.

## Files that MetaReferee writes

| File | Contents |
| --- | --- |
| `<id>.card.json` | The card: checks, verdict, results, uncertainty, versions, computer and fingerprints. Any later change is noticed, because the card holds a hash of its own content. |
| `<id>.<engine>.<number>.result.json` | The full raw result of one engine run, with nothing rounded or left out |
| `<id>.html` | The same card as a web page for people. It contains no scripts and loads nothing from the internet. |

`metareferee card <id>.card.json` shows a card and proves that it was not changed. `metareferee rerun <id>.card.json design.json` repeats the test and compares the numbers.
