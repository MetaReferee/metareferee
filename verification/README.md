# Is the physics right?

A referee must be right, so its engines are compared with numbers that were found in another way. This page lists every reference case and the test that repeats it. The tests run with each change of the code.

## The separate script

| File | What it does |
| --- | --- |
| `reference_checks.py` | A separate script that calculates 111 reference values with its own formulas. It needs only NumPy and SciPy. |
| `reference_values.json` | The same values with their allowed differences, for use by other programs |
| `compare_truss_catalogue.py` | Compares the beam method with a published catalogue of trusses, for people who have their own copy of it. Our result will appear here when its authors have seen it. |
| `crushing_trial/` | The small C program of the first trial, with its curves |
| `third_solver.py` | Lets the free solver CalculiX calculate the beginning of the crushing test. [The guide](../docs/guides/other-solvers.md#what-we-found-with-calculix) shows the results. |
| `third_solver_lines.txt` | The curves of this comparison for plane cells |
| `necks.py`, `necks.csv`, `necks_lines.txt` | How often a plane cell has a neck that is narrower than its thinnest wall, and whether such necks spoil the crushing curve. For eight cells with a neck of at most 3 of 96 pixels, and for eight without one, the official mesh gives a curve that is typically 2.3% away from a mesh twice as fine. The largest distances are 7.8% and 5.0%. |
| `third_solver_space_lines.txt` | The same for thin and thick smooth walls in space |
| `thin_wall_mesh.py`, `thin_wall_mesh.jsonl` | How the curve of a thin wall depends on the size of the triangles |
| `walls_of_bricks.py`, `walls_of_bricks.jsonl` | Thin walls made of triangles against the same walls made of small bricks, for up to 50% strain. [The result](#thin-walls-and-small-bricks) is below. |
| `exact_struts.py`, `exact_struts.json`, `exact_struts_lines.txt` | Ten lattices of struts, drawn exactly and filled with curved tetrahedra by the program Gmsh. They show how far our small bricks are from the truth: for the stiffness, and for a crushing test of eight of them in CalculiX. |
| `contact_near_joints.py`, `contact_near_joints.jsonl` | How much an error in the quick test for struts mattered: 47 random lattices with the old and the better rule for contact near joints |
| `thick_part_mesh.py`, `thick_part_mesh.jsonl` | How the curve of a thick part in space depends on the size of the bricks |

```bash
python verification/reference_checks.py            # a few seconds
python verification/reference_checks.py --large    # also the finer grids
```

The script exists only to test other code. Nothing in `src/` imports or copies it, because a shared mistake would look like agreement. "The brief" in its texts means the written specification from which this project started. The values themselves come from textbook formulas or from the script.

You may use these numbers to test your own solver. Please tell us if one of them does not match.

## Cases with small deformation

| Case | Allowed difference | Test |
| --- | --- | --- |
| Solid block | 1 in 100 million | `test_stiffness_engines.py`: self-test of the cube method |
| Layered block | 1 in 1 million | `test_layered_block`. The package knows only one solid, so an empty second layer stands in for the soft one. The separate script calculates the full case. |
| Simple cubic lattice, slender beams | 1 in 1 million | `test_stiffness_engines.py`: self-test of the beam method |
| Octet lattice with hinges at the joints | 1 in 1 million | `test_octet_with_pinned_joints` |
| Octet lattice with rigid joints, two kinds of beams | 1 in 100,000 | `test_stiffness_engines.py`: self-test of the beam method |
| Honeycomb, thickness 0.1 | 1 in 1 million | `test_stiffness_engines.py`: self-test of the beam method |
| Honeycomb with very thin walls | 1 in 1 million | `test_honeycomb_grows_with_the_cube_of_its_thickness` |
| Highest stiffness that theory allows | 1 in 1 million | `test_metrics.py`: `test_upper_limits_at_ten_percent` |
| Same joints and same weight, 29 times stiffer | 1 in 100,000 | `test_same_nodes_but_29_times_stiffer` |
| Nine cells made of 20³, 40³ and 80³ cubes | Every printed digit | `test_cells_made_of_cubes`. The three largest run once a month. |

## Waves, vibration and buckling

| Case | Allowed difference | Test in `test_frames.py` |
| --- | --- | --- |
| Buckling of a straight strut, two kinds of support | 1 in 100,000 | `test_a_straight_strut_buckles_at_the_textbook_load` |
| A small sideways force on a clamped strut | 1 in 100,000 | `test_a_small_sideways_force_bends_a_clamped_strut` |
| Buckling of a square grid: sway and chequerboard | 0.1% | `test_a_square_grid_sways_before_it_folds` |
| Chain of two masses | 1 in 1 billion | `test_a_chain_of_two_masses_blocks_a_range` |
| Layered rod | 1 in 100,000 | `test_a_layered_rod_blocks_two_ranges` |
| Vibration of a square grid | 0.1% | `test_vibration_of_a_square_grid` |

These calculations have no track of their own yet.

The crushing track also needs to know when a cell with solid walls begins to buckle. It calculates this with its own mesh of small elements. The tests in `test_modes.py` compare the result with the beam method above:

| Case | Allowed difference | Test |
| --- | --- | --- |
| Square grid, one cell and a block of 2 × 2 cells | Up to 5% above beam theory, because solid joints shorten the walls | `test_a_block_of_cells_buckles_earlier_than_one_cell` |
| Walls of half the thickness | 8% | `test_thinner_walls_buckle_earlier_and_swing_more_slowly` |
| Shape of the bent walls | 5% | `test_the_flaw_grows_in_the_first_pattern` |
| Waves over 1, 2 and 4 cells, calculated with a single cell, against blocks of 4 and 16 cells | 0.1% | `test_waves_in_one_cell_find_the_same_as_a_block_of_cells` |
| Waves over 4 and 8 cells of a square grid | Up to 5% above beam theory | `test_a_long_wave_agrees_with_beam_theory` |
| First peak of a re-entrant honeycomb, crushed with fedoo | 5% | `test_a_thin_walled_cell_buckles_at_the_stress_of_classical_theory`, in the plug-in |

## Large deformation, contact and friction

| Case | Allowed difference | Test in `test_crushing_engine.py` |
| --- | --- | --- |
| Rubber block with free sides, up to 40% | 0.02% | `test_rubber_block_with_free_sides`. The specification asks for less, but the block is squeezed at a finite speed. |
| Plastic block with free sides, up to 38% | 0.1% | `test_plastic_block_with_free_sides`, against a separate solution with a general solver for differential equations |
| A loaded element is turned by 90 degrees: stress and forces | 1 in 100 million | `test_turning_a_loaded_element_turns_its_stress_and_its_forces` |
| One element is sheared by 200%, far beyond the end of the material table | 0.01% for the shear stress, 0.5% for the stress sideways | `test_the_stress_stays_level_in_strong_shear`, for both engines. The plug-in may differ by 0.1% and 3%. |
| Friction sticks first and slides later | 1 in 1 billion | `test_friction_sticks_first_and_slides_later`, and the same on a plate |
| Push of a surface, of a joint and of a flat valley | 1 in 1 billion | Three tests with exact forces |
| Energy lost to viscosity | 0.5% | `test_viscosity_takes_the_right_amount_of_energy` |
| A gap closes and carries load | 2% | `test_a_gap_closes_and_then_carries_load` |
| A pulled and a pressed wall that swing without any resistance keep their energy | 0.5% | `test_a_stressed_wall_gains_no_energy_while_it_swings` |
| The counted losses of a swinging wall equal the energy that it had at the start | 1 in 50,000 | `test_every_loss_of_a_swinging_wall_is_counted` |
| Each single step counts exactly the energy that it loses | 1 in 1 trillion | `test_each_step_loses_exactly_the_energy_that_it_counts` |

**Not covered yet:** a bent column, a snapping truss of two bars and a ball on a plate. They need beams with large rotation, or bodies in space, and the crushing engine works only in the plane so far.

**Reported, not tested:** the start of collapse of an ideally plastic honeycomb. The textbook formula puts hinges at the ends of the walls. For walls ten times longer than thick, it gives 0.0077 times the yield limit, and our solid elements give 0.0100 (24 December 2026, with 10 elements across the wall and a stiffness of 1,000 times the yield limit). The formula ignores the size of the joints, which shorten the free part of each wall.

## Measurements

| Case | Test in `test_metrics.py` |
| --- | --- |
| Energy figures of a curve with a level part | `test_energy_figures_of_the_reference_curve` |
| Curve error of a curve that is 10% too high | `test_curve_error_of_a_scaled_curve` |

## Do the tests notice mistakes?

A test that never fails proves little. `tools/plant_errors.py` changes one small thing at a time in the code, for example a plus into a minus, and runs the tests. [The gate table](../project/GATES.md) shows the share of planted errors that were noticed.

## Thin walls and small bricks

Our engine for thin walls knows only the middle of a wall. Our engine for thick parts fills the same wall with small bricks, so it needs none of the shortcuts of the theory of thin walls. We crushed one cell of twelve lattices by 50% in both ways. Two of them are missing in the table, because their walls are too thick for the first engine, and it says so.

The question was how far two places of one wall must be apart at the start, so that they may touch later. The rule for the choice was written before the calculations: five lattices decide, and the others only test the choice.

| Lattice | Bricks across the wall | Distance with 1.6 thicknesses (old rule) | 2.5 (new rule) | 4 | Energy with the new rule |
| --- | --- | --- | --- | --- | --- |
| Schwarz P, 10% solid | 4 | 4.4% | **4.4%** | 4.4% | -3.9% |
| Gyroid, 10% solid | 4 | 6.4% | **6.5%** | 6.5% | -2.5% |
| Gyroid, 20% solid | 5 | 1.4% | **1.2%** | 1.2% | -1.0% |
| Diamond, 10% solid | 3 | 9.9% | **9.9%** | 9.9% | -9.7% |
| Diamond, 20% solid | 4 | 11.9% | **1.5%** | 2.3% | -1.1% |
| Schwarz P, 15% solid | 5 | 3.2% | **3.2%** | 3.2% | -3.1% |
| Gyroid, 15% solid | 4 | 2.2% | **1.3%** | 1.4% | +0.0% |
| Diamond, 15% solid | 4 | 8.1% | **1.6%** | 1.6% | -0.8% |
| I-WP, 10% solid | 3 | 15.6% | **15.2%** | 15.3% | -11.6% |
| I-WP, 15% solid | 4 | 9.3% | **9.4%** | 9.4% | -8.0% |

*The first five lattices made the choice. The last column compares the energy up to 50% strain with that of the bricks.*

- **The new rule repairs the dense diamond lattices.** In the other lattices, it changes nearly nothing.
- **The triangles are a little too weak.** In the lattices with 10% solid and in both I-WP lattices, they take in 2% to 12% less energy than the bricks. They are softer from the first moment, although both describe the same amount of solid. The theory of thin walls leaves out how strongly these walls are curved. Smaller triangles change this only a little.
- **So the card states an expected error of 10%.** Nine of these ten lattices stay below it. The light I-WP lattice does not (15%).
- The bricks have a small error of their own. With one brick less across the wall, their curves change by 0.1% to 2.5%.

Repeat it with `python verification/walls_of_bricks.py crush gyroid-20 --bricks 4 --folds 1.6 2.5 4`, and print the whole table with `python verification/walls_of_bricks.py report verification/walls_of_bricks.jsonl`.
