# How MetaReferee works

This page explains the ideas, the rules and the formulas. It is written for a reader who has never run a simulation. Parts that do not exist yet are marked with *(planned)*.

## 1. Words that you will need

| Word | Meaning |
| --- | --- |
| Unit cell | The small block that is repeated, like one tile of a floor |
| Strut, wall | A thin bar, or a thin plate, inside the cell |
| Relative density | The share of the space that is solid. A value of 0.1 means that 90% is empty. |
| Stress | Force divided by area, in megapascals (MPa). One megapascal is one newton per square millimetre. |
| Strain | Change of length divided by the original length. A strain of 0.2 means 20% shorter. |
| Stiffness | How much stress is needed for a given small strain |
| Plastic | The material stays bent after the load is gone |
| Stress-strain curve | A line that shows how hard a block pushes back while it is squeezed |
| Finite element method | A calculation that cuts a part into many small pieces and balances the forces between them |

## 2. The path of a design

1. A **reader** turns a file into one common description. It never runs code from a file.
2. **Checks** decide whether the design makes sense and can be printed.
3. A **recipe** with a version fixes the virtual test completely.
4. **Two engines** calculate the answer separately.
5. **Measurements** turn the raw results into a few numbers.
6. A **card** stores the result, its uncertainty, all settings and all versions.

The description of a design never contains solver settings, and a solver never changes a design. Either side can therefore be replaced later without breaking old results.

## 3. Fixed conventions

- Lengths are in millimetres, forces in newtons and stresses in megapascals. The unit is part of each field name, such as `cell_mm`.
- Stress and strain always refer to the original size of the block. Compression counts as positive in crushing tests.
- Curves are compared at 101 evenly spaced strain points. The raw history is kept as well.
- A density, stiffness or curve that comes with a file is never trusted. It is calculated again, and any difference is reported.

## 4. Fingerprints

- The **exact fingerprint** is a short code (SHA-256) for one geometry. It does not change when nodes are listed in another order, when a strut is listed twice or backwards, or when the name changes.
- The **shape vector** describes the pattern by the strength of its longest waves. It stays the same when a design is shifted, mirrored or turned by a quarter. A small distance between two shape vectors reveals a near-copy.

## 5. Checks

### Does the design make sense?

| Check | Rule | If it fails |
| --- | --- | --- |
| Connected | One single solid piece after the cell is repeated. Networks that pass through each other without touching count as separate. | No score |
| Carries load | The solid runs through the cell along the load. Bands that only run at an angle do not count, because they tilt to the side. | No score |
| Closed surface | For meshes: every edge belongs to exactly two triangles | No score |
| Loose ends | Struts that end in empty space | Warning |
| Clean shape | Struts that cross without a joint, or squares that touch only at a corner | Warning |
| Density | Within 2% of the stated value. Otherwise the calculated value is used. | Warning |
| Copy check | Distance to the nearest known design | Shown on the card |

The way in which a lattice is written down must never change the verdict. These four examples look harmless, but a program that only counts the connections in the file gets some of them wrong. They are part of the tests.

| Lattice | Correct verdict |
| --- | --- |
| Body-centred cell, each strut listed once | Valid |
| Body-centred cell, each strut listed in both directions | Valid |
| Body-centred cell with one truly loose strut, listed in both directions | One loose end |
| Cubic cell with one node and three struts to its own copies | Valid and repeating |

### Can it be printed?

A printer profile states the thinnest strut, wall and gap, the steepest overhang and the longest bridge. Strut and wall thickness are taken from the design itself where possible. Otherwise a ball is rolled through the solid, and the thinnest place is where the ball cannot grow. A ball can miss a very short neck, because it touches the neck from both sides. So the solid is also shaved evenly from all sides, until a piece falls into two, a closed ring opens or a wall gets a hole. This place is the narrowest neck. The result names the smallest cell size at which the design becomes printable, because many designs fail only at one scale.

The two built-in profiles contain **assumed** values, and every report says so. Real profiles need measurements.

A failed check never deletes a design. The card shows the reason, and in a comparison of methods the design counts as an error of 1.

## 6. Track L: stiffness

**Question:** How stiff is the lattice for its weight?

The cell repeats without end in all directions. It is stretched and sheared by a very small amount in every possible way, which gives the full stiffness matrix. Two methods are used:

- **Beams.** Each strut is one straight beam that can stretch, bend, shear and twist. This is fast. It ignores the extra material at the joints, so it is a lower estimate for thick struts.
- **Cubes.** The cell is built from small cubes. This works for every shape and includes the joints, but thin struts need many cubes. A cube on the surface is only partly solid, and its stiffness is reduced by the empty share. This makes the result much more precise than cubes that are either full or empty.

The solid has a stiffness of 1, so every result is a share of the stiffness of the solid. The track is experimental at present.

**How precise is the result?** The card states a numerical uncertainty, and the recipe fixes how it is found:

| Method | Stated uncertainty |
| --- | --- |
| Cubes | The change between the two finest grids, or 0.5 divided by the number of cubes across the thinnest strut or flat wall, whichever is larger. For curved walls, 0.15 takes the place of 0.5. |
| Beams | 1.1 times the diameter divided by the length of the stoutest strut |

These rules come from a [study with 48 lattices](../studies/stiffness_resolution). The card uses the method with the smaller uncertainty, and it becomes "unresolved" above 10%.

The average stiffness is compared with the highest value that theory allows for a material with equal stiffness in all directions (Hashin and Shtrikman, 1963). With the bulk stiffness $K$ and shear stiffness $G$ of the solid and the relative density $\rho$:

$$K_{max}=\frac{4GK\rho}{4G+3K(1-\rho)},\qquad G_{max}=\frac{G\rho(9K+8G)}{20G+15K-6(K+2G)\rho},\qquad E_{max}=\frac{9K_{max}G_{max}}{3K_{max}+G_{max}}$$

## 7. Track C: crushing

**Question:** How does a lattice collapse?

The cell is squeezed slowly while its material yields, its walls touch each other and friction acts. This track is experimental. Most of this section is about plane cells. [Lattices in space](#lattices-of-struts-in-space) have their own recipe, which is explained at the end.

### The recipe

1. **Block.** Two by two cells move together and repeat in every direction. They are squeezed along the load direction, and the sides move freely.
2. **Contact.** Friction is 0.4 everywhere. The block can also touch its own copies.
3. **Shape.** The mesh follows the smooth outline of the walls. Joints between struts are rounded by a quarter of the wall thickness, because a perfectly sharp corner has no definite stress. The outline carries a fixed shape error, so that buckling is not missed: a random wave of 1% of the wall thickness, and 5% in the shape in which the walls bend shortly before they buckle.
4. **End.** The test ends at 60% strain. It ends earlier when all holes are closed: the solid fills at least 90% of the space that is left, and the stress exceeds ten times the average up to the second plateau end.
5. **Materials.** A hard plastic, a rubber and a printed stainless steel. Each card is for one material. The plastic is the first choice.
6. **Mesh.** The thinnest wall is four and then six elements thick. The cell is also at least 53 and then 80 elements wide, because thick walls can enclose narrow holes. A third, finer mesh follows if the first two curves differ by more than 10%. The mesh must also show every wall and every gap of the design. The program compares the holes of the mesh with the holes of the design, and it makes the elements smaller, if this is needed, until both are the same.
7. **Speed.** The highest loading speed is a thousandth of the speed of sound in the solid. For rubber, the speed of sound in an equally stiff plastic counts. Sound is much faster in rubber, because rubber hardly changes its volume, but its walls do not bend faster. Cells with thin walls start much more slowly, and for some cells the whole test is slower, see below.
8. **Damping.** A weak resistance against fast movement calms the cell after a sudden change of shape.

### Two engines

| | Own engine | fedoo |
| --- | --- | --- |
| Idea | Follow the motion in tiny time steps, slowly enough that inertia does not matter | Find the balance of forces, one load step after the other |
| Contact | A spring pushes when an edge comes closer than a tenth of an element | A barrier whose force grows without limit as the gap closes |
| Elements that would turn inside out | A barrier holds each corner that has lost 80% of its area | The same idea, written separately |
| Weak point | Every fast movement needs care, because the engine has a sense of time | It can stop when many walls snap or touch at once, and it does not know the contact between a wall and a plate |
| Installation | Included | [Separate plug-in](../plugins/metareferee-engine-fedoo), because its licence differs |

The own engine exists in two versions that do exactly the same: one in C for ordinary processors, and one in NVIDIA Warp for graphics cards and for computers without a C compiler. The computer translates the C version when the engine is used for the first time. It is about nine times as fast as the other one on an ordinary processor. A test compares both versions step by step.

The two share no physics code. They do share three choices, because these belong to the rules of the test:

- The material table applies to the **true stress**, which is the force divided by the present area.
- When a piece of material turns, its stress turns with it by the **rule of Jaumann**. Other common rules exist. In one cell with strong shear bands, the rule of Green and Naghdi changed the stress by 0.7%.
- Behind the end of the material table, the stress stays at its last value.

The study [plane_calibration](../studies/plane_calibration) shows how well both engines agree.

### What to know about thin walls

Thin walls resist strongly at first. Then they buckle, which means that they suddenly bend sideways, and the stress falls. The height of this first peak is the most delicate number of the whole track. Three things decide it:

1. **The speed of the simulated test.** The own engine follows the motion of the walls. A wall needs time to bend sideways, and during this time the stress keeps rising. A real test is far slower.
2. **Artificial damping.** Programs that search for the balance of forces often add a weak resistance against fast movement, because it helps them over sudden jumps. The same resistance also holds back a wall that wants to buckle.
3. **Flaws.** The smallest shape error lets a wall buckle earlier.

In an early version of this project, the first two made the peak of a re-entrant honeycomb three times too high, in both engines by nearly the same amount. **The agreement of the two engines hid the error.** The study [plane_calibration](../studies/plane_calibration) tells how it was found. Since then, three rules apply:

- **A slow start.** Before each test, the program calculates with the same mesh at which strain the walls begin to buckle, and how fast this pattern of movement swings. The cell is then squeezed so slowly that the pattern could swing ten times before its strain is reached. Thick walls need no slow start.
- **A flaw in the right shape.** Every cell gets a small shape error that looks like its walls shortly before they buckle. Its size is 5% of the wall thickness. This is a convention, and it matters: real prints often have larger flaws.
- **A look at the theory.** The card compares the first peak with the stress at which a perfect elastic cell would begin to buckle. It says so if the peak is more than a quarter higher.

The plateau behind the peak hardly depends on the speed. The card therefore compares the first peak and the plateau separately, and it warns if the first peaks of both engines differ by more than 5%.

### When the normal speed is too high

A testing machine moves slowly. Our own engine needs some speed, because an endlessly slow test would take weeks. The weak resistance against movement (point 8 of the recipe) then takes a part of the work. In an endlessly slow test, it would take nothing. So this part shows by how much the stress is too high. The program measures it in every test. It leaves out the energy that a cell sets free when it snaps to a new shape, because a real test loses this energy too.

For most cells, the loss is far below 2%. Light cells of steel are different. Sound runs fast in steel, so the test is fast too, although steel yields at a very small strain. In a light re-entrant honeycomb of steel, the loss was 14%, and our curve lay 17% away from that of the second engine. No limit on the card noticed this. The study [two_engines_three_materials](../studies/two_engines_three_materials) found the reason.

Since version 0.9 of the recipe, the whole test is repeated more slowly if the loss exceeds 2%, or if the cell moves fast during a tenth of the test or more. The new speed follows from the loss, because half the speed loses about half as much. The slowest test runs at a twentieth of the normal speed. If the loss is still above 5% then, the card says "unresolved". The recipes for lattices in space follow the same rule. There, it hardly ever applies: a very light octet lattice of steel (3% solid) loses 4%, but a body-centred lattice with 10% solid only 0.5%.

### How many cells are enough?

A repeating block can only fold in patterns that fit into it. In a single cell that repeats, every copy must do the same thing at the same time. In a larger part, one row of cells can lean to the left and the next one to the right, which often needs much less force. The study [rules_matter](../studies/rules_matter) shows how large this effect is.

The official block of 2 × 2 cells is a compromise between truth and computing time. Most cells need no more, but some do. In a square grid, for example, whole columns lean to and fro in long waves. For this reason, the referee also asks in which pattern a large part would buckle first. For most cells, the answer takes a few seconds, and it needs only one cell, because of a rule by Felix Bloch: in a wave, each cell moves like its neighbour, only a certain part of a swing later. The program tries all waves that repeat after 1, 2, 3, 4 or 8 cells.

The card shows the pattern. It warns if a large part would begin to buckle below 95% of the stress at which the tested block begins to buckle. This is a hint and no verdict: the lower the buckling stress, the more energy is lost, but the connection is only a rough one, as a [test with new cells](../studies/one_cell_or_block) showed. Two checks support the calculation: it gives the same stress as a direct calculation with 4 and with 16 cells, and it agrees with beam theory for long waves in a square grid (`tests/test_modes.py`).

### When is a result refused?

The card says "unresolved" in these cases:

- the two engines, or the two finest meshes, differ by more than 10%;
- the energy of motion exceeds 1% of the work that was put in. Then the cell was squeezed too fast, or it snapped to a new shape. One exception exists: a cell may snap, like a bent ruler that flips over, if all its fast movement takes less than a tenth of the tested strain. The card then names each strain at which the cell snaps;
- the thinnest wall is too thin for the smallest element that the recipe allows;
- the energy account is wrong by more than 2%. The own engine adds up all the work that is put into the cell, and all the energy that is stored, moving or lost. Both sums must agree. This account once led us to a [fault of the engine itself](../project/ERRORS.md), although the curve looked normal;
- walls lie on top of each other at the end of a run, because an engine missed a contact. The referee measures this itself. Where two walls press hard against each other, a few points can lie in both, so spots that are thinner than half an element of the mesh do not count;
- the run stops before the end.

### Lattices of struts in space

The recipe `crush-struts-3d` squeezes blocks of 2 × 2 × 2 cells by up to 50%. Small elements would need days for such a block. Every strut is therefore a chain of 9 to 48 **beam elements**, and a test typically takes some minutes. Lattices with very short or very slender struts can need hours.

A beam element knows how its ends move and turn. From this, it calculates how much 24 fibres in each of two cross-sections become longer or shorter. Each fibre can yield by itself, so a strut can yield on one side first and form a plastic hinge. The engine compares the two ends only with the straight line between them. A strut may therefore move and turn as far as it likes without any false force.

| Rule | Reason |
| --- | --- |
| Struts touch each other at their true surface, with a friction of 0.4. | Crushed lattices end as a pile of struts that rub against each other. |
| Near a joint, the struts lie inside of each other. A strut gives way as if it began 0.7 of its radii inside of the surface of the joint, but at most 0.8 radii next to the middle of the joint count as rigid. | Without a rigid part, joints are far too soft. Both numbers come from the first stiffness of 32 lattices in a much finer calculation, and from no crushing curve, see [random_struts](../studies/random_struts). |
| A strut yields only where it leaves the joint. | The thick joint is stronger than the strut. A real strut folds beside it. |
| Each fibre yields under stretch and twist together. | A strut that is bent until it yields can no longer resist a twist like new. |
| Two struts of the same joint touch when half of their first distance is left. | They are close to each other from the start. If they touched at once, the joint would jam, and the mesh would decide when this happens. |
| Every strut is bent by 1% of its diameter, and the block gets a flaw of 5% of the diameter in the shape in which it bends shortly before it buckles. | As in plane cells: a perfect lattice would buckle too late. |
| Slender lattices are squeezed slowly at first. | A strut that buckles needs time to bend sideways. |
| Struts that are shorter than four diameters make a card "unresolved". | Such struts are no beams any more. |
| Every card states an uncertainty of 22%. | Of [random lattices](../studies/random_struts) that took no part in the choice of the rules, nine of ten stayed below this distance from a much finer calculation with small bricks. A finer mesh of beams cannot remove it. |

**How good are these rules?** The study [random_struts](../studies/random_struts) compared them with a much finer calculation of random lattices. In a set of lattices that took no part in the choice, the middle distance between the curves is 8%, and nine of ten stay below 22%. Before struts touch each other, it is only 3.5%. The order of two lattices by their energy was right in all 41 pairs with a similar weight. So this quick test is good at comparing lattices, and weaker at the exact shape of a curve behind the first contact. Up to version 0.4 of the recipe, older rules were in force. The engine still knows them (`OLDER_JOINTS`), so older cards can be repeated.

**What this engine does not know:** the cross-section of a strut stays round, so a joint cannot be squashed. The solid does not break. No second engine confirms the result on the card, and every card says so. The study [strut_joints](../studies/strut_joints) compares single cells with [small bricks](#thick-lattices-and-voxels-in-space).

The engine passes five kinds of exact tests: a column that bends far to the side, a column that buckles between two plates, a strut that only yields, the plastic collapse of an octet lattice, and that of a honeycomb (`tests/test_strut_engine.py`).

### Lattices of smooth walls in space

A gyroid is a single thin wall that winds through the whole cell and splits it into two separate mazes. The recipe `crush-shells-3d` squeezes 2 × 2 × 2 cells of such a lattice by up to 50%.

![Four pictures of a block of gyroid cells, from left to right: before the test, and squeezed by 17%, 33% and 50%. The smooth wall folds in many places. The folds are yellow, because the plastic is bent there for good.](pictures/gyroid.png)

*A gyroid with 10% solid, before the test and squeezed by 17%, 33% and 50%. Yellow places are bent for good. The program is [smooth_walls_film.py](../examples/smooth_walls_film.py).*

The engine covers the middle of the wall with **triangles**. Each triangle compares its own direction with those of its three neighbours. So it knows how strongly the wall bends there, and no other unknowns are needed. Five layers lie on top of each other in the wall. One face of the wall can therefore yield while the other one is still springy.

| Rule | Reason |
| --- | --- |
| A mesh must have the right surface and the right holes. If the wall is too fine for the grid, the grid moves or becomes finer. | A hole that the mesh closes would change the lattice. |
| The bending is a mixture of two rules: 40% from a smooth curve through the neighbours, and 60% from the angles at the three edges. | The first rule alone makes free walls 7% to 10% too soft. The second one alone makes them up to 11% too stiff. The mixture stays within about 4% of the theory on even and uneven meshes. |
| The wall is a little wavy from the start, by 5% of its thickness. | A perfect lattice would buckle too late. |
| In the finer mesh, the triangles are as large as the wall is thick, and there are 24 to 48 of them along a cell. In the coarser mesh, they are 1.4 times as large. | Two sizes show how far the result depends on the mesh. Still larger triangles smear out the folds, and then the stress behind the first peak is too low. |
| Walls touch each other at their true surface, with a friction of 0.4. | A crushed gyroid ends as a pile of folds. |
| Two places of one wall never touch if they were closer than 2.5 thicknesses at the start. | The two halves of a sharp fold lie close to each other, but they are one wall. With a smaller number, dense walls jam too early. Five lattices decided, and five others [confirmed it](../verification/README.md#thin-walls-and-small-bricks). |
| Every card states an uncertainty of at least 10%. | In nine of ten lattices, the curve stayed below this distance from that of the same walls made of small bricks. Smaller triangles cannot remove it, because the theory of thin walls ignores how strongly these walls are curved. |

**What this engine does not know:** the wall must be thin. If it is thicker than 60% of the smallest radius in which it is bent, the engine refuses the lattice. For a gyroid, this happens at about 25% solid. The faces of a wall cannot slide against each other, and the solid does not break. No second engine confirms the result on the card, and every card says so. But two comparisons exist. The first stiffness of a gyroid with 10% solid is 0.0308 here and 0.0311 in a calculation with small cubes. And the separate program CalculiX crushed single cells of four lattices by 25%: its curves lie 2.8% to 5.4% away from ours ([table](guides/other-solvers.md#a-lattice-in-space)).

The engine passes exact tests for stretching, bending, buckling and yielding of single walls (`tests/test_shell_engine.py`).

### Thick lattices and voxels in space

Thick struts and thick walls are neither beams nor thin sheets. The recipe `crush-solids-3d` fills them with small **bricks**. It also accepts designs that are given as voxels, which are small cubes that are either full or empty. The test squeezes 2 × 2 × 2 cells by up to 50%. It takes from minutes to many hours, because such a block can have several hundred thousand bricks.

First, the program divides the cell into equal cubes and keeps those inside of the solid. Such a body has steps like a staircase. Then all nodes move together until the outer sides of the bricks lie as close as possible to the true surface. A force that grows without limit keeps every brick in a healthy shape. Nodes that are close to the sharp line between two struts are pulled onto this line, and the empty corner in front of it stays open. In the end, the share of solid is right to about 0.4%.

| Rule | Reason |
| --- | --- |
| The thinnest part is four and then five bricks thick. In the finer mesh, there are at least 12 and at most 72 bricks along the cell, and in the coarser one four fifths of that. | Two meshes show how far the result depends on their size. Three bricks are too few, as the next table shows. |
| The stress is known at eight points of each brick. Most of the volume change is taken from the average of the brick, for plastic and for rubber. | A plastic solid and a rubber keep their volume. Without this rule, the bricks would lock and become far too stiff. |
| The solid is a little wavy from the start, by 5% of its thinnest part. A lattice of struts that can buckle also gets the shape in which it would buckle first, by 5% of the diameter. | A perfect lattice would buckle too late. |
| Before a lattice of slender struts buckles, it must have time for ten swings of this shape. | Otherwise, the test is too fast for the struts to bend sideways. |
| Surfaces touch with a friction of 0.4. Two places of the surface never touch if they lie side by side from the start and share a brick, or if they lie in the same sharp corner. | They belong to the same piece of surface. |

**How right are the bricks?** A separate program, Gmsh, drew ten strut lattices exactly and filled them with curved tetrahedra. From this mesh, we calculated the stiffness at the start of the test. The table shows how far our bricks are away from it.

| Lattice, solid counted without overlaps | 3 bricks across a strut | 4 bricks | 5 bricks | 6 bricks |
| --- | --- | --- | --- | --- |
| Body-centred, 10% | +7.2% | +1.5% | +0.6% | +1.6% |
| Body-centred, 20% | +19.9% | −1.0% | +0.7% | +4.6% |
| **Diamond, 10%** | −7.6% | **−9.6%** | **−6.9%** | −3.7% |
| **Diamond, 20%** | −9.7% | **−8.7%** | **−5.8%** | −4.1% |
| Kelvin, 10% | −8.4% | −2.7% | +0.6% | +1.7% |
| Kelvin, 20% | +5.9% | −0.7% | +1.9% | +1.3% |
| Octet, 10% | +1.4% | +1.2% | +0.6% | +0.3% |
| Octet, 20% | +2.0% | +1.2% | +0.5% | +0.4% |
| Simple cubic, 10% | −0.5% | −1.9% | +0.4% | +0.5% |
| Simple cubic, 20% | −0.7% | −2.7% | +0.6% | +0.7% |

Three bricks are too few for lattices whose struts bend. With four or five, the error stays below 3% for eight of the ten lattices. **The diamond lattice is the exception:** our bricks are 6% to 10% too soft there. All its struts bend, and all of them run diagonally through the bricks. The error falls when the bricks become smaller. The program for this check is [verification/exact_struts.py](../verification/exact_struts.py).

**How much does the whole curve change?** The stiffness only describes the first moment. So we also crushed eleven lattices of hard plastic, one cell each, up to 49% strain with more and more bricks. The table shows the [distance](#16-measurements) from the curve with six bricks across the thinnest part.

| Lattice, solid counted with overlaps | 3 bricks | 4 bricks | 5 bricks |
| --- | --- | --- | --- |
| Body-centred, 10% | 1.8% | 2.5% | 1.1% |
| Body-centred, 20% | 4.6% | 4.3% | 1.7% |
| Diamond struts, 10% | 2.5% | 4.4% | 2.1% |
| Diamond struts, 20% | 8.4% | 2.9% | 1.1% |
| Kelvin, 10% | 6.9% | 2.9% | 1.2% |
| Kelvin, 20% | 9.7% | 3.6% | 1.5% |
| Octet, 20% | 12.4% | 4.9% | 2.2% |
| Simple cubic, 10% | 5.4% | 4.8% | 2.2% |
| Simple cubic, 20% | 3.2% | 2.6% | 1.4% |
| Gyroid walls, 30% | 0.9% | 0.3% | 0.1% |
| Primitive walls, 30% | 1.0% | 0.5% | 0.3% |

So the whole curve suffers less than the stiffness, also for the diamond lattice: once the plastic yields, the first elastic stiffness hardly matters. Six bricks are not the end either. With eight, the curve of the denser diamond lattice moves by another 1.9%. All curves are in [thick_part_mesh.jsonl](../verification/thick_part_mesh.jsonl).

**What does the card say about this?** For the study [random_struts](../studies/random_struts), we crushed four random lattices with four to ten bricks across each strut. Small bricks make a solid a little too strong, and this error falls with the square of their size: half the size, a quarter of the error. So two meshes are enough to tell where ever smaller bricks would end. With four and five bricks, the error that is left is 1.8 times the distance between both curves. The card states this number, and not only the distance itself. In the four lattices, this rule gives 3.6% to 7.1%, and the true value is 4.1% to 5.3%.

**What this engine does not know:** the solid does not break, and heat and time play no role.

The engine passes exact tests for stretching, yielding, rubber, turning, buckling and touching (`tests/test_solid_engine.py`).

### A lattice in space between two plates

A testing machine presses a sample between two plates. The official recipes for lattices in space do not do this, because the result would depend on the number of cells. But all three engines for lattices in space can. A recipe of your own only needs these settings:

| Setting | Meaning |
| --- | --- |
| `support: plates` | The block ends at two rigid plates. Struts and walls that reach a plate are cut off there. |
| `sides: open` | The block also ends at its sides, like a printed sample. Without this setting, it repeats sideways. |
| `plates: glued` | The lattice is one piece with the plates, as in most printed samples. `hinged` holds the ends but lets them turn. For walls, `touching` only presses the plates against the edges, with friction. |

The plates change the result a lot, and the change is different for every lattice. The table shows lattices with 10% of hard plastic. "Endless" is the official test. "Sample" is a block of 2 × 2 × 2 cells with open sides between glued plates.

| Lattice | Highest stress up to 15% strain, endless | Sample | Energy up to 50% strain, endless | Sample |
| --- | --- | --- | --- | --- |
| Body-centred struts | 0.31 MPa | 0.58 MPa (+86%) | 0.158 MJ/m³ | 0.372 MJ/m³ (+136%) |
| Octet struts | 1.17 MPa | 1.53 MPa (+31%) | 0.306 MJ/m³ | 0.449 MJ/m³ (+47%) |
| Kelvin struts | 0.95 MPa | 1.00 MPa (+5%) | 0.492 MJ/m³ | 0.557 MJ/m³ (+13%) |
| Gyroid walls | 2.55 MPa | 1.83 MPa (−28%) | 0.776 MJ/m³ | 0.644 MJ/m³ (−17%) |

*The row of the gyroid walls was calculated with the mesh of an older recipe (`crush-shells-3d` 0.3), whose triangles were twice as large. For a single cell of this lattice, the present mesh gives 9% more energy. So the comparison between both tests stays useful, but its last digits do not.*

So a measured curve of a small printed block and a calculated curve of an endless lattice must not be compared as if they were the same test. Set the plates and the sides as in the laboratory first.

Every crushing engine keeps an energy account: the work of the plates must be found again in the solid, in the friction, or in the damping. While we added the plates, this account showed [an error of our own](../project/ERRORS.md) in the engine for struts, which is corrected now.

### Two tracks that use the same test

**Track E: energy.** How much energy does a cell take in, compared with the best textbook lattice of the same weight? The energy is counted up to the second plateau end, because behind this point the stress rises steeply and hurts what the cell should protect. If the holes are still open at 60% strain, the energy of the whole test counts. The yardstick is a table of honeycombs, square and triangular grids and re-entrant cells at several densities, crushed with the same recipe in both load directions. A value of 1.3 means 30% more energy than the best of them. A ranking takes designs with a relative density of 10%, 20% or 30%. The command `metareferee density` makes the walls of a design thinner or thicker until it fits.

**Track T: target curves.** How close does a design come to a wanted stress-strain curve? The error is the distance between both curves, as explained in [section 16](#16-measurements). If a test ends before the last strain of the target, because all holes are closed, the last stress counts for the rest. The guide [Submit a method](guides/submit-a-method.md) shows the whole path from a set of targets to a score.

## 8. Track B: buckling

**Question:** At which stress does an endless lattice lose its stability, and does the solid yield before that?

This is a quick calculation for a perfect lattice and small movements. It takes seconds to minutes. First, the lattice is squeezed by a tiny amount, with free sides. Then the program asks by which factor this load must grow until some pattern of sideways movement meets no resistance any more. The pattern may repeat after 1, 2, 3, 4 or 8 cells. A few waves of 64 cells show whether whole regions sway or bulge together.

Two methods exist:

| | Small elements | Slender beams |
| --- | --- | --- |
| For | Plane cells of every kind | Struts in the plane and in space |
| Joints | Solid, with their real size | Points without a size |
| Uncertainty on the card | Change between two meshes | Two diameters divided by the length of the stoutest strut |

If both methods fit, the card shows the difference between them. Real joints make the walls a little shorter, so beams give lower values. For thin walls, the two differ by about 5% to 12%.

The card compares the buckling stress with the stress at which one percent of the solid begins to yield. The lower one is the **strength**. It is divided by the strength of the best textbook lattice of the same density and material. The track is experimental.

## 9. Track W: waves

**Question:** Which vibrations cannot travel through the lattice?

A vibration runs through a repeating lattice as a wave. Its wave vector says by which share of a full swing each cell lags behind its neighbour. For every wave vector, the lattice can only swing with certain frequencies. The program calculates the lowest ones for an even grid of wave vectors. If a range of frequencies never appears, no wave can carry it, and the lattice **blocks** it. Engineers call this a band gap.

| Figure on the card | Meaning |
| --- | --- |
| Width of the widest blocked range | Difference between its ends, divided by its middle. This number allows a comparison between lattices. |
| Beginning and end | In units of c/a, which do not depend on the size of the cell or on the stiffness of the solid. c is the speed of sound in a thin bar of the solid, and a is the edge length of the cell. |
| Weakening by each cell | In the middle of the blocked range, along the load. A blocked vibration still enters the first cells and dies out from cell to cell. |
| Blocked along the load | Ranges in which only waves along the load are missing |

The search ends at a certain frequency, because only the slowest 20 vibrations of each wave are calculated in the plane, and 40 in space. The card names this frequency.

The same two methods exist as in Track B: small elements for plane cells, and slender beams for struts. In a honeycomb with 10% solid, the ends of the blocked range differ by 3.6%. Several tests support the calculation: sound in a solid block and in a thin bar has the right speed, a chain of masses weakens a vibration as the exact formula says, and a direct calculation with 14 cells in a row gives the same weakening from cell to cell (`tests/test_waves.py`). The solid itself has no damping here. Real plastic also swallows some of the vibration.

## 10. Track R: reuse

**Question:** How much of its height and strength does a cell keep when it is squeezed again and again?

The test begins like the crushing test and ends the first loading at 40% strain. Then the cell is relieved until it stops pushing, and squeezed again. A real part would lie loosely from this point on. The test ends after ten cycles, or earlier if a cycle needs the same energy as the one before, because then all others would be the same.

| Figure on the card | Meaning |
| --- | --- |
| Height that comes back | Share of the squeezed height that returns by itself |
| Energy lost | Share of the work that the cell does not give back. It heats the cell by friction, or it is spent when walls snap over. |
| Work and highest stress kept | Values of the last cycle divided by those of the first |

The first material of this track is rubber. The solid itself returns completely there, so every loss comes from the shape of the cell. The hard plastic is the second one, and it hardly comes back. **The solid never tires in this calculation.** Real rubber loses some strength in the first cycles, and it swallows energy even in a full block. Both would come on top.

## 11. Track S: size effect

**Question:** How many cells does a real block need before the result of an endless pattern holds?

All other tests treat a lattice as if it had no end. A real sample has an end on every side. Its lowest and highest walls are held by the machine, and its outer walls have no neighbour that supports them. A sample with few cells can therefore be weaker or stronger than a large part.

The program crushes blocks of 1 × 1, 2 × 2 and 4 × 4 cells between two plates, with free space on both sides. It compares the energy that each block takes in with that of the endless pattern, up to the last strain that all tests reached. The card names the smallest number of cells from which on the difference stays below 10%. If no tested block is large enough, the card says so.

The blocks are cut along the borders of the cells. If a wall lies on such a border, only one half of its thickness remains on the outside.

## 12. Track G: graded parts

**Question:** Does a part whose layers have different densities take in more energy than an even part of the same weight?

A package may only pass on as much force as the object inside can bear. So the designer allows a certain stress, and the better part is the one that takes in more energy before this stress is exceeded. An even part collapses at one stress and fits this stress best. A graded part collapses layer by layer, first the light layers and then the heavy ones. Its stress rises slowly, so it is useful for many different impacts, but perfect for none.

The program builds two parts from the cell. The even one has four equal layers of cells. In the graded one, the layers have 70%, 90%, 110% and 130% of the average density, from the lowest to the highest. All walls of a layer become thinner or thicker by the same factor, or by the same distance in a picture. Both parts are glued to two plates and go on sideways without end.

| Figure on the card | Meaning |
| --- | --- |
| Main result | Energy of the graded part divided by that of the even one. The allowed stress is just high enough for the even part to collapse completely, which is the best case for the even part. |
| Gains for other allowed stresses | The same ratio for stresses from half of the even part's average stress to three times that value |
| Ratio without a limit | The energy of both parts up to the last common strain |

A recipe file of your own can change the number of layers and their densities. Their average must stay 1, because otherwise the comparison would not be fair.

## 13. Track F: first cracks

**Question:** At which compression could the solid begin to crack?

The crushing test of Track C treats the solid as endlessly tough. A real plastic breaks when it is stretched too far. In this track, the engine notes for every place of the solid how far it has been stretched for good. Only stretching under tension counts, because plastic that is pressed together does not crack. When 1% of the solid has passed a limit, the card calls this the first cracks.

The limit is the **elongation at break**, which the maker of a plastic states. We do not invent a value for it. The main figure uses 20%, and the card also gives the results for 5%, 10%, 50% and 100%, so you can look up your own material. Printed parts often break earlier than the solid material.

**This is a warning and no simulation of fracture.** The program does not open any crack. From the first cracks on, the real stress lies below the calculated curve, and nobody knows by how much. No measured sample has been compared with this track yet.

## 14. Track D: tolerance to printing flaws

**Question:** How much of its stiffness does a lattice keep when it is printed imperfectly?

No printer makes a perfect part. This track builds 100 imperfect copies of a strut lattice. Each copy consists of three cells in every direction, with uneven struts, displaced joints and a few missing struts. The stiffness of each copy is calculated with the beam method.

| Flaw | Size in the recipe | Source |
| --- | --- | --- |
| Uneven thickness from strut to strut | 19% of the mean | [Measured on 453 struts](https://arxiv.org/abs/1904.10362) of laser-cut plastic sheets. Prints will differ. |
| Displaced joints | 2% of the strut length along each axis | Assumed |
| Missing struts | Each strut is missing with a chance of 1% | Assumed |

The main result is the **retention**: the stiffness that nine in ten copies exceed, divided by the stiffness of the perfect lattice. Every design receives the same sequence of random numbers, which makes comparisons fair. A strut whose thickness varies around the planned value holds a little more material on average, 3.6% for a round strut and nothing for a flat wall. The retention does not correct for this.

The track is experimental. It covers only stiffness, and its flaws do not describe a certain printer. Real printer profiles need measurements.

## 15. Track P: prediction

**Question:** How well does a program predict the curve of a cell without crushing it?

A set of cells is public, with pictures and official curves. The program looks at the pictures and writes down one curve for each cell. If it can, it also gives a range, and it says how many of the real curves should lie inside, for example 90%.

| Figure in the score | Meaning |
| --- | --- |
| Capped error | Average distance between the predicted and the real curves, as in [section 16](#16-measurements). A cell without a prediction counts as 1. |
| Share inside of the ranges | A curve lies inside if all its points from 1% strain on do. An honest program comes close to the share that it promised, in every family of cells. |
| Best tenth found | How many of the best cells for energy absorption are also among the best ones of the program. This is what counts in a search. |

Everybody can calculate the answers, so they are no secret. A method must not be trained with these cells or with similar ones. [datasets/mr_2d](../datasets/mr_2d) shows how similar cells are kept together.

### Our own fast guesser

The command `metareferee guess` expects the curve of a square plane cell in a moment. It helps to search, and it never gives a score. Its [own page](../training/fast_guesser) tells how good it is. These are the ideas behind it:

- **Mechanics first.** Before the network looks at a cell, a quick calculation finds its stiffness, the stress in its walls and the stress at which they buckle. These laws hold for every shape, so they help with cells that differ from all examples.
- **Learning from cheap and from good examples.** One good example costs about three minutes of computing, and a rough one eight seconds. So the network learns from 19,367 rough examples and from 3,852 good ones at the same time. One input tells it which kind it sees. In the finished guesser, this input always says "good".
- **Correcting instead of guessing.** The second level first crushes the cell very roughly. The network then only has to learn how such a curve must be changed.
- **Knowing its own doubts.** Five networks each leave out another fifth of the examples. Their errors on these cells show honestly how good they are, and a tiny extra network learns from them which kinds of cells are difficult. In the end, the width of the ranges is set so that nine in ten complete curves of the tuning cells lie inside.
- **Making the ranges right for the official test.** The examples come from a coarser test than the official one. So we compared the guesses with the official curves of the 80 cells in `predict-2d-dev` and made all ranges wider by one common factor, until nine in ten of these curves lay inside.

## 16. Measurements

### Distance between two curves

$$e=\sqrt{\frac{\sum_i(\sigma_i-\sigma_i^{*})^2}{\sum_i(\sigma_i^{*})^2}}$$

Here $\sigma_i$ is the simulated stress and $\sigma_i^{*}$ the target stress at the same strain. An error of 0 is perfect, and an error of 1 is as bad as predicting no stress at all.

For a ranking, every error above 1 counts as 1, and so does every design that is invalid, unprintable or cannot be simulated. A method cannot improve its score by staying silent on hard targets.

The **shape error** is the error after the best rescaling of the curve. It separates "wrong level" from "wrong shape".

### Energy figures

They follow the ideas of ISO 13314, the standard for pressing porous metals, in our own words.

| Figure | Definition |
| --- | --- |
| Plateau stress | Average stress between 20% and 40% strain |
| Plateau end | First strain after 40% at which the stress reaches 1.3 times the plateau stress |
| Energy absorbed | Area under the curve up to the plateau end |
| Efficiency | Energy absorbed, divided by the product of the highest stress and the strain reached |
| First peak | Highest stress before the first drop of at least 2%. A drop after the plateau end does not count, because the holes are closed by then. |
| Peak ratio | First peak stress divided by the plateau stress |
| Flatness | Typical distance of the stress from its average inside the plateau, divided by that average |
| Second plateau end | The strain at which the energy absorbed so far, divided by the current stress, is highest |

Many printed lattices close their holes before 40% strain, so the first definition can mislead. The second plateau end is always given, and curves without a real plateau are flagged instead of forced.

## 17. Fair comparison of methods

1. Each target counts as one observation, not each design.
2. Two methods are compared on the same targets. The targets are drawn again 10,000 times at random, which gives a range for the difference.
3. If the range includes zero, both methods are shown as tied. Ranks are given as ranges, such as "rank 2 to 4".
4. When many pairs are compared, the Holm correction guards against chance findings.
5. The number of tries (1, 10 or 100 designs per target) is always stated, with separate tables.

## 18. Three kinds of uncertainty

| Kind | Cause | How it is measured |
| --- | --- | --- |
| Numerical | Mesh, speed, contact settings and choice of engine | Repeat with a finer mesh and in the other engine |
| Printing | Uneven struts, displaced joints, missing parts | Repeat with imperfect copies of the design. So far only for stiffness, in Track D. |
| Sampling | A limited number of targets | Draw the targets again at random |

A result is called **unresolved**, and gets no score, when the engines or two meshes differ by more than the recipe allows.

## 19. Status of a track

| Status | Meaning | Condition to move up |
| --- | --- | --- |
| Experimental | Results may change. No public ranking. | Reference cases pass and the guide is written |
| Candidate | Open for comments and trial submissions | Both engines agree, a published result is matched, and two outside groups have commented |
| Frozen | The recipe never changes. Improvements become a new version. | A person approves the freeze |
