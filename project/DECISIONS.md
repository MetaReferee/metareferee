# Decisions

Each important choice, the options, the reason and the date. New entries go to the end.

| Date | Decision | Other options | Reason |
| --- | --- | --- | --- |
| 2026-12-24 | The name is MetaReferee, and the project lives at github.com/MetaReferee. | | The owner chose it and created the organisation. |
| 2026-12-24 | Main package under Apache-2.0. The owner can still change this before the first release. | MIT, GPL | It allows any use, protects contributors against patent claims, and fits all required packages. |
| 2026-12-24 | One repository for all parts at first. The plug-in for fedoo has its own folder, its own licence (GPL-3.0 or later) and runs as a separate program. | Four repositories | One place is easier while the formats still change. |
| 2026-12-24 | A design is one JSON file. Large arrays are compressed inside it. | Separate array files beside the JSON file | One file cannot lose its parts, and its size is checked before it is unpacked. |
| 2026-12-24 | The fast engine is written in NVIDIA Warp from the start. | A C program first, then a second version for graphics cards | A speed test on one processor core gave 211 billionths of a second per element and step with Warp, and 244 with the C program. One version is enough. |
| 2026-12-24 | The C program of the first trial stays in `verification/` as a comparison. | Delete it | A second program with known results helps to find mistakes. |
| 2026-12-24 | The two stiffness methods and `verification/reference_checks.py` use three different ways to write the same theory. | Share code | A shared mistake would look like agreement. |
| 2026-12-24 | Struts that end nowhere, cross without a joint, or miss their stated density give a warning and not a rejection. | Reject them | Such parts can still be printed and tested. The report must say what is odd. |
| 2026-12-24 | Networks that interlock without touching count as not connected. | Accept them, because each cell looks connected | The printed block would fall into separate parts. |
| 2026-12-24 | The density of strut lattices is counted without correcting for overlap at the joints, and every report says so. | Correct it | Most published strut data uses this definition. |
| 2026-12-24 | The search for near-copies compares wave strengths of the filled share of each cube. A distance below 0.03 counts as a copy. | Compare node positions | Works for all kinds of shapes. Shifting a design moves the vector by at most 0.03, measured on ten lattices and four surfaces. |
| 2026-12-24 | A cube on the surface of a lattice counts only with its solid share. | Cubes that are either full or empty | At 64 cubes per side, the largest error of 24 lattices fell from 19.7% to 6.9%. See `studies/stiffness_resolution`. |
| 2026-12-24 | The plug-in for fedoo applies stiffness and yield limit to the true stress. | Keep fedoo's own definition, which multiplies the stress by the change of volume | Material tables use the true stress. A squeezed solid block now agrees with the exact answer to one part in 25,000. Before, it was up to 1.9% too strong. |
| 2026-12-24 | The weak damping in the plug-in acts only on movement that differs from the even deformation of the cell. | Damp every movement, as fedoo does | Damping of every movement made a solid block 0.2% too strong. Its own reference case noticed it. |
| 2026-12-24 | Coarse meshes leave out pieces that lie mostly outside of the solid. | Keep them | They filled inner corners and made a square cell up to 5% too heavy. The largest error of 28 cells is now below 1%. |
| 2026-12-24 | Recipe `crush-cell-2d` 0.2 asks for at least 80 elements along the cell, besides 6 across the thinnest wall. | Only the walls count | The first 11 cells of `studies/plane_calibration` showed that thick walls can enclose narrow holes, which large elements show badly. |
| 2026-12-24 | The own crushing engine uses a velocity damping of 0.1 instead of 0.02, times the speed of sound divided by the cell height. | 0.02 as in the written specification, 0.3 or 1.0 | With 0.02, cells that snap swing for a long time. With 0.3 and more, the snap itself comes too late. With 0.1, the peak of a snapping cell agrees with fedoo within 0.2%. Cells that do not snap change by less than 0.1%. |
| 2026-12-24 | The limit for the energy of motion stays at 1%, although every snapping cell exceeds it. Such a cell is "unresolved", and the card says at which strain it snapped. | Loosen the limit for a short snap | Loosening a limit needs the owner's approval. See question 5 in `QUESTIONS.md`. |
| 2026-12-24 | Long checks (planted errors, a million damaged files per reader, larger studies) run on GitHub. | Only on the development computer | GitHub runs 20 parts side by side, free of charge for public projects, and everybody can read the logs. |
| 2026-12-24 | Recipe `tolerance-stiffness` 0.2 gives each strut its own chance to be missing. | Remove a fixed number of struts, rounded to a whole number | The rounding was unfair to small blocks. With 1% missing struts, a square grid lost none of its 18 walls, and a honeycomb lost 1.9%. |
