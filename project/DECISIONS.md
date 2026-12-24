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
