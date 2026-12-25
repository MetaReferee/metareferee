# Our own errors

A referee must be open about its mistakes. This page lists every error that affected a published result, with the date, the cause, the affected cards and the correction.

## Errors in published results

No card has been published yet, so this list is empty.

## Errors that were found before the first release

They changed results of experimental tracks. Nobody else had used these results, but the errors teach something about this kind of work.

| Found | Error | Effect | How it was found | Correction |
| --- | --- | --- | --- | --- |
| 24 December 2026 | The own crushing engine squeezed cells with thin walls too fast, and the plug-in for fedoo used damping that was too strong. | The first peak of thin-walled cells was up to three times too high, in both engines alike. The cards of these cells said "unresolved" for another reason, so no wrong number was ever called reliable. | A study at half the speed, and a comparison with classical buckling theory | Recipe `crush-cell-2d` 0.3 |
| 24 December 2026 | The comparison of two crushing curves ended at a high first peak. | For two of 20 cells, only the first 1% to 2% of strain were compared. | Reading the curves of a study | The comparison now ends only when the holes are closed |
| 25 December 2026 | A crushing test ended when the stress had grown tenfold, even if most holes were still open. | Nine flawed copies of two very soft cells in one study ended too early. The program wrongly said that their holes were closed. | Reading the results of the study | Recipe `crush-cell-2d` 0.4 |
| 25 December 2026 | The plug-in for fedoo used a rule for turning the stress that becomes wrong in strong shear bands. | Dense cells whose walls fail in narrow bands became a few percent too soft in the second engine, and more so with a finer mesh. The own engine was not affected. | Asking why the two engines still differ after the repair of the contact, and a test of one element in pure shear with a known answer | The rule of Jaumann, and a new test of strong shear for both engines |
| 25 December 2026 | The plug-in for fedoo missed some contacts between a cell and its neighbours. | In random cells, some walls passed through each other near the border of the cell, and the second engine became up to 13% too soft. This made the difference between the two engines too large. The results of the own engine, which are the main results, were not affected. | Asking why the two engines differ, and drawing both shapes on top of each other | The search for neighbours is written anew and tested, and the referee now looks for overlapping walls in every run |
| 25 December 2026 | Rubber cells were squeezed 3.4 times too fast, compared with plastic cells. | In the own engine, the stress of a soft rubber sheet with holes became 4% too high after the first peak. Plastic cells were not affected. | The comparison with a measured test, and with the second engine, which can calculate rubber since the same day | Recipe `crush-cell-2d` 0.6. The rest of the difference is 2%. |
| 25 December 2026 | For the rubber, the resistance against a change of volume at small strain was 4% too low in one helper value. | It set the speed of sound and the buckling analysis of rubber cells. The crushing curves themselves use the full law and were right. | Writing the same law a second time for the second engine | The missing term is added, and a test squeezes a block that cannot move sideways |
| 25 December 2026 | The web page of a crushing card listed the complete curve as one row of the table. | All other numbers were pushed out of sight. The numbers themselves were right. | Looking at a picture of the page. All tests had passed. | The curve is only drawn, and a test checks the width of the table |
| 24 December 2026 | A fixed number of missing struts was rounded to a whole number. | Small blocks of a square grid lost no strut at all, others lost twice as many as planned. | Reading the results of a study | Recipe `tolerance-stiffness` 0.2 |
| 24 December 2026 | The check of the wall thickness did not look far enough beyond the border of long, narrow cells. | In a test, 3 of 300 random cells got a thickness that was up to a quarter too small. | A planted error that no test noticed | The search now reaches half of the longest side |
| 25 December 2026 | The card took a small drop after the holes had closed for the first peak. | Only for a soft rubber sheet in a trial of a guide, whose "first peak" was 15 times too high. The curve itself was right. | Running every command of a new guide to its end | A first peak counts only before the plateau end |

**What we learned.** Two programs that agree can both be wrong, if their errors happen to have the same size. A third view is needed: a known limit, a formula from a textbook, or a real experiment. And two programs that disagree a little deserve the question why. In our case, a difference of 7% was not bad luck. It had two causes, and both were faults of our own.
