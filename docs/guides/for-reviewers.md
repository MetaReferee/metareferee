# Checking a paper on lattices

This page is for people who review papers, choose a lattice for a product, or write such a paper themselves. It lists nine questions. A paper on the strength or the energy absorption of a lattice should answer each of them. Most answers fit into one sentence.

The right column shows why the question matters. All numbers come from our own [studies](../../studies) of plane cells made of a hard plastic. Other shapes and other materials can behave differently, so take the numbers as a warning and not as a rule.

| Question | Why it matters |
| --- | --- |
| **How many cells were tested?** Was it one cell that repeats, or a block of several cells? | This was the largest effect of all. In eleven of 19 cells, a block of 2 × 2 cells took in 34% to 86% less energy than a single repeating cell. A single cell can only fold in patterns that repeat after one cell, but a real lattice finds easier ones. See [rules_matter](../../studies/rules_matter). |
| **Did the model have flaws?** Real parts are never perfectly straight. | A perfect model stays straight for too long and looks too strong. Small flaws of the outline also cost one of eleven cells a quarter of its energy. See [imperfect_crushing](../../studies/imperfect_crushing). |
| **How large is the lead over the other designs?** | A lead below 5% in stiffness often vanished when we gave both designs the same printing flaws. A lead above 10% hardly ever did. See [imperfect_lattices](../../studies/imperfect_lattices). |
| **Do all designs in the comparison have the same weight?** | Stiffness, strength and absorbed energy all grow quickly with the share of solid. A design with 11% solid is no fair rival for one with 10%. |
| **How is the energy counted?** Up to which strain, and per volume or per mass? | Two papers with different end points cannot be compared. The usual end point is where the holes are closed and the stress begins to rise steeply. |
| **Was the simulation slow enough?** Computers often squeeze lattices much faster than a real press. | Fast tests add inertia. For one thin-walled lattice, both of our programs first gave a peak that was up to three times too high: one squeezed it too fast, and the other one used too much artificial damping. The paper should state the energy of motion and the energy lost by damping. |
| **Can walls touch each other, and with which friction?** | Without contact, walls pass through each other and the curve is meaningless after the first touch. |
| **Did a finer mesh give the same curve?** | Two elements across a thin wall can lose the wall completely. This happened to us, see [our list of errors](../../project/ERRORS.md). |
| **Can somebody else repeat it?** | The paper should give the exact shape as a file, the full material law, and all settings of the test. |

## Let the referee look at a design

If the paper comes with a file of its design, you can test it yourself. The [first guide](first-score.md) shows how to install the program, and the guide [Bring your own design](own-design.md) names the file types.

```
metareferee check their-design.json
metareferee score their-design.json --track C --html
```

The first command takes seconds. It tells whether the cell hangs together, carries load and has the stated weight. The second one is the complete crushing test of a plane cell. It takes between ten minutes and a few hours, and writes a page with the curve, its uncertainty and all settings.

Please remember two things. The program tests by its own rules, so a different number is no proof of a mistake. It is a good reason to ask which of the nine points explains the difference. And our own results are simulations, too. A printed part that was really pressed counts for more.
