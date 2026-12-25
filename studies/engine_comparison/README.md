# Do the two crushing engines agree?

> **This page is outdated.** It used the first version of both engines, on 24 December 2026. One day later, two errors in the plug-in for fedoo were found and repaired ([ERRORS](../../project/ERRORS.md)). They explain most of the gap that is described here as "remaining". The larger study [plane_calibration](../plane_calibration) uses the repaired engines and replaces this one.

**Question.** MetaReferee crushes plane cells with two programs that share no physics code. Do they give the same curve when friction, permanent bending and contact with neighbouring copies are all included?

**Answer.** Yes for the four cells of this test. The distance between the curves is 1.4% to 3.4%. The recipe allows 10%. However, the second program did not reach the end of the test for three of the four cells.

![Four random cells and their stress curves. The solid line of the own engine and the dashed line of fedoo lie almost on top of each other. In cells 1, 2 and 3, the dashed line ends early.](engines.png)

*Top: the four cells before the test. Bottom: stress during compression.*

## The two programs

| | Own engine (`native-crush`) | fedoo (`fedoo-crush`) |
| --- | --- | --- |
| Method | Follows the motion in about 300,000 tiny steps | Looks for the balance of forces in 100 to 250 larger steps |
| Contact | Springs between edges that come too close | A barrier that grows without limit as the gap closes |
| Written by | This project | [Other authors](https://github.com/3MAH/fedoo). This project adds a plug-in of about 500 lines. |
| Strength | Never stops early | No motion, therefore no influence of the speed |

Both get the same mesh and the same material table. This test therefore checks the physics and the solution, but not the mesh.

## Result

| Cell | Curve distance | Stress at 20% compression, own engine and fedoo | fedoo reached |
| --- | --- | --- | --- |
| 0 | 2.4% | 20.6 and 20.2 MPa | 40.0%, the end of the test |
| 1 | 2.2% | 28.4 and 28.1 MPa | 30.5% |
| 2 | 3.4% | 39.4 and 38.0 MPa | 28.3% |
| 3 | 1.4% | 46.0 and 45.6 MPa | 22.3% |

The curve distance is the typical gap between two curves, as a share of their typical height ([formula](../../docs/design.md)). It is counted up to the strain that both programs reached.

## What was learned

1. **An old gap is explained.** The first trial of this project found that fedoo gave 0.1% to 2.1% more stress than our program, at every point up to 10% compression. fedoo applies stiffness and yield limit to a stress that is multiplied by the change in volume. This project applies them to the true stress. Both definitions are in use. The plug-in now calculates with the true stress, and a solid block agrees with the exact answer to one part in 25,000.
2. **Weak damping helps the second program only a little.** Without it, fedoo stopped at 7.6%, 27.1% and 22.2% in cells 1 to 3. With it, cell 1 reaches 30.5%, while the other two hardly change. The damping resists only movement that differs from the even deformation of the cell, and it takes at most 0.4% of the work.
3. **A gap remains.** At that time, we blamed the small distance that both programs keep between touching surfaces, and the different elements. This was wrong. The plug-in missed some contacts at the border of the cell, and it used a rule for turning the stress that becomes too soft in strong shear bands.

## Limits

- Four cells and one plastic are a small sample. The written plan of the project asks for 60 designs in three materials before this track can count as tested.
- The cells were tested alone and not as a block of 2 × 2, and the mesh kept the steps of the pixels. The recipe uses smooth outlines. The larger study [plane_calibration](../plane_calibration) follows the recipe more closely.
- Nobody knows the exact answer. Two programs can share a wrong assumption, for example about the material.

## Repeat it

This needs the [plug-in for fedoo](../../plugins/metareferee-engine-fedoo) and about two hours:

```bash
python studies/engine_comparison/run.py out
```

`results/summary.csv` holds the numbers above, and `results/curves.csv` holds the curves.
