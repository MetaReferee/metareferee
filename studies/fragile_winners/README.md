# Are the best cells fragile?

**Question.** A search for the best design always looks at perfect cells. A printed cell is never perfect. Perhaps the winners of a search are so good only because everything in them fits perfectly, and a small flaw takes their lead away. Do the best cells lose more energy through small flaws than ordinary cells do? And do they stay among the best?

**Answer.** We see no sign that the best cells are more fragile than others. In a typical copy with small flaws, the best cells take in 0.9% less energy, and ordinary cells 1.3% less. 38 of the 40 winners still belong to the best tenth.

![Two rows of dots, one dot for each cell. In both rows, most dots lie close to zero, and the medians are −0.9% for the winners and −1.3% for the ordinary cells. One winner loses 28%, and one ordinary cell gains 38%.](flaws.png)

*A dot is the typical change of the energy of one cell over its eight flawed copies. The diamond is the median of the row, and the bar behind it shows how uncertain this median is (95% range).*

## What was done

The [plan](PLAN.md) was written before the calculation. From the data set [MR-2D](../../datasets/mr_2d), 40 winners and 40 ordinary cells were taken: two of each kind from 20 groups of cells with about the same weight. Winners are the cells that take in the most energy up to 40% strain. Ordinary cells were drawn at random from the cells outside the best tenth.

Each cell was crushed once as a perfect block of 2 × 2 cells and eight times with small flaws. In a flawed copy, the outline moves in and out by a smooth random distance of about 1% of the width of a cell. This makes 720 crushing tests. All of them reached 40% strain.

## Results

| | Winners | Ordinary cells |
| --- | --- | --- |
| Typical change of the energy | −0.9% | −1.3% |
| Middle half of the cells | −3.4% to 0.0% | −2.3% to +0.4% |
| Cells that typically lose more than 5% | 6 of 40 | 4 of 40 |
| Distance between the worst and the best copy | 6.9% | 10.0% |
| Still in the best tenth of their group | 38 of 40 | – |

- **The difference is not clear.** The winners lose 0.4 percentage points less than the ordinary cells. If the 80 cells had been drawn again, this difference could just as well lie between −0.7 and +1.7 points. This range contains zero, and by the rule in the plan our words are then: we see no sign that the best cells are more fragile than others.
- **A single cell can still be fragile.** One winner, the re-entrant cell 807, typically loses 28%. The stress of its perfect copy stays above 24 MPa from 15% strain to the end. Its flawed copies carry the same stress at first, but at about 20% strain they collapse, and for a while they carry only 4 to 20 MPa. So a promising design should always be tested with flawed copies as well.
- **Flaws can also help.** One ordinary cell takes in 38% more energy with flaws than without them. This cell reacts to every small change: its perfect copy differs by 25% from the value in the data set (see Limits).

## What we had expected

We had expected that the winners would lose 5%, that ordinary cells would lose 2%, and that three in four winners would stay in the best tenth. All three guesses were too pessimistic about the winners.

## Limits

- **The perfect copies do not always match the data set.** The typical difference is 0.7%. But in 12 of 80 cells, the energy of the perfect copy differs by more than 5% from the value in the data set, and by 25% in the worst case. The reason is the mesh: flawed copies need elements that follow an uneven outline, and the perfect copies got the same kind of elements. The data set used another kind. The plan had foreseen this, and the cells stay in the study.
- One hard plastic, plane cells, and one size of flaws. Larger flaws take away more, as the study [imperfect_crushing](../imperfect_crushing) shows.
- A flawed copy has a different outline, but no pores, no weak layers and no cracks. Real prints have all of these.

## Files

- [`PLAN.md`](PLAN.md), [`cells.json`](cells.json): the plan and the 80 cells.
- [`results/cells.csv`](results/cells.csv): one row for each cell.
- [`results/answer.json`](results/answer.json): the numbers of the plan.
- [`run.py`](run.py): choose the cells, run the tests, and make the tables.
