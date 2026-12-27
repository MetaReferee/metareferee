# Example cards of the crushing test

These are complete cards of [Track C](../../docs/guides/crush-a-cell.md) for eight plane cells from the textbook. Nothing is shortened: a block of 2 × 2 cells is pressed together until 60% of its height is gone, once with a coarse mesh and once with a fine one, and then a second time by a separate program.

| Cell | Verdict | First peak (MPa) | Plateau (MPa) | Energy up to 50% strain (MJ/m³) | Coarse against fine mesh | Own engine against second engine |
| --- | --- | --- | --- | --- | --- | --- |
| [Honeycomb, 15% solid](honeycomb-15.card.json) | scored | 0.853 | 0.655 | 0.328 | 3.0% | 2.2% |
| [Honeycomb, 30% solid](honeycomb-30.card.json) | scored | 4.47 | 3.06 | 1.61 | 1.5% | 0.4% |
| [Square, 15% solid](square-15.card.json) | scored | 0.956 | 0.438 | 0.258 | 1.0% | 0.9% |
| [Square, 30% solid](square-30.card.json) | scored | 6.59 | 2.14 | 1.35 | 2.1% | 1.1% |
| [Triangle, 15% solid](triangle-15.card.json) | scored | 0.764 | 0.397 | 0.247 | 5.6% | 2.7% |
| [Triangle, 30% solid](triangle-30.card.json) | scored | 5.75 | 2.88 | 1.41 | 3.8% | 1.1% |
| [Re-entrant honeycomb, 15% solid](re-entrant-15.card.json) | scored | 0.226 | 0.195 | 0.0983 | 3.2% | 5.7% |
| [Re-entrant honeycomb, 30% solid](re-entrant-30.card.json) | scored | 1.93 | 1.29 | 0.654 | 1.8% | 3.5% |

![Eight diagrams of stress against strain up to 60%. In each one, the solid curve of the own engine and the dashed curve of the second engine lie close together.](all_cards.png)

- **The first peak** is the stress at which the walls give way for the first time. **The plateau** is the average stress between 20% and 40% strain.
- **The last two columns** say how certain the curve is. They give the typical gap between two curves, as a share of their typical height. Above 10%, the card says "unresolved".
- The solid is the hard plastic `house-plastic-1`. All cells are 10 mm wide.
- **Two cards carry a warning.** A large part made of the square grid may be weaker than its card says, because its rows can lean in a pattern that is longer than the tested block of 2 × 2 cells. The card names the stress at which this begins. The study [rules_matter](../../studies/rules_matter) explains why this happens.
- **In the triangular grid with 15% solid, the second program stopped at a strain of 47%,** because it found no balance of forces any more. Up to there, both curves agree. The own engine reached 60%.
- All energy accounts close to within 0.03% of the work.

## A card that found a fault in our own program

The first card of the re-entrant honeycomb with 15% solid was "unresolved". The reason was: "The energy account of the run does not close."

The own engine adds up all the work that is put into a cell, and all the energy that is stored, moving or lost. Both sums must agree. In this run, they differed by 14% of the work. The curve itself had looked normal: coarse and fine mesh differed by 3.9%, and the two engines by 8.8%. Without the account, nobody would have noticed anything.

We asked why, and [found a fault in the engine](../../project/ERRORS.md). The old card stays [here](history/re-entrant-15.card.json) as a reminder. With the corrected engine, the account of this cell closes to within a millionth of the work, and the difference between the two engines fell to 5.7%. The cell now has a score.

## The files

| File | What it is |
| --- | --- |
| `….card.json` | The card itself. It holds the result, its uncertainty, all settings and all versions. |
| `….html` | The same card as a page with diagrams. Download it and open it in your web browser. |

Nobody can change a card without being noticed, because its name is calculated from its content:

```bash
metareferee card examples/cards/square-15.card.json
```

## Repeat them

```bash
python examples/cards/make.py run square-15 out
```

One cell takes from half an hour to several hours. The cards were made on ordinary computers of GitHub, see [RUNS](../../project/RUNS/README.md). **We repeated all eight cards ourselves** on 27 December 2026, two days after the first time. The rules had a newer version by then (0.9), but its changes do not concern these cells. In six of the eight cases, the computer had another kind of processor. All verdicts are the same, and every result agrees with the old one to better than one part in a million. In other cells, the second engine can differ a little from computer to computer, because tiny rounding differences decide there which walls touch first.
