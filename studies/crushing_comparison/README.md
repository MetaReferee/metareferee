# Do three separate programs give the same crushing curves?

**Question.** The crushing engine of this project was written from scratch. Does it repeat what two other programs found for the same cells?

**Answer.** Yes. It differs from a small C program by 0.1% to 1.1% and from fedoo by 1.2% to 2.7%.

## What was compared

Four random plastic cells were squeezed by 20% between two plates, with friction and with sides that cannot spread. Three programs did the same job:

| Program | Origin | Method |
| --- | --- | --- |
| The engine of this project | `src/metareferee/engines/native` | Follows the motion in tiny steps |
| A small C program | [verification/crushing_trial](../../verification/crushing_trial), written during the first trial | Follows the motion in tiny steps |
| fedoo | [Other authors](https://github.com/3MAH/fedoo) | Finds the balance of forces step by step |

The curves of the last two were stored before the engine of this project existed.

## Result

| Cell | Stress at 20% | Difference to the C program | Difference to fedoo |
| --- | --- | --- | --- |
| 0 | 21.0 MPa | 0.12% | 1.2% |
| 1 | 35.2 MPa | 0.19% | 1.7% |
| 2 | 41.4 MPa | 0.21% | 1.7% |
| 3 | 46.4 MPa | 1.1% | 2.7% |

A difference is the typical gap between two curves, as a share of their typical height ([formula](../../docs/design.md)). The engine lost or gained less than one part in 100,000 of the energy that was put in.

Part of the gap to fedoo has a known cause: these stored curves use another definition of stress. The [comparison of the two engines](../engine_comparison) explains it.

## Limits

- The C program and the engine use the same type of element, because the engine followed the same written specification. Their agreement proves that the code does what the specification says. Only fedoo is a fully separate check.
- The curves were calculated at twice the normal speed, to save time. The energy of motion stayed below 0.3% of the stored energy.
- The test ends at 20% compression.

## Repeat it

```bash
python studies/crushing_comparison/run.py out --set speed=2e-3
```

This takes about ten minutes on one processor core. `results/` holds the table and the curves.
