# Reference values

A referee must be right, so its engines are compared with numbers that were calculated in another way.

| File | What it does |
| --- | --- |
| `reference_checks.py` | A separate script that calculates 111 reference values with its own formulas. It needs only NumPy and SciPy. |
| `reference_values.json` | The same values with their allowed differences, for use by other programs |

```bash
python verification/reference_checks.py            # a few seconds
python verification/reference_checks.py --large    # also the finer grids
```

The script exists only to test other code. Nothing in `src/` imports or copies it, because a shared mistake would look like agreement. "The brief" in its texts means the written specification from which this project started. The values themselves come from textbook formulas or from the script.

You may use these numbers to test your own solver. Please tell us if one of them does not match.
