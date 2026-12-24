# Compare methods that create designs

Suppose that two programs claim to design lattices with a wanted stiffness or a wanted stress-strain curve. Which one is better? This guide shows a comparison that is fair to both. The rules are explained in [How MetaReferee works](../design.md#10-fair-comparison-of-methods).

## The rules in short

1. Give both methods the same targets.
2. Decide beforehand how many designs each method may try per target, and state this number.
3. Test every design with the same recipe. Use the referee's values, never the values that a method claims.
4. A design that is missing, invalid or impossible to calculate counts as an error of 1. Nobody gains by staying silent.
5. Count each target once, not each design.

## A small example

Each method returned one design per target. The errors come from cards or from `metareferee compare`:

```python
import numpy as np

from metareferee.metrics.curves import summarise
from metareferee.stats.compare import paired_difference, rank_methods, targets_needed

# one number per target; None means that the design was invalid
first = [0.12, 0.08, 0.31, None, 0.15, 0.22, 0.09, 0.18, 0.27, 0.11]
second = [0.10, 0.12, 0.25, 0.40, 0.19, 0.20, 0.14, 0.16, 0.33, 0.13]

print(summarise(first))
print(summarise(second))

capped = [np.array([1.0 if e is None else min(e, 1.0) for e in errors]) for errors in (first, second)]
difference = paired_difference(*capped)
print(difference, "tied" if difference.tied else "clearly different")

for place in rank_methods({"first": capped[0], "second": capped[1]}):
    print(place.method, f"rank {place.best_rank} to {place.worst_rank}")

print("Targets needed to see a difference of 0.02:", targets_needed(spread=0.15, difference=0.02))
```

With only ten targets, the two methods come out as tied, although their averages differ. The last line says how many targets a clear answer needs: about 440 for a difference of 0.02.

## What to report

- the average capped error, with its range
- the median error, and the share of targets with an error below 0.10
- the number of invalid designs
- the number of tries per target
- the time and the number of simulations that were needed to train the method

Do not combine different tests into one overall number. A method can be good at stiffness and bad at crushing, and an average would hide this.
