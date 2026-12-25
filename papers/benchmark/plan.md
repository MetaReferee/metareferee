# Plan for the benchmark paper

**Working title:** *Do crushing results of metamaterial design methods survive a common set of rules?*

This is a plan and not a draft, because the main results do not exist yet. It was written on 25 December 2026, before the first published method was scored.

## The question

Several methods design cells for a wanted stress-strain curve. Each paper reports small errors, but each one uses its own simulation. What happens to these errors, and to the order of the methods, if all designs are crushed by the same rules?

## The main measure

The capped curve error of [Track T](../../docs/design.md#15-measurements), averaged over the 200 targets of the set `mr-2d-test`, with 1 and with 10 tries per target. Each target counts as one observation. The ranges come from drawing the targets again, and methods that cannot be separated share a rank.

## What will be reported in any case

1. The score of every method that was tested, also if it is bad for our own baselines.
2. All designs that fell apart, could not be printed or gave no certain result.
3. The share of the ranking that changes with a finer mesh, with the second engine and with small flaws of the outline.
4. The error as a function of the number of tries.
5. The reply of each group, word for word.

## Who comes first

| Step | Rule |
| --- | --- |
| Our own baselines | They may be published at once, because they belong to us. |
| Published methods | Their authors get their results privately, with all files, at least 30 days before anything becomes public. |
| Methods of the maintainers | Another group has to run them, or the paper names the conflict of interest. |

## Figures

1. From a picture to a card, with the example of two lattices that share all nodes and differ in stiffness by a factor of 29.
2. Curves of the referee against published curves.
3. The two engines against each other, and a third solver for the beginning of the curves.
4. The scores with their rank ranges.
5. The winners before and after small flaws.
6. The error against the number of tries.
7. Simulations against real tests.

## What could go wrong

- **The rules favour one method.** Every method was trained with its own material and friction. A method may do badly here because its training did not match our recipe. So each method is also scored with the recipe that repeats its own rules, if we have one.
- **Targets that nobody can reach.** One in five targets is a wish. They are reported separately.
- **Too few cells.** The plan of the targets says how large a difference between two methods must be to be seen with 200 targets.
