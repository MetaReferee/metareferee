# Plan: do printing flaws change which lattice is the stiffest?

Written on 24 December 2026, before the main calculation. A quick look at ten textbook lattices with 20 copies each came first. It served to test Track D, and it showed that two leading lattices lie very close together.

## Question

Papers often rank designs by the stiffness of a perfect model. Real prints have uneven struts, displaced joints and missing struts. How large must the lead of one lattice over another be, so that it survives these flaws?

## Sample

- **Textbook lattices:** all ten strut lattices of the library, each with a density of 5%, 10% and 20%.
- **Random lattices:** 120 lattices in space with a density of 5%. Each has two to six joints at random places, joined by their shortest connections. Six to fourteen struts meet at a joint on average. A lattice is only used if it is connected in all directions and if no struts cross. The seeds are 1, 2, 3 and so on, until 120 lattices are found.

## Calculation

Track D with recipe `tolerance-stiffness` 0.1 (later 0.2, see below): 100 imperfect copies of 3 × 3 × 3 cells, with 19% spread of the strut thickness, 2% spread of the joint positions, and 1% missing struts. The first number was measured on laser-cut plastic sheets. The other two are assumed.

For the textbook lattices, each kind of flaw is also applied alone.

## Main results

1. For all pairs of random lattices: the share of pairs whose order changes when the value that 90% of the copies exceed takes the place of the perfect stiffness, sorted by the lead of the better perfect lattice.
2. **The safe lead:** the smallest lead above which fewer than 5% of the pairs change their order.
3. For the textbook lattices: the retention, and every change of order within the same density.

## Changed after the first calculation: recipe 0.2

The first calculation used recipe 0.1. It removed a fixed number of struts, namely 1% of all struts, rounded to a whole number. For small blocks, this rounding is unfair: the simple cubic block has 81 struts and lost 1.2% of them, the square block has 18 walls and lost none, and the honeycomb block has 54 walls and lost 1.9%. In recipe 0.2, each strut has a chance of 1% to be missing, so every lattice loses the same share on average. The whole study was calculated again. The sample and the main results stayed the same.

A later addition compares the simple cubic and the body-centred lattice with 1,000 copies each, because the first calculation showed that they change places.

## Limits that are known beforehand

- The beam method is used, so solid joints are ignored.
- The size of the flaws does not belong to a certain printer. The study is repeated with half and with twice the flaws, to show how much the answer depends on this assumption. This applies to the first 60 random lattices.
- The stiffness is averaged over all directions.
