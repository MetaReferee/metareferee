# Does the beam method agree with a published catalogue?

**Answer.** Yes for 95 in 100 trusses, within 1%. The typical difference is 0.23%.

## What was compared

T. S. Lumpe and T. Stankovic published a catalogue of trusses that repeat in all directions, together with the stiffness of each one ([Exploring the property space of periodic cellular structures based on crystal networks](https://doi.org/10.1073/pnas.2003504118), 2021). We calculated the stiffness of the same trusses again with the beam method of this project. Both sides use slender struts, a solid share of 1% and a Poisson's ratio of 0.3.

The table came from a collection that other researchers use for training computer models. It holds 17,262 trusses. We calculated 17,204 of them. The table states no values for 40 trusses, and 18 have more than 400 struts and were left out.

## Result

Each truss has six stiffness values, three for pulling and three for shearing. The value with the largest difference counts for the whole truss.

| Trusses | Number | Typical difference | Within 1% | More than 5% |
| --- | --- | --- | --- | --- |
| All | 17,204 | 0.23% | 95.0% | 799 |
| Struts cross each other somewhere | 2,024 | 0.25% | 90.2% | 187 |
| No struts cross | 15,180 | 0.22% | 95.6% | 612 |

## What the result means

- **It supports the calculation.** Two groups wrote two programs, and they agree closely for trusses of very different kinds.
- **It does not prove the theory.** Both programs treat struts as slender beams. For thick struts, this theory is too rough, and MetaReferee then trusts its second method more.
- **The larger differences are not explained here.** Their cause may lie in our method, in the copy of the table that we used, or in two ways to read the same cell. Our [rules](../../GOVERNANCE.md) say that other researchers see such results first and have 30 days to answer. The list will be published after that, together with their reply.

## How to repeat it

The table is not part of this repository, because its licence is not confirmed. If you have your own copy, this command repeats the comparison in less than an hour:

```bash
python verification/compare_truss_catalogue.py data.pkl comparison.csv
```

The script never runs code from the file. It accepts only lists, texts and numbers.
