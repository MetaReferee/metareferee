# Runs

Large calculations run on computers of GitHub. Each run has a public page with its settings, its running time and everything that it printed. GitHub deletes these pages after some months, so the results are also stored in this repository. The number of the code version leads to the exact program.

| Purpose | Run | Code version | Result |
| --- | --- | --- | --- |
| Long checks | [51663349375](https://github.com/MetaReferee/metareferee/actions/runs/51663349375) | `866b183` | A million damaged files for each of 8 readers: no failure. Second sample of planted errors: 78.2% noticed in calculations. Then tests were added. |
| Long checks | [51676396383](https://github.com/MetaReferee/metareferee/actions/runs/51676396383) | `523d5fb` | A second million damaged files for each reader: no failure. Third sample of planted errors: 91.9% noticed in calculations, 90.0% in all parts. The larger reference cases passed. |
| Flawed lattices | [51673129079](https://github.com/MetaReferee/metareferee/actions/runs/51673129079) | `759dca9` | [studies/imperfect_lattices](../../studies/imperfect_lattices) |
| Plane cells, second round | [51663304279](https://github.com/MetaReferee/metareferee/actions/runs/51663304279) | `e997e0e` | [studies/plane_calibration](../../studies/plane_calibration), `results/round_2.csv`. One of 20 cells was not finished. |
| Speed and contact, first round | [51674107171](https://github.com/MetaReferee/metareferee/actions/runs/51674107171) | `9995915` | [studies/speed_and_contact](../../studies/speed_and_contact), `results/round_1.csv`. Two of 20 cells were not finished. |
| Flawed plane cells | [51673128988](https://github.com/MetaReferee/metareferee/actions/runs/51673128988) | `759dca9` | [studies/imperfect_crushing](../../studies/imperfect_crushing) |
| Plane cells, third round | [51686120990](https://github.com/MetaReferee/metareferee/actions/runs/51686120990) | `46fb8f1` | [studies/plane_calibration](../../studies/plane_calibration) |
| Speed and contact, second round | [51686133156](https://github.com/MetaReferee/metareferee/actions/runs/51686133156) | `46fb8f1` | [studies/speed_and_contact](../../studies/speed_and_contact) |
| Flawed plane cells, second round | [51698497247](https://github.com/MetaReferee/metareferee/actions/runs/51698497247) | `804ad67` | [studies/imperfect_crushing](../../studies/imperfect_crushing). Cell 104 was not finished. |
| Plane cells, second engine after its repair | [51714711342](https://github.com/MetaReferee/metareferee/actions/runs/51714711342) | `430a4e1` | [studies/plane_calibration](../../studies/plane_calibration), `results/round_3.csv` |
| Rules of the test | [51709623695](https://github.com/MetaReferee/metareferee/actions/runs/51709623695) | `8339643` | [studies/rules_matter](../../studies/rules_matter) |
| Rules of the test, only "two plates", repeated | [51736882890](https://github.com/MetaReferee/metareferee/actions/runs/51736882890) | `5e7ed0b` | [studies/rules_matter](../../studies/rules_matter) |
| Example cards | [51717949132](https://github.com/MetaReferee/metareferee/actions/runs/51717949132) | `575ee44` | [examples/cards](../../examples/cards) |
| One cell or a block, twelve new cells | [51755767149](https://github.com/MetaReferee/metareferee/actions/runs/51755767149) | `7a99039` | [studies/one_cell_or_block](../../studies/one_cell_or_block) |
| Rubber sheets with holes | [51737883246](https://github.com/MetaReferee/metareferee/actions/runs/51737883246) | `ab0144c` | [studies/holes_in_rubber](../../studies/holes_in_rubber). The computer of one planned run was switched off, so this run was repeated on the development computer. |
| Single runs, repeated with the corrected engine | [51776158537](https://github.com/MetaReferee/metareferee/actions/runs/51776158537) | `6834b01` | [studies/rules_matter](../../studies/rules_matter) and [studies/one_cell_or_block](../../studies/one_cell_or_block): nine runs whose energy account was off, and eleven others as a control |
| Example cards, made with the corrected engine | [51776177722](https://github.com/MetaReferee/metareferee/actions/runs/51776177722) | `6834b01` | [examples/cards](../../examples/cards) |
| Flawed plane cells, third round, with the corrected engine | [51776190286](https://github.com/MetaReferee/metareferee/actions/runs/51776190286) | `6834b01` | A comparison with the second round |
| Planted errors, a new sample (seed 5) | [51776244902](https://github.com/MetaReferee/metareferee/actions/runs/51776244902) | `10d7ea7` | [GATES.md](../GATES.md) |

All runs took place on 24 and 25 December 2026. They used the ordinary computers that GitHub offers to public projects free of charge, with four processor cores and without a graphics card.

Some calculations ran on the development computer, with two processor cores: [studies/stiffness_resolution](../../studies/stiffness_resolution), [studies/engine_comparison](../../studies/engine_comparison), a part of [studies/holes_in_rubber](../../studies/holes_in_rubber) and the fourth sample of planted errors (seed 4, code version `804ad67`). The time limit stopped this sample after 268 of 360 errors, and 94.1% of them were noticed.
