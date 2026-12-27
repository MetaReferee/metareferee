# Data sets

## Our own

Other collections use different test rules, so their curves cannot be compared with each other. Each of our collections follows one set of rules, and everybody may use them.

| Data set | Contents | Licence |
| --- | --- | --- |
| [MR-2D](../datasets/mr_2d) | 5,000 plane cells of a hard plastic with the curve of a crushing test, and 25,000 further cells with a rougher test | CC BY 4.0 |
| [MR-Truss](../datasets/mr_truss) | 4,766 lattices of struts in space with their stiffness and the curve of a quick crushing test. Version 0.1 has a known error in some curves, and a new version will follow. | CC BY 4.0 |

## Published data sets of other groups, and what their licences allow

This part is the licence audit of the project. "Read" means that the licence was read on the source page or in the repository on 24 December 2026. A dataset without a clear licence is not used.

| Dataset | Contents | Size | Licence | Audit |
| --- | --- | --- | --- | --- |
| [VideoMetamaterials data](https://www.research-collection.ethz.ch/handle/20.500.11850/629716) | 2D plastic cells with curves and full deformation fields | 9.9 GB, plus a trained model of 547 MB | CC BY 4.0, code MIT | Licence read. The pictures and curves were downloaded on 25 December 2026 by a computer of GitHub, for the comparison in [validation](../validation). Nothing of them is stored here. |
| [DiffuMeta data](https://www.research-collection.ethz.ch/handle/20.500.11850/746797) | 23,534 surface equations with crushing curves and stiffness | 25.9 MB, plus a trained model of 115 MB | CC BY 4.0, code MIT | Licence read. The tables were downloaded on 25 December 2026 by a computer of GitHub, for a comparison that is being prepared in [validation](../validation). Nothing of them is stored here. |
| [Wallpaper-group dataset](https://zenodo.org/records/15849549), version 5 | 1,020 perforated rubber sheets with 12,240 stretch paths. Every path stops at first contact. | 46.0 GB | CC BY 4.0 | Licence read. Every tenth sheet was downloaded on 27 December 2026 by computers of GitHub, for a comparison that is being prepared in [validation](../validation). Nothing of them is stored here. |
| [GraphMetaMat data](https://doi.org/10.6084/m9.figshare.28773806) | About 3,000 trusses with crushing or vibration curves | Not checked | Code MIT, data not confirmed | **Do not use** until the licence on the data page has been read. |
| [MetamatBench collections](https://github.com/cjpcool/Metamaterial-Benchmark) | Five sets, mostly truss stiffness | Varies | Code MIT. The licences of the original records are not confirmed. | Only for private comparison on your own computer. Never copied into this repository. |
| [Truss catalogue of Lumpe and Stankovic](https://doi.org/10.1073/pnas.2003504118), a part of the collections above | 17,262 trusses with stiffness from a beam model | 8 MB | Not confirmed, because the [data page](https://doi.org/10.3929/ethz-b-000457598) gave an error | As above. `verification/compare_truss_catalogue.py` reads your own copy. |
| [MetaGen database](https://arxiv.org/abs/2508.17568) | 153,263 design programs with stiffness | Not checked | Not checked | **Do not use** yet. |
| [Compression tests of tensegrity-inspired lattices](https://doi.org/10.17632/9ng522f6wf.1) | Measured force and displacement for four designs with five samples each | Not checked | CC BY 4.0 | Licence read. Files not opened yet. A candidate for the comparison with real tests. |
| [Pressed lattices of printed plastic](https://zenodo.org/records/14725395) by L. Doyle and others, 2025 | Measured curves of 30 lattices of tough PLA from a filament printer, three samples each, with many shapes and weights | 18 MB | CC BY 4.0 | Licence read on 27 December 2026. Chosen for a [comparison with a real test](../studies/printed_lattices). We open the curves only after our own calculations are stored. |
| [Pressed lattices of printed steel](https://zenodo.org/records/21704689) by P. Koudelka and others, 2026 | Measured curves of three lattices of stainless steel 316L from a laser printer, at three speeds, with the drawings of their cells | 5.8 GB, without the scans less than 5 MB | CC BY 4.0 | Licence read on 27 December 2026. Chosen for a comparison with a real test. |
| [Paper on rubber sheets with holes](https://doi.org/10.1016/j.jmps.2008.03.006) by K. Bertoldi and others, 2008 | Sizes, material law and measured results of five pressed rubber samples | A few numbers | Article of a publisher, all rights reserved | We use only single numbers from its text and name the source. No picture and no curve was copied. See [the study](../studies/holes_in_rubber). |

### Traps that were found in the published files

1. Several datasets are Python pickle files, which can run code when they are opened. MetaReferee never opens them. Convert such a file once, in a container without network access, to `.npz`.
2. Strut graphs often hold no strut thickness. It must be worked out from the stated density, and there are two ways to count the density: with or without correcting for the overlap of struts at their joints. MetaReferee counts without correction and says so.
3. Some pixel files hold one quarter of a cell, and others hold the full mirrored cell.
4. The paper of the wallpaper-group dataset gives its material constants in megapascals while the guide to its code says kilopascals. The older paper on the same rubber (K. Bertoldi and others, see above) confirms megapascals.

## Rules for data in this repository

- Files of other groups are never copied into this repository. Scripts read your own copy, and checksums make sure that everybody uses the same file.
- Each design keeps a note about its origin, so that credit is given automatically.
- Curves that were read from a printed picture get an extra uncertainty of at least 2% of the peak stress.
