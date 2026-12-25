# Work of others that this project builds on

Versions and licences were read from the installed packages and from the source pages on 24 December 2026. Every row names the licence and the credit that it asks for.

## Software that the main package needs

| Package | Version used for testing | Licence | Role |
| --- | --- | --- | --- |
| [NumPy](https://numpy.org) | 2.5.5 | BSD-3-Clause and other free licences for small parts | Calculations with arrays |
| [SciPy](https://scipy.org) | 1.18.1 | BSD | Equation solvers, distances and statistics |
| [NVIDIA Warp](https://github.com/NVIDIA/warp) | 1.20.1 | Apache-2.0 | Fast simulation on processors and graphics cards |
| [jsonschema](https://github.com/python-jsonschema/jsonschema) | 4.26.0 | MIT | Checks files against the published formats |
| [PyYAML](https://pyyaml.org) | 6.0.5 | MIT | Reads recipes and material cards |

`tools/check_licences.py` runs on every change. It stops the build if software under the GPL or AGPL enters the main package.

## Software for optional functions, tests and development

| Package | Version | Licence | Role |
| --- | --- | --- | --- |
| [cryptography](https://cryptography.io) | 51.0.1 | Apache-2.0 or BSD-3-Clause | Optional signatures on cards |
| [pytest](https://pytest.org), pytest-cov | 9.2.0, 7.1.0 | MIT | Tests |
| [Hypothesis](https://hypothesis.works) | 6.178.0 | MPL-2.0 | Tests with random inputs |
| [Ruff](https://github.com/astral-sh/ruff), [mypy](https://mypy-lang.org) | 0.17.8, 2.5.0 | MIT | Checks of the code |

## Separate programs

| Program | Version | Licence | Role |
| --- | --- | --- | --- |
| [fedoo](https://github.com/3MAH/fedoo) and [simcoon](https://github.com/3MAH/simcoon) | 1.3.0 and 2.7.1 | GPL-3.0, and GPL-3.0 or later | Second engine for crushing. It runs as a separate program and exchanges files only. The plug-in in `plugins/metareferee-engine-fedoo` is therefore under the GPL as well. |
| [CalculiX](http://www.calculix.de) | 2.21 | GPL-2.0 or later | Third opinion about crushing curves, only in `verification/third_solver.py`. It is not part of the package. If it is installed on the computer, it runs as a separate program and exchanges files only. |

## Files that only the website hands out

The page on which visitors crush their own cell needs Python inside the browser. The program `website/browser_files.py` collects these files when the website is built. They lie on our own website, and this repository does not contain them.

| Package | Version | Licence | Role |
| --- | --- | --- | --- |
| [Pyodide](https://pyodide.org) | 314.0.8 | MPL-2.0. The source code is at [github.com/pyodide/pyodide](https://github.com/pyodide/pyodide). | Python for browsers |
| [Python](https://www.python.org) and its standard library, as a part of Pyodide | | Python Software Foundation Licence | Runs our program |
| NumPy, SciPy | 2.4.6, 1.18.0 | BSD | Calculations |
| PyYAML, jsonschema, jsonschema-specifications, referencing, rpds-py, attrs, six, pyrsistent | See the file `pyodide-lock.json` on the website | MIT | Reading and checking of files |
| typing-extensions | 4.15.0 | Python Software Foundation Licence | A helper of the packages above |

The versions differ from the ones above, because Pyodide brings its own.

## Data and recipes

| Item | Source | Licence | Where it is used |
| --- | --- | --- | --- |
| Plastic material table | [VideoMetamaterials](https://github.com/jhbastek/VideoMetamaterials), file `abaqus/abaqus_script.py`, by J.-H. Bastek and D. M. Kochmann | MIT, copyright 2023 Jan-Hendrik Bastek | `house-plastic-1` |
| Stress of printed stainless steel 316L | J. Liu and others, 2024, see the source in `src/metareferee/data/materials/house-steel-1.yaml` | CC BY 4.0 | `house-steel-1`. We calculated single points from the formula in the paper. |
| Recipe for random pixel cells | The same project | MIT | Test cells for crushing. This is our own program after their description, and it draws other random numbers. |
| Constants of the rubber law | [Wallpaper-group dataset](https://zenodo.org/records/15849549) and its [paper](https://arxiv.org/abs/2507.11195). The law and the constants come from K. Bertoldi and others, [2008](https://doi.org/10.1016/j.jmps.2008.03.006). | CC BY 4.0 for the dataset | `house-rubber-1` |
| Sizes and measured results of five rubber samples | K. Bertoldi, M. C. Boyce, S. Deschanel, S. M. Prange and T. Mullin, [2008](https://doi.org/10.1016/j.jmps.2008.03.006) | Single numbers from the text of an article, with its source | `studies/holes_in_rubber` |

## Notices

The MIT licence asks that its text travels with the material that it covers. For the parts named above:

> Copyright (c) 2023 Jan-Hendrik Bastek
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

The website in the folder `website` contains the typeface **Archivo** (Copyright 2020 The Archivo Project Authors, https://github.com/Omnibus-Type/Archivo) under the SIL Open Font Licence 1.1. The full text stands in [website/archivo-licence.txt](website/archivo-licence.txt).

Product names such as Abaqus, Ansys, COMSOL and LS-DYNA belong to their owners. Naming them here does not mean that their owners support this project.
