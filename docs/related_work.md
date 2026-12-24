# Related projects

Last search: 24 December 2026. The search is repeated at each stage of the project. No tool was found that simulates designs from different groups again under large deformation and scores them by one set of rules. A search cannot prove that nothing exists, so please open an issue if you know of one.

## Benchmarks and design methods

| Project | What it offers | How MetaReferee relates to it |
| --- | --- | --- |
| [MetamatBench](https://github.com/cjpcool/Metamaterial-Benchmark) | Five datasets, 17 machine-learning methods, geometric and property measures, and a website with a linear finite element calculation | MetaReferee reads its strut files and adds simulation |
| [MetaGen](https://arxiv.org/abs/2508.17568) | A design language, a database of 153,263 designs and tests for models that work with images and text | A possible partner: its designs could be tested here |
| [UniMate](https://arxiv.org/abs/2506.15722) | One model for generating designs and predicting properties, with its own benchmark | Its designs could be tested here |
| [LEIA and MicroPlate](https://arxiv.org/abs/2605.28368) | A benchmark for learned simulators, with rubber-like lattice plates | It tests how well a model imitates a simulation. MetaReferee tests how good a design is. |
| [EngiBench](https://github.com/IDEALLab/EngiBench) | One programming interface for several engineering design problems | It had no unit-cell or crushing problem at the time of the search |
| [VideoMetamaterials](https://github.com/jhbastek/VideoMetamaterials), [DiffuMeta](https://github.com/li-zhengz/DiffusionMetamaterials), [GraphMetaMat](https://github.com/marcomau06/GraphMetaMat) | Methods that design cells for a full stress-strain curve | Each uses its own material, friction and software, so their numbers cannot be compared today. Common rules would allow this. |

## Studies of flaws

| Study | What it offers | How MetaReferee relates to it |
| --- | --- | --- |
| [Glaesener and colleagues, 2023](https://doi.org/10.1016/j.actamat.2023.118918) | How the stiffness of eleven trusses reacts to displaced joints, missing struts, wavy struts and uneven thickness, also with printed samples | [Our study](../studies/imperfect_lattices) uses smaller flaws and asks which part of a ranking survives. Wavy struts are still missing in Track D. |
| [Role of defects in brittle honeycombs](https://arxiv.org/abs/1904.10362) | Measured strut thickness of laser-cut sheets, and tensile strength with flaws | The measured spread of 19% is used in Track D |

## Solvers

| Solver | Licence | Strength |
| --- | --- | --- |
| [fedoo](https://github.com/3MAH/fedoo) | GPL-3.0 | Solids, shells and beams, permanent deformation, periodic cells, and self-contact with friction. It is the second engine for crushing. |
| [FEAX](https://github.com/Naruki-Ichihara/feax) | GPL-3.0 or later | Runs on graphics cards and supports design optimisation |
| [JAX-FEM](https://github.com/deepmodeling/jax-fem) | GPL-3.0 | Design optimisation through automatic derivatives |
| [PolyFEM](https://github.com/polyfem/polyfem) | MIT | Very robust contact |
| [FEniCSx](https://github.com/FEniCS) | LGPL-3.0 | General library, useful as a third check |

MetaReferee does not compete with these solvers. It needs them, and it can give their developers test cases with known answers.

## Shape generators

Programs such as microgen, MSLattice, FLatt Pack and nTop create lattice shapes. MetaReferee does not create new shapes. It reads the files that such programs export.
