"""The example programs must agree with the package."""

import pathlib
import runpy

import pytest

from metareferee.engines.beams import lattice_stiffness
from metareferee.geometry.library import textbook
from metareferee.metrics.stiffness import stiffness_figures

EXAMPLES = pathlib.Path(__file__).parents[1] / "examples"


def test_the_referee_in_one_file_gives_the_same_numbers(capsys):
    m = runpy.run_path(str(EXAMPLES / "referee_in_200_lines.py"))
    between = m["struts_between_neighbours"]
    faces = [(0, 0, 0), (0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)]
    for name, (joints, struts) in {
        "simple-cubic": between([(0, 0, 0)], 1.0),
        "body-centred": between([(0, 0, 0), (0.5, 0.5, 0.5)], 0.75**0.5),
        "octet": between(faces, 0.5**0.5),
    }.items():
        d = textbook(name, density=0.05, cell_mm=1.0)
        c = lattice_stiffness(d.shape, d.cell_mm, beams="slender")
        full = stiffness_figures(c, 0.05, 1.0, 0.3).limit_share
        assert m["referee"](name, joints, struts, 0.05) == pytest.approx(full, rel=1e-6)
    assert m["referee"]("two halves", *between([(0, 0, 0), (0.5, 0.5, 0.5)], 1.0), 0.05) is None
    assert "separate parts" in capsys.readouterr().out
    assert len((EXAMPLES / "referee_in_200_lines.py").read_text().splitlines()) <= 200
