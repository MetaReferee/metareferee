"""The example programs must agree with the package."""

import json
import pathlib
import runpy

import numpy as np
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


def test_the_animation_of_a_crushing_test(tmp_path, monkeypatch, capsys):
    pytest.importorskip("matplotlib")
    from PIL import Image

    film = runpy.run_path(str(EXAMPLES / "crushing_film.py"))
    monkeypatch.setitem(film["main"].__globals__, "PICTURES", 4)
    out = tmp_path / "square.gif"
    monkeypatch.setattr("sys.argv", ["film", "square", "0.3", str(out), "--block", "1", "--strain", "0.01"])
    film["main"]()
    assert "Saved 4 pictures" in capsys.readouterr().out
    with Image.open(out) as g:
        assert g.n_frames == 4 and g.size == (960, 440)
        first, last = [np.asarray((g.seek(k), g.convert("RGB"))[1], int) for k in (0, 3)]
    # the pictures differ in the shape on the left and in the diagram on the right, but not in the title
    assert (abs(first - last)[45:390, :480] > 60).any() and (abs(first - last)[80:360, 600:] > 60).any()
    assert not (abs(first - last)[:30] > 60).any()


def run_notebook(name, pyplot, shorter=()):
    """Run all cells of a notebook, but not those that install the package. shorter: texts that make it quicker."""
    notebook, names = json.loads((EXAMPLES / name).read_text(encoding="utf-8")), {"__name__": "notebook"}
    for k, cell in enumerate(notebook["cells"]):
        text = "".join(cell["source"])
        if cell["cell_type"] == "code" and "only-once" not in cell["metadata"].get("tags", []):
            for old, new in shorter:
                text = text.replace(old, new)
            exec(compile(text, f"cell {k} of {name}", "exec"), names)
    pyplot.close("all")
    printed = [out["text"] for c in notebook["cells"] for out in c.get("outputs", []) if out["output_type"] == "stream"]
    return names, ["".join(p) for p in printed]


def test_the_first_steps_with_the_data_set_run(monkeypatch, capsys):
    """The notebook for beginners: every cell runs, and its small program is better than looking at the weight only."""
    pyplot = pytest.importorskip("matplotlib.pyplot")
    monkeypatch.chdir(EXAMPLES.parent)
    monkeypatch.setattr(pyplot, "show", lambda: pyplot.close("all"))
    names, printed = run_notebook("first_steps_mr_2d.ipynb", pyplot)
    assert names["result"]["capped_error"] < 0.2 and names["result"]["best_tenth_found"] >= 0.5
    assert printed[-1] in capsys.readouterr().out  # the notebook shows what the program prints today


def test_the_notebook_that_designs_a_cell_runs(monkeypatch, tmp_path):
    """With fewer trials than in the notebook, so that the test is short."""
    pyplot = pytest.importorskip("matplotlib.pyplot")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pyplot, "show", lambda: pyplot.close("all"))
    names, _ = run_notebook("design_a_cell.ipynb", pyplot, [("range(120)", "range(10)"), ("range(40)", "range(2)")])
    assert all(names["better"][f][0] <= names["found"][f][0] for f in names["found"])
    assert names["teacher"].spent["rough"] == len(names["found"]) and (tmp_path / "my-cell.npy").is_file()
