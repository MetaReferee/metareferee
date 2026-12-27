"""The look at files that strangers send in a pull request."""

import importlib.util
import json
import pathlib
import shutil

import numpy as np
import pytest

from metareferee.geometry.library import textbook

ROOT = pathlib.Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("check_submissions", ROOT / "tools/check_submissions.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """The state before the pull request with one submission, and the state after it with a second one."""
    targets = {
        "schema": "metareferee/target-set/1", "name": "small", "track": "T", "public": True, "recipe": "crush-cell-2d",
        "recipe_version": "0.7", "material": "house-plastic-1", "licence": "CC0-1.0", "strain": [0, 0.1, 0.2],
        "targets": [{"name": "one", "kind": "wish", "stress_MPa": [0, 1, 1]}],
    }  # fmt: skip
    monkeypatch.setattr(
        "metareferee.submission.TargetSet.load", lambda name: tool.submission.TargetSet.from_dict(targets)
    )
    about = {
        "schema": "metareferee/submission/1", "method": {"name": "M", "summary": "A test."}, "submitted_by": "N",
        "targets": "small", "tries": 1, "training": {"data": "none", "simulations": 0},
        "designs": {"one": ["designs/a.json"]},
    }  # fmt: skip
    known, incoming = tmp_path / "known", tmp_path / "incoming"
    (known / "submissions/old/designs").mkdir(parents=True)
    (known / "submissions/old/submission.json").write_text(json.dumps(about))
    textbook("honeycomb", density=0.3, cell_mm=5.0).save(known / "submissions/old/designs/a.json")
    shutil.copytree(known, incoming)
    shutil.copytree(known / "submissions/old", incoming / "submissions/new")
    return incoming, known


def test_only_new_folders_are_examined(folders):
    assert tool.examine(*folders) == {"new": []}
    assert "Everything looks right" in tool.text_of(tool.examine(*folders))
    assert tool.examine(folders[1], folders[1]) == {} and "No submission" in tool.text_of({})


def test_strange_files_are_refused(folders):
    new = folders[0] / "submissions/new"
    (new / "run.py").write_text("print('hello')")
    assert "run.py" in tool.examine(*folders)["new"][0]
    (new / "run.py").unlink()
    (new / "large.csv").write_bytes(b"0" * (tool.LARGEST_FILE + 1))
    assert "larger than" in tool.examine(*folders)["new"][0]
    (new / "large.csv").unlink()
    (new / "secret.txt").symlink_to("/etc/passwd")
    assert "link" in tool.examine(*folders)["new"][0]


def test_a_bad_name_and_a_broken_design(folders):
    here = folders[0] / "submissions"
    (here / "new").rename(here / "New Method")
    assert "small letters" in tool.examine(*folders)["New Method"][0]
    (here / "New Method").rename(here / "new")
    solid = np.zeros((16, 16), int)
    solid[:, 2:5] = 1  # a flat layer that carries nothing
    np.save(here / "new/designs/a.npy", solid.astype(bool))
    text = (here / "new/submission.json").read_text().replace("a.json", "a.npy")
    (here / "new/submission.json").write_text(text)
    assert any("carries nothing" in p for p in tool.examine(*folders)["new"])
    (here / "new/submission.json").write_text(text.replace("designs/a.npy", "../old/designs/a.json"))
    assert "must lie inside" in tool.examine(*folders)["new"][0]


def test_predicted_curves_are_examined(folders):
    """Track P: a folder with curves instead of designs. The check does not print the score."""
    good = json.loads((ROOT / "submissions/average-2d-dev/predictions.json").read_text())
    new = folders[0] / "submissions/new"
    shutil.rmtree(new)
    new.mkdir()

    def said(data):
        (new / "predictions.json").write_text(json.dumps(data))
        return tool.examine(*folders)["new"]

    assert said(good) == [] and "error" not in tool.text_of({"new": []})
    first = next(iter(good["curves"]))
    assert "without a curve: 1." in said(good | {"curves": {n: c for n, c in good["curves"].items() if n != first}})[0]
    assert "41 ordinary numbers" in said(good | {"curves": good["curves"] | {first: {"stress_MPa": [0, 1, 2]}}})[0]
    assert "does not belong" in said(good | {"curves": good["curves"] | {"cell-999": {"stress_MPa": [0] * 41}}})[0]
    assert "no set of cells" in said(good | {"set": "../../secret"})[0]


def test_a_long_list_is_cut():
    text = tool.text_of({"x": [f"problem {k}" for k in range(50)]})
    assert text.count("\n- ") == tool.SHOWN + 1 and "30 more" in text
