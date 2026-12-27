"""The page on which visitors draw a cell: the part that runs in their browser, and the engine without Warp."""

import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

WEBSITE = pathlib.Path(__file__).parents[1] / "website"
sys.path.insert(0, str(WEBSITE))
import build  # noqa: E402
import in_browser  # noqa: E402

N = in_browser.PIXELS


def squares(width=12):
    solid = np.zeros((N, N), bool)
    solid[:width], solid[:, :width] = True, True
    return solid


def as_text(solid):
    return "".join("1" if v else "0" for v in solid.T[::-1].ravel())


@pytest.fixture(scope="module")
def told():
    solid = squares()
    solid[50:53, 60:62] = True  # a loose piece
    messages = []
    answer = json.loads(
        in_browser.from_page(as_text(solid), lambda kind, what: messages.append((kind, json.loads(what))))
    )
    return answer["result"], messages


def test_the_page_gets_shapes_and_a_curve(told):
    result, messages = told
    frames = [what for kind, what in messages if kind == "frame"]
    strains = [f["strain"] for f in frames]
    assert strains[0] < 0.01 and strains == sorted(strains) and strains[-1] == pytest.approx(0.4, abs=0.005)
    assert {len(f["holes"]) for f in frames} == {4}  # 2 x 2 cells with one hole each
    assert all(len(h) == 2 * len(b) for f in frames for h, b in zip(f["holes"], f["bent"]))
    assert frames[-1]["size"][1] == pytest.approx(3000 * (1 - strains[-1]), abs=2)
    assert result["loose"] == 6 and result["density"] == pytest.approx(1 - (1 - 12 / N) ** 2, abs=1e-4)
    curve = np.interp(strains[1:], np.linspace(0, result["strain"], len(result["stress"])), result["stress"])
    assert np.abs(curve - [f["stress"] for f in frames[1:]]).max() < 0.1 * max(result["stress"])


def test_the_saved_cell_is_the_drawn_one(told, tmp_path):
    from metareferee.core.design import Design

    (tmp_path / "my-cell.json").write_text(told[0]["design"])
    assert (Design.load(tmp_path / "my-cell.json").shape.solid == squares()).all()


@pytest.mark.parametrize(
    ("solid", "reason"),
    [
        (np.zeros((N, N), bool), "empty"),
        (np.arange(N)[:, None] < np.full(N, 20), "hang together"),  # walls in one direction only
        (squares(1), "thin"),
        (squares(60), "no lattice"),
    ],
)
def test_pictures_that_cannot_be_tested(solid, reason):
    answer = json.loads(in_browser.from_page(as_text(solid), lambda kind, what: None))
    assert reason in answer["refused"]


def test_patterns_are_stored_as_the_page_reads_them():
    import base64

    for text in build.patterns().values():
        bits = np.unpackbits(np.frombuffer(base64.urlsafe_b64decode(text), np.uint8))
        assert len(text) == 1536 and in_browser.connected(bits.reshape(N, N)[::-1].T == 1)[1] == 0


def test_the_engine_gives_the_same_answer_without_warp(told):
    """A browser has no Warp. Plain arrays take its place, and the C version of the engine does the work."""
    program = (
        "import sys, json; sys.modules['warp'] = None; sys.path.insert(0, sys.argv[1]); import in_browser\n"
        "from metareferee.engines.native import crush, plain\n"
        "assert crush.wp is plain\n"
        "print(in_browser.from_page(sys.stdin.read(), lambda kind, what: None))"
    )
    run = subprocess.run(
        [sys.executable, "-c", program, str(WEBSITE)], input=as_text(squares()), text=True, capture_output=True
    )
    assert run.returncode == 0, run.stderr[-500:]
    assert json.loads(run.stdout)["result"]["stress"] == told[0]["stress"]


def test_the_quick_guess_comes_without_a_test(told):
    """The guess for the drawn cell lies near the curve of the quick test, and bad drawings get the same answers."""
    guess = json.loads(in_browser.guess_from_page(as_text(squares())))["guess"]
    low, middle, high = (np.array(guess[k]) for k in ("low", "stress", "high"))
    assert len(middle) == 41 and (low <= middle).all() and (middle <= high).all() and guess["strain"] == 0.4
    assert guess["energy"][1] == pytest.approx(np.trapezoid(middle, np.linspace(0, 0.4, 41)), abs=1e-3)
    assert guess["energy"][1] == pytest.approx(told[0]["energy"], rel=0.5)
    assert "empty" in json.loads(in_browser.guess_from_page("0" * N * N))["refused"]
