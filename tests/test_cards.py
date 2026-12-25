"""Cards: content, tampering, signatures, the web page and the badge."""

import json
import re

import numpy as np
import pytest

from metareferee.cards.card import Card, plain, sign, signature_ok
from metareferee.cards.page import _shown, badge, card_page, curve_svg
from metareferee.cards.picture import design_png
from metareferee.core.design import Design
from metareferee.core.result import RawResult
from metareferee.errors import FileError
from metareferee.geometry.library import textbook
from metareferee.tracks import run_track


@pytest.fixture(scope="module")
def scored():
    design = textbook("honeycomb", density=0.1)
    return design, *run_track("L", design, quick=True)


def test_a_card_can_be_saved_and_read_back(scored, tmp_path):
    _, card, _ = scored
    card.save(tmp_path / "a.json")
    again = Card.load(tmp_path / "a.json")
    assert again.content_hash == card.content_hash and again.to_dict() == card.to_dict()
    assert again.verdict == "scored" and "not a safety certificate" in " ".join(again.notes)


def test_a_changed_number_is_noticed(scored, tmp_path):
    _, card, _ = scored
    data = card.to_dict()
    data["results"]["highest_MPa"] *= 2
    (tmp_path / "a.json").write_text(json.dumps(data))
    with pytest.raises(FileError, match="changed after it was written"):
        Card.load(tmp_path / "a.json")


def test_special_numbers_become_null():
    assert plain({"a": float("nan"), "b": np.array([1.0, np.inf]), "c": (np.int64(3), "x")}) == {
        "a": None,
        "b": [1.0, None],
        "c": [3, "x"],
    }


def test_signatures(scored, tmp_path):
    pytest.importorskip("cryptography")
    from cryptography.hazmat.primitives import serialization as ser
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    _, card, _ = scored
    card = Card(**{**card.__dict__, "notes": list(card.notes)})
    assert not signature_ok(card)
    pem = Ed25519PrivateKey.generate().private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8, ser.NoEncryption())
    (tmp_path / "key.pem").write_bytes(pem)
    sign(card, tmp_path / "key.pem")
    assert signature_ok(card) and b"PRIVATE" not in json.dumps(card.to_dict()).encode()
    card.save(tmp_path / "a.json")
    assert signature_ok(Card.load(tmp_path / "a.json"))
    card.notes.append("Changed after signing.")
    assert not signature_ok(card)
    (tmp_path / "bad.pem").write_text("nonsense")
    with pytest.raises(FileError, match="cannot be read"):
        sign(card, tmp_path / "bad.pem")


def test_the_page_shows_the_result_and_runs_no_code(scored):
    design, _, _ = scored
    evil = Design("<script>alert(1)</script>", design.shape, design.cell_mm)
    card, raw = run_track("L", evil, quick=True)
    page = card_page(card, raw, evil)
    assert "<script" not in page and "&lt;script&gt;" in page
    assert not re.search(r"(src|href)=['\"]?https?:", page)  # nothing is loaded from the internet
    assert f"{card.results['highest_MPa']:.4g}" in page and card.to_dict()["card_id"] in page
    assert "<script" not in badge(card) and "scored" in badge(card)


def test_a_rejected_design_gets_a_page_with_the_reason():
    solid = np.zeros((8, 8), bool)
    solid[:, 2] = True  # a layer that never touches the next one along the load
    from metareferee.core.design import Grid

    design = Design("layer", Grid(solid), 10 * np.eye(2))
    card, raw = run_track("L", design)
    assert card.verdict == "rejected" and card.reasons and not raw and not card.results
    assert card.reasons[0].split(".")[0] in card_page(card, raw, design)


def test_the_page_leaves_out_curves_and_matrices_and_shows_ratios_as_a_range():
    assert _shown([[1, 2, 3]] * 3) is None and _shown([0.1] * 101) is None
    assert _shown([1.0, 2.0, 3.0]) == "1, 2, 3" and _shown(None) == "not reached"
    assert _shown({"12": -0.5, "21": -0.25}) == "-0.5 to -0.25" and _shown({"12": 0.3, "21": 0.3}) == "0.3"
    assert _shown({"12": None}) == "not reached"


def test_the_curve_picture():
    x = np.linspace(0, 0.5, 60)
    raw = [
        RawResult("d", "r", name, "1", "completed", history={"strain": x, "stress_MPa": s * np.sin(3 * x)})
        for name, s in (("one", 1.0), ("two", 1.1))
    ]
    picture = curve_svg(raw)
    assert picture.count("<polyline") == 2 and "50%" in picture and "stress in MPa" in picture
    assert curve_svg([]) == ""
    three = curve_svg([raw[0], raw[0], raw[1]])  # two meshes of the first engine, then the second engine
    assert three == picture and ">two<" in three
    assert ">one, coarser mesh<" in curve_svg([raw[0], raw[0]]) and curve_svg(raw[:1]).count("<polyline") == 1


@pytest.mark.parametrize("name", ["octet", "gyroid", "honeycomb"])
def test_pictures_are_png_files(name):
    data = design_png(textbook(name, density=0.2), 60)
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 300
