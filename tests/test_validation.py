"""The replica of a published study, tried with made-up data that has a known answer."""

import hashlib
import http.server
import importlib.util
import json
import pathlib
import threading

import numpy as np
import pytest

from metareferee.core.cards_in import Material, Recipe
from metareferee.engines.native.engine import NativeCrush
from metareferee.geometry.library import random_cell

ROOT = pathlib.Path(__file__).parents[1]


@pytest.fixture(scope="module")
def replica():
    spec = importlib.util.spec_from_file_location("replica_r1", ROOT / "validation/video_metamaterials.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_whole_way_with_made_up_data(replica, tmp_path, capsys):
    """Two "published" curves come from our own engine. The second one is made 20% too high on purpose."""
    changes = {"strain": 0.02, "speed": 8e-3, "element_share": 0.04}
    recipe, plastic, lines, curves = Recipe.load("replica-r1"), Material.load("house-plastic-1"), [], []
    for seed, factor in ((0, 1.0), (1, 1.2)):
        d = random_cell(seed, 24)
        lines.append(",".join(str(int(v)) for v in d.shape.solid[:24, 24:].ravel()))
        h = NativeCrush().run(d, recipe, plastic, **changes).history
        curves.append(
            factor * np.interp(np.linspace(0, 0.02, 11), np.append(0, h["strain"]), np.append(0, h["stress_MPa"]))
        )
    (tmp_path / "geometries.csv").write_text("\n".join(lines) + "\n")
    np.savetxt(tmp_path / "curves.csv", curves, delimiter=",")
    files = [str(tmp_path / n) for n in ("geometries.csv", "curves.csv", "work")]
    replica.main(["pick", *files, "--strain", "0.02"])
    replica.main(["run", files[2], "--set", *(f"{k}={v}" for k, v in changes.items())])
    replica.main(["report", files[2]])
    text = capsys.readouterr().out
    errors = np.genfromtxt(tmp_path / "work/report.csv", delimiter=",", names=True)["error"]
    assert errors == pytest.approx([0, 1 - 1 / 1.2], abs=2e-3)
    assert "2 of 2 designs are finished" in text and "not enough for the gate" in text


def test_the_choice_covers_all_densities_and_curve_types(replica):
    rng = np.random.default_rng(3)
    density, curves = rng.uniform(0.2, 0.8, 5000), np.cumsum(rng.uniform(0, 1, (5000, 51)), axis=1)
    curves[::2, 25:] = curves[::2, 25:26] * np.linspace(1, 0.3, 26)  # half of the curves fall at the end
    rows = replica.choose(density, curves, 50, seed=1)
    assert len(set(rows.tolist())) == 50 and np.array_equal(rows, replica.choose(density, curves, 50, seed=1))
    assert np.histogram(density[rows], bins=np.quantile(density, np.linspace(0, 1, 11)))[0].tolist() == [5] * 10
    falling = (rows % 2 == 0).sum()
    assert 18 <= falling <= 32
    assert replica.choose(density[:7], curves[:7], 50, seed=1).tolist() == list(range(7))


def test_the_recipe_holds_the_published_settings():
    r = Recipe.load("replica-r1")
    assert r.status == "replica" and r.settings["strain"] == 0.2 and r.settings["element_share"] == 0.015
    d = random_cell(2)
    raw = NativeCrush().run(d, r, Material.load("house-plastic-1"), strain=0.015, speed=8e-3, element_share=0.04)
    assert raw.outcome == "completed" and raw.settings["support"] == "plates" and raw.settings["plate_friction"] == 0
    assert abs(raw.health["plate_force_difference"]) < 0.02  # both plates carry the same force
    assert np.abs(raw.history["side_strain"]).max() == 0


@pytest.fixture
def archive(tmp_path):
    """A small imitation of the public interface of the archive, on this computer."""
    content = {"a": b"first file\n", "b": b"second file, a little longer\n"}
    names = {"a": "readme.txt", "b": "lagrangian.zip"}
    streams = [
        {"uuid": k, "name": names[k], "sizeBytes": len(v),
         "checkSum": {"checkSumAlgorithm": "MD5", "value": hashlib.md5(v).hexdigest()}}
        for k, v in content.items()
    ]  # fmt: skip
    answers = {
        "/api/pid/find?id=20.500/1": {"uuid": "item"},
        "/api/core/items/item/bundles?size=100": {
            "_embedded": {"bundles": [{"name": "LICENSE", "uuid": "x"}, {"name": "ORIGINAL", "uuid": "y"}]}
        },
        "/api/core/bundles/y/bitstreams?size=100": {"_embedded": {"bitstreams": streams}},
    }

    class Answer(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            key = self.path.split("/")[-2]
            data = content[key] if self.path.endswith("/content") else json.dumps(answers[self.path]).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Answer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/api", content, streams
    server.shutdown()


def test_the_download_checks_size_and_checksum(archive, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    spec = importlib.util.spec_from_file_location("published_archive", ROOT / "validation/published_archive.py")
    program = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(program)
    address, content, streams = archive
    program.main(["20.500/1", "--server", address, "--get", "lagrangian.zip", "--to", str(tmp_path / "data")])
    assert (tmp_path / "data/lagrangian.zip").read_bytes() == content["b"]
    text = capsys.readouterr().out
    assert "readme.txt" in text and hashlib.md5(content["a"]).hexdigest() in text
    with pytest.raises(SystemExit, match="no file named"):
        program.main(["20.500/1", "--server", address, "--get", "other.zip"])
    streams[1]["checkSum"]["value"] = "0" * 32
    with pytest.raises(SystemExit, match="checksum"):
        program.main(["20.500/1", "--server", address, "--get", "lagrangian.zip", "--to", str(tmp_path)])
    streams[1]["sizeBytes"] = 5
    with pytest.raises(SystemExit, match="instead of 5"):
        program.main(["20.500/1", "--server", address, "--get", "lagrangian.zip", "--to", str(tmp_path)])
