"""The descriptions of our data sets for machines fit the files."""

import csv
import hashlib
import json
import pathlib

import numpy as np
import pytest

SETS = pathlib.Path(__file__).parents[1] / "datasets"
DESCRIBED = sorted(p.parent.name for p in SETS.glob("*/croissant.json"))


@pytest.mark.parametrize("name", DESCRIBED)
def test_every_described_file_is_there_and_unchanged(name):
    """After a change of the data, `python tools/describe_data.py NAME` must run again."""
    about = json.loads((SETS / name / "croissant.json").read_text(encoding="utf-8"))
    assert about["license"] == "https://creativecommons.org/licenses/by/4.0/"
    for file in about["distribution"]:
        path = SETS / name / file["@id"]
        assert file["contentUrl"].endswith(f"/datasets/{name}/{path.name}")
        assert file["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest(), path.name
        assert file["contentSize"] == f"{path.stat().st_size} B"
    table = next(f["@id"] for f in about["distribution"] if f["@id"].endswith(".csv"))
    with (SETS / name / table).open(encoding="utf-8") as f:
        head = next(csv.reader(f))
    fields = about["recordSet"][0]["field"]
    assert [x["name"] for x in fields] == head and all(x["description"] for x in fields)


def test_the_table_of_mr_2d_says_the_same_as_the_curves():
    with (SETS / "mr_2d/cells.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with np.load(SETS / "mr_2d/house-plastic-1.npz", allow_pickle=False) as f:
        assert [(r["family"], int(r["number"])) for r in rows] == list(zip(f["family"].tolist(), f["number"].tolist()))
        for k in (0, 1111, 4321):
            assert float(rows[k]["stress_10"]) == pytest.approx(
                np.interp(0.1, f["strain"], f["stress_MPa"][k]), rel=1e-3
            )
    # the quick stiffness and the first slope of the curve belong to two separate calculations
    known = [r for r in rows if r["part"] != "refused"]
    slope = [100 * float(r["stress_01"]) / float(r["stiffness_MPa"]) for r in known]
    assert len(known) == len(rows) - 52 and 0.95 < np.quantile(slope, 0.05) and np.quantile(slope, 0.95) < 1.25
