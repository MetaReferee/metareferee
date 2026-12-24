"""Measured compression tests from files."""

import numpy as np
import pytest

from metareferee.errors import FileError, RefereeError
from metareferee.metrics.testdata import read_test

STRAIN = np.linspace(0, 0.6, 61)
STRESS = 0.2 * np.minimum(STRAIN / 0.05, 1) + 8 * np.maximum(STRAIN - 0.45, 0) ** 2


def write(path, header, columns, mark=",", comma=False):
    rows = [mark.join(header)] + [mark.join(f"{v:.9g}" for v in row) for row in zip(*columns)]
    text = "\n".join(rows)
    path.write_text(text.replace(".", ",") if comma else text, encoding="utf-8")
    return path


def test_force_and_displacement_become_stress_and_strain(tmp_path):
    f = write(tmp_path / "a.csv", ("displacement_mm", "force_N"), (30 * STRAIN, 900 * STRESS))
    x, y = read_test(f, height_mm=30, area_mm2=900)
    assert np.allclose(x, STRAIN) and np.allclose(y, STRESS)
    with pytest.raises(RefereeError, match="height and area"):
        read_test(f)


def test_the_give_of_the_machine_is_removed(tmp_path):
    force = 900 * STRESS
    f = write(tmp_path / "a.csv", ("displacement_mm", "force_N"), (30 * STRAIN + force / 5000, force))
    x, y = read_test(f, height_mm=30, area_mm2=900, machine_N_per_mm=5000)
    assert np.allclose(x, STRAIN, atol=1e-7) and np.allclose(y, STRESS)


def test_decimal_commas_and_negative_compression(tmp_path):
    f = write(tmp_path / "a.txt", ("strain", "stress_MPa"), (-STRAIN, -STRESS), mark=";", comma=True)
    x, y = read_test(f)
    assert np.allclose(x, STRAIN) and np.allclose(y, STRESS)


def test_sensor_noise_is_accepted_but_unloading_is_not(tmp_path):
    shaky = STRAIN + 0.002 * np.sin(200 * STRAIN)
    x, _ = read_test(write(tmp_path / "a.csv", ("strain", "stress"), (shaky, STRESS)))
    assert (np.diff(x) > 0).all()
    back = np.concatenate([STRAIN, STRAIN[::-1]])
    with pytest.raises(RefereeError, match="single loading curve"):
        read_test(write(tmp_path / "b.csv", ("strain", "stress"), (back, np.append(STRESS, STRESS[::-1]))))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("strain,stress\n0,0\n", "at least two rows"),
        ("strain,stress\n0,0\n0.1\n", "has 1 columns"),
        ("strain,stress\n0,0\n0.1,high\n", "where a number is needed"),
        ("a,b\n0,0\n1,1\n", "not recognised"),
        ("strain,force\n0,0\n1,1\n", "not recognised"),
        ("time,stress\n0,0\n1,1\n", "not recognised"),
        ("strain,stress\n0,0\n0.1,nan\n0.2,1\n", "not finite"),
    ],
)
def test_bad_tables_are_explained(tmp_path, text, message):
    (tmp_path / "a.csv").write_text(text)
    with pytest.raises(FileError, match=message):
        read_test(tmp_path / "a.csv")
