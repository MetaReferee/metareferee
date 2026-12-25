"""Recipes, materials and printers can come from strangers, so their files must not do any harm."""

import pytest

from metareferee.core import cards_in
from metareferee.core.cards_in import Material, Printer, Recipe, read_yaml
from metareferee.errors import FileError


def written(tmp_path, text):
    path = tmp_path / "file.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_linked_parts_are_refused(tmp_path):
    """Ten lines of this kind can describe a list with a billion entries."""
    lines = ["a: &a [1, 2, 3, 4, 5, 6, 7, 8, 9]"]
    lines += [f"{b}: &{b} [{', '.join(f'*{a}' for _ in range(9))}]" for a, b in zip("abcdefgh", "bcdefghi")]
    with pytest.raises(FileError, match="linked parts"):
        read_yaml(written(tmp_path, "\n".join(lines)))
    assert read_yaml(written(tmp_path, "text: salt & pepper, 2 * 3"))["text"] == "salt & pepper, 2 * 3"


def test_a_repeated_entry_is_refused(tmp_path):
    """Most readers silently take the last value."""
    with pytest.raises(FileError, match="'speed' appears twice, for the second time in line 3"):
        read_yaml(written(tmp_path, "speed: 1\nname: x\nspeed: 100\n"))


def test_no_objects_of_the_programming_language(tmp_path):
    with pytest.raises(FileError, match="not a valid YAML file"):
        read_yaml(written(tmp_path, "!!python/object/apply:os.system ['echo hello']"))


def test_large_broken_and_missing_files(tmp_path, monkeypatch):
    with pytest.raises(FileError, match="named fields"):
        read_yaml(written(tmp_path, "- only\n- a list"))
    with pytest.raises(FileError, match="not a valid YAML file"):
        read_yaml(written(tmp_path, "a: [1, 2"))
    with pytest.raises(FileError, match="cannot be opened"):
        read_yaml(tmp_path / "missing.yaml")
    monkeypatch.setattr(cards_in, "MAX_YAML_BYTES", 10)
    with pytest.raises(FileError, match="larger than 10 bytes"):
        read_yaml(written(tmp_path, "a: 12345678901"))


@pytest.mark.parametrize("kind", [Material, Printer, Recipe])
def test_an_unknown_name_shows_the_known_ones(kind):
    with pytest.raises(FileError, match="no built-in entry") as problem:
        kind.load("something-else")
    assert "Use one of these names" in str(problem.value)
