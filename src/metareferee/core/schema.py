"""Check objects against the published schemas in metareferee/schemas."""

from __future__ import annotations

import functools
import json
from importlib import resources
from typing import Any

import jsonschema

from metareferee.errors import FileError

NAMES = (
    "design",
    "material",
    "printer",
    "recipe",
    "target",
    "target-set",
    "submission",
    "prediction-set",
    "predictions",
    "result",
    "card",
)


@functools.cache
def load_schema(name: str) -> dict[str, Any]:
    if name not in NAMES:
        raise KeyError(name)
    text = resources.files("metareferee").joinpath("schemas", f"{name}.schema.json").read_text(encoding="utf-8")
    schema: dict[str, Any] = json.loads(text)
    return schema


@functools.cache
def _validator(name: str) -> jsonschema.Draft202012Validator:
    schema = load_schema(name)
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


def check_schema(name: str, data: Any, *, source: str = "") -> None:
    """Raise a FileError that names the first field that does not fit."""
    error = jsonschema.exceptions.best_match(_validator(name).iter_errors(data))
    if error is None:
        return
    field = ".".join(str(p) for p in error.absolute_path) or "the top level"
    message = error.message if len(error.message) < 200 else error.message[:200] + " ..."
    raise FileError(
        f"The {name} does not follow the published format at '{field}': {message}",
        source=source,
        advice=f"Compare it with the example in docs/formats.md. The full rules are in {name}.schema.json.",
    )
