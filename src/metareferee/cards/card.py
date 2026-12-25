"""The referee card: one small file that says what was tested, how, and what came out."""

from __future__ import annotations

import base64
import datetime
import json
import math
import pathlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from metareferee import __version__
from metareferee.checks.report import Report
from metareferee.core.cards_in import Material, Printer, Recipe
from metareferee.core.design import Design, read_json
from metareferee.core.encoding import canonical_json, sha256
from metareferee.core.fingerprint import exact_fingerprint
from metareferee.core.result import RawResult, environment
from metareferee.core.schema import check_schema
from metareferee.errors import FileError, UnsupportedError

VERDICTS = ("scored", "rejected", "unresolved", "failed")
STANDARD_NOTE = "Simulation only. This card is not a safety certificate."


def plain(value: Any) -> Any:
    """Turn arrays and special numbers into plain JSON values. Not-a-number and infinity become null."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


@dataclass
class Card:
    """The verdict is one of four words.

    "scored": there is a result. "rejected": a check failed. "unresolved": the engines or two grids disagree
    too much. "failed": no engine gave a result.
    """

    design: dict[str, Any]
    recipe: dict[str, Any]
    material: str
    verdict: str
    reasons: list[str] = field(default_factory=list)
    checks: list[dict[str, Any]] = field(default_factory=list)
    results: dict[str, Any] = field(default_factory=dict)
    uncertainty: dict[str, Any] = field(default_factory=dict)
    engines: list[dict[str, Any]] = field(default_factory=list)
    environment: dict[str, Any] = field(default_factory=lambda: dict(environment()))
    notes: list[str] = field(default_factory=lambda: [STANDARD_NOTE])
    printer: str = "none"
    created: str = ""
    cite: str = f"MetaReferee {__version__}, https://github.com/MetaReferee/metareferee"
    signature: dict[str, str] | None = None

    def __post_init__(self) -> None:
        if self.verdict not in VERDICTS:
            raise ValueError(f"unknown verdict '{self.verdict}'")
        self.created = self.created or datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    @classmethod
    def begin(cls, design: Design, recipe: Recipe, material: Material, report: Report, printer: Printer | None) -> Card:
        """A card with everything that is known before the simulation."""
        density = next((f.value for f in report.findings if f.check == "density"), None)
        about = {
            "name": design.name,
            "kind": design.kind,
            "fingerprint": exact_fingerprint(design),
            "relative_density": density,
            "origin": design.origin,
        }
        rules = {
            "name": recipe.name,
            "track": recipe.track,
            "version": recipe.version,
            "status": recipe.status,
            "fingerprint": recipe.fingerprint,
        }
        card = cls(about, rules, material.name, "scored" if report.ok else "rejected", report.reasons, report.to_list())
        card.printer = printer.name if printer else "none"
        if recipe.status == "experimental":
            card.notes.append(f"Track {recipe.track} is experimental. Its rules and results may still change.")
        if abs(material.small_strain[0] - 1) < 1e-9:
            card.notes.append("The solid counts as 1 MPa here. Multiply each stiffness by that of your own material.")
        return card

    def add_engine(self, result: RawResult) -> None:
        """Record how one engine ran. Its full raw result is stored separately."""
        self.engines.append(
            {
                "engine": result.engine,
                "version": result.engine_version,
                "outcome": result.outcome,
                "reason": result.reason,
                "settings": result.settings,
                "health": result.health,
                "steps": result.steps,
                "seconds": round(result.seconds, 3),
            }
        )

    def _content(self) -> dict[str, Any]:
        out = plain({k: v for k, v in self.__dict__.items() if k != "signature"})
        return {"schema": "metareferee/card/1", **out}

    @property
    def content_hash(self) -> str:
        """Changes when anything on the card changes, apart from the signature."""
        return sha256(canonical_json(self._content()))

    def to_dict(self) -> dict[str, Any]:
        hashed = self.content_hash
        out = {**self._content(), "content_hash": hashed, "card_id": hashed.removeprefix("sha256:")[:16]}
        if self.signature:
            out["signature"] = dict(self.signature)
        check_schema("card", out, source="card")
        return out

    def save(self, path: str | pathlib.Path) -> None:
        pathlib.Path(path).write_text(json.dumps(self.to_dict(), indent=1, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | pathlib.Path) -> Card:
        """Read a card and make sure that nobody has changed it since it was written."""
        data = read_json(path)
        check_schema("card", data, source=str(path))
        stated, _, _ = data.pop("content_hash"), data.pop("card_id"), data.pop("schema")
        card = cls(**data)
        if card.content_hash != stated:
            raise FileError("The card was changed after it was written, so it is not valid.", source=str(path))
        return card


# ---- signatures ---------------------------------------------------------


def _ed25519() -> Any:
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import ed25519
    except ImportError:
        raise UnsupportedError(
            "Signatures need the package 'cryptography'.", advice='Install it with: pip install "metareferee[sign]"'
        ) from None
    return serialization, ed25519


def sign(card: Card, key_file: str | pathlib.Path) -> None:
    """Sign a card with a private Ed25519 key in PEM format. The key itself never appears on the card."""
    serialization, ed25519 = _ed25519()
    try:
        key = serialization.load_pem_private_key(pathlib.Path(key_file).read_bytes(), password=None)
    except (OSError, ValueError, TypeError):
        raise FileError("The private key cannot be read.", source=str(key_file)) from None
    if not isinstance(key, ed25519.Ed25519PrivateKey):
        raise FileError("The key is not an Ed25519 key.", source=str(key_file))
    raw = serialization.Encoding.Raw, serialization.PublicFormat.Raw
    card.signature = {
        "algorithm": "ed25519",
        "public_key": base64.b64encode(key.public_key().public_bytes(*raw)).decode(),
        "value": base64.b64encode(key.sign(card.content_hash.encode())).decode(),
    }


def signature_ok(card: Card) -> bool:
    """Does the signature belong to this content? It does not say whose key it is, so compare the public key."""
    if not card.signature:
        return False
    _, ed25519 = _ed25519()
    from cryptography.exceptions import InvalidSignature

    try:
        public = ed25519.Ed25519PublicKey.from_public_bytes(base64.b64decode(card.signature["public_key"]))
        public.verify(base64.b64decode(card.signature["value"]), card.content_hash.encode())
    except (InvalidSignature, ValueError):
        return False
    return True
