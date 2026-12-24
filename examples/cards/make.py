"""Official cards for eight plane textbook cells: the complete crushing test, with all meshes and both engines.

    python examples/cards/make.py run square-15 out              one cell; takes from half an hour to several hours
    python examples/cards/make.py collect saved_output.txt out   makes the files again from the printed lines

Each finished card is also printed in lines that begin with CARD and CURVE.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

from metareferee.cards.card import Card
from metareferee.cards.page import card_page
from metareferee.core.result import RawResult
from metareferee.geometry.library import textbook
from metareferee.tracks import run_track
from metareferee.tracks.crushing import curve

CELLS = [f"{name}-{d}" for name in ("honeycomb", "square", "triangle", "re-entrant") for d in (15, 30)]
CELL_MM = 10.0


def design(cell: str):
    name, density = cell.rsplit("-", 1)
    return textbook(name, density=int(density) / 100, cell_mm=CELL_MM)


def save(cell: str, card: Card, raw: list[RawResult], folder: pathlib.Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    card.save(folder / f"{cell}.card.json")
    (folder / f"{cell}.html").write_text(card_page(card, raw, design(cell)), encoding="utf-8")


def run(a: argparse.Namespace) -> None:
    card, raw = run_track("C", design(a.cell))
    save(a.cell, card, raw, pathlib.Path(a.out))
    print("CARD " + json.dumps({"cell": a.cell, "card": card.to_dict()}, ensure_ascii=False), flush=True)
    for r in raw:
        x, y = curve(r)
        at = np.linspace(0, x[-1], 601)
        line = {"cell": a.cell, "engine": r.engine, "across": r.settings.get("across"), "outcome": r.outcome}
        line |= {"strain": at.round(5).tolist(), "stress_MPa": [float(f"{v:.5g}") for v in np.interp(at, x, y)]}
        print("CURVE " + json.dumps(line), flush=True)


def collect(a: argparse.Namespace) -> None:
    folder = pathlib.Path(a.out)
    folder.mkdir(parents=True, exist_ok=True)
    cards, raw = {}, {}
    for line in pathlib.Path(a.lines).read_text(encoding="utf-8").splitlines():
        if "CARD {" in line:
            d = json.loads(line[line.index("{") :])
            path = folder / f"{d['cell']}.card.json"
            path.write_text(json.dumps(d["card"], indent=1, ensure_ascii=False), encoding="utf-8")
            cards[d["cell"]] = Card.load(path)  # this also proves that nothing was changed on the way
        elif "CURVE {" in line:
            d = json.loads(line[line.index("{") :])
            r = RawResult("", "", d["engine"], "", d["outcome"], settings={"across": d["across"]})
            r.history = {"strain": np.array(d["strain"]), "stress_MPa": np.array(d["stress_MPa"])}
            raw.setdefault(d["cell"], []).append(r)
    for cell, card in cards.items():
        save(cell, card, raw.get(cell, []), folder)
    print(f"{len(cards)} cards")


def main() -> None:
    p = argparse.ArgumentParser(description="Official crushing cards for eight plane textbook cells.")
    commands = p.add_subparsers(required=True)
    c = commands.add_parser("run")
    c.add_argument("cell", choices=CELLS)
    c.add_argument("out")
    c.set_defaults(act=run)
    c = commands.add_parser("collect")
    c.add_argument("lines", help="text file with CARD and CURVE lines")
    c.add_argument("out")
    c.set_defaults(act=collect)
    a = p.parse_args()
    a.act(a)


if __name__ == "__main__":
    main()
