"""The `metareferee` command. Every subcommand explains itself with --help."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from dataclasses import asdict
from typing import Any

import numpy as np

from metareferee import __version__
from metareferee.cards.card import Card, sign, signature_ok
from metareferee.checks import Library, check_design
from metareferee.core.cards_in import Printer, Recipe, built_in
from metareferee.core.design import Design
from metareferee.core.fingerprint import exact_fingerprint
from metareferee.core.progress import listening, tell
from metareferee.engines.interface import get_engine
from metareferee.errors import RefereeError
from metareferee.geometry.library import FILLED, NAMES, SHEETS, textbook
from metareferee.readers import read_design

MARK = {"pass": "ok     ", "warning": "warning", "fail": "FAIL   ", "not checked": "-      "}


def _add_reading(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("how to read the file (only some file types need these)")
    g.add_argument("--density", type=float, help="wanted share of solid, for strut graphs and equations")
    g.add_argument("--radius-mm", type=float, help="strut radius, instead of a density")
    g.add_argument("--wall-mm", type=float, help="wall thickness of a surface, instead of a density")
    g.add_argument("--unit-mm", type=float, help="how many millimetres one unit of the file stands for")
    g.add_argument("--cell-mm", type=float, help="edge length of the cell, for equations and pixel tables")
    g.add_argument("--voxel-mm", type=float, help="edge length of one cube, for voxel arrays")
    g.add_argument("--row", type=int, help="which line of a pixel table to read, counted from 0")
    g.add_argument("--line", type=int, help="which line of an equation file to read, counted from 0")
    g.add_argument("--full-cell", action="store_true", help="the pixel table holds full cells, not quarters")
    g.add_argument(
        "--filled", action="store_true", help="fill the side of the surface where the equation is above zero"
    )


def _read(path: str, a: argparse.Namespace) -> Design:
    names = ("density", "radius_mm", "wall_mm", "unit_mm", "cell_mm", "voxel_mm", "row", "line")
    options: dict[str, Any] = {n: getattr(a, n) for n in names if getattr(a, n) is not None}
    if a.full_cell:
        options["quarter"] = False
    if a.filled:
        options["filled"] = True
    return read_design(path, **options)


def _number(x: Any) -> str:
    return "-" if x is None else f"{x:.4g}" if isinstance(x, float) else str(x)


# ---- subcommands --------------------------------------------------------


def do_check(a: argparse.Namespace) -> int:
    printer = Printer.load(a.printer) if a.printer else None
    library = Library.load(a.library) if a.library else None
    worst = 0
    for path in a.files:
        design = _read(path, a)
        report = check_design(design, printer, library)
        verdict = "can be tested" if report.ok else "cannot be tested"
        print(f"{design.name}: {verdict}  ({exact_fingerprint(design)[:19]}...)")
        for f in report.findings:
            print(f"  {MARK[f.verdict]} {f.check}: {f.message}")
        worst |= not report.ok
    return int(worst)


def do_score(a: argparse.Namespace) -> int:
    from metareferee.tracks import run_track

    printer = Printer.load(a.printer) if a.printer else None
    library = Library.load(a.library) if a.library else None
    recipe = Recipe.load(a.recipe) if a.recipe else None
    folder = pathlib.Path(a.out)
    folder.mkdir(parents=True, exist_ok=True)
    if a.track in ("C", "E"):
        much = "one minute to an hour" if a.quick else "ten minutes to several hours"
        tell(f"A crushing test takes from {much} for each design. You can stop it with Ctrl+C.")
    unscored = 0
    for path in a.files:
        design = _read(path, a)
        card, raw = run_track(
            a.track, design, recipe=recipe, printer=printer, library=library, material=a.material, quick=a.quick
        )
        name = card.to_dict()["card_id"]
        card.save(folder / f"{name}.card.json")
        for k, r in enumerate(raw):
            r.save(folder / f"{name}.{r.engine}.{k}.result.json")
        if a.html:
            from metareferee.cards.page import card_page

            (folder / f"{name}.html").write_text(card_page(card, raw, design), encoding="utf-8")
        show_card(card)
        print(f"  saved as {folder / f'{name}.card.json'}")
        unscored += card.verdict != "scored"
    return int(unscored > 0)


def show_card(card: Card) -> None:
    from metareferee.cards.page import DOUBTS, FIGURES

    r = card.recipe
    print(
        f"{card.design['name']}: {card.verdict}  (track {r['track']}, recipe {r['name']} {r['version']}, {r['status']})"
    )
    for text in card.reasons:
        print(f"  reason: {text}")
    for key, value in card.results.items():
        name, unit, _ = FIGURES.get(key, (key.replace("_", " "), "", ""))
        if value is not None and not isinstance(value, (list, dict, np.ndarray, tuple)):
            print(f"  {name}: {_number(value)} {unit}".rstrip())
    for key, value in card.uncertainty.items():
        if value is not None and value == value:
            print(f"  uncertainty, {DOUBTS.get(key, key.replace('_', ' ')).lower()}: {100 * value:.1f}%")
    for text in card.notes:
        print(f"  note: {text}")


def do_curve(a: argparse.Namespace) -> int:
    from metareferee.cards.page import FIGURES
    from metareferee.metrics.energy import energy_figures
    from metareferee.metrics.testdata import read_test

    strain, stress = read_test(a.file, height_mm=a.height_mm, area_mm2=a.area_mm2, machine_N_per_mm=a.machine_n_per_mm)
    figures = asdict(energy_figures(strain, stress))
    print(f"{a.file}: {len(strain)} points up to a strain of {strain[-1]:.3f}")
    for key, value in figures.items():
        if key != "flags":
            name, unit, _ = FIGURES[key]
            print(f"  {name}: {'not reached' if value is None else f'{_number(value)} {unit}'.rstrip()}")
    for text in figures["flags"]:
        print(f"  note: {text}")
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(figures, indent=1), encoding="utf-8")
    return 0


def do_compare(a: argparse.Namespace) -> int:
    from metareferee.metrics.curves import curve_error, grid, overlap, resample, shape_error
    from metareferee.metrics.testdata import read_test

    (x, y), (x2, y2) = read_test(a.curve), read_test(a.target)
    end = min(x[-1], x2[-1], a.up_to or np.inf)
    at = grid(float(end))
    first, second = resample(np.append(0, x), np.append(0, y), at), resample(np.append(0, x2), np.append(0, y2), at)
    error, (shape, scale) = curve_error(first, second), shape_error(first, second)
    print(f"Compared at {len(at)} points up to a strain of {end:.3f}")
    print(f"  curve error: {error:.4f}   (0 is perfect, 1 is as bad as no stress at all)")
    print(f"  shape error: {shape:.4f}   after multiplying the first curve by {scale:.4f}")
    print(f"  shared area: {overlap(first, second):.4f}")
    return 0


def do_textbook(a: argparse.Namespace) -> int:
    if a.name == "list":
        print("\n".join((*NAMES, *FILLED, *SHEETS)))
        return 0
    design = textbook(a.name, density=a.density, radius_mm=a.radius_mm, cell_mm=a.cell_mm)
    design.save(a.out)
    print(f"Saved {a.name} as {a.out}")
    return 0


def do_density(a: argparse.Namespace) -> int:
    from metareferee.geometry.density import at_density

    design = at_density(_read(a.file, a), a.goal)
    design.save(a.out)
    report = check_design(design)
    verdict = "can be tested" if report.ok else "cannot be tested, because the change broke it"
    print(f"Saved {design.name} with a relative density of {a.goal:g} as {a.out}. It {verdict}.")
    return int(not report.ok)


def do_submission(a: argparse.Namespace) -> int:
    from metareferee import submission
    from metareferee.core.cards_in import TargetSet

    s = submission.read_submission(a.folder, TargetSet.load(a.targets) if a.targets else None)
    out = pathlib.Path(a.out or pathlib.Path(a.folder) / "results")
    if a.action == "check":
        problems = submission.check(s)
        print("\n".join(problems) or "Everything looks right.")
        return int(bool(problems))
    if a.action == "test":
        part, parts = map(int, a.part.split("/"))
        submission.test(s, out, part=part, parts=parts, quick=a.quick)
        return 0
    score = submission.report(s, out)
    (out / "score.json").write_text(json.dumps(score, indent=1, ensure_ascii=False), encoding="utf-8")
    low, high = score["capped_error_range"]
    print(f"{score['method']['name']}, {score['targets']}, {score['tries']} tries per target")
    print(f"  average capped error: {score['capped_error']:.4f}   (95% range {low:.4f} to {high:.4f})")
    print(f"  median error: {score['median_error']:.4f}")
    print(f"  targets with an error below 0.10: {100 * score['share_below_10_percent']:.0f}%")
    print("  designs: " + ", ".join(f"{n} {k}" for k, n in score["designs"].items()))
    print(f"  saved as {out / 'score.json'}")
    return 0


def do_prediction(a: argparse.Namespace) -> int:
    from metareferee import prediction

    if a.action == "pictures":
        cells = prediction.PredictionSet.load(a.what)
        out = pathlib.Path(a.out or f"{cells.name}.npz")
        names = list(cells.pictures)
        np.savez_compressed(out, name=np.array(names), solid=np.array([cells.pictures[n] for n in names]),
                            strain=cells.strain)  # fmt: skip
        print(f"Saved {len(names)} pictures as {out}. The load runs along the second direction of each picture.")
        return 0
    data = prediction.read_predictions(a.what)
    score = prediction.score(data, prediction.PredictionSet.load(a.set or data["set"]))
    out = pathlib.Path(a.out or pathlib.Path(a.what).with_suffix(".score.json"))
    out.write_text(json.dumps(score, indent=1, ensure_ascii=False), encoding="utf-8")
    low, high = score["capped_error_range"]
    print(f"{score['method']['name']}, {score['set']}, {score['cells']} cells")
    print(f"  average capped error: {score['capped_error']:.4f}   (95% range {low:.4f} to {high:.4f})")
    print(f"  median error: {score['median_error']:.4f}")
    if "ranges" in score:
        r = score["ranges"]
        print(f"  ranges: {r['found_share']:.0%} of the curves lie inside, {r['stated_share']:.0%} were announced")
    if "best_tenth_found" in score:
        print(f"  share of the best tenth that was recognised: {score['best_tenth_found']:.0%}")
    print(f"  saved as {out}")
    return 0


def do_guess(a: argparse.Namespace) -> int:
    from metareferee.guess import IN_SPACE, about, guess

    facts, rows, strain = {}, [], None  # what is known about each guesser that was used
    for path in a.files:
        design = _read(path, a)
        try:
            g = guess(design, a.level)
        except RefereeError as problem:
            print(f"{design.name}: {problem}", file=sys.stderr)
            continue
        strain, kind = g.strain, "lattices in space" if design.dim == 3 else "plane cells"
        facts[kind] = about(IN_SPACE if design.dim == 3 else a.level)
        inside = (g.strain >= 0.2) & (g.strain <= 0.4)
        low, high = float(g.low_MPa[inside].mean()), float(g.high_MPa[inside].mean())
        print(f"{design.name}: about {g.level_MPa:.3g} MPa between 20% and 40% strain (range {low:.3g} to {high:.3g})")
        print(f"  energy up to 40% strain: about {g.energy_MPa:.3g} MJ/m3, solid share {g.solid_share:.3f}")
        for note in g.notes:
            print(f"  note: {note}")
        rows.append({"name": design.name, "file": str(path), "stress_MPa": g.stress_MPa.round(5).tolist(),
                     "low_MPa": g.low_MPa.round(5).tolist(), "high_MPa": g.high_MPa.round(5).tolist(),
                     "notes": g.notes})  # fmt: skip
    said = " and ".join(f"{v['test']['median_error']:.0%} for {kind}" for kind, v in facts.items())
    if said:
        print(f"This is a guess and not a score. For designs that it had never seen, its typical error was {said}.")
    if a.out and strain is not None:
        out = {"level": a.level, "strain": strain.round(5).tolist(), "guesses": rows, "about": facts}
        pathlib.Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"Saved as {a.out}")
    return int(not rows)


def do_export(a: argparse.Namespace) -> int:
    from metareferee.core.cards_in import Material

    design, solid = _read(a.file, a), Material.load(a.material)
    options: dict[str, Any] = {"cells": [a.cells] * design.dim, "support": a.support}
    if design.dim == 3:
        from metareferee.exchange_space import calculix_space, space_model

        if a.to != "calculix":
            raise RefereeError(
                "A lattice in space can only be written for CalculiX so far.",
                advice="Abaqus reads most of these words.",
            )
        if a.across:
            options["bricks"] = a.across
        block = space_model(design, solid, strain=a.strain, **options)
        text, count = calculix_space(block), len(block.elements)
    else:
        from metareferee.exchange import model_of, write

        if a.support == "plates":
            options |= {"cells": [1, 1], "copies": False, "side": "fixed"}
        if a.across:
            options["across"] = a.across
        model = model_of(design, solid, strain=a.strain, **options)
        text, count = write(model, a.to), len(model.quads)
    out = pathlib.Path(a.out or pathlib.Path(a.file).with_suffix(".k" if a.to == "lsdyna" else ".inp").name)
    out.write_text(text, encoding="ascii")
    print(f"Saved {count} elements for {a.to} as {out}")
    return 0


def do_convert(a: argparse.Namespace) -> int:
    design = _read(a.file, a)
    if a.name:
        design = Design(
            a.name, design.shape, design.cell_mm, design.periodic, design.load_direction, design.stated, design.origin
        )
    design.save(a.out)
    print(f"Saved {design.name} ({design.kind}) as {a.out}\n  fingerprint {exact_fingerprint(design)}")
    return 0


def do_card(a: argparse.Namespace) -> int:
    card = Card.load(a.file)  # this also proves that the content has not been changed
    if a.sign:
        sign(card, a.sign)
        card.save(a.file)
    show_card(card)
    print("  The content belongs to its hash.")
    if card.signature:
        good = signature_ok(card)
        print(f"  signature: {'valid' if good else 'NOT VALID'}, public key {card.signature['public_key']}")
        return int(not good)
    print("  signature: none")
    return 0


def do_rerun(a: argparse.Namespace) -> int:
    """Repeat a card with the design file and compare the main numbers."""
    from metareferee.tracks import run_track

    old, design = Card.load(a.card), Design.load(a.design)
    if exact_fingerprint(design) != old.design["fingerprint"]:
        raise RefereeError("This design is not the one on the card.", source=a.design)
    recipe = Recipe.load(a.recipe or old.recipe["name"])
    if recipe.fingerprint != old.recipe["fingerprint"]:
        raise RefereeError(
            "The recipe on the card is not the installed one.",
            source=old.recipe["name"],
            advice=f"Install the version that wrote the card: {old.environment.get('metareferee', 'unknown')}.",
        )
    new, _ = run_track(
        old.recipe["track"], design, recipe=recipe, printer=Printer.load(old.printer), material=old.material
    )
    print(f"verdict: {old.verdict} on the card, {new.verdict} now")
    largest = 0.0
    fresh = new.to_dict()["results"]
    for key, value in old.results.items():
        a_, b_ = np.asarray(value, object), np.asarray(fresh.get(key), object)
        if a_.shape == b_.shape and all(isinstance(v, (int, float)) for v in np.append(a_.ravel(), b_.ravel())):
            x, y = a_.astype(float), b_.astype(float)
            off = float(np.abs(x - y).max() / max(np.abs(x).max(), 1e-300))
            largest = max(largest, off)
            print(f"  {key}: largest difference {off:.2e}")
    print(f"The largest difference is {largest:.2e} of the value.")
    return int(old.verdict != new.verdict or largest > a.limit)


def do_assistant(a: argparse.Namespace) -> int:
    from metareferee.assistant import Desk, server

    server(Desk(a.folder, a.minutes)).run()
    return 0


def do_selftest(a: argparse.Namespace) -> int:
    wrong = 0
    for name in a.engines or ("beam-stiffness", "block-stiffness", "native-crush"):
        for case in get_engine(name).self_test():
            print(
                f"{'ok  ' if case.ok else 'FAIL'} {name}: {case.name}: {case.value:.7g} (expected {case.expected:.7g})"
            )
            wrong += not case.ok
    print("All reference cases pass." if not wrong else f"{wrong} reference cases fail.")
    return int(wrong > 0)


def do_list(a: argparse.Namespace) -> int:
    print("Recipes:")
    for name in built_in("recipes"):
        r = Recipe.load(name)
        print(f"  {name}: track {r.track}, version {r.version}, {r.status}. {r.summary}")
    print("Materials:  " + ", ".join(built_in("materials")))
    print("Printers:   " + ", ".join(built_in("printers")))
    print("Textbook lattices:  " + ", ".join((*NAMES, *FILLED, *SHEETS)))
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="metareferee", description="An open, independent referee for mechanical metamaterial designs."
    )
    p.add_argument("--version", action="version", version=f"metareferee {__version__}")
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def command(name: str, run: Any, text: str) -> argparse.ArgumentParser:
        c = sub.add_parser(name, help=text, description=text)
        c.set_defaults(run=run)
        return c

    c = command("check", do_check, "Check that designs make sense and can be printed.")
    c.add_argument("files", nargs="+")
    c.add_argument("--printer", help="printer profile: a built-in name or a file")
    c.add_argument("--library", help="library of known designs (.npz) for the copy check")
    _add_reading(c)

    c = command("score", do_score, "Test designs with the recipe of a track and write a card for each.")
    c.add_argument("files", nargs="+")
    c.add_argument(
        "--track",
        default="L",
        help="L: stiffness (default), B: buckling, C: crushing, D: stiffness of imperfect copies, "
        "E: energy absorption, F: first cracks, G: graded parts, R: reuse after crushing, "
        "S: effect of the size of a block, W: blocked vibrations",
    )
    c.add_argument("--material", help="one of the materials of the recipe (default: the first one)")
    c.add_argument("--recipe", help="recipe: a built-in name or a file (default: the newest recipe of the track)")
    c.add_argument("--printer", help="printer profile: a built-in name or a file")
    c.add_argument("--library", help="library of known designs (.npz) for the copy check")
    c.add_argument("--out", default="cards", help="folder for the cards (default: cards)")
    c.add_argument("--html", action="store_true", help="also write a web page for each card")
    c.add_argument("--quick", action="store_true", help="one coarse run without uncertainty, never valid for a ranking")
    _add_reading(c)

    c = command("curve", do_curve, "Turn a measured compression test into energy figures.")
    c.add_argument("file", help="table with the columns displacement_mm and force_N, or strain and stress_MPa")
    c.add_argument("--height-mm", type=float, help="original height of the sample")
    c.add_argument("--area-mm2", type=float, help="original outer area of the sample")
    c.add_argument("--machine-n-per-mm", type=float, help="stiffness of the test machine, if known")
    c.add_argument("--json", help="also save the figures in this file")

    c = command("compare", do_compare, "Compare two stress-strain curves.")
    c.add_argument("curve")
    c.add_argument("target")
    c.add_argument("--up-to", type=float, help="compare only up to this strain")

    c = command("textbook", do_textbook, "Write a textbook lattice to a file. 'textbook list' shows all names.")
    c.add_argument("name")
    c.add_argument("--density", type=float)
    c.add_argument("--radius-mm", type=float)
    c.add_argument("--cell-mm", type=float, default=10.0)
    c.add_argument("--out", default="design.json")

    c = command("density", do_density, "Make the walls of a design thinner or thicker until its density is right.")
    c.add_argument("file")
    c.add_argument("goal", type=float, help="wanted share of solid, for example 0.2")
    c.add_argument("out")
    _add_reading(c)

    c = command(
        "submission", do_submission, "Check, test and score the designs of a method for a set of target curves."
    )
    c.add_argument("action", choices=("check", "test", "report"))
    c.add_argument("folder", help="folder with submission.json and the design files")
    c.add_argument("--targets", help="target set: a built-in name or a file (default: the one that is named inside)")
    c.add_argument("--out", help="folder for the results (default: 'results' inside the folder of the submission)")
    c.add_argument("--part", default="1/1", help="which part of the designs to test, for example 2/8")
    c.add_argument("--quick", action="store_true", help="only a coarse mesh, never valid for a ranking")

    c = command("convert", do_convert, "Turn any supported file into a design file (.json).")
    c.add_argument("file")
    c.add_argument("out")
    c.add_argument("--name", help="name of the design")
    _add_reading(c)

    c = command("guess", do_guess, "Guess the crushing curve of a square plane cell. This is quick, but not a score.")
    c.add_argument("files", nargs="+")
    c.add_argument("--level", choices=("instant", "rough"), default="instant",
                   help="instant: a moment. rough: seconds, with a very rough test that is then corrected")  # fmt: skip
    c.add_argument("--out", help="file for the curves (.json)")
    _add_reading(c)

    c = command("export", do_export, "Write the crushing test of a cell as a file for another solver.")
    c.add_argument("file")
    c.add_argument("--to", required=True, choices=("calculix", "abaqus", "lsdyna"), help="format of the solver")
    c.add_argument("--material", default="house-plastic-1")
    c.add_argument("--cells", type=int, default=2, help="cells in each direction of a repeating block (default: 2)")
    c.add_argument("--support", choices=("periodic", "plates"), default="periodic",
                   help="periodic: a cell that repeats (default). plates: a whole part between two plates")  # fmt: skip
    c.add_argument("--across", type=int, help="elements across the thinnest wall (default: as in the recipe)")
    c.add_argument("--strain", type=float, help="share of the height that is squeezed away (default: as in the recipe)")
    c.add_argument("--out", help="name of the new file")
    _add_reading(c)

    c = command("prediction", do_prediction, "Give out the pictures of a prediction set, or score predicted curves.")
    c.add_argument("action", choices=("pictures", "score"))
    c.add_argument("what", help="pictures: name or file of the set. score: file with the predicted curves")
    c.add_argument("out", nargs="?", help="file for the pictures or for the score")
    c.add_argument("--set", help="file of the set, if it is not a built-in one")

    c = command("card", do_card, "Show a card and check that it was not changed.")
    c.add_argument("file")
    c.add_argument("--sign", metavar="KEY.pem", help="sign the card with your private Ed25519 key")

    c = command("rerun", do_rerun, "Repeat the test of a card and compare the results.")
    c.add_argument("card")
    c.add_argument("design")
    c.add_argument("--recipe", help="recipe file, if the card used one that is not built in")
    c.add_argument("--limit", type=float, default=0.005, help="largest accepted difference (default: 0.005)")

    c = command("assistant", do_assistant, "Let an AI assistant on this computer ask the referee (MCP server).")
    c.add_argument("--folder", default="assistant-cards", help="folder for the cards (default: assistant-cards)")
    c.add_argument("--minutes", type=float, default=60.0, help="computing time for one session (default: 60)")

    c = command("selftest", do_selftest, "Run the reference cases of the engines on this computer.")
    c.add_argument("engines", nargs="*")

    command("list", do_list, "Show all built-in recipes, materials, printers and textbook lattices.")
    return p


def main(arguments: list[str] | None = None) -> int:
    a = parser().parse_args(arguments)
    try:
        with listening(lambda text: print(text, file=sys.stderr, flush=True)):
            return int(a.run(a))
    except RefereeError as problem:
        print(f"Problem: {problem}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Stopped. Nothing was saved for the design that was being tested.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
