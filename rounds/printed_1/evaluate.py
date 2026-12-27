"""The tools of the first round with printed parts.

For the laboratory:
    python rounds/printed_1/evaluate.py solid solid.csv solid.yaml          the law of the plastic from the small tests
    python rounds/printed_1/evaluate.py seal curves.csv                     a fingerprint of the file

For everybody who predicts:
    python rounds/printed_1/evaluate.py check my-prediction.csv             looks for mistakes before you send the file

At the end, for everybody:
    python rounds/printed_1/evaluate.py open curves.csv FINGERPRINT         is this still the sealed file?
    python rounds/printed_1/evaluate.py compare curves.csv predictions/     the tables of the report
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import pathlib
import secrets
import sys

import numpy as np

PARTS, SOLID, STRAIN = "A,B,C,D", "tension,compression", 0.4
AT = np.linspace(0, STRAIN, 81)
ASKED = ("program", "seen", "who")
"""The descriptions that every prediction needs."""
Curve = tuple[np.ndarray, np.ndarray]


def table(path: pathlib.Path, columns: str) -> tuple[dict[str, str], list[tuple[int, list[str]]]]:
    """Descriptions behind '#' and the rows with their line numbers. Raises a ValueError that says what is wrong."""
    about, rows = {}, []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.startswith("#"):
            name, _, text = line[1:].partition(":")
            about[name.strip()] = text.strip()
        elif line.strip():
            rows.append((number, [w.strip() for w in next(csv.reader([line]))]))
    if not rows or rows[0][1] != columns.split(","):
        raise ValueError(f"The table must begin with the line: {columns}")
    wrong = [n for n, words in rows[1:] if len(words) != len(rows[0][1])]
    if wrong:
        raise ValueError(f"Line {wrong[0]} does not have {len(rows[0][1])} columns.")
    return about, rows[1:]


def curves_of(rows: list[tuple[int, list[str]]], names: int, known: str) -> dict[tuple[str, ...], Curve]:
    """All curves of a table. The first words of each row name the curve, and then come strain and stress.

    known: the names that the first column may hold, with a comma between them
    """
    points: dict[tuple[str, ...], list[tuple[float, float]]] = {}
    for number, words in rows:
        if words[0] not in known.split(","):
            raise ValueError(f"Line {number} begins with '{words[0]}'. It must begin with one of these: {known}.")
        try:
            strain, stress = float(words[names]), float(words[names + 1])
        except ValueError:
            raise ValueError(f"Line {number} needs a strain and a stress.") from None
        if not (0 <= strain <= 1 and np.isfinite(stress)):
            raise ValueError(f"Line {number}: the strain must be a share between 0 and 1, and the stress a number.")
        points.setdefault(tuple(words[:names]), []).append((strain, stress))
    out = {}
    for name, p in points.items():
        x, y = np.array(p).T
        if len(x) < 10 or (np.diff(x) <= 0).any():
            raise ValueError(f"The curve {' '.join(name)} needs at least ten points with growing strain.")
        out[name] = x, y
    return out


def prediction(path: pathlib.Path) -> tuple[dict[str, str], dict[str, Curve]]:
    about, rows = table(path, "part,strain,stress_MPa")
    missing = [n for n in ASKED if not about.get(n)]
    if missing:
        raise ValueError(f"These descriptions are missing: {', '.join(missing)}. See prediction.csv.")
    return about, {name[0]: c for name, c in curves_of(rows, 1, PARTS).items()}


def measured(path: pathlib.Path) -> dict[str, dict[str, Curve]]:
    """For each part, the curves of all its copies."""
    out: dict[str, dict[str, Curve]] = {}
    for (part, copy), curve in curves_of(table(path, "part,copy,strain,stress_MPa")[1], 2, PARTS).items():
        out.setdefault(part, {})[copy] = curve
    return out


def distance(y: np.ndarray, real: np.ndarray) -> float:
    """0 is perfect, and 1 is as bad as predicting no stress at all."""
    return float(np.sqrt(((y - real) ** 2).sum() / (real**2).sum()))


def scatter(copies: np.ndarray) -> float:
    """How far one copy typically lies from the middle of the others. No prediction can be asked to be better."""
    if len(copies) < 2:
        return float("nan")
    return float(np.median([distance(c, np.delete(copies, k, 0).mean(0)) for k, c in enumerate(copies)]))


def figures(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Highest stress up to 15% compression, average stress from 20% to 40%, and energy up to the end."""
    out = {"first": float(y[x <= 0.15 + 1e-9].max()), "energy": float(np.trapezoid(y, x))}
    late = (x >= 0.2 - 1e-9) & (x <= 0.4 + 1e-9)
    out["level"] = float(np.trapezoid(y[late], x[late]) / np.ptp(x[late])) if late.sum() > 1 else float("nan")
    return out


def compare(real: dict[str, dict[str, Curve]], answers: dict[str, dict[str, Curve]]) -> list[dict]:
    """One row for each part and prediction. A part is compared up to the last strain that all its copies reached.

    A prediction that stops earlier counts with a stress of zero behind its end, because it did not say anything there.
    """
    rows = []
    for part, copies in sorted(real.items()):
        end = min(min(x[-1], STRAIN) for x, _ in copies.values())
        at = AT[AT <= end + 1e-9]
        all_copies = np.array([np.interp(at, x, y) for x, y in copies.values()])
        middle, spread = all_copies.mean(0), scatter(all_copies)
        want = figures(at, middle)
        for name, curves in answers.items():
            if part not in curves:
                continue
            y = np.interp(at, *curves[part], right=0.0)
            got = figures(at, y)
            rows.append({"part": part, "prediction": name, "compared_until": float(at[-1]), "copies": len(copies),
                         "distance": distance(y, middle), "scatter": spread,
                         **{f"{k}_off": got[k] / want[k] - 1 for k in want}})  # fmt: skip
    return rows


def law(rows: list[tuple[int, list[str]]]) -> tuple[float, list[tuple[float, float]]]:
    """Stiffness and true stress against plastic strain, from the average of all tensile tests.

    The table ends at the highest force, because behind it the bar becomes thinner at one place, and the measured strain
    no longer tells how far the plastic itself is stretched.
    """
    curves = [c for name, c in curves_of(rows, 2, SOLID).items() if name[0] == "tension"]
    if not curves:
        raise ValueError("There is no tensile test in this table.")
    ends = [x[int(np.argmax(y))] for x, y in curves]
    strain = np.linspace(0, min(ends), 400)
    stress = np.mean([np.interp(strain, x, y) for x, y in curves], axis=0)
    first = (strain >= 0.0005) & (strain <= 0.0025)
    if first.sum() < 3:
        raise ValueError("The bars broke before a strain of 0.25%, so no stiffness can be read.")
    young = float(np.polyfit(strain[first], stress[first], 1)[0])
    true_stress, true_strain = stress * (1 + strain), np.log1p(strain)
    plastic = true_strain - true_stress / young
    begins = int(np.argmax(plastic > 5e-4))  # from here on, the bar would not spring back completely
    if plastic[-1] < 0.002:
        raise ValueError("The plastic broke before it bent for good. These programs do not simulate cracks.")
    out = [(float(true_stress[begins]), 0.0)]
    for wanted in np.geomspace(2e-4, plastic[-1] - plastic[begins], 18):
        value = float(np.interp(wanted + plastic[begins], plastic[begins:], true_stress[begins:]))
        out.append((max(value, out[-1][0]), float(wanted)))
    return young, out


def write_law(path: pathlib.Path, out: pathlib.Path) -> None:
    about, rows = table(path, "test,copy,strain,stress_MPa")
    young, points = law(rows)
    lines = "\n".join(f"  - [{s:.3f}, {e:.6f}]" for s, e in points)
    out.write_text(
        f"""schema: metareferee/material/1
name: printed-round-1
law: plastic
youngs_MPa: {young:.1f}
poisson: {about.get("poisson") or 0.35}
# pairs of true stress in MPa and plastic strain
hardening:
{lines}
valid_strain: {points[-1][1]:.4f}
source: The tensile tests in {path.name}
licence: {about.get("licence") or "CC-BY-4.0"}
notes: The table ends at the highest force of the tensile test. Behind this point, the stress stays at its last value.
""",
        encoding="utf-8",
    )
    print(f"Stiffness {young:.0f} MPa, first lasting bend at {points[0][0]:.1f} MPa, table up to {points[-1][1]:.1%}")


def seal(path: pathlib.Path) -> str:
    """Add a secret line, so that nobody can find the curves by trying, and take the fingerprint of the file."""
    text = path.read_text(encoding="utf-8")
    if "# secret:" not in text:
        path.write_text(f"# secret: {secrets.token_hex(16)}\n{text}", encoding="utf-8")
    return fingerprint(path)


def fingerprint(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def report(rows: list[dict]) -> str:
    lines = [
        "| Part | Prediction | Distance from the test | Distance of one copy from the others | First peak "
        "| Level stress | Energy |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in sorted(rows, key=lambda r: (r["part"], r["distance"])):
        lines.append(f"| {r['part']} | {r['prediction']} | {r['distance']:.1%} | {r['scatter']:.1%} | "
                     f"{r['first_off']:+.0%} | {r['level_off']:+.0%} | {r['energy_off']:+.0%} |")  # fmt: skip
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("solid", "seal", "check", "open", "compare"))
    p.add_argument("path", type=pathlib.Path)
    p.add_argument("second", nargs="?")
    a = p.parse_args()
    if a.step in ("solid", "open", "compare") and not a.second:
        p.error(f"The step '{a.step}' needs two names, see the examples above.")
    try:
        if a.step == "solid":
            write_law(a.path, pathlib.Path(a.second))
        elif a.step == "seal":
            copies = {part: len(c) for part, c in measured(a.path).items()}
            print(f"Curves: {copies}\nFingerprint: {seal(a.path)}")
            print("Publish this fingerprint now, and keep the file for yourself until all predictions are there.")
        elif a.step == "open":
            same = fingerprint(a.path) == a.second.strip().lower()
            print("This is the sealed file." if same else "This is NOT the sealed file. Something was changed.")
            sys.exit(0 if same else 1)
        elif a.step == "check":
            about, curves = prediction(a.path)
            print(f"The file is complete: {about['program']}, parts {', '.join(sorted(curves))}")
        else:
            answers = {f.stem: prediction(f)[1] for f in sorted(pathlib.Path(a.second).glob("*.csv"))}
            print(report(compare(measured(a.path), answers)))
    except ValueError as problem:
        sys.exit(f"{a.path.name}: {problem}")


if __name__ == "__main__":
    main()
