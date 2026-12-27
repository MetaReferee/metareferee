"""Fetch small files of an open data set with a computer of GitHub, because not every computer may reach the archive.

    python tools/fetch_open_data.py list RECORD                      the files of a record at Zenodo and its licence
    python tools/fetch_open_data.py print RECORD NAME [NAME ...]     print these files as lines of letters
    python tools/fetch_open_data.py save LINES FOLDER                turn the printed lines into files again
    python tools/fetch_open_data.py get RECORD FOLDER NAME [NAME ...]    store these files in a folder, print nothing

The printed lines are public. So the program refuses every record whose licence does not allow passing the files on.
Nothing is opened here, and the files do not belong into this repository.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import pathlib
import urllib.request
from typing import Any

FREE = {"cc-by-4.0", "cc0-1.0", "cc-by-sa-4.0"}
LARGEST = 3_000_000
"""Largest file in bytes. Larger ones do not belong into a printed text."""


def record(number: str) -> dict[str, Any]:
    if not number.isdigit():
        raise SystemExit("A record of Zenodo is a whole number.")
    request = urllib.request.Request(f"https://zenodo.org/api/records/{number}", headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as answer:
        found: dict[str, Any] = json.load(answer)
    return found


def show(a: argparse.Namespace) -> dict[str, Any]:
    found = record(a.record)
    about = found["metadata"]
    licence = str(about.get("license", {}).get("id", "unknown")).lower()
    people = "; ".join(p["name"] for p in about.get("creators", []))
    print(f"{about['title']}\nby {people}\n{about.get('doi', found.get('doi'))}, licence {licence}")
    for f in found["files"]:
        print(f"{f['size']:>12} bytes  {f['key']}")
    found["licence"] = licence
    return found


def fetch(file: dict[str, Any]) -> bytes:
    with urllib.request.urlopen(file["links"]["self"], timeout=300) as answer:
        data: bytes = answer.read(LARGEST + 1)
    if len(data) != file["size"]:
        raise SystemExit(f"{file['key']} did not arrive completely.")
    return data


def get(a: argparse.Namespace) -> None:
    files = {f["key"]: f for f in show(a)["files"]}
    a.folder.mkdir(parents=True, exist_ok=True)
    for name in a.names:
        (a.folder / pathlib.PurePosixPath(name).name).write_bytes(fetch(files[name]))


def print_files(a: argparse.Namespace) -> None:
    found = show(a)
    if found["licence"] not in FREE:
        raise SystemExit("This licence does not clearly allow passing the files on. Nothing is printed.")
    files = {f["key"]: f for f in found["files"]}
    for name in a.names:
        if name not in files:
            raise SystemExit(f"There is no file {name!r}.")
        if files[name]["size"] > LARGEST:
            raise SystemExit(f"{name} is larger than {LARGEST} bytes.")
        data = fetch(files[name])
        text = base64.b64encode(data).decode()
        lines = [text[i : i + 4000] for i in range(0, len(text), 4000)] or [""]
        label = base64.urlsafe_b64encode(name.encode()).decode()
        for k, line in enumerate(lines, 1):
            print(f"FILE {label} {k} {len(lines)} {hashlib.sha256(data).hexdigest()} {line}", flush=True)


def save(a: argparse.Namespace) -> None:
    parts: dict[tuple[str, str], dict[int, str]] = {}
    for row in a.lines.read_text(encoding="utf-8").splitlines():
        if row.startswith("FILE "):
            _, label, k, _, mark, text = row.split(" ")
            parts.setdefault((label, mark), {})[int(k)] = text
    a.folder.mkdir(parents=True, exist_ok=True)
    for (label, mark), lines in parts.items():
        name = pathlib.PurePosixPath(base64.urlsafe_b64decode(label).decode()).name
        data = base64.b64decode("".join(lines[k] for k in sorted(lines)), validate=True)
        if hashlib.sha256(data).hexdigest() != mark:
            print(f"{name}: some lines are missing")
            continue
        (a.folder / name).write_bytes(data)
        print(f"{name}: {len(data)} bytes")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    c = sub.add_parser("list")
    c.add_argument("record")
    c.set_defaults(act=show)
    c = sub.add_parser("print")
    c.add_argument("record")
    c.add_argument("names", nargs="+")
    c.set_defaults(act=print_files)
    c = sub.add_parser("get")
    c.add_argument("record")
    c.add_argument("folder", type=pathlib.Path)
    c.add_argument("names", nargs="+")
    c.set_defaults(act=get)
    c = sub.add_parser("save")
    c.add_argument("lines", type=pathlib.Path)
    c.add_argument("folder", type=pathlib.Path)
    c.set_defaults(act=save)
    a = p.parse_args()
    a.act(a)


if __name__ == "__main__":
    main()
