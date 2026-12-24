"""List and download the files of a public dataset in the archive of ETH Zurich.

    python validation/published_archive.py 20.500.11850/629716                          names, sizes and checksums
    python validation/published_archive.py 20.500.11850/629716 --get lagrangian.zip     download one file

The number is the "handle" of the dataset, which stands in its web address. The archive runs the free software DSpace,
and this program uses its public interface. It checks the size and the checksum of each file after the download.

This program was tested with a small imitation of the archive. It has not been tried with the real one yet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import shutil
import urllib.request
from typing import Any

SERVER = "https://www.research-collection.ethz.ch/server/api"


def _ask(url: str) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as answer:
        out: dict[str, Any] = json.load(answer)
    return out


def files(handle: str, server: str = SERVER) -> list[dict[str, Any]]:
    """Name, size, checksum and address of every original file of a dataset."""
    item = _ask(f"{server}/pid/find?id={handle}")
    out = []
    for bundle in _ask(f"{server}/core/items/{item['uuid']}/bundles?size=100")["_embedded"]["bundles"]:
        if bundle["name"] != "ORIGINAL":
            continue  # licences and small preview pictures
        found = _ask(f"{server}/core/bundles/{bundle['uuid']}/bitstreams?size=100")
        for f in found["_embedded"]["bitstreams"]:
            check = f.get("checkSum") or {}
            out.append(
                {
                    "name": f["name"],
                    "bytes": int(f["sizeBytes"]),
                    "method": str(check.get("checkSumAlgorithm", "")).lower().replace("-", ""),
                    "checksum": check.get("value", ""),
                    "address": f"{server}/core/bitstreams/{f['uuid']}/content",
                }
            )
    return out


def download(file: dict[str, Any], folder: pathlib.Path) -> pathlib.Path:
    """Save one file and compare it with the size and the checksum that the archive states."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / pathlib.PurePath(file["name"]).name
    with urllib.request.urlopen(file["address"], timeout=600) as source, path.open("wb") as target:
        shutil.copyfileobj(source, target, 1 << 22)
    if path.stat().st_size != file["bytes"]:
        raise SystemExit(f"{path.name} has {path.stat().st_size} bytes instead of {file['bytes']}.")
    if file["method"]:
        with path.open("rb") as f:
            if hashlib.file_digest(f, file["method"]).hexdigest() != file["checksum"]:
                raise SystemExit(f"The checksum of {path.name} is wrong. Please download it again.")
    return path


def main(arguments: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="List and download the files of a dataset in the archive of ETH Zurich.")
    p.add_argument("handle", help="number of the dataset, for example 20.500.11850/629716")
    p.add_argument("--get", nargs="*", default=[], help="names of the files to download")
    p.add_argument("--to", default=".", help="folder for the files")
    p.add_argument("--server", default=SERVER)
    a = p.parse_args(arguments)
    there = files(a.handle, a.server)
    for f in there:
        print(f"{f['name']}  {f['bytes'] / 1e6:,.1f} MB  {f['method']} {f['checksum']}")
    for name in a.get:
        match = [f for f in there if f["name"] == name]
        if not match:
            raise SystemExit(f"The dataset has no file named {name}.")
        print(f"Saved {download(match[0], pathlib.Path(a.to))}")


if __name__ == "__main__":
    main()
