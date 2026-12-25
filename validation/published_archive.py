"""List and download the files of a public dataset in the archive of ETH Zurich.

    python validation/published_archive.py 20.500.11850/629716                          names, sizes and checksums
    python validation/published_archive.py 20.500.11850/629716 --get lagrangian.zip     download one file
    python validation/published_archive.py 20.500.11850/629716 --look lagrangian.zip    what is inside a zip file
    python validation/published_archive.py 20.500.11850/629716 --take lagrangian.zip "*.csv" --to data

The number is the "handle" of the dataset, which stands in its web address. The archive runs the free software DSpace,
and this program uses its public interface. It checks the size and the checksum of each file after the download.

The last two commands read only the needed parts of a large zip file, so 10 GB on the server can become a few hundred
MB on the way. The zip file holds a checksum for each file inside, and Python compares it. If the server cannot send
parts of a file, the whole file is downloaded first.
"""

from __future__ import annotations

import argparse
import collections
import fnmatch
import hashlib
import io
import json
import pathlib
import shutil
import time
import urllib.request
import zipfile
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


class WholeFileOnly(Exception):
    """The server cannot send a part of a file."""


class RemoteFile(io.RawIOBase):
    """A large file on a server. It is read in blocks, and only where somebody needs it."""

    def __init__(self, address: str, size: int, block: int = 1 << 23) -> None:
        self.address, self.size, self.block = address, size, block
        self.place, self.loaded = 0, 0
        self.kept: collections.OrderedDict[int, bytes] = collections.OrderedDict()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.place

    def seek(self, offset: int, whence: int = 0) -> int:
        self.place = (0, self.place, self.size)[whence] + offset
        return self.place

    def readinto(self, target: Any) -> int:
        wanted, number = min(len(target), self.size - self.place), self.place // self.block
        if wanted <= 0:
            return 0
        if number not in self.kept:
            self.kept[number] = self._load(number)
            while len(self.kept) > 8:
                self.kept.popitem(last=False)
        start = self.place - number * self.block
        piece = self.kept[number][start : start + wanted]
        target[: len(piece)] = piece
        self.place += len(piece)
        return len(piece)

    def _load(self, number: int, tries: int = 5) -> bytes:
        first = number * self.block
        last = min(first + self.block, self.size) - 1
        request = urllib.request.Request(self.address, headers={"Range": f"bytes={first}-{last}"})
        for attempt in range(tries):
            try:
                with urllib.request.urlopen(request, timeout=300) as answer:
                    if answer.status != 206:
                        raise WholeFileOnly
                    data: bytes = answer.read()
                if len(data) == last - first + 1:
                    self.loaded += len(data)
                    return data
            except OSError:  # the connection broke; every error of urllib is one of these
                if attempt == tries - 1:
                    raise
            time.sleep(2**attempt)
        raise SystemExit("The server sent too few bytes again and again.")


def open_zip(file: dict[str, Any], folder: pathlib.Path) -> zipfile.ZipFile:
    """Open a zip file on the server. If the server cannot send parts of it, download all of it first."""
    remote = RemoteFile(file["address"], file["bytes"])
    try:
        return zipfile.ZipFile(io.BufferedReader(remote, 1 << 16))
    except WholeFileOnly:
        print("The server sends whole files only, so the complete file is downloaded.", flush=True)
        return zipfile.ZipFile(download(file, folder))


def describe(z: zipfile.ZipFile) -> str:
    """One line per folder, and one line for each file that is not one of many of the same kind."""
    groups: dict[tuple[str, str], list[zipfile.ZipInfo]] = {}
    for f in z.infolist():
        path = pathlib.PurePosixPath(f.filename)
        if not f.is_dir():
            groups.setdefault((str(path.parent), path.suffix), []).append(f)
    lines = []
    for (folder, kind), members in sorted(groups.items()):
        size = sum(f.file_size for f in members) / 1e6
        if len(members) > 20:
            lines.append(f"{folder}: {len(members):,} files *{kind}, {size:,.1f} MB, first {members[0].filename}")
        else:
            lines += [f"{f.filename}  {f.file_size / 1e6:,.3f} MB" for f in members]
    return "\n".join(lines)


def main(arguments: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="List and download the files of a dataset in the archive of ETH Zurich.")
    p.add_argument("handle", help="number of the dataset, for example 20.500.11850/629716")
    p.add_argument("--get", nargs="*", default=[], help="names of the files to download")
    p.add_argument("--look", metavar="ZIP", help="show what is inside a zip file, without downloading all of it")
    p.add_argument("--take", nargs="+", metavar=("ZIP", "PATTERN"), help="take files out of a zip file, by their names")
    p.add_argument("--to", default=".", help="folder for the files")
    p.add_argument("--server", default=SERVER)
    a = p.parse_args(arguments)
    there = files(a.handle, a.server)
    for f in there:
        print(f"{f['name']}  {f['bytes'] / 1e6:,.1f} MB  {f['method']} {f['checksum']}")
    folder = pathlib.Path(a.to)

    def find(name: str) -> dict[str, Any]:
        match = [f for f in there if f["name"] == name]
        if not match:
            raise SystemExit(f"The dataset has no file named {name}.")
        return match[0]

    for name in a.get:
        print(f"Saved {download(find(name), folder)}")
    if a.look:
        with open_zip(find(a.look), folder) as z:
            print(describe(z))
    if a.take:
        name, *patterns = a.take
        with open_zip(find(name), folder) as z:
            for pattern in patterns:
                members = [f for f in z.infolist() if fnmatch.fnmatchcase(f.filename, pattern) and not f.is_dir()]
                if not members:
                    raise SystemExit(f"No file in {name} fits the pattern {pattern}.")
                for f in members:
                    z.extract(f, folder)  # Python removes ".." and leading slashes from the names
                size = sum(f.file_size for f in members) / 1e6
                print(f"{pattern}: {len(members):,} files, {size:,.1f} MB, first {members[0].filename}", flush=True)


if __name__ == "__main__":
    main()
