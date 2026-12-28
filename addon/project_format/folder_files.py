"""The files of a project folder that the project itself names. A folder that came from elsewhere may name a file
outside it, so every such name goes through `inside`, for reading and for writing. In a project all paths are relative to
its folder, with `/` between the parts."""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import zipfile
import zlib
from pathlib import Path
from typing import Any

import numpy as np

# What Windows keeps for devices, with any ending.
RESERVED = frozenset({"con", "prn", "aux", "nul", *(f"{port}{number}" for port in ("com", "lpt") for number in range(1, 10))})
LONGEST_STEM = 200
# What a damaged file raises, depending on where the damage lies.
DAMAGE = (ValueError, KeyError, TypeError, EOFError, OSError, NotImplementedError, RuntimeError, zipfile.BadZipFile, zlib.error, struct.error)


class OutsideFolder(ValueError):
    """A project names a file outside its folder."""


def relative_name(name: Any) -> str:
    """`name`, if it is a plain path below a folder on every system: not absolute, no drive, no backslash, no `..`."""
    if (not isinstance(name, str) or not name or any(sign in name for sign in "\\:\0")
            or any(not part.strip(" .") for part in name.split("/"))):
        raise OutsideFolder(f"the project names the file {name!r}, which is not a path inside its folder")
    return name


def inside(root: Path, name: Any) -> Path:
    """The path of `name` below `root`. Raises where it leads out of it, by its spelling or through a symbolic link."""
    path = Path(root) / relative_name(name)
    if not path.resolve().is_relative_to(Path(root).resolve()):
        raise OutsideFolder(f"{name!r} leads out of the folder {root}")
    return path


def same_folder(one: Path, other: Path) -> bool:
    """Whether two paths are one folder, as the file system sees it."""
    one, other = Path(one).resolve(), Path(other).resolve()
    return one == other or (one.exists() and other.exists() and os.path.samefile(one, other))


def same_or_nested(one: Path, other: Path) -> bool:
    """Whether two folders are the same or one lies in the other."""
    one, other = Path(one).resolve(), Path(other).resolve()

    def holds(outer: Path, inner: Path) -> bool:
        return outer.exists() and any(same_folder(folder, outer) for folder in (inner, *inner.parents))

    return holds(one, other) or holds(other, one)


def is_reserved(name: str) -> bool:
    return name.split(".")[0].strip().lower() in RESERVED


def file_stem(name: str, taken: set[str] | None = None) -> str:
    """`name` as the beginning of a file name: spaces become `_`. Characters some system does not allow are replaced and a
    hash of the name is added, also where `taken` already holds the stem (in lower case; the stem is added to it)."""
    spaced = name.replace(" ", "_")
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f\x7f]', "_", spaced)[:LONGEST_STEM]
    if stem != spaced or is_reserved(stem) or stem.lower() in (taken or ()):
        stem = f"{stem.replace('.', '_')}-{hashlib.sha256(name.encode('utf-8', 'surrogatepass')).hexdigest()[:8]}"
    if taken is not None:
        taken.add(stem.lower())
    return stem


def damaged(path: Path) -> ValueError:
    return ValueError(f"the file {path} is damaged; unpack or copy the project folder again")


def read_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as error:
        raise damaged(path) from error


def read_arrays(path: Path) -> dict[str, np.ndarray]:
    """The arrays of an `.npz` file."""
    try:
        with np.load(path, allow_pickle=False) as stored:
            return {key: stored[key] for key in stored.files}
    except PermissionError:
        raise
    except DAMAGE as error:
        raise damaged(path) from error
