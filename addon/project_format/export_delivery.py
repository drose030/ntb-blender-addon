"""Puts an export into the folder the user chose: written completely beside what is there, then moved into place.

The folder keeps a list of what the export wrote (`LIST_FILE`, with checksums). Only these files are ever replaced. An
export that fails leaves the folder as it was."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from .folder_files import inside, read_json
from .project import DIRECTORY, INDEX_FILE

LIST_FILE = "ntb_export.json"
LIST_FORMAT = "ntb-export"
OVERWRITE = "Overwrite the earlier export"


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def earlier_files(folder: Path) -> dict[str, str] | None:
    """The files of the export `folder` holds, with their checksums; None where it has no list."""
    path = Path(folder) / LIST_FILE
    if not path.is_file():
        return None
    listed = read_json(path)
    if not isinstance(listed, dict) or listed.get("format") != LIST_FORMAT or not isinstance(listed.get("files"), dict):
        return None
    return listed["files"]


class Delivery:
    """`with Delivery(folder) as delivery:` write the export into `delivery.new`, then call `delivery.swap()`. Without the
    swap nothing changes."""

    def __init__(self, folder: Path, *, overwrite: bool = False):
        self.folder = Path(folder)
        if self.folder.exists() and not self.folder.is_dir():
            raise ValueError(f"{self.folder} is a file; choose a folder")
        if (self.folder / INDEX_FILE).exists():
            raise ValueError(f"{self.folder} is the inner folder of a project; choose another folder")
        self.earlier = earlier_files(self.folder)
        if self.earlier is None:
            if any((self.folder / name).exists() for name in (DIRECTORY, "ac_export", LIST_FILE)):
                raise ValueError(f"{self.folder} holds a project or an export and no list of what was exported, so nothing in it is replaced; "
                                 "choose another folder")
        elif not overwrite:
            raise ValueError(f"{self.folder} already holds an export; tick \"{OVERWRITE}\" in the export dialog or choose another folder")
        for name, sha256 in (self.earlier or {}).items():
            path = inside(self.folder, name)
            if path.exists() and (not path.is_file() or _sha256(path) != sha256):
                raise ValueError(f"{path} was changed after the earlier export, so it is not overwritten; move it away or choose another folder")

    def __enter__(self) -> "Delivery":
        self._made = [path for path in (self.folder, *self.folder.parents) if not path.exists()]
        self.folder.mkdir(parents=True, exist_ok=True)
        self._scratch = Path(tempfile.mkdtemp(prefix=".ntb", dir=self.folder))
        self.new = self._scratch / "new"
        self.new.mkdir()
        return self

    def __exit__(self, *_: Any) -> None:
        shutil.rmtree(self._scratch, ignore_errors=True)
        for path in self._made:
            _remove_empty(path)

    def in_place(self, value: Any) -> Any:
        """`value` with every path of the temporary folder as it is after the swap."""
        if isinstance(value, dict):
            return {key: self.in_place(entry) for key, entry in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(self.in_place(entry) for entry in value)
        if isinstance(value, str):
            return value.replace(str(self.new.resolve()), str(self.folder.resolve())).replace(str(self.new), str(self.folder))
        return value

    def swap(self) -> None:
        """Remove the earlier export's files and move the new ones in; put everything back where a move fails."""
        files = {path.relative_to(self.new).as_posix(): _sha256(path) for path in sorted(self.new.rglob("*")) if path.is_file()}
        (self.new / LIST_FILE).write_text(json.dumps({"format": LIST_FORMAT, "files": files}, indent=1) + "\n", encoding="utf-8")
        old = [name for name in (*self.earlier, LIST_FILE)] if self.earlier is not None else []
        moved: list[tuple[Path, Path]] = []

        def move(source: Path, target: Path) -> None:
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(source, target)
            moved.append((source, target))

        try:
            for name in old:
                if inside(self.folder, name).is_file():
                    move(inside(self.folder, name), self._scratch / "old" / name)
            for name in (*files, LIST_FILE):
                target = inside(self.folder, name)
                if os.path.lexists(target):
                    raise ValueError(f"{target} is in the way: the add-on did not write it, so it is not replaced; move it away or choose another folder")
                move(self.new / name, target)
        except BaseException:
            for source, target in reversed(moved):
                source.parent.mkdir(parents=True, exist_ok=True)
                os.replace(target, source)
            self._prune(files)
            raise
        self._prune(old)

    def _prune(self, names: Any) -> None:
        """Remove the folders of `names` that are now empty."""
        folders = {parent for name in names for parent in (self.folder / name).parents if parent != self.folder and self.folder in parent.parents}
        for path in sorted(folders, key=lambda path: len(path.parts), reverse=True):
            _remove_empty(path)


def _remove_empty(path: Path) -> None:
    try:
        path.rmdir()
    except OSError:
        pass  # not empty, or not there
