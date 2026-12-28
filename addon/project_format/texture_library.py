"""The list of NTB's ground textures. The add-on does not contain this library."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .data_root import data_root

LIBRARY = data_root(__file__) / "assets" / "textures"


@lru_cache(maxsize=4)
def texture_library(directory: Path = LIBRARY) -> dict[str, dict]:
    """The textures by id: files, span in metres and mean linear colour."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    return {texture: {"albedo": directory / entry["files"]["albedo"]["file"],
                      "normal": directory / entry["files"]["normal"]["file"],
                      "span_m": tuple(float(value) for value in entry["span_m"]),
                      "mean_linear": tuple(float(value) for value in entry["mean_linear"])}
            for texture, entry in manifest["textures"].items()}
