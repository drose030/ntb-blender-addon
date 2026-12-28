"""Which program wrote an export; it goes into `package_manifest.json`."""

from __future__ import annotations

import tomllib
from importlib import metadata
from typing import Any

from .data_root import SHIPPED_MARKER, data_root

ADDON = "Blender add-on"
PIPELINE = "NTB pipeline"


def addon_version() -> str | None:
    """The version from the add-on's manifest, or None where the code runs outside the add-on."""
    manifest = data_root(__file__) / SHIPPED_MARKER
    if not manifest.is_file():
        return None
    return str(tomllib.loads(manifest.read_text(encoding="utf-8")).get("version") or "") or None


def maker() -> dict[str, Any]:
    version = addon_version()
    if version is not None:
        return {"program": ADDON, "version": version}
    try:
        return {"program": PIPELINE, "version": metadata.version("neighborhood_track_builder")}
    except metadata.PackageNotFoundError:
        return {"program": PIPELINE, "version": "unknown"}
