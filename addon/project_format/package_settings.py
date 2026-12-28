"""The package settings and the track's folder name."""

from __future__ import annotations

import re
from hashlib import sha256
from typing import Any

from .project_name import safe_name, unreserved

DEFAULT_PACKAGE_SETTINGS: dict[str, Any] = {
    "building_collision": True,
    "pitboxes": 1,
    "kn5_writer": "own",
    # Brightness of `ksEmissive` on buildings and footways at night, 0 for none. Calibrated in the game.
    "night_glow": 0.0002,
}


def sanitize_track_id(value: str) -> str:
    """A folder name the game accepts. A name without a Latin letter gets a hash, so that two such tracks do not share one."""
    cleaned = re.sub(r"[^a-z0-9_]+", "_", safe_name(value, "", length=len(value) * 4).lower()).strip("_")
    if not cleaned:
        cleaned = "neighborhood_track"
        if any(character.isalnum() for character in value):
            cleaned += "_" + sha256(value.strip().encode("utf-8")).hexdigest()[:8]
    if cleaned[0].isdigit():
        cleaned = "ntb_" + cleaned
    return unreserved(cleaned[:64], "ntb_")


def track_id_of(build_request: dict[str, Any]) -> str:
    """The track's folder name: the setting `track_id`, else the project's id."""
    overrides = dict((build_request.get("profile") or {}).get("ac_package") or {})
    return sanitize_track_id(str(overrides.get("track_id") or build_request.get("project_id") or "neighborhood_track"))


def package_settings(*overrides: dict[str, Any] | None) -> dict[str, Any]:
    settings = dict(DEFAULT_PACKAGE_SETTINGS)
    for override in overrides:
        if override:
            settings.update(override)
    if settings["kn5_writer"] != "own":
        raise ValueError(f"kn5_writer: {settings['kn5_writer']} was retired; NTB's own writer is the only one. Remove the setting.")
    glow = settings["night_glow"]
    if isinstance(glow, bool) or not isinstance(glow, (int, float)) or not glow >= 0:
        raise ValueError(f"night_glow: {glow!r} is no strength; give a number of 0 (no glow) or more.")
    return settings
