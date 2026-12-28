"""The AI traffic plan for the traffic tool of Custom Shaders Patch (CSP).

The tool needs `data/traffic.json`, script permission in `data/surfaces.ini` and a tag in `ui/ui_track.json`. A track
with these lines fails an online server's integrity check, so traffic is for offline play.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .folder_files import read_json

MODULE = "csp_traffic"
DIRECTORY = "traffic"
SIDECAR = "traffic.json"
PACKAGE_FILE = "data/traffic.json"
TAG = "traffic-planner-ready"
SURFACE_PITCH = "extended-0"
SCRIPTING_SECTION = "_SCRIPTING_PHYSICS"
SCRIPTING_KEYS = ("ALLOW_TOOLS", "ALLOW_TRACK_SCRIPTS", "ALLOW_NEW_MODE_SCRIPTS")

DEFAULT_SETTINGS: dict[str, Any] = {"drive_on": None, "skip_structures": False}
DRIVE_ON = ("right", "left")
# ISO country codes.
LEFT_HAND_COUNTRIES = frozenset({"GB", "IE"})


def requested(request: dict[str, Any]) -> bool:
    """Whether a build request lists the traffic module."""
    return MODULE in (request.get("modules") or [])


def settings_of(profile: dict[str, Any]) -> dict[str, Any]:
    """The settings `drive_on` (`right` or `left`) and `skip_structures` (no lane on bridges and in tunnels)."""
    value = (profile or {}).get(MODULE)
    if value is None:
        return dict(DEFAULT_SETTINGS)
    if not isinstance(value, dict):
        raise ValueError(f"{MODULE}: a table of settings {sorted(DEFAULT_SETTINGS)} or nothing, not {value!r}")
    unknown = set(value) - set(DEFAULT_SETTINGS)
    if unknown:
        raise ValueError(f"{MODULE}: unknown settings {sorted(unknown)}; known: {sorted(DEFAULT_SETTINGS)}")
    settings = {**DEFAULT_SETTINGS, **value}
    if settings["drive_on"] is not None and settings["drive_on"] not in DRIVE_ON:
        raise ValueError(f"{MODULE}.drive_on must be one of {list(DRIVE_ON)}, not {settings['drive_on']!r}")
    if not isinstance(settings["skip_structures"], bool):
        raise ValueError(f"{MODULE}.skip_structures must be true or false, not {settings['skip_structures']!r}")
    return settings


def drive_on_for(country: str | None, settings: dict[str, Any]) -> str:
    """The side traffic keeps to: the setting, else the country's."""
    return settings["drive_on"] or ("left" if str(country or "").upper() in LEFT_HAND_COUNTRIES else "right")


def load(run_directory: Path) -> dict[str, Any] | None:
    """The traffic plan of a run, or None."""
    path = Path(run_directory) / DIRECTORY / SIDECAR
    if not path.is_file():
        return None
    return read_json(path)


def write(run_directory: Path, document: dict[str, Any]) -> Path:
    """Writes the plan into a run folder."""
    target = Path(run_directory) / DIRECTORY
    target.mkdir(parents=True, exist_ok=True)
    path = target / SIDECAR
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def summary(document: dict[str, Any]) -> dict[str, int]:
    """How much a plan holds."""
    return {"lanes": len(document.get("lanes") or []), "intersections": len(document.get("intersections") or [])}


def scripting_lines() -> list[str]:
    """The section `surfaces.ini` needs besides `WAV_PITCH=extended-0`."""
    return [f"[{SCRIPTING_SECTION}]", *(f"{key}=1" for key in SCRIPTING_KEYS)]


def document_errors(document: dict[str, Any]) -> list[str]:
    """What the traffic tool could not read in a plan."""
    errors: list[str] = []
    lanes, intersections = document.get("lanes"), document.get("intersections")
    if not isinstance(lanes, list) or not isinstance(intersections, list):
        return ["traffic.json: lanes and intersections must be lists"]
    if not lanes:
        errors.append("traffic.json holds no lane")
    for kind, items, least in (("lane", lanes, 2), ("intersection", intersections, 3)):
        for item in items:
            points = item.get("points") if isinstance(item, dict) else None
            if not isinstance(points, list) or len(points) < least or any(not isinstance(p, list) or len(p) != 3 for p in points):
                errors.append(f"traffic.json: {kind} {item.get('name', '?') if isinstance(item, dict) else '?'} needs at least {least} points of three numbers")
                break
    if not (document.get("rules") or {}).get("laneRoles"):
        errors.append("traffic.json has no rules.laneRoles")
    return errors
