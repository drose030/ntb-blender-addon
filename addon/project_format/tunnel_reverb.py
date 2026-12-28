"""The echo in tunnels: `data/audio_sources.ini` and the KN5 nodes it names.

In a `[REVERB_n]` section the effect is full within MINDISTANCE and gone beyond MAXDISTANCE (metres). The values are
FMOD's reverb properties.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

PACKAGE_FILE = "data/audio_sources.ini"
# The game finds audio nodes by the prefix `AC_AUDIO_`.
NODE_PREFIX = "AC_AUDIO_TUNNEL_"
PRESET = "CUSTOM"
VALUES = {
    "DECAY_TIME": 2000,          # ms, 0-20000
    "EARLY_DELAY": 15,           # ms, 0-300
    "LATE_DELAY": 20,            # ms, 0-100
    "HF_REFERENCE": 5000,        # Hz, 20-20000
    "HF_DECAY_RATIO": 60,        # %, 10-100
    "DIFFUSION": 90,             # %, 0-100
    "DENSITY": 100,              # %, 0-100
    "LOW_SHELF_FREQUENCY": 250,  # Hz, 20-1000
    "LOW_SHELF_GAIN": 0,         # dB, -36-12
    "HIGH_CUT": 6000,            # Hz, 20-20000
    "EARLY_LATE_MIX": 80,        # %, 0-100
    "WET_LEVEL": -6,             # dB, -80-20
}


def reverbs(records: Iterable[Any]) -> list[dict[str, Any]]:
    """The reverbs of the records: `node`, `position` in Blender's axes, `min_m` and `max_m`."""
    found = []
    for record in records:
        for anchor in (getattr(record, "attributes", None) or {}).get("reverb") or ():
            found.append({"node": f"{NODE_PREFIX}{len(found)}", "position": [float(v) for v in anchor["position"]],
                          "min_m": float(anchor["min_m"]), "max_m": float(anchor["max_m"])})
    return found


def of_project(project) -> list[dict[str, Any]]:
    """`reverbs` of the project's tunnels."""
    return reverbs(project.records(type="tunnel"))


def audio_sources_ini(anchors: Iterable[dict[str, Any]]) -> str:
    """The text of `data/audio_sources.ini`, or "" without reverbs."""
    sections = []
    for number, anchor in enumerate(anchors):
        lines = [f"[REVERB_{number}]", "ENABLED=1", f"NODE={anchor['node']}", f"MINDISTANCE={int(math.floor(anchor['min_m']))}",
                 f"MAXDISTANCE={int(math.floor(anchor['max_m']))}", f"PRESET={PRESET}"]
        if PRESET == "CUSTOM":
            lines.extend(f"{key}={value}" for key, value in VALUES.items())
        sections.append("\n".join(lines) + "\n")
    return "\n".join(sections)
