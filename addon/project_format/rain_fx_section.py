"""The `[RAIN_FX]` section of `extension/ext_config.ini`."""
from __future__ import annotations

from typing import Iterable, Mapping

# The lists CSP knows.
LISTS = ("PUDDLES", "SOAKING", "ROUGH", "SMOOTH", "LINES")


def rain_fx_section(lists: Mapping[str, Iterable[str]]) -> str:
    """The section, or "" where no material is named."""
    lines = []
    for list_name in LISTS:
        names = [name for name in dict.fromkeys(lists.get(list_name) or []) if name]
        if names:
            lines.append(f"{list_name}_MATERIALS = {', '.join(names)}")
    if not lines:
        return ""
    header = ["[RAIN_FX]",
              "; Written from the materials' roles: asphalt puddles, kerbs and ground are rough,",
              "; railing metal is smooth, markings are paint lines."]
    return "\n".join(header + lines) + "\n"
