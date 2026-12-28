"""The material names NTB uses. Project settings name materials by older names, the keys of `OWN_TEXTURES`."""
from __future__ import annotations

from typing import Any, Mapping

# Name in the settings -> texture of NTB's library.
OWN_TEXTURES = {
    "asphalt1": "road_asphalt",
    "curb": "kerb_concrete",
    "grass": "ground_grass",
    "grass_Y": "ground_grass_dry",
    "wild_grass": "ground_wild_grass",
    "Ground062L": "ground_bare",
    "concrete": "bridge_concrete",
    "Metal037": "railing_metal",
    "guard_rail": "railing_metal",
    "fence1": "fence_chain_link",
}
# Textures whose alpha cuts holes into the surface.
CUT_OUT = frozenset({"fence_chain_link"})
SPAN_PROPERTY = "ntb_span_m"
# Metres of road one tile of the asphalt covers.
ROAD_ALONG_M = 7.4
PREFIX = "ntb_"


def own_name(material: str) -> str:
    """The material that takes the place of an older name."""
    return PREFIX + OWN_TEXTURES[material]


def role_names(roles: Mapping[str, Any]) -> dict[str, str]:
    """The material each role of the settings wears."""
    names = {role: str(name or "") for role, name in (roles or {}).items()}
    return {role: own_name(name) if name in OWN_TEXTURES else name for role, name in names.items()}
