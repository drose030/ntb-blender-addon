"""Which materials the sections of `ext_config.ini` name.

The project lists materials by role. Here the lists are matched with the KN5: multilayer tiles join the material they
replace, and names the KN5 does not hold are dropped.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from .ground_look import PLACES
from .kn5_materials import wears_asphalt
from .rain_fx_section import LISTS

# For projects that do not state it.
DEFAULT_WATER_SHADER = {"enabled": True, "type": "POND"}


def water_shader(settings: Mapping[str, Any]) -> dict[str, Any]:
    """The water settings: `{"enabled", "type"}`."""
    return {"enabled": bool(settings.get("water_shader_enabled", DEFAULT_WATER_SHADER["enabled"])),
            "type": str(settings.get("water_type", DEFAULT_WATER_SHADER["type"]))}


GROUND_TILE_PREFIX = "ntb_ground_ml_"
PAINT_PREFIX = "ntb_paint_"
LUMINAIRE = "roadside_luminaire"
TUNNEL_LAMP = "tunnel_lamp"

# The one lens of a signal that is lit; it flashes with CSP and is steadily lit without.
SIGNAL_AMBER = "roadside_signal_lens_amber"
SIGNAL_AMBER_GLOW_RGB = (255, 200, 120)
SIGNAL_AMBER_GLOW = 5.0
# CSP's FLASHING_FREQUENCY is not in Hz: a value of 1 gives a cycle of about 3 s.
SIGNAL_FLASH_PERIOD_S = 1.5
SIGNAL_FLASH_CSP_SECONDS_AT_ONE = 3.0
SIGNAL_FLASH_CSP_VALUE = SIGNAL_FLASH_CSP_SECONDS_AT_ONE / SIGNAL_FLASH_PERIOD_S
SIGNAL_FLASH_HZ = 1.0 / SIGNAL_FLASH_PERIOD_S

# A light keeps about half its strength at this share of its RANGE. The lamps hang TUNNEL_LAMP_DROP_M above the floor.
TUNNEL_HALF_STRENGTH_AT = 0.75
TUNNEL_LAMP_DROP_M = 2.2
TUNNEL_RANGE_MIN_M = 12.0
TUNNEL_RANGE_MAX_M = 24.0


def tunnel_lamp_range(half_width_m: float) -> float:
    """The RANGE at which a wall lamp still has half its strength at the middle of the tube, in whole metres."""
    import math
    reach = math.hypot(half_width_m, TUNNEL_LAMP_DROP_M) / TUNNEL_HALF_STRENGTH_AT
    return float(min(TUNNEL_RANGE_MAX_M, max(TUNNEL_RANGE_MIN_M, math.ceil(reach))))


def wall_lamps_reach_the_middle(half_width_m: float) -> bool:
    """Whether wall lamps can light the middle of the tube; a wider one needs lamps at the ceiling."""
    import math
    return math.hypot(half_width_m, TUNNEL_LAMP_DROP_M) <= TUNNEL_HALF_STRENGTH_AT * TUNNEL_RANGE_MAX_M
# Ending of the material of lit windows.
LIT_SUFFIX = "_lit"
# An extra list beside RainFX's: the materials that wear the asphalt.
ASPHALT = "ASPHALT"


def is_ground_tile(material: str) -> bool:
    return material.startswith(GROUND_TILE_PREFIX)


def ground_tile_place(material: str) -> str:
    """The place in a ground tile's name (`ground_look.PLACES`)."""
    return next((place for place in PLACES[1:] if material.endswith("_" + place)), PLACES[0])


def ground_tiles(kn5_materials: Iterable[str]) -> list[str]:
    """The materials for CSP's tiling fix: the ground's tiles and the gravel shoulder."""
    from .representation import SHOULDER_MATERIAL

    return sorted(dict.fromkeys(name for name in kn5_materials if is_ground_tile(name) or name == SHOULDER_MATERIAL))


def complete_rain_fx(roles: Mapping[str, Iterable[str]], kn5_materials: Iterable[str]) -> dict[str, list[str]]:
    """The RainFX lists with the KN5's tiles added and names it does not hold dropped."""
    present = list(dict.fromkeys(kn5_materials))
    out: dict[str, list[str]] = {}
    for list_name in LISTS:
        names = list(roles.get(list_name) or [])
        members = set(names)
        if list_name == "PUDDLES":
            asphalts = list(roles.get(ASPHALT) or [])
            names += [name for name in present if any(wears_asphalt(name, asphalt) for asphalt in asphalts)]
        if list_name == "ROUGH" and members:
            names += [name for name in present if is_ground_tile(name)]
        if list_name == "LINES":
            names += [name for name in present if name.startswith(PAINT_PREFIX)]
        out[list_name] = [name for name in dict.fromkeys(names) if name in present]
    return out


def complete_grass_fx(grass_fx: Mapping[str, Any], kn5_materials: Iterable[str]) -> dict[str, Any]:
    """The GrassFX lists with the KN5's tiles added and names it does not hold dropped."""
    present = list(dict.fromkeys(kn5_materials))
    out = dict(grass_fx)
    named_grass = list(grass_fx.get("materials") or [])
    named_occluders = list(grass_fx.get("occluders") or [])
    grass = [name for name in named_grass if name in present]
    if named_grass:
        grass += [name for name in present if is_ground_tile(name)]
    grass = list(dict.fromkeys(grass))
    occluders = [name for name in named_occluders if name in present]
    occluders += [name for name in present if any(wears_asphalt(name, base) for base in named_occluders)]
    out["materials"] = grass
    out["occluders"] = [name for name in dict.fromkeys(occluders) if name not in grass]
    if "kind_of" in grass_fx:
        out["kind_of"] = {name: kind for name, kind in (grass_fx.get("kind_of") or {}).items() if name in grass}
    return out


def complete_night_glow(candidates: Iterable[str], kn5_materials: Iterable[str], strength: float) -> list[str]:
    """The materials that glow faintly at night; none on a track without street lamps."""
    present = list(dict.fromkeys(kn5_materials))
    if strength <= 0 or LUMINAIRE not in present:
        return []
    return [name for name in dict.fromkeys(candidates) if name in present]


def night_materials(kn5_materials: Iterable[str]) -> dict[str, list[str]]:
    """The materials of the KN5 that light up, by kind."""
    names = list(kn5_materials)
    return {"luminaires": [name for name in names if name == LUMINAIRE],
            "tunnel_lamps": [name for name in names if name == TUNNEL_LAMP],
            "signal_amber": [name for name in names if name == SIGNAL_AMBER],
            "lit_windows": sorted(name for name in names if name.startswith("detail_windows_") and name.endswith(LIT_SUFFIX))}
