"""Writes the Assetto Corsa track package around the KN5 and reads the KN5 back.

The read-back has a parser of its own, sharing no code with the writer (`kn5.py`), so that it can catch the writer's
mistakes.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
import json
import math
import re
import struct

from . import ai_line, credits, csp_traffic, distant_ground, sidecars, tunnel_reverb, vao_patch
from .folder_files import inside
from .inspection_layouts import SPAWN_KEYS, SPAWN_NODES, write_spawn_kn5
from .ground_look import PLACES
from .package_materials import SIGNAL_AMBER_GLOW, SIGNAL_AMBER_GLOW_RGB, SIGNAL_FLASH_CSP_VALUE, ground_tile_place, is_ground_tile, tunnel_lamp_range
from .project_name import is_plain
from .package_settings import DEFAULT_PACKAGE_SETTINGS, package_settings, sanitize_track_id, track_id_of  # noqa: F401
from .project import Project
from .rain_fx_section import rain_fx_section
from .render_coverage import encode_png
from .representation import TREE_MATERIAL
from .textures import dds_header
from .tree_fx import (DEFAULT_BRIGHTNESS, LIST_KEY, RECORDS_FILE, TreeLibrary, brightness as tree_brightness, check_package as check_tree_fx,
                      export_mode, write_trees)


PACKAGE_MANIFEST = "package_manifest.json"
PACKAGE_PLAN = "package_plan.json"
PHYSICS_NAME = re.compile(r"^(\d+)([A-Z]+)_")
# Folder names of the default layout; no other layout may use them.
RESERVED_FOLDERS = ("data", "ui", "extension", "skins", "ai", "textures", "cameras")
MAP_MAX_SIZE = 1600
# A smaller texture is a flat colour, which needs no mipmaps.
MIPMAP_WARNING_BYTES = 4096
MAP_MARGIN = 20
OUTLINE_SIZE = 512
VERTEX_LIMIT = 65536

# For projects that do not state these values.
ROUGHNESS_DEFAULTS: dict[str, float] = {"sin_height": 0.0, "sin_length": 0.0, "vibration_gain": 0.0, "vibration_length": 0.0}
# SIN_HEIGHT is the height of the bumps in metres, SIN_LENGTH their number per metre. VIBRATION_* is undocumented.
# Values calibrated in the game.
KERB_RUMBLE = {"ff_effect": "1", "sin_height": 0.010, "sin_length": 2.0, "vibration_gain": 1.0, "vibration_length": 1.5}
GRASS_UNEVEN = {"sin_height": 0.004, "sin_length": 1.0, "vibration_gain": 0.2, "vibration_length": 1.0}
BALLAST_UNEVEN = {"sin_height": 0.003, "sin_length": 1.5, "vibration_gain": 0.2, "vibration_length": 1.0}
SHOULDER_UNEVEN = {"sin_height": 0.004, "sin_length": 2.0, "vibration_gain": 0.4, "vibration_length": 1.0}

SURFACE_CLASSES: dict[str, dict[str, Any]] = {
    "ROAD": {"friction": 0.98, "damping": 0.0, "dirt_additive": 0.0, "is_valid_track": 1, "is_pitlane": 0, "ff_effect": "NULL", "wav": ""},
    "KERB": {"friction": 0.92, "damping": 0.0, "dirt_additive": 0.0, "is_valid_track": 1, "is_pitlane": 0, "wav": "kerb.wav", **KERB_RUMBLE},
    "GRASS": {"friction": 0.60, "damping": 0.15, "dirt_additive": 1.0, "is_valid_track": 0, "is_pitlane": 0, "ff_effect": "NULL", "wav": "grass.wav", **GRASS_UNEVEN},
    "PIT": {"friction": 0.97, "damping": 0.0, "dirt_additive": 0.0, "is_valid_track": 1, "is_pitlane": 1, "ff_effect": "NULL", "wav": ""},
    # is_valid_track 0: a lap over the car park must not count.
    "PARK": {"friction": 0.96, "damping": 0.0, "dirt_additive": 0.0, "is_valid_track": 0, "is_pitlane": 0, "ff_effect": "NULL", "wav": ""},
    "BALLAST": {"friction": 0.72, "damping": 0.12, "dirt_additive": 0.6, "is_valid_track": 0, "is_pitlane": 0, "ff_effect": "NULL", "wav": "", **BALLAST_UNEVEN},
    "GRAVEL": {"friction": 0.70, "damping": 0.10, "dirt_additive": 0.5, "is_valid_track": 0, "is_pitlane": 0, "ff_effect": "NULL", "wav": "gravel.wav",
               **SHOULDER_UNEVEN},
}
# In the order of `surfaces.ini`.
SURFACE_KEYS = ("ROAD", "KERB", "GRASS", "PIT", "PARK", "BALLAST", "GRAVEL")


def surfaces_section() -> dict[str, Any]:
    """The keys and values of `surfaces.ini`, as the project keeps them."""
    return {"keys": list(SURFACE_KEYS), "classes": {key: {**ROUGHNESS_DEFAULTS, **SURFACE_CLASSES[key]} for key in SURFACE_KEYS}}


# Meshes named WALL stop the car. Declaring WALL in surfaces.ini would turn them into ground, and the car would drive
# through every wall.
BUILT_IN_SURFACE_KEYS = frozenset({"WALL"})


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


CREDIT_SENTENCE = "Map data © OpenStreetMap contributors and the official sources listed in CREDITS.txt in the track folder."


def track_identity(build_request: dict[str, Any], facts: dict[str, Any]) -> dict[str, Any]:
    """Track id, display name and the metadata of `ui_track.json`."""
    overrides = dict((build_request.get("profile") or {}).get("ac_package") or {})
    project_id = str(build_request.get("project_id") or "neighborhood_track")
    track_id = track_id_of(build_request)
    titled = project_id.replace("_", " ").replace("-", " ").strip().title() if is_plain(project_id) else project_id.strip()
    name = str(overrides.get("name") or titled or "Neighborhood Track")
    description = str(overrides.get("description") or (
        "Neighborhood roads generated by Neighborhood Track Builder. " + CREDIT_SENTENCE
        + " Automated base build: neutral collision surfaces, road surfaces built from the map, terrain, and rough buildings. Not game-tested."
    ))
    georeference = facts.get("georeference") or {}
    road = facts.get("road") or {}
    return {
        "track_id": track_id,
        "name": name,
        "description": description,
        "country": str(overrides.get("country") or facts.get("country") or ""),
        "city": str(overrides.get("city") or ""),
        "timezone": str(overrides.get("timezone") or facts.get("timezone") or ""),
        "geotags": [f"{georeference['latitude']:.6f}", f"{georeference['longitude']:.6f}"] if georeference else [],
        "length_m": float(facts.get("route_length_m") or 0.0),
        "width_m": float(road.get("width_m") or 8.0),
        "closed": bool(road.get("closed")),
        "run": road.get("run") or "clockwise",
        "pipeline_version": str(facts.get("pipeline_version") or ""),
        "run_id": str(facts.get("run_id") or ""),
    }


def weather_fx_lines(geotags: Sequence[str], timezone: str = "") -> list[str]:
    """CSP's `[WEATHER_FX]` section: coordinates in decimal degrees for the sun's path, `timezone` a TZ database name.
    """
    try:
        latitude, longitude = float(geotags[0]), float(geotags[1])
    except (IndexError, TypeError, ValueError):
        return []
    return ["[WEATHER_FX]", f"LATITUDE={latitude:.6f}", f"LONGITUDE={longitude:.6f}", *([f"TIMEZONE_ID={timezone}"] if timezone else []), ""]


def surfaces_ini(keys: Sequence[str], classes: dict[str, dict[str, Any]] | None = None, traffic: bool = False,
                 geotags: Sequence[str] = (), timezone: str = "") -> str:
    """The text of `data/surfaces.ini`. `geotags` are latitude and longitude; `traffic` adds what CSP's traffic tool
    needs."""
    lines = []
    for index, key in enumerate(keys):
        values = {**ROUGHNESS_DEFAULTS, **((classes or {}).get(key) or SURFACE_CLASSES[key])}
        lines.extend([
            f"[SURFACE_{index}]",
            f"KEY={key}",
            f"FRICTION={values['friction']:.2f}",
            f"DAMPING={values['damping']:.2f}",
            f"WAV={values['wav']}",
            f"WAV_PITCH={csp_traffic.SURFACE_PITCH if traffic and index == 0 else 0}",
            f"FF_EFFECT={values['ff_effect']}",
            f"DIRT_ADDITIVE={values['dirt_additive']:.1f}",
            f"IS_VALID_TRACK={values['is_valid_track']}",
            "BLACK_FLAG_TIME=0",
            f"SIN_HEIGHT={values['sin_height']:g}",
            f"SIN_LENGTH={values['sin_length']:g}",
            f"IS_PITLANE={values['is_pitlane']}",
            f"VIBRATION_GAIN={values['vibration_gain']:g}",
            f"VIBRATION_LENGTH={values['vibration_length']:g}",
            "",
        ])
    lines.extend(weather_fx_lines(geotags, timezone))
    if traffic:
        lines.extend([*csp_traffic.scripting_lines(), ""])
    return "\n".join(lines)


def track_models(plan: dict[str, Any], *first: str) -> list[str]:
    """The KN5 files a layout loads, those in `first` before the track's own."""
    far = [plan[distant.PLAN_KEY] for distant in sidecars.DISTANT if plan.get(distant.PLAN_KEY)]
    return [*first, plan["kn5_file"], *far]


def models_ini(kn5_filenames: Sequence[str]) -> str:
    lines = []
    for index, filename in enumerate(kn5_filenames):
        lines.extend([f"[MODEL_{index}]", f"FILE={filename}", "POSITION=0,0,0", "ROTATION=0,0,0", ""])
    return "\n".join(lines)


def map_parameters(points_ac: Sequence[Sequence[float]], max_size: int = MAP_MAX_SIZE, margin: int = MAP_MARGIN) -> dict[str, float]:
    """The values of map.ini: pixel = (coordinate + offset) / scale, north at the top."""
    xs = [point[0] for point in points_ac]
    zs = [point[2] for point in points_ac]
    if not xs:
        raise ValueError("The track map needs at least one road vertex")
    extent = max(max(xs) - min(xs), max(zs) - min(zs), 1.0)
    scale = extent / float(max_size - 2 * margin)
    width = int(math.ceil((max(xs) - min(xs)) / scale)) + 2 * margin
    height = int(math.ceil((max(zs) - min(zs)) / scale)) + 2 * margin
    return {
        "width": width,
        "height": height,
        "margin": margin,
        "scale_factor": scale,
        "max_size": max_size,
        "x_offset": -min(xs) + margin * scale,
        "z_offset": -min(zs) + margin * scale,
        "drawing_size": 10,
    }


def map_ini(parameters: dict[str, float]) -> str:
    return "\n".join([
        "[PARAMETERS]",
        f"WIDTH={parameters['width']}",
        f"HEIGHT={parameters['height']}",
        f"MARGIN={parameters['margin']}",
        f"SCALE_FACTOR={parameters['scale_factor']:.6f}",
        f"MAX_SIZE={parameters['max_size']}",
        f"X_OFFSET={parameters['x_offset']:.3f}",
        f"Z_OFFSET={parameters['z_offset']:.3f}",
        f"DRAWING_SIZE={parameters['drawing_size']}",
        "",
    ])


def map_pixel(point_ac: Sequence[float], parameters: dict[str, float]) -> tuple[float, float]:
    return (
        (point_ac[0] + parameters["x_offset"]) / parameters["scale_factor"],
        (point_ac[2] + parameters["z_offset"]) / parameters["scale_factor"],
    )


def rasterize_map(triangles: Sequence[Sequence[Sequence[float]]], parameters: dict[str, float]) -> list[bytearray]:
    """White road pixels on a transparent ground, as RGBA rows."""
    width, height = int(parameters["width"]), int(parameters["height"])
    rows = [bytearray(width * 4) for _ in range(height)]
    for triangle in triangles:
        pixels = [map_pixel(point, parameters) for point in triangle]
        (ax, ay), (bx, by), (cx, cy) = pixels
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(area) <= 1e-12:
            continue
        x_start = max(0, int(math.floor(min(ax, bx, cx))))
        x_end = min(width - 1, int(math.ceil(max(ax, bx, cx))))
        y_start = max(0, int(math.floor(min(ay, by, cy))))
        y_end = min(height - 1, int(math.ceil(max(ay, by, cy))))
        for py in range(y_start, y_end + 1):
            sy = py + 0.5
            row = rows[py]
            for px in range(x_start, x_end + 1):
                sx = px + 0.5
                w0 = ((bx - ax) * (sy - ay) - (by - ay) * (sx - ax)) / area
                w1 = ((cx - bx) * (sy - by) - (cy - by) * (sx - bx)) / area
                w2 = ((ax - cx) * (sy - cy) - (ay - cy) * (sx - cx)) / area
                if w0 >= -1e-9 and w1 >= -1e-9 and w2 >= -1e-9:
                    row[px * 4:px * 4 + 4] = b"\xff\xff\xff\xff"
    return rows


def downscale_rgba(rows: Sequence[bytes], width: int, height: int, target: int) -> tuple[int, int, list[bytes]]:
    """Box-filters an RGBA image into a square of `target` pixels, keeping its aspect."""
    scale = max(width, height) / float(target)
    out_width = max(1, int(round(width / scale)))
    out_height = max(1, int(round(height / scale)))
    result = []
    for oy in range(out_height):
        y0, y1 = int(oy * scale), max(int(oy * scale) + 1, int((oy + 1) * scale))
        row = bytearray(out_width * 4)
        for ox in range(out_width):
            x0, x1 = int(ox * scale), max(int(ox * scale) + 1, int((ox + 1) * scale))
            total = [0, 0, 0, 0]
            count = 0
            for sy in range(y0, min(y1, height)):
                source = rows[sy]
                for sx in range(x0, min(x1, width)):
                    for channel in range(4):
                        total[channel] += source[sx * 4 + channel]
                    count += 1
            if count:
                row[ox * 4:ox * 4 + 4] = bytes(value // count for value in total)
        result.append(bytes(row))
    return out_width, out_height, result


def ui_track_json(identity: dict[str, Any], pitboxes: int, traffic: bool = False) -> dict[str, Any]:
    return {
        "name": identity["name"],
        "description": identity["description"],
        "tags": ["neighborhood", "generated", "ntb", *([csp_traffic.TAG] if traffic else [])],
        "geotags": identity["geotags"],
        "country": identity["country"],
        "city": identity["city"],
        "length": str(int(round(identity["length_m"]))),
        "width": str(int(round(identity["width_m"]))),
        "pitboxes": str(int(pitboxes)),
        "run": identity["run"],
        "author": "Neighborhood Track Builder",
        "version": identity["pipeline_version"],
    }


# CSP draws the materials listed in a `Material_Water` section as water; without CSP the file is ignored.
WATER_TYPES = ("LAKE", "POND", "POOL", "SEA", "OCEAN")


def ext_config_ini(water_materials: Sequence[str], water_type: str = "POND", grass_fx: dict[str, Any] | None = None,
                   rain_fx: dict[str, Any] | None = None, night: dict[str, Any] | None = None,
                   tree_fx: dict[str, Any] | None = None, kn5_file: str | None = None, out_of_reflections: Sequence[str] = (),
                   tiling_fix: Sequence[str] = ()) -> str:
    """The text of `extension/ext_config.ini`, or "" where there is nothing to write."""
    materials = [name for name in dict.fromkeys(water_materials) if name]
    if materials and water_type not in WATER_TYPES:
        raise ValueError(f"Unknown water type {water_type!r}; expected one of {', '.join(WATER_TYPES)}")
    after_dark = night_sections(night or {})
    distant_emissives = distant_emissive_sections(night or {})
    includes = (["common/materials_track.ini"] if materials or distant_emissives else []) + (["common/conditions.ini"] if after_dark else [])
    sections = []
    if includes:
        sections.append(f"[INCLUDE]\nINCLUDE = {', '.join(includes)}\n")
    if materials:
        sections.append(f"[Material_Water]\nMaterials = {', '.join(materials)}\nType = {water_type}\n")
    grass = grass_fx_section(grass_fx or {})
    if grass:
        sections.append(grass)
    rain = rain_fx_section(rain_fx or {})
    if rain:
        sections.append(rain)
    trees = trees_section(tree_fx or {})
    if trees:
        sections.append(trees)
    hidden = hidden_cards_section(tree_fx or {}, kn5_file)
    if hidden:
        sections.append(hidden)
    if after_dark:
        sections.append(after_dark)
    if distant_emissives:
        sections.append(distant_emissives)
    distant = reflections_section(out_of_reflections)
    if distant:
        sections.append(distant)
    tiling = tiling_fix_section(tiling_fix)
    if tiling:
        sections.append(tiling)
    return "\n".join(sections)


# `ksAlphaRef = -193` switches on CSP's tiling fix, which hides the repeat of a texture.
TILING_FIX_PROPERTY = "ksAlphaRef, -193"


def tiling_fix_section(materials: Sequence[str]) -> str:
    """The section that applies CSP's tiling fix to `materials`, or ""."""
    names = [name for name in dict.fromkeys(materials) if name]
    if not names:
        return ""
    return _section("SHADER_REPLACEMENT_...", {"MATERIALS": ", ".join(names), "PROP_0": TILING_FIX_PROPERTY})


# The dots in section names such as `[SHADER_REPLACEMENT_...]` are literal: CSP numbers those sections itself.
def reflections_section(materials: Sequence[str]) -> str:
    """The section that keeps `materials` out of reflections and mirrors, or ""."""
    names = [name for name in dict.fromkeys(materials) if name]
    if not names:
        return ""
    return _section("SHADER_REPLACEMENT_...", {"MATERIALS": ", ".join(names), "INCLUDE_IN_CUBEMAP": "0", "INCLUDE_IN_SECONDARY_VIEWS": "0"})


# GrassFX grows grass on GRASS_MATERIALS and hides it under OCCLUDING_MATERIALS. MASK_MAIN_THRESHOLD is how green a
# texel must be to grow grass; -1 grows it everywhere.
def grass_fx_section(grass_fx: dict[str, Any]) -> str:
    """The `[GRASS_FX]` section with its grass kinds, or ""."""
    materials = [name for name in dict.fromkeys(grass_fx.get("materials") or []) if name]
    if not materials or not grass_fx.get("enabled", True):
        return ""
    occluders = [name for name in dict.fromkeys(grass_fx.get("occluders") or []) if name and name not in materials]
    lines = ["[GRASS_FX]", f"GRASS_MATERIALS = {', '.join(materials)}"]
    if occluders:
        lines.append(f"OCCLUDING_MATERIALS = {', '.join(occluders)}")
    lines += _grass_shape_lines(grass_fx)
    return "\n".join(["\n".join(lines) + "\n", *grass_kind_sections(grass_fx, materials)])


GRASS_SHAPE_KEYS = ("shape_size", "shape_tidy", "shape_cut", "shape_width", "mask_main_threshold", "mask_red_threshold", "mask_min_luminance",
                    "mask_max_luminance")
# CSP knows four configurations at most.
GRASS_CONFIGURATION_LETTERS = "ABCD"
# In the order of `ground_look.KINDS`.
MASK_CHANNELS = ("MASK_R", "MASK_G", "MASK_B", "MASK_A")


def _grass_shape_lines(values: Mapping[str, Any]) -> list[str]:
    return [f"{name.upper()} = {float(values[name]):g}" for name in GRASS_SHAPE_KEYS if values.get(name) is not None]


# `[GRASS_FX]` itself is the default kind. Every other kind is a `[GRASS_FX_CONFIGURATION_x]`, and a
# `[GRASS_FX_ADJUSTMENT_...]` maps materials to it: whole ones by `MAP`, multilayer tiles by the channels of their mask.
def grass_kind_sections(grass_fx: Mapping[str, Any], materials: Sequence[str]) -> list[str]:
    """The configurations and adjustments of the grass kinds."""
    kinds = dict(grass_fx.get("kinds") or {})
    base = grass_fx.get("base_kind")
    if not kinds or base is None:
        return []
    letters = dict(grass_fx.get("letters") or {})
    if sorted(letters) != sorted(kinds) or not set(letters.values()) <= set(GRASS_CONFIGURATION_LETTERS) or len(set(letters.values())) != len(letters):
        raise ValueError(f"each grass kind needs its own configuration letter of {GRASS_CONFIGURATION_LETTERS}; got {letters} for {sorted(kinds)}")
    kinds = {kind: kinds[kind] for kind in sorted(kinds, key=letters.__getitem__)}
    kind_of = dict(grass_fx.get("kind_of") or {})
    tiles = [name for name in materials if is_ground_tile(name)]
    by_kind: dict[str, list[str]] = {}
    for name in materials:
        if name not in tiles and kind_of.get(name, base) != base:
            by_kind.setdefault(kind_of[name], []).append(name)
    by_place: dict[str, list[str]] = {}
    for name in tiles:
        by_place.setdefault(ground_tile_place(name), []).append(name)
    masks: dict[str, tuple[list[str], list[str]]] = {}
    for place in sorted(by_place, key=lambda place: PLACES.index(place) if place in PLACES else len(PLACES)):
        stated = (grass_fx.get("place_mask_kinds") or {}).get(place) if place != PLACES[0] else None
        mask = [str(kind) for kind in (stated or grass_fx.get("mask_kinds") or [])]
        if mask and len(mask) != len(MASK_CHANNELS):
            raise ValueError(f"the multilayer mask has {len(MASK_CHANNELS)} channels; got {len(mask)} grass kinds for it")
        if mask and not set(mask) <= {base}:
            masks[place] = (by_place[place], mask)
    used = set(by_kind) | {kind for _, mask in masks.values() for kind in mask}
    unknown = sorted(used - set(letters))
    if unknown:
        raise ValueError(f"grass kind(s) {unknown} have no GrassFX configuration; known: {', '.join(kinds)}")
    sections = [_section(f"GRASS_FX_CONFIGURATION_{letters[kind]}", dict(line.split(" = ", 1) for line in _grass_shape_lines(values)))
                for kind, values in kinds.items() if kind in used]
    sections += [_section("GRASS_FX_ADJUSTMENT_...", {"MATERIALS": ", ".join(by_kind[kind]), "MAP": f"{letters[kind]}, 1"})
                 for kind in kinds if kind in by_kind]
    for names, mask in masks.values():
        sections.append(_section("GRASS_FX_ADJUSTMENT_...", {"MATERIALS": ", ".join(names), "USE_MULTILAYER_MASK": "1",
                                                              **{channel: f"{letters[kind]}, 1" for channel, kind in zip(MASK_CHANNELS, mask)}}))
    return sections


def trees_section(tree_fx: dict[str, Any]) -> str:
    """The `[TREES]` section for CSP's 3D trees (TreeFX), or ""."""
    if not tree_fx.get("records"):
        return ""
    materials = [name for name in dict.fromkeys(tree_fx.get("surface_materials") or []) if name]
    lines = ["[TREES]", "ACTIVE = 1", f"LIST_0 = {LIST_KEY}"]
    if materials:
        lines.append(f"SURFACE_MATERIALS = {', '.join(materials)}")
    return "\n".join(lines) + "\n"


# With TreeFX the flat trees in the KN5 must be hidden, or CSP draws every tree twice. The dots in
# `[MODEL_REPLACEMENT_...]` are literal: CSP ignores a section with a name of its own in their place.
def hidden_cards_section(tree_fx: dict[str, Any], kn5_file: str | None) -> str:
    """The section that hides the flat trees of the KN5 when CSP is running, or ""."""
    meshes = [name for name in dict.fromkeys(tree_fx.get("hide_meshes") or []) if name]
    if not meshes or not kn5_file or not tree_fx.get("records") or tree_fx.get("mode") != "both":
        return ""
    return _section("MODEL_REPLACEMENT_...", {"FILE": str(kn5_file), "HIDE": ", ".join(meshes)})


def baked_card_meshes(export_objects: Iterable[dict[str, Any]]) -> list[str]:
    """The KN5 nodes that wear the flat trees' material."""
    found = []
    for entry in export_objects or []:
        node = entry.get("kn5_node")
        materials = entry.get("materials") or []
        if node and TREE_MATERIAL in materials:
            # A node is hidden whole, so it may wear nothing but the trees' material.
            others = [name for name in materials if name != TREE_MATERIAL]
            if others:
                raise ValueError(f"the KN5 node {node} wears the tree cards and {', '.join(others)}: hiding it from CSP would hide those too")
            found.append(str(node))
    return list(dict.fromkeys(found))


def tree_fx_plan(facts: dict[str, Any], project: Project | None, run_directory: Path, rain_fx: dict[str, Any]) -> dict[str, Any]:
    """The TreeFX trees of the package and the materials they stand on; empty where there are none."""
    vegetation = facts.get("vegetation") or {}
    mode = export_mode({"vegetation_export": vegetation.get("export", "baked")})
    if mode == "baked":
        return {}
    if project is not None:
        listed = project.attachment("treefx")
    else:
        path = Path(run_directory) / RECORDS_FILE
        listed = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    records = (listed or {}).get("trees") or []
    surfaces = [*(rain_fx.get("ROUGH") or []), *(rain_fx.get("PUDDLES") or [])]
    place = vegetation.get("place")
    return {"mode": mode, "records": records, "surface_materials": list(dict.fromkeys(surfaces)),
            "brightness": tree_brightness({"treefx_brightness": vegetation.get("brightness", DEFAULT_BRIGHTNESS)}),
            **({"place": place} if place else {})} if records else {}


# CSP reads a condition's INPUT as arithmetic over raw inputs only. A function such as `max`, another condition's name
# or an input it does not know leaves the condition on by day. Two sections on one material fight each other, so each
# light has one condition: SUN in degrees from the zenith (88 and more is night) plus a weighted RAIN. Numbered from
# `CONDITION_BASE` to stay clear of 74-93 in CSP's `common/conditions.ini`.
CONDITION_BASE = 20
LAMPS_CONDITION = "NTB_LAMPS_ON"
WINDOWS_CONDITION = "NTB_WINDOWS_ON"
CONDITIONS: dict[str, dict[str, str]] = {
    LAMPS_CONDITION: {"NAME": LAMPS_CONDITION, "INPUT": "'SUN + RAIN * 440'", "LUT": "(|0=0|88=0|88=1|100000=1)",
                      "LAG": "0.97"},
    WINDOWS_CONDITION: {"NAME": WINDOWS_CONDITION, "INPUT": "'SUN + RAIN * 700'", "LUT": "(|0=0|82=0|88=1|100000=1)",
                        "LAG": "0.97"},
}
LAMP_GLOW = "255, 214, 160, 1.5"        # red, green, blue, brightness of ksEmissive
WINDOW_GLOW = "255, 196, 120, 0.005"   # calibrated in the game
NIGHT_GLOW_COLOUR = "255, 214, 160"
LAMP_LIGHT = {
    "COLOR": "255, 205, 140, 0.02", "COLOR_OFF": "0", "DIRECTION": "0, -1, 0", "OFFSET": "0, -0.6, 0", "SPOT": "160",
    "SPOT_SHARPNESS": "0.8", "RANGE": "24", "RANGE_GRADIENT_OFFSET": "0.65", "CLUSTER_THRESHOLD": "8", "FADE_AT": "300",
    "FADE_SMOOTH": "50", "SPECULAR_MULT": "0.5",
}


# A tunnel is dark by day too, so its lamps have no condition. Lamps stand every 5 m, which is why the values differ
# from the street lamps'.
TUNNEL_LAMP_GLOW = "255, 235, 191, 8.0"


# FLASHING_FREQUENCY is not in Hz: a value of 1 gives a cycle of about 3 s.
SIGNAL_FLASH_CONDITION = "NTB_SIGNAL_FLASH"
CONDITIONS[SIGNAL_FLASH_CONDITION] = {
    "NAME": SIGNAL_FLASH_CONDITION, "INPUT": "ONE", "FLASHING_FREQUENCY": f"{SIGNAL_FLASH_CSP_VALUE:g}", "FLASHING_SMOOTHNESS": "0",
    "FLASHING_SKIP_OFF_STATE": "0", "FLASHING_NOISE_AMPLITUDE": "0", "FLASHING_MIN_VALUE": "0", "FLASHING_SYNCED": "1"}
SIGNAL_AMBER_FLASH = f"{', '.join(str(channel) for channel in SIGNAL_AMBER_GLOW_RGB)}, {SIGNAL_AMBER_GLOW:g}"
TUNNEL_LAMP_LIGHT = {
    "COLOR": "255, 214, 160, 0.04", "COLOR_OFF": "0", "DIRECTION": "0, -1, 0", "OFFSET": "0, -0.3, 0", "SPOT": "180",
    "SPOT_SHARPNESS": "0.9", "RANGE": "12", "RANGE_GRADIENT_OFFSET": "0.5", "CLUSTER_THRESHOLD": "3", "FADE_AT": "120",
    "FADE_SMOOTH": "30", "SPECULAR_MULT": "0.3",
}


def night_sections(night: dict[str, Any]) -> str:
    """The sections that light lamps, windows, tunnels and signals, or ""."""
    luminaires = [name for name in dict.fromkeys(night.get("luminaires") or []) if name]
    windows = [name for name in dict.fromkeys(night.get("lit_windows") or []) if name]
    tunnel_lamps = [name for name in dict.fromkeys(night.get("tunnel_lamps") or []) if name]
    amber = [name for name in dict.fromkeys(night.get("signal_amber") or []) if name]
    strength = float(night.get("glow_strength") or 0.0)
    glow = [name for name in dict.fromkeys(night.get("glow") or []) if name] if strength > 0 else []
    sections = []
    # A condition is defined once, and only when a section uses it.
    for number, (used, condition) in enumerate(((luminaires or glow, LAMPS_CONDITION), (windows, WINDOWS_CONDITION), (amber, SIGNAL_FLASH_CONDITION)),
                                               start=CONDITION_BASE):
        if used:
            sections.append(_section(f"CONDITION_{number}", CONDITIONS[condition]))
    if luminaires:
        sections.append(_section("MATERIAL_ADJUSTMENT_...", {
            "DESCRIPTION": "street lamp heads glow", "ACTIVE": "1", "MATERIALS": ", ".join(luminaires), "KEY_0": "ksEmissive",
            "VALUE_0": LAMP_GLOW, "VALUE_0_OFF": "0, 0, 0", "CONDITION": LAMPS_CONDITION}))
        sections.append(_section("LIGHT_SERIES_...", {
            "DESCRIPTION": "street lamps light the street", "ACTIVE": "1", "MATERIALS": ", ".join(luminaires),
            **LAMP_LIGHT, "CONDITION": LAMPS_CONDITION}))
    if glow:
        sections.append(_section("MATERIAL_ADJUSTMENT_...", {
            "DESCRIPTION": "the town glows faintly at night", "ACTIVE": "1", "MATERIALS": ", ".join(glow), "KEY_0": "ksEmissive",
            "VALUE_0": f"{NIGHT_GLOW_COLOUR}, {strength:g}", "VALUE_0_OFF": "0, 0, 0", "CONDITION": LAMPS_CONDITION}))
    if windows:
        sections.append(_section("MATERIAL_ADJUSTMENT_...", {
            "DESCRIPTION": "lit windows glow", "ACTIVE": "1", "MATERIALS": ", ".join(windows), "KEY_0": "ksEmissive",
            "VALUE_0": WINDOW_GLOW, "VALUE_0_OFF": "0, 0, 0", "CONDITION": WINDOWS_CONDITION}))
    if tunnel_lamps:
        sections.append(_section("MATERIAL_ADJUSTMENT_...", {
            "DESCRIPTION": "tunnel lamps glow", "ACTIVE": "1", "MATERIALS": ", ".join(tunnel_lamps), "KEY_0": "ksEmissive",
            "VALUE_0": TUNNEL_LAMP_GLOW}))
        sections.append(_section("LIGHT_SERIES_...", {
            "DESCRIPTION": "tunnel lamps light the tube", "ACTIVE": "1", "MATERIALS": ", ".join(tunnel_lamps), **TUNNEL_LAMP_LIGHT,
            **({"RANGE": f"{tunnel_lamp_range(float(night['tunnel_half_width_m'])):g}"} if night.get("tunnel_half_width_m") else {})}))
    if amber:
        sections.append(_section("MATERIAL_ADJUSTMENT_...", {
            "DESCRIPTION": "traffic signals flash amber", "ACTIVE": "1", "MATERIALS": ", ".join(amber), "KEY_0": "ksEmissive",
            "VALUE_0": SIGNAL_AMBER_FLASH, "VALUE_0_OFF": "0, 0, 0", "CONDITION": SIGNAL_FLASH_CONDITION}))
    return "\n".join(sections)


# CSP draws far emissive surfaces as points of light. A lower DistanceMult_v2 starts that farther away; calibrated in
# the game.
WINDOW_DISTANCE_MULT = 0.05
DISTANT_GLOW = {"THRESHOLD": "50", "SHARED_THRESHOLD": "25"}


def distant_emissive_sections(night: dict[str, Any]) -> str:
    """The sections that keep lamps and lit windows visible from far away, or ""."""
    luminaires = [name for name in dict.fromkeys(night.get("luminaires") or []) if name]
    windows = [name for name in dict.fromkeys(night.get("lit_windows") or []) if name]
    sections = []
    for names, extra in ((luminaires, {}), (windows, {"DistanceMult_v2": f"{WINDOW_DISTANCE_MULT:g}"})):
        if names:
            sections.append(_section("Material_DistantEmissive", {"Materials": ", ".join(names), "UseAlpha": "0", "UseEmissiveTexture": "0", **extra}))
    if sections:
        sections.append(_section("DISTANT_GLOW", DISTANT_GLOW))
    return "\n".join(sections)


def _section(name: str, keys: dict[str, str]) -> str:
    return "\n".join([f"[{name}]", *(f"{key} = {value}" for key, value in keys.items())]) + "\n"


def start_name(build_request: dict[str, Any]) -> str | None:
    """The user's name for the main start, or None."""
    pit = (build_request.get("spawn") or {}).get("pit") or {}
    return str(pit.get("name") or "").strip() or None


def build_package_plan(
    build_request: dict[str, Any],
    facts: dict[str, Any],
    geometry_hash: Any,
    spawn_plan: dict[str, Any],
    settings: dict[str, Any],
) -> dict[str, Any]:
    """What the KN5 export and the package writer must agree on. `facts` is the project's section `package`."""
    identity = track_identity(build_request, facts)
    surface_keys = list(SURFACE_KEYS)
    return {
        "schema_version": 1,
        "geometry_hash": geometry_hash,
        "track": identity,
        "kn5_file": f"{identity['track_id']}.kn5",
        "vao_patch_file": f"{identity['track_id']}.vao-patch",
        "track_directory": f"content/tracks/{identity['track_id']}",
        "surface_keys": surface_keys,
        "building_collision": bool(settings["building_collision"]),
        "building_collision_prefix": "1WALL_",
        "kn5_writer": settings["kn5_writer"],
        "pitboxes": int(settings["pitboxes"]),
        "spawn": spawn_plan,
        **({"start_name": name} if (name := start_name(build_request)) else {}),
        "water": {
            "materials": list((facts.get("water") or {}).get("materials") or []),
            "type": str((facts.get("water") or {}).get("type") or "POND"),
        },
        "grass_fx": dict(facts.get("grass_fx") or {}),
        "rain_fx": {key: list(value) for key, value in (facts.get("rain_fx") or {}).items()},
        "tiling_fix": [],
        "credits": credits.from_facts(facts),
    }


def write_package_files(
    track_directory: Path,
    plan: dict[str, Any],
    map_triangles: Sequence[Sequence[Sequence[float]]],
    preview: bytes | None,
    tree_library: TreeLibrary | None = None,
    held: Mapping[str, Any] | None = None,
    maker: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Writes every file of the package but the main KN5, and the manifest with their checksums.

    `map_triangles` are in the game's axes. `preview` is the PNG for `ui/preview.png`; without it the map's outline is
    used. `held` are the loaded sidecars by their `DIRECTORY`, exactly those the plan names. `maker` goes into the
    manifest.
    """
    held = dict(held or {})
    traffic, line = held.get(csp_traffic.DIRECTORY), held.get(ai_line.DIRECTORY)
    named = {csp_traffic.DIRECTORY: bool(plan.get("traffic")), ai_line.DIRECTORY: bool(plan.get("ai_lines")),
             **{distant.DIRECTORY: bool(plan.get(distant.PLAN_KEY)) for distant in sidecars.DISTANT}}
    for directory, wanted in named.items():
        if wanted != (held.get(directory) is not None):
            raise ValueError(f"the plan names the sidecar {directory} exactly where the run's {directory} is given")
    track_directory.mkdir(parents=True, exist_ok=True)
    (track_directory / "data").mkdir(exist_ok=True)
    (track_directory / "ui").mkdir(exist_ok=True)
    if nodes_apart(plan):
        write_spawn_kn5(track_directory / default_spawn_kn5(plan), plan["spawn"])
        (track_directory / "models.ini").write_text(models_ini(track_models(plan, default_spawn_kn5(plan))), encoding="utf-8")
    else:
        (track_directory / "models.ini").write_text(models_ini(track_models(plan)), encoding="utf-8")
    distant_info = write_distant_models(track_directory, plan, held)
    # Baked from the finished KN5, whose names and vertex order it must match.
    vao = None
    for stale in track_directory.glob("*.vao-patch"):
        stale.unlink()
    if plan.get("vao_patch_file") and (track_directory / plan["kn5_file"]).is_file():
        vao = vao_patch.write(track_directory / plan["vao_patch_file"], track_directory / plan["kn5_file"])
    contributions = [distant.contribution(distant_info[distant.DIRECTORY]) for distant in sidecars.DISTANT if distant.DIRECTORY in distant_info]
    (track_directory / "data/surfaces.ini").write_text(surfaces_ini(plan["surface_keys"], plan.get("surface_classes"), traffic=traffic is not None, geotags=plan["track"].get("geotags") or (), timezone=plan["track"].get("timezone") or ""), encoding="utf-8")
    # The folder may hold files of an earlier export, here and below.
    reverb_path = track_directory / tunnel_reverb.PACKAGE_FILE
    if plan.get("reverbs"):
        reverb_path.write_text(tunnel_reverb.audio_sources_ini(plan["reverbs"]), encoding="utf-8")
    elif reverb_path.is_file():
        reverb_path.unlink()
    if traffic is not None:
        (track_directory / csp_traffic.PACKAGE_FILE).write_text(json.dumps(traffic), encoding="utf-8")
    default = ai_line.default_line(line) if line is not None else None
    if default is not None:
        (track_directory / "ai").mkdir(exist_ok=True)
        (track_directory / ai_line.PACKAGE_FILE).write_bytes(ai_line.spline_bytes(default))
    else:
        for stale in track_directory.glob(f"**/{ai_line.PACKAGE_FILE}"):
            stale.unlink()
    parameters = map_parameters([point for triangle in map_triangles for point in triangle])
    (track_directory / "data/map.ini").write_text(map_ini(parameters), encoding="utf-8")
    rows = rasterize_map(map_triangles, parameters)
    map_png = encode_png(int(parameters["width"]), int(parameters["height"]), [bytes(row) for row in rows], channels=4)
    (track_directory / "map.png").write_bytes(map_png)
    outline_width, outline_height, outline_rows = downscale_rgba(rows, int(parameters["width"]), int(parameters["height"]), OUTLINE_SIZE)
    (track_directory / "ui/outline.png").write_bytes(encode_png(outline_width, outline_height, outline_rows, channels=4))
    if preview is not None:
        (track_directory / "ui/preview.png").write_bytes(preview)
    else:
        (track_directory / "ui/preview.png").write_bytes(encode_png(outline_width, outline_height, outline_rows, channels=4))
    water = plan.get("water") or {}
    water_materials = list(water.get("materials") or [])
    distant_water = [pair for contribution in contributions for pair in contribution.water]
    if distant_water:
        water_materials.extend(name for name, _kind in distant_water)
        kind = distant_water[0][1]
        water = {**water, "type": water.get("type") or kind} if water.get("materials") else {"type": kind}
    extension = ext_config_ini(water_materials, str(water.get("type") or "POND"), plan.get("grass_fx") or {},
                               plan.get("rain_fx") or {}, plan.get("night") or {}, plan.get("tree_fx") or {},
                               str(plan.get("kn5_file") or "") or None,
                               [name for contribution in contributions for name in contribution.out_of_reflections],
                               [*(plan.get("tiling_fix") or []), *(name for contribution in contributions for name in contribution.tiling_fix)])
    if extension:
        (track_directory / "extension").mkdir(exist_ok=True)
        (track_directory / "extension/ext_config.ini").write_text(extension, encoding="utf-8")
    if (plan.get("tree_fx") or {}).get("records"):
        if tree_library is None:
            raise ValueError("the plan lists TreeFX trees and no tree library was given")
        write_trees(track_directory, plan["tree_fx"]["records"], tree_library, plan["tree_fx"].get("place"),
                    float(plan["tree_fx"].get("brightness", DEFAULT_BRIGHTNESS)))
    track = plan["track"]
    written = credits.with_extra(plan.get("credits") or {}, [(item.credit_label, item.credit) for item in contributions])
    for name in (credits.CREDITS_FILE, credits.DINOV3_FILE, credits.THIRD_PARTY_FILE):
        (track_directory / name).unlink(missing_ok=True)
    for name, content in credits.files(written, trees=bool((plan.get("tree_fx") or {}).get("records"))).items():
        (track_directory / name).write_bytes(content)
    if default is not None and default.get("name"):
        track = {**track, "description": f"Racing line: {default['name']}. {track['description']}"}
    if start := plan.get("start_name"):
        track = ({**track, "name": f"{track['name']} - {start}"} if nodes_apart(plan)
                 else {**track, "description": f"Start: {start}. {track['description']}"})
    (track_directory / "ui/ui_track.json").write_text(
        json.dumps(ui_track_json(track, plan["pitboxes"], traffic is not None), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_inspection_layouts(track_directory, plan, line)
    records = []
    for path in sorted(candidate for candidate in track_directory.rglob("*") if candidate.is_file() and candidate.name != PACKAGE_MANIFEST):
        records.append({"path": path.relative_to(track_directory).as_posix(), "bytes": path.stat().st_size, "sha256": _sha256(path)})
    manifest = {
        "schema_version": 1,
        "track_id": plan["track"]["track_id"],
        "run_id": plan["track"]["run_id"],
        "geometry_hash": plan["geometry_hash"],
        "map": {key: (round(value, 6) if isinstance(value, float) else value) for key, value in parameters.items()},
        "files": records,
        **distant_info,
        **({"vao_patch": {key: vao[key] for key in ("file", "meshes", "vertices", "mean")}} if vao else {}),
        **({"maker": maker} if maker else {}),
    }
    (track_directory / PACKAGE_MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def write_distant_models(track_directory: Path, plan: dict[str, Any], held: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Writes the KN5 files of the far belt and the horizon and returns what each holds, by `DIRECTORY`."""
    import tempfile

    written = {}
    for distant in sidecars.DISTANT:
        data = held.get(distant.DIRECTORY)
        if data is None or not plan.get(distant.PLAN_KEY):
            continue
        with tempfile.TemporaryDirectory(prefix=f"ntb_{distant.DIRECTORY}_") as work:
            written[distant.DIRECTORY] = distant.write_kn5(track_directory / plan[distant.PLAN_KEY], data, Path(work),
                                                               **distant.package_options(plan))
    return written


def inspection_kn5_file(layout: str) -> str:
    return f"{layout}_spawn.kn5"


def nodes_apart(plan: dict[str, Any]) -> bool:
    """Whether the default layout's spawn nodes are in a small KN5 of their own."""
    return any(entry.get("status") == "planned" for entry in plan.get("inspection_layouts") or [])


def default_spawn_kn5(plan: dict[str, Any]) -> str:
    return f"{plan['track']['track_id']}_default_spawn.kn5"


def write_inspection_layouts(track_directory: Path, plan: dict[str, Any], line: dict[str, Any] | None = None) -> None:
    """One extra layout per inspection point and per further racing route.

    A layout `L` is `models_L.ini`, `L/data/`, `L/map.png` and `ui/L/`. It loads the track's KN5 and a small one with
    its own spawn and timing nodes.
    """
    for entry in plan.get("inspection_layouts") or []:
        if entry.get("status") != "planned":
            continue
        layout = entry["layout"]
        inside(track_directory, layout)
        small = inspection_kn5_file(layout)
        write_spawn_kn5(track_directory / small, entry["spawn"])
        (track_directory / f"models_{layout}.ini").write_text(models_ini(track_models(plan, small)), encoding="utf-8")
        (track_directory / layout / "data").mkdir(parents=True, exist_ok=True)
        for name in ("surfaces.ini", "map.ini", *(("traffic.json",) if plan.get("traffic") else ())):
            (track_directory / layout / "data" / name).write_bytes((track_directory / "data" / name).read_bytes())
        reverb = track_directory / tunnel_reverb.PACKAGE_FILE
        if reverb.is_file():
            (track_directory / layout / tunnel_reverb.PACKAGE_FILE).write_bytes(reverb.read_bytes())
        elif (track_directory / layout / tunnel_reverb.PACKAGE_FILE).is_file():
            (track_directory / layout / tunnel_reverb.PACKAGE_FILE).unlink()
        (track_directory / layout / "map.png").write_bytes((track_directory / "map.png").read_bytes())
        if line is not None:
            own = next((route for route in line["routes"] if route["label"] == entry.get("route")), None) or ai_line.default_line(line)
            if own is not None:
                (track_directory / layout / "ai").mkdir(exist_ok=True)
                (track_directory / layout / ai_line.PACKAGE_FILE).write_bytes(ai_line.spline_bytes(own))
        (track_directory / "ui" / layout).mkdir(parents=True, exist_ok=True)
        for name in ("outline.png", "preview.png"):
            (track_directory / "ui" / layout / name).write_bytes((track_directory / "ui" / name).read_bytes())
        identity = {**plan["track"], "name": entry["name"],
                    "description": f"{plan['track']['name']}: " + (f"racing route {entry['route']}, from its start pin." if entry.get("route")
                                                                   else "the car starts at this place to check it.")}
        (track_directory / "ui" / layout / "ui_track.json").write_text(
            json.dumps(ui_track_json(identity, plan["pitboxes"], bool(plan.get("traffic"))), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


class _Cursor:
    def __init__(self, data: bytes):
        self.data = data
        self.offset = 0

    def take(self, count: int) -> bytes:
        if self.offset + count > len(self.data):
            raise ValueError("KN5 file ends inside a record")
        chunk = self.data[self.offset:self.offset + count]
        self.offset += count
        return chunk

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def i32(self) -> int:
        return struct.unpack("<i", self.take(4))[0]

    def f32(self) -> float:
        return struct.unpack("<f", self.take(4))[0]

    def byte(self) -> int:
        return self.take(1)[0]

    def flag(self) -> bool:
        return self.take(1)[0] != 0

    def text(self) -> str:
        return self.take(self.u32()).decode("utf-8")


def read_kn5_structure(path: Path) -> dict[str, Any]:
    """Header, textures, materials and node tree of a KN5."""
    cursor = _Cursor(Path(path).read_bytes())
    if cursor.take(6) != b"sc6969":
        raise ValueError("Not a KN5 file")
    version = cursor.i32()
    if version not in {5, 6}:
        raise ValueError(f"Unsupported KN5 version {version}")
    if version >= 6:
        cursor.i32()
    textures = []
    for _ in range(cursor.i32()):
        texture_type = cursor.i32()
        name = cursor.text()
        size = cursor.u32()
        data = cursor.take(size)
        header = dds_header(data) or {}
        textures.append({
            "name": name, "type": texture_type, "bytes": size, "format": _image_format(data),
            "mipmaps": int(header.get("mipmaps", 0)),
        })
    materials = []
    for _ in range(cursor.i32()):
        name = cursor.text()
        shader = cursor.text()
        blend_mode = cursor.byte()
        alpha_tested = cursor.flag()
        depth_mode = cursor.i32()
        properties = []
        for _ in range(cursor.u32()):
            property_name = cursor.text()
            value_a = cursor.f32()
            cursor.take(8 + 12 + 16)
            properties.append({"name": property_name, "value": value_a})
        mappings = []
        for _ in range(cursor.u32()):
            sampler = cursor.text()
            slot = cursor.u32()
            texture_name = cursor.text()
            mappings.append({"sampler": sampler, "slot": slot, "texture": texture_name})
        materials.append({
            "name": name, "shader": shader, "alpha_blend_mode": blend_mode, "alpha_tested": alpha_tested,
            "depth_mode": depth_mode, "properties": properties, "textures": mappings,
        })
    nodes: list[dict[str, Any]] = []

    def read_node(depth: int) -> None:
        node_type = cursor.u32()
        name = cursor.text()
        child_count = cursor.u32()
        active = cursor.flag()
        if node_type == 1:
            transform = [cursor.f32() for _ in range(16)]
            nodes.append({"type": "transform", "name": name, "depth": depth, "active": active, "transform": transform})
            for _ in range(child_count):
                read_node(depth + 1)
            return
        if node_type != 2:
            raise ValueError(f"Unsupported KN5 node type {node_type} at {name}")
        cast_shadows = cursor.flag()
        visible = cursor.flag()
        transparent = cursor.flag()
        vertex_count = cursor.u32()
        vertex_bytes = cursor.take(vertex_count * 44)
        positions = [struct.unpack_from("<3f", vertex_bytes, index * 44) for index in range(min(vertex_count, 4096))]
        index_count = cursor.u32()
        indices = cursor.take(index_count * 2)
        material_id = cursor.u32()
        layer = cursor.u32()
        lod_in, lod_out = cursor.f32(), cursor.f32()
        center = [cursor.f32() for _ in range(3)]
        radius = cursor.f32()
        renderable = cursor.flag()
        max_index = max(memoryview(indices).cast("H")) if index_count else -1
        nodes.append({
            "type": "mesh", "name": name, "depth": depth, "active": active, "cast_shadows": cast_shadows, "visible": visible,
            "transparent": transparent, "vertices": vertex_count, "triangles": index_count // 3, "max_index": max_index,
            "material_id": material_id, "layer": layer, "lod_in": lod_in, "lod_out": lod_out, "bounding_center": center,
            "bounding_radius": radius, "renderable": renderable,
            "finite_sample": all(math.isfinite(value) for position in positions for value in position),
        })
        for _ in range(child_count):
            read_node(depth + 1)

    read_node(0)
    if cursor.offset != len(cursor.data):
        raise ValueError(f"KN5 has {len(cursor.data) - cursor.offset} trailing bytes")
    return {"version": version, "textures": textures, "materials": materials, "nodes": nodes}


def _image_format(data: bytes) -> str:
    if data[:4] == b"DDS ":
        return "dds"
    if data[:4] == b"\x89PNG":
        return "png"
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    return "unknown"


def _translation(transform: Sequence[float]) -> list[float]:
    return [transform[12], transform[13], transform[14]]


def _forward_axis(transform: Sequence[float]) -> list[float]:
    return [transform[8], transform[9], transform[10]]


def _spawn_node_errors(transforms: dict[str, Any], spawn: dict[str, Any], label: str) -> list[str]:
    """Spawn and timing nodes that are missing, misplaced or face the wrong way."""
    errors = []
    for node_name, key in zip(SPAWN_NODES, SPAWN_KEYS):
        node = transforms.get(node_name)
        if node is None:
            errors.append(f"{label}missing spawn node {node_name}")
            continue
        if max(abs(a - b) for a, b in zip(_translation(node["transform"]), spawn[key]["location_ac"])) > 0.02:
            errors.append(f"{label}{node_name}: KN5 position {_translation(node['transform'])} differs from the planned AC position "
                          f"{spawn[key]['location_ac']} (X/Z/-Y conversion)")
        if sum(a * b for a, b in zip(_forward_axis(node["transform"]), spawn[key]["heading_ac"])) < 0.99:
            errors.append(f"{label}{node_name}: KN5 forward axis {_forward_axis(node['transform'])} does not face the planned heading "
                          f"{spawn[key]['heading_ac']}")
    for index in range(len(spawn["timing"])):
        for side in ("L", "R"):
            if f"AC_TIME_{index}_{side}" not in transforms:
                errors.append(f"{label}missing timing node AC_TIME_{index}_{side}")
    return errors


def _verify_inspection_layouts(track_directory: Path, plan: dict[str, Any], big_nodes: set[str] | None = None) -> list[str]:
    errors: list[str] = []
    if not nodes_apart(plan):
        return errors
    default_small = track_directory / default_spawn_kn5(plan)
    default_names: set[str] = set()
    if not default_small.is_file():
        errors.append(f"missing package file {default_small.name}")
    else:
        try:
            default_nodes = {node["name"]: node for node in read_kn5_structure(default_small)["nodes"] if node["type"] == "transform"}
            default_names = set(default_nodes)
            errors.extend(_spawn_node_errors(default_nodes, plan["spawn"], "default layout: "))
        except ValueError as error:
            errors.append(f"default layout: independent KN5 parse failed: {error}")
    models = track_directory / "models.ini"
    if models.is_file() and re.findall(r"^FILE=(.+)$", models.read_text(encoding="utf-8"), flags=re.MULTILINE) != track_models(plan, default_small.name):
        errors.append("models.ini does not declare the default layout's spawn KN5 and the track's KN5")
    # Spawn nodes in the big KN5 would be loaded twice.
    taken = {name for name in (big_nodes or set()) if name.startswith("AC_")}
    if taken:
        errors.append("the big KN5 holds spawn or timing nodes: " + ", ".join(sorted(taken)))
    for entry in plan.get("inspection_layouts") or []:
        if entry.get("status") != "planned":
            continue
        layout = entry["layout"]
        small = track_directory / inspection_kn5_file(layout)
        for relative in (f"models_{layout}.ini", f"{layout}/data/surfaces.ini", f"{layout}/data/map.ini", f"{layout}/map.png",
                         f"ui/{layout}/ui_track.json", f"ui/{layout}/preview.png", f"ui/{layout}/outline.png", small.name):
            if not (track_directory / relative).is_file():
                errors.append(f"layout {layout}: missing package file {relative}")
        models = track_directory / f"models_{layout}.ini"
        if models.is_file():
            declared = re.findall(r"^FILE=(.+)$", models.read_text(encoding="utf-8"), flags=re.MULTILINE)
            if declared != track_models(plan, small.name):
                errors.append(f"layout {layout}: models_{layout}.ini declares {declared}")
        if not small.is_file():
            continue
        try:
            transforms = {node["name"]: node for node in read_kn5_structure(small)["nodes"] if node["type"] == "transform"}
        except ValueError as error:
            errors.append(f"layout {layout}: independent KN5 parse failed: {error}")
            continue
        errors.extend(_spawn_node_errors(transforms, entry["spawn"], f"layout {layout}: "))
    return errors


def _traffic_errors(track_directory: Path, plan: dict[str, Any], surfaces_text: str) -> list[str]:
    path = track_directory / csp_traffic.PACKAGE_FILE
    wanted = bool(plan.get("traffic"))
    try:
        tags = json.loads((track_directory / "ui/ui_track.json").read_text(encoding="utf-8")).get("tags") or []
    except (OSError, json.JSONDecodeError):
        tags = []
    present = {"data/traffic.json": path.is_file(), "WAV_PITCH=extended-0": f"WAV_PITCH={csp_traffic.SURFACE_PITCH}" in surfaces_text,
               f"[{csp_traffic.SCRIPTING_SECTION}]": f"[{csp_traffic.SCRIPTING_SECTION}]" in surfaces_text, f"tag {csp_traffic.TAG}": csp_traffic.TAG in tags}
    if not wanted:
        return [f"the plan carries no traffic and the package holds {name}" for name, found in present.items() if found]
    errors = [f"the plan carries traffic and the package lacks {name}" for name, found in present.items() if not found]
    errors += [f"surfaces.ini lacks {key}=1 of the traffic tool" for key in csp_traffic.SCRIPTING_KEYS if f"{key}=1" not in surfaces_text]
    if path.is_file():
        try:
            errors.extend(csp_traffic.document_errors(json.loads(path.read_text(encoding="utf-8"))))
        except json.JSONDecodeError:
            errors.append("data/traffic.json is not valid JSON")
    return errors


def _layout_line_errors(track_directory: Path, plan: dict[str, Any]) -> list[str]:
    errors = _line_errors(track_directory, plan.get("ai_line"), "ai/fast_lane.ai")
    for entry in plan.get("inspection_layouts") or []:
        if entry.get("status") == "planned":
            expected = (plan.get("ai_lines") or {}).get(entry.get("route")) or plan.get("ai_line")
            errors += _line_errors(track_directory, expected, f"{entry['layout']}/ai/fast_lane.ai")
    return errors


def _line_errors(track_directory: Path, expected: dict[str, Any] | None, name: str) -> list[str]:
    """Reads an AI line back; shares no code with the writer."""
    path = track_directory / name
    if not expected:
        return [f"the plan carries no racing line and the package holds {name}"] if path.is_file() else []
    if not path.is_file():
        return [f"the plan carries a racing line and the package lacks {name}"]
    data = path.read_bytes()
    try:
        version, count, _, _ = struct.unpack_from("<4i", data, 0)
        if version != 7 or count != expected["points"]:
            return [f"{name}: version {version} with {count} points, expected 7 with {expected['points']}"]
        before = 0.0
        for index in range(count):
            *_, distance, number = struct.unpack_from("<4fi", data, 16 + 20 * index)
            if number != index or distance < before:
                return [f"{name}: point {index} is out of order"]
            before = distance
        offset = 16 + 20 * count
        if struct.unpack_from("<i", data, offset)[0] != count:
            return [f"{name}: the extra records do not match the points"]
        offset += 4 + 72 * count
        has_grid, *_, columns = struct.unpack_from("<i3f3fifi", data, offset)
        offset += struct.calcsize("<i3f3fifi")
        for _ in range(columns if has_grid else 0):
            rows = struct.unpack_from("<i", data, offset)[0]
            offset += 4
            for _ in range(rows):
                held = struct.unpack_from("<i", data, offset)[0]
                indices = struct.unpack_from(f"<{held}i", data, offset + 4)
                if any(not 0 <= item < count for item in indices):
                    return [f"{name}: the grid names a point that does not exist"]
                offset += 4 + 4 * held
    except struct.error:
        return [f"{name} ends inside a record"]
    return [] if offset == len(data) else [f"{name} holds bytes after the grid"]


def _reverb_errors(track_directory: Path, plan: dict[str, Any], nodes: set[str]) -> list[str]:
    path = track_directory / tunnel_reverb.PACKAGE_FILE
    anchors = plan.get("reverbs") or []
    if not anchors:
        return [f"{tunnel_reverb.PACKAGE_FILE} is written although the track has no tunnel reverb"] if path.is_file() else []
    if not path.is_file():
        return [f"missing package file {tunnel_reverb.PACKAGE_FILE} for {len(anchors)} tunnel reverb(s)"]
    named = re.findall(r"^NODE=(\S+)$", path.read_text(encoding="utf-8"), flags=re.MULTILINE)
    errors = [] if len(named) == len(anchors) else [f"{tunnel_reverb.PACKAGE_FILE} names {len(named)} reverbs for {len(anchors)} anchors"]
    missing = sorted(set(named) - nodes)
    if missing:
        errors.append(f"{tunnel_reverb.PACKAGE_FILE} names nodes the KN5 lacks: " + ", ".join(missing[:5]))
    return errors


def verify_package(track_directory: Path, plan: dict[str, Any]) -> dict[str, Any]:
    """Checks the package folder against the plan. Passing does not prove that the game accepts the track."""
    errors: list[str] = []
    warnings: list[str] = []
    track_directory = Path(track_directory)
    required = ["models.ini", "data/surfaces.ini", "data/map.ini", "map.png", "ui/ui_track.json", "ui/preview.png", "ui/outline.png", plan["kn5_file"], PACKAGE_MANIFEST]
    for relative in required:
        if not (track_directory / relative).is_file():
            errors.append(f"missing package file {relative}")
    if plan.get("vao_patch_file") and (track_directory / plan["kn5_file"]).is_file() and not (track_directory / plan["vao_patch_file"]).is_file():
        errors.append(f"missing package file {plan['vao_patch_file']}")
    manifest = None
    if (track_directory / PACKAGE_MANIFEST).is_file():
        manifest = json.loads((track_directory / PACKAGE_MANIFEST).read_text(encoding="utf-8"))
        for record in manifest.get("files", []):
            path = track_directory / record["path"]
            if not path.is_file() or path.stat().st_size != record["bytes"] or _sha256(path) != record["sha256"]:
                errors.append(f"checksum mismatch for {record['path']}")
        listed = {record["path"] for record in manifest.get("files", [])}
        if plan["kn5_file"] not in listed:
            errors.append("KN5 is not listed in the package manifest")
    for key, label in ((distant.PLAN_KEY, distant.LABEL) for distant in sidecars.DISTANT):
        if not plan.get(key):
            continue
        far_path = track_directory / plan[key]
        if not far_path.is_file():
            errors.append(f"missing package file {plan[key]}")
        else:
            try:
                read_kn5_structure(far_path)
            except ValueError as error:
                errors.append(f"{label}: independent KN5 parse failed: {error}")
    models_text = (track_directory / "models.ini").read_text(encoding="utf-8") if (track_directory / "models.ini").is_file() else ""
    if f"FILE={plan['kn5_file']}" not in models_text:
        errors.append("models.ini does not declare the exported KN5")
    surfaces_text = (track_directory / "data/surfaces.ini").read_text(encoding="utf-8") if (track_directory / "data/surfaces.ini").is_file() else ""
    declared_keys = set(re.findall(r"^KEY=([A-Z]+)$", surfaces_text, flags=re.MULTILINE))
    ui_path = track_directory / "ui/ui_track.json"
    if ui_path.is_file():
        try:
            ui_track = json.loads(ui_path.read_text(encoding="utf-8"))
            if not ui_track.get("name"):
                errors.append("ui_track.json has no track name")
        except json.JSONDecodeError:
            errors.append("ui_track.json is not valid JSON")
    errors.extend(_traffic_errors(track_directory, plan, surfaces_text))
    errors.extend(_layout_line_errors(track_directory, plan))
    kn5_summary: dict[str, Any] = {}
    big_nodes: set[str] = set()
    structure: dict[str, Any] | None = None
    kn5_path = track_directory / plan["kn5_file"]
    if kn5_path.is_file():
        try:
            structure = read_kn5_structure(kn5_path)
        except ValueError as error:
            errors.append(f"independent KN5 parse failed: {error}")
            structure = None
        if structure:
            meshes = [node for node in structure["nodes"] if node["type"] == "mesh"]
            texture_names = {texture["name"] for texture in structure["textures"]}
            used_keys: dict[str, int] = {}
            for node in meshes:
                match = PHYSICS_NAME.match(node["name"])
                if match:
                    used_keys[match.group(2)] = used_keys.get(match.group(2), 0) + 1
                if node["vertices"] > VERTEX_LIMIT:
                    errors.append(f"{node['name']}: {node['vertices']} vertices exceed the 16-bit index limit")
                if node["max_index"] >= node["vertices"]:
                    errors.append(f"{node['name']}: index outside the vertex array")
                if not node["finite_sample"]:
                    errors.append(f"{node['name']}: non-finite vertex positions")
                if node["material_id"] >= len(structure["materials"]):
                    errors.append(f"{node['name']}: material reference outside the material table")
            undeclared = sorted(key for key in used_keys if key not in declared_keys | BUILT_IN_SURFACE_KEYS)
            if undeclared:
                errors.append("physics prefixes without a surfaces.ini entry: " + ", ".join(undeclared))
            redeclared = sorted(declared_keys & BUILT_IN_SURFACE_KEYS)
            if redeclared:
                errors.append("surfaces.ini declares a key the game builds in, which stops its meshes colliding: "
                              + ", ".join(redeclared))
            if "ROAD" not in used_keys:
                errors.append("no ROAD physics mesh in the KN5")
            if plan["building_collision"] and "WALL" not in used_keys:
                warnings.append("building collision is enabled but no WALL mesh reached the KN5")
            if not structure["textures"]:
                errors.append("KN5 embeds no textures")
            # Without mipmaps a texture shimmers in the distance.
            without_chain = sorted(
                texture["name"] for texture in structure["textures"]
                if texture["bytes"] > MIPMAP_WARNING_BYTES and texture.get("mipmaps", 0) <= 1
            )
            if without_chain:
                warnings.append("textures without a mipmap chain: " + ", ".join(without_chain))
            for material in structure["materials"]:
                for mapping in material["textures"]:
                    if mapping["texture"] not in texture_names:
                        errors.append(f"material {material['name']} references missing texture {mapping['texture']}")
                if not any(mapping["sampler"] == "txDiffuse" for mapping in material["textures"]):
                    errors.append(f"material {material['name']} has no txDiffuse texture")
            transforms = {node["name"]: node for node in structure["nodes"] if node["type"] == "transform"}
            big_nodes = set(transforms)
            if not nodes_apart(plan):
                errors.extend(_spawn_node_errors(transforms, plan["spawn"], ""))
            errors.extend(_reverb_errors(track_directory, plan, set(transforms)))
            kn5_summary = {
                "version": structure["version"],
                "bytes": kn5_path.stat().st_size,
                "textures": [{"name": texture["name"], "format": texture["format"], "bytes": texture["bytes"]} for texture in structure["textures"]],
                "materials": [{"name": material["name"], "shader": material["shader"], "textures": [mapping["sampler"] + "=" + mapping["texture"] for mapping in material["textures"]]} for material in structure["materials"]],
                "mesh_nodes": len(meshes),
                "triangles": sum(node["triangles"] for node in meshes),
                "largest_mesh_vertices": max((node["vertices"] for node in meshes), default=0),
                "physics_meshes_by_key": used_keys,
                "renderable_meshes": sum(1 for node in meshes if node["renderable"]),
                "transform_nodes": sorted(name for name in transforms if name.startswith("AC_")),
            }
    errors.extend(_verify_inspection_layouts(track_directory, plan, big_nodes))
    ext_path = track_directory / "extension/ext_config.ini"
    if ext_path.is_file() and "[TREES]" in ext_path.read_text(encoding="utf-8"):
        errors.extend(check_tree_fx(track_directory, ext_path.read_text(encoding="utf-8")))
        # The check for trees that CSP would draw twice.
        nodes = (structure or {}).get("nodes") or []
        table = (structure or {}).get("materials") or []
        cards = sorted(baked_card_meshes(
            [{"kn5_node": node["name"], "materials": [table[node["material_id"]]["name"]]}
             for node in nodes if node["type"] == "mesh" and node["material_id"] < len(table)]))
        if cards:
            config = ext_path.read_text(encoding="utf-8")
            if "[MODEL_REPLACEMENT_...]" not in config:
                errors.append("the KN5 holds the baked tree cards beside a TreeFX list and the config does not hide them "
                              "from CSP, so every tree would be drawn twice: " + ", ".join(cards))
            else:
                unhidden = [name for name in cards if name not in config]
                if unhidden:
                    errors.append("the config hides the tree cards but not these, which CSP would draw twice: "
                                  + ", ".join(unhidden))
    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "declared_surface_keys": sorted(declared_keys),
        "files": [record["path"] for record in (manifest or {}).get("files", [])],
        "kn5": kn5_summary,
    }


