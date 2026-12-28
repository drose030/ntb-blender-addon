"""The far belt: tree cards and a coarse ground beyond the detailed area, as a KN5 of its own (`<track>_far.kn5`).

The NTB build leaves its data in `far_belt/far_belt.npz`. Nothing in it collides.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import kn5 as kn5_format
from .data_root import data_root
from . import distant_ground, ground_look, kn5_materials, textures
from .folder_files import read_arrays
from .package_materials import DEFAULT_WATER_SHADER
from .texture_library import LIBRARY

DIRECTORY = "far_belt"
SIDECAR = "far_belt.npz"
# On unless the request turns it off.
PROFILE_KEY = "far_belt"
PLAN_KEY = "far_kn5_file"
KN5_SUFFIX = "_far.kn5"
LABEL = "far belt"
CHUNK_M = 750.0
TREES_MATERIAL = "ntb_far_trees"
# Factor on ksAmbient and ksDiffuse beside TreeFX trees, which are brighter than the flat ones. Calibrated in the game.
CARD_BRIGHTNESS = 1.1
GROUND_MATERIALS = {0: "ntb_far_ground_open", 1: "ntb_far_ground_forest", 2: "ntb_far_ground_water"}
# CSP finds water by its material name, so it needs no texture.
WATER_COLOUR = (44, 66, 80)
# FLAT_COLOURS are used where the ground texture is `flat`.
GROUND_TEXTURES = ("multilayer", "flat")
FLAT_COLOURS = {0: (92, 112, 62), 1: (52, 70, 42)}
# Metres after which the base image and the mask repeat. The detail textures repeat per metre of the world instead.
GROUND_SPAN_M = 512.0
GROUND_LIBRARY = LIBRARY
GROUND_DETAILS = ground_look.KINDS
GROUND_DETAIL_NORMAL = ground_look.DETAIL_NORMAL
# GROUND_SPANS: metres one tile of each texture covers.
GROUND_DETAIL_PX = 256
GROUND_SPANS = {"ground_grass": 4.2, "ground_grass_dry": 4.2, "ground_wild_grass": 4.2, "ground_bare": 1.3}
GROUND_BASE_PX = 256
GROUND_MASK_PX = 128
GROUND_SEED = 1186
FAR_PREFIX = "ntb_far_"
# The noise cells must divide GROUND_SPAN_M, or the images show a seam.
GREENER, BROWNER = ground_look.GREENER, ground_look.BROWNER
TINT_CELL_M, SHADE_CELL_M = ground_look.TINT_CELL_M, ground_look.SHADE_CELL_M
DRY_CELL_M, DRY_FROM, DRY_MAX = ground_look.DRY_CELL_M, ground_look.DRY_FROM, ground_look.DRY_MAX
WILD_CELL_M, WILD_FROM, WILD_MAX = ground_look.WILD_CELL_M, ground_look.WILD_FROM, ground_look.WILD_MAX
MAGIC_MULT = ground_look.MAGIC_MULT
FOREST_MASK = (0.0, 0.0, 1.0, 0.0)
# The atlas has two columns and four rows of cells; a cell's index is kind * VARIANTS + variant.
ATLAS_PX = 2048
CELL_W_PX, CELL_H_PX = 1024, 512
KINDS = ("coniferous", "deciduous", "mixed")
VARIANTS = 2
CARD_ASPECT = CELL_W_PX / CELL_H_PX
ATLAS_SEED = 1021
VEGETATION_DIRECTORY = data_root(__file__) / "assets" / "vegetation"
ATLAS_FILE = VEGETATION_DIRECTORY / "far_trees.png"


def cell_uv(index: int) -> tuple[float, float, float, float]:
    """The cell's (u0, v0, u1, v1), half a pixel in, v up."""
    column, row = index % 2, index // 2
    u0, u1 = column * CELL_W_PX / ATLAS_PX, (column + 1) * CELL_W_PX / ATLAS_PX
    v1 = 1.0 - row * CELL_H_PX / ATLAS_PX
    v0 = v1 - CELL_H_PX / ATLAS_PX
    pad = 1.0 / ATLAS_PX
    return u0 + pad, v0 + pad, u1 - pad, v1 - pad


def card_arrays(cards: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The cards' quads: positions (4n, 3), triangles (2n, 3) and UVs per corner (2n, 3, 2).

    `cards` holds arrays of n: x, y, z (the foot), angle (the direction the front faces, radians), width, height, cell.
    """
    x, y, z = (np.asarray(cards[key], dtype=np.float64) for key in ("x", "y", "z"))
    angle, width, height = (np.asarray(cards[key], dtype=np.float64) for key in ("angle", "width", "height"))
    cell = np.asarray(cards["cell"], dtype=np.int64)
    count = len(x)
    tx, ty = -np.sin(angle) * width / 2, np.cos(angle) * width / 2
    positions = np.empty((count, 4, 3))
    positions[:, 0] = np.stack([x - tx, y - ty, z], axis=1)
    positions[:, 1] = np.stack([x + tx, y + ty, z], axis=1)
    positions[:, 2] = np.stack([x + tx, y + ty, z + height], axis=1)
    positions[:, 3] = np.stack([x - tx, y - ty, z + height], axis=1)
    base = np.arange(count)[:, None] * 4
    triangles = np.stack([base + [0, 1, 2], base + [0, 2, 3]], axis=1).reshape(-1, 3)
    uv = np.array([cell_uv(int(index)) for index in range(len(KINDS) * VARIANTS)])
    u0, v0, u1, v1 = (uv[cell, k] for k in range(4))
    corners = np.stack([np.stack([u0, v0], 1), np.stack([u1, v0], 1), np.stack([u1, v1], 1), np.stack([u0, v1], 1)], axis=1)
    uvs = np.stack([corners[:, [0, 1, 2]], corners[:, [0, 2, 3]]], axis=1).reshape(-1, 3, 2)
    return positions.reshape(-1, 3), triangles, uvs


def _tile_groups(points: np.ndarray, chunk_m: float) -> dict[tuple[int, int], np.ndarray]:
    keys = np.floor(points[:, :2] / chunk_m).astype(np.int64)
    groups: dict[tuple[int, int], list[int]] = {}
    for row, (i, j) in enumerate(keys.tolist()):
        groups.setdefault((i, j), []).append(row)
    return {key: np.array(rows) for key, rows in sorted(groups.items())}


def card_objects(cards: dict[str, np.ndarray], lod_out_m: float, chunk_m: float = CHUNK_M) -> list[kn5_format.MeshObject]:
    """One object per square of `chunk_m`, fading out at `lod_out_m` metres."""
    objects = []
    centres = np.stack([np.asarray(cards["x"]), np.asarray(cards["y"])], axis=1)
    for (i, j), rows in _tile_groups(centres, chunk_m).items():
        part = {key: np.asarray(value)[rows] for key, value in cards.items()}
        positions, triangles, uvs = card_arrays(part)
        normals = np.zeros((len(triangles), 3, 3))
        normals[..., 2] = 1.0  # lit from above, as ksTree expects
        objects.append(kn5_format.MeshObject(
            name=f"FAR_trees_{i}_{j}", positions=positions, triangles=triangles, normals=normals, uvs=uvs,
            materials=np.zeros(len(triangles), dtype=np.int64), material_names=[TREES_MATERIAL],
            flags=kn5_format.Flags(cast_shadows=False, lod_out=float(lod_out_m))))
    return objects


def ground_objects(ground: dict[str, np.ndarray], chunk_m: float = CHUNK_M) -> list[kn5_format.MeshObject]:
    """The ground as one object per square, a material per kind of land."""
    names = [GROUND_MATERIALS[kind] for kind in sorted(GROUND_MATERIALS)]
    return distant_ground.chunked_ground("FAR_ground", ground["vertices"], ground["triangles"], ground["kind"], names,
                                         lambda position, _part: position[:, :2] / GROUND_SPAN_M, chunk_m, drop=ground.get("drop"))


def periodic_noise(pixels: int, cells: int, seed: int, octaves: int = 3) -> np.ndarray:
    """Smooth noise of about -1..1 that repeats at the image's edges; `cells` lattice cells across."""
    rng = np.random.default_rng(seed)
    out = np.zeros((pixels, pixels))
    weight = 0.0
    for octave in range(octaves):
        count = cells * 2 ** octave
        lattice = rng.uniform(-1.0, 1.0, (count, count))
        position = (np.arange(pixels) + 0.5) * count / pixels
        index = np.floor(position).astype(np.int64)
        t = position - index
        t = t * t * (3 - 2 * t)
        i0, i1 = index % count, (index + 1) % count
        rows = lattice[i0] * (1 - t)[:, None] + lattice[i1] * t[:, None]
        layer = rows[:, i0] * (1 - t)[None, :] + rows[:, i1] * t[None, :]
        out += layer / 2 ** octave
        weight += 1 / 2 ** octave
    return out / weight


def _cells(cell_m: float) -> int:
    return max(1, int(round(GROUND_SPAN_M / cell_m)))


def far_ground_images(seed: int = GROUND_SEED) -> tuple[np.ndarray, np.ndarray]:
    """The base (RGB) and the open land's mask (RGBA) as bytes, row 0 north."""
    tint = np.clip(periodic_noise(GROUND_BASE_PX, _cells(TINT_CELL_M), seed + 2) * 1.6, -1, 1)[..., None]
    colour = np.where(tint > 0, 1 + (np.array(BROWNER) - 1) * tint, 1 + (np.array(GREENER) - 1) * -tint)
    shade = 1 + 0.06 * periodic_noise(GROUND_BASE_PX, _cells(SHADE_CELL_M), seed + 3)
    base = 0.5 * colour * shade[..., None]
    dry = np.clip((periodic_noise(GROUND_MASK_PX, _cells(DRY_CELL_M), seed) - DRY_FROM) * 3.0, 0, 1) * DRY_MAX
    wild = np.clip((periodic_noise(GROUND_MASK_PX, _cells(WILD_CELL_M), seed + 1) - WILD_FROM) * 3.0, 0, 1) * WILD_MAX
    mask = np.stack([(1 - dry) * (1 - wild), dry, (1 - dry) * wild, np.zeros_like(dry)], -1)
    as_bytes = lambda array: (np.clip(array, 0, 1) * 255 + 0.5).astype(np.uint8)
    return as_bytes(base), as_bytes(mask)


def ground_detail_files() -> dict[str, Path]:
    """The detail textures and the detail normal map by library name."""
    return {name: VEGETATION_DIRECTORY / f"far_{name}.png" for name in (*GROUND_DETAILS, f"{GROUND_DETAIL_NORMAL}_normal")}


def ground_properties(spans: dict[str, float] = GROUND_SPANS) -> dict[str, float]:
    """The shader values of the multilayer ground."""
    return {**{"mult" + "RGBA"[index]: 1.0 / spans[name] for index, name in enumerate(GROUND_DETAILS)},
            "magicMult": MAGIC_MULT, "detailNMMult": 1.0 / spans[GROUND_DETAIL_NORMAL], "ksSpecular": 0.0, "fresnelMaxLevel": 0.0}


def _ground_textures(work_directory: Path, converter: str | None) -> tuple[dict[str, str], dict[str, str]]:
    """(sampler -> file) for the open land and for the forest floor."""
    from .render_coverage import encode_png

    base, mask = far_ground_images()
    base_png = work_directory / "ntb_far_ground_base.png"
    base_png.write_bytes(encode_png(GROUND_BASE_PX, GROUND_BASE_PX, [row.tobytes() for row in base], channels=3))
    open_mask = work_directory / "ntb_far_ground_open_mask.dds"
    open_mask.write_bytes(textures.raw_dds(mask.tobytes(), GROUND_MASK_PX, GROUND_MASK_PX, GROUND_MASK_PX, GROUND_MASK_PX))
    forest_mask = work_directory / "ntb_far_ground_forest_mask.dds"
    forest = np.tile((np.array(FOREST_MASK) * 255 + 0.5).astype(np.uint8), (4, 4, 1))
    forest_mask.write_bytes(textures.raw_dds(forest.tobytes(), 4, 4, 4, 4))

    def embedded(source: Path, maximum: int) -> str:
        # The main KN5 holds a larger texture of the same name.
        if not source.name.startswith(FAR_PREFIX):
            copy = work_directory / f"{FAR_PREFIX}{source.name.removeprefix('far_')}"
            copy.write_bytes(source.read_bytes())
            source = copy
        if converter:
            record = textures.condition_texture(source, work_directory / "conditioned", tool=converter, maximum_size=maximum)
            if record.get("action") == "converted":
                return record["path"]
        return str(source)

    files = ground_detail_files()
    details = {f"txDetail{'RGBA'[index]}": embedded(files[name], GROUND_DETAIL_PX) for index, name in enumerate(GROUND_DETAILS)}
    shared = {"txDiffuse": embedded(base_png, GROUND_BASE_PX), **details,
              "txDetailNM": embedded(files[f"{GROUND_DETAIL_NORMAL}_normal"], GROUND_DETAIL_PX)}
    return {**shared, "txMask": str(open_mask)}, {**shared, "txMask": str(forest_mask)}


def requested(request: dict[str, Any]) -> bool:
    """Whether a build request asks for the belt."""
    # An empty table means the default settings, not "off".
    return ((request or {}).get("profile") or {}).get(PROFILE_KEY, True) is not False


def load(run_directory: Path) -> dict[str, Any] | None:
    """The far belt's data of a run, or None."""
    path = Path(run_directory) / DIRECTORY / SIDECAR
    if not path.is_file():
        return None
    data = read_arrays(path)
    data["meta"] = json.loads(bytes(data.pop("meta")).decode("utf-8"))
    return data


def write_kn5(path: Path, data: dict[str, Any], work_directory: Path, beside_treefx: bool = False) -> dict[str, Any]:
    """Writes the far KN5 and returns what it holds. `beside_treefx`: the package has TreeFX trees, so the cards are
    brightened to match."""
    work_directory = Path(work_directory)
    work_directory.mkdir(parents=True, exist_ok=True)
    meta = data["meta"]
    atlas = work_directory / "far_trees.png"
    atlas.write_bytes(ATLAS_FILE.read_bytes())
    converter = textures.find_converter()
    embedded = atlas
    if converter:
        record = textures.condition_texture(atlas, work_directory / "conditioned", tool=converter, maximum_size=textures.TREE_MAXIMUM_SIZE)
        if record.get("action") == "converted":
            embedded = Path(record["path"])
    brightness = float((meta.get("settings") or {}).get("card_brightness", CARD_BRIGHTNESS)) if beside_treefx else 1.0
    tree_material = kn5_materials.choose({"name": TREES_MATERIAL, "images": [str(atlas)], "inputs": {"base_color": [str(atlas)], "alpha": True},
                                         "carriers": [{"name": "FAR_trees", "generated_type": "vegetation"}], "brightness": brightness})
    tree_material.samplers = {"txDiffuse": str(embedded)}
    images = {str(embedded): embedded.read_bytes()}
    materials = [tree_material]
    carriers = [{"name": "FAR_ground", "generated_type": "terrain"}]
    texture = (meta.get("settings") or {}).get("ground_texture", GROUND_TEXTURES[0])
    if texture not in GROUND_TEXTURES:
        raise ValueError(f"far belt ground_texture {texture!r}; expected one of {', '.join(GROUND_TEXTURES)}")
    flat_colours = {2: WATER_COLOUR}
    if texture == "multilayer":
        properties = ground_properties()
        for layers, kind in zip(_ground_textures(work_directory, converter), (0, 1)):
            materials.append(kn5_materials.choose({"name": GROUND_MATERIALS[kind], "images": sorted(set(layers.values())), "inputs": {},
                                                   "multilayer": {"layers": layers, "properties": properties}, "carriers": carriers}))
            images.update({path: Path(path).read_bytes() for path in layers.values()})
    else:
        flat_colours = {**FLAT_COLOURS, **flat_colours}
    for kind, colour in sorted(flat_colours.items()):
        flat = work_directory / f"{GROUND_MATERIALS[kind]}_color.png"
        flat.write_bytes(textures.flat_png(colour))
        materials.append(kn5_materials.choose({"name": GROUND_MATERIALS[kind], "images": [], "inputs": {}, "carriers": carriers}, str(flat)))
        images[str(flat)] = flat.read_bytes()
    cards = {key: data[key] for key in ("x", "y", "z", "angle", "width", "height", "cell")}
    objects = card_objects(cards, float(meta["lod_out_m"])) + ground_objects(ground_of(data))
    with Path(path).open("wb") as stream:
        report = kn5_format.write(stream, materials, images, objects, [])
    return {"file": Path(path).name, "bytes": Path(path).stat().st_size, "objects": report.objects, "chunks": report.chunks, "triangles": report.triangles,
            "vertices": report.vertices, "cards": int(len(data["x"])), "textures": len(images), "ground_texture": texture, "card_brightness": brightness,
            "atlas_sha256": hashlib.sha256(atlas.read_bytes()).hexdigest(),
            "tiling_fix": [material.name for material in materials if material.name in GROUND_MATERIALS.values() and material.shader == kn5_materials.MULTILAYER],
            **water_material(data)}


def water_material(data: dict[str, Any]) -> dict[str, Any]:
    """The far water's material and CSP water type; empty without water or with CSP water switched off."""
    shader = {**DEFAULT_WATER_SHADER, **(data["meta"].get("water_shader") or {})}
    if not shader["enabled"] or not bool((np.asarray(data["ground_kind"]) == 2).any()):
        return {}
    return {"water": {"material": GROUND_MATERIALS[2], "type": str(shader["type"])}}


def ground_of(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """The ground's arrays from the loaded data."""
    return {key: data[f"ground_{key}"] for key in ("vertices", "triangles", "kind", "drop") if f"ground_{key}" in data}


def package_options(plan: dict[str, Any]) -> dict[str, Any]:
    """The arguments `write_kn5` takes from the package plan."""
    return {"beside_treefx": bool((plan.get("tree_fx") or {}).get("records"))}


def contribution(info: dict[str, Any]) -> distant_ground.Contribution:
    """What the belt's KN5 adds to the package besides its file."""
    water = info.get("water")
    return distant_ground.Contribution(water=((water["material"], water["type"]),) if water else (), tiling_fix=tuple(info.get("tiling_fix") or ()))
