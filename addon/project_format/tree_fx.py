"""3D trees for Custom Shaders Patch (TreeFX): a list, `extension/trees/trees.txt`, and a `.bin` per tree model.

A `.bin` is a zip of `tree.ini`, one `.mesh` per level of detail and the textures. The layout was learned from Content
Manager's converter (gro-ove/actools, MS-PL); no code was copied. `.mesh`, little-endian:

  int32 1 version
  uint8 1
  int32 N textures, the same list in every level
  N x (uint32 xxHash32 of the texture file, text name) text = int32 byte count, UTF-8
  then one block per material until the end or the trailer:
    int32 diffuse texture index, int32 normal texture index (-1: none)
    int32 index count, uint16 x count
    int32 vertex count, then per vertex 44 bytes:
      3 x float32 position (x / half width, y / height, z / half width)
      3 x float32 normal
      2 x float32 uv, v down
      3 x uint8 tangent component * 127.5 + 127.5, uint8 element id (0)
      2 x float16 uv2, uint8 AO0, uint8 AO1, uint8 wet, uint8 extra
  trailer (optional): int32 -1, int32 4, float32 trunk width (half, in position units)

`tree.ini` holds HEIGHT and WIDTH in metres and per level `[LOD_n] MODEL, DISTANCE`, the finest first.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import struct
import zipfile
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from .folder_files import inside, read_json
from .kn5 import point_to_ac
from .tree_models import TREES_DIRECTORY, definitions
EXTENSION_TREES = "extension/trees"
LIST_NAME = "trees.txt"
LIST_KEY = "trees/" + LIST_NAME
KINDS = ("deciduous", "coniferous", "shrub")
# The byte after the version; its meaning is not known, working files have 1.
MESH_FLAG = 1
EXPORT_MODES = ("baked", "treefx", "both")
# `both`: flat trees in the KN5 and 3D trees beside it.
DEFAULT_EXPORT = "baked"
# A model is drawn up to ten times its height away, but at least MINIMUM_REACH_M metres.
DISTANCE_PER_HEIGHT = 10.0
MINIMUM_REACH_M = 80.0
RECORDS_FILE = "treefx_trees.json"
# The folder of a run that holds the tree models it uses.
LIBRARY_DIRECTORY = "tree_models"
# Smallest and largest factor a tree may be scaled by.
SIZE_LIMITS = (0.25, 4.0)
# Calibrated in the game; higher values glare.
DEFAULT_BRIGHTNESS = 0.75
BRIGHTNESS_LIMITS = (0.2, 2.0)
TREE_INI_DEFAULTS = {
    "SHADING": {"SPECULAR": "0.3", "SUBSCATTERING": "0.5", "REFLECTIVITY": "0.3", "BRIGHTNESS": f"{DEFAULT_BRIGHTNESS:g}", "USE_AO_CHANNEL": "1"},
    "NORMALS": {"BOOST": "0.9", "SPHERE": "1.0"},
    "LEAVES": {"MULT": "20.0", "OFFSET": "0.0"},
    "FAKE_SHADOW": {"SIZE": "1.0", "OPACITY": "0.0"},
}


def export_mode(settings: dict[str, Any]) -> str:
    """The setting `vegetation_export`: `baked`, `treefx` or `both`."""
    mode = str(settings.get("vegetation_export", DEFAULT_EXPORT))
    if mode not in EXPORT_MODES:
        raise ValueError(f"vegetation_export: {mode!r} is not one of baked, treefx, both")
    return mode


def brightness(settings: dict[str, Any]) -> float:
    """The setting `treefx_brightness`."""
    value = settings.get("treefx_brightness", DEFAULT_BRIGHTNESS)
    low, high = BRIGHTNESS_LIMITS
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= float(value) <= high:
        raise ValueError(f"treefx_brightness: {value!r} is not a number from {low:g} to {high:g}")
    return float(value)


_P1, _P2, _P3, _P4, _P5 = 2654435761, 2246822519, 3266489917, 668265263, 374761393
_MASK = 0xFFFFFFFF


def _rotate(value: int, bits: int) -> int:
    return ((value << bits) | (value >> (32 - bits))) & _MASK


def xxhash32(data: bytes, seed: int = 0) -> int:
    """xxHash32, the checksum a `.mesh` keeps of each texture file."""
    length, at = len(data), 0
    if length >= 16:
        lanes = [(seed + _P1 + _P2) & _MASK, (seed + _P2) & _MASK, seed & _MASK, (seed - _P1) & _MASK]
        while at <= length - 16:
            for lane in range(4):
                word = struct.unpack_from("<I", data, at)[0]
                at += 4
                lanes[lane] = (_rotate((lanes[lane] + word * _P2) & _MASK, 13) * _P1) & _MASK
        value = (_rotate(lanes[0], 1) + _rotate(lanes[1], 7) + _rotate(lanes[2], 12) + _rotate(lanes[3], 18)) & _MASK
    else:
        value = (seed + _P5) & _MASK
    value = (value + length) & _MASK
    while at <= length - 4:
        value = (_rotate((value + struct.unpack_from("<I", data, at)[0] * _P3) & _MASK, 17) * _P4) & _MASK
        at += 4
    while at < length:
        value = (_rotate((value + data[at] * _P5) & _MASK, 11) * _P1) & _MASK
        at += 1
    value ^= value >> 15
    value = (value * _P2) & _MASK
    value ^= value >> 13
    value = (value * _P3) & _MASK
    value ^= value >> 16
    return value


_COMPONENTS = {5120: ("b", 1), 5121: ("B", 1), 5122: ("h", 2), 5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}
_WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def read_glb(path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """A binary glTF as `{group: {mesh: {"material", "positions", "normals", "uvs", "indices"}}}`.

    Reads only what NTB's tree models contain: one primitive per mesh, float attributes and unsigned indices.
    """
    data = Path(path).read_bytes()
    magic, version, _ = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2:
        raise ValueError(f"{path}: not a glTF 2 binary")
    document, binary, at = None, b"", 12
    while at < len(data):
        size, kind = struct.unpack_from("<I4s", data, at)
        body = data[at + 8:at + 8 + size]
        if kind == b"JSON":
            document = json.loads(body.decode("utf-8"))
        elif kind == b"BIN\x00":
            binary = body
        at += 8 + size
    if document is None:
        raise ValueError(f"{path}: no JSON chunk")

    def accessor(index: int) -> list:
        entry = document["accessors"][index]
        view = document["bufferViews"][entry["bufferView"]]
        code, size = _COMPONENTS[entry["componentType"]]
        width = _WIDTHS[entry["type"]]
        stride = view.get("byteStride") or size * width
        start = view.get("byteOffset", 0) + entry.get("byteOffset", 0)
        rows = [struct.unpack_from("<" + code * width, binary, start + row * stride) for row in range(entry["count"])]
        return [row[0] for row in rows] if width == 1 else [list(row) for row in rows]

    groups: dict[str, dict[str, dict[str, Any]]] = {}
    nodes = document["nodes"]
    for root in document["scenes"][document.get("scene", 0)]["nodes"]:
        group = nodes[root]
        meshes = {}
        for child in group.get("children", []):
            node = nodes[child]
            primitive = document["meshes"][node["mesh"]]["primitives"][0]
            attributes = primitive["attributes"]
            meshes[node["name"]] = {
                "material": document["materials"][primitive["material"]]["name"],
                "positions": accessor(attributes["POSITION"]), "normals": accessor(attributes["NORMAL"]),
                "uvs": accessor(attributes["TEXCOORD_0"]), "indices": accessor(primitive["indices"]),
            }
        groups[group["name"]] = meshes
    return groups


def _text(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<i", len(raw)) + raw


def _read_text(data: bytes, at: int) -> tuple[str, int]:
    count = struct.unpack_from("<i", data, at)[0]
    return data[at + 4:at + 4 + count].decode("utf-8"), at + 4 + count


def _tangents(positions: Sequence[Sequence[float]], normals: Sequence[Sequence[float]],
              uvs: Sequence[Sequence[float]], indices: Sequence[int]) -> list[tuple[float, float, float]]:
    """A tangent per vertex, at right angles to its normal."""
    sums = [[0.0, 0.0, 0.0] for _ in positions]
    for at in range(0, len(indices) - 2, 3):
        a, b, c = indices[at:at + 3]
        e1 = [positions[b][k] - positions[a][k] for k in range(3)]
        e2 = [positions[c][k] - positions[a][k] for k in range(3)]
        du1, dv1 = uvs[b][0] - uvs[a][0], uvs[b][1] - uvs[a][1]
        du2, dv2 = uvs[c][0] - uvs[a][0], uvs[c][1] - uvs[a][1]
        det = du1 * dv2 - du2 * dv1
        if abs(det) < 1e-12:
            continue
        tangent = [(dv2 * e1[k] - dv1 * e2[k]) / det for k in range(3)]
        for vertex in (a, b, c):
            for k in range(3):
                sums[vertex][k] += tangent[k]
    result = []
    for tangent, normal in zip(sums, normals):
        along = sum(tangent[k] * normal[k] for k in range(3))
        orthogonal = [tangent[k] - normal[k] * along for k in range(3)]
        length = math.sqrt(sum(value * value for value in orthogonal))
        if length < 1e-9:
            # No usable UVs: any direction across the normal.
            side = [1.0, 0.0, 0.0] if abs(normal[0]) < 0.9 else [0.0, 1.0, 0.0]
            along = sum(side[k] * normal[k] for k in range(3))
            orthogonal = [side[k] - normal[k] * along for k in range(3)]
            length = math.sqrt(sum(value * value for value in orthogonal)) or 1.0
        result.append(tuple(value / length for value in orthogonal))
    return result


def _byte(value: float) -> int:
    return max(0, min(255, int(value * 127.5 + 127.5)))


# Darker low down and near the trunk. Positions are normalised: height 0-1, half width 1.
OCCLUSION_FLOOR = 0.3
OCCLUSION_HEIGHT_SHARE = 0.45


def occlusion(position: Sequence[float]) -> int:
    """The AO byte of a normalised position."""
    x, y, z = position
    outward = min(1.0, math.hypot(x, z))
    light = OCCLUSION_HEIGHT_SHARE * max(0.0, min(1.0, y)) + (1.0 - OCCLUSION_HEIGHT_SHARE) * outward
    return max(0, min(255, round(255 * (OCCLUSION_FLOOR + (1.0 - OCCLUSION_FLOOR) * light))))


def mesh_bytes(textures: Sequence[tuple[int, str]], blocks: Sequence[dict[str, Any]], half_width: float, height: float) -> bytes:
    """One level's `.mesh`.

    A block has `diffuse` and `normal`, indices into `textures` (-1: none), and a glTF mesh: positions in metres, y up,
    v up.
    """
    out = bytearray(struct.pack("<iBi", 1, MESH_FLAG, len(textures)))
    for checksum, name in textures:
        out += struct.pack("<I", checksum) + _text(name)
    trunk = [math.inf, math.inf, math.inf, -math.inf, -math.inf, -math.inf]  # the base's min x, y, z and max x, y, z
    for block in blocks:
        positions = [(x / half_width, y / height, z / half_width) for x, y, z in block["positions"]]
        uvs = [(u, 1.0 - v) for u, v in block["uvs"]]
        # glTF triangles are counter-clockwise, the game's are clockwise.
        indices = []
        for at in range(0, len(block["indices"]) - 2, 3):
            a, b, c = block["indices"][at:at + 3]
            indices += [a, c, b]
        tangents = _tangents(positions, block["normals"], uvs, indices)
        out += struct.pack("<iii", block["diffuse"], block["normal"], len(indices)) + struct.pack(f"<{len(indices)}H", *indices)
        out += struct.pack("<i", len(positions))
        for position, normal, uv, tangent in zip(positions, block["normals"], uvs, tangents):
            out += struct.pack("<3f3f2f4B2e4B", *position, *normal, *uv, _byte(tangent[0]), _byte(tangent[1]), _byte(tangent[2]),
                               0, 0.0, 0.0, occlusion(position), 255, 255, 0)
            if position[1] < 0.002 and abs(position[0]) < 0.2 and abs(position[2]) < 0.2:
                for k in range(3):
                    trunk[k] = min(trunk[k], position[k])
                    trunk[3 + k] = max(trunk[3 + k], position[k])
    if math.isfinite(trunk[0]):
        out += struct.pack("<iif", -1, 4, min(trunk[3], trunk[5], -trunk[0], -trunk[2]))
    return bytes(out)


def read_mesh(data: bytes) -> dict[str, Any]:
    """Reads a `.mesh` back."""
    version, zero, count = struct.unpack_from("<iBi", data, 0)
    if version != 1 or zero not in (0, 1):
        raise ValueError("not a tree .mesh")
    at = 9
    textures = []
    for _ in range(count):
        checksum = struct.unpack_from("<I", data, at)[0]
        name, at = _read_text(data, at + 4)
        textures.append((checksum, name))
    blocks, trunk = [], None
    while at < len(data):
        diffuse, normal = struct.unpack_from("<ii", data, at)
        if diffuse == -1 and normal == 4 and len(data) - at == 12:
            trunk = struct.unpack_from("<f", data, at + 8)[0]
            break
        at += 8
        indices_count = struct.unpack_from("<i", data, at)[0]
        indices = list(struct.unpack_from(f"<{indices_count}H", data, at + 4))
        at += 4 + 2 * indices_count
        vertices_count = struct.unpack_from("<i", data, at)[0]
        at += 4
        vertices = []
        for _ in range(vertices_count):
            row = struct.unpack_from("<3f3f2f4B2e4B", data, at)
            vertices.append({"position": row[0:3], "normal": row[3:6], "uv": row[6:8], "tangent": row[8:11], "ao": row[14:16], "wet": row[16]})
            at += 44
        blocks.append({"diffuse": diffuse, "normal": normal, "indices": indices, "vertices": vertices})
    return {"textures": textures, "blocks": blocks, "trunk_width": trunk}


def manifest(directory: Path) -> dict[str, Any]:
    """The manifest of a folder of tree models."""
    return read_json(Path(directory) / "manifest.json")


class TreeLibrary:
    """The tree models by name (`models`), and `resolve(name)`, the folder with a model's files."""

    def __init__(self, models: dict[str, dict[str, Any]], resolve: Callable[[str], Path]) -> None:
        self.models = models
        self.resolve = resolve

    @classmethod
    def from_directory(cls, directory: Path) -> "TreeLibrary":
        """A folder that holds the manifest and all files."""
        directory = Path(directory)
        return cls(manifest(directory)["models"], lambda model: directory)

    def catalogue(self) -> dict[str, dict[str, list[tuple[str, float]]]]:
        return catalogue_of(self.models)


class TreeModelsMissing(RuntimeError):
    """The trees need models the folder does not hold."""


def models_used(records: Sequence[dict[str, Any]], library: TreeLibrary, place: dict[str, Any] | None = None) -> list[str]:
    """The names of the models the trees use, sorted."""
    weights = (place_weights(place.get("country"), place["lon"], place["lat"], bool(place.get("coastal")))
               if place and "lon" in place else None)
    available = library.catalogue()
    evergreen = evergreen_species(library.models)
    return sorted({choose_model(record, available, weights, evergreen) for record in records})


def save_library(library: TreeLibrary, records: Sequence[dict[str, Any]], place: dict[str, Any] | None, directory: Path,
                 identity: dict[str, str] | None = None) -> dict[str, Any]:
    """Writes the models the trees use into `directory`, replacing it.

    The manifest lists every model, not only the used ones: which model a tree gets depends on the whole list.
    """
    import shutil

    directory = Path(directory)
    used = models_used(records, library, place)
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    table = {name: dict(spec) for name, spec in library.models.items()}
    for model in used:
        source = Path(library.resolve(model))
        entry = manifest(source)["models"][model]
        table[model] = {**table[model], **entry}
        wanted = [f"{model}.glb", *(texture["file"] for texture in entry["textures"].values())]
        for name in dict.fromkeys(wanted):
            shutil.copyfile(source / name, directory / name)
    document: dict[str, Any] = {"models": table}
    if identity is not None:
        document["identity"] = dict(identity)
    (directory / "manifest.json").write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    files = [path for path in directory.iterdir() if path.is_file()]
    return {"models": used, "files": len(files), "bytes": sum(path.stat().st_size for path in files)}


def library_of(directory: Path, records: Sequence[dict[str, Any]], place: dict[str, Any] | None = None) -> TreeLibrary:
    """The library in a run folder; raises `TreeModelsMissing` where something is not there."""
    directory = Path(directory)
    where = (f"The plan lists {len(records)} TreeFX trees, which need their models in {LIBRARY_DIRECTORY}/ of the run folder. The build "
             f"leaves them there. Import a project folder that has them, or build the project again with NTB")
    if not (directory / "manifest.json").is_file():
        raise TreeModelsMissing(f"{where}. The folder holds no {LIBRARY_DIRECTORY}/manifest.json.")
    library = TreeLibrary.from_directory(directory)
    held = manifest(directory)["models"]
    for model in models_used(records, library, place):
        entry = held.get(model) or {}
        files = [f"{model}.glb", *(texture.get("file") for texture in (entry.get("textures") or {}).values())]
        if not entry.get("textures") or not entry.get("lods"):
            raise TreeModelsMissing(f"{where}. {LIBRARY_DIRECTORY}/ holds no model {model!r} that the trees choose.")
        gone = [name for name in files if not name or not inside(directory, name).is_file()]
        if gone:
            raise TreeModelsMissing(f"{where}. {LIBRARY_DIRECTORY}/ lacks {', '.join(str(name) for name in gone)} of the model {model!r}.")
    return library


def model_dimensions(model: str, directory: Path) -> tuple[float, float]:
    """(height, width) of a model in metres."""
    levels = read_glb(inside(directory, f"{model}.glb"))
    finest = next(iter(levels.values()))
    points = [p for mesh in finest.values() for p in mesh["positions"]]
    height = max(p[1] for p in points)
    half = max(max(abs(p[0]), abs(p[2])) for p in points)
    return height, 2.0 * half


def tree_bin(model: str, directory: Path, shine: float = DEFAULT_BRIGHTNESS) -> tuple[bytes, dict[str, Any]]:
    """The `.bin` of a model and what it holds. `shine` is its BRIGHTNESS."""
    directory = Path(directory)
    spec = manifest(directory)["models"][model]
    levels = read_glb(inside(directory, f"{model}.glb"))
    names = [spec_lod["name"] for spec_lod in spec["lods"]]
    groups = [levels[f"LOD_{name}"] for name in names]
    every = [p for group in groups for mesh in group.values() for p in mesh["positions"]]
    height = max(p[1] for p in every)
    half_width = max(max(abs(p[0]), abs(p[2])) for p in every)
    files = {"bark_colour": spec["textures"]["bark_colour"]["file"], "bark_normal": spec["textures"]["bark_normal"]["file"],
             "leaf": spec["textures"]["leaf"]["file"]}
    payload = {key: inside(directory, file).read_bytes() for key, file in files.items()}
    table = [(xxhash32(payload[key]) or 1, files[key]) for key in ("bark_colour", "bark_normal", "leaf")]
    slots = {"bark": (0, 1), "leaves": (2, -1)}
    # The finest level first.
    built = []
    for name, group in zip(names, groups):
        blocks = [{"diffuse": slots[mesh_name][0], "normal": slots[mesh_name][1], **mesh} for mesh_name, mesh in group.items()]
        triangles = sum(len(block["indices"]) // 3 for block in blocks)
        built.append((triangles, name, mesh_bytes(table, blocks, half_width, height)))
    built.sort(key=lambda item: -item[0])
    maximum = max(height * DISTANCE_PER_HEIGHT, MINIMUM_REACH_M)
    ini = ["[BASIC]", f"HEIGHT={height:.4f}", f"WIDTH={2 * half_width:.4f}"]
    for section, keys in TREE_INI_DEFAULTS.items():
        keys = {**keys, "BRIGHTNESS": f"{float(shine):g}"} if section == "SHADING" else keys
        ini += [f"[{section}]"] + [f"{key}={value}" for key, value in keys.items()]
    info_levels = []
    for number, (triangles, name, _) in enumerate(built):
        distance = maximum * (number + 1) / len(built)
        ini += [f"[LOD_{number}]", f"MODEL=LOD_{name}.mesh", f"DISTANCE={distance:.4f}"]
        info_levels.append({"name": name, "triangles": triangles, "distance": distance})
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for _, name, body in built:
            archive.writestr(zipfile.ZipInfo(f"LOD_{name}.mesh", (1980, 1, 1, 0, 0, 0)), body, zipfile.ZIP_DEFLATED)
        archive.writestr(zipfile.ZipInfo("tree.ini", (1980, 1, 1, 0, 0, 0)), "\n".join(ini) + "\n", zipfile.ZIP_DEFLATED)
        for key in ("bark_colour", "bark_normal", "leaf"):
            archive.writestr(zipfile.ZipInfo(files[key], (1980, 1, 1, 0, 0, 0)), payload[key], zipfile.ZIP_DEFLATED)
    data = buffer.getvalue()
    return data, {"model": model, "height_m": height, "width_m": 2 * half_width, "levels": info_levels, "bytes": len(data)}


def read_tree_bin(data: bytes) -> dict[str, Any]:
    """Reads a `.bin` back."""
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        sections: dict[str, dict[str, str]] = {}
        current = None
        for line in archive.read("tree.ini").decode("utf-8").splitlines():
            line = line.strip()
            if line.startswith("["):
                current = sections.setdefault(line[1:-1], {})
            elif "=" in line and current is not None:
                key, value = line.split("=", 1)
                current[key] = value
        levels = []
        number = 0
        while f"LOD_{number}" in sections:
            section = sections[f"LOD_{number}"]
            levels.append({"model": section["MODEL"], "distance": float(section["DISTANCE"]), "mesh": read_mesh(archive.read(section["MODEL"]))})
            number += 1
        return {"ini": sections, "levels": levels, "files": archive.namelist(),
                "height_m": float(sections["BASIC"]["HEIGHT"]), "width_m": float(sections["BASIC"]["WIDTH"]),
                "textures": {name: archive.read(name) for name in archive.namelist() if name.endswith(".dds")}}


to_game_axes = point_to_ac


def catalogue(models: dict[str, dict[str, Any]] | None = None) -> dict[str, dict[str, list[tuple[str, float]]]]:
    """The models as `{kind: {species: [(model, height_m), ...]}}`, lowest first."""
    return catalogue_of(models if models is not None else definitions()["models"])


def catalogue_of(models: dict[str, dict[str, Any]]) -> dict[str, dict[str, list[tuple[str, float]]]]:
    result: dict[str, dict[str, list[tuple[str, float]]]] = {}
    for model, spec in models.items():
        result.setdefault(spec["kind"], {}).setdefault(spec.get("species", model), []).append((model, float(spec["height_m"])))
    return {kind: {species: sorted(sizes, key=lambda item: item[1]) for species, sizes in sorted(species_of.items())}
            for kind, species_of in result.items()}


def _spread(record: dict[str, Any]) -> int:
    """A number from the tree's kind and place, so that a tree is the same in every build."""
    x, y = float(record["position"][0]), float(record["position"][1])
    return int.from_bytes(hashlib.blake2b(f"{record['kind']}|{x:.2f}|{y:.2f}".encode(), digest_size=8).digest(), "big")


def _unit(record: dict[str, Any]) -> float:
    """`_spread` as a number in [0, 1)."""
    return (_spread(record) % 1_000_000) / 1_000_000.0


def _species_pool(record: dict[str, Any], models: dict[str, dict[str, list[tuple[str, float]]]]) -> dict[str, list[tuple[str, float]]]:
    """The species a tree may be: those of its kind, or of both tree kinds where the kind is not known (`open`)."""
    if record.get("open") and record["kind"] != "shrub":
        return {species: sizes for kind in ("deciduous", "coniferous") for species, sizes in models.get(kind, {}).items()}
    return models[record["kind"]]


def choose_model(record: dict[str, Any], models: dict[str, dict[str, list[tuple[str, float]]]],
                 weights: dict[str, dict[str, float]] | None = None, evergreen: set[str] | None = None) -> str:
    """The model for a tree.

    A genus named in OSM decides; else the species is drawn by `weights` from the tree's place, among those that fit its
    kind and leaf cycle. Of that species the model nearest in height is taken.
    """
    from . import tree_species

    pool = _species_pool(record, models)
    species = None
    named = tree_species.species_model(record.get("genus")) if record.get("genus") else None
    if named in pool:
        species = named
    else:
        names = sorted(pool)
        cycle = record.get("leaf_cycle")
        if cycle in ("evergreen", "deciduous") and evergreen is not None:
            fitting = [name for name in names if (name in evergreen) == (cycle == "evergreen")]
            names = fitting or names
        share = (weights or {}).get(record.get("setting") or "street") or {}
        parts = [max(0.0, float(share.get(name, 0.0))) for name in names]
        if not weights or sum(parts) <= 0.0:
            species = names[_spread(record) % len(names)]
        else:
            point = _unit(record) * sum(parts)
            total = 0.0
            for name, part in zip(names, parts):
                total += part
                if point < total:
                    species = name
                    break
            species = species or names[-1]
    height = max(float(record.get("height_m") or 0.0), 0.01)
    return min(pool[species], key=lambda item: abs(math.log(height / item[1])))[0]


def place_weights(country: str | None, lon: float, lat: float, coastal: bool = False) -> dict[str, dict[str, float]]:
    """The shares of the models at a place, per setting."""
    from . import tree_species

    return {setting: tree_species.model_shares_at(country, lon, lat, setting, None, coastal) for setting in tree_species.SETTINGS}


def evergreen_species(models: dict[str, dict[str, Any]]) -> set[str]:
    """The species marked `evergreen`."""
    return {spec.get("species", name) for name, spec in models.items() if spec.get("evergreen")}


def keep_width_models(models: dict[str, dict[str, Any]]) -> set[str]:
    """The models marked `keep_width`: palms, whose trunk a wider crown would fatten."""
    return {name for name, spec in models.items() if spec.get("keep_width")}


def tree_line(record: dict[str, Any], dimensions: dict[str, tuple[float, float]], models: dict | None = None,
              weights: dict | None = None, evergreen: set[str] | None = None, keep_width: set[str] | None = None) -> str:
    """One line of the list."""
    model = choose_model(record, models or catalogue(), weights, evergreen)
    model_height, model_width = dimensions[model]
    size = min(SIZE_LIMITS[1], max(SIZE_LIMITS[0], float(record["height_m"]) / model_height))
    width = float(record["width_m"]) / (model_width * size) if record.get("width_m") and model not in (keep_width or ()) else 1.0
    x, y, z = to_game_axes(record["position"])
    angle = math.degrees(float(record.get("angle", 0.0))) % 360.0
    return (f"tree: {model}.bin; pos={x:.2f}, {y:.2f}, {z:.2f}; angle={angle:.0f}; size={size:.3f}; width={width:.3f}")


def tree_list(records: Iterable[dict[str, Any]], dimensions: dict[str, tuple[float, float]], models: dict | None = None,
              weights: dict | None = None, evergreen: set[str] | None = None, keep_width: set[str] | None = None) -> str:
    """The list CSP reads, one line per tree. It must hold no comments: CSP takes one for a tree and drops the whole
    list.

    A line is `tree: <model>.bin; pos=x, y, z` in the game's axes, `angle` in degrees, `size` and `width` as factors.
    """
    models = models or catalogue()
    return "\n".join(tree_line(record, dimensions, models, weights, evergreen, keep_width) for record in records) + "\n"


def write_trees(track_directory: Path, records: Sequence[dict[str, Any]], library: TreeLibrary,
                place: dict[str, Any] | None = None, shine: float = DEFAULT_BRIGHTNESS) -> dict[str, Any]:
    """Writes `extension/trees/`: the list and the models it names."""
    target = Path(track_directory) / EXTENSION_TREES
    target.mkdir(parents=True, exist_ok=True)
    available = library.catalogue()
    weights = (place_weights(place.get("country"), place["lon"], place["lat"], bool(place.get("coastal")))
               if place and "lon" in place else None)
    evergreen = evergreen_species(library.models)
    used = models_used(records, library, place)
    models = {}
    dimensions = {}
    for model in used:
        data, info = tree_bin(model, library.resolve(model), shine)
        inside(target, f"{model}.bin").write_bytes(data)
        models[model] = info
        dimensions[model] = (info["height_m"], info["width_m"])
    (target / LIST_NAME).write_text(tree_list(records, dimensions, available, weights, evergreen, keep_width_models(library.models)), encoding="utf-8")
    counts = {kind: sum(1 for record in records if record["kind"] == kind) for kind in KINDS}
    return {"list": f"{EXTENSION_TREES}/{LIST_NAME}", "trees": len(records), "by_kind": counts, "models": models,
            "place": place, "weighted": weights is not None, "brightness": float(shine)}


def check_package(track_directory: Path, ext_config: str) -> list[str]:
    """What is missing or unreadable in a written track's trees."""
    problems = []
    track = Path(track_directory)
    lists = [line.split("=", 1)[1].strip() for line in ext_config.splitlines() if line.strip().startswith("LIST_")]
    for relative in lists:
        path = track / "extension" / relative
        if not path.is_file():
            problems.append(f"TreeFX list missing: extension/{relative}")
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line.startswith("tree:"):
                continue
            model = line[5:].split(";", 1)[0].strip()
            if not (path.parent / model).is_file():
                problems.append(f"TreeFX model missing: {path.parent.relative_to(track).as_posix()}/{model} (line {number})")
    return problems
