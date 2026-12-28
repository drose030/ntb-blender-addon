"""Writer and reader of KN5, the model format of Assetto Corsa.

Input is in Blender's axes; the file is in the game's (`to_ac`). `read` and `write` show the file's layout.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Iterator, Sequence
import hashlib
import struct

import numpy as np

MAGIC = b"sc6969"
VERSION = 6
# Indices are 16 bits.
MAX_VERTICES = 65_535
# The game's physics falls through mesh parts with more triangles.
MAX_TRIANGLES = 60_000
# Metres; vertices of an object in the same cell of this size become one point.
WELD_M = 1e-4
# Corners equal on this grid in position, normal and UV become one vertex.
VERTEX_GRID = 1e-5
ROOT_NAME = "BlenderFile"
# The shaders' own order; samplers not listed follow by name.
SAMPLER_ORDER = ("txDiffuse", "txNormal", "txMask", "txDetailR", "txDetailG", "txDetailB", "txDetailA", "txDetailNM",
                 "txMaps", "txEmissive", "txDetail")
TRANSFORM_NODE, MESH_NODE = 1, 2


@dataclass
class Property:
    name: str
    a: float = 0.0
    b: tuple[float, float] = (0.0, 0.0)
    c: tuple[float, float, float] = (0.0, 0.0, 0.0)
    d: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


@dataclass
class Material:
    name: str
    shader: str
    blend_mode: int = 0
    alpha_tested: bool = False
    depth_mode: int = 0
    properties: list[Property] = field(default_factory=list)
    # Sampler name -> key in the `images` passed to `write`.
    samplers: dict[str, str] = field(default_factory=dict)
    # Metres each mesh of this material must reach to either side of its middle (`spread`); 0 changes nothing.
    spread_m: float = 0.0


@dataclass
class Flags:
    active: bool = True
    cast_shadows: bool = True
    visible: bool = True
    transparent: bool = False
    renderable: bool = True
    layer: int = 0
    lod_in: float = 0.0
    lod_out: float = 0.0


@dataclass
class MeshObject:
    """One object with positions in the world and in Blender's axes."""

    name: str
    positions: np.ndarray  # (V, 3)
    triangles: np.ndarray  # (T, 3) vertex indices
    normals: np.ndarray  # (T, 3, 3) per corner
    uvs: np.ndarray  # (T, 3, 2) per corner, v up
    materials: np.ndarray  # (T,) index into `material_names`
    material_names: list[str]
    flags: Flags = field(default_factory=Flags)


def joined(name: str, meshes: Sequence[MeshObject], flags: Flags) -> MeshObject:
    """Several objects as one."""
    names: list[str] = []
    positions, triangles, normals, uvs, materials = [], [], [], [], []
    offset = 0
    for mesh in meshes:
        index = []
        for material in mesh.material_names:
            if material not in names:
                names.append(material)
            index.append(names.index(material))
        positions.append(np.asarray(mesh.positions, dtype=np.float64))
        triangles.append(np.asarray(mesh.triangles, dtype=np.int64) + offset)
        normals.append(np.asarray(mesh.normals, dtype=np.float64).reshape(-1, 3, 3))
        uvs.append(np.asarray(mesh.uvs, dtype=np.float64).reshape(-1, 3, 2))
        materials.append(np.asarray(index, dtype=np.int64)[np.asarray(mesh.materials, dtype=np.int64)]
                         if len(mesh.materials) else np.zeros(0, dtype=np.int64))
        offset += len(mesh.positions)
    return MeshObject(name=name, positions=np.concatenate(positions).reshape(-1, 3),
                      triangles=np.concatenate(triangles).reshape(-1, 3), normals=np.concatenate(normals),
                      uvs=np.concatenate(uvs), materials=np.concatenate(materials), material_names=names, flags=flags)


@dataclass
class Empty:
    name: str
    matrix: np.ndarray  # (4, 4) Blender world matrix, column vectors


@dataclass
class Chunk:
    material: str
    positions: np.ndarray
    normals: np.ndarray
    uvs: np.ndarray
    tangents: np.ndarray
    indices: np.ndarray


@dataclass
class Report:
    objects: int = 0
    chunks: int = 0
    vertices: int = 0
    triangles: int = 0
    welded_vertices: int = 0
    tangent_fallbacks: int = 0
    empty_objects: list[str] = field(default_factory=list)


def point_to_ac(point: Sequence[float]) -> list[float]:
    """One point from Blender's axes to the game's, as a list."""
    return [float(point[0]), float(point[2]), -float(point[1])]


def to_ac(vectors: np.ndarray) -> np.ndarray:
    """Blender's (x, y, z), z up, to the game's (x, z, -y), y up."""
    out = np.empty_like(vectors)
    out[..., 0] = vectors[..., 0]
    out[..., 1] = vectors[..., 2]
    out[..., 2] = -vectors[..., 1]
    return out


def to_plan(vectors: np.ndarray) -> np.ndarray:
    """The inverse of `to_ac`."""
    vectors = np.asarray(vectors)
    out = np.empty_like(vectors)
    out[..., 0] = vectors[..., 0]
    out[..., 1] = -vectors[..., 2]
    out[..., 2] = vectors[..., 1]
    return out


_TO_AC = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)


def ac_matrix(blender_matrix: np.ndarray) -> list[float]:
    """A Blender world matrix as the 16 floats of a KN5 transform node."""
    converted = _TO_AC @ np.asarray(blender_matrix, dtype=np.float64) @ _TO_AC.T
    return [float(value) for value in converted.T.reshape(-1)]


def _unit(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    good = length[..., 0] > 1e-12
    return np.where(length > 1e-12, vectors / np.where(length > 1e-12, length, 1.0), 0.0), good


def _weld(positions: np.ndarray) -> tuple[np.ndarray, int]:
    """Moves each vertex onto the first one in its `WELD_M` cell."""
    cells = np.floor(positions / WELD_M + 0.5).astype(np.int64)
    _, first, inverse = np.unique(cells, axis=0, return_index=True, return_inverse=True)
    canonical = first[inverse.reshape(-1)]
    return positions[canonical], int(np.count_nonzero(canonical != np.arange(len(positions))))


def _first_use_unique(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique rows in first-use order: the index of each first use, and the inverse."""
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    return first[order], rank[inverse.reshape(-1)]


def _fallback_tangent(normals: np.ndarray) -> np.ndarray:
    axis = np.where(np.abs(normals[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]])
    return _unit(axis - normals * np.sum(axis * normals, axis=1, keepdims=True))[0]


def _tangents(corner_positions, corner_uvs, vertex_of_corner, normals, vertex_count, report):
    p = corner_positions.reshape(-1, 3, 3)
    t = corner_uvs.reshape(-1, 3, 2)
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    du1, dv1 = t[:, 1, 0] - t[:, 0, 0], t[:, 1, 1] - t[:, 0, 1]
    du2, dv2 = t[:, 2, 0] - t[:, 0, 0], t[:, 2, 1] - t[:, 0, 1]
    det = du1 * dv2 - du2 * dv1
    # Multiplied by |det|, so that the sum weighs triangles by area.
    face = (e1 * dv2[:, None] - e2 * dv1[:, None]) * np.where(det < 0, -1.0, 1.0)[:, None]
    face[np.abs(det) < 1e-20] = 0.0
    summed = np.zeros((vertex_count, 3))
    np.add.at(summed, vertex_of_corner, np.repeat(face, 3, axis=0))
    summed -= normals * np.sum(summed * normals, axis=1, keepdims=True)
    tangent, good = _unit(summed)
    if not good.all():
        report.tangent_fallbacks += int(np.count_nonzero(~good))
        tangent[~good] = _fallback_tangent(normals[~good])
    return tangent


def _morton(points: np.ndarray) -> np.ndarray:
    """Z-order of points on a 0.05 m grid."""
    low = points.min(axis=0)
    cells = np.clip(((points - low) / 0.05).astype(np.int64), 0, (1 << 20) - 1).astype(np.uint64)
    code = np.zeros(len(points), dtype=np.uint64)
    for bit in range(20):
        for axis in range(3):
            code |= ((cells[:, axis] >> np.uint64(bit)) & np.uint64(1)) << np.uint64(3 * bit + axis)
    return code


def split(indices: np.ndarray, positions: np.ndarray) -> list[np.ndarray]:
    """Groups of triangles below both limits, each compact in space."""
    triangles = indices.reshape(-1, 3)
    if len(triangles) <= MAX_TRIANGLES and len(positions) <= MAX_VERTICES:
        return [triangles]
    centroids = positions[triangles].mean(axis=1)
    triangles = triangles[np.argsort(_morton(centroids), kind="stable")]
    groups, start = [], 0
    while start < len(triangles):
        window = triangles[start:start + MAX_TRIANGLES].reshape(-1)
        _, first = np.unique(window, return_index=True)
        new = np.zeros(len(window), dtype=np.int64)
        new[first] = 1
        take = max(1, int(np.searchsorted(np.cumsum(new)[2::3], MAX_VERTICES, side="right")))
        groups.append(triangles[start:start + take])
        start += take
    return groups


def prepare(mesh: MeshObject, report: Report) -> list[Chunk]:
    """The object as meshes of one material each, below the limits."""
    if len(mesh.triangles) == 0:
        report.empty_objects.append(mesh.name)
        return []
    welded, moved = _weld(np.asarray(mesh.positions, dtype=np.float64))
    report.welded_vertices += moved
    positions = to_ac(welded[np.asarray(mesh.triangles)].reshape(-1, 3))
    normals = _unit(to_ac(np.asarray(mesh.normals, dtype=np.float64).reshape(-1, 3)))[0]
    uvs = np.asarray(mesh.uvs, dtype=np.float64).reshape(-1, 2).copy()
    uvs[:, 1] = -uvs[:, 1]
    materials = np.asarray(mesh.materials)
    chunks = []
    for material_index in np.unique(materials):
        rows = np.flatnonzero(materials == material_index)
        corners = (rows[:, None] * 3 + np.arange(3)).reshape(-1)
        # A mesh that is not drawn needs no normals and UVs, which saves vertices.
        shading = [normals[corners], uvs[corners]] if mesh.flags.renderable else []
        keys = np.rint(np.concatenate([positions[corners], *shading], axis=1) / VERTEX_GRID).astype(np.int64)
        first, vertex_of_corner = _first_use_unique(keys)
        source = corners[first]
        vertex_positions, vertex_normals, vertex_uvs = positions[source], normals[source], uvs[source]
        tangents = _tangents(positions[corners], uvs[corners], vertex_of_corner, vertex_normals, len(source), report)
        for group in split(vertex_of_corner, vertex_positions):
            used, local = _first_use_unique(group.reshape(-1, 1))
            vertices = group.reshape(-1)[used]
            chunks.append(Chunk(
                material=mesh.material_names[int(material_index)], positions=vertex_positions[vertices],
                normals=vertex_normals[vertices], uvs=vertex_uvs[vertices], tangents=tangents[vertices],
                indices=local,
            ))
    return chunks


def spread(chunk: Chunk, half_m: float) -> Chunk:
    """Adds two unused vertices so that the mesh spans at least 2 x `half_m`. CSP's RainFX scales the water at the edge
    of a puddle by the mesh's extent, so meshes of different size would show different puddles."""
    if half_m <= 0 or len(chunk.positions) + 2 > MAX_VERTICES:
        return chunk
    low, high = chunk.positions.min(axis=0), chunk.positions.max(axis=0)
    middle = (low + high) / 2
    # x and z are the plan, y is up.
    if min(high[0] - low[0], high[2] - low[2]) >= 2 * half_m:
        return chunk
    corners = np.array([[middle[0] - half_m, middle[1], middle[2] - half_m], [middle[0] + half_m, middle[1], middle[2] + half_m]])
    twice = lambda values: np.concatenate([values, np.repeat(values[:1], 2, axis=0)])
    return Chunk(material=chunk.material, positions=np.concatenate([chunk.positions, corners]), normals=twice(chunk.normals),
                 uvs=twice(chunk.uvs), tangents=twice(chunk.tangents), indices=chunk.indices)


class _Out:
    def __init__(self, stream: BinaryIO):
        self.stream = stream

    def raw(self, data: bytes) -> None:
        self.stream.write(data)

    def u32(self, value: int) -> None:
        self.raw(struct.pack("<I", value))

    def i32(self, value: int) -> None:
        self.raw(struct.pack("<i", value))

    def f32(self, *values: float) -> None:
        self.raw(struct.pack(f"<{len(values)}f", *values))

    def byte(self, value: int) -> None:
        self.raw(struct.pack("<B", value))

    def text(self, value: str) -> None:
        data = value.encode("utf-8")
        self.u32(len(data))
        self.raw(data)


def ordered_samplers(material: Material) -> list[str]:
    rank = {name: index for index, name in enumerate(SAMPLER_ORDER)}
    return sorted(material.samplers, key=lambda name: (rank.get(name, len(rank)), name))


def texture_table(materials: Sequence[Material], images: dict[str, bytes]) -> tuple[list[tuple[str, bytes]], dict[str, str]]:
    """The textures to embed, each content once, and the name each key got."""
    table, by_digest, names, taken = [], {}, {}, set()
    for material in materials:
        for sampler in ordered_samplers(material):
            key = material.samplers[sampler]
            if key in names:
                continue
            data = images[key]
            digest = hashlib.sha256(data).digest()
            if digest in by_digest:
                names[key] = by_digest[digest]
                continue
            name = key.replace("\\", "/").rsplit("/", 1)[-1]
            stem, dot, extension = name.rpartition(".")
            number = 2
            while name in taken:
                name = f"{stem}_{number}.{extension}" if dot else f"{extension}_{number}"
                number += 1
            taken.add(name)
            by_digest[digest] = name
            names[key] = name
            table.append((name, data))
    return table, names


def write(stream: BinaryIO, materials: Sequence[Material], images: dict[str, bytes],
          objects: Sequence[MeshObject], empties: Sequence[Empty]) -> Report:
    """Writes a KN5. Only materials that a triangle uses are written; objects are stored in world space."""
    report = Report()
    out = _Out(stream)
    out.raw(MAGIC)
    out.u32(VERSION)
    out.u32(0)
    used = {item.material_names[int(index)] for item in objects for index in np.unique(np.asarray(item.materials))}
    known = {material.name for material in materials}
    if used - known:
        raise ValueError(f"materials without settings: {sorted(used - known)}")
    materials = sorted((material for material in materials if material.name in used), key=lambda m: m.name)
    material_ids = {material.name: index for index, material in enumerate(materials)}
    spreads = {material.name: material.spread_m for material in materials}
    textures, texture_names = texture_table(materials, images)
    out.i32(len(textures))
    for name, data in textures:
        out.i32(1)
        out.text(name)
        out.u32(len(data))
        out.raw(data)
    out.i32(len(materials))
    for material in materials:
        out.text(material.name)
        out.text(material.shader)
        out.byte(material.blend_mode)
        out.byte(1 if material.alpha_tested else 0)
        out.i32(material.depth_mode)
        out.u32(len(material.properties))
        for item in material.properties:
            out.text(item.name)
            out.f32(item.a, *item.b, *item.c, *item.d)
        samplers = ordered_samplers(material)
        out.u32(len(samplers))
        for slot, sampler in enumerate(samplers):
            out.text(sampler)
            out.u32(slot)
            out.text(texture_names[material.samplers[sampler]])
    identity = ac_matrix(np.eye(4))
    top = sorted([(item.name, item) for item in objects] + [(item.name, item) for item in empties], key=lambda e: e[0])
    _transform(out, ROOT_NAME, len(top), True, identity)
    for name, item in top:
        if isinstance(item, Empty):
            _transform(out, name, 0, True, ac_matrix(item.matrix))
            continue
        chunks = [spread(chunk, spreads[chunk.material]) for chunk in prepare(item, report)]
        report.objects += 1
        _transform(out, name, len(chunks), item.flags.active, identity)
        for chunk in chunks:
            _mesh(out, name, chunk, material_ids[chunk.material], item.flags)
            report.chunks += 1
            report.vertices += len(chunk.positions)
            report.triangles += len(chunk.indices) // 3
    return report


def _transform(out: _Out, name: str, children: int, active: bool, matrix: list[float]) -> None:
    out.u32(TRANSFORM_NODE)
    out.text(name)
    out.u32(children)
    out.byte(1 if active else 0)
    out.f32(*matrix)


def _mesh(out: _Out, name: str, chunk: Chunk, material_id: int, flags: Flags) -> None:
    count = len(chunk.positions)
    if count > MAX_VERTICES or len(chunk.indices) // 3 > MAX_TRIANGLES:
        raise ValueError(f"{name}: chunk over the limits ({count} vertices, {len(chunk.indices) // 3} triangles)")
    out.u32(MESH_NODE)
    out.text(name)
    out.u32(0)
    for value in (flags.active, flags.cast_shadows, flags.visible, flags.transparent):
        out.byte(1 if value else 0)
    out.u32(count)
    vertices = np.empty((count, 11), dtype="<f4")
    vertices[:, 0:3] = chunk.positions
    vertices[:, 3:6] = chunk.normals
    vertices[:, 6:8] = chunk.uvs
    vertices[:, 8:11] = chunk.tangents
    out.raw(vertices.tobytes())
    out.u32(len(chunk.indices))
    out.raw(np.ascontiguousarray(chunk.indices, dtype="<u2").tobytes())
    out.u32(material_id)
    out.u32(flags.layer)
    out.f32(flags.lod_in, flags.lod_out)
    stored = vertices[:, 0:3].astype(np.float64)
    centre = (stored.min(axis=0) + stored.max(axis=0)) / 2
    radius = float(np.sqrt(((stored - centre) ** 2).sum(axis=1).max()))
    out.f32(*centre.tolist(), radius)
    out.byte(1 if flags.renderable else 0)


class _In:
    def __init__(self, data: bytes):
        self.data, self.at = data, 0

    def take(self, count: int) -> bytes:
        if self.at + count > len(self.data):
            raise ValueError("KN5 file ends inside a record")
        chunk = self.data[self.at:self.at + count]
        self.at += count
        return chunk

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def i32(self) -> int:
        return struct.unpack("<i", self.take(4))[0]

    def f32(self, count: int = 1):
        values = struct.unpack(f"<{count}f", self.take(4 * count))
        return values[0] if count == 1 else list(values)

    def byte(self) -> int:
        return self.take(1)[0]

    def text(self) -> str:
        return self.take(self.u32()).decode("utf-8")


def read(path: Path) -> dict[str, Any]:
    """Every field of a KN5; nodes depth first, each with its parent's index."""
    cursor = _In(Path(path).read_bytes())
    if cursor.take(6) != MAGIC:
        raise ValueError("Not a KN5 file")
    version = cursor.u32()
    if version not in {5, 6}:
        raise ValueError(f"Unsupported KN5 version {version}")
    if version >= 6:
        cursor.u32()
    textures = []
    for _ in range(cursor.i32()):
        kind = cursor.i32()
        name = cursor.text()
        textures.append({"type": kind, "name": name, "data": cursor.take(cursor.u32())})
    materials = []
    for _ in range(cursor.i32()):
        material = {"name": cursor.text(), "shader": cursor.text(), "blend_mode": cursor.byte(),
                    "alpha_tested": bool(cursor.byte()), "depth_mode": cursor.i32(), "properties": [], "samplers": []}
        for _ in range(cursor.u32()):
            material["properties"].append({"name": cursor.text(), "a": cursor.f32(), "b": cursor.f32(2),
                                           "c": cursor.f32(3), "d": cursor.f32(4)})
        for _ in range(cursor.u32()):
            material["samplers"].append({"name": cursor.text(), "slot": cursor.u32(), "texture": cursor.text()})
        materials.append(material)
    nodes: list[dict[str, Any]] = []
    pending = [(0, -1)]
    while pending:
        depth, parent = pending.pop()
        kind, name, children, active = cursor.u32(), cursor.text(), cursor.u32(), bool(cursor.byte())
        node: dict[str, Any] = {"type": kind, "name": name, "children": children, "active": active,
                                "depth": depth, "parent": parent}
        if kind == TRANSFORM_NODE:
            node["matrix"] = cursor.f32(16)
        elif kind == MESH_NODE:
            node.update(cast_shadows=bool(cursor.byte()), visible=bool(cursor.byte()), transparent=bool(cursor.byte()))
            count = cursor.u32()
            vertices = np.frombuffer(cursor.take(count * 44), dtype="<f4").reshape(-1, 11)
            node.update(positions=vertices[:, 0:3], normals=vertices[:, 3:6], uvs=vertices[:, 6:8],
                        tangents=vertices[:, 8:11])
            node["indices"] = np.frombuffer(cursor.take(cursor.u32() * 2), dtype="<u2")
            node.update(material=cursor.u32(), layer=cursor.u32(), lod_in=cursor.f32(), lod_out=cursor.f32(),
                        centre=cursor.f32(3), radius=cursor.f32(), renderable=bool(cursor.byte()))
        else:
            raise ValueError(f"Unsupported KN5 node type {kind} at {name}")
        index = len(nodes)
        nodes.append(node)
        pending.extend((depth + 1, index) for _ in range(children))
    if cursor.at != len(cursor.data):
        raise ValueError(f"KN5 has {len(cursor.data) - cursor.at} trailing bytes")
    return {"version": version, "textures": textures, "materials": materials, "nodes": nodes}


def world_matrices(nodes: Sequence[dict[str, Any]]) -> list[np.ndarray]:
    """Each node's transform in the world, for row vectors: p_world = p @ m[:3, :3] + m[3, :3]."""
    result: list[np.ndarray] = []
    for node in nodes:
        own = np.array(node["matrix"], dtype=np.float64).reshape(4, 4) if node["type"] == TRANSFORM_NODE else np.eye(4)
        result.append(own @ result[node["parent"]] if node["parent"] >= 0 else own)
    return result


def triangles(data: dict[str, Any], frame: str = "plan", renderable: bool = True) -> Iterator[tuple[dict[str, Any], str, np.ndarray]]:
    """Per mesh node `(node, material name, corners)` with corners (T, 3, 3) in the world.

    `frame` is `plan` (x east, y north, z up) or `ac` (the file's axes).
    """
    if frame not in ("plan", "ac"):
        raise ValueError(f"frame must be 'plan' or 'ac', not {frame!r}")
    matrices = world_matrices(data["nodes"])
    names = [material["name"] for material in data["materials"]]
    for number, node in enumerate(data["nodes"]):
        if node["type"] != MESH_NODE or (renderable and not node["renderable"]):
            continue
        matrix = matrices[number]
        world = np.asarray(node["positions"], dtype=np.float64) @ matrix[:3, :3] + matrix[3, :3]
        if frame == "plan":
            world = to_plan(world)
        yield node, names[node["material"]], world[np.asarray(node["indices"], dtype=np.int64).reshape(-1, 3)]
