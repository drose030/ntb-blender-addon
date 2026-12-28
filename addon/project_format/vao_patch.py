"""Baked ambient occlusion for Custom Shaders Patch: `<track>.vao-patch`, made from the finished KN5.

The file is a zip: `Manifest.json` with the KN5's name and SHA-1, `Config.ini`, and `Patch.data`, little-endian. That
holds per mesh node: its name (int32 byte count, UTF-8), int32 kind, its first vertex (3 x float32), int32 vertex count,
then per vertex in the KN5's order a float16, 1 open and 0 shut: one value for kind 1 (materials with a normal map),
three equal ones for kind 0.

Rays from each vertex are followed through a voxel grid of the drawn triangles.
"""

from __future__ import annotations

import hashlib
import io
import json
import struct
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from . import kn5

# Columns are CELL_M wide with layers of LAYER_M; a column keeps WORDS x 64 layers above its lowest surface.
CELL_M = 0.5
LAYER_M = 0.25
WORDS = 2
LEVELS = 64 * WORDS
REACH_M = 16.0
RAYS = 64
# The share of light a ray through leaves keeps.
FOLIAGE = 0.5
# Upward-facing surfaces are this thick, so that long steps do not jump through them.
THICKNESS_M = 1.5
# A ray starts this far off the surface, or it would hit its own voxel.
START_M = 0.5
# A ray that starts inside a solid ignores it for this distance.
ESCAPE_M = 2.0
# 36 bytes each; a larger track gets wider cells.
MAX_COLUMNS = 40_000_000
OPACITY = 0.92
BRIGHTNESS = 1.0
NORMAL_MAPS = frozenset({"txNormal", "txNormalDetail", "txDetailNM"})
TREE_SHADER = "ksTree"
BUILDING_MARK = "BUILDINGS"


@dataclass(frozen=True)
class Entry:
    """The occlusion of one mesh node; `kind` and `first` as in `Patch.data`."""

    name: str
    kind: int
    first: tuple[float, float, float]
    values: np.ndarray


def _steps() -> np.ndarray:
    """Distances along a ray in metres, growing with the distance."""
    near = np.arange(CELL_M / 2, 2.0, CELL_M / 2)
    far = [2.0]
    while far[-1] * 1.1 < REACH_M:
        far.append(far[-1] * 1.1)
    return np.concatenate([near, np.array(far)])


def _directions(count: int) -> np.ndarray:
    """Cosine-weighted directions around +y."""
    index = np.arange(count) + 0.5
    radius = np.sqrt(index / count)
    angle = index * np.pi * (3.0 - np.sqrt(5.0))
    return np.stack([radius * np.cos(angle), np.sqrt(1.0 - radius * radius), radius * np.sin(angle)], axis=1)


def _frames(normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors that complete each normal to a right-handed frame."""
    helper = np.where(np.abs(normals[:, 1:2]) < 0.9, np.array([[0.0, 1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
    first = np.cross(helper, normals)
    first /= np.linalg.norm(first, axis=1, keepdims=True)
    return first, np.cross(normals, first)


class Grid:
    """A voxel grid: per column its lowest surface (`base`) and a bit per layer above it, solid and foliage."""

    def __init__(self, low: np.ndarray, high: np.ndarray, cell: float):
        self.cell = cell
        self.origin = low
        self.shape = np.maximum(np.ceil((high - low) / cell).astype(np.int64), 1)
        self.base = np.full(int(self.shape[0] * self.shape[1]), np.inf, dtype=np.float32)
        self.solid = np.zeros((len(self.base), WORDS), dtype=np.uint64)
        self.foliage = np.zeros((len(self.base), WORDS), dtype=np.uint64)

    def column(self, x: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The column of each point, and whether it lies in the grid."""
        i = np.floor((x - self.origin[0]) / self.cell).astype(np.int64)
        j = np.floor((z - self.origin[1]) / self.cell).astype(np.int64)
        inside = (i >= 0) & (j >= 0) & (i < self.shape[0]) & (j < self.shape[1])
        return np.where(inside, i * self.shape[1] + j, 0), inside

    def level(self, column: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The layer of each point; -1 in an empty column."""
        base = self.base[column]
        known = np.isfinite(base)
        return np.where(known, np.floor((y - np.where(known, base, 0.0)) / LAYER_M), -1).astype(np.int64)

    def holds(self, bits: np.ndarray, column: np.ndarray, level: np.ndarray) -> np.ndarray:
        """Whether `bits` is set at each column and layer."""
        word = bits[column, level >> 6]
        return ((word >> (level & 63).astype(np.uint64)) & np.uint64(1)) != 0

    def fill(self, bits: np.ndarray, column: np.ndarray, low: np.ndarray, high: np.ndarray) -> None:
        """Sets the layers `low` to `high`, inclusive, in each column."""
        flat = bits.reshape(-1)
        for word in range(WORDS):
            first, last = low - 64 * word, high - 64 * word
            touched = (last >= 0) & (first <= 63)
            if touched.any():
                np.bitwise_or.at(flat, column[touched] * WORDS + word, _span_mask(first[touched], last[touched]))


def _span_mask(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Bits `low` to `high`, inclusive, of a 64-bit word."""
    low = np.clip(low, 0, 63).astype(np.uint64)
    high = np.clip(high, 0, 63).astype(np.uint64)
    upper = np.where(high >= 63, np.uint64(0xFFFFFFFFFFFFFFFF), (np.uint64(1) << (high + np.uint64(1))) - np.uint64(1))
    return upper & ~((np.uint64(1) << low) - np.uint64(1))


def _surface_points(corners: np.ndarray, spacing: float) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Points on each triangle no farther apart than `spacing`, with their triangle's index. In blocks, to save memory.
    """
    longest = np.max(np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2), axis=1)
    counts = np.clip(np.ceil(longest / spacing).astype(np.int64), 1, 400)
    for n in np.unique(counts):
        chosen = np.flatnonzero(counts == n)
        a, b = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = a + b <= n
        u, v = (a[keep] / n).astype(np.float32), (b[keep] / n).astype(np.float32)
        block = max(1, 4_000_000 // len(u))
        for start in range(0, len(chosen), block):
            part = chosen[start:start + block]
            tri = corners[part].astype(np.float32)
            p = (tri[:, None, 0] + u[None, :, None] * (tri[:, None, 1] - tri[:, None, 0])
                 + v[None, :, None] * (tri[:, None, 2] - tri[:, None, 0]))
            yield p.reshape(-1, 3), np.repeat(part, len(u))


def _occluders(data: dict[str, Any]) -> dict[str, list[np.ndarray]]:
    """The drawn triangles as buildings, other solids and foliage; blended overlays are left out."""
    sorted_triangles: dict[str, list[np.ndarray]] = {"building": [], "solid": [], "foliage": []}
    for node, _material, corners in kn5.triangles(data, frame="ac"):
        material = data["materials"][node["material"]]
        if material["blend_mode"] == 1 or not node["visible"]:
            continue
        if material["shader"] == TREE_SHADER:
            sorted_triangles["foliage"].append(corners)
        elif BUILDING_MARK in node["name"]:
            sorted_triangles["building"].append(corners)
        else:
            sorted_triangles["solid"].append(corners)
    return sorted_triangles


def build_grid(data: dict[str, Any], low: np.ndarray, high: np.ndarray) -> Grid:
    """The grid of a KN5's drawn triangles over the rectangle `low`..`high` (x and z in the game's axes)."""
    area = float(np.prod(np.maximum(high - low, CELL_M)))
    cell = max(CELL_M, float(np.sqrt(area / MAX_COLUMNS)))
    grid = Grid(low, high, cell)
    groups = {key: (np.concatenate(value) if value else np.zeros((0, 3, 3))) for key, value in _occluders(data).items()}
    spacing = cell * 0.7
    for key in ("building", "solid"):
        for points, _owners in _surface_points(groups[key], spacing):
            column, inside = grid.column(points[:, 0], points[:, 2])
            np.minimum.at(grid.base, column[inside], points[inside, 1])
    top = np.full(grid.base.shape, -1, dtype=np.int16)
    bottom = np.full(grid.base.shape, LEVELS, dtype=np.int16)
    thickness = int(round(THICKNESS_M / LAYER_M))
    for key, corners in groups.items():
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        up = normal[:, 1] / np.maximum(np.linalg.norm(normal, axis=1), 1e-12) > 0.7
        for points, owners in _surface_points(corners, spacing):
            column, inside = grid.column(points[:, 0], points[:, 2])
            level = grid.level(column, points[:, 1])
            keep = inside & (level >= 0) & (level < LEVELS)
            column, level = column[keep], level[keep]
            if key == "foliage":
                grid.fill(grid.foliage, column, level, level)
                continue
            grid.fill(grid.solid, column, level - np.where(up[owners[keep]], thickness, 0), level)
            if key == "building":
                np.maximum.at(top, column, level.astype(np.int16))
                np.minimum.at(bottom, column, level.astype(np.int16))
    filled = np.flatnonzero(top >= 0)
    grid.fill(grid.solid, filled, bottom[filled].astype(np.int64), top[filled].astype(np.int64))
    return grid


def occlusion(grid: Grid, positions: np.ndarray, normals: np.ndarray, rays: int = RAYS) -> np.ndarray:
    """The open share of the hemisphere over each vertex, 1 open and 0 shut."""
    positions = np.asarray(positions, dtype=np.float32)
    normals = np.asarray(normals, dtype=np.float32)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(length > 1e-6, normals / np.maximum(length, 1e-6), np.array([[0.0, 1.0, 0.0]], np.float32))
    first, second = _frames(normals)
    local = _directions(rays).astype(np.float32)
    # A turn drawn from the position keeps neighbours from showing the same bands, and is the same in every run.
    key = np.floor(positions * 100.0).astype(np.int64)
    turn = ((key[:, 0] * 73856093) ^ (key[:, 1] * 19349663) ^ (key[:, 2] * 83492791)) % 6283 / 1000.0
    cos, sin = np.cos(turn)[:, None], np.sin(turn)[:, None]
    lx = local[None, :, 0] * cos - local[None, :, 2] * sin
    lz = local[None, :, 0] * sin + local[None, :, 2] * cos
    world = (lx[..., None] * first[:, None, :] + local[None, :, 1, None] * normals[:, None, :] + lz[..., None] * second[:, None, :])
    start = positions + normals * np.float32(START_M)
    solid_hit = np.zeros(world.shape[:2], dtype=bool)
    foliage_hit = np.zeros(world.shape[:2], dtype=bool)
    escaped = np.zeros(world.shape[:2], dtype=bool)
    for distance in _steps():
        point = start[:, None, :] + world * np.float32(distance)
        column, inside = grid.column(point[..., 0], point[..., 2])
        level = grid.level(column, point[..., 1])
        valid = inside & (level >= 0) & (level < LEVELS)
        level = np.clip(level, 0, LEVELS - 1)
        solid = valid & grid.holds(grid.solid, column, level)
        solid_hit |= solid & (escaped | (distance >= ESCAPE_M))
        escaped |= ~solid
        foliage_hit |= valid & grid.holds(grid.foliage, column, level)
    light = np.where(solid_hit, 0.0, np.where(foliage_hit, FOLIAGE, 1.0))
    return light.mean(axis=1).astype(np.float32)


def bake(data: dict[str, Any], rays: int = RAYS, workers: int = 8) -> list[Entry]:
    """The occlusion of every drawn node except trees, which CSP lights itself."""
    targets = []
    for index, node in enumerate(data["nodes"]):
        if node["type"] != kn5.MESH_NODE or not node["renderable"] or not node["visible"] or not len(node["positions"]) or not node["name"]:
            continue
        material = data["materials"][node["material"]]
        if material["shader"] == TREE_SHADER:
            continue
        targets.append((index, node, material))
    if not targets:
        return []
    matrices = kn5.world_matrices(data["nodes"])
    world = [np.asarray(node["positions"], np.float64) @ matrices[index][:3, :3] + matrices[index][3, :3] for index, node, _ in targets]
    turned = [np.asarray(node["normals"], np.float64) @ matrices[index][:3, :3] for index, node, _ in targets]
    every = np.concatenate(world)
    low = every[:, [0, 2]].min(axis=0) - REACH_M
    high = every[:, [0, 2]].max(axis=0) + REACH_M
    grid = build_grid(data, low, high)
    positions, normals = np.concatenate(world), np.concatenate(turned)
    chunks = [slice(start, start + 20_000) for start in range(0, len(positions), 20_000)]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        values = np.concatenate(list(pool.map(lambda part: occlusion(grid, positions[part], normals[part], rays), chunks)))
    entries, at = [], 0
    for (index, node, material), points in zip(targets, world):
        own = values[at:at + len(points)]
        at += len(points)
        kind = 1 if NORMAL_MAPS & {sampler["name"] for sampler in material["samplers"]} else 0
        first = tuple(float(value) for value in node["positions"][0])
        entries.append(Entry(node["name"], kind, first, own if kind == 1 else np.repeat(own, 3)))
    return entries


def patch_data(entries: Sequence[Entry]) -> bytes:
    """The bytes of `Patch.data`."""
    out = io.BytesIO()
    for entry in entries:
        name = entry.name.encode("utf-8")
        per = 1 if entry.kind == 1 else 3
        count = len(entry.values) // per
        out.write(struct.pack("<i", len(name)) + name + struct.pack("<i3fi", entry.kind, *entry.first, count))
        out.write(np.clip(entry.values, 0.0, 1.0).astype("<f2").tobytes())
    return out.getvalue()


def read_patch_data(blob: bytes) -> list[Entry]:
    """Reads a `Patch.data`."""
    entries, at = [], 0
    while at < len(blob):
        (size,) = struct.unpack_from("<i", blob, at)
        name = blob[at + 4:at + 4 + size].decode("utf-8")
        at += 4 + size
        kind, x, y, z, count = struct.unpack_from("<i3fi", blob, at)
        at += 20
        per = 1 if kind in (1, 3) else 3
        values = np.frombuffer(blob, dtype="<f2", count=count * per, offset=at).astype(np.float32)
        at += count * per * 2
        entries.append(Entry(name, kind, (x, y, z), values))
    return entries


def write(path: Path, kn5_path: Path, rays: int = RAYS) -> dict[str, Any]:
    """Bakes the occlusion of a KN5 and writes the patch; returns what it holds."""
    started = time.monotonic()
    kn5_path, path = Path(kn5_path), Path(path)
    data = kn5.read(kn5_path)
    entries = bake(data, rays)
    blob = patch_data(entries)
    manifest = {"name": kn5_path.name, "checksum": hashlib.sha1(kn5_path.read_bytes()).hexdigest()}
    config = f"[LIGHTING]\nOPACITY={OPACITY:g}\nBRIGHTNESS={BRIGHTNESS:g}\n"
    with zipfile.ZipFile(path, "w") as archive:
        # A fixed date, so that the same KN5 gives the same file.
        for name, content in (("Manifest.json", json.dumps(manifest)), ("Config.ini", config), ("Patch.data", blob)):
            archive.writestr(zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0)), content, compress_type=zipfile.ZIP_DEFLATED)
    values = np.concatenate([entry.values for entry in entries]) if entries else np.zeros(0)
    return {"file": path.name, "meshes": len(entries), "vertices": int(sum(len(e.values) // (1 if e.kind == 1 else 3) for e in entries)),
            "bytes": path.stat().st_size, "seconds": round(time.monotonic() - started, 1),
            "mean": round(float(values.mean()), 3) if len(values) else None}
