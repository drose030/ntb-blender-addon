"""The ground beyond the detailed area, cut into square objects, for the far belt and the horizon."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from . import kn5 as kn5_format

# Width of the fade from the belt's normals to the horizon's own, in metres; two of the horizon's finest cells.
SEAM_M = 150.0


@dataclass(frozen=True)
class Contribution:
    """What a distant KN5 adds to the package besides its file: `water` as (material, CSP water type) pairs, a credit,
    materials to keep out of reflections, and materials for CSP's tiling fix."""

    water: tuple[tuple[str, str], ...] = ()
    credit: str = ""
    credit_label: str = ""
    out_of_reflections: tuple[str, ...] = ()
    tiling_fix: tuple[str, ...] = ()


def wound_up(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """The triangles, each turned to face up."""
    corner = vertices[triangles]
    up = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])[:, 2] >= 0
    return np.where(up[:, None], triangles, triangles[:, ::-1])


def smooth_normals(vertices: np.ndarray, triangles: np.ndarray, drop: np.ndarray | None = None) -> np.ndarray:
    """Area-weighted vertex normals, turned up. `drop` (V,) is how far each vertex was lowered; the normals are those of
    the ground before that."""
    vertices = np.asarray(vertices, dtype=np.float64)
    if drop is not None:
        vertices = vertices.copy()
        vertices[:, 2] += np.asarray(drop, dtype=np.float64)
    corner = vertices[triangles]
    face = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    face[face[:, 2] < 0] *= -1
    summed = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(summed, triangles[:, k], face)
    length = np.linalg.norm(summed, axis=1, keepdims=True)
    return np.where(length > 0, summed / np.maximum(length, 1e-12), np.array([0.0, 0.0, 1.0]))


def taken_over(own: np.ndarray, other: np.ndarray, distance: np.ndarray, seam_m: float = SEAM_M) -> np.ndarray:
    """`other`'s normals at `distance` 0, blending into `own` at `seam_m`."""
    weight = np.clip(1.0 - np.asarray(distance, dtype=np.float64) / seam_m, 0.0, 1.0)[:, None]
    mixed = weight * np.asarray(other, dtype=np.float64) + (1.0 - weight) * np.asarray(own, dtype=np.float64)
    length = np.linalg.norm(mixed, axis=1, keepdims=True)
    return np.where(length > 1e-9, mixed / np.maximum(length, 1e-12), own)


def chunked_ground(prefix: str, vertices: np.ndarray, triangles: np.ndarray, material: np.ndarray, material_names: Sequence[str],
                   uv: Callable[[np.ndarray, int | None], np.ndarray], chunk_m: float, *, part: np.ndarray | None = None,
                   drop: np.ndarray | None = None, normals: np.ndarray | None = None) -> list[kn5_format.MeshObject]:
    """The ground as objects of `chunk_m` squares, named `prefix_<i>_<j>` or `prefix_<part>_<i>_<j>`.

    `material` (T,) indexes `material_names`; `part` (T,) splits the objects further; `uv(positions, part)` gives an
    object's UVs; `drop` is that of `smooth_normals`, used where no `normals` (V, 3) are given.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    material = np.asarray(material, dtype=np.int64)
    if not len(triangles):
        return []
    triangles = wound_up(vertices, triangles)
    normals = smooth_normals(vertices, triangles, drop) if normals is None else np.asarray(normals, dtype=np.float64)
    keys = np.floor(vertices[triangles].mean(axis=1)[:, :2] / chunk_m).astype(np.int64)
    parts = np.asarray(part, dtype=np.int64) if part is not None else np.zeros(len(triangles), dtype=np.int64)
    groups: dict[tuple[int, int, int], list[int]] = {}
    for row, (level, i, j) in enumerate(zip(parts.tolist(), keys[:, 0].tolist(), keys[:, 1].tolist())):
        groups.setdefault((level, i, j), []).append(row)
    found = []
    for (level, i, j), rows in sorted(groups.items()):
        rows_ = np.array(rows)
        used = np.unique(triangles[rows_])
        remap = np.full(len(vertices), -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        local = remap[triangles[rows_]]
        worn = sorted(set(material[rows_].tolist()))
        index = np.full(max(worn) + 1, -1, dtype=np.int64)
        index[worn] = np.arange(len(worn))
        position = vertices[used]
        name = f"{prefix}_{level}_{i}_{j}" if part is not None else f"{prefix}_{i}_{j}"
        found.append(kn5_format.MeshObject(
            name=name, positions=position, triangles=local, normals=normals[used][local],
            uvs=np.asarray(uv(position, level if part is not None else None))[local],
            materials=index[material[rows_]], material_names=[material_names[k] for k in worn], flags=kn5_format.Flags(cast_shadows=False)))
    return found

