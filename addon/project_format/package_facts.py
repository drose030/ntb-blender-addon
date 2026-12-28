"""The project's section `package`: what the package writer needs besides the meshes."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .mesh_triangles import triangulate
from .project import Project
from .representation import ROAD_EVALUATED_STABLE_ID

SECTION = "package"
SCHEMA_VERSION = 1


def read(project: Project | None) -> dict[str, Any] | None:
    """The section, or None where the project has none."""
    if project is None:
        return None
    facts = project.section(SECTION)
    if facts is None:
        return None
    if int(facts.get("schema_version", 0)) > SCHEMA_VERSION:
        raise ValueError(f"the project's section {SECTION!r} is version {facts.get('schema_version')} and this reader knows up to {SCHEMA_VERSION}")
    return facts


def map_triangles(project: Project, map_facts: Mapping[str, Any]) -> list[list[list[float]]]:
    """The road's triangles for the track map, in the game's axes."""
    record = project.get(map_facts.get("record") or ROAD_EVALUATED_STABLE_ID)
    wanted = set(map_facts.get("materials") or [])
    slots = [index for index, name in enumerate(record.materials) if name in wanted]
    points = record.vertices.astype(np.float32).astype(np.float64)
    corners, owner = triangulate(points, record.face_sizes, record.face_vertices)
    if not len(owner):
        return []
    kept = np.isin(record.face_material[owner], slots)
    vertices = record.face_vertices[corners[kept]]
    ac = np.stack([points[:, 0], points[:, 2], -points[:, 1]], axis=1)
    return ac[vertices].tolist()
