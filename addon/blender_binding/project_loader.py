"""Makes Blender objects from the records of a project: one object per record, per instance or per part."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from ..project_format.project import DIRECTORY, INDEX_FILE, MeshRecord, Project, ProjectError, objects_of  # noqa: F401
from ..project_format.representation import blender_mesh_digest


def run_folder(chosen: Path) -> Path:
    """The chosen project folder, or the one above where the user went into its `project/`."""
    chosen = Path(chosen)
    if (chosen / INDEX_FILE).is_file() and chosen.resolve().name.lower() == DIRECTORY and not (chosen / DIRECTORY).exists():
        return chosen.resolve().parent
    return chosen


def open_project(run_directory: Path) -> Project:
    """The project of a run folder; raises `RuntimeError` where there is none or it was changed."""
    try:
        return Project.open(Path(run_directory))
    except ProjectError as error:
        raise RuntimeError(str(error)) from error


def _material_of(materials: Mapping[str, Any] | Callable[[str], Any], name: str) -> tuple[Any, tuple[float, float]]:
    """`materials` maps a slot name to a material or to (material, (u, v) metres one texture tile spans)."""
    entry = materials(name) if callable(materials) else materials[name]
    if isinstance(entry, tuple):
        return entry[0], (float(entry[1][0]), float(entry[1][1]))
    return entry, (1.0, 1.0)


def mesh_of(record: MeshRecord, materials: Mapping[str, Any] | Callable[[str], Any], uv_hook: Callable[[MeshRecord, Any], Any] | None = None,
            validate: bool = True):
    """The record's Blender mesh. `validate` lets Blender drop faces it cannot hold; leave it off where the mesh must
    stay exactly the record's."""
    import bpy
    import numpy as np

    sizes, corners = record.face_sizes, record.face_vertices
    mesh = bpy.data.meshes.new(record.name + ".mesh")
    mesh.vertices.add(len(record.vertices))
    mesh.vertices.foreach_set("co", record.vertices.astype(np.float32).ravel())
    mesh.loops.add(len(corners))
    mesh.loops.foreach_set("vertex_index", corners.astype(np.int32))
    mesh.polygons.add(len(sizes))
    mesh.polygons.foreach_set("loop_start", np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32) if len(sizes) else np.zeros(0, np.int32))
    mesh.polygons.foreach_set("loop_total", sizes.astype(np.int32))
    mesh.polygons.foreach_set("material_index", record.face_material.astype(np.int32))
    if record.shade == "per_face":
        smooth = record.face_smooth
    else:
        smooth = np.full(len(sizes), record.shade == "smooth")
    mesh.polygons.foreach_set("use_smooth", smooth)
    resolved = [_material_of(materials, name) for name in record.materials]
    if record.loop_uv is not None:
        uv = record.loop_uv.copy()
        if record.uv_space == "metre":
            spans = np.array([span for _, span in resolved], dtype=np.float64).reshape(-1, 2)
            uv = uv / spans[np.repeat(record.face_material, sizes)]
        if uv_hook is not None:
            uv = uv_hook(record, uv)
        layer = mesh.uv_layers.new(name="UVMap")
        layer.data.foreach_set("uv", uv.astype(np.float32).ravel())
    for key, values in record.face_attributes.items():
        kind = "BOOLEAN" if values.dtype == bool else "FLOAT" if values.dtype.kind == "f" else "INT"
        attribute = mesh.attributes.new(f"ntb_{key}", kind, "FACE")
        attribute.data.foreach_set("value", values.astype({"BOOLEAN": bool, "FLOAT": np.float32, "INT": np.int32}[kind]))
    mesh.update(calc_edges=True)
    if validate:
        mesh.validate(verbose=False)
    for material, _ in resolved:
        mesh.materials.append(material)
    if record.sharp_edges is not None and len(record.sharp_edges):
        count = len(record.vertices)
        edges = np.empty(len(mesh.edges) * 2, dtype=np.int64)
        mesh.edges.foreach_get("vertices", edges)
        edges = edges.reshape(-1, 2)
        sharp = record.sharp_edges.astype(np.int64)
        wanted = np.minimum(sharp[:, 0], sharp[:, 1]) * count + np.maximum(sharp[:, 0], sharp[:, 1])
        flags = np.isin(np.minimum(edges[:, 0], edges[:, 1]) * count + np.maximum(edges[:, 0], edges[:, 1]), wanted)
        attribute = mesh.attributes.get("sharp_edge") or mesh.attributes.new("sharp_edge", "BOOLEAN", "EDGE")
        attribute.data.foreach_set("value", flags)
        mesh.update()
    return mesh


def _identity(item, record: MeshRecord, digest: str, slots: list[str]) -> None:
    """Stores on the object which record it came from, so the export can tell whether it was changed."""
    item["record_id"] = record.id
    item["record_name"] = record.name
    item["record_sha256"] = record.sha256 or record.digest()
    item["role"] = record.role
    item["group"] = record.group
    item["slots"] = json.dumps(slots)
    item["uv_space"] = record.uv_space
    item["mesh_digest"] = digest


def _properties(item, record: MeshRecord, stable_id: str) -> None:
    provenance = record.provenance
    item["stable_id"] = stable_id
    item["generated_type"] = record.type
    item["collides"] = record.collides
    item["source_kind"] = provenance.get("kind", "unknown")
    item["source_route_id"] = provenance.get("route_stable_id") or ""
    item["source_way_ids"] = json.dumps(provenance.get("source_way_ids", []))
    item["generator"] = "own"


def realize(record: MeshRecord, materials: Mapping[str, Any] | Callable[[str], Any], collection, *,
            uv_hook: Callable[[MeshRecord, Any], Any] | None = None) -> list:
    """The record as objects linked into `collection`: one, or one per instance, which then share a mesh."""
    import bpy
    from mathutils import Matrix

    mesh = mesh_of(record, materials, uv_hook, validate=False)
    digest = blender_mesh_digest(mesh)
    made = []
    if record.instances is None:
        item = bpy.data.objects.new(record.name, mesh)
        collection.objects.link(item)
        _properties(item, record, record.id)
        _identity(item, record, digest, record.materials)
        return [item]
    for number, transform in enumerate(record.instances):
        item = bpy.data.objects.new(f"{record.name}_{number}", mesh)
        collection.objects.link(item)
        _properties(item, record, f"{record.id}:{number}")
        _identity(item, record, digest, record.materials)
        item.matrix_world = Matrix([[float(value) for value in row] for row in transform])
        made.append(item)
    return made


def realize_objects(record: MeshRecord, materials: Mapping[str, Any] | Callable[[str], Any], collection) -> list:
    """A record of several objects (`objects_of`) as one Blender object each."""
    import bpy

    made = []
    for entry, part in objects_of(record):
        mesh = mesh_of(part, materials, validate=False)
        item = bpy.data.objects.new(part.name, mesh)
        collection.objects.link(item)
        item["stable_id"] = entry["id"]
        item["generated_type"] = record.type
        item["collides"] = record.collides
        _identity(item, record, blender_mesh_digest(mesh), part.materials)
        for key, value in entry["props"].items():
            item[key] = value
        made.append(item)
    return made


def realize_any(record: MeshRecord, materials: Mapping[str, Any] | Callable[[str], Any], collection) -> list:
    """The record as objects, whether it holds one or several: a house the user added is a record of one."""
    return (realize_objects if record.attributes.get("objects") else realize)(record, materials, collection)
