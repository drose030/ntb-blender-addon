"""Writes the KN5 from the project's records, reads it back and checks it.

It gives the objects the names the game's physics looks for: `1ROAD_`, `1GRASS_`, `1WALL_` and so on.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, NamedTuple, Sequence

import numpy as np

from . import kn5 as kn5_format
from . import kn5_materials, materials as material_read, mesh_triangles, textures
from . import ai_line, export_evidence, tunnel_reverb
from .export_evidence import Evidence
from .folder_files import read_json
from .inspection_layouts import SPAWN_KEYS, SPAWN_NODES, layouts_of_points
from .package_settings import package_settings, track_id_of
from .project import MeshRecord, Project, objects_of
from .representation import (BUILDING_TYPES, GRAVEL_MATERIAL, RACE_CURB_SLOT, SHOULDER_SLOT, EXPORT_PHYSICAL_COLLECTION, EXPORT_VISUAL_COLLECTION, ROAD_COVERED_TYPES, ROAD_PHYSICAL_EXPORT_NAME,
                             ROAD_PHYSICAL_TYPES, collides_in_game, export_collection_of, hidden_in_review, is_drawn, is_exported, mesh_digest)

# Metres; buildings are joined by squares of this size, one object per square.
BUILDING_TILE_M = 200.0
BALLAST_EXPORT_NAME = "1BALLAST_gravel"
BALLAST_STABLE_ID = "railway-ballast:gravel"
RACE_CURB_EXPORT_NAME = "1KERB_race"
RACE_CURB_STABLE_ID = "race-curbs:own"
SHOULDER_EXPORT_NAME = "1GRAVEL_shoulder"
SHOULDER_STABLE_ID = "road-shoulder:own"
LEAFY_TYPES = kn5_materials.LEAFY_TYPES
# Textures converted at the same time.
CONDITIONING_WORKERS = 8
# Blender's limit for an object's name.
BLENDER_NAME_BYTES = 255


@dataclass
class Piece:
    """One object of the export: a record, a part of one, or one instance."""

    name: str
    stable_id: str
    type: str
    role: str
    collides: bool | None  # None: decided by the type
    record: MeshRecord
    matrix: np.ndarray | None = None
    faces: np.ndarray | None = None  # the faces of the record this object keeps; None for all
    export_name: str = ""
    # Whether Blender repaired the mesh, so that the same faces must be dropped here.
    validated: bool = True

    @property
    def collection(self) -> str:
        return export_collection_of(self.role) or EXPORT_VISUAL_COLLECTION

    @property
    def renderable(self) -> bool:
        """Whether the game draws the object."""
        return is_drawn(self.role)

    @property
    def review_hide_render(self) -> bool:
        return hidden_in_review(self.role)


def blender_name(name: str) -> str:
    """The name Blender gives an object: at most `BLENDER_NAME_BYTES` bytes."""
    return name.encode("utf-8")[:BLENDER_NAME_BYTES].decode("utf-8", "ignore")


class Names:
    """Unique object names as Blender makes them: `name.001`."""

    def __init__(self) -> None:
        self.used: set[str] = set()

    def take(self, name: str) -> str:
        name = blender_name(name)
        if name in self.used:
            number = 1
            while True:
                suffix = f".{number:03d}"
                candidate = blender_name(name[:BLENDER_NAME_BYTES - len(suffix)]) + suffix
                if candidate not in self.used:
                    name = candidate
                    break
                number += 1
        self.used.add(name)
        return name


def collision_name(prefix: str, stable_id: str, index: int) -> str:
    """A name with a physics prefix, no longer than Blender allows."""
    token = re.sub(r"[^A-Za-z0-9]+", "_", stable_id).strip("_")[:40]
    return f"{prefix}{index:04d}_{token}"


def _piece(record: MeshRecord, name: str, stable_id: str, names: Names, matrix: np.ndarray | None = None) -> Piece:
    return Piece(name=names.take(name), stable_id=stable_id, type=record.type, role=record.role, collides=record.collides, record=record, matrix=matrix)


def pieces(project: Project) -> list[Piece]:
    """The objects of the project. Records that are not exported or have no face make none."""
    names = Names()
    out: list[Piece] = []
    for row in project.index["records"]:
        if not is_exported(row["role"]):
            continue
        if not row["faces"]:
            continue
        record = project.get(row["id"])
        if record.attributes.get("objects"):
            for entry, part in objects_of(record):
                piece = _piece(part, part.name, entry["id"], names)
                piece.validated = False
                out.append(piece)
        elif record.instances is not None:
            for number, transform in enumerate(record.instances):
                # Blender stores matrices in single precision.
                out.append(_piece(record, f"{record.name}_{number}", f"{record.id}:{number}", names,
                                  np.asarray(transform, dtype=np.float32).astype(np.float64)))
        else:
            out.append(_piece(record, record.name, record.id, names))
    return out


def split_ballast(items: list[Piece], table: material_read.Table) -> list[Piece]:
    """Moves the road's gravel faces into an object for the BALLAST surface."""
    out: list[Piece] = []
    for item in items:
        out.append(item)
        if item.type not in ROAD_PHYSICAL_TYPES or item.role != "physical_visual":
            continue
        slots = [index for index, slot in enumerate(item.record.materials) if table.slots.get(slot) == GRAVEL_MATERIAL]
        gravel = np.isin(item.record.face_material, slots) if slots else np.zeros(item.record.faces, bool)
        if not gravel.any():
            continue
        item.faces = np.flatnonzero(~gravel)
        ballast = Piece(name=BALLAST_EXPORT_NAME, stable_id=BALLAST_STABLE_ID, type="railway_ballast", role=item.role, collides=None, record=item.record,
                        faces=np.flatnonzero(gravel))
        out.append(ballast)
    return out


def split_race_curbs(items: list[Piece]) -> list[Piece]:
    """Moves the road's race curbs into an object for the KERB surface."""
    return _split_slot(items, RACE_CURB_SLOT, RACE_CURB_EXPORT_NAME, RACE_CURB_STABLE_ID, "race_curb")


def split_shoulders(items: list[Piece]) -> list[Piece]:
    """Moves the road's gravel shoulder into an object for the GRAVEL surface."""
    return _split_slot(items, SHOULDER_SLOT, SHOULDER_EXPORT_NAME, SHOULDER_STABLE_ID, "road_shoulder")


def _split_slot(items: list[Piece], slot: str, name: str, stable_id: str, type_: str) -> list[Piece]:
    out: list[Piece] = []
    for item in items:
        out.append(item)
        if item.type not in ROAD_PHYSICAL_TYPES or item.role != "physical_visual" or slot not in item.record.materials:
            continue
        chosen = np.isin(item.record.face_material, [item.record.materials.index(slot)])
        faces = np.arange(item.record.faces) if item.faces is None else item.faces
        if not chosen[faces].any():
            continue
        item.faces = faces[~chosen[faces]]
        out.append(Piece(name=name, stable_id=stable_id, type=type_, role=item.role, collides=None, record=item.record, faces=faces[chosen[faces]]))
    return out


def in_export_order(items: list[Piece]) -> list[Piece]:
    """Physical objects before visual ones, each by name; the wall numbers follow this order."""
    collections = {EXPORT_PHYSICAL_COLLECTION: 0, EXPORT_VISUAL_COLLECTION: 1}
    split = (BALLAST_STABLE_ID, RACE_CURB_STABLE_ID, SHOULDER_STABLE_ID)
    ordinary = [item for item in items if item.stable_id not in split]
    later = [item for item in items if item.stable_id in split]
    ordinary.sort(key=lambda item: (collections[item.collection], item.name.encode("utf-8").lower()))
    last = {collection: [item for item in later if item.collection == collection] for collection in collections}
    out: list[Piece] = []
    for collection in collections:
        out.extend(item for item in ordinary if item.collection == collection)
        out.extend(last[collection])
    return out


def name_for_export(items: list[Piece], plan: Mapping[str, Any]) -> int:
    """Gives every object its name in the KN5 and returns the number of colliding ones."""
    prefix = plan.get("building_collision_prefix", "1WALL_")
    count = 0
    for item in items:
        item.export_name = item.name
        if collides_in_game(item.collides, item.type, bool(plan.get("building_collision"))):
            count += 1
            item.export_name = collision_name(prefix, str(item.stable_id or item.name), count)
        if item.type in ROAD_PHYSICAL_TYPES and item.role == "physical_visual":
            item.export_name = ROAD_PHYSICAL_EXPORT_NAME
    return count


def mesh_object(item: Piece, table: material_read.Table) -> kn5_format.MeshObject:
    """One object for the KN5 writer: triangles in the world with a normal and a UV per corner."""
    record = item.record
    slot_names = [table.slots.get(slot) for slot in record.materials]
    sizes_all = record.face_sizes.astype(np.int64)
    starts_all = np.cumsum(sizes_all) - sizes_all
    keep = np.ones(len(sizes_all), bool)
    if item.validated:
        keep &= mesh_triangles.drop_repeating_faces(sizes_all, record.face_vertices, len(record.vertices))
    if item.faces is not None:
        only = np.zeros(len(sizes_all), bool)
        only[item.faces] = True
        keep &= only
    faces = np.flatnonzero(keep)
    sizes = sizes_all[faces]
    corners = np.repeat(starts_all[faces] - (np.cumsum(sizes) - sizes), sizes) + np.arange(int(sizes.sum()))
    corner_vertex = record.face_vertices[corners].astype(np.int64)
    face_material = record.face_material[faces].astype(np.int64)
    # Blender stores vertices in single precision.
    local = record.vertices.astype(np.float32).astype(np.float64)
    matrix = np.eye(4) if item.matrix is None else item.matrix
    positions = local @ matrix[:3, :3].T + matrix[:3, 3]
    if record.shade == "per_face":
        smooth = record.face_smooth[faces]
    else:
        smooth = np.full(len(faces), record.shade == "smooth")
    whole = bool(len(sizes) and sizes.max() > 4)
    triangles, owner = mesh_triangles.triangulate(local, sizes, corner_vertex, beauty=whole)
    if whole:
        # As in Blender, a mesh with a face of more than four corners is triangulated before its normals are taken.
        sizes, corners = np.full(len(triangles), 3, dtype=np.int64), corners[triangles].ravel()
        corner_vertex, smooth, face_material = corner_vertex[triangles].ravel(), smooth[owner], face_material[owner]
        triangles, owner = np.arange(len(corners)).reshape(-1, 3), np.arange(len(sizes))
    normals_local = mesh_triangles.corner_normals(local, sizes, corner_vertex, smooth, record.sharp_edges)
    normals = normals_local @ np.linalg.inv(matrix[:3, :3])
    if record.loop_uv is not None:
        uv = record.loop_uv[corners].astype(np.float64)
        if record.uv_space == "metre":
            spans = np.array([table.span(slot) for slot in record.materials], dtype=np.float64).reshape(-1, 2)
            uv = uv / spans[np.repeat(face_material, sizes)]
        uv = uv.astype(np.float32).astype(np.float64)
    else:
        uv = (local[corner_vertex][:, :2] * 0.1).astype(np.float32).astype(np.float64)
    if np.linalg.det(matrix[:3, :3]) < 0:
        triangles = triangles[:, ::-1]  # a mirrored object: its faces would look inwards
    used = np.unique(face_material[owner]) if len(owner) else []
    for index in np.asarray(used).tolist():
        if slot_names[index] is None:
            raise RuntimeError(f"Material slot {index} for object '{item.name}' has no material assigned")
    # "" for a slot without a material.
    blended = bool(slot_names) and all(name is not None and "ntb_blend" in (table.materials[name].get("properties") or {}) for name in slot_names)
    return kn5_format.MeshObject(
        name=item.export_name, positions=positions, triangles=corner_vertex[triangles],
        normals=normals[triangles], uvs=uv[triangles], materials=face_material[owner], material_names=[name or "" for name in slot_names],
        flags=kn5_format.Flags(visible=item.renderable, renderable=item.renderable, cast_shadows=not blended, transparent=blended))


class Conditioner:
    """Converts each source texture once per size limit."""

    def __init__(self, conditioned_directory: Path):
        self.directory = conditioned_directory
        self.converter = textures.find_converter()
        self.records: list[dict] = []
        self.by_source: dict[tuple[Path, int], dict] = {}

    def _make(self, source: Path, maximum_size: int) -> dict:
        if self.converter is None:
            plan = textures.conditioning_plan(source.name, textures.read_header(source), maximum_size=maximum_size)
            if plan["action"] != "convert":
                return {"action": "kept", "file": source.name, "reason": plan["reason"]}
            return {"action": "skipped", "file": source.name, "message": "no image tool on this host"}
        directory = self.directory if maximum_size == textures.DEFAULT_MAXIMUM_SIZE else self.directory / f"{maximum_size}px"
        record = textures.condition_texture(source, directory, tool=self.converter, maximum_size=maximum_size)
        if maximum_size != textures.DEFAULT_MAXIMUM_SIZE:
            record = {**record, "file": f"{maximum_size}px/{record['file']}"}
        return record

    def prefetch(self, jobs: list[tuple[Path, int]]) -> None:
        """Converts several textures at a time; the records keep the order of `jobs`."""
        from concurrent.futures import ThreadPoolExecutor
        import os

        wanted = [job for job in dict.fromkeys(jobs) if job not in self.by_source]
        with ThreadPoolExecutor(max(1, min(CONDITIONING_WORKERS, os.cpu_count() or 1))) as pool:
            made = list(pool.map(lambda job: self._make(*job), wanted))
        for job, record in zip(wanted, made):
            self.records.append(record)
            self.by_source[job] = record

    def record(self, source: Path, maximum_size: int = textures.DEFAULT_MAXIMUM_SIZE) -> dict:
        key = (source, maximum_size)
        if key not in self.by_source:
            record = self._make(source, maximum_size)
            self.records.append(record)
            self.by_source[key] = record
        return self.by_source[key]

    def path(self, source: Path, maximum_size: int = textures.DEFAULT_MAXIMUM_SIZE) -> Path:
        """The file to embed for `source`."""
        record = self.record(source, maximum_size)
        return Path(record["path"]) if record["action"] == "converted" else source

    def summary(self) -> dict:
        return textures.summarize(self.records, self.converter)


def colour_texture(entry: Mapping[str, Any], texture_directory: Path, file_name: str | None = None) -> Path:
    """A 2x2 PNG of the material's colour: every material needs a txDiffuse."""
    texture_directory.mkdir(parents=True, exist_ok=True)
    path = texture_directory / (file_name or kn5_materials.colour_texture_name(entry["name"]))
    colour = [min(255, max(0, int(np.float32(value) * np.float32(255.0) + np.float32(0.5)))) for value in material_read.colour_of(entry)]
    path.write_bytes(textures.flat_png(colour))
    return path


def materials_of(objects: list[kn5_format.MeshObject], kinds: Mapping[str, str], table: material_read.Table, run_directory: Path,
                 texture_directory: Path):
    """The KN5 materials of everything the objects wear."""
    carriers: dict[str, list[dict]] = {}
    for item in objects:
        record = {"name": item.name, "generated_type": kinds.get(item.name)}
        for index in np.unique(item.materials).tolist():
            carriers.setdefault(item.material_names[index], []).append(record)
    conditioner = Conditioner(texture_directory / "conditioned")
    materials, images, material_report, tree_shaders = [], {}, {}, {}
    chosen_all, jobs = [], []
    colour_names = kn5_materials.colour_texture_names(carriers)
    for name in sorted(carriers):
        entry = table.materials[name]
        description = {**material_read.description(entry, run_directory), "carriers": carriers[name]}
        colour = None
        if not description["images"]:
            colour = str(colour_texture(entry, texture_directory, colour_names[name]))
        chosen = kn5_materials.choose(description, colour)
        for slot, source in chosen.samplers.items():
            if not Path(source).is_file():
                raise RuntimeError(f"Material {name}: texture {source} is not a file on disk")
            if source != colour:
                jobs.append((Path(source), textures.TREE_MAXIMUM_SIZE if chosen.shader == "ksTree" else textures.DEFAULT_MAXIMUM_SIZE))
        chosen_all.append((name, chosen, colour))
    conditioner.prefetch(jobs)
    for name, chosen, colour in chosen_all:
        for slot, source in list(chosen.samplers.items()):
            cap = textures.TREE_MAXIMUM_SIZE if chosen.shader == "ksTree" else textures.DEFAULT_MAXIMUM_SIZE
            embedded = conditioner.path(Path(source), cap) if source != colour else Path(source)
            chosen.samplers[slot] = str(embedded)
            images[str(embedded)] = embedded.read_bytes()
        materials.append(chosen)
        material_report[name] = {
            "shader": chosen.shader, "slots": sorted(chosen.samplers), "alpha_tested": chosen.alpha_tested,
            "image_textures": [Path(path).name for path in chosen.samplers.values()], "textured": True,
        }
        if chosen.shader == "ksTree":
            tree_shaders[name] = {"texture": Path(chosen.samplers["txDiffuse"]).name, "alpha_tested": chosen.alpha_tested,
                                  "properties": sorted(item.name for item in chosen.properties)}
    return materials, images, {"materials": material_report, "material_validation": {"rules": "kn5_materials", "source": "the project's material table"},
                               "vegetation_shaders": tree_shaders, "texture_conditioning": conditioner.summary()}


def building_groups(objects, export_objects, tile_m: float = BUILDING_TILE_M):
    """Joins the buildings' parts by square, collision prefix and flags.

    Returns the objects and, per joined part, the name of the object it went into.
    """
    kinds = {item["name"]: item["generated_type"] for item in export_objects}
    kept, groups = [], {}
    for mesh in objects:
        if kinds.get(mesh.name) not in BUILDING_TYPES or not len(mesh.triangles):
            kept.append(mesh)
            continue
        prefix = re.match(r"^(\d+[A-Z]+_)?", mesh.name).group(0)
        low, high = mesh.positions.min(axis=0), mesh.positions.max(axis=0)
        tile = np.floor((low[:2] + high[:2]) / 2.0 / tile_m).astype(int)
        key = (prefix, mesh.flags.visible, mesh.flags.renderable, mesh.flags.transparent, int(tile[0]), int(tile[1]))
        groups.setdefault(key, []).append(mesh)
    merged_into = {}
    for key in sorted(groups):
        prefix, visible, renderable, transparent, x, y = key
        flags = "" if visible and renderable else "_hidden" if not visible and not renderable else f"_v{int(visible)}r{int(renderable)}"
        flags += "_blended" if transparent else ""
        name = f"{prefix}BUILDINGS_{x}_{y}{flags}"
        kept.append(kn5_format.joined(name, groups[key], groups[key][0].flags))
        merged_into.update({mesh.name: name for mesh in groups[key]})
    return kept, merged_into


def triangles_by_name(mesh_nodes) -> dict[str, int]:
    """Triangles per mesh name; the writer splits a large mesh into several nodes of one name."""
    counts: dict[str, int] = {}
    for node in mesh_nodes:
        counts[node["name"]] = counts.get(node["name"], 0) + len(node["indices"]) // 3
    return counts


def collapsed_atlas_uvs(objects) -> list[str]:
    """Objects whose UVs on a building texture have no area. Must run before the buildings are joined."""
    collapsed = []
    for mesh in objects:
        for index, name in enumerate(mesh.material_names):
            rows = np.flatnonzero(np.asarray(mesh.materials) == index)
            if len(rows) and name.startswith(kn5_materials.ATLAS_PREFIXES):
                if min(np.ptp(np.asarray(mesh.uvs)[rows].reshape(-1, 2), axis=0)) <= 1e-6:
                    collapsed.append(f"{mesh.name}:{name}")
    return collapsed


# Metres; calibrated in the game (see `kn5.spread`).
ASPHALT_SPREAD_M = 1000.0


def native_road_readback(kn5, asphalt_name):
    """The exported asphalt in the world and the findings on its UVs. `kn5` is what `kn5.read` returns."""
    checks = {"uv_ranges": {}, "errors": []}
    world_vertices, asphalt_faces = [], []
    matrices = kn5_format.world_matrices(kn5["nodes"])
    for index, node in enumerate(kn5["nodes"]):
        if node["type"] != kn5_format.MESH_NODE or not node["name"].startswith(("1ROAD", "1GRASS")):
            continue
        material = kn5["materials"][node["material"]]["name"]
        uv_range = np.ptp(node["uvs"], axis=0).tolist()
        checks["uv_ranges"][node["name"] + ":" + material] = uv_range
        if min(uv_range) <= 1e-6:
            checks["errors"].append(f"{node['name']}: collapsed exported UVs")
        if node["name"].startswith("1ROAD") and kn5_materials.wears_asphalt(material, asphalt_name):
            offset = len(world_vertices)
            matrix = matrices[index]
            positions = node["positions"].astype(np.float64) @ matrix[:3, :3] + matrix[3, :3]
            world_vertices.extend(positions.tolist())
            # The indices are 16 bits per node, but not in the joined mesh.
            asphalt_faces.extend((node["indices"].astype(np.int64).reshape(-1, 3) + offset).tolist())
    return world_vertices, asphalt_faces, checks


def spawn_matrix(location, yaw: float = 0.0) -> np.ndarray:
    """World matrix of an empty turned `yaw` radians about z, in Blender's single precision."""
    cosine, sine = np.cos(np.float32(yaw)), np.sin(np.float32(yaw))
    matrix = np.array([[cosine, -sine, 0.0, location[0]], [sine, cosine, 0.0, location[1]], [0.0, 0.0, 1.0, location[2]], [0.0, 0.0, 0.0, 1.0]])
    return matrix.astype(np.float32).astype(np.float64)


def road_digest(record: MeshRecord) -> str:
    """The digest that ties the collision evidence to the road."""
    from .representation import record_mesh_digest

    return record_mesh_digest(record)


class CollisionChecks(NamedTuple):
    """The checks of the NTB build, which the add-on does not have."""

    fit_spawn: Callable[[Path, Evidence, Mapping[str, Any]], Mapping[str, Any]]    # (run, evidence, spawn) -> spawn
    # (vertices, asphalt faces, spawn) -> findings
    spawn_footprints: Callable[[np.ndarray, np.ndarray, Mapping[str, Any]], dict]


def folder_plan(run_directory: Path, evidence: Evidence, project: Project, checks: CollisionChecks | None = None, *, layouts: bool = False,
                points: Sequence[Mapping[str, Any]] | None = None) -> dict:
    """The package plan of a folder that holds only a project.

    The spawn is the one the last export used, else the project's own. `layouts` keeps the planned inspection layouts,
    which moves the default spawn nodes out of the big KN5.
    """
    request_path = Path(run_directory) / "build_request.json"
    request = read_json(request_path) if request_path.is_file() else {}
    track_id = track_id_of(request)
    settings = package_settings((request.get("profile") or {}).get("ac_package"))
    checked = evidence.collision_checked and checks is not None
    spawn = evidence.spawn
    if spawn is None:
        spawn = project.section("spawn")
        if spawn is None:
            raise RuntimeError("The project has no section spawn; build the project again with NTB")
        if checked:
            spawn = checks.fit_spawn(Path(run_directory), evidence, spawn)
    plan = {"schema_version": 1, "geometry_hash": evidence.geometry_hash, "track": {"track_id": track_id}, "kn5_file": f"{track_id}.kn5",
            "track_directory": f"content/tracks/{track_id}", "kn5_writer": settings["kn5_writer"], "spawn": dict(spawn),
            "inspection_layouts": layouts_of_points(ai_line.layout_points(request.get("inspection_points"), request, run_directory) if points is None else points,
                                                    evidence.inspection_layouts) if layouts else [], "building_collision": bool(settings["building_collision"]), "building_collision_prefix": "1WALL_",
            "pitboxes": int(settings["pitboxes"])}
    if checked:
        plan["native_physics"] = dict(evidence.contract)
    return plan


def export_folder(run_directory: Path, *, require_collision_contract: bool = True, checks: CollisionChecks | None = None,
                  accept_blocking: bool = False, layouts: bool = False, points: Sequence[Mapping[str, Any]] | None = None) -> dict:
    """Writes the KN5 of a folder and returns the validation.

    Without `checks` the export needs `require_collision_contract=False`, and the validation says that it is unchecked.
    `accept_blocking` writes the KN5 although the build's report rejected the geometry.
    """
    run_directory = Path(run_directory)
    project = Project.open(run_directory)
    evidence = folder_evidence(run_directory, project, require_collision_contract=require_collision_contract, checks=checks)
    return export(run_directory, folder_plan(run_directory, evidence, project, checks, layouts=layouts, points=points), evidence, checks, accept_blocking=accept_blocking)


def folder_evidence(run_directory: Path, project: Project, *, require_collision_contract: bool = True, checks: CollisionChecks | None = None) -> Evidence:
    """The folder's evidence, reduced to what holds without the collision checks where they cannot be run."""
    evidence = export_evidence.load(run_directory)
    if evidence is None or not evidence.collision_checked or checks is None:
        if require_collision_contract:
            raise RuntimeError("The folder carries no collision-contract evidence (export_evidence.json) that can be checked here; export it with the collision contract "
                               "unchecked, or build it with NTB")
        # The scene may have been edited, so nothing that ties the evidence to the build's road is kept.
        evidence = Evidence(geometry_hash=project.records_hash, blocking=evidence.blocking if evidence else (), road_material=evidence.road_material if evidence else None,
                            spawn=evidence.spawn if evidence else None, inspection_layouts=evidence.inspection_layouts if evidence else None)
    return evidence


def export(run_directory: Path, plan: dict, evidence: Evidence, checks: CollisionChecks | None = None, *,
           accept_blocking: bool = False) -> dict:
    """Writes the KN5, reads it back and returns the validation; what failed is in its `errors`."""
    clock = {"started": time.perf_counter(), "laps": {}}

    def lap(name: str) -> None:
        now = time.perf_counter()
        clock["laps"][name] = round(now - clock.get("last", clock["started"]), 2)
        clock["last"] = now

    if plan.get("kn5_writer") != "own":
        raise RuntimeError("The package plan names no KN5 writer of this version; export again")
    if plan.get("geometry_hash") != evidence.geometry_hash:
        raise RuntimeError("Package plan does not match the current report geometry")
    if evidence.blocking and not accept_blocking:
        raise RuntimeError("Geometry report contains blocking errors")
    blocking_accepted = bool(evidence.blocking) and accept_blocking
    project = Project.open(run_directory)
    if project.section("layers") is None:
        raise RuntimeError("The project has no section layers (it was built by an older version of NTB); build the project again with NTB")
    table = material_read.Table.of(project)
    problems = table.verify(run_directory)
    lap("project")

    items = split_shoulders(split_race_curbs(split_ballast(pieces(project), table)))
    native_physics = plan.get("native_physics")
    if native_physics and not evidence.road_material:
        raise RuntimeError("The export evidence names no road material, but the plan carries a collision contract")
    if native_physics:
        road = next((item for item in items if item.type in ROAD_PHYSICAL_TYPES and item.role == "physical_visual"), None)
        if road is None:
            raise RuntimeError("Native evaluated road is not the physical and visible surface")
        if road_digest(road.record) != native_physics["road_mesh_sha256"]:
            raise RuntimeError("Native collision evidence does not match the project's road")
    items = in_export_order(items)
    collision_count = name_for_export(items, plan)
    if not items:
        raise RuntimeError("The project contains no explicitly included mesh")
    if native_physics:
        if any(item.type in ROAD_COVERED_TYPES for item in items):
            raise RuntimeError("Neutral comparison roads must not accompany native collision")
        if not any(item.export_name.startswith("1GRASS_") for item in items):
            raise RuntimeError("Native ground has no grass collision prefix")
    export_objects = [{
        "name": item.export_name, "review_name": item.name, "stable_id": item.stable_id, "generated_type": item.type, "export_role": item.role,
        "export_collection": item.collection, "renderable": item.renderable, "review_hide_render": item.review_hide_render,
        "materials": [table.slots[slot] for slot in item.record.materials if table.slots.get(slot) is not None],
    } for item in items]
    lap("objects")

    texture_directory = run_directory / "ac_export/textures"
    texture_directory.mkdir(parents=True, exist_ok=True)
    own_objects = [mesh_object(item, table) for item in sorted(items, key=lambda entry: entry.export_name)]
    kinds = {item["name"]: item["generated_type"] for item in export_objects}
    lap("meshes")
    own_materials, own_images, material_result = materials_of(own_objects, kinds, table, run_directory, texture_directory)
    for material in own_materials:
        if evidence.road_material and kn5_materials.wears_asphalt(material.name, evidence.road_material):
            material.spread_m = ASPHALT_SPREAD_M
    lap("materials")
    collapsed_parts = collapsed_atlas_uvs(own_objects)
    part_triangles = {mesh.name: len(mesh.triangles) for mesh in own_objects}
    own_objects, merged_into = building_groups(own_objects, export_objects)

    spawn = plan["spawn"]
    empties: list[kn5_format.Empty] = []
    # So that no layout loads two nodes of one name.
    nodes_apart = any(entry.get("status") == "planned" for entry in plan.get("inspection_layouts") or [])
    if not nodes_apart:
        empties = [kn5_format.Empty(name, spawn_matrix(spawn[key]["location"], spawn[key]["yaw_rad"]))
                   for name, key in zip(SPAWN_NODES, SPAWN_KEYS)]
        for timing_index, line in enumerate(spawn["timing"]):
            empties.append(kn5_format.Empty(f"AC_TIME_{timing_index}_L", spawn_matrix(line["left"])))
            empties.append(kn5_format.Empty(f"AC_TIME_{timing_index}_R", spawn_matrix(line["right"])))
    # In the big KN5, which every layout loads.
    empties.extend(kn5_format.Empty(anchor["node"], spawn_matrix(anchor["position"])) for anchor in tunnel_reverb.of_project(project))
    track_directory = run_directory / "ac_export" / plan["track_directory"]
    track_directory.mkdir(parents=True, exist_ok=True)
    kn5_path = track_directory / plan["kn5_file"]
    started = time.perf_counter()
    with kn5_path.open("wb") as output:
        result = kn5_format.write(output, own_materials, own_images, own_objects, empties)
    writer_report = {**result.__dict__, "empty_objects": result.empty_objects[:50]}
    write_seconds = round(time.perf_counter() - started, 2)
    lap("write")

    found = read_back(kn5_path, plan, evidence, export_objects, merged_into, part_triangles, collapsed_parts, spawn, nodes_apart, checks)
    lap("read_back")
    errors = found.pop("errors")
    errors.extend(f"material table: {problem}" for problem in problems)
    validation = {
        "schema_version": 2,
        "geometry_hash": evidence.geometry_hash,
        # A reader of this file alone must see that blocking findings were accepted.
        "status": ("export_unchecked" if blocking_accepted else "export_validated") if not errors else "failed",
        "geometry_checked": not blocking_accepted,
        "blocking_accepted": blocking_accepted,
        "export_validated": not errors,
        "kn5_writer": "own",
        "kn5_write_seconds": write_seconds,
        "kn5_writer_report": writer_report,
        "texture_strategy": "textures with a mipmap chain are embedded as they are; everything else is rewritten as a power-of-two DDS with a full chain; plain materials as generated 2x2 colour textures",
        "material_validation": material_result["material_validation"],
        "material_files": {"checked": sum(len(entry["files"]) for entry in table.materials.values()), "problems": problems},
        "materials": material_result["materials"],
        "building_appearance_uv": found["building_appearance_uv"],
        "vegetation_shaders": material_result["vegetation_shaders"],
        "texture_conditioning": material_result["texture_conditioning"],
        "export_source": "the project's records and material table; no Blender, no scene.json, no report.json",
        "collision_contract_checked": bool(native_physics),
        "export_membership_source": "the record's role in the project (physical, visual, physical_visual); review visibility is ignored",
        "export_objects": found["export_map"],
        "building_collision_objects": collision_count,
        "generator_input_visual_exported": any(item["generated_type"] in ROAD_PHYSICAL_TYPES for item in export_objects),
        "kn5_file": str(kn5_path.relative_to(run_directory)),
        "kn5_bytes": kn5_path.stat().st_size,
        "mesh_nodes": found["mesh_nodes"],
        "triangles": found["triangles"],
        "materials_count": found["materials_count"],
        "textures": found["textures"],
        "spawn_check": found["spawn_check"],
        "native_readback": found["native_readback"],
        "errors": errors,
        "limitations": ["No AI line in the KN5 (a racing line is a file of the package)", "No game launch or driving test", "Junction surfaces are geometry-validated but not game-tested"],
        "seconds": {**clock["laps"], "total": round(time.perf_counter() - clock["started"], 2)},
    }
    (run_directory / "kn5_validation.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return validation


def read_back(kn5_path: Path, plan: dict, evidence: Evidence, export_objects: list[dict], merged_into: dict[str, str],
              part_triangles: dict[str, int], collapsed_parts: list[str], spawn: dict, nodes_apart: bool, checks: CollisionChecks | None = None) -> dict:
    """Reads the KN5 again and checks it against the plan: `errors` and facts for the validation."""
    kn5 = kn5_format.read(kn5_path)
    nodes = kn5["nodes"]
    mesh_nodes = [node for node in nodes if node["type"] == kn5_format.MESH_NODE]
    errors: list[str] = []
    appearance_uv = {"mesh_nodes": 0, "minimum_range": [None, None], "collapsed": []}
    for node in mesh_nodes:
        for values in (node["positions"], node["normals"], node["uvs"], node["tangents"]):
            if not np.isfinite(values).all():
                errors.append(f"{node['name']}: non-finite vertex data")
        if node["indices"].size and int(node["indices"].max()) >= len(node["positions"]):
            errors.append(f"{node['name']}: index outside vertex array")
        if len(node["positions"]) > 65536:
            errors.append(f"{node['name']}: 16-bit vertex limit exceeded")
        if node["material"] >= len(kn5["materials"]):
            errors.append(f"{node['name']}: invalid material reference")
        elif kn5["materials"][node["material"]]["name"].startswith(kn5_materials.ATLAS_PREFIXES):
            appearance_uv["mesh_nodes"] += 1
            uv_range = np.ptp(node["uvs"], axis=0)
            appearance_uv["minimum_range"] = [
                min(previous, float(current)) if previous is not None else float(current)
                for previous, current in zip(appearance_uv["minimum_range"], uv_range)
            ]
            if min(uv_range) <= 1e-6:
                appearance_uv["collapsed"].append(node["name"])
                errors.append(f"{node['name']}: collapsed building appearance UVs")
    for part in collapsed_parts:
        appearance_uv["collapsed"].append(part)
        errors.append(f"{part}: collapsed building appearance UVs")
    node_names = {node["name"] for node in nodes}
    required = set(SPAWN_NODES) | {
        f"AC_TIME_{index}_{side}" for index in range(len(spawn["timing"])) for side in ["L", "R"]
    }
    missing = [] if nodes_apart else sorted(required - node_names)
    if missing:
        errors.append("Missing timing or spawn nodes: " + ", ".join(missing))
    if not any(node["name"].startswith("1ROAD") for node in mesh_nodes):
        errors.append("No physical 1ROAD mesh in KN5")
    native_readback = None
    if plan.get("native_physics"):
        if checks is None:
            raise RuntimeError("The plan carries a collision contract, and no checks were handed in to verify it")
        asphalt_name = evidence.road_material
        world_vertices, asphalt_faces, native_readback = native_road_readback(kn5, asphalt_name)
        native_readback.update({"spawn_footprint_samples": 0, "maximum_spawn_height_delta_m": 0.0})
        if not asphalt_faces:
            native_readback["errors"].append("No native physical asphalt triangles in KN5")
        else:
            found = checks.spawn_footprints(world_vertices, asphalt_faces, spawn)
            native_readback.update({key: found[key] for key in ("spawn_footprint_samples", "maximum_spawn_height_delta_m")})
            native_readback["errors"].extend(found["errors"])
        errors.extend(native_readback["errors"])
    if not kn5["textures"]:
        errors.append("No embedded textures in KN5")
    texture_names = {texture["name"] for texture in kn5["textures"]}
    for material in kn5["materials"]:
        if not any(sampler["name"] == "txDiffuse" and sampler["texture"] in texture_names for sampler in material["samplers"]):
            errors.append(f"Material {material['name']} has no embedded txDiffuse texture")
    # Every object must be in the KN5 with its render flag.
    nodes_by_name = {node["name"]: node for node in mesh_nodes}
    node_triangles = triangles_by_name(mesh_nodes)
    export_map = []
    for item in export_objects:
        written = merged_into.get(item["name"], item["name"])
        node = nodes_by_name.get(written)
        if node is None:
            matching = [name for name in nodes_by_name if name.startswith(written)]
            node = nodes_by_name[matching[0]] if matching else None
        exported = node is not None
        kn5_renderable = bool(node["renderable"]) if node is not None else None
        if not exported:
            errors.append(f"{item['name']}: explicitly included object is missing from the KN5")
        elif kn5_renderable != item["renderable"]:
            errors.append(f"{item['name']}: KN5 renderable flag {kn5_renderable} differs from intended {item['renderable']}")
        export_map.append({**item, "kn5_node": node["name"] if node is not None else None, "kn5_renderable": kn5_renderable,
                           "kn5_triangles": part_triangles[item["name"]] if item["name"] in merged_into
                           else node_triangles[node["name"]] if node is not None else 0})
    generator_input_visual = next((item for item in export_objects if item["generated_type"] in ROAD_PHYSICAL_TYPES), None)
    if generator_input_visual is not None and not generator_input_visual["renderable"]:
        errors.append("Evaluated road surface is included but not renderable")
    written_names = {item["name"] for item in export_objects} | set(merged_into.values())
    unexpected = sorted(name for name in nodes_by_name if not any(name.startswith(written) for written in written_names))
    if unexpected:
        errors.append("KN5 contains meshes outside the explicit export membership: " + ", ".join(unexpected))

    # The spawn nodes must carry the planned position and heading.
    spawn_check = {}
    for node_name, marker_key in zip(SPAWN_NODES, SPAWN_KEYS):
        node = next((candidate for candidate in nodes if candidate["name"] == node_name), None)
        if nodes_apart and node is not None:
            errors.append(f"{node_name} is in the big KN5 although the layouts' spawn nodes are apart")
        if node is None or node["type"] != kn5_format.TRANSFORM_NODE:
            continue
        matrix = np.array(node["matrix"]).reshape(4, 4).T
        forward = matrix[:3, 2]
        position = matrix[:3, 3]
        expected_forward = np.array(spawn[marker_key]["heading_ac"])
        expected_position = np.array(spawn[marker_key]["location_ac"])
        spawn_check[node_name] = {"forward_ac": forward.tolist(), "position_ac": position.tolist()}
        if float(np.dot(forward, expected_forward)) < 0.99:
            errors.append(f"{node_name} does not face the planned heading in exported coordinates")
        if float(np.abs(position - expected_position).max()) > 0.02:
            errors.append(f"{node_name} position differs from the planned Blender X/Y/Z to AC X/Z/-Y conversion")
    return {
        "errors": errors, "building_appearance_uv": appearance_uv, "export_map": export_map, "mesh_nodes": len(mesh_nodes),
        "triangles": sum(len(node["indices"]) // 3 for node in mesh_nodes), "materials_count": len(kn5["materials"]),
        "textures": [{"name": texture["name"], "bytes": len(texture["data"])} for texture in kn5["textures"]],
        "spawn_check": spawn_check, "native_readback": native_readback,
    }
