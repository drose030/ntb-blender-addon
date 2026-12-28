"""Writes a Blender scene back as a project.

An object that still matches its record passes the original record through unchanged; a changed one is rebuilt from its
mesh; an object without a record becomes a new one, `user:<uuid>`; a record without objects is dropped.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from ..project_format.folder_files import inside, same_or_nested
from ..project_format.materials import FLAT_DEFAULT, SECTION as MATERIALS, paths_of
from ..project_format.project import MeshRecord, Project, ProjectWriter, objects_of
from ..project_format.representation import ROAD_ADAPTER_TYPE, blender_mesh_digest, is_scaffolding
from .material_nodes import ENTRY_PROPERTY, LOOK_PROPERTY, look, was_changed

USER_ID = "user:"
USER_TYPE = "user_object"
USER_GROUP = "user"
USER_ROLE = "visual"
USER_IMAGES = "textures/user"
NAME_BYTES = 255
AUTO_SUFFIX = re.compile(r"\.\d{3}$")
# Object types Blender can turn into a mesh.
MESH_LIKE = ("FONT", "CURVE", "SURFACE", "META")
# The image files the game reads, by their first bytes.
IMAGE_KINDS = ((b"\x89PNG", ".png"), (b"\xff\xd8\xff", ".jpg"), (b"DDS ", ".dds"))
# What the user is told is not taken over.
CHANGED_MATERIAL = "changes to a material of the project (give the object a material of your own instead)"
LOST_IMAGE = "the image of a material, which could not be read (it has its colour)"
LOST_NODES = "nodes of a material beyond its base colour or one image as its base colour"
LOST_INSTANCES = "instances (realize them first)"
LOST_OBJECTS = "objects that are no mesh, text, curve, surface or metaball"


@dataclass
class MeshRead:
    """A Blender mesh as arrays, in the object's local space."""

    vertices: np.ndarray                 # (V, 3)
    face_sizes: np.ndarray               # (F,)
    face_vertices: np.ndarray            # (corners,)
    material_index: np.ndarray           # (F,)
    smooth: np.ndarray                   # (F,) bool
    loop_uv: np.ndarray | None           # (corners, 2), in texture tiles
    face_attributes: dict[str, np.ndarray] = field(default_factory=dict)  # by name, without the `ntb_` prefix
    sharp_edges: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), np.int32))
    materials: list[Any] = field(default_factory=list)  # per slot; None for an empty slot


NOTHING = MeshRead(np.zeros((0, 3)), np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, bool), None)


def mirrored(read: MeshRead) -> MeshRead:
    """The mesh with the corners of every face in the other order: a mirroring matrix turns the faces inside out."""
    sizes = read.face_sizes.astype(np.int64)
    starts = np.repeat(np.cumsum(sizes) - sizes, sizes)
    order = starts + (starts - np.arange(len(starts))) % np.repeat(sizes, sizes)
    return replace(read, face_vertices=read.face_vertices[order], loop_uv=None if read.loop_uv is None else read.loop_uv[order])


def read_mesh(mesh) -> MeshRead:
    count, corners, faces = len(mesh.vertices), len(mesh.loops), len(mesh.polygons)
    coordinates = np.empty(count * 3, np.float32)
    mesh.vertices.foreach_get("co", coordinates)
    vertex_of = np.empty(corners, np.int32)
    mesh.loops.foreach_get("vertex_index", vertex_of)
    sizes = np.empty(faces, np.int32)
    mesh.polygons.foreach_get("loop_total", sizes)
    material = np.empty(faces, np.int32)
    mesh.polygons.foreach_get("material_index", material)
    smooth = np.empty(faces, bool)
    mesh.polygons.foreach_get("use_smooth", smooth)
    uv = None
    layer = mesh.uv_layers.active or (mesh.uv_layers[0] if len(mesh.uv_layers) else None)
    if layer is not None:
        uv = np.empty(corners * 2, np.float32)
        layer.data.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2)
    attributes: dict[str, np.ndarray] = {}
    for attribute in mesh.attributes:
        if attribute.name.startswith("ntb_") and attribute.domain == "FACE":
            kind = {"BOOLEAN": bool, "FLOAT": np.float32, "INT": np.int32}.get(attribute.data_type)
            if kind is not None:
                values = np.empty(faces, kind)
                attribute.data.foreach_get("value", values)
                attributes[attribute.name[4:]] = values
    sharp = np.zeros((0, 2), np.int32)
    flag = mesh.attributes.get("sharp_edge")
    if flag is not None and len(mesh.edges):
        marked = np.empty(len(mesh.edges), bool)
        flag.data.foreach_get("value", marked)
        pairs = np.empty(len(mesh.edges) * 2, np.int32)
        mesh.edges.foreach_get("vertices", pairs)
        sharp = pairs.reshape(-1, 2)[marked]
    return MeshRead(coordinates.reshape(-1, 3).astype(np.float64), sizes, vertex_of, material, smooth, uv, attributes, sharp, list(mesh.materials))


def is_made(item) -> bool:
    """Whether the object's mesh is what Blender makes of its data: modifiers, shape keys, a text or a curve."""
    return item.type != "MESH" or len(item.modifiers) > 0 or item.data.shape_keys is not None


class Reader:
    """Reads the meshes and places of the objects to export.

    Blender evaluates only what the open scene shows, so an object in a hidden collection or in another scene has no
    modifiers and an old place. Those, and every object whose mesh is made, are evaluated in a temporary scene."""

    def __init__(self, items: Sequence[Any], scene: Any = None):
        self.items, self.scene = items, scene

    def __enter__(self) -> "Reader":
        self.edited, self.hidden, self.workshop, self.depsgraph = {}, [], None, None
        try:
            self._prepare()
        except BaseException:
            self.__exit__()
            raise
        return self

    def _prepare(self) -> None:
        import bpy

        # A mesh in Edit Mode shows its arrays only as a copy.
        for item in bpy.data.objects:
            if item.mode == "EDIT":
                item.update_from_editmode()
                if item.type == "MESH" and item.data not in self.edited:
                    self.edited[item.data] = item.data.copy()
        layer = self.scene.view_layers[0] if self.scene is not None else bpy.context.view_layer
        layer.update()
        shown = {item.original for item in layer.depsgraph.objects}
        self.apart = {item for item in self.items if item not in shown or is_made(item)}
        self.hidden = [item for item in self.apart if item.hide_viewport]
        if self.apart:
            self.workshop = bpy.data.scenes.new("NTB export")
            for item in self.hidden:
                item.hide_viewport = False
            for item in self.apart:
                self.workshop.collection.objects.link(item)
            self.workshop.frame_set((self.scene or bpy.context.scene).frame_current)
            self.workshop.view_layers[0].update()
            self.depsgraph = self.workshop.view_layers[0].depsgraph

    def __exit__(self, *_: Any) -> None:
        import bpy

        for mesh in self.edited.values():
            bpy.data.meshes.remove(mesh)
        if self.workshop is not None:
            self.depsgraph = None
            bpy.data.scenes.remove(self.workshop)
            for item in self.hidden:
                item.hide_viewport = True

    def data(self, item) -> Any:
        return self.edited.get(item.data, item.data)

    def digest_is_stored(self, item, sha256: str | None) -> bool:
        """Whether the mesh is as it was imported, and from this version of the record."""
        if is_made(item) or item.get("mesh_digest") is None or item.get("record_sha256") != sha256:
            return False
        return item["mesh_digest"] == blender_mesh_digest(self.data(item))

    def matrix(self, item) -> np.ndarray:
        return matrix_of(item.evaluated_get(self.depsgraph) if item in self.apart else item)

    def mesh(self, item) -> MeshRead:
        """The mesh the object stands for, with the materials the object itself gives its slots."""
        if is_made(item):
            evaluated = item.evaluated_get(self.depsgraph)
            mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=self.depsgraph)
            try:
                read = read_mesh(mesh) if mesh is not None else NOTHING
            finally:
                evaluated.to_mesh_clear()
            read = replace(read, materials=[material.original if material is not None else None for material in read.materials])
        else:
            read = read_mesh(self.data(item))
        materials = list(read.materials)
        for number, slot in enumerate(item.material_slots):
            if slot.link == "OBJECT":
                materials += [None] * (number + 1 - len(materials))
                materials[number] = slot.material
        return replace(read, materials=materials)

    def instancers(self) -> list[str]:
        """The objects that show copies of others (Geometry Nodes, particles, instanced collections)."""
        if self.depsgraph is None:
            return []
        # The parts of a text or a curve are listed too: the object itself, in its own place.
        return sorted({entry.parent.original.name for entry in self.depsgraph.object_instances if entry.is_instance and entry.parent is not None
                       and (entry.instance_object.original != entry.parent.original or entry.matrix_world != entry.parent.matrix_world)})


def _kind(data: bytes) -> str | None:
    return next((ending for start, ending in IMAGE_KINDS if data.startswith(start)), None)


def _image_file(image, folder: Path) -> tuple[bytes, str] | None:
    """An image as file content the game reads, and the file's ending: the file or packed file as it is, otherwise as
    Blender saves it. `folder` is for temporary files. None where Blender cannot save it."""
    import bpy

    if not image.is_dirty and image.source == "FILE":
        path = Path(bpy.path.abspath(image.filepath, library=image.library))
        data = bytes(image.packed_file.data) if image.packed_file else path.read_bytes() if path.is_file() else b""
        if _kind(data) is not None:
            return data, ".jpeg" if path.suffix.lower() == ".jpeg" and _kind(data) == ".jpg" else _kind(data)
    try:
        # `image.copy()` would drop what was painted.
        image.save(filepath=str(folder / "image"), save_copy=True)
        data = (folder / "image").read_bytes()
        if _kind(data) is None:
            copy = bpy.data.images.load(str(folder / "image"))
            try:
                len(copy.pixels)  # reads the file, which sets the format
                copy.file_format = "PNG"
                copy.save(filepath=str(folder / "image.png"))
            finally:
                bpy.data.images.remove(copy)
            data = (folder / "image.png").read_bytes()
        return (data, _kind(data)) if _kind(data) else None
    except (RuntimeError, OSError):
        return None


def user_entry(material, images: dict[str, bytes], lost: Callable[[str, str], None], table: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """The table entry of a material the user made: its base colour, or the one image that feeds it. `images` gets the
    image's content by its path in the project folder, `lost(reason, name)` is told what is not taken over. An unchanged
    copy of a material of the project gets that material's entry."""
    of = (table or {}).get(material.get(ENTRY_PROPERTY))
    if of is not None and material.get(LOOK_PROPERTY) == look(material) and not was_changed(material, of):
        return {**of, "name": material.name}
    colour = [float(value) for value in material.diffuse_color]
    found = None
    nodes = material.node_tree.nodes if material.node_tree else ()
    shader = next((node for node in nodes if node.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    if shader is not None:
        base = shader.inputs["Base Color"]
        colour = [float(value) for value in base.default_value]
        source = base.links[0].from_node if base.links else None
        if source is not None and source.bl_idname == "ShaderNodeTexImage" and source.image is not None:
            with tempfile.TemporaryDirectory(prefix="ntb_image_") as folder:
                found = _image_file(source.image, Path(folder))
            if found is None:
                lost(LOST_IMAGE, material.name)
        # An image that is moved or scaled, or feeds more than the colour, is taken as it is.
        if (source is not None and (source.bl_idname != "ShaderNodeTexImage" or source.inputs["Vector"].is_linked)) \
                or any(link.to_node == shader and link.to_socket != base for link in material.node_tree.links):
            lost(LOST_NODES, material.name)
    elif len(nodes):
        lost(LOST_NODES, material.name)
    entry: dict[str, Any] = {"name": material.name, "images": {"albedo": None, "normal": None}, "alpha": False, "colour": colour,
                             "properties": {}, "files": {}}
    if found is not None:
        data, ending = found
        sha = hashlib.sha256(data).hexdigest()
        path = f"{USER_IMAGES}/{re.sub(r'[^A-Za-z0-9]+', '_', material.name).strip('_') or 'material'}_{sha[:8]}{ending}"
        entry["images"]["albedo"] = path
        entry["files"][path] = {"user": material.name, "sha256": sha}
        images[path] = data
    return entry


class Slots:
    """Maps the scene's materials to the slot names of the project's table and collects the user's new materials."""

    def __init__(self, section: Mapping[str, Any], make_entry: Callable[[Any], dict[str, Any]], known: Callable[[Any, Mapping[str, Any]], None] | None = None):
        self.known, self.told = known, set()  # `known(material, entry)` is called once for each material of the project in use
        self.slots: dict[str, str | None] = dict(section["slots"])
        self.materials: dict[str, dict[str, Any]] = dict(section["materials"])
        self.make_entry = make_entry
        self.added: dict[str, dict[str, Any]] = {}
        self.added_slots: dict[str, str] = {}
        self.first_slot: dict[str, str] = {}
        for slot, name in self.slots.items():
            if name is not None:
                self.first_slot.setdefault(name, slot)

    def resolve(self, materials: Sequence[Any], stored: Sequence[str] | None) -> list[str]:
        """The slot name of each material; `stored` are the names the object was imported with, in order."""
        names = []
        for number, material in enumerate(materials):
            slot = stored[number] if stored is not None and number < len(stored) else None
            if material is None:
                names.append(slot if slot is not None and self.slots.get(slot) is None else self._user_default())
            elif slot is not None and self.slots.get(slot) == material.name:
                self._tell(material)
                names.append(slot)
            elif material.name in self.first_slot:
                self._tell(material)
                names.append(self.first_slot[material.name])
            else:
                names.append(self._user(material))
        return names

    def _tell(self, material) -> None:
        if self.known is not None and material.name not in self.told and material.name not in self.added:
            self.told.add(material.name)
            self.known(material, self.materials[material.name])

    def _user(self, material) -> str:
        if material.name in self.added_slots:
            return self.added_slots[material.name]
        slot = material.name if material.name not in self.slots else f"user_{material.name}"
        self.added_slots[material.name] = slot
        self.slots[slot] = material.name
        self.materials[material.name] = self.added[material.name] = self.make_entry(material)
        self.first_slot.setdefault(material.name, slot)
        return slot

    def _user_default(self) -> str:
        if "user_default" not in self.slots:
            self.slots["user_default"] = "user_default"
            self.materials["user_default"] = self.added["user_default"] = {
                "name": "user_default", "images": {"albedo": None, "normal": None}, "alpha": False, "colour": list(FLAT_DEFAULT),
                "properties": {}, "files": {}}
        return "user_default"

    def span(self, slot: str) -> tuple[float, float]:
        entry = self.materials.get(self.slots.get(slot) or "")
        span = entry.get("span_m") if entry else None
        return (float(span[0]), float(span[1])) if span else (1.0, 1.0)

    def section(self) -> dict[str, Any]:
        return {"slots": dict(sorted(self.slots.items())), "materials": dict(sorted(self.materials.items()))}


def _same(a: np.ndarray | None, b: np.ndarray | None, tolerance: float = 0.0) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if a.shape != b.shape:
        return False
    return bool(np.allclose(a, b, rtol=1e-6, atol=tolerance)) if tolerance else bool(np.array_equal(a, b))


def expected_smooth(record: MeshRecord) -> np.ndarray:
    return record.face_smooth if record.shade == "per_face" else np.full(record.faces, record.shade == "smooth")


def spans_of(slot_names: Sequence[str], slots: Slots) -> np.ndarray:
    return np.array([slots.span(slot) for slot in slot_names], dtype=np.float64).reshape(-1, 2)


def tile_uv(record: MeshRecord, slots: Slots) -> np.ndarray | None:
    """The UVs as the importer put them on the mesh, in texture tiles."""
    if record.loop_uv is None or record.uv_space != "metre":
        return record.loop_uv
    return (record.loop_uv.copy() / spans_of(record.materials, slots)[np.repeat(record.face_material, record.face_sizes)]).astype(np.float32)


def unchanged_arrays(read: MeshRead, slot_names: Sequence[str], record: MeshRecord, slots: Slots) -> bool:
    """Whether materials, shading, UVs, face attributes and sharp edges are still the record's. The mesh digest covers
    only vertices and faces."""
    if list(slot_names) != record.materials or not _same(read.material_index, record.face_material):
        return False
    if not _same(read.smooth, expected_smooth(record)) or not _same(read.loop_uv, tile_uv(record, slots), 1e-6):
        return False
    attributes = {key: value for key, value in record.face_attributes.items() if key != "object"}
    if set(attributes) != set(read.face_attributes) or any(not _same(read.face_attributes[key], value.astype(read.face_attributes[key].dtype)) for key, value in attributes.items()):
        return False
    old = record.sharp_edges if record.sharp_edges is not None else np.zeros((0, 2), np.int32)
    return {tuple(sorted(pair)) for pair in old.tolist()} == {tuple(sorted(pair)) for pair in read.sharp_edges.tolist()}


def shade_of(smooth: np.ndarray, original: MeshRecord | None) -> tuple[str, np.ndarray | None]:
    if original is not None and original.shade == "per_face":
        return "per_face", smooth
    if original is not None and not len(smooth):
        return original.shade, None
    if len(smooth) and smooth.all():
        return "smooth", None
    if not len(smooth) or not smooth.any():
        return "flat", None
    return "per_face", smooth


def world_vertices(read: MeshRead, matrix: np.ndarray | None) -> np.ndarray:
    if matrix is None or np.allclose(matrix, np.eye(4), rtol=0.0, atol=1e-7):
        return read.vertices.copy()
    return read.vertices @ matrix[:3, :3].T + matrix[:3, 3]


def record_from_read(read: MeshRead, slot_names: Sequence[str], slots: Slots, *, id: str, name: str, type: str, role: str, group: str,
                     collides: bool, uv_space: str, original: MeshRecord | None = None, matrix: np.ndarray | None = None,
                     instances: np.ndarray | None = None, provenance: Mapping[str, Any] | None = None,
                     attributes: Mapping[str, Any] | None = None) -> MeshRecord:
    """The record of a mesh read from the scene. `matrix` (object to world) is applied to the vertices; an instanced
    record keeps them local."""
    if instances is None and matrix is not None and np.linalg.det(matrix[:3, :3]) < 0:
        read = mirrored(read)
    names = list(slot_names)
    face_material = np.minimum(read.material_index, max(len(names) - 1, 0)) if names else read.material_index
    if not names and len(read.face_sizes):
        names = [slots.resolve([None], None)[0]]
        face_material = np.zeros(len(read.face_sizes), np.int32)
    uv = None
    if read.loop_uv is not None:
        uv = read.loop_uv.astype(np.float64)
        if uv_space == "metre":
            uv = uv * spans_of(names, slots)[np.repeat(face_material, read.face_sizes)]
    shade, smooth = shade_of(read.smooth, original)
    face_attributes = {key: value.astype(original.face_attributes[key].dtype) if original is not None and key in original.face_attributes else value
                       for key, value in read.face_attributes.items()}
    return MeshRecord(
        id=id, name=name, type=type, role=role, group=group, collides=collides, vertices=world_vertices(read, None if instances is not None else matrix),
        face_sizes=read.face_sizes, face_vertices=read.face_vertices, face_material=face_material, materials=names, loop_uv=uv, uv_space=uv_space,
        shade=shade, face_smooth=smooth, sharp_edges=read.sharp_edges if len(read.sharp_edges) else None, face_attributes=face_attributes,
        instances=instances, provenance=dict(provenance or {}), attributes=dict(attributes or {}))


def assemble_objects(original: MeshRecord, pieces: Sequence[tuple[dict[str, Any], MeshRecord]]) -> MeshRecord:
    """One record of several objects from its (table entry, part) pairs."""
    materials = list(original.materials)
    entries, vertices, sizes, corners, face_material, uvs, owners = [], [], [], [], [], [], []
    offset = 0
    for number, (entry, part) in enumerate(pieces):
        indices = []
        for name in part.materials:
            if name not in materials:
                materials.append(name)
            indices.append(materials.index(name))
        entries.append({**entry, "vertices": int(len(part.vertices)), "slots": indices})
        vertices.append(part.vertices)
        sizes.append(part.face_sizes)
        corners.append(part.face_vertices + offset)
        face_material.append(np.asarray(indices, np.int32)[part.face_material] if len(part.face_material) else part.face_material)
        uvs.append(part.loop_uv if part.loop_uv is not None else np.zeros((len(part.face_vertices), 2), np.float32))
        owners.append(np.full(part.faces, number, original.face_attributes["object"].dtype))
        offset += len(part.vertices)
    join = lambda arrays, shape, dtype: np.concatenate(arrays) if arrays else np.zeros(shape, dtype)  # noqa: E731
    return MeshRecord(
        id=original.id, name=original.name, type=original.type, role=original.role, group=original.group, collides=original.collides,
        vertices=join(vertices, (0, 3), np.float64), face_sizes=join(sizes, 0, np.int32), face_vertices=join(corners, 0, np.int32),
        face_material=join(face_material, 0, np.int32), materials=materials,
        loop_uv=join(uvs, (0, 2), np.float32) if original.loop_uv is not None else None, uv_space=original.uv_space, shade="flat",
        face_attributes={"object": join(owners, 0, np.int32)}, provenance=original.provenance,
        attributes={**original.attributes, "objects": entries})


def _plain(value: Any) -> Any:
    if hasattr(value, "to_list"):
        return value.to_list()
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return value


def _truthy(value: Any) -> bool:
    """A custom property as a flag; a typed "0" or "false" is false."""
    return value.strip().lower() in ("1", "true", "yes") if isinstance(value, str) else bool(value)


def _stored_slots(item) -> list[str] | None:
    try:
        return list(json.loads(item["slots"]))
    except (KeyError, TypeError, ValueError):
        return None


def name_matches(actual: str, expected: str) -> bool:
    """Whether an object still has its record's name, allowing for Blender's shortening and `.001` suffix."""
    cut = expected.encode("utf-8")[:NAME_BYTES].decode("utf-8", "ignore")
    return actual == cut or (AUTO_SUFFIX.search(actual) is not None and actual[:-4] == cut)


def kept_name(actual: str, expected: str) -> str:
    return expected if name_matches(actual, expected) else actual


def matrix_of(item) -> np.ndarray:
    return np.array([[float(value) for value in row] for row in item.matrix_world], dtype=np.float64)


@dataclass
class Export:
    """What `export_scene` did, as record ids."""

    passed: list[str] = field(default_factory=list)       # unchanged, the original file
    rebuilt: list[str] = field(default_factory=list)      # made again from the objects
    dropped: list[str] = field(default_factory=list)      # no object left
    carried: list[str] = field(default_factory=list)      # never had an object, the original file
    new: list[str] = field(default_factory=list)          # objects the user added
    added_materials: list[str] = field(default_factory=list)
    lost: dict[str, list[str]] = field(default_factory=dict)  # not taken over: the reason, and the materials or objects
    reference: dict[str, Any] = field(default_factory=dict)
    forced: bool = False

    def lose(self, reason: str, name: str) -> None:
        names = self.lost.setdefault(reason, [])
        if name not in names:
            names.append(name)

    def summary(self) -> dict[str, Any]:
        return {"forced": self.forced, "passed": len(self.passed), "rebuilt": len(self.rebuilt), "dropped": len(self.dropped), "carried": len(self.carried), "new": len(self.new),
                "added_materials": self.added_materials, "not_taken_over": self.lost, "project": self.reference}


def _flagged(item, key: str) -> bool:
    return bool(item.get(key)) or any(collection.get(key) for collection in item.users_collection)


def exportable(item) -> bool:
    """Whether the export takes the object: a mesh that is neither scaffolding nor a reference."""
    return item.type in ("MESH", *MESH_LIKE) and _is_track(item)


def _is_track(item) -> bool:
    if item.get("record_id") is not None:
        return True
    if item.get("generated_type") == ROAD_ADAPTER_TYPE:
        return False
    names = [collection.name for collection in item.users_collection]
    return not is_scaffolding(item.hide_render, item.get("export_role")) and "Source Reference" not in names and not _flagged(item, "reference_only")


def _instance_number(stable_id: str, record_id: str) -> int | None:
    head, _, tail = stable_id.rpartition(":")
    return int(tail) if head == record_id and tail.isdigit() else None


def names_an_object_of(source: Project, record_id: str, stable_id: str) -> bool:
    """Whether `stable_id` is one of the objects the record makes."""
    row = source.rows[record_id]
    if "objects" in row:
        # `object_ids` is cached; `get` would load the whole record for every object.
        return stable_id in source.object_ids(record_id)
    if "instances" in row:
        return _instance_number(stable_id, record_id) is not None
    return stable_id == record_id


def export_scene(out_run: Path, source: Project, objects: Iterable | None = None, *, forced: bool = False,
                 source_run: Path | None = None, carry: Iterable[str] = (), scene: Any = None) -> Export:
    """Writes `<out_run>/project/` from the objects of a scene imported from `source`.

    `forced` rebuilds every object from its mesh. `source_run` is where the material images are copied from. `carry` are
    ids of records that never had an object and are passed through. `scene` is the scene of the objects, by default the
    open one. Raises where no object belongs to a record of `source`.
    """
    import bpy

    out_run = Path(out_run)
    refuse_source_folder(out_run, source.directory.parent)
    if (out_run / "project").exists():
        raise ValueError(f"{out_run} holds a project already; choose another folder")
    given = list(bpy.data.objects if objects is None else objects)
    items = [item for item in given if exportable(item)]
    if len(source) and not any(item.get("record_id") in source.rows for item in items):
        raise RuntimeError("No object of this scene belongs to the project: the scene was not imported from it, or by a very old version. "
                           "Import the project again")
    result = Export(forced=forced)
    images: dict[str, bytes] = {}
    table = source.section(MATERIALS)

    def known(material, entry) -> None:
        if was_changed(material, entry):
            result.lose(CHANGED_MATERIAL, material.name)

    slots = Slots(table, lambda material: user_entry(material, images, result.lose, table["materials"]), known)
    by_record: dict[str, list] = {}
    fresh: list = []
    taken: set[str] = set()
    # Copies (`x.001`) come last, so the original keeps the record's identity.
    for item in sorted(items, key=lambda entry: (AUTO_SUFFIX.search(entry.name) is not None, entry.name)):
        record_id, stable_id = item.get("record_id"), item.get("stable_id")
        if record_id in source.rows and stable_id is not None and stable_id not in taken and names_an_object_of(source, record_id, stable_id):
            taken.add(stable_id)
            by_record.setdefault(record_id, []).append(item)
        else:
            fresh.append(item)
    others = [item for item in given if not exportable(item) and _is_track(item)]
    showing = [item for item in others if item.type == "EMPTY" and item.instance_type != "NONE"]
    for item in others:
        if item.type not in ("EMPTY", "CAMERA", "SPEAKER", "ARMATURE", "LATTICE", "MESH", *MESH_LIKE):
            result.lose(LOST_OBJECTS, item.name)
    carried = set(carry)
    writer = ProjectWriter(out_run)
    with Reader([*items, *showing], scene) as reader:
        for record_id, found in by_record.items():
            if "instances" in source.rows[record_id]:
                by_record[record_id], apart = _alike(found, source.rows[record_id]["sha256"], reader)
                fresh.extend(apart)
        for row in source.index["records"]:
            found = by_record.get(row["id"])
            if not found:
                if row["id"] in carried:
                    writer.add(source.get(row["id"]))
                    result.carried.append(row["id"])
                else:
                    result.dropped.append(row["id"])
                continue
            original = source.get(row["id"])
            record, same = _record_of(original, found, slots, forced, reader)
            writer.add(record)
            (result.passed if same else result.rebuilt).append(row["id"])
        for item in fresh:
            record = _new_record(item, slots, reader)
            if record is None:
                continue
            writer.add(record)
            result.new.append(record.id)
        for name in reader.instancers():
            result.lose(LOST_INSTANCES, name)
    for name, section in source.index["sections"].items():
        if name == MATERIALS:
            continue
        if isinstance(section, dict) and "file" in section and "sha256" in section:
            writer.attach(name, source.attachment(name), **{key: value for key, value in section.items() if key not in ("file", "sha256")})
        else:
            writer.section(name, section)
    writer.section(MATERIALS, slots.section())
    result.added_materials = sorted(slots.added)
    result.reference = writer.finish()
    for path, data in images.items():
        target = inside(out_run, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    if source_run is not None:
        carry_images(Path(source_run), out_run, slots.section())
    return result


def refuse_source_folder(out_run: Path, source_run: Path) -> None:
    if same_or_nested(out_run, source_run):
        raise ValueError(f"the new project is written beside the one it was read from, never over it, into it or around it: choose a folder apart from {source_run}")


def _alike(found: list, sha256: str, reader: Reader) -> tuple[list, list]:
    """The instances of a record that share its mesh and materials, and those the user gave their own."""
    def key(item):
        return (item.data, len(item.modifiers) > 0 and item.name, tuple(slot.material for slot in item.material_slots))

    kept = key(next((item for item in found if reader.digest_is_stored(item, sha256)), found[0]))
    return [item for item in found if key(item) == kept], [item for item in found if key(item) != kept]


def carry_images(source_run: Path, out_run: Path, section: Mapping[str, Any]) -> list[str]:
    """Copies the images the table names into the new folder and returns the paths that were not found."""
    missing = []
    for entry in section["materials"].values():
        for path in paths_of(entry):
            target = inside(out_run, path)
            if target.is_file():
                continue
            if inside(source_run, path).is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(inside(source_run, path), target)
            else:
                missing.append(path)
    return missing


def _record_of(original: MeshRecord, found: list, slots: Slots, forced: bool, reader: Reader) -> tuple[MeshRecord, bool]:
    """The record of these objects, and whether it is the unchanged original."""
    if original.attributes.get("objects"):
        return _of_parts(original, found, slots, forced, reader)
    if original.instances is not None:
        return _of_instances(original, found, slots, forced, reader)
    item = found[0]
    stored = _stored_slots(item)
    read = reader.mesh(item)
    names = slots.resolve(read.materials, stored)
    if not forced and reader.digest_is_stored(item, original.sha256) and name_matches(item.name, original.name) \
            and np.allclose(reader.matrix(item), np.eye(4), rtol=0.0, atol=1e-6) and unchanged_arrays(read, names, original, slots):
        return original, True
    return record_from_read(
        read, names, slots, id=original.id, name=kept_name(item.name, original.name), type=original.type, role=original.role, group=original.group,
        collides=original.collides, uv_space=original.uv_space, original=original, matrix=reader.matrix(item), provenance=original.provenance,
        attributes=original.attributes), False


def _of_instances(original: MeshRecord, found: list, slots: Slots, forced: bool, reader: Reader) -> tuple[MeshRecord, bool]:
    numbered = sorted(((number, item) for item in found if (number := _instance_number(item["stable_id"], original.id)) is not None),
                      key=lambda pair: pair[0])
    if not numbered:
        raise ValueError(f"no object of {original.id!r} names its instance")
    first = numbered[0][1]
    read = reader.mesh(first)
    names = slots.resolve(read.materials, _stored_slots(first))
    transforms = np.array([reader.matrix(item) for _, item in numbered])
    if not forced and len(numbered) == len(original.instances) and all(
            number == place and reader.digest_is_stored(item, original.sha256) and name_matches(item.name, f"{original.name}_{number}")
            for place, (number, item) in enumerate(numbered)) \
            and np.allclose(transforms, original.instances.astype(np.float32).astype(np.float64), rtol=1e-5, atol=1e-4) \
            and unchanged_arrays(read, names, original, slots):
        return original, True
    return record_from_read(
        read, names, slots, id=original.id, name=original.name, type=original.type, role=original.role, group=original.group,
        collides=original.collides, uv_space=original.uv_space, original=original, instances=transforms, provenance=original.provenance,
        attributes=original.attributes), False


def _of_parts(original: MeshRecord, found: list, slots: Slots, forced: bool, reader: Reader) -> tuple[MeshRecord, bool]:
    by_id = {item["stable_id"]: item for item in found}
    pieces, whole = [], not forced and all(entry["id"] in by_id for entry in original.attributes["objects"])
    for entry, part in objects_of(original):
        item = by_id.get(entry["id"])
        if item is None:
            continue
        read = reader.mesh(item)
        names = slots.resolve(read.materials, _stored_slots(item))
        same = not forced and reader.digest_is_stored(item, original.sha256) and name_matches(item.name, part.name) \
            and np.allclose(reader.matrix(item), np.eye(4), rtol=0.0, atol=1e-6) and unchanged_arrays(read, names, part, slots)
        whole = whole and same
        if same:
            pieces.append((entry, part))
            continue
        props = {key: _plain(item[key]) if key in item.keys() else value for key, value in entry["props"].items()}
        pieces.append(({**entry, "props": props, "name": kept_name(item.name, part.name)},
                       record_from_read(read, names, slots, id=entry["id"], name=kept_name(item.name, part.name), type=original.type, role=original.role,
                                        group=original.group, collides=original.collides, uv_space=original.uv_space, original=part,
                                        matrix=reader.matrix(item))))
    if whole:
        return original, True
    return assemble_objects(original, pieces), False


def _new_record(item, slots: Slots, reader: Reader) -> MeshRecord | None:
    """The record of an object the user added; None for a curve or text without faces, such as a path."""
    read = reader.mesh(item)
    if item.type != "MESH" and not len(read.face_sizes):
        return None
    names = slots.resolve(read.materials, None)
    return record_from_read(
        read, names, slots, id=f"{USER_ID}{uuid.uuid4().hex}", name=item.name, type=str(item.get("generated_type") or USER_TYPE),
        role="excluded" if _flagged(item, "exclude_from_game_export") else str(item.get("role") or USER_ROLE), group=str(item.get("group") or USER_GROUP), collides=_truthy(item.get("collides", False)),
        uv_space="tile", matrix=reader.matrix(item), provenance={"kind": "user"})


def compare(before: Project, after: Project) -> dict[str, Any]:
    """Compares two projects record by record."""
    ids_before, ids_after = [row["id"] for row in before.index["records"]], [row["id"] for row in after.index["records"]]
    common = [record_id for record_id in ids_before if record_id in after]
    out: dict[str, Any] = {"records_before": len(ids_before), "records_after": len(ids_after), "only_before": sorted(set(ids_before) - set(ids_after)),
                           "only_after": sorted(set(ids_after) - set(ids_before)), "common": len(common), "same_faces": 0, "same_vertex_count": 0,
                           "same_materials_per_face": 0, "same_instances": 0, "same_shade_and_uv": 0, "identical_bytes": 0, "max_vertex_deviation_m": 0.0,
                           "worst_record": None, "different": [], "shade_or_uv_differs": []}
    for record_id in common:
        a, b = before.get(record_id), after.get(record_id)
        if a.digest() == b.digest():
            out["identical_bytes"] += 1
        same_faces = a.faces == b.faces and (a.face_sizes == b.face_sizes).all() and (a.face_vertices == b.face_vertices).all()
        out["same_faces"] += int(same_faces)
        out["same_vertex_count"] += int(len(a.vertices) == len(b.vertices))
        out["same_materials_per_face"] += int(a.faces == b.faces and [a.materials[i] for i in a.face_material] == [b.materials[i] for i in b.face_material])
        out["same_instances"] += int((a.instances is None) == (b.instances is None) and (a.instances is None or len(a.instances) == len(b.instances)))
        uv_same = (a.loop_uv is None) == (b.loop_uv is None) and (a.loop_uv is None or (a.loop_uv.shape == b.loop_uv.shape and np.allclose(a.loop_uv, b.loop_uv, rtol=1e-6, atol=1e-5)))
        out["same_shade_and_uv"] += int(a.shade == b.shade and uv_same)
        if not (a.shade == b.shade and uv_same):
            out["shade_or_uv_differs"].append(f"{record_id}: shade {a.shade}->{b.shade}, uv same {uv_same}")
        if len(a.vertices) == len(b.vertices) and len(a.vertices):
            deviation = float(np.abs(a.vertices - b.vertices).max())
            if deviation > out["max_vertex_deviation_m"]:
                out["max_vertex_deviation_m"], out["worst_record"] = deviation, record_id
        if not (same_faces and len(a.vertices) == len(b.vertices)):
            out["different"].append(record_id)
    return out
