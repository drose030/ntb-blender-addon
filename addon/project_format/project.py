"""The project: a folder with one record per finished mesh (`.npz`) and an index, `project.json`, with their checksums.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator
import hashlib
import json
import os
import re
import shutil

import numpy as np

from .folder_files import DAMAGE, damaged, inside, read_json

FORMAT = "ntb-project"
# Raise it when an older reader would misread the format; a new optional key does not need it.
VERSION = 2
DIRECTORY = "project"
INDEX_FILE = "project.json"
REBUILD = "build the project again with NTB"

SHADES = ("flat", "smooth", "per_face")
UV_SPACES = ("tile", "metre")
# What the export does with a record: it collides, it is drawn, both, or it is left out.
ROLES = ("physical", "visual", "physical_visual", "excluded")


class ProjectError(ValueError):
    """The project is missing, of another version, or was changed after it was written."""


@dataclass
class MeshRecord:
    """One finished mesh.

    `vertices` are in the world in Blender's axes (x east, y north, z up), or local where `instances` holds one matrix
    per object. Faces are polygons: `face_sizes[i]` corners of `face_vertices`, counter-clockwise from the front.
    `face_material[i]` indexes `materials`, the slot names. `loop_uv` has one pair per corner: in texture tiles, or in
    metres where `uv_space` is `metre`. `shade` is `flat`, `smooth` or `per_face` (then see `face_smooth`);
    `sharp_edges` are vertex pairs.
    """

    id: str
    name: str
    type: str
    role: str
    group: str
    vertices: np.ndarray
    face_sizes: np.ndarray
    face_vertices: np.ndarray
    face_material: np.ndarray
    materials: list[str]
    loop_uv: np.ndarray | None = None
    uv_space: str = "tile"
    shade: str = "flat"
    face_smooth: np.ndarray | None = None
    sharp_edges: np.ndarray | None = None
    face_attributes: dict[str, np.ndarray] = field(default_factory=dict)
    instances: np.ndarray | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
    attributes: dict[str, Any] = field(default_factory=dict)
    # Whether the car collides with it. Independent of `role`: a tunnel's shell is `visual` and collides.
    collides: bool = False
    # Set by the reader from the index; not part of the record's content.
    sha256: str | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=np.float64).reshape(-1, 3)
        self.face_sizes = np.asarray(self.face_sizes, dtype=np.int32).reshape(-1)
        self.face_vertices = np.asarray(self.face_vertices, dtype=np.int32).reshape(-1)
        self.face_material = np.asarray(self.face_material, dtype=np.int32).reshape(-1)
        self.materials = [str(name) for name in self.materials]
        self.collides = bool(self.collides)
        if self.loop_uv is not None:
            self.loop_uv = np.asarray(self.loop_uv, dtype=np.float32).reshape(-1, 2)
        if self.face_smooth is not None:
            self.face_smooth = np.asarray(self.face_smooth, dtype=bool).reshape(-1)
        if self.sharp_edges is not None:
            self.sharp_edges = np.asarray(self.sharp_edges, dtype=np.int32).reshape(-1, 2)
        if self.instances is not None:
            self.instances = np.asarray(self.instances, dtype=np.float64).reshape(-1, 4, 4)
        self.check()

    @property
    def faces(self) -> int:
        return int(len(self.face_sizes))

    @property
    def triangles(self) -> int:
        return int((self.face_sizes - 2).clip(0).sum())

    def check(self) -> None:
        """Raises where the arrays do not agree."""
        what = f"record {self.id!r}"
        if not self.id or not self.name:
            raise ProjectError("a record needs an id and a name")
        if self.role not in ROLES:
            raise ProjectError(f"{what}: role {self.role!r} is not one of {ROLES}")
        if self.shade not in SHADES or self.uv_space not in UV_SPACES:
            raise ProjectError(f"{what}: shade {self.shade!r} or uv_space {self.uv_space!r} is not known")
        faces, corners = len(self.face_sizes), int(self.face_sizes.sum())
        if len(self.face_vertices) != corners:
            raise ProjectError(f"{what}: {len(self.face_vertices)} face corners, the face sizes add up to {corners}")
        if len(self.face_material) != faces:
            raise ProjectError(f"{what}: {len(self.face_material)} face materials for {faces} faces")
        if corners and (self.face_vertices.min() < 0 or self.face_vertices.max() >= len(self.vertices)):
            raise ProjectError(f"{what}: a face names a vertex that does not exist")
        if faces and (int(self.face_sizes.min()) < 3):
            raise ProjectError(f"{what}: a face has fewer than three corners")
        if faces and (self.face_material.min() < 0 or self.face_material.max() >= len(self.materials)):
            raise ProjectError(f"{what}: a face names a material slot that does not exist")
        if self.loop_uv is not None and len(self.loop_uv) != corners:
            raise ProjectError(f"{what}: {len(self.loop_uv)} UVs for {corners} face corners")
        if (self.shade == "per_face") != (self.face_smooth is not None):
            raise ProjectError(f"{what}: face_smooth is given exactly when shade is per_face")
        if self.face_smooth is not None and len(self.face_smooth) != faces:
            raise ProjectError(f"{what}: {len(self.face_smooth)} smooth flags for {faces} faces")
        for key, values in self.face_attributes.items():
            if len(values) != faces:
                raise ProjectError(f"{what}: face attribute {key!r} has {len(values)} values for {faces} faces")
        if self.instances is not None and not len(self.instances):
            raise ProjectError(f"{what}: instances is given and empty")

    def arrays(self) -> dict[str, np.ndarray]:
        out = {"vertices": self.vertices, "face_sizes": self.face_sizes, "face_vertices": self.face_vertices,
               "face_material": self.face_material}
        for key in ("loop_uv", "face_smooth", "sharp_edges", "instances"):
            if getattr(self, key) is not None:
                out[key] = getattr(self, key)
        for key, values in self.face_attributes.items():
            out["attr_" + key] = np.asarray(values)
        return out

    def meta(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "type": self.type, "role": self.role, "group": self.group,
                "materials": self.materials, "uv_space": self.uv_space, "shade": self.shade, "collides": self.collides,
                "provenance": self.provenance, "attributes": self.attributes}

    def digest(self) -> str:
        """The hash of the record's content."""
        h = hashlib.sha256()
        h.update(json.dumps(self.meta(), sort_keys=True, ensure_ascii=False).encode())
        for key, values in sorted(self.arrays().items()):
            values = np.ascontiguousarray(values)
            h.update(f"{key}:{values.dtype.str}:{values.shape}".encode())
            h.update(values.tobytes())
        return h.hexdigest()

    @classmethod
    def from_stored(cls, arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> "MeshRecord":
        return cls(
            id=meta["id"], name=meta["name"], type=meta["type"], role=meta["role"], group=meta["group"],
            vertices=arrays["vertices"], face_sizes=arrays["face_sizes"], face_vertices=arrays["face_vertices"],
            face_material=arrays["face_material"], materials=meta["materials"], loop_uv=arrays.get("loop_uv"),
            uv_space=meta["uv_space"], shade=meta["shade"], face_smooth=arrays.get("face_smooth"),
            sharp_edges=arrays.get("sharp_edges"), instances=arrays.get("instances"),
            face_attributes={key[5:]: value for key, value in arrays.items() if key.startswith("attr_")},
            provenance=meta.get("provenance") or {}, attributes=meta.get("attributes") or {}, collides=bool(meta["collides"]))

    def corner_triangles(self) -> tuple[np.ndarray, np.ndarray]:
        """The faces as triangles: corners (T, 3), indices into `face_vertices` and `loop_uv`, and the face of each."""
        from .mesh_triangles import triangulate
        return triangulate(np.asarray(self.vertices, np.float64), self.face_sizes, np.asarray(self.face_vertices, np.int64))

    def fan_triangles(self) -> tuple[np.ndarray, np.ndarray]:
        """The faces as fans from their first corner; wrong for concave faces, where `corner_triangles` is needed."""
        starts = np.concatenate([[0], np.cumsum(self.face_sizes)[:-1]]) if self.faces else np.zeros(0, np.int64)
        triangles, owners = [], []
        for extra in range(1, int(self.face_sizes.max()) - 1 if self.faces else 0):
            has = self.face_sizes > extra + 1
            first = starts[has]
            triangles.append(np.stack([self.face_vertices[first], self.face_vertices[first + extra],
                                       self.face_vertices[first + extra + 1]], 1))
            owners.append(np.nonzero(has)[0])
        if not triangles:
            return np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
        return np.concatenate(triangles).astype(np.int64), np.concatenate(owners)


def triangles_record(*, id: str, name: str, type: str, role: str, group: str, vertices, triangles, materials: list[str],
                     face_material=None, shade: str = "flat", **more: Any) -> MeshRecord:
    """A record of a plain triangle mesh (T, 3)."""
    triangles = np.asarray(triangles, dtype=np.int32).reshape(-1, 3)
    return MeshRecord(id=id, name=name, type=type, role=role, group=group, vertices=vertices,
                      face_sizes=np.full(len(triangles), 3, dtype=np.int32), face_vertices=triangles.reshape(-1),
                      face_material=np.zeros(len(triangles), dtype=np.int32) if face_material is None else face_material,
                      materials=materials, shade=shade, **more)


def polygons_record(*, id: str, name: str, type: str, role: str, group: str, vertices, faces: Iterable[Iterable[int]],
                    materials: list[str], face_material=None, uvs: Iterable[Iterable[Iterable[float]]] | None = None,
                    uv_space: str = "tile", **more: Any) -> MeshRecord:
    """A record of faces given as lists of vertex indices, with UVs per corner."""
    faces = [list(face) for face in faces]
    return MeshRecord(
        id=id, name=name, type=type, role=role, group=group, vertices=vertices,
        face_sizes=np.array([len(face) for face in faces], dtype=np.int32),
        face_vertices=np.array([index for face in faces for index in face], dtype=np.int32),
        face_material=np.zeros(len(faces), dtype=np.int32) if face_material is None else face_material, materials=materials,
        loop_uv=None if uvs is None else np.array([corner for face in uvs for corner in face], dtype=np.float32).reshape(-1, 2),
        uv_space=uv_space, **more)


def objects_of(record: MeshRecord) -> list[tuple[dict[str, Any], MeshRecord]]:
    """The parts of a record of several objects, each as (table entry, record).

    The parts lie one after the other in the vertices; the face attribute `object` numbers them.
    """
    table = record.attributes["objects"]
    owner = record.face_attributes["object"]
    if len(owner) and (np.diff(owner) < 0).any():
        raise ProjectError(f"record {record.id!r}: its objects are not one after the other")
    if sum(entry["vertices"] for entry in table) != len(record.vertices) or (len(owner) and int(owner.max()) >= len(table)):
        raise ProjectError(f"record {record.id!r}: the table of its objects does not match its arrays")
    faces_at = np.searchsorted(owner, np.arange(len(table) + 1))
    vertices_at = np.concatenate([[0], np.cumsum([entry["vertices"] for entry in table])]).astype(np.int64)
    corners_at = np.concatenate([[0], np.cumsum(record.face_sizes)]).astype(np.int64)
    parts = []
    for number, entry in enumerate(table):
        first, last = int(faces_at[number]), int(faces_at[number + 1])
        start, stop = int(corners_at[first]), int(corners_at[last])
        low, high = int(vertices_at[number]), int(vertices_at[number + 1])
        slots = entry["slots"]
        remap = np.full(len(record.materials), -1, dtype=np.int32)
        remap[slots] = np.arange(len(slots), dtype=np.int32)
        parts.append((entry, MeshRecord(
            id=entry["id"], name=entry.get("name", entry["id"]), type=record.type, role=record.role, collides=record.collides, group=record.group,
            vertices=record.vertices[low:high], face_sizes=record.face_sizes[first:last], face_vertices=record.face_vertices[start:stop] - low,
            face_material=remap[record.face_material[first:last]], materials=[record.materials[index] for index in slots],
            loop_uv=None if record.loop_uv is None else record.loop_uv[start:stop], uv_space=record.uv_space, shade="flat")))
    return parts


def pack_meta(meta: dict[str, Any]) -> np.ndarray:
    """JSON as UTF-8 bytes; numpy's own text type takes four bytes per character."""
    return np.frombuffer(json.dumps(meta, sort_keys=True, ensure_ascii=False).encode("utf-8"), dtype=np.uint8)


def unpack_meta(stored: np.ndarray) -> dict[str, Any]:
    if stored.dtype != np.uint8:
        raise ProjectError(f"a record's meta is {stored.dtype} and not UTF-8 bytes; {REBUILD}")
    return json.loads(stored.tobytes().decode("utf-8"))


def _file_name(record_id: str) -> str:
    """A file name for an id: a readable part and a hash of the whole."""
    slug = re.sub(r"[^A-Za-z0-9]+", "_", record_id).strip("_")[:48] or "record"
    return f"{slug}-{hashlib.sha256(record_id.encode()).hexdigest()[:8]}.npz"


_OWN_FILE = re.compile(r"[A-Za-z0-9_]+-[0-9a-f]{8}\.(npz|json)(\.tmp)?|" + re.escape(INDEX_FILE) + r"\.tmp")


def _ours(path: Path) -> bool:
    """Whether a writer of this format made the file."""
    return path.is_file() and not path.is_symlink() and _OWN_FILE.fullmatch(path.name) is not None


def _row(record: MeshRecord, file: str, digest: str) -> dict[str, Any]:
    row = {"id": record.id, "name": record.name, "type": record.type, "role": record.role, "group": record.group, "file": file,
           "sha256": digest, "vertices": int(len(record.vertices)), "faces": record.faces, "triangles": record.triangles,
           "materials": record.materials}
    if record.instances is not None:
        row["instances"] = int(len(record.instances))
    if record.attributes.get("objects"):
        row["objects"] = len(record.attributes["objects"])
    return row


def records_hash(rows: Iterable[dict[str, Any]]) -> str:
    """One hash over the ids and checksums of all records."""
    body = sorted((row["id"], row["sha256"]) for row in rows)
    return hashlib.sha256(json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def _index_digest(index: dict[str, Any]) -> str:
    body = {key: value for key, value in index.items() if key != "sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class ProjectWriter:
    """Writes the records of a project; `finish` writes the index.

    An existing project folder is replaced; a folder that holds anything else is refused.
    """

    def __init__(self, run_directory: Path):
        self.directory = Path(run_directory) / DIRECTORY
        if self.directory.exists():
            index = self.directory / INDEX_FILE
            if self.directory.is_symlink() or not self.directory.is_dir():
                raise ProjectError(f"{self.directory} is not a project folder")
            if index.is_file():
                if json.loads(index.read_text(encoding="utf-8")).get("format") != FORMAT:
                    raise ProjectError(f"{self.directory} is not a project of this tool")
            elif not all(_ours(path) for path in self.directory.iterdir()):
                # Records without an index are left by a writer that was stopped, and may be replaced.
                raise ProjectError(f"{self.directory} is not empty and holds no project")
            shutil.rmtree(self.directory)
        self.directory.mkdir(parents=True)
        self.rows: list[dict[str, Any]] = []
        self.sections: dict[str, Any] = {}
        self._ids: set[str] = set()
        self._finished = False

    @classmethod
    def reopen(cls, run_directory: Path) -> "ProjectWriter":
        """Opens a finished project to replace parts of it. The folder is not valid again until `finish`."""
        project = Project.open(run_directory)
        writer = cls.__new__(cls)
        writer.directory, writer.rows = project.directory, [dict(row) for row in project.index["records"]]
        writer.sections, writer._ids, writer._finished = dict(project.index["sections"]), {row["id"] for row in writer.rows}, False
        return writer

    def replace_section(self, name: str, value: Any) -> None:
        """Writes a section again, or for the first time."""
        self.sections.pop(name, None)
        self.section(name, value)

    def add(self, record: MeshRecord) -> str:
        """Writes a record and returns its checksum."""
        if self._finished:
            raise ProjectError("the project is finished")
        record.check()
        if record.id in self._ids:
            raise ProjectError(f"two records have the id {record.id!r}")
        self._ids.add(record.id)
        file = _file_name(record.id)
        arrays = record.arrays()
        arrays["meta"] = pack_meta(record.meta())
        temporary = self.directory / (file + ".tmp")
        with open(temporary, "wb") as handle:
            np.savez(handle, **arrays)
        os.replace(temporary, self.directory / file)
        digest = record.digest()
        self.rows.append(_row(record, file, digest))
        return digest

    def read(self, record_id: str) -> MeshRecord:
        """A record this writer has written."""
        row = self._row_of(record_id)
        return _load_record(inside(self.directory, row["file"]), row)

    def _row_of(self, record_id: str) -> dict[str, Any]:
        for row in self.rows:
            if row["id"] == record_id:
                return row
        raise ProjectError(f"the project has no record {record_id!r}")

    def replace(self, record: MeshRecord) -> str:
        """Writes a record in the place of the one with its id and returns its checksum."""
        if self._finished:
            raise ProjectError("the project is finished")
        record.check()
        index = next((number for number, row in enumerate(self.rows) if row["id"] == record.id), None)
        if index is None:
            raise ProjectError(f"the project has no record {record.id!r} to replace")
        file = _file_name(record.id)
        arrays = record.arrays()
        arrays["meta"] = pack_meta(record.meta())
        temporary = self.directory / (file + ".tmp")
        with open(temporary, "wb") as handle:
            np.savez(handle, **arrays)
        os.replace(temporary, self.directory / file)
        digest = record.digest()
        self.rows[index] = _row(record, file, digest)
        return digest

    def remove(self, record_id: str) -> None:
        """Takes a record out."""
        if self._finished:
            raise ProjectError("the project is finished")
        row = self._row_of(record_id)
        self.rows.remove(row)
        self._ids.discard(record_id)
        inside(self.directory, row["file"]).unlink()

    def section(self, name: str, value: Any) -> None:
        """Adds a small JSON value to the index."""
        if name in self.sections:
            raise ProjectError(f"the section {name!r} is already written")
        self.sections[name] = json.loads(json.dumps(value, sort_keys=True))

    def attach(self, name: str, value: Any, **summary: Any) -> None:
        """Adds a large JSON value as a file of its own; the section in the index keeps its checksum and `summary`."""
        if name in self.sections:
            raise ProjectError(f"the section {name!r} is already written")
        data = (json.dumps(value, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
        file = _file_name(f"attachment:{name}").replace(".npz", ".json")
        temporary = self.directory / (file + ".tmp")
        temporary.write_bytes(data)
        os.replace(temporary, self.directory / file)
        self.sections[name] = json.loads(json.dumps({**summary, "file": file, "sha256": hashlib.sha256(data).hexdigest()}, sort_keys=True))

    def detach(self, name: str) -> None:
        """Takes out a section made with `attach`, with its file."""
        inside(self.directory, self.sections.pop(name)["file"]).unlink()

    def records_hash(self) -> str:
        """The hash of the records written so far."""
        return records_hash(self.rows)

    def finish(self) -> dict[str, Any]:
        """Writes the index and returns the reference `Project.open` can check."""
        index = {"format": FORMAT, "version": VERSION, "records": self.rows, "sections": self.sections}
        index["sha256"] = _index_digest(index)
        temporary = self.directory / (INDEX_FILE + ".tmp")
        temporary.write_text(json.dumps(index, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(temporary, self.directory / INDEX_FILE)
        self._finished = True
        return {"directory": DIRECTORY, "sha256": index["sha256"], "records": len(self.rows)}


def _load_record(path: Path, row: dict[str, Any]) -> MeshRecord:
    if not path.is_file():
        raise ProjectError(f"the record {row['id']!r} is missing: {path}; {REBUILD}")
    try:
        with np.load(path, allow_pickle=False) as stored:
            arrays = {key: stored[key] for key in stored.files if key != "meta"}
            meta = unpack_meta(stored["meta"])
        record = MeshRecord.from_stored(arrays, meta)
    except (ProjectError, PermissionError):
        raise
    except DAMAGE as error:
        raise ProjectError(str(damaged(path))) from error
    if record.digest() != row["sha256"]:
        raise ProjectError(f"the record {row['id']!r} is not the one the index names: {path}; {REBUILD}")
    record.sha256 = row["sha256"]
    return record


# By (folder, index checksum).
_OPEN: dict[tuple[str, str], "Project"] = {}


class Project:
    """Reads a project folder. A record is loaded, and its checksum checked, when it is asked for."""

    def __init__(self, directory: Path, index: dict[str, Any]):
        self.directory = Path(directory)
        self.index = index
        self.rows = {row["id"]: row for row in index["records"]}
        self._object_ids: dict[str, frozenset[str]] = {}

    @classmethod
    def open(cls, run_directory: Path, reference: dict[str, Any] | None = None) -> "Project":
        """The project of a run; with `reference` it must be that very one."""
        directory = inside(Path(run_directory), (reference or {}).get("directory") or DIRECTORY)
        path = directory / INDEX_FILE
        if not path.is_file():
            raise ProjectError(f"the run has no project ({path}); {REBUILD}")
        try:
            index = read_json(path)
        except ValueError as error:
            raise ProjectError(str(error)) from error
        if not isinstance(index, dict) or index.get("format") != FORMAT:
            raise ProjectError(f"{path} is not an {FORMAT} index; {REBUILD}")
        if int(index.get("version", 0)) > VERSION:
            raise ProjectError(f"{path} is version {index.get('version')} and this reader knows up to {VERSION}; update the reader")
        if int(index.get("version", 0)) < VERSION:
            raise ProjectError(f"{path} has version {index.get('version', 'none')} and this reader needs {VERSION}; {REBUILD}")
        if _index_digest(index) != index.get("sha256"):
            raise ProjectError(f"the index {path} was changed after it was written; {REBUILD}")
        if reference is not None and reference.get("sha256") != index["sha256"]:
            raise ProjectError(f"the project in {directory} is not the one the scene was planned with; {REBUILD}")
        return cls(directory, index)

    @classmethod
    def open_cached(cls, run_directory: Path, reference: dict[str, Any]) -> "Project":
        """`open`, once per folder and checksum in this process."""
        key = (str(Path(run_directory).resolve()), str(reference.get("sha256")))
        if key not in _OPEN:
            _OPEN[key] = cls.open(Path(run_directory), reference)
        return _OPEN[key]

    @property
    def sha256(self) -> str:
        return self.index["sha256"]

    @property
    def records_hash(self) -> str:
        """The hash over all records."""
        return records_hash(self.index["records"])

    def __len__(self) -> int:
        return len(self.index["records"])

    def __contains__(self, record_id: str) -> bool:
        return record_id in self.rows

    def rows_of(self, *, group: str | None = None, type: str | None = None, role: str | None = None) -> list[dict[str, Any]]:
        """The index rows in their order, filtered by group, type or role."""
        return [row for row in self.index["records"]
                if (group is None or row["group"] == group) and (type is None or row["type"] == type)
                and (role is None or row["role"] == role)]

    def section(self, name: str, default: Any = None) -> Any:
        return self.index["sections"].get(name, default)

    def attachment(self, name: str) -> Any:
        """The value of a section made with `ProjectWriter.attach`, or None."""
        section = self.section(name)
        if section is None:
            return None
        path = inside(self.directory, section["file"])
        if not path.is_file():
            raise ProjectError(f"the file of the section {name!r} is missing: {path}; {REBUILD}")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != section["sha256"]:
            raise ProjectError(f"the file of the section {name!r} is not the one the index names: {path}; {REBUILD}")
        return json.loads(data.decode("utf-8"))

    def get(self, record_id: str) -> MeshRecord:
        """Loads a record and checks its checksum."""
        row = self.rows.get(record_id)
        if row is None:
            raise ProjectError(f"the project has no record {record_id!r}; {REBUILD}")
        return _load_record(inside(self.directory, row["file"]), row)

    def object_ids(self, record_id: str) -> frozenset[str]:
        """The ids of the objects in a record of several, cached: `get` is too slow to call for every object of a scene.
        """
        if record_id not in self._object_ids:
            table = self.get(record_id).attributes.get("objects") or ()
            self._object_ids[record_id] = frozenset(str(entry["id"]) for entry in table)
        return self._object_ids[record_id]

    def records(self, **where: str) -> Iterator[MeshRecord]:
        for row in self.rows_of(**where):
            yield self.get(row["id"])
