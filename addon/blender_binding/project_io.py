"""The add-on's two functions: a project folder into a scene, and a scene out as an Assetto Corsa package."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from ..project_format import package_facts
from ..project_format.export_delivery import Delivery
from ..project_format.folder_files import inside, same_folder
from ..project_format.representation import EXPORT_SCENE_NAME, PREVIEW_IMAGE
from ..project_format.package_export import export_folder_package, road_record_of
from ..project_format import sidecars
from .blender_scene import build_scene, check_project, construction_of
from .material_nodes import ENTRY_PROPERTY
from .project_loader import open_project, run_folder
from .scene_records import export_scene, refuse_source_folder

PROJECT_DIRECTORY = "project_directory"
# In the order they are removed after a failed import: objects before the meshes they use.
DATA_KINDS = ("scenes", "objects", "collections", "meshes", "curves", "cameras", "materials", "images")
CARRIED_FILES = ("build_request.json", "export_evidence.json", PREVIEW_IMAGE)
CARRIED_DIRECTORIES = sidecars.DIRECTORIES


def import_project(run_directory: Path, scene=None):
    """The project in `run_directory` as objects in `scene` (a new scene where none is given). Returns the scene."""
    import bpy

    run_directory = run_folder(run_directory)
    project = open_project(run_directory)
    check_project(project)
    construction = construction_of(run_directory, project)
    remove_leftovers()
    before = {kind: set(getattr(bpy.data, kind)) for kind in DATA_KINDS}
    if scene is None:
        scene = bpy.data.scenes.new("NTB " + run_directory.name)
    try:
        build_scene(project, run_directory, scene, construction)
    except Exception:
        for kind in DATA_KINDS:
            for item in [item for item in getattr(bpy.data, kind) if item not in before[kind]]:
                getattr(bpy.data, kind).remove(item)
        raise
    return scene


def remove_leftovers() -> None:
    """Remove what an earlier import left when the user removed its scene; its materials have the names the next needs.
    What has a fake user stays."""
    import bpy

    left = [item for item in bpy.data.objects if item.get("record_id") is not None and not item.users_scene
            and not item.use_fake_user and not any(collection.use_fake_user for collection in item.users_collection)]
    meshes = {item.data for item in left if item.data is not None}
    for item in left:
        bpy.data.objects.remove(item)
    for mesh in [mesh for mesh in meshes if not mesh.users]:
        bpy.data.meshes.remove(mesh)
    for material in [material for material in bpy.data.materials if material.get(ENTRY_PROPERTY) is not None and not material.users]:
        bpy.data.materials.remove(material)


def is_export_scene(candidate) -> bool:
    """Whether this is the `AC Export` scene of files made by older versions, which remembers the project folder too."""
    return candidate.get("export_scene") is True or candidate.name == EXPORT_SCENE_NAME


def imported_scene(scene=None, source_run: Path | None = None, active=None):
    """The scene a project was imported into, or None; `active` comes first where it is one. The `AC Export` scene of
    older files is only the last resort: it still links objects the user deleted from the imported scene."""
    import bpy

    def remembered(candidate) -> bool:
        value = candidate.get(PROJECT_DIRECTORY)
        return bool(value) and (source_run is None or same_folder(Path(value), run_folder(source_run)))

    found = [candidate for candidate in ([scene] if scene is not None else [*([active] if active is not None else []), *bpy.data.scenes]) if remembered(candidate)]
    return next((candidate for candidate in found if not is_export_scene(candidate)), found[0] if found else None)


def project_directory_of(scene=None, active=None) -> Path | None:
    """The folder the scene (or, with none given, any scene of the file) was imported from."""
    found = imported_scene(scene, active=active)
    return Path(found[PROJECT_DIRECTORY]) if found is not None else None


def scene_objects(source, imported) -> list | None:
    """The objects to export: those in the imported scene's collections. An object the user deleted can live on as a
    datablock, so `bpy.data.objects` is searched only where nothing but an old `AC Export` scene is left. None where no
    scene was imported."""
    import bpy

    if imported is None:
        return None
    if is_export_scene(imported):
        mine = set(imported.collection.all_objects)
        return [item for item in bpy.data.objects
                if (item.get("record_id") in source.rows) or (item.get("record_id") is None and item in mine)]
    return list(imported.collection.all_objects)


NO_SOURCE_REFUSAL = ("This file holds no imported project, so the export does not know its source folder: import the project folder again "
                     "(File > Import > NTB project), or call the operator with source=<the project folder>.")


def blocking_findings(source_run: Path | None = None, active=None) -> tuple[str, ...]:
    """The ids of the findings in the source folder's `export_evidence.json` that stop an export."""
    from ..project_format import export_evidence

    folder = source_run if source_run is not None else project_directory_of(active=active)
    if folder is None or not Path(folder).is_dir():
        return ()
    try:
        evidence = export_evidence.load(Path(folder))
    except (ValueError, OSError):
        return ()
    return tuple(evidence.blocking) if evidence is not None else ()


def export_package(out_run: Path, source_run: Path | None = None, *, forced: bool = False, accept_blocking: bool = False, overwrite: bool = False,
                   scene: Any = None) -> dict[str, Any]:
    """The scene as a new run folder `out_run`: its project and, in `ac_export/`, the track package.

    `source_run` is the folder the scene was imported from (default: the one the scene remembers). `forced` rebuilds
    every object from its mesh. `accept_blocking` exports although the build's report rejected the geometry. `overwrite`
    replaces an earlier export. `scene` is the open scene. An export that fails its own checks is still put into a folder
    without an earlier one; `written` in the result tells.
    """
    out_run = Path(out_run)
    imported = imported_scene(source_run=source_run, active=scene)
    if source_run is None and imported is not None:
        source_run = Path(imported[PROJECT_DIRECTORY])
    if source_run is None:
        raise RuntimeError(NO_SOURCE_REFUSAL)
    source_run = run_folder(source_run)
    if not source_run.is_dir():
        raise RuntimeError(f"The folder this project was imported from is gone ({source_run}): import the project folder again (File > Import > NTB project), "
                           "or call the operator with source=<the project folder>.")
    refuse_source_folder(out_run, source_run)
    source = open_project(source_run)
    carry = json.loads(imported.get("unrealized_records", "[]")) if imported is not None else []
    with Delivery(out_run, overwrite=overwrite) as delivery:
        try:
            exported = export_scene(delivery.new, source, scene_objects(source, imported), forced=forced, source_run=source_run, carry=carry, scene=imported)
            carry_files(source_run, delivery.new)
            # The map follows an edited road (it is drawn from the project's road record); the pit does not, and the result says so.
            facts = package_facts.read(source)
            road_edited = bool(facts) and road_record_of(facts) in exported.rebuilt
            written = export_folder_package(delivery.new, accept_blocking=accept_blocking, road_edited=road_edited)
        except (RuntimeError, ValueError, OSError) as error:
            if str(delivery.new) not in str(error):
                raise
            # What the half-written folder lacks, the source lacks.
            raise RuntimeError(str(error).replace(str(delivery.new.resolve()), str(source_run)).replace(str(delivery.new), str(source_run))) from error
        package = written["package"]
        sound = not written["kn5"]["errors"] and (package is None or package["verification"]["ok"])
        if sound or delivery.earlier is None:
            delivery.swap()
        return {"scene": exported.summary(), **delivery.in_place(written), "written": sound or delivery.earlier is None}


def carry_files(source_run: Path, out_run: Path) -> None:
    """Copy what the package export reads besides the project."""
    names = [name for name in CARRIED_FILES if (source_run / name).is_file()]
    for directory in CARRIED_DIRECTORIES:
        names += [path.relative_to(source_run).as_posix() for path in sorted((source_run / directory).rglob("*")) if path.is_file()]
    for name in names:
        target = inside(out_run, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(inside(source_run, name), target)
