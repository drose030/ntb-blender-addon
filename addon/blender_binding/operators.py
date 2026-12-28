"""The add-on's operators and menu entries.

Do not add `from __future__ import annotations` here: Blender reads the properties from the class annotations as
objects, and as strings they would register nothing.
"""

from pathlib import Path
from zipfile import BadZipFile

import bpy

from . import project_io
from ..project_format import maker, textures
from ..project_format.export_delivery import OVERWRITE

REFUSALS = (RuntimeError, ValueError, OSError, BadZipFile)
# How many materials or objects a warning names.
NAMED = 5
BLOCKING_REFUSAL = "Geometry report contains blocking errors"


def _written_by() -> str:
    made = maker.maker()
    return f"Written by {made['program']} {made['version']}."


def _folder(chosen: str) -> Path:
    """The folder of a dialog's path; Blender may give it relative to the open file (`//`)."""
    if not chosen:
        raise ValueError("no folder was chosen")
    return Path(bpy.path.abspath(chosen))


def _named(names) -> str:
    return ", ".join(names[:NAMED]) + (f" and {len(names) - NAMED} more" if len(names) > NAMED else "")


class NTB_OT_import_project(bpy.types.Operator):
    """Import the project folder of an NTB build as a scene"""

    bl_idname = "ntb.import_project"
    bl_label = "Import NTB Project"
    bl_options = {"REGISTER", "UNDO"}

    directory: bpy.props.StringProperty(name="Project folder", description="The unpacked folder from NTB; it contains a folder named project", subtype="DIR_PATH")

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        try:
            scene = project_io.import_project(_folder(self.directory))
        except REFUSALS as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        if context.window is not None:
            context.window.scene = scene
        self.report({"INFO"}, f"Imported {len([item for item in scene.collection.all_objects if item.get('record_id') is not None])} objects from {self.directory}")
        return {"FINISHED"}


class NTB_OT_export_package(bpy.types.Operator):
    """Export the edited project and its Assetto Corsa track package to a new folder; collisions are not checked again
    """

    bl_idname = "ntb.export_package"
    bl_label = "Export NTB Track"
    bl_options = {"REGISTER"}

    directory: bpy.props.StringProperty(name="New folder", description="Where the project and ac_export/ are written; must not be the folder the scene came from",
                                          subtype="DIR_PATH")
    source: bpy.props.StringProperty(name="Imported from", description="The project folder the scene was imported from; empty: the one the scene remembers", subtype="DIR_PATH",
                                     options={"HIDDEN"})
    forced: bpy.props.BoolProperty(name="Rebuild every object", description="Write every object from its mesh instead of passing the unchanged ones through",
                         default=False, options={"HIDDEN"})
    accept_blocking: bpy.props.BoolProperty(name="Export despite the report's findings",
                         description="Write the KN5 although the build's report rejected this geometry (the findings are in the folder's export_evidence.json). "
                                     "Off: such a folder is refused",
                         default=False)
    overwrite: bpy.props.BoolProperty(name=OVERWRITE,
                         description="Replace the files an earlier export of this add-on wrote into the folder. Files it did not write stay; "
                                     "a folder with another project is refused",
                         default=False, options={"SKIP_SAVE"})

    def draw(self, context):
        self.layout.prop(self, "overwrite")
        findings = project_io.blocking_findings(_folder(self.source) if self.source else None, getattr(context, "scene", None))
        if findings:
            self.layout.label(text="The build's report rejected this geometry:")
            self.layout.prop(self, "accept_blocking")

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        try:
            result = project_io.export_package(_folder(self.directory), _folder(self.source) if self.source else None, forced=self.forced,
                                               accept_blocking=self.accept_blocking, overwrite=self.overwrite, scene=context.scene)
        except REFUSALS as error:
            hint = (" Tick \"Export despite the report's findings\" in the export dialog to write it anyway; the KN5 is then unchecked."
                    if BLOCKING_REFUSAL in str(error) and not self.accept_blocking else "")
            self.report({"ERROR"}, f"{error}{hint}")
            return {"CANCELLED"}
        kn5 = result["kn5"]
        kept = " It was written all the same." if result["written"] else " Nothing was written; the earlier export is still there."
        if kn5["errors"]:
            self.report({"ERROR"}, "The KN5 failed its read-back: " + "; ".join(kn5["errors"][:3]) + "." + kept)
            return {"CANCELLED"}
        scene = result["scene"]
        package = result["package"]
        for reason, names in scene["not_taken_over"].items():
            self.report({"WARNING"}, f"Not taken over: {reason}: {_named(names)}")
        unready = textures.without_mipmaps(kn5["texture_conditioning"])
        if unready:
            self.report({"WARNING"}, unready)
        if package is None:
            self.report({"INFO"}, f"Wrote {kn5['kn5_file']}: {kn5['mesh_nodes']} objects, {kn5['triangles']} triangles. Collisions were not checked again. {_written_by()}")
            self.report({"WARNING"}, "No track package was written beside the KN5: " + str(result.get("package_reason") or "the reason was not recorded"))
            return {"FINISHED"}
        verification = package["verification"]
        if not verification["ok"]:
            self.report({"ERROR"}, "The package failed its check: " + "; ".join(verification["errors"][:3]) + "." + kept)
            return {"CANCELLED"}
        waived = " The build's report rejected this geometry and that was accepted: the KN5 is unchecked." if kn5.get("blocking_accepted") else ""
        trees = f", {package['trees']} TreeFX trees" if package["trees"] else ""
        self.report({"INFO"}, f"Wrote {kn5['kn5_file']}: {kn5['mesh_nodes']} objects, {kn5['triangles']} triangles; {scene['passed']} records unchanged, "
                              f"{scene['rebuilt']} rebuilt, {scene['new']} new, {scene['dropped']} dropped. Collisions were not checked again."
                              + waived + f" {_written_by()}")
        self.report({"INFO"}, f"The package of {package['name']} ({len(package['files'])} files{trees}, the preview is {"the build's picture" if package.get("preview") == "picture" else "the outline"}) is in {package['install_source']}: "
                              f"copy the folder {package['track_id']} into <Assetto Corsa>/content/tracks/.")
        self.report({"WARNING" if package["pit"]["road_edited"] else "INFO"}, package["pit"]["message"])
        inspection = package.get("inspection")
        if inspection is not None:
            self.report({"INFO" if inspection["ok"] else "WARNING"}, inspection["message"])
        belt = package.get("far_belt_note")
        if belt is not None:
            self.report({"WARNING"}, "No far belt (the trees and ground beyond the selection) in this package: " + belt["reason"])
        return {"FINISHED"}


def _menu_import(self, context):
    self.layout.operator(NTB_OT_import_project.bl_idname, text="NTB project")


def _menu_export(self, context):
    self.layout.operator(NTB_OT_export_package.bl_idname, text="NTB track (Assetto Corsa package)")


CLASSES = (NTB_OT_import_project, NTB_OT_export_package)


def register():
    for item in CLASSES:
        bpy.utils.register_class(item)
    bpy.types.TOPBAR_MT_file_import.append(_menu_import)
    bpy.types.TOPBAR_MT_file_export.append(_menu_export)


def unregister():
    bpy.types.TOPBAR_MT_file_export.remove(_menu_export)
    bpy.types.TOPBAR_MT_file_import.remove(_menu_import)
    for item in reversed(CLASSES):
        bpy.utils.unregister_class(item)
