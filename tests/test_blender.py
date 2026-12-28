"""Installs the zip into a temporary Blender user folder, imports the sample project and exports it.

Set `BLENDER` to the Blender executable; without one the test is skipped.
"""

import os
import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import support  # noqa: F401
import build
from project_format.project import Project
from sample_project import write_project

MACOS = "/Applications/Blender.app/Contents/MacOS/Blender"
BLENDER = os.environ.get("BLENDER") or shutil.which("blender") or (MACOS if Path(MACOS).is_file() else None)

SCRIPT = '''
import bpy
bpy.ops.preferences.addon_enable(module="bl_ext.user_default.neighborhood_track_builder")
for item in list(bpy.data.objects):
    bpy.data.objects.remove(item)
assert bpy.ops.ntb.import_project(directory={source!r}) == {{"FINISHED"}}
assert sorted(o["record_id"] for o in bpy.data.objects if o.get("record_id")) == [
    "boundary:selection", "native:visible-ground", "road-edge:evaluated", "wall:one"]
assert bpy.ops.ntb.export_package(directory={out!r}) == {{"FINISHED"}}

# An edit: a mirrored wall, a text and a material whose name is no file name; then the same folder again.
scene = next(s for s in bpy.data.scenes if s.get("project_directory"))
next(o for o in scene.collection.all_objects if o.get("record_id") == "wall:one").scale.x = -1
text = bpy.data.objects.new("sign", bpy.data.curves.new("sign", "FONT"))
text.data.body = "OPEN"
text.data.materials.append(bpy.data.materials.new("Wood/Oak"))
scene.collection.objects.link(text)
for out in ({source!r}, {out!r}):
    try:
        bpy.ops.ntb.export_package(directory=out)
        raise SystemExit("not refused: " + out)
    except RuntimeError as error:
        print("REFUSED", error)
open({out!r} + "/project/notes.txt", "w").write("mine")
assert bpy.ops.ntb.export_package(directory={out!r}, overwrite=True) == {{"FINISHED"}}
print("ROUND_TRIP_PASSED")
'''


@unittest.skipUnless(BLENDER, "Blender not found")
class InBlender(unittest.TestCase):
    def test_import_and_export(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_project(root / "project-folder")
            archive = build.build(root / "zip")
            environment = {**os.environ, "BLENDER_USER_RESOURCES": str(root / "user")}
            base = [BLENDER, "--disable-autoexec", "--background", "--factory-startup"]
            subprocess.run([*base, "--command", "extension", "install-file", "-r", "user_default", "--enable", str(archive)],
                           check=True, capture_output=True, env=environment, timeout=180)
            script = SCRIPT.format(source=str(root / "project-folder"), out=str(root / "out"))
            done = subprocess.run([*base, "--python-exit-code", "1", "--python-expr", script], capture_output=True, text=True,
                                  env=environment, timeout=300)
            self.assertIn("ROUND_TRIP_PASSED", done.stdout, (done.stdout + done.stderr)[-3000:])
            self.assertTrue(list((root / "out" / "ac_export").rglob("*.kn5")))
            self.assertTrue(list((root / "out" / "ac_export").rglob("models.ini")))
            self.assertEqual("mine", (root / "out/project/notes.txt").read_text())
            project = Project.open(root / "out")
            sign = next(project.get(row["id"]) for row in project.index["records"] if row["name"] == "sign")
            self.assertGreater(sign.faces, 4)
            corners = project.get("wall:one").vertices[project.get("wall:one").face_vertices[:3]]
            self.assertGreater(np.cross(corners[1] - corners[0], corners[2] - corners[0])[2], 0, "a mirrored face still looks up")


if __name__ == "__main__":
    unittest.main()
