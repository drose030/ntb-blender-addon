"""File names in a project never lead out of its folder, and a damaged file is reported as damaged."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import support  # noqa: F401
from project_format import ac_package, export_evidence, folder_files, package_settings, tree_fx
from project_format.folder_files import OutsideFolder, file_stem, inside, same_or_nested
from project_format.materials import Table, description
from project_format.project import INDEX_FILE, Project, ProjectError, _index_digest
from sample_project import write_project

OUTSIDE = ("../x", "a/../../x", "/etc/passwd", "C:/x", "C:x", "a\\..\\x", "\\\\server\\share", "a/.. /x", "a/./x", "a//x", "", "a\0", "file:stream", None, 3)


def forged(run: Path, change) -> None:
    """The index of a project changed by someone who knows how to close it again."""
    path = run / "project" / INDEX_FILE
    index = json.loads(path.read_text(encoding="utf-8"))
    change(index)
    index["sha256"] = _index_digest(index)
    path.write_text(json.dumps(index), encoding="utf-8")


class NamesStayInside(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory(prefix="ntb-inside-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_a_plain_name_is_a_path_and_the_rest_is_refused(self):
        self.assertEqual(self.root / "a/b c/ü.png", inside(self.root, "a/b c/ü.png"))
        self.assertEqual(self.root / "..a/b..", inside(self.root, "..a/b.."))
        for name in OUTSIDE:
            with self.subTest(name=name), self.assertRaises(OutsideFolder):
                inside(self.root, name)

    def test_a_symbolic_link_out_is_refused_and_one_inside_is_not(self):
        folder = self.root / "folder"
        folder.mkdir()
        (self.root / "secret").write_text("x")
        (folder / "real").write_text("x")
        (folder / "out").symlink_to(self.root / "secret")
        (folder / "up").symlink_to(self.root, target_is_directory=True)
        (folder / "in").symlink_to(folder / "real")
        for name in ("out", "up/secret"):
            with self.assertRaises(OutsideFolder):
                inside(folder, name)
        self.assertEqual(folder / "in", inside(folder, "in"))

    def test_records_and_attachments(self):
        run = self.root / "run"
        write_project(run)
        forged(run, lambda index: index["records"][0].update(file="../../x.npz"))
        with self.assertRaises(OutsideFolder):
            Project.open(run).get(Project.open(run).index["records"][0]["id"])
        forged(run, lambda index: index["sections"].update(treefx={"file": "../../x.json", "sha256": "0"}))
        with self.assertRaises(OutsideFolder):
            Project.open(run).attachment("treefx")

    def test_every_path_of_a_material(self):
        entry = {"name": "m", "images": {}, "files": {}}
        for change in ({"files": {"../x": {}}}, {"images": {"albedo": "/etc/passwd"}}, {"multilayer": {"layers": {"txMask": "C:/x"}, "origin_m": [0, 0]}}):
            with self.subTest(change=change), self.assertRaises(OutsideFolder):
                Table({"slots": {"m": "m"}, "materials": {"m": {**entry, **change}}})
        with self.assertRaises(OutsideFolder):
            description({**entry, "images": {"albedo": "/etc/passwd"}}, self.root)

    def test_layouts_and_tree_models(self):
        for name in ("../../x", "a/b", "A", ""):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "no folder name of a layout"):
                export_evidence.Evidence.from_dict({"schema_version": 1, "inspection_layouts": [{"layout": name}]})
        spawn = {key: {"location": [0, 0, 0], "yaw_rad": 0.0} for key in ("pit", "start", "hotlap")} | {"timing": []}
        with self.assertRaises(OutsideFolder):
            ac_package.write_inspection_layouts(self.root / "track", {"track": {"track_id": "t"}, "inspection_layouts": [{"status": "planned", "layout": "../../x", "spawn": spawn}]})
        models = self.root / "tree_models"
        models.mkdir()
        name = "../../evil"
        (models / "manifest.json").write_text(json.dumps({"models": {name: {"kind": "deciduous", "species": "oak", "height_m": 10, "lods": [1], "textures": {"leaf": {"file": "x"}}}}}))
        with self.assertRaises(OutsideFolder):
            tree_fx.library_of(models, [{"kind": "deciduous", "position": [0, 0, 0], "height_m": 10}])

    def test_the_tracks_folder_is_no_device_of_windows(self):
        self.assertEqual("ntb_con", package_settings.sanitize_track_id("CON"))
        self.assertEqual("my_town", package_settings.sanitize_track_id("../My Town"))


class NamesOfFiles(unittest.TestCase):
    def test_a_name_that_needs_no_change_stays(self):
        for name, stem in (("ntb_road_asphalt", "ntb_road_asphalt"), ("land cover", "land_cover"), ("Straße 1.5", "Straße_1.5"), ("concrete.001", "concrete.001")):
            self.assertEqual(stem, file_stem(name))

    def test_a_cleaned_name_gets_a_hash_and_no_two_are_alike(self):
        for name in ("Wood/Oak", "Wood\\Oak", "a:b", "a?", "nul.wall", "COM1", "x" * 300, "tab\t"):
            with self.subTest(name=name):
                self.assertRegex(file_stem(name), r"^[^<>:\"/\\|?*\x00-\x1f]+-[0-9a-f]{8}$")
                self.assertLess(len(file_stem(name)), 220)
        self.assertNotEqual(file_stem("Wood/Oak"), file_stem("Wood:Oak"))
        taken: set[str] = set()
        self.assertEqual("Wall", file_stem("Wall", taken))
        self.assertRegex(file_stem("wall", taken), "^wall-")


class Folders(unittest.TestCase):
    def test_the_same_one_inside_and_apart(self):
        with TemporaryDirectory(prefix="ntb-folders-") as temporary:
            root = Path(temporary)
            (root / "run/project").mkdir(parents=True)
            (root / "alias").symlink_to(root / "run", target_is_directory=True)
            for other in ("run", "alias", "run/project", "run/new/deep", "alias/new", "."):
                with self.subTest(other=other):
                    self.assertTrue(same_or_nested(root / other, root / "run"))
                    self.assertTrue(same_or_nested(root / "run", root / other))
            if (root / "RUN").exists():
                self.assertTrue(same_or_nested(root / "RUN", root / "run"))
            self.assertFalse(same_or_nested(root / "run2", root / "run"))
            self.assertFalse(same_or_nested(root / "other/new", root / "run"))


class DamagedFiles(unittest.TestCase):
    def test_a_damaged_file_is_named_and_called_damaged(self):
        with TemporaryDirectory(prefix="ntb-damaged-") as temporary:
            run = Path(temporary) / "run"
            write_project(run)
            row = Project.open(run).index["records"][0]
            path = run / "project" / row["file"]
            whole = path.read_bytes()
            for data in (whole[: len(whole) // 2], b"", b"garbage", b"\x93NUMPY garbage", whole[:200] + b"\0" * 200 + whole[400:]):
                path.write_bytes(data)
                with self.subTest(data=data[:8]), self.assertRaisesRegex(ProjectError, f"{path.name}.* is damaged|not the one the index names"):
                    Project.open(run).get(row["id"])
            (run / "project" / INDEX_FILE).write_text("{", encoding="utf-8")
            with self.assertRaisesRegex(ProjectError, "project.json is damaged"):
                Project.open(run)
            for reader, name in ((folder_files.read_json, "a.json"), (folder_files.read_arrays, "a.npz")):
                (run / name).write_bytes(b"\xff\xfe")
                with self.assertRaisesRegex(ValueError, "is damaged"):
                    reader(run / name)

    def test_arrays_come_back_as_they_were(self):
        with TemporaryDirectory(prefix="ntb-arrays-") as temporary:
            np.savez(Path(temporary) / "a.npz", a=np.arange(3))
            self.assertEqual([0, 1, 2], folder_files.read_arrays(Path(temporary) / "a.npz")["a"].tolist())


if __name__ == "__main__":
    unittest.main()
