"""An export replaces only what an earlier export wrote, and only as a whole."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import support  # noqa: F401
from project_format import export_delivery
from project_format.export_delivery import LIST_FILE, Delivery


class AnExportIsDeliveredWhole(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory(prefix="ntb-delivery-")
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name) / "deep" / "out"

    def deliver(self, files: dict[str, str], **more) -> None:
        with Delivery(self.folder, **more) as delivery:
            for name, text in files.items():
                (delivery.new / name).parent.mkdir(parents=True, exist_ok=True)
                (delivery.new / name).write_text(text)
            delivery.swap()

    def held(self) -> dict[str, str]:
        return {path.relative_to(self.folder).as_posix(): path.read_text() for path in self.folder.rglob("*") if path.is_file() and path.name != LIST_FILE}

    def test_the_second_export_takes_the_first_ones_files_and_no_other(self):
        self.deliver({"project/a": "1", "ac_export/old/b": "1"})
        (self.folder / "project/mine").write_text("mine")
        with self.assertRaisesRegex(ValueError, export_delivery.OVERWRITE):
            self.deliver({"project/a": "2"})
        self.deliver({"project/a": "2", "c": "2"}, overwrite=True)
        self.assertEqual({"project/a": "2", "c": "2", "project/mine": "mine"}, self.held())
        self.assertFalse((self.folder / "ac_export").exists(), "an empty folder of the earlier export goes")
        self.assertEqual({"project/a", "c"}, set(json.loads((self.folder / LIST_FILE).read_text())["files"]))

    def test_a_folder_the_export_did_not_write_is_refused_whatever_the_box_says(self):
        for name, content in (("project/project.json", "{}"), ("ac_export/x", ""), (LIST_FILE, "[]"), ("project.json", "{}")):
            with self.subTest(name=name), TemporaryDirectory() as temporary:
                (Path(temporary) / name).parent.mkdir(exist_ok=True)
                (Path(temporary) / name).write_text(content)
                for overwrite in (False, True):
                    with self.assertRaisesRegex(ValueError, "choose another folder"):
                        Delivery(Path(temporary), overwrite=overwrite)

    def test_a_list_that_names_files_outside_is_refused(self):
        self.deliver({"a": "1"})
        (self.folder.parent / "x").write_text("x")
        (self.folder / LIST_FILE).write_text(json.dumps({"format": export_delivery.LIST_FORMAT, "files": {"../x": "0"}}))
        with self.assertRaises(ValueError):
            Delivery(self.folder, overwrite=True)
        self.assertTrue((self.folder.parent / "x").exists())

    def test_a_file_in_the_way_puts_everything_back(self):
        self.deliver({"a": "1", "b/c": "1"})
        (self.folder / "z").write_text("mine")
        with self.assertRaisesRegex(ValueError, "in the way"):
            self.deliver({"a": "2", "n/new": "2", "z": "2"}, overwrite=True)
        self.assertEqual({"a": "1", "b/c": "1", "z": "mine"}, self.held())
        self.assertEqual({"a", "b", "z", LIST_FILE}, {path.name for path in self.folder.iterdir()})

    def test_a_move_that_fails_puts_everything_back(self):
        self.deliver({"a": "1", "b": "1"})
        real, calls = os.replace, []

        def replace(source, target):
            calls.append(source)
            if len(calls) == 5:
                raise PermissionError("the file is open")  # what Windows says of a file in use
            real(source, target)

        with mock.patch.object(export_delivery.os, "replace", replace), self.assertRaises(PermissionError):
            self.deliver({"a": "2", "b": "2"}, overwrite=True)
        self.assertEqual({"a": "1", "b": "1"}, self.held())

    def test_an_export_that_fails_leaves_nothing(self):
        with self.assertRaisesRegex(RuntimeError, "broken"), Delivery(self.folder) as delivery:
            (delivery.new / "a").write_text("1")
            raise RuntimeError("broken")
        self.assertFalse(self.folder.parent.exists(), "folders made for it go too")

    def test_paths_in_the_result_are_those_after_the_swap(self):
        with Delivery(self.folder) as delivery:
            told = delivery.in_place({"a": [str(delivery.new / "x"), 3], "b": f"Copy {delivery.new.resolve()}/y"})
        self.assertEqual({"a": [str(self.folder / "x"), 3], "b": f"Copy {self.folder.resolve()}/y"}, told)


if __name__ == "__main__":
    unittest.main()
