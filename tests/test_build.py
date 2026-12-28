import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import support  # noqa: F401
import build


class TheZip(unittest.TestCase):
    def test_holds_the_add_on_and_the_licence_and_is_reproducible(self):
        with TemporaryDirectory() as temporary:
            first = build.build(Path(temporary) / "a")
            second = build.build(Path(temporary) / "b")
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with zipfile.ZipFile(first) as archive:
                names = set(archive.namelist())
                manifest = archive.read("blender_manifest.toml").decode()
            self.assertLessEqual({"__init__.py", "LICENSE", "THIRD_PARTY.md", "blender_binding/operators.py", "project_format/kn5.py",
                                  "assets/climate/koppen_0p5.bin"}, names)
            self.assertFalse([name for name in names if "__pycache__" in name])
            self.assertIn("SPDX:GPL-3.0-or-later", manifest)


if __name__ == "__main__":
    unittest.main()
