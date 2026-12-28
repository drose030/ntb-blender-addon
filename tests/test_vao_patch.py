"""The baked ambient occlusion of a box on a plane, and of the plane alone."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import unittest
import zipfile

import numpy as np

import support  # noqa: F401
from project_format import kn5, vao_patch

DDS = b"DDS " + b"\x01" * 124
MATERIALS = [
    kn5.Material("ground", "ksPerPixelNM_UVMult", samplers={"txDiffuse": "ground.dds", "txNormal": "ground_nm.dds"}),
    kn5.Material("facade", "ksPerPixel", samplers={"txDiffuse": "facade.dds"}),
]
IMAGES = {"ground.dds": DDS, "ground_nm.dds": DDS + b"n", "facade.dds": DDS + b"f"}
HALF = 20


def ground():
    xs, ys = np.meshgrid(np.arange(-HALF, HALF + 1, dtype=np.float64), np.arange(-HALF, HALF + 1, dtype=np.float64))
    positions = np.c_[xs.ravel(), ys.ravel(), np.zeros(xs.size)]
    index = np.arange(xs.size).reshape(xs.shape)
    a, b, c, d = index[:-1, :-1].ravel(), index[:-1, 1:].ravel(), index[1:, 1:].ravel(), index[1:, :-1].ravel()
    triangles = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
    return kn5.MeshObject(name="1GRASS_ground", positions=positions, triangles=triangles,
                          normals=np.tile([0.0, 0.0, 1.0], (len(triangles), 3, 1)), uvs=positions[triangles][:, :, :2] / 8.0,
                          materials=np.zeros(len(triangles), dtype=np.int64), material_names=["ground"])


def box(half=3.0, height=8.0):
    """A house without a floor: four walls divided every metre and a flat roof."""
    corners, normals = [], []
    steps = np.arange(-half, half, 1.0)
    levels = np.arange(0.0, height, 1.0)
    for axis, sign in ((0, 1), (0, -1), (1, 1), (1, -1)):
        for s in steps:
            for z in levels:
                def point(t, h):
                    p = [0.0, 0.0, h]
                    p[axis], p[1 - axis] = sign * half, t
                    return p
                top = min(z + 1.0, height)
                quad = [point(s, z), point(s + 1, z), point(s + 1, top), point(s, top)]
                normal = [0.0, 0.0, 0.0]
                normal[axis] = float(sign)
                for tri in ((0, 1, 2), (0, 2, 3)):
                    corners.append([quad[i] for i in tri])
                    normals.append([normal] * 3)
    for x in steps:
        for y in steps:
            quad = [[x, y, height], [x + 1, y, height], [x + 1, y + 1, height], [x, y + 1, height]]
            for tri in ((0, 1, 2), (0, 2, 3)):
                corners.append([quad[i] for i in tri])
                normals.append([[0.0, 0.0, 1.0]] * 3)
    corners = np.array(corners, dtype=np.float64)
    count = len(corners)
    return kn5.MeshObject(name="BUILDINGS_0_0", positions=corners.reshape(-1, 3), triangles=np.arange(count * 3).reshape(-1, 3),
                          normals=np.array(normals), uvs=corners[:, :, :2] / 4.0, materials=np.zeros(count, dtype=np.int64),
                          material_names=["facade"])


def track(directory: Path, objects) -> Path:
    path = directory / "track.kn5"
    stream = BytesIO()
    kn5.write(stream, MATERIALS, IMAGES, objects, [])
    path.write_bytes(stream.getvalue())
    return path


def ground_values(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """The ground's vertices in plan and their baked values."""
    data = kn5.read(path)
    entries = vao_patch.bake(data, workers=1)
    node = next(n for n in data["nodes"] if n["type"] == kn5.MESH_NODE and n["name"] == "1GRASS_ground")
    entry = next(e for e in entries if e.name == "1GRASS_ground")
    return kn5.to_plan(np.asarray(node["positions"], dtype=np.float64))[:, :2], entry.values


class BoxOnAPlane(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory(prefix="ntb-vao-") as temporary:
            cls.plan, cls.values = ground_values(track(Path(temporary), [ground(), box()]))
            cls.control_plan, cls.control = ground_values(track(Path(temporary), [ground()]))

    def gap(self, plan):
        """Each vertex's distance to the box's walls in plan, 0 inside."""
        outside = np.maximum(np.abs(plan) - 3.0, 0.0)
        return np.linalg.norm(outside, axis=1)

    def test_the_ground_at_the_foot_of_the_wall_is_darker_than_in_the_open(self):
        gap = self.gap(self.plan)
        foot = self.values[(gap > 0) & (gap <= 1.0)]
        open_ground = self.values[gap >= 15.0]
        self.assertGreater(len(foot), 10)
        self.assertLess(foot.mean(), 0.8)
        self.assertGreater(open_ground.mean(), 0.97)
        self.assertLess(foot.mean(), open_ground.mean() - 0.2)

    def test_the_foot_of_the_wall_is_dark_not_black(self):
        gap = self.gap(self.plan)
        self.assertGreater(self.values[(gap > 0) & (gap <= 1.0)].min(), 0.2)

    def test_the_plane_alone_is_open_everywhere(self):
        self.assertGreater(self.control.min(), 0.97)

    def test_a_kerb_high_block_barely_shades_the_ground_a_metre_away(self):
        with TemporaryDirectory(prefix="ntb-vao-") as temporary:
            plan, values = ground_values(track(Path(temporary), [ground(), box(half=3.0, height=0.15)]))
        gap = self.gap(plan)
        self.assertGreater(values[(gap >= 1.0) & (gap <= 2.0)].min(), 0.9)


class FileFormat(unittest.TestCase):
    def test_the_patch_names_every_drawn_mesh_by_name_count_and_first_vertex(self):
        with TemporaryDirectory(prefix="ntb-vao-") as temporary:
            path = track(Path(temporary), [ground(), box()])
            facts = vao_patch.write(Path(temporary) / "track.vao-patch", path)
            with zipfile.ZipFile(Path(temporary) / "track.vao-patch") as archive:
                self.assertEqual(sorted(archive.namelist()), ["Config.ini", "Manifest.json", "Patch.data"])
                manifest = json.loads(archive.read("Manifest.json"))
                config = archive.read("Config.ini").decode()
                entries = vao_patch.read_patch_data(archive.read("Patch.data"))
            data = kn5.read(path)
            self.assertEqual(manifest, {"name": "track.kn5", "checksum": hashlib.sha1(path.read_bytes()).hexdigest()})
            self.assertIn("[LIGHTING]", config)
            meshes = [n for n in data["nodes"] if n["type"] == kn5.MESH_NODE]
            self.assertEqual(len(entries), len(meshes))
            self.assertEqual(facts["meshes"], len(meshes))
            for entry, node in zip(entries, meshes):
                self.assertEqual(entry.name, node["name"])
                np.testing.assert_allclose(entry.first, node["positions"][0], atol=1e-6)
                per = 1 if entry.kind == 1 else 3
                self.assertEqual(len(entry.values), per * len(node["positions"]))
            kinds = {entry.name: entry.kind for entry in entries}
            # One value per vertex with a normal map, three without.
            self.assertEqual(kinds, {"1GRASS_ground": 1, "BUILDINGS_0_0": 0})
            facade = next(e for e in entries if e.kind == 0).values.reshape(-1, 3)
            np.testing.assert_array_equal(facade[:, 0], facade[:, 1])

    def test_patch_data_reads_back(self):
        entry = vao_patch.Entry("1ROAD_a", 1, (1.0, 2.0, 3.0), np.array([0.25, 0.5, 1.0], dtype=np.float32))
        back = vao_patch.read_patch_data(vao_patch.patch_data([entry]))
        self.assertEqual((back[0].name, back[0].kind, back[0].first), ("1ROAD_a", 1, (1.0, 2.0, 3.0)))
        np.testing.assert_array_equal(back[0].values, entry.values)


if __name__ == "__main__":
    unittest.main()
