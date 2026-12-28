from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import support  # noqa: F401
from project_format import kn5
from project_format.ac_package import read_kn5_structure

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24
DDS = b"DDS " + b"\x01" * 124


def quad(name="1ROAD_quad", material="asphalt", **flags):
    """A 2 m x 1 m quad in Blender's x/y plane, normals up, UVs spanning it."""
    positions = np.array([[0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0]], dtype=np.float64)
    triangles = np.array([[0, 1, 2], [0, 2, 3]])
    uv_of = {0: (0, 0), 1: (1, 0), 2: (1, 1), 3: (0, 1)}
    return kn5.MeshObject(
        name=name, positions=positions, triangles=triangles,
        normals=np.tile([0.0, 0.0, 1.0], (2, 3, 1)),
        uvs=np.array([[uv_of[v] for v in row] for row in triangles], dtype=np.float64),
        materials=np.zeros(2, dtype=np.int64), material_names=[material], flags=kn5.Flags(**flags))


def grid(name, cells_x, cells_y, material="grass"):
    xs, ys = np.meshgrid(np.arange(cells_x + 1, dtype=np.float64), np.arange(cells_y + 1, dtype=np.float64))
    positions = np.c_[xs.ravel(), ys.ravel(), np.zeros(xs.size)]
    index = np.arange(xs.size).reshape(cells_y + 1, cells_x + 1)
    a, b, c, d = index[:-1, :-1].ravel(), index[:-1, 1:].ravel(), index[1:, 1:].ravel(), index[1:, :-1].ravel()
    triangles = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
    uvs = positions[triangles][:, :, :2] / 8.0
    return kn5.MeshObject(name=name, positions=positions, triangles=triangles,
                          normals=np.tile([0.0, 0.0, 1.0], (len(triangles), 3, 1)), uvs=uvs,
                          materials=np.zeros(len(triangles), dtype=np.int64), material_names=[material])


def loose_triangles(name, count):
    """`count` triangles that share no vertex."""
    base = np.arange(count, dtype=np.float64)[:, None] * [3.0, 0.0, 0.0]
    corners = np.stack([base, base + [1, 0, 0], base + [0, 1, 0]], axis=1)
    return kn5.MeshObject(name=name, positions=corners.reshape(-1, 3), triangles=np.arange(count * 3).reshape(-1, 3),
                          normals=np.tile([0.0, 0.0, 1.0], (count, 3, 1)), uvs=corners[:, :, :2] / 10.0,
                          materials=np.zeros(count, dtype=np.int64), material_names=["grass"])


MATERIALS = [
    kn5.Material("asphalt", "ksPerPixelNM_UVMult", properties=[kn5.Property("ksDiffuse", 0.1), kn5.Property("ksAmbient", 0.18)],
                 samplers={"txNormal": "textures/asphalt_norm.dds", "txDiffuse": "textures/asphalt_diff.dds"}),
    kn5.Material("grass", "ksPerPixel", properties=[kn5.Property("ksSpecular", 0.0)], samplers={"txDiffuse": "other/grass.png"}),
    kn5.Material("unused", "ksPerPixel", samplers={"txDiffuse": "other/unused.png"}),
]
IMAGES = {"textures/asphalt_diff.dds": DDS, "textures/asphalt_norm.dds": DDS + b"n",
          "other/grass.png": PNG, "other/unused.png": PNG + b"u"}


def written(objects, empties=(), materials=MATERIALS, images=IMAGES):
    stream = BytesIO()
    report = kn5.write(stream, materials, images, objects, list(empties))
    return stream.getvalue(), report


def read_bytes(data):
    with TemporaryDirectory(prefix="ntb-kn5-") as temporary:
        path = Path(temporary) / "track.kn5"
        path.write_bytes(data)
        return kn5.read(path), read_kn5_structure(path)


class SeveralObjectsJoined(unittest.TestCase):
    def test_triangles_in_order_and_materials_by_name(self):
        a = quad("building:a", material="asphalt")
        b = quad("building:b", material="grass")
        b.positions = b.positions + [10.0, 0.0, 0.0]
        c = quad("building:c", material="asphalt")
        one = kn5.joined("BUILDINGS_0_0", [a, b, c], kn5.Flags())
        self.assertEqual(["asphalt", "grass"], one.material_names)
        self.assertEqual([0, 0, 1, 1, 0, 0], one.materials.tolist())
        self.assertEqual(12, len(one.positions))
        np.testing.assert_array_equal(np.r_[a.triangles, b.triangles + 4, c.triangles + 8], one.triangles)
        np.testing.assert_array_equal(np.r_[a.uvs, b.uvs, c.uvs], one.uvs)
        self.assertEqual(10.0, one.positions[one.triangles[2:4]].min(axis=(0, 1))[0])

    def test_written_it_is_one_node_per_material(self):
        one = kn5.joined("BUILDINGS_0_0", [quad("a", material="asphalt"), quad("b", material="grass"),
                                           quad("c", material="asphalt")], kn5.Flags())
        meshes = [node for node in read_bytes(written([one])[0])[0]["nodes"] if node["type"] == kn5.MESH_NODE]
        self.assertEqual(2, len(meshes))
        self.assertEqual({"BUILDINGS_0_0"}, {node["name"] for node in meshes})
        self.assertEqual(6, sum(len(node["indices"]) // 3 for node in meshes))


class TheFileReadsBack(unittest.TestCase):
    def setUp(self):
        yaw = np.pi / 2
        matrix = np.eye(4)
        matrix[:3, :3] = [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
        matrix[:3, 3] = [5, 6, 7]
        data, self.report = written([quad(), quad("VISUAL_hidden", renderable=False, visible=False)],
                                    [kn5.Empty("AC_PIT_0", matrix)])
        self.kn5, self.structure = read_bytes(data)
        self.meshes = [node for node in self.kn5["nodes"] if node["type"] == kn5.MESH_NODE]

    def test_header_textures_and_materials(self):
        self.assertEqual(6, self.kn5["version"])
        self.assertEqual(["asphalt"], [m["name"] for m in self.kn5["materials"]])
        material = self.kn5["materials"][0]
        self.assertEqual([("txDiffuse", 0, "asphalt_diff.dds"), ("txNormal", 1, "asphalt_norm.dds")],
                         [(s["name"], s["slot"], s["texture"]) for s in material["samplers"]])
        self.assertEqual(["asphalt_diff.dds", "asphalt_norm.dds"], [t["name"] for t in self.kn5["textures"]])
        self.assertEqual([1, 1], [t["type"] for t in self.kn5["textures"]])
        self.assertEqual(["ksDiffuse", "ksAmbient"], [p["name"] for p in material["properties"]])
        self.assertAlmostEqual(0.1, material["properties"][0]["a"], places=6)

    def test_tree_is_root_then_one_identity_transform_per_object(self):
        nodes = self.kn5["nodes"]
        self.assertEqual(("BlenderFile", 0, 3), (nodes[0]["name"], nodes[0]["depth"], nodes[0]["children"]))
        top = [n for n in nodes if n["depth"] == 1]
        self.assertEqual(["1ROAD_quad", "AC_PIT_0", "VISUAL_hidden"], [n["name"] for n in top])
        self.assertEqual(np.eye(4).ravel().tolist(), top[0]["matrix"])
        self.assertEqual(["1ROAD_quad", "VISUAL_hidden"], [n["name"] for n in self.meshes])
        self.assertTrue(all(n["depth"] == 2 for n in self.meshes))

    def test_vertices_are_merged_and_in_ac_axes(self):
        road = self.meshes[0]
        self.assertEqual(4, len(road["positions"]))
        self.assertEqual(2, len(road["indices"]) // 3)
        # Blender's (x, y, z) is the game's (x, z, -y).
        self.assertEqual({(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (2.0, 0.0, -1.0), (0.0, 0.0, -1.0)},
                         {tuple(map(float, p)) for p in road["positions"]})
        np.testing.assert_allclose(np.tile([0, 1, 0], (4, 1)), road["normals"])
        self.assertLessEqual(float(road["uvs"][:, 1].max()), 0.0)
        np.testing.assert_allclose(np.tile([1, 0, 0], (4, 1)), road["tangents"], atol=1e-6)
        # The triangle's face normal points along the vertex normal.
        p = road["positions"].astype(np.float64)
        a, b, c = road["indices"][:3]
        self.assertGreater(float(np.cross(p[b] - p[a], p[c] - p[a]) @ [0, 1, 0]), 0)

    def test_flags_and_bounding_sphere(self):
        road, hidden = self.meshes
        self.assertEqual((True, True, False, True, 0), (road["cast_shadows"], road["visible"], road["transparent"],
                                                       road["renderable"], road["layer"]))
        self.assertEqual((False, False), (hidden["visible"], hidden["renderable"]))
        np.testing.assert_allclose([1.0, 0.0, -0.5], road["centre"])
        self.assertAlmostEqual(float(np.hypot(1.0, 0.5)), road["radius"], places=5)

    def test_empty_matrix_carries_position_and_heading(self):
        pit = next(n for n in self.kn5["nodes"] if n["name"] == "AC_PIT_0")
        matrix = np.array(pit["matrix"])
        # The matrix holds the position at 12..14 and the forward axis at 8..10.
        np.testing.assert_allclose([5, 7, -6], matrix[12:15], atol=1e-6)
        np.testing.assert_allclose([1, 0, 0], matrix[8:11], atol=1e-6)
        np.testing.assert_allclose([0, 1, 0], matrix[4:7], atol=1e-6)

    def test_ntb_structure_reader_agrees(self):
        meshes = [n for n in self.structure["nodes"] if n["type"] == "mesh"]
        self.assertEqual([(len(n["positions"]), len(n["indices"]) // 3) for n in self.meshes],
                         [(n["vertices"], n["triangles"]) for n in meshes])
        self.assertEqual(len(self.kn5["materials"]), len(self.structure["materials"]))

    def test_two_writes_are_byte_identical(self):
        self.assertEqual(written([quad()])[0], written([quad()])[0])


class MeshesStayBelowTheLimits(unittest.TestCase):
    def test_a_mesh_over_the_triangle_cap_is_split_into_compact_chunks(self):
        data, report = written([grid("1GRASS_ground", 250, 130)])
        nodes = read_bytes(data)[0]["nodes"]
        chunks = [n for n in nodes if n["type"] == kn5.MESH_NODE]
        self.assertGreater(len(chunks), 1)
        self.assertEqual(250 * 130 * 2, sum(len(n["indices"]) // 3 for n in chunks))
        self.assertTrue(all(len(n["indices"]) // 3 <= kn5.MAX_TRIANGLES for n in chunks))
        self.assertTrue(all(n["name"] == "1GRASS_ground" and n["depth"] == 2 for n in chunks))
        self.assertEqual(report.chunks, len(chunks))

    def test_a_mesh_over_the_vertex_limit_is_split(self):
        data, _ = written([loose_triangles("1GRASS_loose", 23_000)])
        chunks = [n for n in read_bytes(data)[0]["nodes"] if n["type"] == kn5.MESH_NODE]
        self.assertEqual(2, len(chunks))
        self.assertTrue(all(len(n["positions"]) <= kn5.MAX_VERTICES for n in chunks))
        self.assertTrue(all(int(n["indices"].max()) < len(n["positions"]) for n in chunks))
        self.assertEqual(23_000, sum(len(n["indices"]) // 3 for n in chunks))


class CornersTexturesAndMaterials(unittest.TestCase):
    def test_vertices_within_a_tenth_of_a_millimetre_are_one_point(self):
        near, far = quad(), quad("1ROAD_far")
        near.positions = np.r_[near.positions, [[2.00004, 0, 0]]]
        near.triangles = np.array([[0, 1, 2], [0, 2, 3], [4, 2, 0]])
        near.normals, near.uvs = np.tile([0.0, 0.0, 1.0], (3, 3, 1)), np.r_[near.uvs, [[(1, 0), (1, 1), (0, 0)]]]
        near.materials = np.zeros(3, dtype=np.int64)
        far.positions = near.positions.copy()
        far.positions[4] = [2.0003, 0, 0]
        far.triangles, far.normals, far.uvs, far.materials = near.triangles, near.normals, near.uvs, near.materials
        data, report = written([near, far])
        meshes = {n["name"]: n for n in read_bytes(data)[0]["nodes"] if n["type"] == kn5.MESH_NODE}
        self.assertEqual(4, len(meshes["1ROAD_quad"]["positions"]))
        self.assertEqual(5, len(meshes["1ROAD_far"]["positions"]))
        self.assertEqual(1, report.welded_vertices)

    def test_a_mesh_not_rendered_keeps_one_vertex_per_position(self):
        corners = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], dtype=np.float64)
        faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        triangles = np.array([[a, b, c] for a, b, c, d in faces] + [[a, c, d] for a, b, c, d in faces])
        normal = {0: (0, 0, -1), 1: (0, 0, 1), 2: (0, -1, 0), 3: (0, 1, 0), 4: (-1, 0, 0), 5: (1, 0, 0)}
        normals = np.array([[normal[i % 6]] * 3 for i in range(12)], dtype=np.float64)
        uvs = np.array([[(0, 0), (1, 0), (1, 1)]] * 12, dtype=np.float64)

        def box(name, renderable):
            return kn5.MeshObject(name=name, positions=corners, triangles=triangles, normals=normals, uvs=uvs,
                                  materials=np.zeros(12, dtype=np.int64), material_names=["grass"],
                                  flags=kn5.Flags(visible=renderable, renderable=renderable))
        data, _ = written([box("1WALL_shown", True), box("1WALL_boundary", False)])
        meshes = {n["name"]: n for n in read_bytes(data)[0]["nodes"] if n["type"] == kn5.MESH_NODE}
        self.assertGreaterEqual(len(meshes["1WALL_shown"]["positions"]), 24)
        self.assertEqual(8, len(meshes["1WALL_boundary"]["positions"]))
        shown, wall = (meshes[name]["positions"][meshes[name]["indices"]].reshape(-1, 3, 3)
                       for name in ("1WALL_shown", "1WALL_boundary"))
        np.testing.assert_allclose(shown, wall)

    def test_a_tangent_without_uv_spread_falls_back_to_a_right_angle(self):
        flat = quad()
        flat.uvs = np.zeros_like(flat.uvs)
        data, report = written([flat])
        road = next(n for n in read_bytes(data)[0]["nodes"] if n["type"] == kn5.MESH_NODE)
        self.assertEqual(4, report.tangent_fallbacks)
        np.testing.assert_allclose(1.0, np.linalg.norm(road["tangents"], axis=1), atol=1e-6)
        np.testing.assert_allclose(0.0, road["tangents"] @ [0, 1, 0], atol=1e-6)

    def test_equal_bytes_are_embedded_once_and_equal_names_are_numbered(self):
        materials = [kn5.Material("a", "ksPerPixel", samplers={"txDiffuse": "one/wall.png"}),
                     kn5.Material("b", "ksPerPixel", samplers={"txDiffuse": "two/wall.png"}),
                     kn5.Material("c", "ksPerPixel", samplers={"txDiffuse": "three/copy.png"})]
        table, names = kn5.texture_table(materials, {"one/wall.png": PNG, "two/wall.png": PNG + b"2", "three/copy.png": PNG})
        self.assertEqual(["wall.png", "wall_2.png"], [name for name, _ in table])
        self.assertEqual({"one/wall.png": "wall.png", "two/wall.png": "wall_2.png", "three/copy.png": "wall.png"}, names)

    def test_a_multilayer_material_keeps_its_samplers_in_the_shaders_order(self):
        layers = {"txDetailNM": "t/fine_nm.png", "txDetailA": "t/fine.png", "txDetailB": "t/patch.png",
                  "txDetailG": "t/cracked.png", "txDetailR": "t/fine.png", "txMask": "t/mask.png", "txDiffuse": "t/base.png"}
        material = kn5.Material("asphalt", "ksMultilayer_fresnel_nm",
                                properties=[kn5.Property("multR", 120.0), kn5.Property("magicMult", 2.0)], samplers=layers)
        images = {path: PNG + path.encode() for path in layers.values()}
        data, _ = written([quad()], materials=[material], images=images)
        back = read_bytes(data)[0]["materials"][0]
        self.assertEqual("ksMultilayer_fresnel_nm", back["shader"])
        self.assertEqual([("txDiffuse", 0, "base.png"), ("txMask", 1, "mask.png"), ("txDetailR", 2, "fine.png"),
                          ("txDetailG", 3, "cracked.png"), ("txDetailB", 4, "patch.png"), ("txDetailA", 5, "fine.png"),
                          ("txDetailNM", 6, "fine_nm.png")],
                         [(s["name"], s["slot"], s["texture"]) for s in back["samplers"]])
        self.assertEqual([("multR", 120.0), ("magicMult", 2.0)], [(p["name"], p["a"]) for p in back["properties"]])

    def test_a_glass_pane_reaches_the_file_blended_with_its_texture_and_the_object_transparent(self):
        from project_format import kn5_materials

        chosen = kn5_materials.choose({"name": "roadside_noise_pane", "images": ["t/pane.png"], "blend": True, "glass": True,
                                       "inputs": {"base_color": ["t/pane.png"], "alpha": ["t/pane.png"], "normal": []},
                                       "carriers": [{"name": "1WALL_x_pane", "generated_type": "roadside_barrier"}]})
        data, _ = written([quad(name="1WALL_x_pane", material="roadside_noise_pane", transparent=True, cast_shadows=False)],
                          materials=[chosen], images={"t/pane.png": PNG})
        back, structure = read_bytes(data)
        material = back["materials"][0]
        mesh = next(node for node in back["nodes"] if node["type"] == kn5.MESH_NODE)
        self.assertEqual(("ksPerPixel", 1, False, 1), (material["shader"], material["blend_mode"], material["alpha_tested"],
                                                       material["depth_mode"]))
        self.assertEqual([("txDiffuse", "pane.png")], [(s["name"], s["texture"]) for s in material["samplers"]])
        self.assertEqual((True, False), (mesh["transparent"], mesh["cast_shadows"]))

    def test_a_material_without_settings_is_refused(self):
        with self.assertRaisesRegex(ValueError, "materials without settings"):
            written([quad(material="nowhere")])

    def test_an_object_without_triangles_is_an_empty_transform(self):
        empty = quad("VISUAL_nothing")
        empty.triangles, empty.normals, empty.uvs = np.zeros((0, 3), dtype=np.int64), np.zeros((0, 3, 3)), np.zeros((0, 3, 2))
        empty.materials = np.zeros(0, dtype=np.int64)
        data, report = written([quad(), empty])
        node = next(n for n in read_bytes(data)[0]["nodes"] if n["name"] == "VISUAL_nothing")
        self.assertEqual((kn5.TRANSFORM_NODE, 0), (node["type"], node["children"]))
        self.assertEqual(["VISUAL_nothing"], report.empty_objects)


class APuddleMaterialsMeshIsSpread(unittest.TestCase):
    def spread_materials(self, half_m):
        asphalt = kn5.Material("asphalt", "ksPerPixel", samplers={"txDiffuse": "other/grass.png"}, spread_m=half_m)
        return [asphalt, *MATERIALS[1:]]

    def test_two_unused_vertices_widen_the_mesh_and_nothing_drawn_changes(self):
        data, report = written([quad(), grid("1GRASS_grid", 2, 2)], materials=self.spread_materials(300.0))
        (nodes, _) = read_bytes(data)
        meshes = [node for node in nodes["nodes"] if node["type"] == kn5.MESH_NODE]
        road = next(node for node in meshes if node["name"] == "1ROAD_quad")
        grass = next(node for node in meshes if node["name"] == "1GRASS_grid")
        positions = road["positions"].astype(np.float64)
        self.assertEqual(6, len(positions))
        self.assertEqual(set(range(4)), set(road["indices"].tolist()))
        self.assertEqual(2, len(road["indices"]) // 3)
        np.testing.assert_allclose([600.0, 600.0], np.ptp(positions[:, [0, 2]], axis=0))
        np.testing.assert_allclose(0.0, np.ptp(positions[:, 1]))
        np.testing.assert_allclose([1.0, 0.0, -0.5], road["centre"], atol=1e-4)
        self.assertGreater(road["radius"], 420.0)
        self.assertEqual(9, len(grass["positions"]))
        self.assertEqual(6 + 9, report.vertices)

    def test_without_spread_the_file_is_as_before(self):
        plain, _ = written([quad()], materials=self.spread_materials(0.0))
        before, _ = written([quad()], materials=[kn5.Material("asphalt", "ksPerPixel", samplers={"txDiffuse": "other/grass.png"}),
                                                 *MATERIALS[1:]])
        self.assertEqual(before, plain)

    def test_a_mesh_already_that_large_or_full_is_left_alone(self):
        chunk = kn5.Chunk("asphalt", np.array([[0.0, 0.0, 0.0], [700.0, 0.0, 700.0], [0.0, 0.0, 700.0]]), np.zeros((3, 3)),
                          np.zeros((3, 2)), np.zeros((3, 3)), np.arange(3))
        self.assertIs(chunk, kn5.spread(chunk, 300.0))
        full = kn5.Chunk("asphalt", np.zeros((kn5.MAX_VERTICES - 1, 3)), np.zeros((kn5.MAX_VERTICES - 1, 3)),
                         np.zeros((kn5.MAX_VERTICES - 1, 2)), np.zeros((kn5.MAX_VERTICES - 1, 3)), np.arange(3))
        self.assertIs(full, kn5.spread(full, 300.0))


class TrianglesInTheWorld(unittest.TestCase):
    def test_a_written_mesh_comes_back_in_the_plans_axes(self):
        data, _ = read_bytes(written([quad("1ROAD_quad", material="asphalt")])[0])
        ((node, material, corners),) = list(kn5.triangles(data))
        self.assertEqual(("1ROAD_quad", "asphalt", (2, 3, 3)), (node["name"], material, corners.shape))
        self.assertEqual({(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (2.0, 1.0, 0.0), (0.0, 1.0, 0.0)},
                         {tuple(point) for triangle in corners.tolist() for point in triangle})
        in_ac = [c for _, _, c in kn5.triangles(data, frame="ac")][0]
        np.testing.assert_allclose(kn5.to_plan(in_ac), corners)
        np.testing.assert_allclose(kn5.to_ac(kn5.to_plan(in_ac)), in_ac)

    def test_the_transforms_above_a_node_are_applied_and_a_hidden_node_is_left_out_on_request(self):
        def mesh(renderable):
            return {"type": kn5.MESH_NODE, "name": "m", "parent": 0, "renderable": renderable, "material": 0,
                    "positions": np.array([[0, 0, 0], [1, 0, 0], [0, 0, -1]], dtype=np.float32), "indices": np.array([0, 1, 2], dtype=np.uint16)}

        shift = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 5, 7, 11, 1]  # a translation by (5, 7, 11)
        data = {"materials": [{"name": "grass"}],
                "nodes": [{"type": kn5.TRANSFORM_NODE, "name": "t", "parent": -1, "matrix": shift}, mesh(True), mesh(False)]}
        ((_, material, corners),) = list(kn5.triangles(data))
        self.assertEqual("grass", material)
        np.testing.assert_allclose(corners[0], [[5, -11, 7], [6, -11, 7], [5, -10, 7]])
        self.assertEqual(2, len(list(kn5.triangles(data, renderable=False))))
        with self.assertRaises(ValueError):
            list(kn5.triangles(data, frame="world"))


class TheReaderRefusesBrokenFiles(unittest.TestCase):
    def test_trailing_bytes_and_a_foreign_header(self):
        data = written([quad()])[0]
        with self.assertRaisesRegex(ValueError, "trailing"):
            read_bytes(data + b"\x00")
        with self.assertRaisesRegex(ValueError, "Not a KN5"):
            read_bytes(b"xx" + data[2:])
        with self.assertRaisesRegex(ValueError, "ends inside"):
            read_bytes(data[:-3])


if __name__ == "__main__":
    unittest.main()
