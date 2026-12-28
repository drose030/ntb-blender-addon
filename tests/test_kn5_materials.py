import unittest

import support  # noqa: F401
from project_format import kn5_materials


def material(name, images=(), base=(), alpha=(), normal=(), carriers=(("VISUAL_x", "terrain"),)):
    return {"name": name, "images": list(images),
            "inputs": {"base_color": list(base), "alpha": list(alpha), "normal": list(normal)},
            "carriers": [{"name": carrier, "generated_type": kind} for carrier, kind in carriers]}


def properties(chosen):
    return [(item.name, round(item.a, 6)) for item in chosen.properties]


class TheShaderFollowsWhatFeedsTheMaterial(unittest.TestCase):
    def test_the_ladder_of_base_colour_alpha_and_normal(self):
        cases = {
            (False, False): ("ksPerPixel", False, ["txDiffuse"]),
            (False, True): ("ksPerPixelNM_UVMult", False, ["txDiffuse", "txNormal"]),
            (True, False): ("ksPerPixelAT", True, ["txDiffuse"]),
            (True, True): ("ksPerPixelAT_NM", True, ["txDiffuse", "txNormal"]),
        }
        for (alpha, normal), expected in cases.items():
            with self.subTest(alpha=alpha, normal=normal):
                chosen = kn5_materials.choose(material(
                    "wall", images=["d.png", "n.png", "r.png"], base=["d.png"], alpha=["d.png"] if alpha else [],
                    normal=["n.png"] if normal else []))
                self.assertEqual(expected, (chosen.shader, chosen.alpha_tested, sorted(chosen.samplers)))
                self.assertEqual("d.png", chosen.samplers["txDiffuse"])

    def test_leaves_and_hedges_take_ks_tree_with_their_one_image(self):
        for kind in ("vegetation", "hedge"):
            chosen = kn5_materials.choose(material("Tree1", images=["oak.dds"], base=["oak.dds"], alpha=["oak.dds"],
                                                   carriers=[("VISUAL_trees", kind)]))
            self.assertEqual(("ksTree", True, {"txDiffuse": "oak.dds"}), (chosen.shader, chosen.alpha_tested, chosen.samplers))
            self.assertEqual(0.5, dict(properties(chosen))["ksAlphaRef"])

    def test_a_leaf_material_also_on_something_else_is_not_a_tree(self):
        chosen = kn5_materials.choose(material("Tree1", images=["oak.dds"], base=["oak.dds"], alpha=["oak.dds"],
                                               carriers=[("VISUAL_trees", "vegetation"), ("VISUAL_wall", "building_body")]))
        self.assertEqual("ksPerPixelAT", chosen.shader)

    def test_an_atlas_tile_is_one_opaque_diffuse_whatever_feeds_it(self):
        chosen = kn5_materials.choose(material("facade_pale_plain", images=["facade.png"]))
        self.assertEqual(("ksPerPixel", {"txDiffuse": "facade.png"}), (chosen.shader, chosen.samplers))

    def test_a_material_without_an_image_gets_its_colour_texture(self):
        chosen = kn5_materials.choose(material("boundary"), "textures/boundary_color.png")
        self.assertEqual(("ksPerPixel", {"txDiffuse": "textures/boundary_color.png"}), (chosen.shader, chosen.samplers))
        self.assertEqual("land cover_color.png".replace(" ", "_"), kn5_materials.colour_texture_name("land cover"))

    def test_no_two_materials_share_a_colour_texture(self):
        names = kn5_materials.colour_texture_names(["my wall", "my_wall", "Wood/Oak", "Wood:Oak", "Terrain", "terrain"])
        self.assertEqual("my_wall_color.png", names["my_wall"], "a name that needs no change keeps its file")
        self.assertEqual(6, len({name.lower() for name in names.values()}))
        self.assertEqual({"land cover": "land_cover_color.png"}, kn5_materials.colour_texture_names(["land cover"]))
        with self.assertRaises(ValueError):
            kn5_materials.choose(material("boundary"))
        with self.assertRaises(ValueError):
            kn5_materials.choose(material("boundary"))

    def test_images_that_feed_no_base_colour_are_refused(self):
        with self.assertRaisesRegex(ValueError, "base colour"):
            kn5_materials.choose(material("odd", images=["a.png", "b.png"]))


class ThePropertiesComeFromTheTable(unittest.TestCase):
    def test_the_shaders_and_their_values(self):
        base = [("ksAmbient", 0.18), ("ksDiffuse", 0.1), ("ksSpecular", 0.0), ("ksSpecularEXP", 50.0),
                ("ksEmissive", 0.0), ("ksAlphaRef", 0.0)]
        chosen = kn5_materials.choose(material("road", images=["d.png", "n.png"], base=["d.png"], normal=["n.png"]))
        self.assertEqual([*base[:2], ("ksSpecular", 0.15), *base[3:], ("diffuseMult", 0.0), ("normalMult", 0.0),
                          ("bo", 0.0), ("fresnelC", 0.05), ("fresnelEXP", 50.0), ("fresnelMaxLevel", 0.25), ("boh", 0.0)],
                         properties(chosen))
        self.assertEqual(base, properties(kn5_materials.choose(material("facade_x", images=["f.png"]))))

    def test_concrete_and_kerbs_are_matte_metal_is_not(self):
        def chosen(name):
            return dict(properties(kn5_materials.choose(
                material(name, images=["d.dds", "n.dds"], base=["d.dds"], normal=["n.dds"]))))
        for name in ("ntb_kerb_concrete", "ntb_bridge_concrete", "retaining_wall_concrete", "curb"):
            self.assertEqual((0.0, 0.0), (chosen(name)["ksSpecular"], chosen(name)["fresnelMaxLevel"]), name)
        self.assertEqual(0.15, chosen("ntb_railing_metal")["ksSpecular"])

    def test_grass_is_not_shiny(self):
        on_ground = kn5_materials.choose(material("grass", images=["d.dds", "n.dds"], base=["d.dds"], normal=["n.dds"],
                                                  carriers=[("1GRASS_native_ground", "terrain")]))
        self.assertEqual(0.0, dict(properties(on_ground))["ksSpecular"])
        on_road = kn5_materials.choose(material("asphalt", images=["d.dds", "n.dds"], base=["d.dds"], normal=["n.dds"],
                                                carriers=[("1PARK_parking", "terrain"), ("VISUAL_GRASS_x", "terrain")]))
        self.assertEqual(0.15, dict(properties(on_road))["ksSpecular"])


class ABuildingLooksBrightnessStepIsTheMaterials(unittest.TestCase):
    def test_a_wall_look_takes_its_normal_map_and_scales_its_ambient_and_diffuse(self):
        description = material("facade_render_white_097", images=["c.png", "n.png"], base=["c.png"], normal=["n.png"],
                               carriers=[("building:one:body", "building_body")])
        chosen = kn5_materials.choose({**description, "brightness": 0.97})
        self.assertEqual("ksPerPixelNM_UVMult", chosen.shader)
        self.assertEqual({"txDiffuse": "c.png", "txNormal": "n.png"}, chosen.samplers)
        values = dict(properties(chosen))
        self.assertAlmostEqual(0.18 * 0.97, values["ksAmbient"])
        self.assertAlmostEqual(0.1 * 0.97, values["ksDiffuse"])
        self.assertEqual(0.0, values["ksSpecular"], "walls and roofs stay matte")
        plain = dict(properties(kn5_materials.choose(description)))
        self.assertEqual((0.18, 0.1), (plain["ksAmbient"], plain["ksDiffuse"]))


class AGlowingFixture(unittest.TestCase):
    def test_carries_its_glow_as_the_emissive_colour(self):
        material = kn5_materials.choose({"name": "tunnel_lamp", "images": [], "inputs": {}, "carriers": [], "emissive": 8.0},
                          colour_texture="tunnel_lamp.png")
        emissive = next(item for item in material.properties if item.name == "ksEmissive")
        self.assertEqual((8.0, 8.0, 8.0), emissive.c)
        plain = kn5_materials.choose({"name": "wall", "images": [], "inputs": {}, "carriers": []}, colour_texture="wall.png")
        self.assertEqual((0.0, 0.0, 0.0), next(item for item in plain.properties if item.name == "ksEmissive").c)


LAYERS = {"txDiffuse": "base.png", "txMask": "mask.png", "txDetailR": "fine.png", "txDetailG": "cracked.png",
          "txDetailB": "patch.png", "txDetailA": "fine.png", "txDetailNM": "fine_nm.png"}


def multilayer(layers=LAYERS, values=None, carriers=(("VISUAL_road_edge", "road"),)):
    return {**material("road_multilayer", images=sorted(set(layers.values())), base=["base.png"], carriers=carriers),
            "multilayer": {"layers": dict(layers), "properties": dict(values or {})}}


class AMultilayerMaterial(unittest.TestCase):
    def test_takes_the_multilayer_shader_with_its_seven_samplers(self):
        chosen = kn5_materials.choose(multilayer())
        self.assertEqual(("ksMultilayer_fresnel_nm", False), (chosen.shader, chosen.alpha_tested))
        self.assertEqual(LAYERS, chosen.samplers)

    def test_its_properties_in_the_documented_order_with_the_descriptions_values(self):
        chosen = kn5_materials.choose(multilayer(values={"multR": 120, "magicMult": 2, "detailNMMult": 40}))
        self.assertEqual(["ksAmbient", "ksDiffuse", "ksSpecular", "ksSpecularEXP", "ksEmissive", "ksAlphaRef",
                          "multR", "multG", "multB", "multA", "magicMult", "fresnelC", "fresnelEXP", "fresnelMaxLevel",
                          "tarmacSpecularMultiplier", "detailNMMult"], [item.name for item in chosen.properties])
        values = dict(properties(chosen))
        self.assertEqual((120.0, 1.0, 2.0, 40.0), (values["multR"], values["multG"], values["magicMult"], values["detailNMMult"]))

    def test_a_missing_layer_or_an_unknown_property_is_refused(self):
        with self.assertRaisesRegex(ValueError, "txMask, txDetailNM"):
            kn5_materials.choose(multilayer({slot: image for slot, image in LAYERS.items() if slot not in {"txMask", "txDetailNM"}}))
        with self.assertRaisesRegex(ValueError, "unknown properties"):
            kn5_materials.choose(multilayer(values={"multX": 3}))

class AGlassPane(unittest.TestCase):
    def test_it_is_blended_not_cut_out_and_catches_a_highlight(self):
        pane = {"name": "roadside_noise_pane", "images": ["pane.png"], "blend": True, "glass": True,
                "inputs": {"base_color": ["pane.png"], "alpha": ["pane.png"], "normal": []},
                "carriers": [{"name": "VISUAL_x_pane", "generated_type": "roadside_barrier"}]}
        chosen = kn5_materials.choose(pane)
        self.assertEqual(("ksPerPixel", False, 1, 1), (chosen.shader, chosen.alpha_tested, chosen.blend_mode, chosen.depth_mode))
        self.assertEqual({"txDiffuse": "pane.png"}, chosen.samplers)
        values = dict(properties(chosen))
        self.assertEqual((kn5_materials.GLASS_SPECULAR, kn5_materials.GLASS_SPECULAR_EXP), (values["ksSpecular"], values["ksSpecularEXP"]))
        plain = dict(properties(kn5_materials.choose({**pane, "glass": False})))
        self.assertEqual(0.0, plain["ksSpecular"])


class ABlendedLayer(unittest.TestCase):
    def test_blends_its_alpha_writes_no_depth_and_cuts_nothing(self):
        chosen = kn5_materials.choose({"name": "weathering_facade", "images": ["dirt.png"], "blend": True,
                                       "inputs": {"base_color": ["dirt.png"], "alpha": ["dirt.png"], "normal": []},
                                       "carriers": [{"name": "BUILDINGS_0_0_blended", "generated_type": "building_detail"}]})
        self.assertEqual(("ksPerPixel", False, 1, 1), (chosen.shader, chosen.alpha_tested, chosen.blend_mode,
                                                       chosen.depth_mode))
        self.assertEqual({"txDiffuse": "dirt.png"}, chosen.samplers)


if __name__ == "__main__":
    unittest.main()
