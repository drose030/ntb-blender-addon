"""The Blender materials of the project's material table."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from ..project_format.folder_files import inside
from ..project_format.materials import Table
from ..project_format.own_materials import SPAN_PROPERTY


DISPLAY_GAMMA = 2.2
# On a material made here: the table entry it was made from, and its `look` then.
ENTRY_PROPERTY = "ntb_entry"
LOOK_PROPERTY = "ntb_look"
DETAIL_SAMPLERS = ("txDetailR", "txDetailG", "txDetailB", "txDetailA")


def multilayer(entry: Mapping[str, Any], run_directory: Path):
    """The material of a multilayer tile, as node tree of the game's blend: base * (R*detailR + G*detailG + B*detailB +
    A*detailA) * magicMult."""
    import bpy

    layers, properties = entry["multilayer"]["layers"], entry["multilayer"]["properties"]
    side_m, origin = entry["multilayer"]["side_m"], tuple(entry["multilayer"]["origin_m"])
    material = bpy.data.materials.new(entry["name"])
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    uv = nodes.new("ShaderNodeTexCoord").outputs["UV"]

    def image(path: str, label: str, per_metre: float | None = None):
        node = nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(str(inside(run_directory, path)), check_existing=True)
        node.image.colorspace_settings.name = "Non-Color"
        node.label = label
        vector = uv
        if per_metre is not None:
            mapping = nodes.new("ShaderNodeMapping")
            repeat = per_metre * side_m
            mapping.inputs["Scale"].default_value = (repeat, repeat, 1.0)
            mapping.inputs["Location"].default_value = (origin[0] * per_metre, origin[1] * per_metre, 0.0)
            links.new(uv, mapping.inputs["Vector"])
            vector = mapping.outputs["Vector"]
        links.new(vector, node.inputs["Vector"])
        return node

    def vector_math(operation: str, a, b=None, scale=None):
        node = nodes.new("ShaderNodeVectorMath")
        node.operation = operation
        links.new(a, node.inputs[0])
        if b is not None:
            links.new(b, node.inputs[1])
        if scale is not None:
            if isinstance(scale, float):
                node.inputs["Scale"].default_value = scale
            else:
                links.new(scale, node.inputs["Scale"])
        return node.outputs[0]

    base = image(layers["txDiffuse"], "txDiffuse")
    mask = image(layers["txMask"], "txMask")
    mask.image.alpha_mode = "CHANNEL_PACKED"
    weights = nodes.new("ShaderNodeSeparateColor")
    links.new(mask.outputs["Color"], weights.inputs["Color"])
    weight_of = {"txDetailR": weights.outputs[0], "txDetailG": weights.outputs[1], "txDetailB": weights.outputs[2], "txDetailA": mask.outputs["Alpha"]}
    total = None
    for slot in DETAIL_SAMPLERS:
        detail = image(layers[slot], slot, properties["mult" + slot[-1]])
        term = vector_math("SCALE", detail.outputs["Color"], scale=weight_of[slot])
        total = term if total is None else vector_math("ADD", total, term)
    colour = vector_math("SCALE", vector_math("MULTIPLY", base.outputs["Color"], total), scale=float(properties["magicMult"]))
    gamma = nodes.new("ShaderNodeGamma")
    gamma.inputs["Gamma"].default_value = DISPLAY_GAMMA
    links.new(colour, gamma.inputs["Color"])
    normal = image(layers["txDetailNM"], "txDetailNM", properties["detailNMMult"])
    normal_map = nodes.new("ShaderNodeNormalMap")
    links.new(normal.outputs["Color"], normal_map.inputs["Color"])
    shader = nodes.new("ShaderNodeBsdfPrincipled")
    shader.inputs["Roughness"].default_value = entry.get("roughness", 0.85)
    links.new(gamma.outputs["Color"], shader.inputs["Base Color"])
    links.new(normal_map.outputs["Normal"], shader.inputs["Normal"])
    output = nodes.new("ShaderNodeOutputMaterial")
    links.new(shader.outputs["BSDF"], output.inputs["Surface"])
    return material


def build(entry: Mapping[str, Any], run_directory: Path):
    """A new Blender material for an entry of the table."""
    import bpy

    if entry.get("multilayer"):
        return multilayer(entry, run_directory)
    material = bpy.data.materials.new(entry["name"])
    for key, value in (entry.get("properties") or {}).items():
        material[key] = value
    if entry.get("span_m"):
        material[SPAN_PROPERTY] = list(entry["span_m"])
    if entry.get("colour"):
        material.diffuse_color = tuple(entry["colour"])
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    images = entry["images"]
    shader = next((node for node in nodes if node.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    if images.get("albedo") or images.get("normal"):
        nodes.clear()
        shader = nodes.new("ShaderNodeBsdfPrincipled")
        output = nodes.new("ShaderNodeOutputMaterial")
        links.new(shader.outputs["BSDF"], output.inputs["Surface"])
    for name, value in (("Roughness", entry.get("roughness")), ("Metallic", entry.get("metallic"))):
        if value is not None:
            shader.inputs[name].default_value = value
    base = entry.get("base_colour") or (None if images.get("albedo") else entry.get("colour"))
    if base:
        shader.inputs["Base Color"].default_value = tuple(base)
    if entry.get("glow"):
        *colour, strength = entry["glow"]
        shader.inputs["Emission Color"].default_value = tuple(colour)
        shader.inputs["Emission Strength"].default_value = strength
    if images.get("albedo"):
        albedo = nodes.new("ShaderNodeTexImage")
        albedo.image = bpy.data.images.load(str(inside(run_directory, images["albedo"])), check_existing=True)
        colour = albedo.outputs["Color"]
        if "ntb_brightness" in (entry.get("properties") or {}):
            brightness = float(entry["properties"]["ntb_brightness"])
            step = nodes.new("ShaderNodeMix")
            step.data_type, step.blend_type = "RGBA", "MULTIPLY"
            step.inputs["Factor"].default_value = 1.0
            step.inputs["B"].default_value = (brightness, brightness, brightness, 1.0)
            links.new(colour, step.inputs["A"])
            colour = step.outputs["Result"]
        links.new(colour, shader.inputs["Base Color"])
        if entry.get("alpha"):
            links.new(albedo.outputs["Alpha"], shader.inputs["Alpha"])
    if images.get("normal"):
        normal = nodes.new("ShaderNodeTexImage")
        normal.image = bpy.data.images.load(str(inside(run_directory, images["normal"])), check_existing=True)
        normal.image.colorspace_settings.name = "Non-Color"
        normal_map = nodes.new("ShaderNodeNormalMap")
        links.new(normal.outputs["Color"], normal_map.inputs["Color"])
        links.new(normal_map.outputs["Normal"], shader.inputs["Normal"])
    for name, value in (entry.get("render") or {}).items():
        if hasattr(material, name):
            setattr(material, name, value)
    return material


def look(material) -> str:
    """A hash of what the user can change in a material: its nodes, values, images and links. Of the Principled shader only
    the inputs `build` sets count, because other Blender versions may have other inputs."""
    tree = material.node_tree
    known = ("Base Color", "Roughness", "Metallic", "Alpha", "Emission Color", "Emission Strength")

    def value(socket):
        held = getattr(socket, "default_value", None)
        if held is None or isinstance(held, (str, bool, int)):
            return held if not isinstance(held, str) else None
        return round(held, 4) if isinstance(held, float) else [round(float(number), 4) for number in held] if hasattr(held, "__len__") else None

    def described(node):
        image = getattr(node, "image", None)
        shown = [(socket.name, value(socket)) for socket in node.inputs
                 if not socket.is_linked and (node.bl_idname != "ShaderNodeBsdfPrincipled" or socket.name in known)]
        return [node.bl_idname, image.filepath.replace("\\", "/").rsplit("/", 1)[-1] if image is not None else None, shown]

    nodes = sorted((json.dumps(described(node)) for node in tree.nodes)) if tree else []
    links = sorted([link.from_node.bl_idname, link.from_socket.name, link.to_node.bl_idname, link.to_socket.name] for link in tree.links) if tree else []
    seen = [[round(float(number), 4) for number in material.diffuse_color], nodes, links]
    return hashlib.sha256(json.dumps(seen).encode("utf-8")).hexdigest()


def repainted(image, known: set[str]) -> bool:
    """Whether an image was painted on in Blender; `known` are the checksums of the table's files."""
    if image.is_dirty:
        return True
    return image.packed_file is not None and hashlib.sha256(image.packed_file.data).hexdigest() not in known


def was_changed(material, entry: Mapping[str, Any]) -> bool:
    """Whether a material looks different from what was made of its entry. Files of older versions cannot tell."""
    known = {spec.get("sha256") for spec in (entry.get("files") or {}).values()}
    images = {node.image for node in (material.node_tree.nodes if material.node_tree else ()) if getattr(node, "image", None) is not None}
    return (material.get(LOOK_PROPERTY) not in (None, look(material))) or (bool(known) and any(repainted(image, known) for image in images))


class StageMaterials:
    """The table's Blender materials, each made when a slot first asks for it."""

    def __init__(self, table: Table, run_directory: Path):
        self.table = table
        self.directory = Path(run_directory)
        self.made: list[str] = []

    def material(self, slot: str):
        """The slot's material and the metres one tile of its texture spans."""
        import bpy

        entry = self.table.entry(slot)
        if entry is None:
            return None, (1.0, 1.0)
        item = bpy.data.materials.get(entry["name"])
        if item is None:
            item = build(entry, self.directory)
            item[ENTRY_PROPERTY], item[LOOK_PROPERTY] = entry["name"], look(item)
            self.made.append(entry["name"])
        return item, self.table.span(slot)

    def named(self, slot: str):
        return self.material(slot)[0]

    def __call__(self, slot: str):
        return self.material(slot)
