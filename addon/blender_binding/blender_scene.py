"""The project as a Blender scene: `build_scene` is what the import runs; `main` is run by the NTB build only."""

from __future__ import annotations

from pathlib import Path
import json
import sys

from ..project_format.step_timing import StepClock
from .project_loader import open_project, realize as realize_record, realize_any
from .material_nodes import StageMaterials
from .scene_records import USER_ID
from ..project_format.materials import DEFAULT_UV_TILE_M, Table
from ..project_format.own_materials import OWN_TEXTURES, own_name
from ..project_format.representation import ROAD_ADAPTER_OBJECT, ROAD_ADAPTER_TYPE, ROAD_EVALUATED_STABLE_ID, ROAD_GENERATOR, REPRESENTATION_SCHEMA_VERSION, ROAD_PHYSICS_COLLECTION, SET_ASIDE_COLLECTION, ROAD_EVALUATED_COLLECTION, SHEET_WITH_SOLIDS_TYPES, hidden_in_review, is_drawn, is_scaffolding, needs_uv_activation, blender_mesh_digest, orientation_counts


REFERENCE_COLLECTION = "Source Reference"

# What a user added in Blender, when an exported folder is imported again.
ADDED_COLLECTION = "Added Objects"

REPORT_FILE = "report.json"


def required_section(project, name: str):
    data = project.section(name)
    if data is None:
        raise RuntimeError(f"The project holds no {name} (section {name}); build the project again with NTB")
    return data


def _load_ground(project, collections, materials) -> list:
    objects = []
    for row in project.rows_of(group="ground"):
        item, = realize_record(project.get(row["id"]), materials, collections["Terrain"])
        item["source_kind"] = "own_ground"
        item["source_adapter"] = "own_ground"
        objects.append(item)
    if not objects:
        raise RuntimeError("The own ground is missing from the project; build the project again with NTB")
    return objects


def _load_tunnels(project, collection, materials) -> None:
    data = required_section(project, "own_tunnels")
    for item in data["spans"]:
        if not item["built"]:
            continue
        stable = item["stable_id"]
        realize_record(project.get(stable), materials, collection)
        realize_record(project.get(stable + ":floor"), materials, collection)
        if item["wall"]:
            realize_record(project.get(stable + ":wall"), materials, collection)
        if item["lamps"]:
            realize_record(project.get(stable + ":lamp"), materials, collection)


def _arguments() -> tuple[Path, Path]:
    separator = sys.argv.index("--")
    return Path(sys.argv[separator + 1]), Path(sys.argv[separator + 2])


def _material_images(material) -> tuple:
    if material.node_tree is None:
        return ()
    return tuple(sorted(
        node.image.filepath for node in material.node_tree.nodes
        if node.bl_idname == "ShaderNodeTexImage" and node.image is not None
    ))


def _merge_duplicate_materials() -> dict:
    """Points copies (`concrete.002`) back at their original, but only where both sample the same images."""
    import bpy

    merged = {}
    for item in list(bpy.data.materials):
        base_name, _, suffix = item.name.rpartition(".")
        original = bpy.data.materials.get(base_name) if suffix.isdigit() and base_name else None
        if original is None or original is item or item.library is not None:
            continue
        if _material_images(original) != _material_images(item) or not _material_images(item):
            continue
        item.user_remap(original)
        merged[item.name] = base_name
        if item.users == 0:
            bpy.data.materials.remove(item)
    return dict(sorted(merged.items()))


REACH_FOR_GROUND_M = 4.0


def _appearance_report(report: dict, materials: StageMaterials, section: dict) -> dict:
    if not report.get("enabled"):
        return {**report, "materials": []}
    names = set(section.get("looks") or {}) | set(section.get("weathering_materials") or {})
    made = [name for name in materials.made if name in names or name.startswith("detail_")]
    tinted = sorted({Path(materials.table.materials[name]["images"]["albedo"]).stem for name in made if name in (section.get("looks") or {})})
    return {**report, "materials": made, "tinted_textures": tinted}


def _hedge_state(material: Any, objects: list) -> dict:
    built = [item for item in objects if item.get("generated_type") == "hedge" and item.type == "MESH"]
    image = ""
    if material is not None and material.node_tree is not None:
        image = next((node.image.name for node in material.node_tree.nodes
                      if node.type == "TEX_IMAGE" and node.image is not None), "")
    on_the_hedges = all(material in list(item.data.materials) for item in built) if material is not None else False
    return {
        "objects": len(built),
        "faces": sum(len(item.data.polygons) for item in built),
        "material": material.name if material is not None else "",
        "texture": image,
        "textured": bool(built) and bool(image) and on_the_hedges,
    }


def _load_conflicts(project, collection, materials) -> dict:
    built = []
    for row in project.rows_of(group="conflicts"):
        record = project.get(row["id"])
        item, = realize_record(record, materials, collection)
        item["conflict_reason"] = record.attributes.get("reason", "")
        item["conflict_kind"] = record.attributes.get("kind", "")
        item["exclude_from_game_export"] = True
        built.append({"name": item.name, "stable_id": item["stable_id"], "reason": item["conflict_reason"], "kind": item["conflict_kind"],
                      "polygons": len(item.data.polygons)})
    return {"status": "marked", "objects": len(built), "items": built} if built else {"status": "none", "objects": 0}


def _build_set_aside(handles: list, collection) -> dict:
    """Buildings that stand on the road: kept in a hidden collection and out of the export, each under an empty."""
    import bpy
    from mathutils import Matrix

    built = []
    for building in handles:
        handle = bpy.data.objects.new("SETASIDE_" + building["stable_id"].replace(":", "_"), None)
        handle.empty_display_type = "ARROWS"
        handle.location = tuple(float(value) for value in building["location"])
        collection.objects.link(handle)
        parts = [item for item in collection.objects
                 if item.get("stable_id", "").startswith(building["stable_id"] + ":")]
        for target in [handle, *parts]:
            target["set_aside_reason"] = building["reason"]
            target["road_overlap_m2"] = float(building["road_overlap_m2"] or 0.0)
            target["exclude_from_game_export"] = True
            target["physical"] = False
        handle["stable_id_of"] = building["stable_id"]
        # `matrix_world` is stale until the scene updates, so the inverse comes from the location.
        inverse = Matrix.Translation(handle.location).inverted()
        for target in parts:
            target.parent = handle
            target.matrix_parent_inverse = inverse
        built.append({"stable_id": building["stable_id"], "handle": handle.name, "objects": len(parts),
                      "reason": building["reason"], "road_overlap_m2": building["road_overlap_m2"]})
    return {"status": "built" if built else "none", "buildings": len(built), "items": built}


def _finished_roads(project) -> list:
    """The road, then what a user split off or copied from it."""
    rows = project.rows_of(group="road", type="road_evaluated")
    if not rows:
        raise RuntimeError("The project holds no finished road; build the project again with NTB")
    return [project.get(row["id"]) for row in sorted(rows, key=lambda row: row["id"] != ROAD_EVALUATED_STABLE_ID)]


def _road_curve(project, collections):
    """The road's centre lines as a curve object, and the ids of its parts."""
    import bpy

    data = project.attachment("road_curve")
    if data is None:
        raise RuntimeError("The project holds no road curve (section road_curve); build the project again with NTB")
    curve_data = bpy.data.curves.new(ROAD_ADAPTER_OBJECT, "CURVE")
    curve_data.dimensions = "3D"
    for part in data["parts"]:
        centerline = part["line"]
        radii = [value / data["base_width_m"] for value in part["widths_m"]] if part["widths_m"] else [1.0] * len(centerline)
        spline = curve_data.splines.new("POLY")
        spline.points.add(len(centerline) - 1)
        for position, (point, coordinate) in enumerate(zip(spline.points, centerline)):
            point.co = (*coordinate, 1.0)
            point.radius = radii[min(position, len(radii) - 1)]
        spline.use_cyclic_u = bool(part["closed"])
    track_object = bpy.data.objects.new(ROAD_ADAPTER_OBJECT, curve_data)
    collections["Generator Input"].objects.link(track_object)
    track_object.display_type = "WIRE"
    track_object.hide_render = True
    return track_object, list(data["part_stable_ids"])


def _realize_road(project, curve, collections, materials, part_ids: list):
    record, *others = _finished_roads(project)
    road, = realize_record(record, materials, collections[ROAD_EVALUATED_COLLECTION])
    curve["stable_id"] = "road-edge:primary"
    curve["generated_type"] = ROAD_ADAPTER_TYPE
    curve["asset_version"] = ROAD_GENERATOR
    curve["source_route_ids"] = json.dumps(part_ids)
    road["asset_version"] = ROAD_GENERATOR
    road["source_route_ids"] = json.dumps(part_ids)
    road["source_adapter"] = curve.name
    for other in others:
        realize_record(other, materials, collections[ROAD_EVALUATED_COLLECTION])
    return road


def _load_bridges(project, collection, materials) -> None:
    planned = project.section("own_bridges")
    if planned is None:
        return
    for item in planned["spans"]:
        if "deck" not in item["objects"]:
            continue
        for name in ("deck", "railing", "supports"):
            if name in item["objects"]:
                realize_record(project.get(item["objects"][name]), materials, collection)


def _load_roadside(project, collection, materials) -> None:
    painted = project.section("painted_streets")
    if painted is not None and painted.get("object"):
        realize_record(project.get(painted["object"]), materials, collection)
    for row in project.rows_of(group="roadside"):
        if row["id"].startswith("detail:"):
            realize_record(project.get(row["id"]), materials, collection)
    data = project.section("own_roadside")
    if data is None:
        return
    for item in data["lines"]:
        for record_id in item["objects"]:
            realize_record(project.get(record_id), materials, collection)
    for row in project.rows_of(group="roadside", type="roadside_furniture"):
        if not row["id"].startswith("detail:"):
            realize_record(project.get(row["id"]), materials, collection)


def _load_railways(project, collection, materials) -> None:
    if project.section("own_railways") is None:
        return
    for row in project.rows_of(group="railways"):
        realize_record(project.get(row["id"]), materials, collection)


def _load_hedges(project, collection, materials) -> None:
    for row in project.rows_of(group="hedges"):
        realize_any(project.get(row["id"]), materials, collection)


def _load_vegetation(project, collections: dict, materials) -> None:
    for group, collection in (("vegetation", collections["Vegetation"]), ("vegetation_detected", collections[DETECTED_VEGETATION_COLLECTION])):
        for row in project.rows_of(group=group):
            realize_any(project.get(row["id"]), materials, collection)


def _load_paint(project, group: str, collection, materials) -> None:
    for row in project.rows_of(group=group):
        if row["faces"]:
            realize_record(project.get(row["id"]), materials, collection)


def _load_added(project, scene, materials) -> None:
    """The objects a user added before the project was exported and imported again."""
    import bpy

    missing = [row_id for row_id in unrealized_records(project, scene) if row_id.startswith(USER_ID) and project.rows[row_id]["faces"]]
    if missing:
        collection = bpy.data.collections.new(ADDED_COLLECTION)
        scene.collection.children.link(collection)
        for row_id in missing:
            realize_any(project.get(row_id), materials, collection)


DETECTED_VEGETATION_COLLECTION = "Detected Vegetation"


def load_construction(project, collections: dict, materials: StageMaterials, result: dict, lap, scene) -> None:
    if result.get("status") != "completed":
        return
    curve, part_ids = _road_curve(project, collections)
    _realize_road(project, curve, collections, materials, part_ids)
    lap("road_evaluate")
    _load_ground(project, collections, materials)
    lap("ground_finish")
    if (result.get("tunnels") or {}).get("status") == "completed":
        _load_tunnels(project, collections["Bridges"], materials)
    lap("tunnels")
    _load_bridges(project, collections["Bridges"], materials)
    lap("bridges")
    _load_railways(project, collections["Roadside"], materials)
    lap("railways")
    _load_hedges(project, collections["Vegetation"], materials)
    lap("hedges")
    _load_vegetation(project, collections, materials)
    lap("vegetation")
    _load_roadside(project, collections["Roadside"], materials)
    lap("roadside")
    _load_paint(project, "bays", collections["Roads"], materials)
    lap("parking_lines")
    _load_paint(project, "markings", collections["Roads"], materials)
    lap("road_markings")
    if project.rows_of(group="pitches"):
        _load_paint(project, "pitches", collections["Roads"], materials)
        lap("sports_pitches")
    scene.display.shading.color_type = "TEXTURE"
    lap("construction_rest")


def read_construction(run_directory: Path) -> dict:
    """The construction's result from the run's `report.json`."""
    report_path = Path(run_directory) / REPORT_FILE
    try:
        result = json.loads(report_path.read_text(encoding="utf-8")).get("generator_input")
    except (OSError, ValueError):
        result = None
    if not isinstance(result, dict) or "status" not in result:
        raise RuntimeError(f"The project was not finished by NTB ({REPORT_FILE} has no `generator_input`); build the project again with NTB")
    return result


def check_project(project) -> tuple[dict, dict, Table]:
    """Raises for a project or a file the import cannot work with, before anything is made."""
    import bpy

    identity = required_section(project, "identity")
    cameras = required_section(project, "cameras")
    table = Table.of(project)
    if any(candidate.get("project_directory") for candidate in bpy.data.scenes):
        raise RuntimeError("This file already holds a scene named for an imported project: a project was imported into it; open a new file or remove that scene first")
    return identity, cameras, table


def build_scene(project, run_directory: Path, scene, construction: dict, *, lap=lambda name: None, report: bool = False) -> dict | None:
    """The project as objects, materials and collections in `scene`. `lap(name)` is called after each step. With
    `report` it returns measurements of the scene, without it None."""
    import bpy
    from mathutils import Vector

    generator_input_result = construction
    identity, cameras, table = check_project(project)
    scene.unit_settings.system = "METRIC"
    collections = {}
    for name in ["Roads", "Terrain", "Buildings", "Vegetation", DETECTED_VEGETATION_COLLECTION, "Roadside", "Bridges", "Boundaries", "Conflicts", REFERENCE_COLLECTION, "Cameras", "Generator Input", ROAD_EVALUATED_COLLECTION, SET_ASIDE_COLLECTION]:
        collection = bpy.data.collections.new(name)
        scene.collection.children.link(collection)
        collections[name] = collection
    collections[REFERENCE_COLLECTION]["reference_only"] = True
    collections[REFERENCE_COLLECTION]["exclude_from_game_export"] = True
    collections[SET_ASIDE_COLLECTION]["exclude_from_game_export"] = True

    stage_materials = StageMaterials(table, run_directory)

    lap("setup")
    for row in project.rows_of(group="reference"):
        item, = realize_record(project.get(row["id"]), stage_materials, collections[REFERENCE_COLLECTION])
        item["reference_only"] = True
        item["exclude_from_game_export"] = True
        item["physical"] = False
        item.hide_select = True
    for row in project.rows_of(group="walls"):
        realize_record(project.get(row["id"]), stage_materials, collections["Bridges"])
    for row in project.rows_of(group="boundaries"):
        realize_record(project.get(row["id"]), stage_materials, collections["Boundaries"])

    lap("meshes")
    building_section = required_section(project, "own_buildings")
    for group, target in (("buildings", collections["Buildings"]), ("set_aside", collections[SET_ASIDE_COLLECTION])):
        for row in project.rows_of(group=group):
            realize_any(project.get(row["id"]), stage_materials, target)
    set_aside_result = _build_set_aside(building_section.get("set_aside", []), collections[SET_ASIDE_COLLECTION])

    lap("buildings")
    load_construction(project, collections, stage_materials, generator_input_result, lap, scene)

    appearance_counts = _appearance_report(dict(building_section["report"]), stage_materials, building_section)

    conflicts_result = _load_conflicts(project, collections["Conflicts"], stage_materials)
    collections["Conflicts"]["exclude_from_game_export"] = True

    overview = cameras["overview"]
    overview_location, overview_target, overview_lens = overview["location"], overview["target"], overview["lens"]

    def camera(name, location, target, lens=45):
        camera_data = bpy.data.cameras.new(name)
        camera_data.lens = lens
        camera_data.clip_start, camera_data.clip_end = overview["clip_start"], overview["clip_end"]
        camera_object = bpy.data.objects.new(name, camera_data)
        collections["Cameras"].objects.link(camera_object)
        camera_object.location = location
        direction = Vector(target) - camera_object.location
        camera_object.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return camera_object

    overview_camera = camera("overview", overview_location, overview_target, overview_lens)
    generated_collection_names = ["Roads", "Terrain", "Buildings", "Vegetation", DETECTED_VEGETATION_COLLECTION, "Roadside", "Bridges", "Boundaries", "Conflicts", ROAD_EVALUATED_COLLECTION]

    lap("conflicts_and_cameras")
    # Not on import: a user's own `Name.001` must stay.
    merged_materials = _merge_duplicate_materials() if report else {}
    own_names = {own_name(base) for base in OWN_TEXTURES}
    own_materials = {"source": "own", "swapped": {}, "materials": sorted(item.name for item in bpy.data.materials if item.name in own_names)}
    lap("materials_merge")
    mapped_walls = ((project.section("own_ground") or {}).get("land_cover") or {}).get("mapped_walls") or {"status": "off", "faces": 0}
    lap("mapped_walls")
    layers = project.section("layers") or {}
    road_layers = layers.get("road")
    construction_failed = generator_input_result.get("status") == "failed"
    if construction_failed:
        print(f"The native construction failed: {generator_input_result.get('message')}", file=sys.stderr)
    lap("road_layers")
    # A mesh made from geometry node instances lists its UV map but has none active, and an exporter that reads
    # `uv_layers.active` then finds no UVs.
    uv_activated = {}
    for item in scene.collection.all_objects:
        if item.type != "MESH" or not item.get("stable_id"):
            continue
        mesh = item.data
        if not needs_uv_activation(len(mesh.uv_layers), mesh.uv_layers.active_index):
            continue
        mesh.uv_layers.active_index = 0
        kind = item.get("generated_type") or "unknown"
        entry = uv_activated.setdefault(kind, {"objects": 0, "faces": 0})
        entry["objects"] += 1
        entry["faces"] += len(mesh.polygons)

    lap("uv_activation")
    uv_generated = {}
    unmapped = sorted(item.name for item in scene.collection.all_objects
                      if item.type == "MESH" and item.get("stable_id") and item.data.polygons and not item.data.uv_layers
                      and ((item.get("generated_type") or "") in DEFAULT_UV_TILE_M or "roof" in (item.get("generated_type") or "")))
    if unmapped:
        raise RuntimeError(f"{len(unmapped)} generated meshes have no UV map ({', '.join(unmapped[:5])}); build the project again with NTB")
    lap("uvs")
    ground_layers = layers.get("ground")
    lap("ground_layers")
    concrete_weathering = layers.get("concrete_weathering")
    for row in project.rows_of(group="weathering"):
        realize_record(project.get(row["id"]), stage_materials, collections["Bridges"])
    lap("concrete_weathering")
    _load_added(project, scene, stage_materials)
    generated_objects = [item for item in scene.collection.all_objects if item.get("stable_id")]
    for item in generated_objects:
        role = "excluded" if item.get("exclude_from_game_export") else str(item.get("role") or "excluded")
        item["export_role"] = role
        if hidden_in_review(role):
            item.hide_render = True

    lap("export_roles")
    scene.camera = overview_camera
    collections[REFERENCE_COLLECTION].hide_render = True
    collections[REFERENCE_COLLECTION].hide_viewport = True
    for collection_name in generated_collection_names:
        collections[collection_name].hide_render = False
        collections[collection_name].hide_viewport = False
    road_physics = bpy.data.collections.new(ROAD_PHYSICS_COLLECTION)
    collections["Roads"].children.link(road_physics)
    for item in list(collections["Roads"].objects):
        if is_scaffolding(item.hide_render, item.get("export_role")):
            collections["Roads"].objects.unlink(item)
            road_physics.objects.link(item)
    road_physics.hide_viewport = True
    collections["Generator Input"].hide_viewport = True
    # `hide_render` does not hide an object in the viewport.
    for item in generated_objects:
        if hidden_in_review(item.get("export_role")):
            item.hide_set(True, view_layer=scene.view_layers[0])
    collections["Cameras"].hide_viewport = True
    collections["Conflicts"].hide_viewport = True
    collections[SET_ASIDE_COLLECTION].hide_viewport = True
    collections[SET_ASIDE_COLLECTION].hide_render = True
    scene.camera = overview_camera

    viewport = cameras["viewport"]
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            space = area.spaces.active
            space.clip_start = viewport["clip_start"]
            space.clip_end = viewport["clip_end"]
            space.region_3d.view_location = Vector(viewport["location"])
            space.region_3d.view_distance = viewport["distance"]
            space.region_3d.view_rotation = overview_camera.rotation_euler.to_quaternion()
            space.region_3d.view_perspective = "PERSP"

    unrealized = json.dumps(unrealized_records(project, scene))
    scene["schema_version"] = identity["schema_version"]
    scene["request_hash"] = identity["request_hash"]
    scene["geometry_hash"] = identity["geometry_hash"]
    scene["project_sha256"] = project.sha256
    scene["generation_status"] = "generated"
    scene["generator_input_status"] = generator_input_result["status"]
    scene["project_directory"] = str(Path(run_directory).resolve())
    scene["unrealized_records"] = unrealized

    scene["saved_view"] = {
        "target": viewport["location"],
        "distance": viewport["distance"],
        "clip_start": viewport["clip_start"],
        "clip_end": viewport["clip_end"],
    }
    representation = None
    if report:
        def describe(item):
            row = {
                "name": item.name,
                "object_type": item.type,
                "stable_id": item.get("stable_id"),
                "generated_type": item.get("generated_type"),
                "source_kind": item.get("source_kind"),
                "source_route_id": item.get("source_route_id") or None,
                "source_route_ids": json.loads(item.get("source_route_ids", "[]")) if item.get("source_route_ids") else ([item.get("source_route_id")] if item.get("source_route_id") else []),
                "source_way_ids": json.loads(item.get("source_way_ids", "[]")) if item.get("source_way_ids") else [],
                "collections": sorted(collection.name for collection in item.users_collection),
                "export_role": item.get("export_role"),
                "render_in_game": is_drawn(item.get("export_role")),
                "review_render_hidden": hidden_in_review(item.get("export_role")),
                "hide_render": item.hide_render,
                "hide_viewport": item.hide_viewport,
            }
            if item.type == "MESH":
                mesh = item.data
                row["vertices"] = len(mesh.vertices)
                row["polygons"] = len(mesh.polygons)
                row["mesh_sha256"] = blender_mesh_digest(mesh)
                row["blender_orientation"] = orientation_counts(polygon.normal.z for polygon in mesh.polygons)
                if item.get("generated_type") in SHEET_WITH_SOLIDS_TYPES:
                    row["driveable_topmost_downward"] = generator_input_result.get("driveable_topmost_downward")
                row["materials"] = [material.name for material in mesh.materials if material is not None]
            elif item.type == "CURVE":
                row["evaluated_polygons"] = generator_input_result.get("generated_polygons", 0)
                row["modifiers"] = [modifier.node_group.name if modifier.type == "NODES" and modifier.node_group else modifier.type for modifier in item.modifiers]
            return row

        lap("view_and_identity")
        representation = {
            "schema_version": REPRESENTATION_SCHEMA_VERSION,
            "request_hash": identity["request_hash"],
            "geometry_hash": identity["geometry_hash"],
            "project_sha256": project.sha256,
            "review_scene": scene.name,
            "uv_generated": uv_generated,
            "mapped_walls": mapped_walls,
            "uv_activated": uv_activated,
            "building_appearance": appearance_counts,
            "merged_materials": merged_materials,
            "own_materials": own_materials,
            "road_layers": road_layers,
            "ground_layers": ground_layers,
            "concrete_weathering": concrete_weathering,
            "generator_input": generator_input_result,
            "hedges": _hedge_state(bpy.data.materials.get("hedge"), generated_objects),
            "conflicts": conflicts_result,
            "set_aside_buildings": set_aside_result,
            "objects": sorted((describe(item) for item in generated_objects), key=lambda row: row["name"]),
        }
    lap("describe")
    return representation


def unrealized_records(project, scene) -> list[str]:
    """The ids of the records that got no object. The export must carry them over: the user did not delete them."""
    made = {item.get("record_id") for item in scene.collection.all_objects}
    return sorted(set(project.rows) - made)


def construction_of(run_directory: Path, project) -> dict:
    """The construction's result: from the report where the folder has one, else from the project itself."""
    from ..project_format import export_evidence

    if (Path(run_directory) / REPORT_FILE).is_file():
        return read_construction(run_directory)
    road = bool(project.rows_of(group="road", type="road_evaluated"))
    evidence = export_evidence.load(Path(run_directory))
    tunnels = project.section("own_tunnels")
    return {"status": "completed" if road else "failed", "message": None if road else "the project holds no finished road",
            "joined": {"joined": bool(evidence.joined) if evidence is not None else road},
            "tunnels": {"status": "completed" if tunnels and tunnels.get("spans") else "none"}, "generated_polygons": 0}


def main() -> None:
    import bpy

    run_directory, output_path = _arguments()
    project = open_project(run_directory)
    required_section(project, "identity")
    required_section(project, "cameras")
    Table.of(project)
    construction = read_construction(run_directory)
    clock = StepClock(lambda line: print(line, flush=True))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    representation = build_scene(project, run_directory, scene, construction, lap=clock.lap, report=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(output_path))
    clock.lap("save")
    (output_path.parent / "blender_adapter_result.json").write_text(json.dumps({"generator_input": construction, "representation": representation, "step_timings": clock.laps}, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
