"""The object types of a project and what the export does with each."""

from __future__ import annotations

from hashlib import sha256
import math
from typing import Iterable, Sequence

OVERVIEW_IMAGE = "camera_overview_generated.png"
OVERVIEW_RESOLUTION = (2560, 1440)
# Scaled for `ui/preview.png` by the build; the add-on has no image library.
PREVIEW_IMAGE = "overview_preview.png"

REPRESENTATION_SCHEMA_VERSION = 1
# Made by older versions; not to be taken for the imported scene.
EXPORT_SCENE_NAME = "AC Export"
EXPORT_PHYSICAL_COLLECTION = "Export Physical"
EXPORT_VISUAL_COLLECTION = "Export Visual"
ROAD_EVALUATED_COLLECTION = "Road Evaluated"
# `ROAD_ADAPTER_OBJECT` is stored in existing files; do not rename it.
ROAD_GENERATOR = "ntb_own_road"
ROAD_ADAPTER_OBJECT = "Road Centerline"
ROAD_ADAPTER_TYPE = "generator_input_adapter"  # its `generated_type`; older files give it another name
ROAD_PHYSICS_COLLECTION = "Road Physics"
# Buildings that stand on the road: hidden and not exported.
SET_ASIDE_COLLECTION = "Set Aside Buildings"
ROAD_EVALUATED_NAME = "VISUAL_road_edge"
ROAD_EVALUATED_STABLE_ID = "road-edge:evaluated"
# The faces with these materials or slots become objects of their own AC surface.
GRAVEL_MATERIAL = "railway_gravel_road"
RACE_CURB_SLOT = "race_curb"
RACE_CURB_MATERIAL = "ntb_race_kerb"
SHOULDER_SLOT = "road_shoulder"
SHOULDER_MATERIAL = "ntb_road_shoulder"
SHOULDER_FADE_SLOT = "road_shoulder_fade"
SHOULDER_FADE_MATERIAL = "ntb_road_shoulder_fade"
TREE_MATERIAL = "own_trees"

PHYSICAL_SURFACE_TYPES = frozenset({
    "road_surface", "road_branch", "road_edge", "road_junction", "road_junction_edge",
    "driveway", "driveway_edge", "driveway_junction", "driveway_junction_edge", "terrain",
})
# Drawn, but no surface to drive on. Those in ALWAYS_COLLIDING_TYPES still stop the car.
VISUAL_ONLY_TYPES = frozenset({
    "building_body", "building_detail", "rough_roof", "inferred_gable_roof", "reconstructed_roof",
    "vegetation", "bridge", "bridge_railing", "roadside_barrier", "roadside_furniture",
    "tunnel", "tunnel_floor",
    "tunnel_lamp",
    "retaining_wall",
    "weathering",
    "bridge_support",
    "hedge",
    "parking_lines",
    "railway",
    "road_markings",
    "shoulder_fade",
    "sports_pitch_lines", "sports_pitch_goals",
    "sidewalk",
    "generator_input_corner_kerb",
    "generator_input_junction_fill",
    "user_object",
})
BUILDING_TYPES = frozenset({"building_body", "building_detail", "rough_roof", "inferred_gable_roof", "reconstructed_roof"})
# A lamp post does not collide: a misplaced one would be an invisible obstacle.
ALWAYS_COLLIDING_TYPES = frozenset({"bridge_railing", "boundary", "roadside_barrier", "tunnel", "retaining_wall",
                                    "bridge_support"})


def collides_in_game(record_collides: bool | None, generated_type: object, building_collision: bool = False) -> bool:
    """Whether the object gets a wall's name. `record_collides` decides; the type only where that is None."""
    if record_collides is None:
        record_collides = generated_type in ALWAYS_COLLIDING_TYPES
    return bool(record_collides) or (building_collision and generated_type == "building_body")


# Collides but is never drawn: it keeps the car on the track's ground.
INVISIBLE_PHYSICAL_TYPES = frozenset({"boundary"})
# A closed solid, so its faces may point down.
SOLID_PHYSICAL_TYPES = frozenset({"boundary"})
# Never exported.
EXCLUDED_TYPES = frozenset({"source_photogrammetry", "generator_input_adapter", "conflict"})
# Covered by the finished road.
ROAD_COVERED_TYPES = frozenset({
    "road_surface", "road_branch", "road_edge", "road_junction", "road_junction_edge",
})
ROAD_PHYSICAL_TYPES = frozenset({"road_evaluated"})
# A sheet with solid kerbs: only the topmost faces must point up.
SHEET_WITH_SOLIDS_TYPES = frozenset({"road_evaluated"})
ROAD_PHYSICAL_EXPORT_NAME = "1ROAD_ntb"
EXPORT_ROLES = frozenset({"physical", "visual", "physical_visual"})

JOINED_MIN_CENTERLINE_COVERAGE = 0.98
JOINED_MAX_HEIGHT_DELTA_M = 0.10


def newell_normal(vertices: Sequence[Sequence[float]]) -> tuple[float, float, float]:
    """The normal of a polygon as Blender computes it."""
    nx = ny = nz = 0.0
    count = len(vertices)
    for index in range(count):
        current = vertices[index]
        following = vertices[(index + 1) % count]
        nx += (current[1] - following[1]) * (current[2] + following[2])
        ny += (current[2] - following[2]) * (current[0] + following[0])
        nz += (current[0] - following[0]) * (current[1] + following[1])
    length = math.sqrt(nx * nx + ny * ny + nz * nz)
    if length == 0.0:
        return (0.0, 0.0, 0.0)
    return (nx / length, ny / length, nz / length)


ORIENTATION_TOLERANCE = 1e-6  # a normal's z below minus this points down


def orientation_counts(normal_z_values: Iterable[float], tolerance: float = ORIENTATION_TOLERANCE) -> dict:
    counts = {"upward": 0, "downward": 0, "vertical": 0}
    for value in normal_z_values:
        if value > tolerance:
            counts["upward"] += 1
        elif value < -tolerance:
            counts["downward"] += 1
        else:
            counts["vertical"] += 1
    return counts


def mesh_digest(vertices: Iterable[Sequence[float]], faces: Iterable[Sequence[int]], precision: int = 4) -> str:
    """A hash of a mesh's geometry, independent of the object that carries it."""
    number = f"%.{precision}f"
    digest = sha256()
    digest.update("".join([",".join([number % float(value) for value in vertex]) + ";" for vertex in vertices]).encode("ascii"))
    digest.update(b"|")
    digest.update("".join([",".join([str(int(index)) for index in face]) + ";" for face in faces]).encode("ascii"))
    return digest.hexdigest()


def blender_mesh_digest(mesh) -> str:
    """`mesh_digest` of a Blender mesh."""
    from array import array

    coordinates = array("f", [0.0]) * (3 * len(mesh.vertices))
    mesh.vertices.foreach_get("co", coordinates)
    corners = array("i", [0]) * len(mesh.loops)
    mesh.loops.foreach_get("vertex_index", corners)
    starts = array("i", [0]) * len(mesh.polygons)
    totals = array("i", [0]) * len(mesh.polygons)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", totals)
    values = iter(coordinates)
    return mesh_digest(zip(values, values, values),
                       (corners[start:start + total] for start, total in zip(starts, totals)))


def record_mesh_digest(record) -> str:
    """`mesh_digest` of a record; equal to that of the mesh loaded from it."""
    import numpy as np

    vertices = record.vertices.astype(np.float32)
    starts = np.cumsum(record.face_sizes) - record.face_sizes
    corners = record.face_vertices
    return mesh_digest(((float(x), float(y), float(z)) for x, y, z in vertices),
                       (corners[start:start + size].tolist() for start, size in zip(starts.tolist(), record.face_sizes.tolist())))


def needs_uv_activation(layer_count: int, active_index: int) -> bool:
    """Whether a mesh has a UV map but none active, so that an exporter would not see it."""
    return layer_count > 0 and active_index < 0


def export_role_of(generated_type: str | None) -> str:
    """The role for a type: `physical`, `visual`, `physical_visual` or `excluded`."""
    if generated_type is None or generated_type in EXCLUDED_TYPES:
        return "excluded"
    if generated_type in INVISIBLE_PHYSICAL_TYPES:
        return "physical"
    if generated_type in ROAD_PHYSICAL_TYPES:
        return "physical_visual"
    if generated_type in PHYSICAL_SURFACE_TYPES:
        return "excluded" if generated_type in ROAD_COVERED_TYPES else "physical_visual"
    if generated_type in VISUAL_ONLY_TYPES:
        return "visual"
    return "excluded"


def is_exported(role: str | None) -> bool:
    """Whether a record of this role is in the KN5."""
    return role in EXPORT_ROLES


def is_drawn(role: str | None) -> bool:
    """Whether the game draws it."""
    return role in {"visual", "physical_visual"}


def export_collection_of(role: str | None) -> str | None:
    """The export collection of a role, or None."""
    if not is_exported(role):
        return None
    return EXPORT_VISUAL_COLLECTION if role == "visual" else EXPORT_PHYSICAL_COLLECTION


def hidden_in_review(role: str | None) -> bool:
    """Whether the scene hides objects of this role."""
    return role == "physical"


def is_scaffolding(hide_render: bool, role: str | None) -> bool:
    """Whether an object is kept in the file but neither rendered nor exported."""
    return bool(hide_render) and not is_exported(role)


def joined_status(part_metrics: Sequence[dict]) -> dict:
    """Whether the road's surface covers every part of the route."""
    if not part_metrics:
        return {"joined": False, "reason": "no_route_parts", "minimum_coverage": 0.0, "maximum_height_delta_m": None}
    # Ends and junctions are left out where the measurement allows it: a ray there misses the road without a gap in it.
    minimum_coverage = min(float(item.get("interior_coverage", item["centerline_coverage"])) for item in part_metrics)
    deltas = [
        float(item["interior_maximum_height_delta_m"]) if item.get("interior_maximum_height_delta_m") is not None else float(item["maximum_height_delta_m"])
        for item in part_metrics
        if item.get("interior_maximum_height_delta_m") is not None or item.get("maximum_height_delta_m") is not None
    ]
    maximum_delta = max(deltas) if deltas else None
    end_cap_misses = sum(int(item.get("end_cap_miss_count", 0)) for item in part_metrics)
    reasons = []
    if minimum_coverage < JOINED_MIN_CENTERLINE_COVERAGE:
        reasons.append("centerline_coverage_below_threshold")
    if maximum_delta is None or maximum_delta > JOINED_MAX_HEIGHT_DELTA_M:
        reasons.append("height_delta_above_threshold")
    return {
        "joined": not reasons,
        "reason": ",".join(reasons) if reasons else None,
        "minimum_coverage": round(minimum_coverage, 4),
        "maximum_height_delta_m": round(maximum_delta, 4) if maximum_delta is not None else None,
        "end_cap_miss_count": end_cap_misses,
        "junction_zone_maximum_height_delta_m": max(
            (float(item["junction_zone_maximum_height_delta_m"]) for item in part_metrics if item.get("junction_zone_maximum_height_delta_m") is not None),
            default=None,
        ),
        "judged_on": (
            "interior_stations_outside_junction_zones" if any(item.get("junction_zone_samples") for item in part_metrics)
            else "interior_stations" if any("interior_coverage" in item for item in part_metrics) else "all_stations"
        ),
        "thresholds": {"min_centerline_coverage": JOINED_MIN_CENTERLINE_COVERAGE, "max_height_delta_m": JOINED_MAX_HEIGHT_DELTA_M},
    }


def physical_orientation_issues(objects: Sequence[dict]) -> list[str]:
    """Names of drivable objects with faces that point down, through which the car would fall."""
    issues = []
    for item in objects:
        if item.get("export_role") not in {"physical", "physical_visual"}:
            continue
        generated_type = item.get("generated_type")
        if generated_type in SOLID_PHYSICAL_TYPES:
            continue
        if generated_type in SHEET_WITH_SOLIDS_TYPES:
            measured = item.get("driveable_topmost_downward")
            if measured is None or measured > 0:
                issues.append(item["name"])
            continue
        if item.get("blender_orientation", {}).get("downward", 0) > 0:
            issues.append(item["name"])
    return sorted(issues)


def representation_summary(representation: dict | None) -> dict:
    objects = (representation or {}).get("objects", [])
    by_role: dict[str, int] = {}
    for item in objects:
        by_role[item.get("export_role", "excluded")] = by_role.get(item.get("export_role", "excluded"), 0) + 1
    generator_input = (representation or {}).get("generator_input", {})
    return {
        "file": "representation.json" if representation else None,
        "objects": len(objects),
        "objects_by_export_role": dict(sorted(by_role.items())),
        "generator_input_status": generator_input.get("status"),
        "generator_input_joined": generator_input.get("joined", {}).get("joined") if generator_input.get("joined") else None,
        "physical_orientation_issues": physical_orientation_issues(objects),
    }
