"""Write a small made-up project folder: a ground, a road, a wall and a boundary."""

from pathlib import Path

import numpy as np

import support  # noqa: F401
from project_format.project import ProjectWriter, polygons_record

MATERIALS = ("terrain", "road", "gravel", "wall", "boundary")
CAMERAS = {"overview": {"location": [50.0, -80.0, 90.0], "target": [10.0, 5.0, 0.0], "lens": 45.0, "clip_start": 0.1, "clip_end": 2000.0},
           "viewport": {"location": [10.0, 5.0, 0.0], "distance": 120.0, "clip_start": 0.1, "clip_end": 4000.0}}
PACKAGE = {"schema_version": 1, "dataset_sources": [], "providers": {}, "georeference": {"latitude": 0.0, "longitude": 0.0},
           "route_length_m": 120.0, "pipeline_version": "test", "run_id": "sample", "road": {"closed": False, "width_m": 6.0, "run": "clockwise"},
           "water": {"materials": [], "type": "POND"}, "grass_fx": {}, "rain_fx": {"PUDDLES": ["road"], "ROUGH": ["terrain"]},
           "vegetation": {"export": "baked"}, "map": {"record": "road-edge:evaluated", "materials": ["road"]}}


def record(id, name, type, role="visual", faces=1, materials=("m",), x=0.0, collides=False, group="g"):
    """`faces` squares of 10 m side in a row along x."""
    vertices = [(x + 20 * number + dx, dy, 0.0) for number in range(faces) for dx, dy in ((0, 0), (10, 0), (10, 10), (0, 10))]
    return polygons_record(id=id, name=name, type=type, role=role, group=group, vertices=vertices,
                           faces=[[4 * number + k for k in range(4)] for number in range(faces)], materials=list(materials),
                           face_material=[number % len(materials) for number in range(faces)],
                           uvs=[[(0, 0), (1, 0), (1, 1), (0, 1)]] * faces, collides=collides)


def write_project(run: Path) -> None:
    run.mkdir(parents=True)
    writer = ProjectWriter(run)
    writer.add(record("native:visible-ground", "1GRASS_native_ground", "terrain", role="physical_visual", group="ground", materials=("terrain",)))
    writer.add(record("road-edge:evaluated", "VISUAL_road_edge", "road_evaluated", role="physical_visual", group="road", faces=2, materials=("road", "gravel")))
    writer.add(record("wall:one", "WALL_one", "retaining_wall", group="walls", materials=("wall",), collides=True))
    writer.add(record("boundary:selection", "1WALL_boundary_selection", "boundary", role="physical", group="boundaries", materials=("boundary",), collides=True))
    entries = {name: {"name": name, "images": {}, "files": {}, "colour": [0.2, 0.4, 0.3, 1.0], "span_m": [2.0, 2.0]} for name in MATERIALS}
    writer.section("materials", {"slots": {name: name for name in MATERIALS}, "materials": entries})
    writer.section("layers", {})
    writer.section("identity", {"schema_version": 1, "request_hash": "sample", "geometry_hash": writer.records_hash()})
    writer.section("cameras", CAMERAS)
    writer.section("own_buildings", {"report": {}, "set_aside": []})
    writer.attach("road_curve", {"parts": [], "base_width_m": 6.0, "part_stable_ids": []})
    writer.section("package", PACKAGE)
    spawn = {key: {"location": [5.0, 5.0, 0.0], "yaw_rad": 0.0, "location_ac": [5.0, 0.0, -5.0], "heading": [1.0, 0.0], "road_height_m": 0.0,
                   "heading_ac": [0.0, 0.0, 1.0]} for key in ("pit", "start", "hotlap")}
    spawn["timing"] = [{"left": [0.0, 5.0, 0.0], "right": [10.0, 5.0, 0.0]}]
    spawn["settings"] = {"spawn_height_above_road_m": 0.6, "vehicle_length_m": 4.5, "vehicle_width_m": 1.9}
    writer.section("spawn", spawn)
    writer.finish()
