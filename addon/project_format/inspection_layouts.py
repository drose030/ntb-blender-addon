"""Extra layouts of a track, each starting at a place the user chose.

A layout shares the track's big KN5 and adds a small one with only its spawn and timing nodes.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence
import math
import re

import numpy as np

from . import kn5 as kn5_format

# Wider than the default spawn's 10 m: these places are set by hand.
INSPECTION_SNAP_M = 30.0
LAYOUT_ID_LENGTH = 40
# The spawn nodes the game looks for, and the entry of the spawn plan for each.
SPAWN_NODES = ("AC_PIT_0", "AC_START_0", "AC_HOTLAP_START_0")
SPAWN_KEYS = ("pit", "start", "hotlap")


def layout_id(name: str) -> str:
    """A folder name the game accepts: lower case letters, digits and underscores."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return (cleaned or "inspection")[:LAYOUT_ID_LENGTH].strip("_") or "inspection"


def layout_ids(points: Sequence[dict[str, Any]], taken: Sequence[str] = ()) -> list[str]:
    """One distinct id per point, none of them in `taken`."""
    used = set(taken)
    ids = []
    for point in points:
        base = layout_id(str(point.get("folder") or point["name"]))
        candidate, number = base, 2
        while candidate in used:
            candidate = f"{base[:LAYOUT_ID_LENGTH - len(str(number)) - 1]}_{number}"
            number += 1
        used.add(candidate)
        ids.append(candidate)
    return ids


def heading_vector(heading_deg: float) -> list[float]:
    """East/north unit vector of a compass heading (0 north, 90 east)."""
    radians = math.radians(heading_deg)
    return [math.sin(radians), math.cos(radians)]


def spawn_request(point: dict[str, Any]) -> dict[str, Any]:
    """The point as a request to the spawn planner."""
    return {"pit": {"longitude": float(point["lon"]), "latitude": float(point["lat"]),
                    "direction": "forward", "heading": heading_vector(float(point["heading_deg"])),
                    **({"way_id": int(point["way_id"])} if point.get("way_id") is not None else {})}}


def point_key(entry: dict[str, Any]) -> tuple:
    """What identifies the point a layout was planned for."""
    return (str(entry.get("name", "")).strip(), round(float(entry["lon"]), 7), round(float(entry["lat"]), 7), round(float(entry["heading_deg"]), 3))


def layouts_of_points(points: Sequence[dict[str, Any]], layouts: Sequence[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """The held layouts that still match one of `points`, in the points' order."""
    held = {point_key(entry): entry for entry in layouts or ()}
    return [held[key] for key in (point_key(point) for point in points) if key in held]


def inspection_plans(
    points: Sequence[dict[str, Any]],
    plan_for: Callable[[dict[str, Any], dict[str, Any]], tuple[dict[str, Any], list[dict[str, Any]]]],
    settings: dict[str, Any],
    taken: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Plans the spawn of each point with `plan_for`. A point that cannot stand on the road gets a reason instead of a
    layout."""
    rules = {**settings, "user_snap_tolerance_m": max(float(settings["user_snap_tolerance_m"]), INSPECTION_SNAP_M)}
    plans = []
    for point, identifier in zip(points, layout_ids(points, taken)):
        entry: dict[str, Any] = {"name": str(point["name"]).strip(), "issue": point.get("issue"),
                                 "layout": identifier, "lon": point["lon"], "lat": point["lat"],
                                 "heading_deg": point["heading_deg"]}
        # A route offers several starts: the first without any problem, else the first without an error.
        requests = [{"pit": pit} for pit in point.get("pits") or ()] or [spawn_request(point)]
        if point.get("route"):
            entry["route"] = point["route"]
        chosen = None
        for requested in requests:
            plan, problems = plan_for(requested, rules)
            errors = [problem for problem in problems if problem["severity"] == "error"]
            if plan.get("source") != "user" and not errors:
                errors = [{"issue_id": "inspection-not-placed", "message": "the place was not placed on a road"}]
            clean = not errors and all(problem["issue_id"] == "spawn-near-junction" for problem in problems)
            if chosen is None or clean or (chosen[2] and not errors):
                chosen = (plan, problems, errors)
            if clean:
                break
        plan, problems, errors = chosen
        entry["problems"] = [{"issue_id": problem["issue_id"], "severity": problem["severity"],
                              "message": problem["message"]} for problem in problems]
        if errors:
            entry["status"] = "skipped"
            entry["reason"] = "; ".join(problem["message"] for problem in errors)
        else:
            entry["status"] = "planned"
            entry["spawn"] = plan
        plans.append(entry)
    return plans


def _matrix(location: Sequence[float], yaw_rad: float) -> np.ndarray:
    """World matrix of an empty turned `yaw_rad` about Z."""
    cosine, sine = math.cos(yaw_rad), math.sin(yaw_rad)
    matrix = np.eye(4)
    matrix[:2, :2] = [[cosine, -sine], [sine, cosine]]
    matrix[:3, 3] = [float(value) for value in location]
    return matrix


def spawn_empties(spawn: dict[str, Any]) -> list[kn5_format.Empty]:
    """The spawn and timing nodes the game looks for."""
    empties = [kn5_format.Empty(name, _matrix(spawn[key]["location"], spawn[key]["yaw_rad"]))
               for name, key in zip(SPAWN_NODES, SPAWN_KEYS)]
    for index, line in enumerate(spawn["timing"]):
        empties.append(kn5_format.Empty(f"AC_TIME_{index}_L", _matrix(line["left"], 0.0)))
        empties.append(kn5_format.Empty(f"AC_TIME_{index}_R", _matrix(line["right"], 0.0)))
    return empties


def write_spawn_kn5(path: Any, spawn: dict[str, Any]) -> None:
    """Writes a KN5 with the spawn and timing nodes alone."""
    with open(path, "wb") as output:
        kn5_format.write(output, [], {}, [], spawn_empties(spawn))
