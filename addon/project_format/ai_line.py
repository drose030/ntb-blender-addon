"""The AI line: from the sidecar `ai_line/ai_line.json` to the game's `ai/fast_lane.ai`.

Layout of `fast_lane.ai` version 7, little-endian, learned from public parsers (actools' AiSpline, AssettoServer's
FastLaneParser):

- int32 version 7, point count, lap time 0, sample count 0
- per point: float x, y, z, float distance from the first point, int32 index
- int32 count, then per point 18 floats: speed m/s, gas, brake, lateral g (unused), radius, left and right width to the
  road's edge, camber, direction, up vector, distance to the next point, forward vector, tag, grade
- int32 1, then a grid to find the nearest points: upper and lower bound (x, 0, z), int32 neighbours, float cell size,
  int32 columns along x; per column int32 cells along z; per cell int32 count and point indices
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

from .folder_files import read_json

DIRECTORY = "ai_line"
SIDECAR = "ai_line.json"
PACKAGE_FILE = "ai/fast_lane.ai"
VERSION = 7

TOP_SPEED_MS = 55.0
LATERAL_MS2 = 8.0
ACCELERATION_MS2 = 4.0
BRAKING_MS2 = 8.0
STRAIGHT_RADIUS_M = 10000.0
GRID_PADDING_M = 350.0
GRID_CELL_M = 10.0
GRID_NEIGHBOURS = 10


def requested(request: dict[str, Any]) -> bool:
    return bool((request or {}).get("racing_routes"))


def load(run_directory: Path) -> dict[str, Any] | None:
    path = Path(run_directory) / DIRECTORY / SIDECAR
    if not path.is_file():
        return None
    return read_json(path)


def write(run_directory: Path, document: dict[str, Any]) -> Path:
    target = Path(run_directory) / DIRECTORY
    target.mkdir(parents=True, exist_ok=True)
    path = target / SIDECAR
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def default_line(document: dict[str, Any]) -> dict[str, Any] | None:
    return next((route for route in document["routes"] if route["label"] == document["default"]), None)


def route_points(document: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The layouts of the routes after the first, in the form of inspection points."""
    points = []
    for route in (document or {}).get("routes", []):
        if route["label"] == document["default"] or not route["pits"]:
            continue
        pit = route["pits"][0]
        east, north = pit["heading"]
        folder = f"Route {route['label']}"
        points.append({"name": route.get("name") or folder, "folder": folder, "issue": None, "route": route["label"], "lon": pit["longitude"],
                       "lat": pit["latitude"], "heading_deg": round(math.degrees(math.atan2(east, north)) % 360.0, 3),
                       "pits": route["pits"]})
    return points


def layout_points(points: Any, request: dict[str, Any], run_directory: Path) -> list[dict[str, Any]]:
    """Every extra layout a run asks for: its inspection points, then its further routes."""
    return [*(points or []), *(route_points(load(run_directory)) if requested(request) else [])]


def summary(document: dict[str, Any]) -> dict[str, Any]:
    points = np.asarray(document["points"], dtype=float)
    steps = np.linalg.norm(np.diff(points[:, [0, 2]], axis=0), axis=1)
    return {"points": len(points), "length_m": round(float(steps.sum()), 1), "closed": bool(document.get("closed"))}


def _radii(points: np.ndarray, closed: bool) -> np.ndarray:
    """Radius in plan of the circle through each point and its neighbours, in metres."""
    count = len(points)
    radius = np.full(count, STRAIGHT_RADIUS_M)
    for i in range(count):
        if not closed and (i == 0 or i == count - 1):
            continue
        a, b, c = points[i - 1][[0, 2]], points[i][[0, 2]], points[(i + 1) % count][[0, 2]]
        cross = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        if cross > 1e-9:
            product = np.linalg.norm(b - a) * np.linalg.norm(c - b) * np.linalg.norm(c - a)
            radius[i] = min(STRAIGHT_RADIUS_M, max(1.0, product / (2.0 * cross)))
    return radius


def _speeds(radius: np.ndarray, steps: np.ndarray, closed: bool) -> np.ndarray:
    """Speed in m/s each point allows by its curve, limited by braking and acceleration."""
    speed = np.minimum(TOP_SPEED_MS, np.sqrt(LATERAL_MS2 * radius))
    count = len(speed)
    rounds = 2 if closed else 1
    last = count if closed else count - 1
    for _ in range(rounds):
        for i in range(last - 1, -1, -1):
            following = (i + 1) % count
            speed[i] = min(speed[i], math.sqrt(speed[following] ** 2 + 2.0 * BRAKING_MS2 * steps[i]))
        for i in range(last):
            following = (i + 1) % count
            speed[following] = min(speed[following], math.sqrt(speed[i] ** 2 + 2.0 * ACCELERATION_MS2 * steps[i]))
    return speed


def _grid(points: np.ndarray) -> bytes:
    xz = points[:, [0, 2]]
    low = xz.min(axis=0) - GRID_PADDING_M
    high = xz.max(axis=0) + GRID_PADDING_M
    columns, rows = (max(1, int((high[axis] - low[axis]) // GRID_CELL_M)) for axis in (0, 1))
    count = min(GRID_NEIGHBOURS, len(points))
    parts = [struct.pack("<i3f3fifi", 1, high[0], 0.0, high[1], low[0], 0.0, low[1], GRID_NEIGHBOURS, GRID_CELL_M, columns)]
    centres_z = low[1] + (np.arange(rows) + 0.5) * GRID_CELL_M
    for column in range(columns):
        dx2 = (xz[:, 0] - (low[0] + (column + 0.5) * GRID_CELL_M)) ** 2
        distance = dx2[None, :] + (xz[:, 1][None, :] - centres_z[:, None]) ** 2
        nearest = np.argpartition(distance, count - 1, axis=1)[:, :count]
        order = np.argsort(np.take_along_axis(distance, nearest, axis=1), axis=1)
        nearest = np.take_along_axis(nearest, order, axis=1)
        cells = np.concatenate([np.full((rows, 1), count), nearest], axis=1).astype("<i4")
        parts.append(struct.pack("<i", rows) + cells.tobytes())
    return b"".join(parts)


def spline_bytes(document: dict[str, Any]) -> bytes:
    """The `fast_lane.ai` of a sidecar."""
    points = np.asarray(document["points"], dtype=float)
    count = len(points)
    closed = bool(document.get("closed"))
    following = np.roll(points, -1, axis=0)
    if not closed:
        following[-1] = points[-1] + (points[-1] - points[-2])
    ahead = following - points
    steps = np.linalg.norm(ahead, axis=1)
    forward = ahead / np.maximum(steps, 1e-9)[:, None]
    distance = np.concatenate([[0.0], np.cumsum(steps[:-1])])
    radius = _radii(points, closed)
    speed = _speeds(radius, steps, closed)

    parts = [struct.pack("<4i", VERSION, count, 0, 0)]
    for index in range(count):
        parts.append(struct.pack("<4fi", *points[index], distance[index], index))
    parts.append(struct.pack("<i", count))
    for index in range(count):
        braking = speed[(index + 1) % count] < speed[index] - 0.05 and (closed or index < count - 1)
        fx, fy, fz = forward[index]
        flat = math.hypot(fx, fz)
        up = (-fx * fy / max(flat, 1e-9), flat, -fz * fy / max(flat, 1e-9))
        parts.append(struct.pack(
            "<18f", speed[index], 0.0 if braking else 1.0, 1.0 if braking else 0.0, 0.0, radius[index],
            document["left"][index], document["right"][index], 0.0, 1.0, *up, steps[index], fx, fy, fz, 0.0, fy / max(flat, 1e-9)))
    parts.append(_grid(points))
    return b"".join(parts)
