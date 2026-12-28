"""Reads the project's material table, the section `materials`."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping
import hashlib

from .folder_files import inside, relative_name

SECTION = "materials"

# Metres one texture tile covers.
DEFAULT_UV_TILE_M = {"terrain": 8.0, "building_body": 3.0, "roof": 1.0}

FLAT_DEFAULT = (0.55, 0.55, 0.55, 1.0)


class TableError(ValueError):
    """The table lacks a material, or a file it names does not match."""


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def paths_of(entry: Mapping[str, Any]) -> list[str]:
    """Every image file an entry names, relative to the project folder."""
    named = {*(entry.get("files") or {}), *(entry.get("images") or {}).values(), *((entry.get("multilayer") or {}).get("layers") or {}).values()}
    return sorted(relative_name(path) for path in named if path)


class Table:
    """The section `materials` of a project."""

    def __init__(self, section: Mapping[str, Any]):
        self.slots: Mapping[str, str] = section["slots"]
        self.materials: Mapping[str, Mapping[str, Any]] = section["materials"]
        for entry in self.materials.values():
            paths_of(entry)  # refuses a path that leads out of the folder
            if entry.get("multilayer") and "origin_m" not in entry["multilayer"]:
                raise TableError(f"the material {entry['name']!r} of a multilayer tile has no origin_m: the project was built by an older version of NTB; build the project again with NTB")

    @classmethod
    def of(cls, project) -> "Table":
        section = project.section(SECTION)
        if section is None:
            raise TableError("the project holds no material table (section materials); build the project again with NTB")
        return cls(section)

    def entry(self, slot: str) -> Mapping[str, Any] | None:
        """The slot's entry, or None for a slot that is empty on purpose."""
        if slot not in self.slots:
            raise TableError(f"the project's material table has no slot {slot!r}; build the project again with NTB")
        name = self.slots[slot]
        return None if name is None else self.materials[name]

    def has(self, slot: str) -> bool:
        return self.slots.get(slot) is not None

    def span(self, slot: str) -> tuple[float, float]:
        """The metres (u, v) one tile of the slot's texture covers."""
        entry = self.entry(slot)
        span = entry.get("span_m") if entry else None
        return (float(span[0]), float(span[1])) if span else (1.0, 1.0)

    def verify(self, run_directory: Path) -> list[str]:
        """The files that are missing or do not have the checksum the table gives."""
        problems = []
        seen: set[str] = set()
        for entry in self.materials.values():
            for path, spec in entry["files"].items():
                if path in seen:
                    continue
                seen.add(path)
                target = inside(run_directory, path)
                if not target.is_file():
                    problems.append(f"{entry['name']}: {path} is missing")
                elif sha256_hex(target.read_bytes()) != spec.get("sha256"):
                    problems.append(f"{entry['name']}: {path} is not the file the table checksummed")
        return problems


def description(entry: Mapping[str, Any], run_directory: Path) -> dict[str, Any]:
    """The entry as `kn5_materials.choose` reads it."""
    properties = entry.get("properties") or {}
    out: dict[str, Any] = {"name": entry["name"], "images": [], "inputs": {}}
    if "ntb_brightness" in properties:
        out["brightness"] = float(properties["ntb_brightness"])
    if "ntb_blend" in properties:
        out["blend"] = True
    if "ntb_glass" in properties:
        out["glass"] = True
    if "ntb_emissive" in properties:
        out["emissive"] = float(properties["ntb_emissive"])
    if "ntb_emissive_colour" in properties:
        out["emissive_colour"] = [float(value) for value in properties["ntb_emissive_colour"]][:3]

    def path(relative):
        return str(inside(run_directory, relative).resolve())

    multilayer = entry.get("multilayer")
    if multilayer:
        layers = {sampler: path(image) for sampler, image in multilayer["layers"].items()}
        out["images"] = sorted(set(layers.values()))
        out["multilayer"] = {"layers": layers, "properties": dict(multilayer["properties"])}
        return out
    albedo, normal = entry["images"].get("albedo"), entry["images"].get("normal")
    out["images"] = sorted(path(image) for image in (albedo, normal) if image)
    out["inputs"] = {"base_color": [path(albedo)] if albedo else [], "alpha": [path(albedo)] if albedo and entry.get("alpha") else [],
                     "normal": [path(normal)] if normal else []}
    return out


def colour_of(entry: Mapping[str, Any]) -> tuple[float, float, float]:
    """The colour of a material without an image."""
    colour = entry.get("colour") or FLAT_DEFAULT
    return (float(colour[0]), float(colour[1]), float(colour[2]))
