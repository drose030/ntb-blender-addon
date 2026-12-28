"""`export_evidence.json`: what the KN5 export needs to know of the build besides the project.

`blocking` lists the findings that stop an export. `inspection_layouts` is None where the layouts are not known and []
where there are none.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .folder_files import read_json

FILE = "export_evidence.json"
SCHEMA_VERSION = 1
# A layout is a folder of the package.
LAYOUT_NAME = re.compile(r"[a-z0-9_]{1,64}")


@dataclass(frozen=True)
class Evidence:
    geometry_hash: str | None
    blocking: tuple[str, ...] = ()
    road_material: str | None = None
    contract: Mapping[str, Any] = field(default_factory=dict)
    status: str | None = None
    joined: bool = False
    evaluated_mesh_sha256: str | None = None
    spawn: Mapping[str, Any] | None = None
    inspection_layouts: tuple[Mapping[str, Any], ...] | None = None

    @classmethod
    def of_report(cls, report: Mapping[str, Any]) -> "Evidence":
        """The evidence of a build's `report.json`."""
        generator_input = report.get("generator_input") or {}
        native = generator_input.get("native_construction") or {}
        return cls(
            geometry_hash=report.get("geometry_hash"),
            blocking=tuple(str(issue.get("issue_id", "error")) for issue in report.get("issues", []) if issue.get("severity") == "error"),
            road_material=native.get("road_material"),
            contract=dict(native.get("physics") or {}),
            status=generator_input.get("status"),
            joined=bool((generator_input.get("joined") or {}).get("joined")),
            evaluated_mesh_sha256=generator_input.get("evaluated_mesh_sha256"),
        )

    @property
    def collision_checked(self) -> bool:
        """Whether the build ran its collision check, whatever the result."""
        return bool(self.contract)

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, **{**asdict(self), "blocking": list(self.blocking), "contract": dict(self.contract),
                                                              "spawn": None if self.spawn is None else dict(self.spawn),
                                                              "inspection_layouts": None if self.inspection_layouts is None else [dict(entry) for entry in self.inspection_layouts]}}

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> "Evidence":
        if document.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"{FILE} has schema version {document.get('schema_version')!r}; this reader knows {SCHEMA_VERSION}")
        layouts = document.get("inspection_layouts")
        for entry in layouts or ():
            if entry.get("layout") is not None and not LAYOUT_NAME.fullmatch(str(entry["layout"])):
                raise ValueError(f"{FILE} names the layout {entry['layout']!r}, which is no folder name of a layout")
        return cls(
            geometry_hash=document.get("geometry_hash"), blocking=tuple(document.get("blocking") or ()), road_material=document.get("road_material"),
            contract=dict(document.get("contract") or {}), status=document.get("status"), joined=bool(document.get("joined")),
            evaluated_mesh_sha256=document.get("evaluated_mesh_sha256"), spawn=document.get("spawn"),
            inspection_layouts=None if layouts is None else tuple(layouts),
        )


def write(run_directory: Path, evidence: Evidence) -> Path:
    path = Path(run_directory) / FILE
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(evidence.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def load(run_directory: Path) -> Evidence | None:
    """The folder's evidence, or None where it has none."""
    path = Path(run_directory) / FILE
    if not path.is_file():
        return None
    return Evidence.from_dict(read_json(path))
