"""The whole Assetto Corsa package from a folder that holds a project.

An edited scene is exported without the collision checks of the NTB build, and with the pit, start and timing lines the
build planned; the notes below tell the user so.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import ai_line, csp_traffic, far_belt, package_facts, project_export, sidecars, tunnel_reverb
from . import maker as maker_of
from .ac_package import PACKAGE_PLAN, baked_card_meshes, build_package_plan, package_settings, tree_fx_plan, verify_package, write_package_files
from .export_evidence import Evidence
from .folder_files import read_json
from .inspection_layouts import point_key
from .package_materials import complete_grass_fx, complete_night_glow, complete_rain_fx, ground_tiles, night_materials
from .project import Project
from .representation import PREVIEW_IMAGE, ROAD_EVALUATED_STABLE_ID
from .tree_fx import LIBRARY_DIRECTORY, library_of

EXPORT_DIRECTORY = "ac_export"


def pit_note(road_edited: bool) -> dict[str, Any]:
    """What the export says about the pit, the start and the timing lines."""
    if road_edited:
        message = ("The road was edited in Blender, and the pit, the start and the timing lines were kept where the build placed them: they were not refitted "
                   "to the edited road. Check them in the game.")
    else:
        message = "The pit, the start and the timing lines are where the build placed them; an edited scene's export does not refit them to the road."
    return {"kept": True, "refitted": False, "road_edited": road_edited, "message": message}


def far_belt_note(request: dict[str, Any]) -> dict[str, Any]:
    """Why the package has no far belt."""
    if not far_belt.requested(request):
        reason = "it was switched off when the project was built"
    else:
        reason = ("the project folder holds no far_belt/ folder. Copy it from the folder NTB built, or build the project again with NTB")
    return {"written": False, "reason": reason}


def inspection_note(points: list[dict[str, Any]], layouts: tuple[dict[str, Any], ...] | None) -> dict[str, Any] | None:
    """Which start positions got a layout and which did not, or None where there are none."""
    if not points:
        return None
    held = {point_key(entry): entry for entry in layouts or ()}
    unknown = [str(point["name"]).strip() for point in points if point_key(point) not in held]
    written = [entry["layout"] for point in points if (entry := held.get(point_key(point))) and entry.get("status") == "planned"]
    skipped = [entry["name"] for point in points if (entry := held.get(point_key(point))) and entry.get("status") != "planned"]
    if unknown:
        message = (f"{len(unknown)} of {len(points)} start position(s) have no layout in this package ({', '.join(unknown)}): only NTB can plan them" +
                   (", and this project was never exported there" if layouts is None else ", and they were set or changed after its last export") +
                   ". The default start is in the track; export the project with NTB again to get the others.")
    else:
        message = (f"{len(written)} layout(s) written for start positions planned by NTB." +
                   (f" Without one, not standing on the road: {', '.join(skipped)}." if skipped else ""))
    return {"points": len(points), "written": written, "skipped": skipped, "unknown": unknown, "message": message, "ok": not unknown}


def request_of(run_directory: Path) -> dict[str, Any]:
    """The folder's `build_request.json`, or an empty one."""
    request_path = Path(run_directory) / "build_request.json"
    return read_json(request_path) if request_path.is_file() else {}


def plan_of(run_directory: Path, project: Project, facts: dict[str, Any], evidence: Evidence, validation: dict[str, Any], request: dict[str, Any],
            held: dict[str, Any], checks: project_export.CollisionChecks | None = None, points: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """The package plan, completed with what the KN5 just written holds (`validation`). `held` are the loaded sidecars.
    """
    settings = package_settings((request.get("profile") or {}).get("ac_package"))
    base = project_export.folder_plan(run_directory, evidence, project, checks, layouts=True, points=points)
    plan = build_package_plan(request, facts, evidence.geometry_hash, base["spawn"], settings)
    plan["inspection_layouts"] = base["inspection_layouts"]
    classes = (project.section("surfaces") or {}).get("classes")
    if classes:
        plan["surface_classes"] = classes
    if "native_physics" in base:
        plan["native_physics"] = base["native_physics"]
    materials = validation.get("materials") or {}
    plan["rain_fx"] = complete_rain_fx(plan.get("rain_fx") or {}, materials)
    plan["grass_fx"] = complete_grass_fx(plan.get("grass_fx") or {}, materials)
    plan["tree_fx"] = tree_fx_plan(facts, project, run_directory, plan["rain_fx"])
    if plan["tree_fx"].get("mode") == "both":
        plan["tree_fx"]["hide_meshes"] = baked_card_meshes(validation.get("export_objects") or [])
    plan["night"] = night_materials(materials)
    plan["tiling_fix"] = ground_tiles(materials)
    glow = complete_night_glow(facts.get("night_glow") or [], materials, float(settings["night_glow"]))
    if glow:
        plan["night"].update(glow=glow, glow_strength=float(settings["night_glow"]))
    for distant in sidecars.DISTANT:
        if held[distant.DIRECTORY] is not None:
            plan[distant.PLAN_KEY] = f"{plan['track']['track_id']}{distant.KN5_SUFFIX}"
    traffic = held[csp_traffic.DIRECTORY]
    if traffic is not None:
        plan["traffic"] = csp_traffic.summary(traffic)
    line = held[ai_line.DIRECTORY]
    if line is not None:
        plan["ai_lines"] = {route["label"]: ai_line.summary(route) for route in line["routes"]}
        if (default := ai_line.default_line(line)) is not None:
            plan["ai_line"] = ai_line.summary(default)
    half = [float(record.attributes["tube_half_width_m"]) for record in project.records(type="tunnel_lamp")
            if record.attributes.get("tube_half_width_m")]
    if half:
        plan["night"]["tunnel_half_width_m"] = max(half)
    reverbs = tunnel_reverb.of_project(project)
    if reverbs:
        plan["reverbs"] = reverbs
    return plan


def traffic_record(request: dict[str, Any], traffic: dict[str, Any] | None) -> dict[str, Any] | None:
    """What the export says of the traffic plan, or None where none was asked for."""
    if not csp_traffic.requested(request):
        return None
    if traffic is None:
        return {"written": False, "reason": "traffic was asked for but the project folder holds no traffic plan: "
                                            "build the project again with NTB"}
    return {"written": True, **csp_traffic.summary(traffic)}


def package_record(plan: dict[str, Any], track_directory: Path, manifest: dict[str, Any], verification: dict[str, Any]) -> dict[str, Any]:
    """Where the package is, what it holds and how it read back."""
    return {
        "directory": f"{EXPORT_DIRECTORY}/{plan['track_directory']}",
        "absolute_directory": str(track_directory.resolve()),
        "install_source": str(track_directory.resolve().parent),
        "track_id": plan["track"]["track_id"],
        "name": plan["track"]["name"],
        "kn5_file": plan["kn5_file"],
        "files": [record["path"] for record in manifest["files"]],
        "bytes": sum(record["bytes"] for record in manifest["files"]),
        "manifest": f"{EXPORT_DIRECTORY}/{plan['track_directory']}/package_manifest.json",
        "verification": verification,
        "inspection_layouts": [{key: entry.get(key) for key in ("name", "issue", "layout", "status", "reason")} for entry in plan.get("inspection_layouts") or []],
        "install_hint": f"Copy the folder {plan['track']['track_id']} out of {track_directory.resolve().parent} into <Assetto Corsa>/content/tracks/ without renaming.",
    }


def export_folder_package(run_directory: Path, *, accept_blocking: bool = False, road_edited: bool = False,
                          checks: project_export.CollisionChecks | None = None, preview: bytes | None = None,
                          inspection_points: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Writes the KN5 and the package into `ac_export/content/tracks/<track>/`.

    Returns `{"kn5": validation, "package": record or None}`; where there is no package, `package_reason` says why.
    `checks` verifies the collision contract; the add-on has none. `preview` is a PNG and `inspection_points` the start
    positions, where they differ from the folder's.
    """
    run_directory = Path(run_directory)
    if preview is None and (run_directory / PREVIEW_IMAGE).is_file():
        preview = (run_directory / PREVIEW_IMAGE).read_bytes()
    project = Project.open(run_directory)
    facts = package_facts.read(project)
    contract = checks is not None
    reason, library = None, None
    if facts is None:
        reason = ("the project was built by an older version of NTB and lacks the data for a track package (section package); "
                  "build the project again with NTB")
    elif not facts.get("map"):
        reason = "the project names no road to draw the map from (section package); build the project again with NTB"
    else:
        listed = tree_fx_plan(facts, project, run_directory, facts.get("rain_fx") or {})
        records = (listed.get("records") or [])
        try:
            library = library_of(run_directory / LIBRARY_DIRECTORY, records, listed.get("place")) if records else None
        except (RuntimeError, ValueError, OSError) as error:
            reason = str(error)
    if reason is None:
        evidence = project_export.folder_evidence(run_directory, project, require_collision_contract=contract, checks=checks)

    validation = project_export.export_folder(run_directory, require_collision_contract=contract, checks=checks, accept_blocking=accept_blocking, layouts=True,
                                              points=inspection_points)
    if validation["errors"]:
        return {"kn5": validation, "package": None, "package_reason": "the KN5 failed its read-back"}
    if reason is not None:
        return {"kn5": validation, "package": None, "package_reason": reason}
    request = request_of(run_directory)
    held = sidecars.load(request, run_directory)
    plan = plan_of(run_directory, project, facts, evidence, validation, request, held, checks, inspection_points)
    export_root = run_directory / EXPORT_DIRECTORY
    export_root.mkdir(parents=True, exist_ok=True)
    (export_root / PACKAGE_PLAN).write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    track_directory = export_root / plan["track_directory"]
    manifest = write_package_files(track_directory, plan, package_facts.map_triangles(project, facts["map"]), preview, library, held, maker=maker_of.maker())
    package = {**package_record(plan, track_directory, manifest, verify_package(track_directory, plan)),
               "preview": "outline" if preview is None else "picture", "trees": len((plan["tree_fx"] or {}).get("records") or []),
               **{distant.DIRECTORY: manifest.get(distant.DIRECTORY) for distant in sidecars.DISTANT if held[distant.DIRECTORY] is not None},
               **({"traffic": record} if (record := traffic_record(request, held[csp_traffic.DIRECTORY])) is not None else {})}
    if not contract:
        points = ai_line.layout_points(request.get("inspection_points"), request, run_directory) if inspection_points is None else inspection_points
        package |= {"pit": pit_note(road_edited), "inspection": inspection_note(points, evidence.inspection_layouts)}
        if held[far_belt.DIRECTORY] is None:
            package["far_belt_note"] = far_belt_note(request)
    return {"kn5": validation, "package": package}


def road_record_of(facts: dict[str, Any]) -> str:
    """The id of the project's road record."""
    return (facts.get("map") or {}).get("record") or ROAD_EVALUATED_STABLE_ID
