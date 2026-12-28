"""The horizon: a coarse ground from the far belt out to 10 km with satellite pictures, as `<track>_horizon.kn5`.

The NTB build leaves its data in `horizon/`. Nothing in it collides.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from . import kn5 as kn5_format
from . import distant_ground, kn5_materials, textures
from .folder_files import inside, read_arrays

DIRECTORY = "horizon"
SIDECAR = "horizon.npz"
# Off unless the request asks for it.
PROFILE_KEY = "horizon"
PLAN_KEY = "horizon_kn5_file"
KN5_SUFFIX = "_horizon.kn5"
LABEL = "horizon"
CHUNK_M = 3000.0
MATERIAL_PREFIX = "ntb_horizon_band_"


def picture_name(band: int) -> str:
    return f"band_{band}.png"


def requested(request: dict[str, Any]) -> bool:
    """Whether a build request asks for the horizon."""
    # An empty table means the default settings, not "off".
    value = ((request or {}).get("profile") or {}).get(PROFILE_KEY)
    return value is not None and value is not False


def load(run_directory: Path) -> dict[str, Any] | None:
    """The horizon's data of a run, or None."""
    directory = Path(run_directory) / DIRECTORY
    path = directory / SIDECAR
    if not path.is_file():
        return None
    data = read_arrays(path)
    data["meta"] = json.loads(bytes(data.pop("meta")).decode("utf-8"))
    data["pictures"] = [inside(directory, picture_name(index)) for index in range(len(data["boxes"]))]
    return data


def objects(data: dict[str, Any], chunk_m: float = CHUNK_M) -> list[kn5_format.MeshObject]:
    """The horizon's objects, one per band and square of `chunk_m` metres."""
    boxes = np.asarray(data["boxes"], dtype=np.float64)
    names = [f"{MATERIAL_PREFIX}{level}" for level in range(len(boxes))]

    def uv(position: np.ndarray, level: int | None) -> np.ndarray:
        west, south, east, north = boxes[level]
        return np.stack([(position[:, 0] - west) / (east - west), (position[:, 1] - south) / (north - south)], axis=1)

    band = np.asarray(data["band"], dtype=np.int64)
    return distant_ground.chunked_ground("HORIZON", data["vertices"], data["triangles"], band, names, uv, chunk_m, part=band,
                                         normals=data.get("normals"))


def write_kn5(path: Path, data: dict[str, Any], work_directory: Path) -> dict[str, Any]:
    """Writes the horizon's KN5 and returns what it holds. `work_directory` takes the converted pictures."""
    work_directory = Path(work_directory)
    work_directory.mkdir(parents=True, exist_ok=True)
    converter = textures.find_converter()
    materials, images = [], {}
    carriers = [{"name": "HORIZON_ground", "generated_type": "terrain"}]
    for level, source in enumerate(data["pictures"]):
        picture = work_directory / f"{MATERIAL_PREFIX}{level}.png"
        picture.write_bytes(Path(source).read_bytes())
        embedded = picture
        if converter:
            record = textures.condition_texture(picture, work_directory / "conditioned", tool=converter,
                                                maximum_size=max(textures.DEFAULT_MAXIMUM_SIZE, int(np.max(data["meta"].get("settings", {}).get("texture_px", 0)))))
            if record.get("action") == "converted":
                embedded = Path(record["path"])
        material = kn5_materials.choose({"name": f"{MATERIAL_PREFIX}{level}", "images": [str(picture)], "inputs": {"base_color": [str(picture)]},
                                         "carriers": carriers})
        material.samplers = {"txDiffuse": str(embedded)}
        materials.append(material)
        images[str(embedded)] = embedded.read_bytes()
    found = objects(data)
    with Path(path).open("wb") as stream:
        report = kn5_format.write(stream, materials, images, found, [])
    texture_bytes = sum(len(payload) for payload in images.values())
    return {"file": Path(path).name, "bytes": Path(path).stat().st_size, "objects": report.objects, "triangles": report.triangles,
            "vertices": report.vertices, "textures": len(images), "texture_bytes": texture_bytes,
            "materials": [material.name for material in materials],
            "bands": [{key: band.get(key) for key in ("cell_m", "outer_m", "triangles", "texel_m", "rock_share")} for band in data["meta"].get("bands", [])],
            **({"imagery": data["meta"]["imagery"]} if data["meta"].get("imagery") else {})}


def package_options(plan: dict[str, Any]) -> dict[str, Any]:
    """The arguments `write_kn5` takes from the package plan: none."""
    return {}


def contribution(info: dict[str, Any]) -> distant_ground.Contribution:
    """What the horizon's KN5 adds to the package besides its file."""
    return distant_ground.Contribution(credit=str((info.get("imagery") or {}).get("attribution") or ""), credit_label="Horizon picture",
                                       out_of_reflections=tuple(info.get("materials") or ()))
