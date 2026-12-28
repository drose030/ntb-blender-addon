"""Chooses the Assetto Corsa shader and its values for each material."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from .folder_files import file_stem
from .kn5 import Material, Property

_BASE = (("ksAmbient", 0.18), ("ksDiffuse", 0.1), ("ksSpecular", 0.0), ("ksSpecularEXP", 50.0),
         ("ksEmissive", 0.0), ("ksAlphaRef", 0.0))
_FRESNEL = (("fresnelC", 0.05), ("fresnelEXP", 50.0), ("fresnelMaxLevel", 0.25))


MULTILAYER = "ksMultilayer_fresnel_nm"
MULTILAYER_SAMPLERS = ("txDiffuse", "txMask", "txDetailR", "txDetailG", "txDetailB", "txDetailA", "txDetailNM")


# These get no highlight, so that they match the road, which has none.
MATTE_STONE = ("concrete", "kerb", "curb")


def wears_asphalt(material: str, asphalt: str) -> bool:
    """Whether a material is the asphalt or one of its multilayer tiles."""
    return material == asphalt or material.startswith(f"{asphalt}_ml_")


def is_matte_stone(name: str) -> bool:
    return any(word in name.lower() for word in MATTE_STONE)


GLASS_SPECULAR, GLASS_SPECULAR_EXP = 0.3, 80.0


SHOP_PANES = "detail_windows_shops"
SHOP_SHEEN = {"ksSpecular": GLASS_SPECULAR, "ksSpecularEXP": GLASS_SPECULAR_EXP, "fresnelC": 0.10, "fresnelEXP": 5.0, "fresnelMaxLevel": 0.45}


def _with(properties, **values):
    return tuple((name, values.get(name, value)) for name, value in properties)


# Shader -> (properties in order, alpha tested, the samplers it reads).
SHADERS: dict[str, tuple[tuple[tuple[str, float], ...], bool, tuple[str, ...]]] = {
    "ksPerPixel": (_BASE, False, ("txDiffuse",)),
    "ksPerPixelNM_UVMult": (
        _with(_BASE, ksSpecular=0.15) + (("diffuseMult", 0.0), ("normalMult", 0.0), ("bo", 0.0)) + _FRESNEL
        + (("boh", 0.0),),
        False, ("txDiffuse", "txNormal")),
    "ksPerPixelAT": (_with(_BASE, ksAlphaRef=0.5) + _FRESNEL, True, ("txDiffuse",)),
    "ksPerPixelAT_NM": (
        _with(_BASE, ksSpecular=0.15, ksAlphaRef=0.5) + _FRESNEL + (("nmObjectSpace", 0.0), ("isAdditive", 0.0)),
        True, ("txDiffuse", "txNormal")),
    "ksTree": (_with(_BASE, ksAlphaRef=0.5), True, ("txDiffuse",)),
    # multR..multA are repeats per metre of the world, not of the UVs; magicMult scales the blend.
    MULTILAYER: (
        _with(_BASE, ksSpecular=0.15) + (("multR", 1.0), ("multG", 1.0), ("multB", 1.0), ("multA", 1.0),
                                         ("magicMult", 1.0)) + _FRESNEL
        + (("tarmacSpecularMultiplier", 0.0), ("detailNMMult", 1.0)),
        False, MULTILAYER_SAMPLERS),
}
# Objects of leaves; a material used only by these gets the ksTree shader.
LEAFY_TYPES = frozenset({"vegetation", "hedge"})
ATLAS_PREFIXES = ("facade_", "roof_", "detail_")


def colour_texture_name(material_name: str, taken: set[str] | None = None) -> str:
    """The file name of the colour texture for a material without an image."""
    return f"{file_stem(material_name, taken)}_color.png"


def colour_texture_names(names: Iterable[str]) -> dict[str, str]:
    """The colour texture's file name for each material, no two alike even where case does not count. Names that need no
    change come first and keep theirs."""
    taken: set[str] = set()
    return {name: colour_texture_name(name, taken) for name in sorted(names, key=lambda name: (f"{name}_color.png" != colour_texture_name(name), name))}


def on_grass(carriers) -> bool:
    """Whether a drivable grass surface wears the material."""
    for carrier in carriers:
        prefix = str(carrier["name"]).split("_", 1)[0]
        if prefix[:1].isdigit() and prefix.lstrip("0123456789") == "GRASS":
            return True
    return False


def shader_for(description: Mapping[str, Any]) -> tuple[str, dict[str, str]]:
    """The shader and the image behind each sampler."""
    inputs = description.get("inputs") or {}
    images = list(description.get("images") or [])
    kinds = {carrier.get("generated_type") for carrier in description.get("carriers") or []}
    layers = (description.get("multilayer") or {}).get("layers")
    if layers:
        missing = [slot for slot in MULTILAYER_SAMPLERS if not layers.get(slot)]
        if missing:
            raise ValueError(f"Multilayer material {description['name']} has no image for {', '.join(missing)}")
        return MULTILAYER, {slot: layers[slot] for slot in MULTILAYER_SAMPLERS}
    if not images:
        return "ksPerPixel", {}
    if kinds and kinds <= LEAFY_TYPES and len(images) == 1:
        return "ksTree", {"txDiffuse": images[0]}
    if str(description["name"]).startswith(ATLAS_PREFIXES) and len(images) == 1:
        return "ksPerPixel", {"txDiffuse": images[0]}
    diffuse = (inputs.get("base_color") or [None])[0]
    if diffuse is None:
        raise ValueError(f"Material {description['name']} has images but none feeds its base colour")
    normal = (inputs.get("normal") or [None])[0]
    alpha = bool(inputs.get("alpha"))
    shader = {(True, True): "ksPerPixelAT_NM", (True, False): "ksPerPixelAT",
              (False, True): "ksPerPixelNM_UVMult", (False, False): "ksPerPixel"}[(alpha, normal is not None)]
    return shader, {"txDiffuse": diffuse, **({"txNormal": normal} if normal else {})}


def choose(description: Mapping[str, Any], colour_texture: str | None = None) -> Material:
    """The material as the KN5 holds it. `colour_texture` is needed only where the material has no image."""
    shader, samplers = shader_for(description)
    # Blended overlays write no depth, so the wall behind them stays visible.
    blended = bool(description.get("blend"))
    if blended:
        shader = "ksPerPixel"
    if not samplers:
        if colour_texture is None:
            raise ValueError(f"Material {description['name']} has no image and no colour texture")
        samplers = {"txDiffuse": colour_texture}
    properties, alpha_tested, allowed = SHADERS[shader]
    if shader == MULTILAYER:
        values = dict((description.get("multilayer") or {}).get("properties") or {})
        unknown = sorted(set(values) - {name for name, _ in properties})
        if unknown:
            raise ValueError(f"Multilayer material {description['name']} sets unknown properties {unknown}")
        properties = _with(properties, **{name: float(value) for name, value in values.items()})
    if description.get("glass"):
        properties = _with(properties, ksSpecular=GLASS_SPECULAR, ksSpecularEXP=GLASS_SPECULAR_EXP)
    if str(description["name"]).startswith(SHOP_PANES):
        properties = _with(properties, **SHOP_SHEEN)
    if on_grass(description.get("carriers") or []):
        properties = _with(properties, ksSpecular=0.0)
    if is_matte_stone(str(description["name"])):
        properties = _with(properties, ksSpecular=0.0, fresnelMaxLevel=0.0)
    brightness = description.get("brightness")
    if brightness is not None:
        values = dict(properties)
        properties = _with(properties, ksAmbient=values["ksAmbient"] * float(brightness),
                           ksDiffuse=values["ksDiffuse"] * float(brightness), ksSpecular=0.0)
    # The game reads ksEmissive as a colour.
    emissive = description.get("emissive")
    tint = description.get("emissive_colour") or (1.0, 1.0, 1.0)
    glow = tuple(float(emissive) * float(channel) for channel in tint[:3]) if emissive is not None else None
    return Material(
        name=str(description["name"]), shader=shader, alpha_tested=alpha_tested,
        blend_mode=1 if blended else 0, depth_mode=1 if blended else 0,
        properties=[Property(name, c=glow) if name == "ksEmissive" and glow else Property(name, value)
                    for name, value in properties],
        samplers={slot: key for slot, key in samplers.items() if slot in allowed},
    )
