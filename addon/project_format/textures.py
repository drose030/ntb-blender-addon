"""Prepares the textures for the KN5: power of two, compressed and with mipmaps.

Without mipmaps a texture shimmers in the game. The conversion needs ImageMagick; without it the textures stay as they
are and the export says so.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import os
import shutil
import struct
import subprocess
import zlib

# Pixels.
DEFAULT_MAXIMUM_SIZE = 2048
# Trees are seen from a distance.
TREE_MAXIMUM_SIZE = 1024
# Bytes per 4x4 block.
BLOCK_BYTES = {"DXT1": 8, "DXT3": 16, "DXT5": 16}
# A mask holds weights that must add up to 1. DXT compression breaks that, so masks stay uncompressed.
MASK_MARKER = "_mask"
MASK_MAXIMUM_SIZE = 512


def converter_candidates(system: str = os.name) -> tuple[str, ...]:
    """ImageMagick 7 and 6. On Windows `convert` is the system's disk tool."""
    return ("magick",) if system == "nt" else ("magick", "convert")


def dds_header(data: bytes) -> dict[str, Any] | None:
    """Width, height, mipmap count and compression of a DDS, or None."""
    if len(data) < 128 or data[:4] != b"DDS ":
        return None
    _, _, height, width, _, _, mipmaps = struct.unpack("<7I", data[4:32])
    fourcc = data[84:88].decode("latin1").strip("\x00")
    return {"width": int(width), "height": int(height), "mipmaps": int(mipmaps), "fourcc": fourcc}


def png_header(data: bytes) -> dict[str, Any] | None:
    """Width, height and whether a PNG has an alpha channel, or None."""
    if len(data) < 26 or data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR":
        return None
    width, height = struct.unpack(">II", data[16:24])
    colour_type = data[25]
    return {"width": int(width), "height": int(height), "alpha_channel": colour_type in (4, 6)}


def _png_filtered(row: bytes, previous: bytes, kind: int, bpp: int = 3) -> bytes:
    out = bytearray()
    for index, value in enumerate(row):
        left = row[index - bpp] if index >= bpp else 0
        up = previous[index]
        corner = previous[index - bpp] if index >= bpp else 0
        if kind == 0:
            predicted = 0
        elif kind == 1:
            predicted = left
        elif kind == 2:
            predicted = up
        elif kind == 3:
            predicted = (left + up) >> 1
        else:
            guess = left + up - corner
            near = [abs(guess - left), abs(guess - up), abs(guess - corner)]
            predicted = (left, up, corner)[near.index(min(near))]
        out.append((value - predicted) & 255)
    return bytes(out)


def flat_png(colour: Sequence[int], side: int = 2) -> bytes:
    """A `side` x `side` RGB PNG of one colour."""
    rgb = bytes(int(value) for value in colour[:3])
    row, previous, raw = rgb * side, bytes(side * 3), b""
    for _ in range(side):
        candidates = [_png_filtered(row, previous, kind) for kind in range(5)]
        best = min(range(5), key=lambda kind: (sum(abs(value - 256 if value > 127 else value) for value in candidates[kind]), kind))
        raw += bytes([best]) + candidates[best]
        previous = row

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def power_of_two(value: int, maximum: int = DEFAULT_MAXIMUM_SIZE) -> int:
    """The power of two nearest to `value`, at most `maximum`. ImageMagick writes no mipmaps for other sizes."""
    value = max(1, int(value))
    lower = 1 << max(0, value.bit_length() - 1)
    upper = lower * 2 if lower < value else lower
    chosen = lower if value * value <= lower * upper else upper
    return max(1, min(chosen, 1 << max(0, int(maximum).bit_length() - 1) if maximum else chosen))


def mipmap_levels(width: int, height: int) -> int:
    """The number of levels down to a single texel."""
    levels = 1
    while width > 1 or height > 1:
        width = max(1, width // 2)
        height = max(1, height // 2)
        levels += 1
    return levels


def conditioning_plan(
    name: str,
    header: dict[str, Any] | None,
    *,
    opaque: bool | None = None,
    maximum_size: int = DEFAULT_MAXIMUM_SIZE,
) -> dict[str, Any]:
    """What to do with a texture: keep it, shorten its mipmap chain, or convert it.

    A DDS with mipmaps is never compressed again, which would only lose detail.
    """
    suffix = Path(name).suffix.lower()
    if header is None:
        return {"action": "keep", "reason": "the file is neither a DDS nor a PNG"}
    if suffix == ".dds" and int(header.get("mipmaps", 0)) > 1:
        width, height, mipmaps = int(header["width"]), int(header["height"]), int(header["mipmaps"])
        levels = 0
        while (maximum_size < DEFAULT_MAXIMUM_SIZE and max(width, height) >> levels > maximum_size
               and levels < mipmaps - 1):
            levels += 1
        if not levels:
            return {"action": "keep", "reason": "the DDS already carries a mipmap chain"}
        if header.get("fourcc") not in BLOCK_BYTES:
            return {"action": "keep", "reason": "the DDS carries a chain in a format whose levels are not cut"}
        return {
            "action": "shorten",
            "reason": "a DDS above the size, its chain started further down",
            "target_name": Path(name).name,
            "levels_dropped": levels,
            "width": max(1, width >> levels),
            "height": max(1, height >> levels),
            "mipmaps": mipmaps - levels,
            "from": [width, height],
        }
    if max(int(header["width"]), int(header["height"])) <= 4:
        return {"action": "keep", "reason": "a flat colour patch has nothing to mip down to"}
    width = power_of_two(int(header["width"]), maximum_size)
    height = power_of_two(int(header["height"]), maximum_size)
    if MASK_MARKER in Path(name).stem.lower():
        width, height = power_of_two(int(header["width"]), MASK_MAXIMUM_SIZE), power_of_two(int(header["height"]), MASK_MAXIMUM_SIZE)
        return {
            "action": "convert", "reason": "a weight mask: uncompressed, its chain averaged here",
            "target_name": Path(name).with_suffix(".dds").name, "width": width, "height": height,
            "compression": "raw", "mipmaps": mipmap_levels(width, height), "from": [int(header["width"]), int(header["height"])],
        }
    with_alpha = header.get("alpha_channel", True) if opaque is None else not opaque
    return {
        "action": "convert",
        "reason": "a DDS without a mipmap chain" if suffix == ".dds" else "a PNG has no mipmap chain",
        "target_name": Path(name).with_suffix(".dds").name,
        "width": width,
        "height": height,
        "compression": "dxt5" if with_alpha else "dxt1",
        "mipmaps": mipmap_levels(width, height),
        "from": [int(header["width"]), int(header["height"])],
    }


def shortened_chain(data: bytes, levels: int) -> bytes:
    """A compressed DDS without the top `levels` of its mipmap chain."""
    header = dds_header(data)
    if header is None or header["fourcc"] not in BLOCK_BYTES:
        raise ValueError("Only a DXT-compressed DDS can be shortened")
    width, height, mipmaps, block = header["width"], header["height"], header["mipmaps"], BLOCK_BYTES[header["fourcc"]]
    if not 0 < levels < mipmaps:
        raise ValueError(f"Cannot drop {levels} of {mipmaps} levels")
    sizes = [max(1, (max(1, width >> level) + 3) // 4) * max(1, (max(1, height >> level) + 3) // 4) * block
             for level in range(mipmaps)]
    if 128 + sum(sizes) > len(data):
        raise ValueError("The DDS is shorter than its chain")
    out = bytearray(data[:128])
    struct.pack_into("<3I", out, 12, max(1, height >> levels), max(1, width >> levels), sizes[levels])
    struct.pack_into("<I", out, 28, mipmaps - levels)
    start = 128 + sum(sizes[:levels])
    return bytes(out) + data[start:start + sum(sizes[levels:])]


def read_header(path: Path) -> dict[str, Any] | None:
    """The header of a DDS or PNG."""
    data = Path(path).read_bytes()[:128]
    return dds_header(data) or png_header(data)


def convert_command(tool: str, source: Path, target: Path, plan: dict[str, Any]) -> list[str]:
    """The ImageMagick call for a plan."""
    return [
        tool,
        str(source),
        "-resize", f"{plan['width']}x{plan['height']}!",
        "-define", f"dds:compression={plan['compression']}",
        "-define", f"dds:mipmaps={plan['mipmaps']}",
        str(target),
    ]


def raw_dds(rgba: bytes, width: int, height: int, target_width: int, target_height: int) -> bytes:
    """An uncompressed A8R8G8B8 DDS with mipmaps from RGBA pixels, averaged per channel."""
    import numpy as np

    level = np.frombuffer(rgba, np.uint8).reshape(height, width, 4).astype(np.float64)
    while level.shape[1] > target_width or level.shape[0] > target_height:
        h, w = level.shape[0] // (2 if level.shape[0] > target_height else 1), level.shape[1] // (2 if level.shape[1] > target_width else 1)
        level = level.reshape(h, level.shape[0] // h, w, level.shape[1] // w, 4).mean((1, 3))
    chain, count = [], mipmap_levels(target_width, target_height)
    for _ in range(count):
        chain.append(np.clip(level + 0.5, 0, 255).astype(np.uint8)[..., [2, 1, 0, 3]].tobytes())
        h, w = max(1, level.shape[0] // 2), max(1, level.shape[1] // 2)
        if level.shape[0] > 1 or level.shape[1] > 1:
            level = level.reshape(h, level.shape[0] // h, w, level.shape[1] // w, 4).mean((1, 3))
    header = struct.pack("<4s7I44x", b"DDS ", 124, 0x1 | 0x2 | 0x4 | 0x8 | 0x1000 | 0x20000, target_height, target_width,
                         target_width * 4, 0, count)
    header += struct.pack("<2I4s5I", 32, 0x41, b"\0\0\0\0", 32, 0xFF0000, 0xFF00, 0xFF, 0xFF000000)
    header += struct.pack("<5I", 0x1000 | 0x400000 | 0x8, 0, 0, 0, 0)
    return header + b"".join(chain)


def find_converter(candidates: Sequence[str] = converter_candidates()) -> str | None:
    """The path of ImageMagick, or None. Also looks beyond the PATH, which Blender may not get from the user's shell."""
    for candidate in candidates:
        found = shutil.which(candidate)
        if found:
            return found
    for directory in ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"):
        for candidate in candidates:
            found = Path(directory) / candidate
            if found.is_file():
                return str(found)
    return None


def is_opaque(tool: str, path: Path) -> bool | None:
    """Whether every pixel is opaque; None where the tool cannot say."""
    try:
        result = subprocess.run(
            [tool, str(path), "-format", "%[opaque]", "info:"],
            capture_output=True, text=True, timeout=120, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    answer = result.stdout.strip().lower()
    return True if answer == "true" else (False if answer == "false" else None)


def condition_texture(
    source: Path,
    output_directory: Path,
    *,
    tool: str,
    maximum_size: int = DEFAULT_MAXIMUM_SIZE,
) -> dict[str, Any]:
    """Writes the prepared copy of a texture and returns what was done."""
    source = Path(source)
    header = read_header(source)
    plan = conditioning_plan(source.name, header, opaque=None, maximum_size=maximum_size)
    if plan["action"] == "keep":
        return {"action": "kept", "reason": plan["reason"], "file": source.name}
    if plan["action"] == "shorten":
        output_directory = Path(output_directory)
        output_directory.mkdir(parents=True, exist_ok=True)
        target = output_directory / plan["target_name"]
        try:
            target.write_bytes(shortened_chain(source.read_bytes(), plan["levels_dropped"]))
        except ValueError as error:
            return {"action": "failed", "file": source.name, "message": str(error)}
        return {"action": "converted", "file": source.name, "target": target.name, "path": str(target),
                "from": plan["from"], "to": [plan["width"], plan["height"]], "compression": "levels dropped",
                "mipmaps": plan["mipmaps"], "bytes": target.stat().st_size, "source_bytes": source.stat().st_size}
    opaque = is_opaque(tool, source)
    if opaque is not None:
        plan = conditioning_plan(source.name, header, opaque=opaque, maximum_size=maximum_size)
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    target = output_directory / plan["target_name"]
    if plan["compression"] == "raw":
        return _condition_raw(tool, source, target, plan)
    try:
        result = subprocess.run(
            convert_command(tool, source, target, plan),
            capture_output=True, text=True, timeout=900, check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return {"action": "failed", "file": source.name, "message": str(error)}
    if result.returncode != 0 or not target.exists():
        return {"action": "failed", "file": source.name, "message": (result.stderr or "").strip()[:300]}
    written = read_header(target) or {}
    if int(written.get("mipmaps", 0)) <= 1:
        return {"action": "failed", "file": source.name, "message": "the written DDS has no mipmap chain"}
    return {
        "action": "converted",
        "file": source.name,
        "target": target.name,
        "path": str(target),
        "from": plan["from"],
        "to": [plan["width"], plan["height"]],
        "compression": plan["compression"],
        "mipmaps": int(written.get("mipmaps", 0)),
        "bytes": target.stat().st_size,
        "source_bytes": source.stat().st_size,
    }


def _condition_raw(tool: str, source: Path, target: Path, plan: dict[str, Any]) -> dict[str, Any]:
    width, height = plan["from"]
    try:
        decoded = subprocess.run([tool, str(source), "-depth", "8", "rgba:-"], capture_output=True, timeout=300, check=False)
        if decoded.returncode != 0 or len(decoded.stdout) != width * height * 4:
            return {"action": "failed", "file": source.name, "message": "the mask could not be decoded"}
        target.write_bytes(raw_dds(decoded.stdout, width, height, plan["width"], plan["height"]))
    except (OSError, subprocess.SubprocessError, ImportError, ValueError) as error:
        return {"action": "failed", "file": source.name, "message": str(error)}
    return {"action": "converted", "file": source.name, "target": target.name, "path": str(target), "from": plan["from"],
            "to": [plan["width"], plan["height"]], "compression": "none", "mipmaps": plan["mipmaps"],
            "bytes": target.stat().st_size, "source_bytes": source.stat().st_size}


def without_mipmaps(summary: dict[str, Any]) -> str | None:
    """The warning for textures without mipmaps, from the result of `summarize`; None without any."""
    if skipped := summary["counts"].get("skipped", 0):
        return (f"ImageMagick was not found: textures without mipmaps, which flicker in the distance: {skipped}. Install ImageMagick (imagemagick.org), "
                "start Blender again and export again.")
    if failed := sorted(summary["failed"]):
        return f"Textures that could not be converted, have no mipmaps and flicker in the distance: {', '.join(failed[:5])}" + (f" and {len(failed) - 5} more" if len(failed) > 5 else "")
    return None


def summarize(records: Sequence[dict[str, Any]], tool: str | None) -> dict[str, Any]:
    """What was done with all textures, for the export's report."""
    by_action: dict[str, int] = {}
    for record in records:
        by_action[record["action"]] = by_action.get(record["action"], 0) + 1
    converted = [record for record in records if record["action"] == "converted"]
    return {
        "tool": tool or "",
        "available": bool(tool),
        "counts": dict(sorted(by_action.items())),
        "converted": {record["file"]: {key: record[key] for key in ("target", "from", "to", "compression", "mipmaps", "bytes")} for record in converted},
        "failed": {record["file"]: record.get("message", "") for record in records if record["action"] == "failed"},
        "bytes_before": sum(record.get("source_bytes", 0) for record in converted),
        "bytes_after": sum(record.get("bytes", 0) for record in converted),
        "note": (
            "textures without a mipmap chain were rewritten as power-of-two DDS with a full chain"
            if tool else
            "no image tool on this host: textures are embedded as they are, so anything without a mipmap chain aliases in game"
        ),
    }
