"""Reads and writes 8-bit PNG files; Blender's Python has no image library."""

from __future__ import annotations

from pathlib import Path
import struct
import zlib

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_CHANNELS_BY_COLOR_TYPE = {0: 1, 2: 3, 4: 2, 6: 4}

def _paeth(left: int, up: int, up_left: int) -> int:
    estimate = left + up - up_left
    distance_left = abs(estimate - left)
    distance_up = abs(estimate - up)
    distance_up_left = abs(estimate - up_left)
    if distance_left <= distance_up and distance_left <= distance_up_left:
        return left
    if distance_up <= distance_up_left:
        return up
    return up_left


def _unfilter(data: bytes, width: int, height: int, channels: int) -> list[bytes]:
    stride = width * channels
    rows: list[bytes] = []
    previous = bytearray(stride)
    offset = 0
    for _ in range(height):
        if offset + 1 + stride > len(data):
            raise ValueError("PNG image data is truncated")
        filter_type = data[offset]
        raw = bytearray(data[offset + 1:offset + 1 + stride])
        offset += 1 + stride
        if filter_type == 0:
            pass
        elif filter_type == 1:
            for index in range(channels, stride):
                raw[index] = (raw[index] + raw[index - channels]) & 0xFF
        elif filter_type == 2:
            for index in range(stride):
                raw[index] = (raw[index] + previous[index]) & 0xFF
        elif filter_type == 3:
            for index in range(stride):
                left = raw[index - channels] if index >= channels else 0
                raw[index] = (raw[index] + ((left + previous[index]) >> 1)) & 0xFF
        elif filter_type == 4:
            for index in range(stride):
                left = raw[index - channels] if index >= channels else 0
                up_left = previous[index - channels] if index >= channels else 0
                raw[index] = (raw[index] + _paeth(left, previous[index], up_left)) & 0xFF
        else:
            raise ValueError(f"Unsupported PNG filter type {filter_type}")
        rows.append(bytes(raw))
        previous = raw
    return rows


def read_png(path: Path) -> tuple[int, int, int, list[bytes]]:
    """(width, height, channels, rows) of an 8-bit PNG that is not interlaced."""
    data = Path(path).read_bytes()
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError(f"{path} is not a PNG file")
    offset = len(PNG_SIGNATURE)
    header = None
    image_data = bytearray()
    while offset + 8 <= len(data):
        length, chunk_type = struct.unpack(">I4s", data[offset:offset + 8])
        chunk = data[offset + 8:offset + 8 + length]
        offset += 12 + length
        if chunk_type == b"IHDR":
            header = struct.unpack(">IIBBBBB", chunk)
        elif chunk_type == b"IDAT":
            image_data.extend(chunk)
        elif chunk_type == b"IEND":
            break
    if header is None:
        raise ValueError(f"{path} has no IHDR chunk")
    width, height, bit_depth, color_type, _, _, interlace = header
    if bit_depth != 8 or color_type not in _CHANNELS_BY_COLOR_TYPE or interlace != 0:
        raise ValueError(
            f"{path}: only 8-bit non-interlaced grayscale/RGB/RGBA PNG files are supported "
            f"(bit depth {bit_depth}, color type {color_type}, interlace {interlace})"
        )
    channels = _CHANNELS_BY_COLOR_TYPE[color_type]
    rows = _unfilter(zlib.decompress(bytes(image_data)), width, height, channels)
    return width, height, channels, rows


def encode_png(width: int, height: int, rows: list[bytes], channels: int = 4, filter_type: int = 0) -> bytes:
    """Raw 8-bit rows as a PNG."""
    color_type = {1: 0, 2: 4, 3: 2, 4: 6}[channels]
    stride = width * channels
    filtered = bytearray()
    previous = bytes(stride)
    for row in rows:
        if len(row) != stride:
            raise ValueError("Row length does not match width and channel count")
        filtered.append(filter_type)
        if filter_type == 0:
            filtered.extend(row)
        elif filter_type == 1:
            filtered.extend((row[index] - (row[index - channels] if index >= channels else 0)) & 0xFF for index in range(stride))
        elif filter_type == 2:
            filtered.extend((row[index] - previous[index]) & 0xFF for index in range(stride))
        elif filter_type == 3:
            filtered.extend((row[index] - (((row[index - channels] if index >= channels else 0) + previous[index]) >> 1)) & 0xFF for index in range(stride))
        elif filter_type == 4:
            filtered.extend(
                (row[index] - _paeth(row[index - channels] if index >= channels else 0, previous[index], previous[index - channels] if index >= channels else 0)) & 0xFF
                for index in range(stride)
            )
        else:
            raise ValueError(f"Unsupported PNG filter type {filter_type}")
        previous = bytes(row)

    def chunk(chunk_type: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + chunk_type + payload + struct.pack(">I", zlib.crc32(chunk_type + payload) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    return PNG_SIGNATURE + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(bytes(filtered), 6)) + chunk(b"IEND", b"")
