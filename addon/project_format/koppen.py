"""The Koeppen-Geiger climate class of a place, from a table at 0.5 degrees.

Data: Beck, H.E., McVicar, T.R., Vergopolan, N. et al. High-resolution (1 km) Koeppen-Geiger maps for 1901-2099 based on
constrained CMIP6 projections. Scientific Data 10, 724 (2023), the 1991-2020 map, figshare record 21789074, CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). Changes: see THIRD_PARTY.md.
"""
from __future__ import annotations

import zlib
from functools import lru_cache
from pathlib import Path

from .data_root import data_root

TABLE_FILE = data_root(__file__) / "assets" / "climate" / "koppen_0p5.bin"
STEP_DEGREES = 0.5
COLUMNS, ROWS = 720, 360
# The table's values 1 to 30.
CLASSES = ("Af", "Am", "Aw", "BWh", "BWk", "BSh", "BSk", "Csa", "Csb", "Csc", "Cwa", "Cwb", "Cwc", "Cfa", "Cfb", "Cfc",
           "Dsa", "Dsb", "Dsc", "Dsd", "Dwa", "Dwb", "Dwc", "Dwd", "Dfa", "Dfb", "Dfc", "Dfd", "ET", "EF")


@lru_cache(maxsize=2)
def _cells(path: Path = TABLE_FILE) -> bytes:
    data = zlib.decompress(Path(path).read_bytes())
    if len(data) != COLUMNS * ROWS:
        raise ValueError(f"{path}: {len(data)} cells, expected {COLUMNS * ROWS}")
    return data


def koppen_at(lon: float, lat: float, path: Path = TABLE_FILE) -> str | None:
    """The class (`Cfb`) at a point, or None on the open sea."""
    if not (-180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
        return None
    column = min(COLUMNS - 1, int((lon + 180.0) / STEP_DEGREES))
    row = min(ROWS - 1, int((90.0 - lat) / STEP_DEGREES))
    value = _cells(Path(path))[row * COLUMNS + column]
    return CLASSES[value - 1] if value else None
