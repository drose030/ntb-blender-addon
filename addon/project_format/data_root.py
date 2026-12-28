"""Finds the data folders `config/` and `assets/`."""

from __future__ import annotations

from pathlib import Path

# The file that marks the add-on's folder; without it the code runs inside the NTB repository.
SHIPPED_MARKER = Path("blender_manifest.toml")


def data_root(module_file: str) -> Path:
    """The folder that holds `config/` and `assets/` for a module of this package."""
    here = Path(module_file).resolve()
    shipped = here.parents[1]
    return shipped if (shipped / SHIPPED_MARKER).is_file() else here.parents[3]
