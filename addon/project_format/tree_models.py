"""The list of tree models, `assets/trees/models.json`, which the add-on does not contain."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .data_root import data_root

TREES_DIRECTORY = data_root(__file__) / "assets" / "trees"
DEFINITIONS_FILE = TREES_DIRECTORY / "models.json"


def definitions(directory: Path = TREES_DIRECTORY) -> dict[str, Any]:
    """The models with kind, species and height."""
    return json.loads((Path(directory) / "models.json").read_text(encoding="utf-8"))
