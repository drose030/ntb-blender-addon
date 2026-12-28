"""Data a build leaves in the run folder beside the project.

A sidecar is a module with `DIRECTORY`, `requested(request)` and `load(run_directory)`. Those in `DISTANT` become KN5
files of their own and also have `PLAN_KEY`, `write_kn5`, `package_options` and `contribution`.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from . import ai_line, csp_traffic, far_belt, horizon
from .tree_fx import LIBRARY_DIRECTORY

REQUESTED = (csp_traffic, far_belt, horizon, ai_line)
# In the order of `models.ini`.
DISTANT = (far_belt, horizon)
# What has to be copied with a project.
DIRECTORIES = (LIBRARY_DIRECTORY, *(sidecar.DIRECTORY for sidecar in REQUESTED))


def load(request: dict[str, Any], run_directory: Path) -> dict[str, Any]:
    """The sidecars the request asks for, by `DIRECTORY`; None for one the run does not hold."""
    return {sidecar.DIRECTORY: sidecar.load(run_directory) if sidecar.requested(request) else None for sidecar in REQUESTED}


def clear(run_directory: Path) -> None:
    """Removes the requested sidecars of an earlier build; the tree models stay."""
    for sidecar in REQUESTED:
        shutil.rmtree(Path(run_directory) / sidecar.DIRECTORY, ignore_errors=True)
