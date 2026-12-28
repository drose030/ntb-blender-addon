#!/usr/bin/env python3
"""Build the installable add-on zip: `python3 build.py [OUTPUT_DIRECTORY]` (default `dist/`). The same sources give the
same bytes."""
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ADDON = ROOT / "addon"


def members() -> dict[str, Path]:
    """The files of the zip by their name in it."""
    found = {path.relative_to(ADDON).as_posix(): path for path in sorted(ADDON.rglob("*"))
             if path.is_file() and "__pycache__" not in path.parts and not path.name.startswith(".")}
    found.update({name: ROOT / name for name in ("LICENSE", "THIRD_PARTY.md")})
    return found


def build(output_directory: Path) -> Path:
    manifest = (ADDON / "blender_manifest.toml").read_text(encoding="utf-8")
    name, version = (re.search(rf'^{key}\s*=\s*"([^"]+)"', manifest, re.MULTILINE).group(1) for key in ("id", "version"))
    target = Path(output_directory) / f"{name}-{version}.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w") as archive:
        for member, path in members().items():
            info = zipfile.ZipInfo(member, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes())
    return target


if __name__ == "__main__":
    print(build(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "dist"))
