"""The credits of a track: who provided the data, under which licence, in the wording they ask for.

The wording rules are requirements of the licences: attributions are verbatim, dl-de/by and CC BY need a note that the
data was changed and a link to the source, and Copernicus data needs its liability sentence.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .data_root import data_root

OSM_COPYRIGHT_URL = "https://www.openstreetmap.org/copyright"
OSM_CREDIT = f"© OpenStreetMap contributors. The data is available under the Open Database License (ODbL 1.0): {OSM_COPYRIGHT_URL}"
COPERNICUS_LIABILITY = ("The organisations in charge of the Copernicus programme by law or by delegation do not incur any liability for any use of "
                        "the Copernicus WorldDEM-30")
CANOPY_ID = "world-chmv2-canopy"
CREDITS_FILE = "CREDITS.txt"
DINOV3_FILE = "DINOv3-LICENSE.md"
ROOT = data_root(__file__)
SHIPPED_LICENCES = "licences"


def licence_file(kept: str) -> Path:
    """A licence text the export copies: the one in `licences/` where it is there, else the one at `kept`."""
    shipped = ROOT / SHIPPED_LICENCES / Path(kept).name
    return shipped if shipped.is_file() else ROOT / kept


DINOV3_SOURCE = licence_file(f"acquisition/src/region_acquisition/providers/chm/{DINOV3_FILE}")
INTRO = ("This track was generated from the data sources listed below. Their data was changed in the process: terrain, buildings, roads and trees "
         "are derived from it and are not the original data.")
SCHEMA_VERSION = 1

# (key, name, pattern, licence page); the page is used where the source names none.
FAMILIES = (
    ("dinov3", "DINOv3 License", re.compile(r"dinov3", re.I), None),
    ("odbl", "ODbL 1.0", re.compile(r"\bodbl\b|open database licen[cs]e", re.I), "https://opendatacommons.org/licenses/odbl/1-0/"),
    ("dl-de-zero", "dl-de/zero-2-0", re.compile(r"(?:dl-de|datenlizenz deutschland)[^a-z0-9]*zero", re.I), "https://www.govdata.de/dl-de/zero-2-0"),
    ("dl-de-by", "dl-de/by-2-0", re.compile(r"(?:dl-de[^a-z0-9]*by|datenlizenz deutschland[^a-z0-9]*namensnennung)[^a-z0-9]*(?:version[^a-z0-9]*)?2[.-]0", re.I),
     "https://www.govdata.de/dl-de/by-2-0"),
    ("cc-by-4", "CC BY 4.0", re.compile(r"\bcc[ -]?by[ -]?4\.0\b(?![ -]?sa)|creative commons (?:attribution|namensnennung)[^0-9]{0,30}4\.0|"
                                       r"\battribution 4\.0\b|uvedenie autora[^0-9]{0,10}4\.0", re.I), "https://creativecommons.org/licenses/by/4.0/"),
    ("cc-by-3-es", "CC BY 3.0 ES", re.compile(r"\bcc[ -]?by[ -]?3\.0[ -]es\b", re.I), "https://creativecommons.org/licenses/by/3.0/es/"),
    ("cc-by-3", "CC BY 3.0", re.compile(r"\bcc[ -]?by[ -]?3\.0\b(?![ -]?(?:sa|es\b))", re.I), "https://creativecommons.org/licenses/by/3.0/"),
    ("cc-by-25", "CC BY 2.5", re.compile(r"\bcc[ -]?by[ -]?2\.5\b(?![ -]?sa)", re.I), "https://creativecommons.org/licenses/by/2.5/"),
    ("cc0", "CC0", re.compile(r"\bcc[ -]?0\b|public domain", re.I), "https://creativecommons.org/publicdomain/zero/1.0/"),
)
# Licence texts that forbid passing the data on.
NO_REDISTRIBUTION = re.compile(r"private reference only|no\s+(?:copying|redistribution)|\bno\s+[a-z, ]*redistribution|not\s+(?:to\s+be\s+)?redistribut", re.I)
CHANGE_NOTED = frozenset({"dl-de-by", "cc-by-4", "cc-by-3-es", "cc-by-3", "cc-by-25"})
# An attribution that already says the data was changed.
CHANGE_WORDING = re.compile(r"daten\s+(ge|be)(ä|ae)ndert|daten\s+bearbeitet|bearbeitet|\bmodified\b|\bchanged\b|\badapted\b|\bderived\b|obra derivada", re.I)
GERMAN_WORDING = re.compile(r"geobasis-de", re.I)


def family(licence: str, attribution: str = "") -> tuple[str, str, str | None]:
    """`(key, name, page)` of a licence; `("", licence, None)` for one not in `FAMILIES`."""
    for text in (licence, "" if licence else attribution):
        found = [(key, name, page) for key, name, pattern, page in FAMILIES if text and pattern.search(text)]
        if found:
            key, name, page = found[0]
            # A text that names several licences has no single page.
            return key, name, page if len(found) == 1 and len(text) <= 60 else None
    return "", licence, None


def no_redistribution(licence: str) -> bool:
    """Whether a licence text forbids passing the data on."""
    return bool(NO_REDISTRIBUTION.search(licence or ""))


def restricted(sources: Iterable[Mapping[str, Any]]) -> list[dict[str, str]]:
    """The sources whose licence forbids redistribution, each as `{id, authority, licence}`."""
    found: list[dict[str, str]] = []
    for source in sources or []:
        if isinstance(source, Mapping) and no_redistribution(str(source.get("licence") or "")):
            found.append({"id": str(source.get("id") or ""), "authority": str(source.get("authority") or source.get("id") or ""),
                          "licence": str(source.get("licence") or "")})
    return found


def restricted_in_report(report: Mapping[str, Any]) -> list[dict[str, str]]:
    """`restricted` for a run's report."""
    return restricted((report.get("dataset") or {}).get("sources") or [])


def _is_osm(source: Mapping[str, Any]) -> bool:
    return str(source.get("authority") or "").lower().startswith("openstreetmap") or str(source.get("id") or "").lower().startswith("osm")


def _german(source: Mapping[str, Any], key: str) -> bool:
    return key.startswith("dl-de") or str(source.get("id") or "").lower().startswith("de-") or bool(GERMAN_WORDING.search(str(source.get("attribution") or "")))


def _is_glo30(source: Mapping[str, Any]) -> bool:
    return "glo30" in str(source.get("id") or "").lower() or "worlddem-30" in str(source.get("attribution") or "").lower()


def _entry(source: Mapping[str, Any]) -> dict[str, Any]:
    authority = str(source.get("authority") or source.get("id") or "").strip()
    credit = str(source.get("attribution") or "").strip()
    licence = str(source.get("licence") or "").strip()
    key, name, page = family(licence, credit)
    note = ""
    if key in CHANGE_NOTED and not CHANGE_WORDING.search(credit):
        note = "Daten geändert" if _german(source, key) else "modified"
        credit = f"{credit.rstrip('. ,;')}, {note}" if credit else note
    if _is_glo30(source) and COPERNICUS_LIABILITY.lower() not in credit.lower():
        credit = f"{credit.rstrip('. ')}. {COPERNICUS_LIABILITY}" if credit else COPERNICUS_LIABILITY
    return {"authority": authority, "products": [], "credit": credit, "licence": licence or name, "licence_url": str(source.get("licence_url") or page or ""),
            "change_note": note, "urls": [], "ids": []}


def build(sources: Iterable[Mapping[str, Any]], extra: Sequence[tuple[str, str]] = ()) -> dict[str, Any]:
    """The credits of `sources`, OpenStreetMap first. `extra` are further `(label, credit)` pairs."""
    entries: list[dict[str, Any]] = []
    osm: dict[str, Any] | None = None
    held: dict[tuple[str, str], dict[str, Any]] = {}
    canopy = False
    for source in sources or []:
        if not isinstance(source, Mapping):
            continue
        product = str(source.get("product") or "").replace("_", " ")
        identifier = str(source.get("id") or "")
        canopy = canopy or identifier == CANOPY_ID
        if _is_osm(source):
            if osm is None:
                osm = {"authority": "OpenStreetMap contributors", "products": [], "credit": OSM_CREDIT, "licence": "ODbL 1.0",
                       "licence_url": FAMILIES[1][3], "change_note": "", "urls": [], "ids": []}
            target = osm
        else:
            entry = _entry(source)
            if not entry["authority"] or not product:
                continue
            target = held.setdefault((entry["authority"], entry["credit"]), entry)
            if target is entry:
                entries.append(entry)
        if product and product not in target["products"]:
            target["products"].append(product)
        url = str(source.get("url") or "")
        if not _is_osm(source) and url.startswith(("https://", "http://")) and "{" not in url and url not in target["urls"]:
            target["urls"].append(url)
        if identifier and identifier not in target["ids"]:
            target["ids"].append(identifier)
    ordered = ([osm] if osm else []) + entries
    notes = [f"{label}: {credit}" for label, credit in extra if credit.strip() and not any(credit.strip() in entry["credit"] for entry in ordered)]
    return {"schema_version": SCHEMA_VERSION, "intro": INTRO if ordered or notes else "", "sources": ordered, "notes": notes, "dinov3": canopy}


def _sources_of_providers(providers: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [{"id": str(key), "authority": "OpenStreetMap contributors" if str(key) == "osm" else str(key), "product": str(key),
             "attribution": (value or {}).get("attribution")} for key, value in (providers or {}).items()]


def from_facts(facts: Mapping[str, Any], extra: Sequence[tuple[str, str]] = ()) -> dict[str, Any]:
    """The credits from the project's section `package`."""
    return build(facts.get("dataset_sources") or _sources_of_providers(facts.get("providers") or {}), extra)


def from_report(report: Mapping[str, Any], extra: Sequence[tuple[str, str]] = ()) -> dict[str, Any]:
    """The credits from a build's `report.json`."""
    sources = (report.get("dataset") or {}).get("sources") or []
    if not sources:
        sources = _sources_of_providers((report.get("region_package") or {}).get("providers") or {})
    return build(sources, extra)


def with_extra(credits: Mapping[str, Any], extra: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """The credits with further `(label, credit)` pairs, leaving out what is already named."""
    found = dict(credits)
    notes = list(found.get("notes") or [])
    for label, credit in extra:
        credit = credit.strip()
        if credit and not any(credit in entry["credit"] for entry in found.get("sources") or []) and not any(credit in note for note in notes):
            notes.append(f"{label}: {credit}")
    found["notes"] = notes
    found["intro"] = found.get("intro") or (INTRO if found.get("sources") or notes else "")
    return found


def kept_fields(source: Mapping[str, Any]) -> dict[str, Any]:
    """The fields of a source that the credits read."""
    return {key: source[key] for key in ("authority", "id", "attribution", "product", "licence", "licence_url", "url") if source.get(key) is not None}


def text(credits: Mapping[str, Any]) -> str:
    """The text of `CREDITS.txt`."""
    lines = ["CREDITS", "", credits.get("intro") or INTRO, ""]
    sources = credits.get("sources") or []
    for entry in sources:
        lines.append(f"* {entry['authority']} ({', '.join(entry['products'])})")
        if entry["credit"]:
            lines.append(f"  {entry['credit']}")
        if entry["licence"]:
            lines.append(f"  Licence: {entry['licence']}" + (f" - {entry['licence_url']}" if entry["licence_url"] else ""))
        lines.extend(f"  Source page: {url}" for url in entry.get("urls") or [] if url not in entry["credit"])
        lines.append("")
    for note in credits.get("notes") or []:
        lines.extend([f"* {note}", ""])
    pages = list({entry["licence_url"]: entry["licence"] for entry in reversed(sources) if entry["licence_url"]}.items())[::-1]
    pages = [(name, url) for url, name in pages]
    if pages:
        lines.append("Licences")
        lines.extend(f"- {name}: {url}" for name, url in pages)
        lines.append("")
    if credits.get("dinov3"):
        lines.extend([f"The canopy heights were made with a model under the DINOv3 License: its text is the file {DINOV3_FILE} beside this one.", ""])
    return "\n".join(lines).rstrip("\n") + "\n"


TREE_LICENCES = "assets/trees/generator"
THIRD_PARTY_FILE = "THIRD-PARTY-LICENSES.txt"


def tree_licences() -> bytes | None:
    """The licence texts of the 3D tree models (EZ-Tree and three.js, both MIT), or None where the files are missing."""
    parts = []
    for title, name in (("EZ-Tree 1.1.0 (MIT), which grew the tree models", "LICENSE-EZ-TREE.txt"), ("three.js (MIT), bundled with EZ-Tree", "LICENSE-THREE.txt")):
        path = licence_file(f"{TREE_LICENCES}/{name}")
        if not path.is_file():
            return None
        parts.append(f"{title}\n{'=' * len(title)}\n\n{path.read_text(encoding='utf-8').strip()}\n")
    parts.append("The bark textures of the tree models are ambientCG Bark001, Bark002 and Bark003 (CC0 1.0, https://ambientcg.com).\n")
    return "\n".join(parts).encode("utf-8")


def files(credits: Mapping[str, Any], trees: bool = False) -> dict[str, bytes]:
    """The credit and licence files of a track by name. `trees`: the track contains 3D tree models."""
    found: dict[str, bytes] = {}
    if credits.get("sources") or credits.get("notes"):
        found[CREDITS_FILE] = text(credits).encode("utf-8")
    if credits.get("dinov3") and DINOV3_SOURCE.is_file():
        found[DINOV3_FILE] = DINOV3_SOURCE.read_bytes()
    if trees and (licences := tree_licences()) is not None:
        found[THIRD_PARTY_FILE] = licences
    return found
