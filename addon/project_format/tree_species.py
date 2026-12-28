"""Which tree species are typical for a place, from `config/tree_species_by_country.json`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .data_root import data_root

CODE_ROOT = data_root(__file__)
TABLE_FILE = Path("config") / "tree_species_by_country.json"
SETTINGS = ("woodland", "street")
FALLBACK = "default"


def load_table(root: Path = CODE_ROOT) -> dict[str, Any]:
    return json.loads((Path(root) / TABLE_FILE).read_text(encoding="utf-8"))


def continent_of(country: str, table: dict[str, Any] | None = None) -> str | None:
    """The continent of an ISO country code."""
    table = table or load_table()
    code = country.upper()
    for continent, codes in table["continent_of_country"].items():
        if code in codes:
            return continent
    return None


def zone_of(country: str, koppen: str | None, table: dict[str, Any] | None = None) -> str | None:
    """The climate zone for a country and a Koeppen-Geiger class such as `Cfb`, or None."""
    table = table or load_table()
    if not koppen:
        return None
    code = koppen.strip()
    code = code[:1].upper() + code[1:].lower()
    override = table["zone_override"].get(country.lower(), {})
    continent = continent_of(country, table)
    for pool in (override, table["koppen_zone"].get(continent, {})):
        for key in (code, code[:2], code[:1]):
            if key in pool:
                return pool[key]
    return None


def zone_shares(zone: str, setting: str, table: dict[str, Any] | None = None) -> dict[str, float]:
    """The genus shares of a zone; `alias_of` borrows another zone's."""
    table = table or load_table()
    block = table["zones"][zone][setting]
    seen = {zone}
    while "alias_of" in block:
        zone = block["alias_of"]
        if zone in seen:
            raise ValueError(f"alias loop at {zone}")
        seen.add(zone)
        block = table["zones"][zone][setting]
    return dict(block["shares"])


def _matches(koppen: str | None, prefixes: list[str] | None) -> bool:
    """Whether a class starts with one of the prefixes; no list or no class matches anything."""
    if not prefixes or not koppen:
        return True
    return any(koppen.startswith(prefix) for prefix in prefixes)


def region_zone(country: str, koppen: str | None, lon: float | None, lat: float | None, table: dict[str, Any] | None = None) -> str | None:
    """The zone of the first `zone_regions` entry the place lies in, or None."""
    table = table or load_table()
    if lon is None or lat is None:
        return None
    for region in table.get("zone_regions", []):
        west, south, east, north = region["bbox"]
        if not (west <= lon <= east and south <= lat <= north):
            continue
        if region.get("countries") and country.lower() not in region["countries"]:
            continue
        if region.get("koppen") and not (koppen and _matches(koppen, region["koppen"])):
            continue
        return region["zone"]
    return None


def coastal_shares(zone: str | None, koppen: str | None, table: dict[str, Any]) -> dict[str, float] | None:
    """The street shares at the sea in a zone, or None."""
    seen: set[str] = set()
    while zone and zone not in seen:
        seen.add(zone)
        block = table["zones"][zone]
        if "street_coastal" in block and _matches(koppen, block["street_coastal"].get("koppen")):
            return dict(block["street_coastal"]["shares"])
        zone = block["street"].get("alias_of")
    return None


def shares_for(country: str, koppen: str | None, setting: str, table: dict[str, Any] | None = None,
               lon: float | None = None, lat: float | None = None, coastal: bool = False) -> dict[str, float]:
    """The genus shares for a place.

    The first that applies: the sea front (`coastal`, streets only), a region (`zone_regions`), the country's own row
    where its climate fits, the zone of continent and climate, the default.
    """
    table = table or load_table()
    zone = region_zone(country, koppen, lon, lat, table)
    if coastal and setting == "street":
        row = coastal_shares(zone or zone_of(country, koppen, table), koppen, table)
        if row:
            return row
    if zone:
        return zone_shares(zone, setting, table)
    own = table["countries"].get(country.lower())
    if own and country.lower() != FALLBACK and _matches(koppen, table.get("country_koppen", {}).get(country.lower())):
        return dict(own[setting]["shares"])
    zone = zone_of(country, koppen, table)
    if zone:
        return zone_shares(zone, setting, table)
    return dict(table["countries"][FALLBACK][setting]["shares"])


def shares_at(country: str | None, lon: float, lat: float, setting: str, table: dict[str, Any] | None = None,
              coastal: bool = False) -> dict[str, float]:
    """`shares_for` at a point."""
    from .koppen import koppen_at

    return shares_for(country or "", koppen_at(lon, lat), setting, table, lon, lat, coastal)


def _models(shares: dict[str, float], table: dict[str, Any]) -> dict[str, float]:
    mapped: dict[str, float] = {}
    for genus, share in shares.items():
        model = table["genera"][genus]["model"]
        mapped[model] = mapped.get(model, 0.0) + share
    total = sum(mapped.values())
    return {model: share / total for model, share in sorted(mapped.items())}


def model_shares_for(country: str, koppen: str | None, setting: str, table: dict[str, Any] | None = None,
                     lon: float | None = None, lat: float | None = None, coastal: bool = False) -> dict[str, float]:
    """`shares_for` as shares of the tree models, summing to 1."""
    table = table or load_table()
    return _models(shares_for(country, koppen, setting, table, lon, lat, coastal), table)


def model_shares_at(country: str | None, lon: float, lat: float, setting: str, table: dict[str, Any] | None = None,
                    coastal: bool = False) -> dict[str, float]:
    table = table or load_table()
    return _models(shares_at(country, lon, lat, setting, table, coastal), table)


def genus_shares(country: str, setting: str, table: dict[str, Any] | None = None) -> dict[str, float]:
    """The genus shares of a country, else the default's."""
    table = table or load_table()
    row = table["countries"].get(country.lower()) or table["countries"][FALLBACK]
    return dict(row[setting]["shares"])


def model_shares(country: str, setting: str, table: dict[str, Any] | None = None) -> dict[str, float]:
    """`genus_shares` as shares of the tree models, summing to 1."""
    table = table or load_table()
    return _models(genus_shares(country, setting, table), table)


def wanted_genera(table: dict[str, Any] | None = None) -> dict[str, float]:
    """The genera without a model of their own, each with its largest share."""
    table = table or load_table()
    wanted = {genus for genus, info in table["genera"].items() if info["model_wanted"]}
    best: dict[str, float] = {}
    for row in [*table["countries"].values(), *table["zones"].values()]:
        for setting in SETTINGS:
            for genus, share in row[setting].get("shares", {}).items():
                if genus in wanted:
                    best[genus] = max(best.get(genus, 0.0), share)
    return dict(sorted(best.items(), key=lambda item: -item[1]))


def genus_of(tags: dict[str, Any], table: dict[str, Any] | None = None) -> str | None:
    """The genus an OSM tree names in `genus`, `species` or `species:wikidata`, or None."""
    table = table or load_table()
    name = str(tags.get("genus") or "").strip()
    if not name:
        name = str(tags.get("species") or "").strip()
    if not name:
        name = table.get("species_wikidata", {}).get(str(tags.get("species_wikidata") or "").strip(), "")
    words = name.split()
    if len(words) >= 2:
        binomial = f"{words[0].capitalize()} {words[1].lower()}"
        if binomial in table["genera"]:
            return binomial  # a species with a model of its own
    return words[0].capitalize() if words else None


def species_model(genus: str | None, table: dict[str, Any] | None = None) -> str | None:
    """The model's species for a genus, or None."""
    table = table or load_table()
    info = table["genera"].get(genus or "")
    return info["model"] if info else None
