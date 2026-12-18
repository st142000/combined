"""Country geometry registry, GeoJSON ring extraction, and hotspot presets."""

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

__all__ = [
    "CONTINENTS_GEO",
    "HOTSPOT_REGIONS",
    "_extract_rings",
    "_load_countries_data",
    "get_all_countries",
    "get_country_data",
]

_COUNTRIES_CACHE: Optional[List[Dict[str, Any]]] = None
_ISO_INDEX: Dict[str, Dict[str, Any]] = {}
_NAME_INDEX: Dict[str, Dict[str, Any]] = {}


def _load_countries_data() -> List[Dict[str, Any]]:
    """Loads and caches the simplified Natural Earth 110m countries vector dataset."""
    global _COUNTRIES_CACHE
    if _COUNTRIES_CACHE is not None:
        return _COUNTRIES_CACHE

    json_path = os.path.join(os.path.dirname(__file__), "data", "countries.json")
    if os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                _COUNTRIES_CACHE = json.load(f)
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            _COUNTRIES_CACHE = []
    else:
        _COUNTRIES_CACHE = []

    for c in _COUNTRIES_CACHE:
        if "geom" in c and "geometry" not in c:
            c["geometry"] = c["geom"]
        iso = str(c.get("iso", "")).upper()
        name = str(c.get("name", "")).lower()
        if iso:
            _ISO_INDEX[iso] = c
        if name:
            _NAME_INDEX[name] = c
    return _COUNTRIES_CACHE


def get_country_data(iso_or_name: str) -> Optional[Dict[str, Any]]:
    """Resolves a country by ISO-3166 alpha-3 code or common name."""
    _load_countries_data()
    key = str(iso_or_name or "").strip()
    if not key:
        return None
    if key.upper() in _ISO_INDEX:
        return _ISO_INDEX[key.upper()]
    key_lower = key.lower()
    if key_lower in _NAME_INDEX:
        return _NAME_INDEX[key_lower]

    wb_re = re.compile(rf"\b{re.escape(key_lower)}\b")
    wb_matches = [(name, c) for name, c in _NAME_INDEX.items() if wb_re.search(name)]
    if wb_matches:
        wb_matches.sort(key=lambda item: (len(item[0]), item[0]))
        return wb_matches[0][1]

    prefix_matches = [(name, c) for name, c in _NAME_INDEX.items() if name.startswith(key_lower)]
    if prefix_matches:
        prefix_matches.sort(key=lambda item: (len(item[0]), item[0]))
        return prefix_matches[0][1]

    if len(key_lower) >= 3:
        sub_matches = [(name, c) for name, c in _NAME_INDEX.items() if key_lower in name]
        if sub_matches:
            sub_matches.sort(key=lambda item: (len(item[0]), item[0]))
            return sub_matches[0][1]
    return None


def get_all_countries() -> List[Dict[str, Any]]:
    """Returns a shallow copy of all available sovereign countries."""
    return list(_load_countries_data())


def _extract_rings(geom: Any) -> List[List[Tuple[float, float]]]:
    """Extracts polygon linear rings as lists of ``(lat, lon)`` coordinates."""
    if not isinstance(geom, dict):
        return []
    gtype = geom.get("type", "Polygon")
    coords = geom.get("coordinates", [])
    if not isinstance(coords, list):
        return []
    poly_rings = coords if gtype == "Polygon" else ([ring for poly in coords for ring in poly] if gtype == "MultiPolygon" else [])
    return [[(float(pt[1]), float(pt[0])) for pt in ring] for ring in poly_rings if isinstance(ring, list) and len(ring) >= 3]


CONTINENTS_GEO: Dict[str, List[List[Tuple[float, float]]]] = {
    "north_america": [
        [(70, -165), (71, -155), (69, -135), (60, -140), (54, -130), (48, -125),
         (38, -123), (32, -117), (24, -110), (18, -105), (15, -92), (9, -83),
         (8, -78), (11, -75), (16, -83), (21, -89), (26, -81), (30, -85),
         (35, -76), (42, -70), (45, -66), (47, -53), (52, -56), (58, -62),
         (62, -75), (64, -85), (58, -94), (52, -82), (55, -78), (60, -65),
         (70, -70), (74, -95), (72, -120), (70, -140), (70, -165)]
    ],
    "south_america": [
        [(11, -75), (8, -60), (4, -51), (-2, -44), (-7, -35), (-13, -39),
         (-23, -42), (-30, -50), (-38, -58), (-46, -66), (-54, -68), (-55, -72),
         (-50, -75), (-42, -74), (-33, -72), (-23, -71), (-15, -76), (-5, -81),
         (2, -79), (8, -77), (11, -75)]
    ],
    "europe": [
        [(36, -6), (43, -9), (44, 0), (49, -2), (51, 2), (54, 8),
         (58, 6), (62, 5), (71, 25), (68, 45), (60, 30), (55, 21),
         (54, 14), (46, 13), (40, 18), (37, 15), (36, -6)]
    ],
    "asia": [
        [(76, 100), (74, 135), (65, 170), (60, 162), (52, 142), (43, 132),
         (38, 120), (32, 122), (22, 114), (20, 107), (10, 104), (1, 104),
         (10, 99), (16, 96), (22, 91), (21, 87), (13, 80), (8, 77),
         (20, 70), (25, 62), (27, 51), (13, 45), (25, 35), (37, 36),
         (42, 48), (48, 52), (55, 60), (60, 60), (70, 70), (76, 100)]
    ],
    "africa": [
        [(37, 10), (32, 32), (28, 34), (12, 44), (12, 51), (0, 42),
         (-12, 40), (-25, 33), (-34, 18), (-30, 15), (-16, 12), (-5, 12),
         (4, 9), (5, -1), (5, -10), (12, -16), (21, -17), (28, -13),
         (35, -6), (37, 10)]
    ],
    "australia": [
        [(-12, 132), (-12, 142), (-18, 146), (-25, 153), (-34, 151), (-38, 145),
         (-35, 138), (-35, 118), (-32, 116), (-22, 114), (-16, 123), (-15, 130),
         (-12, 132)]
    ],
}

HOTSPOT_REGIONS: Dict[str, Dict[str, Any]] = {
    "TWN": {
        "name": "Taiwan & Taiwan Strait",
        "center": (23.8, 121.0),
        "polygon": [
            (25.3, 121.5), (25.0, 122.0), (24.4, 121.9), (23.5, 121.5),
            (22.0, 120.9), (21.9, 120.8), (22.5, 120.3), (23.2, 120.1),
            (24.1, 120.4), (25.0, 121.2), (25.3, 121.5),
        ],
        "strait_corridor": [
            (25.5, 119.8), (24.5, 119.2), (23.5, 118.8), (22.5, 118.5),
        ],
    },
    "UKR": {
        "name": "Ukraine & Black Sea",
        "center": (48.4, 31.2),
        "polygon": [
            (52.4, 33.2), (51.8, 34.3), (50.3, 35.8), (49.3, 39.8), (48.0, 38.8),
            (47.1, 37.5), (46.5, 35.0), (45.3, 36.5), (44.4, 34.0), (45.3, 32.5),
            (46.6, 31.5), (45.4, 29.6), (46.3, 28.2), (48.0, 26.2), (48.3, 23.3),
            (50.3, 24.0), (51.5, 23.6), (51.9, 25.6), (52.0, 30.5), (52.4, 33.2),
        ],
    },
    "PAN": {
        "name": "Panama Canal Corridor",
        "center": (9.1, -79.7),
        "polygon": [
            (9.6, -82.6), (9.0, -80.0), (9.4, -79.0), (8.5, -77.5),
            (7.5, -78.2), (8.3, -79.0), (8.0, -80.5), (8.3, -82.9), (9.6, -82.6),
        ],
    },
}
