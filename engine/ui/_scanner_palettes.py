"""
engine/ui/_scanner_palettes.py
Curated palettes, scientific colormaps, and LUT interpolation helpers for scanners.
"""

from typing import Dict, List, Tuple, Union

import numpy as np

from engine.utils.opts import resolve_named_preset


SCANNER_PALETTES: Dict[str, Dict[str, Tuple[int, int, int]]] = {
    "cyan": {
        "core": (0, 240, 255),
        "glow": (6, 182, 212),
        "trail": (8, 145, 178),
        "tint": (6, 78, 59),
        "accent": (165, 243, 252),
        "bg": (6, 22, 38),
    },
    "emerald": {
        "core": (52, 211, 153),
        "glow": (16, 185, 129),
        "trail": (5, 150, 105),
        "tint": (4, 120, 87),
        "accent": (167, 243, 208),
        "bg": (4, 24, 16),
    },
    "amber": {
        "core": (251, 191, 36),
        "glow": (245, 158, 11),
        "trail": (217, 119, 6),
        "tint": (180, 83, 9),
        "accent": (254, 243, 199),
        "bg": (28, 16, 4),
    },
    "crimson": {
        "core": (248, 113, 113),
        "glow": (239, 68, 68),
        "trail": (220, 38, 38),
        "tint": (185, 28, 28),
        "accent": (254, 202, 202),
        "bg": (32, 8, 8),
    },
    "violet": {
        "core": (192, 132, 252),
        "glow": (168, 85, 247),
        "trail": (147, 51, 234),
        "tint": (126, 34, 206),
        "accent": (243, 232, 255),
        "bg": (28, 10, 38),
    },
    "blue": {
        "core": (96, 165, 250),
        "glow": (59, 130, 246),
        "trail": (37, 99, 235),
        "tint": (29, 78, 216),
        "accent": (191, 219, 254),
        "bg": (10, 20, 42),
    },
}

HEATMAP_COLORMAPS: Dict[str, List[Tuple[int, int, int]]] = {
    "turbo": [
        (48, 18, 59),
        (70, 134, 251),
        (27, 229, 181),
        (164, 252, 60),
        (251, 185, 56),
        (227, 73, 24),
        (122, 4, 3),
    ],
    "inferno": [
        (0, 0, 4),
        (87, 16, 110),
        (187, 55, 84),
        (249, 142, 9),
        (252, 255, 164),
    ],
    "thermal": [
        (10, 15, 45),
        (60, 20, 120),
        (180, 40, 140),
        (240, 100, 40),
        (255, 220, 80),
        (255, 255, 255),
    ],
    "viridis": [
        (68, 1, 84),
        (49, 104, 142),
        (53, 183, 121),
        (253, 231, 37),
    ],
    "cyberpunk": [
        (15, 10, 30),
        (120, 20, 140),
        (255, 0, 128),
        (0, 240, 255),
        (255, 255, 255),
    ],
    "plasma": [
        (13, 8, 135),
        (126, 3, 168),
        (204, 71, 120),
        (248, 149, 64),
        (240, 249, 33),
    ],
    "radar_green": [
        (4, 24, 16),
        (16, 185, 129),
        (52, 211, 153),
        (236, 253, 245),
    ],
}

_COLORMAP_LUT_CACHE: Dict[str, np.ndarray] = {}


def _interpolate_color_stops(
    t: float,
    stops: List[Tuple[int, int, int]],
) -> Tuple[int, int, int]:
    """Linearly interpolates across a multi-stop color gradient."""
    t_clamped = max(0.0, min(1.0, float(t)))
    if len(stops) == 1:
        return stops[0]
    segments = len(stops) - 1
    scaled = t_clamped * segments
    idx = min(int(scaled), segments - 1)
    local_t = scaled - idx
    c1 = stops[idx]
    c2 = stops[idx + 1]
    return (
        int(c1[0] + (c2[0] - c1[0]) * local_t),
        int(c1[1] + (c2[1] - c1[1]) * local_t),
        int(c1[2] + (c2[2] - c1[2]) * local_t),
    )


def sample_colormap(name: str, t: float) -> Tuple[int, int, int]:
    """Samples an RGB color from a named scientific colormap at normalized position t in [0, 1]."""
    stops = resolve_named_preset(name, HEATMAP_COLORMAPS, "heatmap colormap")
    return _interpolate_color_stops(t, stops)


def get_colormap_lut(name: str) -> np.ndarray:
    """Returns a pre-cached 256x4 RGBA lookup table for the specified colormap."""
    stops = resolve_named_preset(name, HEATMAP_COLORMAPS, "heatmap colormap")
    key = str(name).strip().lower()
    if key in _COLORMAP_LUT_CACHE:
        return _COLORMAP_LUT_CACHE[key]
    lut = np.zeros((256, 4), dtype=np.uint8)
    for i in range(256):
        t = i / 255.0
        r, g, b = _interpolate_color_stops(t, stops)
        # Alpha ramps from transparent at near-zero density to full opacity
        a = int(255 * min(1.0, t * 1.8))
        lut[i] = [r, g, b, a]
    _COLORMAP_LUT_CACHE[key] = lut
    return lut


def resolve_scanner_palette(
    palette_or_color: Union[str, Tuple[int, int, int]],
) -> Dict[str, Tuple[int, int, int]]:
    """Resolves palette dictionary from preset name or custom RGB tuple."""
    if isinstance(palette_or_color, str):
        return resolve_named_preset(palette_or_color, SCANNER_PALETTES, "scanner palette")
    if isinstance(palette_or_color, (tuple, list)) and len(palette_or_color) >= 3:
        r, g, b = int(palette_or_color[0]), int(palette_or_color[1]), int(palette_or_color[2])
        return {
            "core": (min(255, int(r * 1.2)), min(255, int(g * 1.2)), min(255, int(b * 1.2))),
            "glow": (r, g, b),
            "trail": (max(0, int(r * 0.8)), max(0, int(g * 0.8)), max(0, int(b * 0.8))),
            "tint": (max(0, int(r * 0.4)), max(0, int(g * 0.4)), max(0, int(b * 0.4))),
            "accent": (255, 255, 255),
            "bg": (max(0, int(r * 0.1)), max(0, int(g * 0.1)), max(0, int(b * 0.1))),
        }
    raise TypeError(f"Expected scanner palette name or RGB tuple, got {type(palette_or_color).__name__}")


__all__ = [
    "HEATMAP_COLORMAPS",
    "SCANNER_PALETTES",
    "get_colormap_lut",
    "resolve_scanner_palette",
    "sample_colormap",
]
