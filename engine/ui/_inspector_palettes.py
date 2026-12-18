"""Color palettes and stamp presets for the visual journalism inspector toolkit."""

from typing import Tuple, Union, Dict

from engine.core.surface import _extract_rgb_float
from engine.utils.opts import resolve_named_preset


HIGHLIGHTER_PALETTES = {
    "yellow": (255, 230, 0),
    "cyan": (0, 225, 255),
    "coral": (255, 68, 102),
    "mint": (16, 215, 140),
    "amber": (255, 165, 20),
}

STAMP_PRESETS = {
    "DECLASSIFIED": {"color": (195, 35, 45), "angle": -12.0, "border": 2.5},
    "TOP SECRET": {"color": (210, 25, 30), "angle": 8.0, "border": 3.0},
    "CONFIDENTIAL": {"color": (180, 50, 30), "angle": -15.0, "border": 2.5},
    "EXHIBIT A": {"color": (25, 75, 180), "angle": -6.0, "border": 2.5},
    "RESTRICTED": {"color": (175, 40, 40), "angle": 10.0, "border": 2.5},
    "VERIFIED": {"color": (20, 140, 80), "angle": -8.0, "border": 2.5},
}

PUSHPIN_PALETTES = {
    "ruby": {"core": (220, 38, 38), "rim": (153, 27, 27), "glint": (254, 202, 202)},
    "brass": {"core": (217, 119, 6), "rim": (146, 64, 14), "glint": (254, 240, 138)},
    "silver": {"core": (148, 163, 184), "rim": (71, 85, 105), "glint": (248, 250, 252)},
    "emerald": {"core": (16, 185, 129), "rim": (4, 120, 87), "glint": (167, 243, 208)},
    "sapphire": {"core": (37, 99, 235), "rim": (29, 78, 216), "glint": (191, 219, 254)},
    "black": {"core": (30, 41, 59), "rim": (15, 23, 42), "glint": (148, 163, 184)},
    "amber": {"core": (245, 158, 11), "rim": (180, 83, 9), "glint": (254, 243, 199)},
    "white": {"core": (226, 232, 240), "rim": (148, 163, 184), "glint": (255, 255, 255)},
}

STRING_PALETTES = {
    "red": (220, 38, 38),
    "crimson": (185, 28, 28),
    "yellow": (234, 179, 8),
    "amber": (245, 158, 11),
    "white": (241, 245, 249),
    "black": (30, 41, 59),
    "blue": (37, 99, 235),
}

TAPE_PALETTES = {
    "beige": (244, 235, 218),
    "scotch": (240, 248, 255),
    "yellow": (254, 240, 138),
    "white": (250, 250, 250),
}

LOUPE_BEZEL_PALETTES = {
    "tactical": {"highlight": (100, 116, 139), "core": (30, 41, 59), "shadow": (15, 23, 42), "knurl": (10, 15, 28), "hairline": (148, 163, 184)},
    "brass": {"highlight": (253, 224, 71), "core": (217, 119, 6), "shadow": (120, 53, 15), "knurl": (90, 40, 10), "hairline": (254, 240, 138)},
    "silver": {"highlight": (248, 250, 252), "core": (148, 163, 184), "shadow": (71, 85, 105), "knurl": (51, 65, 85), "hairline": (255, 255, 255)},
    "ruby": {"highlight": (252, 165, 165), "core": (220, 38, 38), "shadow": (127, 29, 29), "knurl": (90, 20, 20), "hairline": (254, 202, 202)},
}

LOUPE_RETICLE_PALETTES = {
    "cyan": (56, 189, 248),
    "amber": (251, 191, 36),
    "emerald": (52, 211, 153),
    "white": (241, 245, 249),
    "red": (248, 113, 113),
}


def resolve_rgb_float(
    color: Union[str, Tuple[int, int, int]],
    palette: Dict[str, Tuple[int, int, int]],
    kind: str = "color preset",
) -> Tuple[float, float, float]:
    """Resolves a named preset string or RGB tuple to normalized `(r, g, b)` floats."""
    if isinstance(color, str):
        c_rgb = resolve_named_preset(color, palette, kind)
    else:
        c_rgb = (int(color[0]), int(color[1]), int(color[2]))
    return _extract_rgb_float(c_rgb)


__all__ = [
    "HIGHLIGHTER_PALETTES",
    "LOUPE_BEZEL_PALETTES",
    "LOUPE_RETICLE_PALETTES",
    "PUSHPIN_PALETTES",
    "STAMP_PRESETS",
    "STRING_PALETTES",
    "TAPE_PALETTES",
    "resolve_rgb_float",
]
