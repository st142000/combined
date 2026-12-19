"""
Color palettes for puppet character skin tones and hair colors.
"""

import colorsys
from typing import Dict, Tuple

SKIN_TONES = {
    "pale":       (255, 236, 220),
    "light":      (255, 224, 189),
    "medium":     (234, 192, 150),
    "tan":        (210, 165, 120),
    "olive":      (206, 168, 134),
    "brown":      (165, 120, 80),
    "dark":       (120, 80, 50),
    "deep":       (80, 50, 30),
}

# Studio 3-role skin ramps:
# - face: Skin_Base (lit complexion shared by face, ears, bare arms, and foreground hands)
# - neck: Skin_Shadow (warm under-chin ambient occlusion tone ~12% deeper with subsurface hue shift)
# - limb: unified with Skin_Base (`face`) so hands touching chin/face match complexion seamlessly
# - line: Skin_Line (warm-tinted contour shade for clean skin-over-skin separation)
SKIN_TRIADS: Dict[str, Dict[str, Tuple[int, int, int]]] = {
    "pale":   {"face": (255, 236, 220), "neck": (230, 199, 178), "limb": (255, 236, 220), "line": (205, 168, 146)},
    "light":  {"face": (255, 224, 189), "neck": (228, 190, 154), "limb": (255, 224, 189), "line": (202, 159, 122)},
    "medium": {"face": (234, 192, 150), "neck": (205, 160, 120), "limb": (234, 192, 150), "line": (179, 133, 95)},
    "tan":    {"face": (210, 165, 120), "neck": (182, 136, 94),  "limb": (210, 165, 120), "line": (156, 111, 73)},
    "olive":  {"face": (206, 168, 134), "neck": (180, 141, 112), "limb": (206, 168, 134), "line": (157, 119, 94)},
    "brown":  {"face": (165, 120, 80),  "neck": (139, 96,  61),  "limb": (165, 120, 80),  "line": (116, 77,  46)},
    "dark":   {"face": (120, 80,  50),  "neck": (99,  62,  36),  "limb": (120, 80,  50),  "line": (80,  47,  25)},
    "deep":   {"face": (80,  50,  30),  "neck": (64,  38,  21),  "limb": (80,  50,  30),  "line": (50,  28,  14)},
}


def _hsv_to_clamped_rgb(
    hue: float, sat: float, val: float, hue_shift: float, sat_mul: float, val_mul: float
) -> Tuple[int, int, int]:
    """Shifts an HSV color and converts back to clamped 0-255 RGB integers."""
    nh = (hue + hue_shift) % 1.0
    ns = max(0.0, min(1.0, sat * sat_mul))
    nv = max(0.0, min(1.0, val * val_mul))
    nr, ng, nb = colorsys.hsv_to_rgb(nh, ns, nv)
    return (
        max(0, min(255, int(round(nr * 255)))),
        max(0, min(255, int(round(ng * 255)))),
        max(0, min(255, int(round(nb * 255)))),
    )


def apply_skin_undertone(
    face_rgb: Tuple[int, int, int],
    undertone_shift: float = 0.0,
) -> Tuple[int, int, int]:
    """Applies a subtle warm/cool HSV hue shift to a skin RGB color (identity when shift == 0.0)."""
    r, g, b = int(face_rgb[0]), int(face_rgb[1]), int(face_rgb[2])
    base = (max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b)))
    sh = max(-0.15, min(0.15, float(undertone_shift)))
    if abs(sh) <= 1e-6:
        return base
    h, s, v = colorsys.rgb_to_hsv(base[0] / 255.0, base[1] / 255.0, base[2] / 255.0)
    # Positive shifts cooler/rosier slightly; negative shifts warmer/golden subtly
    return _hsv_to_clamped_rgb(h, s, v, sh * 0.18, 1.0 + abs(sh) * 0.15, 1.0)


def derive_skin_triad(face_rgb: Tuple[int, int, int]) -> Dict[str, Tuple[int, int, int]]:
    """Derives studio (face/limb, neck shadow, warm contour line) colors for arbitrary RGB skin tones."""
    r, g, b = int(face_rgb[0]), int(face_rgb[1]), int(face_rgb[2])
    h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    base = (max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b)))
    return {
        "face": base,
        "neck": _hsv_to_clamped_rgb(h, s, v, -0.008, 1.08, 0.875),
        "limb": base,
        "line": _hsv_to_clamped_rgb(h, s, v, -0.012, 1.15, 0.760),
    }

HAIR_COLORS = {
    # ── Existing ──────────────────────────────────────────────────────
    "black":            (45,  35,  25),
    "dark_brown":       (60,  40,  25),
    "brown":            (110, 70,  40),
    "auburn":           (150, 60,  30),
    "red":              (180, 50,  30),
    "blonde":           (220, 190, 120),
    "platinum":         (230, 225, 210),
    "gray":             (160, 160, 165),
    "white":            (230, 230, 235),
    "blue":             (60,  100, 220),
    "pink":             (230, 100, 150),
    "green":            (60,  180, 80),
    "purple":           (130, 60,  180),

    # ── Added: blacks ─────────────────────────────────────────────────
    "jet_black":        (20,  15,  10),
    "soft_black":       (38,  28,  20),

    # ── Added: dark browns ────────────────────────────────────────────
    "espresso":         (45,  30,  18),
    "chocolate":        (75,  50,  28),

    # ── Added: medium browns ──────────────────────────────────────────
    "warm_brown":       (95,  62,  32),
    "chestnut":         (90,  55,  30),

    # ── Added: light browns ───────────────────────────────────────────
    "light_brown":      (130, 90,  55),
    "ash_brown":        (115, 95,  78),
    "tan_brown":        (145, 108, 72),

    # ── Added: grays ──────────────────────────────────────────────────
    "dark_gray":        (90,  88,  88),
    "silver":           (185, 182, 180),
    "light_gray":       (210, 208, 205),
}

__all__ = ["HAIR_COLORS", "SKIN_TONES", "SKIN_TRIADS", "apply_skin_undertone", "derive_skin_triad"]
