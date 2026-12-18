"""
Color palettes, gradient interpolation, and rendering utilities for the graphs package.
"""

import math
from typing import Any, List, Optional, Tuple

from engine.core import SkiaFont, get_font
from engine.constants import FONT_BODY, FONT_TITLE, FONT_CODE, FONT_CODE_BOLD
from engine.nodes._reveal import _RevealMixin
from engine.utils.math import lerp_color


# ════════════════════════════════════════════════════════════════════
# GRADIENT UTILITIES
# ════════════════════════════════════════════════════════════════════

def gradient_color(t: float, c1: Tuple, c2: Tuple) -> Tuple[int, int, int]:
    """Linearly interpolates two RGB tuples via shared `lerp_color`."""
    return lerp_color(c1, c2, t)


def gradient_multicolor(t: float, colors: List[Tuple]) -> Tuple[int, int, int]:
    """Gradient multicolor."""
    if len(colors) == 1:
        return colors[0]
    t = max(0.0, min(1.0, t))
    segments = len(colors) - 1
    scaled = t * segments
    idx = min(int(scaled), segments - 1)
    local_t = scaled - idx
    return gradient_color(local_t, colors[idx], colors[idx + 1])


class GradientPalette:
    """Curated High-End Professional Palettes."""
    NEON       = [(255, 0, 128), (0, 255, 200), (0, 128, 255)]
    SUNSET     = [(255, 80,  20), (255, 200, 0), (255, 80, 150)]
    OCEAN      = [(0, 160, 220), (0, 240, 200), (100, 255, 255)] 
    PLASMA     = [(126, 3, 168), (204, 71, 120), (253, 185, 39)] 
    FINANCE    = [(0, 150, 255), (0, 200, 200), (0, 255, 120)]   
    CYBER      = [(255, 0, 128), (180, 0, 255), (0, 255, 200)]   
    WARNING    = [(255, 50, 50), (255, 150, 0), (255, 220, 0)]   
    MONO_BLUE  = [(50, 130, 255), (100, 180, 255), (150, 200, 255)]
    VIRIDIS    = [(68, 1, 84), (49, 104, 142), (53, 183, 121), (253, 231, 37)]
    COOLWARM   = [(59, 76, 192), (180, 195, 240), (242, 242, 242), (244, 154, 123), (180, 4, 38)]
    INFERNO    = [(0, 0, 4), (87, 16, 110), (187, 55, 84), (249, 142, 9), (252, 255, 164)]
    ELECTRIC   = [(10, 10, 40), (70, 0, 180), (0, 180, 255), (100, 255, 220)]

    @classmethod
    def get(cls, name: str, default: Optional[List[Tuple]] = None) -> List[Tuple]:
        """Returns named palette color stops or falls back to default."""
        if default is None:
            default = cls.NEON
        return getattr(cls, name.upper(), default)

    @classmethod
    def sample(cls, name: str, t: float) -> Tuple[int, int, int]:
        """Samples interpolated RGB color from named palette at ``t`` in [0, 1]."""
        return gradient_multicolor(t, cls.get(name))


# ════════════════════════════════════════════════════════════════════
# MODERN TYPOGRAPHY SYSTEM (MATHEMATICAL CLARITY COMPLIANCE)
# ════════════════════════════════════════════════════════════════════

REF_GRAPH_W = 600.0
REF_GRAPH_H = 380.0
REF_GRAPH_DIAG = math.hypot(REF_GRAPH_W, REF_GRAPH_H)  # ~710.2


def compute_graph_scale(width: float, height: float) -> float:
    """
    Calculates a balanced typographic and layout scale multiplier based on graph logical dimensions.
    Uses a responsive square-root power curve (0.50 exponent) so text and label offsets scale
    naturally with expanding graph bounds, providing bold presence on hero plots while
    preserving compact legibility on multi-panel cards.
    """
    diag = math.hypot(max(100.0, float(width)), max(80.0, float(height)))
    ratio = diag / REF_GRAPH_DIAG
    scale = ratio ** 0.50
    return max(0.85, min(1.65, scale))


def get_graph_font(base_size: float, sc: float = 1.0, width: float = 600.0, height: float = 380.0,
                   name: str = FONT_BODY, min_size: int = 14) -> SkiaFont:
    """
    Returns a cached SkiaFont scaled both by resolution scale (sc) and graph dimensions (graph_scale).
    Guarantees a legible floor of at least min_size * sc for broadcast video standards.
    """
    g_scale = compute_graph_scale(width, height)
    eff_min = max(1, int(round(min_size * sc)))
    effective_size = max(eff_min, int(round(base_size * g_scale * sc)))
    return get_font(name, effective_size)


def _load_font(size: int, name: str = FONT_BODY) -> SkiaFont:
    """Internal helper to load font."""
    return get_font(name, max(4, int(round(size))))


def normalize_unit_alpha(alpha: Any, default: float = 1.0) -> float:
    """Normalizes 0..1 or 0..255 alpha inputs into a clamped [0.0, 1.0] float."""
    if alpha is None:
        return max(0.0, min(1.0, float(default)))
    try:
        val = float(alpha)
    except (TypeError, ValueError):
        return max(0.0, min(1.0, float(default)))
    if not math.isfinite(val):
        return max(0.0, min(1.0, float(default)))
    if val > 1.0:
        val /= 255.0
    return max(0.0, min(1.0, val))


class _GraphProgressMixin(_RevealMixin):
    """Graph specialization of ``_RevealMixin`` preserving package export compatibility."""


__all__ = [
    "FONT_BODY",
    "FONT_TITLE",
    "FONT_CODE",
    "FONT_CODE_BOLD",
    "GradientPalette",
    "_GraphProgressMixin",
    "_load_font",
    "compute_graph_scale",
    "get_graph_font",
    "gradient_color",
    "gradient_multicolor",
    "normalize_unit_alpha",
]
