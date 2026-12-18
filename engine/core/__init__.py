"""
Engine Core: Skia-based high-performance rendering foundation.
100% vector-first architecture with subpixel antialiasing and modern vector graphics.
"""

from .rect import Rect, ScreenPoint, compute_viewport_fit, canvas_ui_scale
from .surface import Surface, _parse_color, make_smooth_radial_glow_shader
from .font import SkiaFont, get_font, get_typeface, draw_text_on_path
from .design_intelligence import (
    Palette603010,
    CURATED_PALETTES,
    get_palette,
    relative_luminance,
    calculate_contrast_ratio,
    verify_wcag_aaa,
    auto_morph_slide,
    compute_optimal_font_size,
    synthesize_deck_from_prompt,
    synthesize_doc_from_prompt,
    synthesize_graphic_from_prompt,
)
from . import window

__all__ = [
    "Rect",
    "ScreenPoint",
    "compute_viewport_fit",
    "canvas_ui_scale",
    "Surface",
    "_parse_color",
    "make_smooth_radial_glow_shader",
    "SkiaFont",
    "get_font",
    "get_typeface",
    "draw_text_on_path",
    "Palette603010",
    "CURATED_PALETTES",
    "get_palette",
    "relative_luminance",
    "calculate_contrast_ratio",
    "verify_wcag_aaa",
    "auto_morph_slide",
    "compute_optimal_font_size",
    "synthesize_deck_from_prompt",
    "synthesize_doc_from_prompt",
    "synthesize_graphic_from_prompt",
    "window",
]
