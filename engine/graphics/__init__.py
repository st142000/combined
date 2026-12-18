"""
Google Skia Graphics Engine — Standalone Static Visual & Marketing Asset Studio.
Dedicated studio builder for YouTube thumbnails, channel banners, social media cards,
device mockups, infographics, and 4K wallpapers.
"""

from .presets import GRAPHIC_PRESETS
from .canvas import GraphicCanvas
from .mockups import (
    draw_macos_window,
    draw_browser_window,
    draw_phone_mockup,
    draw_laptop_mockup,
)
from .elements import (
    draw_curved_arrow,
    draw_emphasis_ring,
    draw_versus_badge,
    draw_stat_card,
)
from .batch import (
    generate_thumbnail_variants,
    generate_multiplatform_suite,
)
from .factory import create_marketing_graphic

__all__ = [
    "GRAPHIC_PRESETS",
    "GraphicCanvas",
    "draw_macos_window",
    "draw_browser_window",
    "draw_phone_mockup",
    "draw_laptop_mockup",
    "draw_curved_arrow",
    "draw_emphasis_ring",
    "draw_versus_badge",
    "draw_stat_card",
    "generate_thumbnail_variants",
    "generate_multiplatform_suite",
    "create_marketing_graphic",
]
