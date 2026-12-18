"""
Google Skia Graphics Engine — Standard Visual & Social Media Presets.
Curated aspect ratios and pixel resolutions for digital creator and marketing assets.
"""

from typing import Dict, Tuple

__all__ = ["GRAPHIC_PRESETS"]

GRAPHIC_PRESETS: Dict[str, Tuple[int, int]] = {
    # Video & Thumbnails
    "youtube_thumbnail": (1280, 720),
    "youtube_banner": (2560, 1440),
    "shorts_thumbnail": (1080, 1920),

    # Social Media Platforms
    "instagram_square": (1080, 1080),
    "instagram_portrait": (1080, 1350),
    "instagram_story": (1080, 1920),
    "twitter_header": (1500, 500),
    "twitter_post": (1200, 675),
    "linkedin_banner": (1584, 396),
    "linkedin_post": (1200, 627),
    "opengraph": (1200, 630),

    # Displays & Wallpapers
    "fhd": (1920, 1080),
    "qhd": (2560, 1440),
    "wallpaper_4k": (3840, 2160),
}

