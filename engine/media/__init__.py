"""
Engine Media & Video I/O Subsystem
Provides hardware-accelerated video decoding, frame extraction, Animated SVGs, GIFs, and Web Bundles.
"""

from .io import (
    VideoReader,
    MediaTools,
)
from .animated_svg import (
    AnimatedSVG,
)
from .gif import (
    GIFExporter,
    create_gif_from_images,
    export_scene_to_gif,
)
from .web_player import (
    WebPlayerExporter,
    export_scene_to_web_bundle,
    export_video_to_review_html,
)
from .video_clip import (
    ColorGrade,
    VideoClip,
)
from .portrait_matte import (
    PortraitMatte,
    match_color_temperature,
)

__all__ = [
    "VideoReader",
    "MediaTools",
    "AnimatedSVG",
    "GIFExporter",
    "create_gif_from_images",
    "export_scene_to_gif",
    "WebPlayerExporter",
    "export_scene_to_web_bundle",
    "export_video_to_review_html",
    "ColorGrade",
    "VideoClip",
    "PortraitMatte",
    "match_color_temperature",
]
