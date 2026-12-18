"""
Unified GameScene Export Engine.

Exposes the ExportRegistry and registered GameScene strategies (Video, Still Image, Animated GIF, Interactive Web Player).
For native document, presentation, graphic, and pure vector Lottie builds, use PDFDocument, SlideDeck, GraphicCanvas, and LottieProject directly.
"""

import os
from typing import Any, Optional, Union
from .base import ExportRegistry, ExportResult, BaseSceneExporter
from .gif import GIFSceneExporter
from .still import StillSceneExporter
from .video import VideoSceneExporter
from .web import WebPlayerSceneExporter

# Register all built-in GameScene exporters
ExportRegistry.register(GIFSceneExporter)
ExportRegistry.register(StillSceneExporter)
ExportRegistry.register(VideoSceneExporter)
ExportRegistry.register(WebPlayerSceneExporter)


def export_scene(
    scene: Any,
    output_path: Union[str, os.PathLike],
    format: Optional[str] = None,
    **kwargs,
) -> ExportResult:
    """Convenience functional dispatcher for GameScene export."""
    return ExportRegistry.export(scene, output_path, format=format, **kwargs)


__all__ = [
    "ExportRegistry",
    "ExportResult",
    "BaseSceneExporter",
    "GIFSceneExporter",
    "StillSceneExporter",
    "VideoSceneExporter",
    "WebPlayerSceneExporter",
    "export_scene",
]

