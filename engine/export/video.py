"""
Master Video Scene Exporter Strategy.
Renders full GameScene timeline to an MP4 video or ProRes 4444 transparent MOV video.
"""

import os
from typing import Any, Union
from engine.export.base import BaseSceneExporter, ExportResult

__all__ = ["VideoSceneExporter"]


class VideoSceneExporter(BaseSceneExporter):
    """Exports full GameScene timeline to master MP4 or ProRes 4444 MOV video."""
    format_name = "video"
    supported_extensions = (".mp4", ".mov", ".mkv", ".webm")
    description = "Master production video render via hardware/CPU FFmpeg pipeline"

    def export(self, scene: Any, output_path: Union[str, os.PathLike], **kwargs) -> ExportResult:
        """Render the full scene timeline to a video deliverable."""
        out_path = os.fspath(output_path)
        self._prepare_scene(scene)

        if not isinstance(scene, type) and hasattr(scene, "render"):
            scene.render(out_path, **kwargs)
        elif hasattr(scene, "render_video"):
            scene.render_video(out_path, **kwargs)
        elif hasattr(scene.__class__, "render_video"):
            scene.__class__.render_video(out_path, **kwargs)
        else:
            raise AttributeError("Scene object must define .render() or .render_video()")

        size_kb = self._get_file_size_kb(out_path)
        raw_fps = kwargs.get("fps") if kwargs.get("fps") is not None else getattr(scene, "fps", 30)
        fps = max(1, int(raw_fps or 30))
        total_frames = max(1, int(getattr(scene, "scene_length", 360) or 360))
        w = int(getattr(scene, "width", 1920))
        h = int(getattr(scene, "height", 1080))

        return ExportResult(
            path=out_path,
            format="video",
            file_size_kb=size_kb,
            duration_sec=total_frames / float(fps),
            frame_count=total_frames,
            resolution=(w, h),
            metadata={"fps": fps},
        )

