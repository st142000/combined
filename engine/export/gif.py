"""
GIF Scene Exporter Strategy.
Renders a GameScene instance into an optimized, adaptive-palette Animated GIF.
"""

import os
from typing import Any, Union
from engine.export.base import BaseSceneExporter, ExportResult
from engine.media.gif import export_scene_to_gif
from engine.utils.opts import expose_opts_signature, extract_opts

__all__ = ["GIFSceneExporter"]

_GIF_EXPORT_DEFAULTS = {
    "fps": None,
    "max_frames": None,
    "loop": 0,
    "scale": None,
    "optimize": True,
    "max_colors": 256,
    "use_ffmpeg": None,
    "dither": "sierra2_4a",
    "stats_mode": "diff",
}


class GIFSceneExporter(BaseSceneExporter):
    """Exports GameScene frames to an optimized Animated GIF."""
    format_name = "gif"
    supported_extensions = (".gif",)
    description = "Optimized Animated GIF with adaptive median-cut palette quantization"

    def export(self, scene: Any, output_path: Union[str, os.PathLike], **kwargs) -> ExportResult:
        """Render the scene timeline into an adaptive-palette animated GIF."""
        out_path = os.fspath(output_path)
        self._prepare_scene(scene)
        cfg = extract_opts(kwargs, _GIF_EXPORT_DEFAULTS, "GIFSceneExporter.export")
        raw_fps = cfg["fps"] if cfg["fps"] is not None else getattr(scene, "fps", 20)
        fps = max(1, int(raw_fps or 20))

        max_frames, loop, scale = cfg["max_frames"], int(cfg["loop"]), cfg["scale"]
        if scale is not None:
            scale = float(scale)
            if scale <= 0.0:
                raise ValueError(f"GIF export scale must be > 0, got {scale}")

        max_colors = int(cfg["max_colors"])
        export_scene_to_gif(
            scene_instance_or_class=scene,
            output_path=out_path,
            fps=fps,
            max_frames=max_frames,
            loop=loop,
            scale=scale,
            optimize=bool(cfg["optimize"]),
            max_colors=max_colors,
            use_ffmpeg=cfg["use_ffmpeg"],
            dither=str(cfg["dither"]),
            stats_mode=str(cfg["stats_mode"]),
        )

        scene_len = getattr(scene, "scene_length", None)
        has_len = isinstance(scene_len, (int, float)) and scene_len > 0
        if max_frames is not None:
            req = max(1, int(max_frames))
            total_frames = min(req, int(scene_len)) if has_len else req
        else:
            total_frames = min(int(scene_len), 60) if has_len else 60

        size_kb = self._get_file_size_kb(out_path)
        eff_scale = scale if scale is not None else 1.0
        w = max(1, int(round(getattr(scene, "width", 1920) * eff_scale)))
        h = max(1, int(round(getattr(scene, "height", 1080) * eff_scale)))

        return ExportResult(
            path=out_path,
            format="gif",
            file_size_kb=size_kb,
            duration_sec=total_frames / float(fps),
            frame_count=total_frames,
            resolution=(w, h),
            metadata={"fps": fps, "loop": loop, "colors": max_colors, "scale": scale},
        )

    expose_opts_signature(export, _GIF_EXPORT_DEFAULTS)

