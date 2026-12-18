"""
Interactive Browser Player Bundle Exporter Strategy.
Renders a GameScene instance into a standalone HTML5 / WebAssembly interactive player bundle.
"""

import os
from typing import Any, Union
from engine.export.base import BaseSceneExporter, ExportResult
from engine.media.web_player import export_scene_to_web_bundle
from engine.utils.opts import expose_opts_signature, extract_opts

__all__ = ["WebPlayerSceneExporter"]

_WEB_EXPORT_DEFAULTS = {
    "fps": None,
    "max_frames": None,
    "scale": None,
    "single_file": True,
    "title": None,
    "theme": "onedark",
    "quality": 85,
    "brand_name": "GridNum Engine",
}


class WebPlayerSceneExporter(BaseSceneExporter):
    """Exports GameScene frames to an Interactive Browser Player Bundle."""
    format_name = "web"
    aliases = ("html", "wasm")
    supported_extensions = (".html", ".htm", ".web")
    description = "Interactive Browser Player Bundle (HTML5 / WebAssembly Export)"

    def export(self, scene: Any, output_path: Union[str, os.PathLike], **kwargs) -> ExportResult:
        """Render the scene into a standalone HTML5 player bundle."""
        out_path = os.fspath(output_path)
        self._prepare_scene(scene)
        cfg = extract_opts(kwargs, _WEB_EXPORT_DEFAULTS, "WebPlayerSceneExporter.export")
        raw_fps = cfg["fps"] if cfg["fps"] is not None else getattr(scene, "fps", 30)
        fps = max(1, int(raw_fps or 30))
        single_file = True if out_path.lower().endswith((".html", ".htm")) else bool(cfg["single_file"])
        default_title = scene.__name__ if isinstance(scene, type) else scene.__class__.__name__
        title = cfg["title"] or getattr(scene, "title", None) or default_title

        max_frames, scale = cfg["max_frames"], cfg["scale"]
        if scale is not None:
            scale = float(scale)
            if scale <= 0.0:
                raise ValueError(f"Web export scale must be > 0, got {scale}")

        theme, quality, brand_name = cfg["theme"], int(cfg["quality"]), cfg["brand_name"]
        export_scene_to_web_bundle(
            scene_instance_or_class=scene,
            output_path=out_path,
            fps=fps,
            max_frames=max_frames,
            scale=scale,
            single_file=single_file,
            title=title,
            theme=theme,
            quality=quality,
            brand_name=brand_name,
        )

        scene_len = getattr(scene, "scene_length", None)
        has_len = isinstance(scene_len, (int, float)) and scene_len > 0
        if max_frames is not None:
            req = max(1, int(max_frames))
            total_frames = min(req, int(scene_len)) if has_len else req
        else:
            total_frames = min(int(scene_len), 180) if has_len else 90

        size_kb = self._get_file_size_kb(out_path)
        eff_scale = scale if scale is not None else 1.0
        w = max(1, int(round(getattr(scene, "width", 1920) * eff_scale)))
        h = max(1, int(round(getattr(scene, "height", 1080) * eff_scale)))

        return ExportResult(
            path=out_path,
            format="web",
            file_size_kb=size_kb,
            duration_sec=total_frames / float(fps),
            frame_count=total_frames,
            resolution=(w, h),
            metadata={
                "fps": fps,
                "single_file": single_file,
                "theme": theme,
                "quality": quality,
                "brand_name": brand_name,
            },
        )

    expose_opts_signature(export, _WEB_EXPORT_DEFAULTS)

