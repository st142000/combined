"""
Still Image Scene Exporter Strategy.
Renders a single GameScene frame to a high-resolution raster still image (PNG/JPG).
"""

import os
from typing import Any, Union
from engine.export.base import BaseSceneExporter, ExportResult

__all__ = ["StillSceneExporter"]


class StillSceneExporter(BaseSceneExporter):
    """Exports a single GameScene frame to a still image (PNG/JPG/WebP)."""
    format_name = "still"
    supported_extensions = (".png", ".jpg", ".jpeg", ".webp")
    description = "High-resolution subpixel still frame photo (PNG/JPG)"

    def export(self, scene: Any, output_path: Union[str, os.PathLike], frame_idx: int = 0) -> ExportResult:
        """Render a single target frame from the scene to an image file."""
        out_path = os.fspath(output_path)
        frame_idx = int(frame_idx)
        self._prepare_scene(scene)

        fps_val = float(max(1, int(getattr(scene, "fps", 30) or 30)))
        export_alpha = bool(getattr(scene, "export_alpha", False))
        clear_col = (0, 0, 0, 0) if export_alpha else getattr(scene, "bg_color", (12, 18, 30))
        scene.screen.clear(clear_col)

        if hasattr(scene, "_clear_emissive_surface"):
            scene._clear_emissive_surface()
        em_screen = getattr(scene, "emissive_screen", None)
        if em_screen is not None and hasattr(em_screen, "clear"):
            em_screen.clear((0, 0, 0, 0))

        # Sync frame clock & camera time prior to rendering target frame
        t_sec = float(frame_idx) / fps_val
        scene.frame = frame_idx
        if hasattr(scene, "f"):
            scene.f = frame_idx
        for cam_attr in ("camera", "tabletop_camera"):
            cam_obj = getattr(scene, cam_attr, None)
            if cam_obj is not None and hasattr(cam_obj, "time_sec"):
                cam_obj.time_sec = t_sec

        scene.render_frame(frame_idx)

        # Apply ModernGL post-processing shaders if active (offloads SSAA downsample to GPU when active)
        pp = getattr(scene, "post_processor", None)
        if getattr(scene, "enable_post_processing", False) and pp is not None:
            src_surf = (
                scene.screen
                if getattr(pp, "is_active", False)
                else (scene.get_output_surface() if hasattr(scene, "get_output_surface") else scene.screen)
            )
            src_w, src_h = src_surf.get_size() if hasattr(src_surf, "get_size") else (getattr(src_surf, "width", 1920), getattr(src_surf, "height", 1080))
            w = int(getattr(scene, "width", src_w))
            h = int(getattr(scene, "height", src_h))
            em_surf = (scene.get_emissive_surface() if hasattr(scene, "get_emissive_surface") else None) or getattr(scene, "emissive_screen", None)
            final_surf = pp.process_surface(
                src_surf,
                time_sec=t_sec,
                output_size=(w, h),
                preserve_alpha=bool(export_alpha or getattr(src_surf, "transparent", False)),
                emissive_surface=em_surf,
            )
        else:
            final_surf = scene.get_output_surface() if hasattr(scene, "get_output_surface") else scene.screen

        final_surf.save(out_path)
        size_kb = self._get_file_size_kb(out_path)
        if hasattr(final_surf, "get_size"):
            w, h = final_surf.get_size()
        else:
            w = int(getattr(final_surf, "width", getattr(scene, "width", 1920)))
            h = int(getattr(final_surf, "height", getattr(scene, "height", 1080)))
        fmt = os.path.splitext(out_path)[1].lstrip(".").lower() or "png"
        print(f"[+] Still photo exported: {out_path} ({w}x{h}, {size_kb:.1f} KB)\n")

        return ExportResult(
            path=out_path,
            format=fmt,
            file_size_kb=size_kb,
            duration_sec=0.0,
            frame_count=1,
            resolution=(int(w), int(h)),
            metadata={"target_frame": frame_idx, "fps": int(fps_val)},
        )
