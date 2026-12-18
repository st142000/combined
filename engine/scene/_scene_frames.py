"""Frame clock synchronization, subframe motion blur, and surface output for GameScene."""

import math
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np
import skia

from engine.core import Surface
from engine.geometry.three_d.gl_renderer import gl3d_tone_map_override

__all__ = ["EndOfRender", "RestartPreview", "_SceneFramesMixin", "summarize_frame_timings"]


def summarize_frame_timings(
    timings: List[Tuple[Union[int, float], float]],
    slow_threshold_ms: float = 100.0,
) -> Dict[str, Any]:
    """Computes latency percentiles, top slow frames, and quadratic-growth warnings."""
    if not timings:
        return {
            "count": 0, "total_ms": 0.0, "mean_ms": 0.0, "p50_ms": 0.0,
            "p95_ms": 0.0, "max_ms": 0.0, "slow_count": 0,
            "top_slowest": [], "growth_ratio": 1.0, "quadratic_warning": False,
        }
    vals = sorted(float(ms) for _, ms in timings)
    n = len(vals)
    p50 = vals[min(n - 1, int(0.50 * (n - 1)))]
    p95 = vals[min(n - 1, int(0.95 * (n - 1)))]
    total_ms = sum(vals)
    mean_ms = total_ms / float(n)
    top_slow = sorted(((f, round(float(ms), 2)) for f, ms in timings), key=lambda x: x[1], reverse=True)[:5]
    slow_count = sum(1 for v in vals if v > float(slow_threshold_ms))

    growth_ratio = 1.0
    quad_warn = False
    if n >= 8:
        q = max(2, n // 4)
        early_avg = sum(float(ms) for _, ms in timings[:q]) / float(q)
        late_avg = sum(float(ms) for _, ms in timings[-q:]) / float(q)
        growth_ratio = late_avg / max(0.5, early_avg)
        quad_warn = (growth_ratio >= 1.8) and ((late_avg - early_avg) >= 12.0)

    return {
        "count": n,
        "total_ms": round(total_ms, 2),
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "max_ms": round(vals[-1], 2),
        "slow_count": slow_count,
        "top_slowest": top_slow,
        "growth_ratio": round(growth_ratio, 2),
        "quadratic_warning": quad_warn,
    }


class EndOfRender(Exception):
    """Sentinel raised when frame generation reaches the configured end_frame bound."""


class RestartPreview(Exception):
    """Sentinel raised to trigger live hot-reload restart of the preview window."""


class _SceneFramesMixin:
    """Mixin supplying frame stepping, motion blur accumulation, and output writing."""

    def is_rendering_frame(self, frame_idx: int) -> bool:
        """Returns True if frame_idx lies inside configured [start_frame, end_frame)."""
        if self.end_frame is not None and frame_idx >= self.end_frame:
            raise EndOfRender()
        if self.start_frame is not None and frame_idx < self.start_frame:
            return False
        return True

    def frame_range(self, total_frames: Optional[int] = None):
        """Returns an iterator over frame indices assigned to this scene/worker chunk."""
        if total_frames is None:
            total_frames = getattr(self, "scene_length", None) or getattr(self, "total_frames", None)
            if total_frames is None or total_frames <= 0:
                mod = sys.modules.get(self.__class__.__module__)
                if mod:
                    total_frames = getattr(mod, "TOTAL_FRAMES", None) or getattr(mod, "TOTAL_SCENE_FRAMES", None)
        if total_frames is None:
            raise ValueError("frame_range requires total_frames or a defined TOTAL_FRAMES constant.")

        start = self.start_frame or 0
        end = min(total_frames, self.end_frame) if self.end_frame is not None else total_frames
        self.total_frames = start
        return range(start, end)

    @property
    def is_active_frame(self) -> bool:
        """Returns True if the current frame is within this worker's chunk bounds."""
        return self.is_rendering_frame(self.total_frames)

    def setup(self):
        """One-time scene initialization hook executed before frame rendering."""
        pass

    def update(self, frame: int):
        """Optional per-frame state update hook before draw()."""
        pass

    def draw(self, frame: int):
        """Primary stateless per-frame render method overridden by subclasses."""
        if hasattr(self, "update_frame"):
            self.update_frame(frame)
        else:
            raise NotImplementedError(f"{self.__class__.__name__} must implement 'draw(self, frame: int)'")

    def _sync_frame_clock(self, frame_idx: Union[int, float]) -> None:
        """Synchronizes self.f, self.t, self.dt, and self.progress for frame_idx."""
        self.f = frame_idx
        self.frame = frame_idx
        fps_val = float(getattr(self, "fps", 30) or 30)
        self.t = frame_idx / fps_val
        self.time = self.t
        self.dt = 1.0 / fps_val
        tot = getattr(self, "scene_length", None) or getattr(self, "end_frame", None) or getattr(self, "total_frames", None)
        self.progress = self.clamp(frame_idx / float(tot)) if (tot and tot > 0) else 0.0
        if getattr(self, "screen", None) is not None:
            self.screen._last_time_sec = self.t
        for cam_attr in ("camera", "tabletop_camera"):
            cam_obj = getattr(self, cam_attr, None)
            if cam_obj is not None and hasattr(cam_obj, "time_sec"):
                cam_obj.time_sec = self.t

    def _apply_frame_layout(self, frame_idx: Union[int, float]) -> None:
        """Applies static or keyframed SceneLayout overrides before rendering frame_idx."""
        if not getattr(self, "_layout_applied", False):
            if hasattr(self, "layout"):
                try:
                    self.layout.apply(frame_idx)
                except (KeyError, ValueError, TypeError, AttributeError, OSError) as e:
                    print(f"[!] Warning: Layout apply failed: {e}")
            self._layout_applied = True
        elif hasattr(self, "layout") and getattr(self.layout, "has_active_keyframes", False):
            try:
                self.layout.apply(frame_idx)
            except (KeyError, ValueError, TypeError, AttributeError):
                pass

    def _invoke_frame_draw(self, frame_idx: Union[int, float]) -> None:
        """Dispatches update_frame(f) or update(f) + draw(f) respecting logical_mode and 3D tone-map sync."""
        pp_aces = bool(
            getattr(self, "enable_post_processing", False)
            and getattr(self, "post_processor", None) is not None
            and getattr(self.post_processor.config, "enabled", False)
            and getattr(self.post_processor.config, "aces_tone_mapping", False)
        )
        with gl3d_tone_map_override(not pp_aces):
            if hasattr(self, "update_frame"):
                self.update_frame(frame_idx)
                return
            if hasattr(self, "update"):
                self.update(frame_idx)
            if getattr(self, "logical_mode", False):
                with self.logical_canvas():
                    self.draw(frame_idx)
            else:
                self.draw(frame_idx)

    def draw_hud(self, frame: Union[int, float]) -> None:
        """Optional crisp HUD/subtitle pass executed after TemporalMotionBlur accumulation."""
        del frame

    def _flush_pending_attributions(self) -> None:
        """Draws any queued per-frame asset attributions cleanly on top of the frame."""
        scr = getattr(self, "screen", None)
        if scr is None:
            return
        pending = list(getattr(scr, "_pending_attributions", ()) or ())
        if not pending:
            return
        scr._pending_attributions = []
        pending.sort(key=lambda item: item[0].lower())
        from engine.biology.human_anatomy.tools.attribution import draw_attribution_notice
        for text, alpha in pending:
            draw_attribution_notice(scr, text=text, alpha=alpha, deduplicate=True, immediate=True)

    def _invoke_hud_pass(self, frame_idx: Union[int, float]) -> None:
        """Executes ``draw_hud`` and any queued ``add_hud_overlay`` callbacks at dt=0."""
        overlays = list(getattr(self, "_hud_overlays", ()) or ())
        if hasattr(self, "_hud_overlays"):
            self._hud_overlays = []
        if getattr(self, "logical_mode", False):
            with self.logical_canvas():
                self.draw_hud(frame_idx)
                for fn in overlays:
                    fn()
        else:
            self.draw_hud(frame_idx)
            for fn in overlays:
                fn()
        self._flush_pending_attributions()

    def _render_single_frame(self, frame_idx: Union[int, float]) -> None:
        """Executes layout, state updates, and drawing for a single discrete/subframe timestamp."""
        scr = getattr(self, "screen", None)
        if scr is not None:
            scr._drawn_attributions = set()
            scr._pending_attributions = []
            scr._attribution_next_y = None
        if hasattr(self, "_clear_emissive_surface"):
            self._clear_emissive_surface()
        if hasattr(self, "_hud_overlays"):
            self._hud_overlays = []
        self._apply_frame_layout(frame_idx)
        self._sync_frame_clock(frame_idx)
        if getattr(self, "timeline", None) is not None and hasattr(self.timeline, "update_animations"):
            self.timeline.update_animations(frame_idx)

        if getattr(self, "_benchmark", False):
            t0 = time.perf_counter()
            self._invoke_frame_draw(frame_idx)
            elapsed = (time.perf_counter() - t0) * 1000.0
            self._frame_timings.append((frame_idx, elapsed))
            if elapsed > 100.0 and len(self._frame_timings) % 30 == 0:
                print(f"  [Perf Alert] Frame {frame_idx:4.1f} took {elapsed:.1f}ms (>100ms budget).")
        else:
            self._invoke_frame_draw(frame_idx)

        if not getattr(self, "_in_subframe", False):
            self._invoke_hud_pass(frame_idx)

    def summarize_benchmark(self, slow_threshold_ms: float = 100.0) -> Dict[str, Any]:
        """Returns summary metrics for recorded ``self._frame_timings``."""
        return summarize_frame_timings(list(getattr(self, "_frame_timings", []) or []), slow_threshold_ms=slow_threshold_ms)

    def print_benchmark_report(self, slow_threshold_ms: float = 100.0) -> Dict[str, Any]:
        """Prints formatted frame timing summary and bottleneck warnings."""
        rep = self.summarize_benchmark(slow_threshold_ms=slow_threshold_ms)
        if rep["count"] <= 0:
            return rep
        top_str = ", ".join(f"f{int(round(f))}={ms:.1f}ms" for f, ms in rep["top_slowest"])
        print(
            f"[Benchmark] Frames={rep['count']} | mean={rep['mean_ms']:.1f}ms "
            f"| p50={rep['p50_ms']:.1f}ms | p95={rep['p95_ms']:.1f}ms | max={rep['max_ms']:.1f}ms "
            f"| >{slow_threshold_ms:.0f}ms={rep['slow_count']}"
        )
        if top_str:
            print(f"[Benchmark] Slowest frames : {top_str}")
        if rep["quadratic_warning"]:
            print(
                f"[Benchmark] WARNING: Frame latency grew {rep['growth_ratio']:.2f}x from start to end "
                "(check for uncached geometry rebuilds or per-frame accumulation)."
            )
        return rep

    def profile_sample_frames(
        self,
        max_samples: int = 24,
        start_frame: Optional[int] = None,
        end_frame: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Renders evenly spaced frames offscreen without encoding video to spot bottlenecks early."""
        if hasattr(self, "setup") and not getattr(self, "_setup_done", False):
            self.setup()
            self._setup_done = True
        if self.scene_length is None and getattr(self, "timeline", None) is not None and self.timeline.total_frames > 0:
            self.scene_length = self.timeline.total_frames

        s_f = max(0, int(start_frame if start_frame is not None else (getattr(self, "start_frame", None) or 0)))
        if end_frame is not None:
            e_f = max(s_f + 1, int(end_frame))
        elif hasattr(self, "_resolve_end_frame"):
            e_f = max(s_f + 1, int(self._resolve_end_frame()))
        else:
            e_f = max(s_f + 1, int(getattr(self, "scene_length", None) or getattr(self, "total_frames", 360) or 360))

        span = max(1, e_f - s_f)
        n_samp = max(1, min(span, int(max_samples)))
        if n_samp == 1:
            sample_indices = [s_f]
        else:
            sample_indices = sorted({s_f + int(round(i * (span - 1) / float(n_samp - 1))) for i in range(n_samp)})

        prev_bench = bool(getattr(self, "_benchmark", False))
        self._benchmark = True
        self._frame_timings = []
        try:
            for f_idx in sample_indices:
                self.screen.clear(self.bg_color)
                self._render_single_frame(f_idx)
        finally:
            self._benchmark = prev_bench
        rep = self.print_benchmark_report()
        rep["sampled_frames"] = sample_indices
        return rep

    def _render_motion_blur_frame(self, frame_idx: Union[int, float]) -> None:
        """Integrates stratified shutter subframes using TemporalMotionBlur."""
        mb = self._motion_blur
        offsets_and_weights = mb.get_subframe_offsets()
        if len(offsets_and_weights) <= 1:
            self._render_single_frame(frame_idx)
            return

        mb.begin_frame(self.pixel_w, self.pixel_h)
        self._in_subframe = True
        try:
            for dt_frame, weight in offsets_and_weights:
                self.screen.clear(self.bg_color)
                self._render_single_frame(frame_idx + dt_frame)
                mb.accumulate_subframe(self.screen, weight)
        finally:
            self._in_subframe = False

        mb.finalize_to_surface(self.screen)
        self._sync_frame_clock(frame_idx)
        self._invoke_hud_pass(frame_idx)

    def _apply_post_frame_cpu_effects(self, frame_idx: Union[int, float]) -> None:
        """Applies CPU DoF and optical film grain when not deferred to ModernGL."""
        if getattr(self, "_in_subframe", False):
            return
        pp_active = bool(
            self.enable_post_processing
            and self.post_processor
            and getattr(self.post_processor.config, "enabled", False)
        )
        if getattr(self, "_dof_enabled", False) and not (pp_active and getattr(self.post_processor.config, "dof", False)):
            self.screen.apply_depth_of_field(
                focus_y=self._dof_focus_y, focal_range=self._dof_focal_range,
                max_blur=self._dof_max_blur, angle_deg=self._dof_angle_deg,
                bokeh_boost=self._dof_bokeh_boost, aperture_blades=self._dof_aperture_blades,
            )
        if getattr(self, "_film_grain_enabled", False) and not pp_active:
            fps_val = float(getattr(self, "fps", 30) or 30)
            self.screen.apply_film_grain(
                intensity=self._film_grain_intensity,
                time_sec=float(frame_idx) / fps_val,
                preset=self._film_grain_preset,
                monochrome=self._film_grain_monochrome,
                sensitometry=self._film_grain_sensitometry,
            )

    def render_frame(self, frame_idx: Union[int, float]):
        """Standardized single-frame execution dispatcher with Temporal Motion Blur and CPU FX."""
        use_mb = (
            getattr(self, "motion_blur_enabled", False)
            and not getattr(self, "_in_subframe", False)
            and getattr(self, "_motion_blur", None) is not None
        )
        if use_mb:
            self._render_motion_blur_frame(frame_idx)
        else:
            self._render_single_frame(frame_idx)
        self._apply_post_frame_cpu_effects(frame_idx)

    def get_output_surface(self) -> Surface:
        """Returns final output surface downsampled via Mitchell cubic when supersample > 1."""
        if getattr(self, "supersample", 1.0) <= 1.001 or (
            getattr(self, "render_w", self.width) == self.width
            and getattr(self, "render_h", self.height) == self.height
        ):
            return self.screen

        out_surf = getattr(self, "_output_surface", None)
        if out_surf is None or out_surf.get_size() != (self.width, self.height):
            out_surf = Surface(self.width, self.height, transparent=getattr(self.screen, "transparent", False))
            out_surf.scene = self
            self._output_surface = out_surf

        img = self.screen.surface.makeImageSnapshot()
        dst_rect = skia.Rect.MakeWH(float(self.width), float(self.height))
        paint = skia.Paint()
        paint.setBlendMode(skia.BlendMode.kSrc)
        out_surf.canvas.drawImageRect(img, dst_rect, skia.SamplingOptions(skia.CubicResampler.Mitchell()), paint)
        return out_surf

    def _write_preview_frame(self, out_surf: Surface) -> None:
        """Applies preview post-processing and updates scene surface for GUI playback."""
        if self.enable_post_processing and self.post_processor:
            src_surf = self.screen if self.post_processor.is_active else out_surf
            em_surf = self.get_emissive_surface() if hasattr(self, "get_emissive_surface") else None
            proc_surf = self.post_processor.process_surface(
                src_surf, time_sec=self.total_frames / self.fps,
                output_size=(self.width, self.height),
                preserve_alpha=bool(getattr(self, "export_alpha", False)),
                emissive_surface=em_surf,
            )
            if self.supersample <= 1.001:
                self.screen = proc_surf
            else:
                self._output_surface = proc_surf
        elif out_surf is not self.screen:
            self._output_surface = out_surf

    def _write_sync_frame(self, out_surf: Surface) -> None:
        """Writes encoded BGRA frame synchronously to FFmpeg stdin or cv2.VideoWriter."""
        if self.enable_post_processing and self.post_processor:
            src_surf = self.screen if self.post_processor.is_active else out_surf
            em_surf = self.get_emissive_surface() if hasattr(self, "get_emissive_surface") else None
            raw_rgb = bytearray(self.width * self.height * 4)
            self.post_processor.process_to_bgra_into(
                src_surf, raw_rgb, time_sec=self.total_frames / self.fps,
                output_size=(self.width, self.height),
                preserve_alpha=bool(getattr(self, "export_alpha", False)),
                emissive_surface=em_surf,
            )
        else:
            raw_rgb = out_surf.to_bytes("BGRA")

        if self._ffmpeg_process:
            try:
                self._ffmpeg_process.stdin.write(raw_rgb)
            except (OSError, BrokenPipeError, subprocess.SubprocessError):
                pass
        elif self.video_writer:
            channels = 4 if len(raw_rgb) == (self.height * self.width * 4) else 3
            frame_arr = np.frombuffer(raw_rgb, dtype=np.uint8).reshape((self.height, self.width, channels))
            frame_bgr = cv2.cvtColor(frame_arr, cv2.COLOR_BGRA2BGR if channels == 4 else cv2.COLOR_BGR2RGB)
            self.video_writer.write(frame_bgr)

    def write_frame(self):
        """Writes current screen frame to video encoder or advances preview counter."""
        out_surf = self.get_output_surface()
        if self._preview_mode:
            if self.is_rendering_frame(self.total_frames):
                self._write_preview_frame(out_surf)
            self.total_frames += 1
            return

        if not self.is_rendering_frame(self.total_frames):
            self.total_frames += 1
            return

        if self._frame_queue is not None and getattr(self, "_free_buffer_pool", None) is not None:
            if self._writer_error is not None:
                raise self._writer_error
            buf = self._free_buffer_pool.get()
            if self.enable_post_processing and self.post_processor:
                src_surf = self.screen if self.post_processor.is_active else out_surf
                em_surf = self.get_emissive_surface() if hasattr(self, "get_emissive_surface") else None
                self.post_processor.process_to_bgra_into(
                    src_surf, buf, time_sec=self.total_frames / self.fps,
                    output_size=(self.width, self.height),
                    preserve_alpha=bool(getattr(self, "export_alpha", False)),
                    emissive_surface=em_surf,
                )
            else:
                out_surf.read_pixels(buf, color_type="BGRA")
            self._frame_queue.put((buf, self.video_writer is not None))
        else:
            self._write_sync_frame(out_surf)

        self.total_frames += 1
        if self.total_frames % (self.fps * 5) == 0:
            elapsed = self.total_frames / self.fps
            backend_lbl = "ModernGL" if (self.enable_post_processing and self.post_processor and self.post_processor.is_active) else "Direct"
            print(f"  [{elapsed:.1f}s] {self.total_frames} frames rendered ({backend_lbl})")
