"""
engine/media/video_clip.py
Phase 6 — Hardware-friendly PyAV VideoClip Primitive for Google Skia Compositing.

Uses PyAV (LGPL/BSD) for deterministic frame-accurate video decoding directly into
Skia `skia.Image` / `Surface` objects without Chromium overhead.

Features:
  - Process & thread-safe lazy container handles (deterministic across
    ``ParallelRenderManager`` multi-process chunks).
  - Trim window (`trim_start_s`, `trim_end_s`), speed factor / speed ramp,
    looping, opacity envelope, and fast color-grade adjustments.
  - Smart active-region bounding-box detection (`analyze_active_region`) for
    UI screen-recording framing.
"""

from __future__ import annotations

import math
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple, Union

import av
import cv2
import numpy as np
import skia

from engine.core.surface import Surface

__all__ = ["ColorGrade", "VideoClip"]


@dataclass
class ColorGrade:
    """Lightweight non-destructive color grading & temperature LUT specification."""

    brightness: float = 0.0           # additive in [-1.0, 1.0]
    contrast: float = 1.0             # multiplier around midpoint 0.5
    saturation: float = 1.0           # multiplier in HSV S-channel
    temperature: float = 0.0          # -1.0 cool blue <-> +1.0 warm amber
    tint_rgb: Optional[Tuple[int, int, int]] = None
    tint_strength: float = 0.0        # blend factor [0.0, 1.0]


def _apply_color_grade(rgba: np.ndarray, grade: Optional[ColorGrade]) -> np.ndarray:
    """Applies brightness, contrast, saturation, temperature, and tint onto RGBA uint8 array."""
    if grade is None:
        return rgba

    is_identity = (
        abs(grade.brightness) < 1e-4
        and abs(grade.contrast - 1.0) < 1e-4
        and abs(grade.saturation - 1.0) < 1e-4
        and abs(grade.temperature) < 1e-4
        and (grade.tint_rgb is None or grade.tint_strength <= 1e-4)
    )
    if is_identity:
        return rgba

    rgb = rgba[:, :, :3].astype(np.float32)

    if abs(grade.contrast - 1.0) >= 1e-4 or abs(grade.brightness) >= 1e-4:
        rgb = (rgb - 127.5) * float(grade.contrast) + 127.5 + float(grade.brightness) * 255.0

    if abs(grade.saturation - 1.0) >= 1e-4:
        luma = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2])[:, :, None]
        rgb = luma + (rgb - luma) * float(grade.saturation)

    if abs(grade.temperature) >= 1e-4:
        shift = float(grade.temperature) * 24.0
        rgb[:, :, 0] += shift        # warm adds red
        rgb[:, :, 2] -= shift        # warm reduces blue, cool boosts blue

    if grade.tint_rgb is not None and grade.tint_strength > 1e-4:
        s = max(0.0, min(1.0, float(grade.tint_strength)))
        tint = np.array(grade.tint_rgb, dtype=np.float32).reshape(1, 1, 3)
        rgb = rgb * (1.0 - s) + tint * s

    out = rgba.copy()
    out[:, :, :3] = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    return out


class VideoClip:
    """
    Deterministic PyAV video clip decoder & Skia compositor.

    Safe for multi-process worker chunks (each PID/thread maintains an isolated
    PyAV container handle and sequential decode state so frame ``k`` yields the
    exact same pixels regardless of render start frame).
    """

    def __init__(
        self,
        path: str,
        trim_start_s: float = 0.0,
        trim_end_s: Optional[float] = None,
        speed: Union[float, Callable[[float], float]] = 1.0,
        loop: bool = True,
        opacity: Union[float, Callable[[int, float], float]] = 1.0,
        color_grade: Optional[ColorGrade] = None,
        cache_size: int = 12,
    ) -> None:
        self.path = str(path)
        if not os.path.exists(self.path):
            raise FileNotFoundError(f"VideoClip file not found: {self.path}")

        self.trim_start_s = max(0.0, float(trim_start_s))
        self.trim_end_s = float(trim_end_s) if trim_end_s is not None else None
        self.speed = speed
        self.loop = bool(loop)
        self.opacity = opacity
        self.color_grade = color_grade
        self._cache_size = max(1, int(cache_size))

        self._tls = threading.local()
        self._owner_pid: Optional[int] = None
        self._probe_metadata()

    def _probe_metadata(self) -> None:
        """Reads source stream geometry, fps, and duration once cleanly."""
        with av.open(self.path) as container:
            v_streams = [s for s in container.streams if s.type == "video"]
            if not v_streams:
                raise ValueError(f"No video stream found in: {self.path}")
            vs = v_streams[0]
            self.src_width = int(vs.codec_context.width or vs.width or 1920)
            self.src_height = int(vs.codec_context.height or vs.height or 1080)
            avg_rate = float(vs.average_rate) if vs.average_rate else 30.0
            self.src_fps = avg_rate if avg_rate > 0 else 30.0
            self.time_base = float(vs.time_base) if vs.time_base else (1.0 / self.src_fps)

            if vs.duration is not None and vs.time_base is not None:
                self.src_duration_s = float(vs.duration * vs.time_base)
            elif container.duration is not None:
                self.src_duration_s = float(container.duration) / 1_000_000.0
            else:
                self.src_duration_s = 10.0

            if vs.frames and vs.frames > 0:
                self.src_total_frames = int(vs.frames)
            else:
                self.src_total_frames = max(1, int(round(self.src_duration_s * self.src_fps)))

    def _get_worker_state(self) -> Dict[str, Any]:
        """
        Returns a PID + thread isolated PyAV container and sequential decode cursor.
        Re-opens transparently if forked into a new worker process.
        """
        cur_pid = os.getpid()
        if self._owner_pid != cur_pid:
            self._tls = threading.local()
            self._owner_pid = cur_pid

        state = getattr(self._tls, "state", None)
        if state is None:
            container = av.open(self.path)
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            state = {
                "container": container,
                "stream": stream,
                "gen": container.decode(stream),
                "last_idx": -1,
                "cache": OrderedDict(),
            }
            self._tls.state = state
        return state

    def close(self) -> None:
        """Closes any active PyAV container handle on the current thread."""
        state = getattr(self._tls, "state", None)
        if state is not None:
            try:
                state["container"].close()
            except Exception:
                pass
            self._tls.state = None

    def _map_scene_time_to_source_index(self, scene_frame: int, scene_fps: float) -> int:
        """Deterministically maps a parent timeline frame to a clamped source frame index."""
        t_scene = max(0.0, float(scene_frame) / max(1.0, float(scene_fps)))
        if callable(self.speed):
            # Deterministic trapezoidal integration from 0..t_scene
            steps = max(1, int(math.ceil(t_scene * 30.0))) if t_scene > 0 else 1
            dt = t_scene / float(steps)
            t_scaled = 0.0
            for k in range(steps):
                r0 = float(self.speed(k * dt))
                r1 = float(self.speed((k + 1) * dt))
                t_scaled += 0.5 * (r0 + r1) * dt
        else:
            t_scaled = t_scene * max(0.01, float(self.speed))

        clip_end = min(self.src_duration_s, self.trim_end_s) if self.trim_end_s is not None else self.src_duration_s
        span = max(1.0 / self.src_fps, clip_end - self.trim_start_s)

        if self.loop and span > 0:
            local_t = t_scaled % span
        else:
            local_t = min(span, t_scaled)

        src_t = min(max(0.0, self.trim_start_s + local_t), max(0.0, self.src_duration_s - 1e-4))
        idx = int(round(src_t * self.src_fps))
        return max(0, min(self.src_total_frames - 1, idx))

    def _decode_source_frame(self, target_idx: int) -> np.ndarray:
        """Decodes exact source frame index ``target_idx`` as uint8 RGBA (H, W, 4)."""
        state = self._get_worker_state()
        cache: OrderedDict = state["cache"]
        if target_idx in cache:
            cache.move_to_end(target_idx)
            return cache[target_idx]

        container = state["container"]
        stream = state["stream"]
        last_idx = state["last_idx"]

        # Seek when jumping backward or far forward (> 24 frames ahead)
        if target_idx < last_idx or last_idx < 0 or (target_idx - last_idx) > 24:
            target_pts = int(round((target_idx / self.src_fps) / self.time_base))
            container.seek(max(0, target_pts), stream=stream, backward=True, any_frame=False)
            state["gen"] = container.decode(stream)
            last_idx = -1

        chosen_arr: Optional[np.ndarray] = None
        for frame in state["gen"]:
            if frame.pts is not None:
                cur_idx = int(round((float(frame.pts) * self.time_base) * self.src_fps))
            else:
                cur_idx = max(0, last_idx + 1)
            last_idx = cur_idx
            state["last_idx"] = cur_idx

            if cur_idx >= target_idx:
                chosen_arr = frame.to_ndarray(format="rgba")
                break

        if chosen_arr is None:
            # Reached EOF on non-exact frame count metadata: reuse most recent cached frame or dark frame
            if cache:
                last_key = next(reversed(cache))
                return cache[last_key]
            chosen_arr = np.zeros((self.src_height, self.src_width, 4), dtype=np.uint8)
            chosen_arr[:, :, 3] = 255

        cache[target_idx] = chosen_arr
        while len(cache) > self._cache_size:
            cache.popitem(last=False)
        return chosen_arr

    def get_rgba(self, scene_frame: int, scene_fps: float = 30.0) -> np.ndarray:
        """Returns color-graded uint8 RGBA ndarray for ``scene_frame``."""
        src_idx = self._map_scene_time_to_source_index(scene_frame, scene_fps)
        rgba = self._decode_source_frame(src_idx)
        return _apply_color_grade(rgba, self.color_grade)

    def get_skia_image(self, scene_frame: int, scene_fps: float = 30.0) -> skia.Image:
        """Returns an independent Skia raster image for ``scene_frame``."""
        rgba = np.ascontiguousarray(self.get_rgba(scene_frame, scene_fps))
        img = skia.Image.fromarray(rgba, colorType=skia.ColorType.kRGBA_8888_ColorType)
        return img.makeRasterImage()

    def get_surface(self, scene_frame: int, scene_fps: float = 30.0) -> Surface:
        """Returns a ``Surface`` populated with the decoded frame."""
        rgba = self.get_rgba(scene_frame, scene_fps)
        return Surface.from_numpy(rgba)

    def resolve_opacity(self, scene_frame: int, scene_fps: float = 30.0) -> float:
        """Evaluates scalar or callable opacity envelope in [0.0, 1.0]."""
        if callable(self.opacity):
            val = float(self.opacity(scene_frame, scene_fps))
        else:
            val = float(self.opacity)
        return max(0.0, min(1.0, val))

    def draw_to_canvas(
        self,
        canvas: skia.Canvas,
        scene_frame: int,
        dst_rect: Tuple[float, float, float, float],
        scene_fps: float = 30.0,
        border_radius: float = 0.0,
        crop_norm: Optional[Tuple[float, float, float, float]] = None,
        extra_alpha: float = 1.0,
    ) -> None:
        """
        Composites the frame for ``scene_frame`` directly onto ``canvas`` inside
        ``dst_rect = (x, y, w, h)`` with rounded clipping, crop region, and opacity.
        """
        alpha = self.resolve_opacity(scene_frame, scene_fps) * max(0.0, min(1.0, float(extra_alpha)))
        if alpha <= 1e-3:
            return

        x, y, w, h = [float(v) for v in dst_rect]
        img = self.get_skia_image(scene_frame, scene_fps)

        if crop_norm is not None:
            nx, ny, nw, nh = crop_norm
            src_r = skia.Rect.MakeXYWH(
                max(0.0, min(1.0, nx)) * self.src_width,
                max(0.0, min(1.0, ny)) * self.src_height,
                max(0.05, min(1.0, nw)) * self.src_width,
                max(0.05, min(1.0, nh)) * self.src_height,
            )
        else:
            src_r = skia.Rect.MakeWH(float(self.src_width), float(self.src_height))

        dst_r = skia.Rect.MakeXYWH(x, y, w, h)
        sampling = skia.SamplingOptions(skia.CubicResampler.Mitchell())
        paint = skia.Paint(Alphaf=alpha, AntiAlias=True)

        canvas.save()
        if border_radius > 0:
            rrect = skia.RRect.MakeRectXY(dst_r, float(border_radius), float(border_radius))
            canvas.clipRRect(rrect, doAntiAlias=True)
        canvas.drawImageRect(img, src_r, dst_r, sampling, paint)
        canvas.restore()

    def analyze_active_region(
        self,
        max_samples: int = 16,
        diff_threshold: int = 18,
        padding_norm: float = 0.12,
    ) -> Tuple[float, float, float, float]:
        """
        Scans sampled frames to find the normalized ``(x, y, w, h)`` bounding box of
        changed UI pixels (for smart cropping screen recordings). Falls back cleanly
        to ``(0.0, 0.0, 1.0, 1.0)`` on static footage.
        """
        start_idx = max(0, int(round(self.trim_start_s * self.src_fps)))
        end_t = self.trim_end_s if self.trim_end_s is not None else self.src_duration_s
        end_idx = min(self.src_total_frames - 1, max(start_idx + 1, int(round(end_t * self.src_fps))))

        indices = np.linspace(start_idx, end_idx, min(max_samples, max(2, end_idx - start_idx + 1)), dtype=int)
        acc_mask = np.zeros((self.src_height, self.src_width), dtype=np.float32)

        prev_gray: Optional[np.ndarray] = None
        for idx in indices:
            rgba = self._decode_source_frame(int(idx))
            gray = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2GRAY)
            if prev_gray is not None:
                diff = np.abs(gray.astype(np.int16) - prev_gray.astype(np.int16))
                acc_mask += (diff >= diff_threshold).astype(np.float32)
            prev_gray = gray

        ys, xs = np.where(acc_mask >= 1.0)
        if len(xs) < 25:
            return (0.0, 0.0, 1.0, 1.0)

        x0 = max(0.0, float(np.min(xs)) / self.src_width - padding_norm)
        y0 = max(0.0, float(np.min(ys)) / self.src_height - padding_norm)
        x1 = min(1.0, float(np.max(xs)) / self.src_width + padding_norm)
        y1 = min(1.0, float(np.max(ys)) / self.src_height + padding_norm)

        # Enforce minimum reasonable window size (at least 35% of frame) so crops don't over-zoom blurrily
        w = max(0.35, x1 - x0)
        h = max(0.35, y1 - y0)
        x0 = min(x0, 1.0 - w)
        y0 = min(y0, 1.0 - h)
        return (round(x0, 4), round(y0, 4), round(w, 4), round(h, 4))
