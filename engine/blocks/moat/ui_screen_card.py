"""
Block: UIScreenCard
Composites a real client screen recording (.mp4/.mov) into a sleek 60-30-10
dark-world presentation card with PyAV frame-accurate decode, automatic
active-region smart cropping, animated cursor trajectory, and 4-tier luminous
click highlight rings.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import skia

from engine.blocks import BlockSpec, register_block
from engine.blocks._helpers import ds, eio, eout, init_block_scene, lerp
from engine.media.video_clip import ColorGrade, VideoClip
from engine.scene.scene import GameScene

__all__ = ["UIScreenCard"]


@register_block
class UIScreenCard(GameScene):
    """
    Renders a framed screen recording inside the engine's 60-30-10 dark studio
    aesthetic, with smart active-region cropping and cursor click-pulse overlays.

    BlockSpec.text slots:
        "title"    — headline above/beside UI card
        "subtitle" — optional descriptor below title
        "url_bar"  — browser/app chrome label (e.g. "app.gridnum.ai/dashboard")
        "caption"  — footer callout line

    BlockSpec.extras:
        "clip_path"     (str)        — path to .mp4/.mov screen recording
        "cursor_log"    (str | list) — JSON path or list of {t, x, y, click} events
        "smart_crop"    (bool, default True) — auto-crop to active UI delta bbox
        "zoom_frames"   (int, default 28)    -- frames to ease into active region
        "trim_start_s"  (float, default 0.0)
        "trim_end_s"    (float, optional)
        "speed"         (float, default 1.0)
        "loop"          (bool, default True)
        "window_chrome" (bool, default True)
        "accent_key"    (str, default "ACCENT")
    """

    @classmethod
    def from_spec(cls, spec: BlockSpec, **scene_kwargs) -> "UIScreenCard":
        return init_block_scene(cls, spec, **scene_kwargs)

    def setup(self) -> None:
        self._do_setup()

    def _do_setup(self) -> None:
        spec = self._spec
        self._title    = spec.txt("title", "Product Walkthrough")
        self._subtitle = spec.txt("subtitle", "")
        self._url_bar  = spec.txt("url_bar", "app.studio.local/workspace")
        self._caption  = spec.txt("caption", "")

        self._clip_path     = spec.ext("clip_path", None)
        self._smart_crop    = bool(spec.ext("smart_crop", True))
        self._zoom_frames   = max(1, int(spec.ext("zoom_frames", 28)))
        self._window_chrome = bool(spec.ext("window_chrome", True))
        self._akey          = str(spec.ext("accent_key", "ACCENT"))
        self._trim_s        = max(0.0, float(spec.ext("trim_start_s", 0.0)))
        self._trim_e        = spec.ext("trim_end_s", None)
        self._speed         = max(0.01, float(spec.ext("speed", 1.0)))
        self._loop          = bool(spec.ext("loop", True))
        self._fallback_src_w = float(spec.ext("cursor_src_width", 1920.0))
        self._fallback_src_h = float(spec.ext("cursor_src_height", 1080.0))

        self._bg      = spec.color("BG", (5, 8, 18))
        self._surface = spec.color("SURFACE", (9, 13, 26))
        self._card    = spec.color("CARD", (12, 18, 34))
        self._border  = spec.color("BORDER", (28, 40, 68))
        self._accent  = spec.color(self._akey, (0, 229, 255))
        self._white   = spec.color("WHITE", (255, 255, 255))
        self._body    = spec.color("TEXT_BODY", (212, 224, 244))
        self._muted   = spec.color("MUTED", (138, 160, 194))

        self._font_title   = self.get_font("Inter_24pt-Bold.ttf", 36)
        self._font_sub     = self.get_font("Inter_24pt-Regular.ttf", 22)
        self._font_chrome  = self.get_font("JetBrainsMono-Regular.ttf", 16)
        self._font_caption = self.get_font("Inter_24pt-Regular.ttf", 22)

        self._clip: Optional[VideoClip] = None
        self._active_crop: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
        if self._clip_path and os.path.exists(str(self._clip_path)):
            self._clip = VideoClip(
                path=str(self._clip_path),
                trim_start_s=self._trim_s,
                trim_end_s=float(self._trim_e) if self._trim_e is not None else None,
                speed=self._speed,
                loop=self._loop,
                color_grade=ColorGrade(contrast=1.04),
            )
            if self._smart_crop:
                self._active_crop = self._clip.analyze_active_region()

        self._cursor_events: List[Dict[str, Any]] = self._load_cursor_events(spec.ext("cursor_log", None))
        self._setup_done = True

    def close(self) -> None:
        """Releases any open PyAV VideoClip decoder handles."""
        if getattr(self, "_clip", None) is not None:
            try:
                self._clip.close()
            except Exception:
                pass
            self._clip = None

    def release(self) -> None:
        """Alias for :meth:`close`."""
        self.close()

    def _load_cursor_events(self, raw_log: Any) -> List[Dict[str, Any]]:
        """Parses cursor events from JSON file path or list of keyframe dicts."""
        events: List[Dict[str, Any]] = []
        if isinstance(raw_log, str) and os.path.exists(raw_log):
            with open(raw_log, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            raw_list = data.get("events", data) if isinstance(data, dict) else data
        elif isinstance(raw_log, list):
            raw_list = raw_log
        else:
            raw_list = []

        norm_w = max(1.0, float(self._clip.src_width)) if self._clip else max(1.0, self._fallback_src_w)
        norm_h = max(1.0, float(self._clip.src_height)) if self._clip else max(1.0, self._fallback_src_h)
        for item in raw_list:
            if isinstance(item, dict) and "x" in item and "y" in item:
                nx = float(item["x"])
                ny = float(item["y"])
                if nx > 1.0:
                    nx /= norm_w
                if ny > 1.0:
                    ny /= norm_h
                events.append({
                    "t": float(item.get("t", 0.0)),
                    "x": max(0.0, min(1.0, nx)),
                    "y": max(0.0, min(1.0, ny)),
                    "click": bool(item.get("click", False)),
                })
        events.sort(key=lambda e: e["t"])
        return events

    def _map_frame_to_cursor_time(self, frame: int) -> float:
        """Maps scene frame through speed, trim window, and looping."""
        fps = float(max(1, self.fps or 30))
        if self._clip is not None:
            src_idx = self._clip._map_scene_time_to_source_index(frame, fps)
            return float(src_idx) / float(max(1.0, self._clip.src_fps))
        t_scaled = (float(frame) / fps) * self._speed
        if self._trim_e is not None and float(self._trim_e) > self._trim_s:
            span = max(1e-3, float(self._trim_e) - self._trim_s)
            local_t = (t_scaled % span) if self._loop else min(span, max(0.0, t_scaled))
            return self._trim_s + local_t
        return self._trim_s + max(0.0, t_scaled)

    def _eval_cursor_at_time(self, t_sec: float) -> Optional[Tuple[float, float, float]]:
        """
        Interpolates normalized cursor position ``(nx, ny)`` and returns click pulse
        progress ``pulse in [0..1]`` (or ``-1.0`` when idle).
        """
        if not self._cursor_events:
            return None
        ev = self._cursor_events
        if t_sec <= ev[0]["t"]:
            nx, ny = ev[0]["x"], ev[0]["y"]
        elif t_sec >= ev[-1]["t"]:
            nx, ny = ev[-1]["x"], ev[-1]["y"]
        else:
            nx, ny = ev[0]["x"], ev[0]["y"]
            for i in range(len(ev) - 1):
                a, b = ev[i], ev[i + 1]
                if a["t"] <= t_sec <= b["t"]:
                    span = max(1e-4, b["t"] - a["t"])
                    p = eio((t_sec - a["t"]) / span)
                    nx = lerp(a["x"], b["x"], p)
                    ny = lerp(a["y"], b["y"], p)
                    break

        pulse = -1.0
        for item in ev:
            if item["click"] and 0.0 <= (t_sec - item["t"]) <= 0.55:
                pulse = (t_sec - item["t"]) / 0.55
        return nx, ny, pulse

    def draw(self, frame: int) -> None:
        if not self._setup_done:
            self._do_setup()
        self.clear()

        t_in = eout(min(1.0, (frame + 4) / 18.0))
        self._draw_bg_dots()
        self._draw_header(t_in)

        card_w = min(self.render_w * 0.78, self.s(1360))
        card_h = min(self.render_h * 0.64, self.s(680))
        cx = self.render_w * 0.5
        cy = self.render_h * 0.54 + self.s(14) * (1.0 - t_in)
        card_x = cx - card_w * 0.5
        card_y = cy - card_h * 0.5
        bar_h = self.s(36) if self._window_chrome else 0.0

        self._draw_card_frame(card_x, card_y, card_w, card_h, bar_h, t_in)

        content_x = card_x + self.s(4)
        content_y = card_y + bar_h + self.s(4)
        content_w = card_w - self.s(8)
        content_h = card_h - bar_h - self.s(8)

        t_zoom = eio(min(1.0, frame / float(self._zoom_frames)))
        ax, ay, aw, ah = self._active_crop
        cur_crop = (
            lerp(0.0, ax, t_zoom),
            lerp(0.0, ay, t_zoom),
            lerp(1.0, aw, t_zoom),
            lerp(1.0, ah, t_zoom),
        )

        if self._clip is not None:
            self._clip.draw_to_canvas(
                self.canvas,
                scene_frame=frame,
                dst_rect=(content_x, content_y, content_w, content_h),
                scene_fps=float(self.fps or 30),
                border_radius=self.s(10),
                crop_norm=cur_crop,
                extra_alpha=t_in,
            )
        else:
            self._draw_mock_ui(content_x, content_y, content_w, content_h, t_in)

        self._draw_cursor_and_ring(frame, content_x, content_y, content_w, content_h, cur_crop, t_in)
        if self._caption:
            self._draw_footer_caption(frame, t_in)

    def _draw_bg_dots(self) -> None:
        step = max(24, int(self.s(48)))
        dot_p = skia.Paint(Color=skia.Color(self._border[0], self._border[1], self._border[2], 70), AntiAlias=True)
        for x in range(step, self.render_w, step):
            for y in range(step, self.render_h, step):
                self.canvas.drawCircle(float(x), float(y), max(1.0, self.s(1.4)), dot_p)

    def _draw_header(self, t_in: float) -> None:
        alpha = int(255 * t_in)
        cx = self.render_w * 0.5
        tp = skia.Paint(Color=skia.Color(self._white[0], self._white[1], self._white[2], alpha))
        tw = self._font_title.measure(self._title)[0]
        ds(self.canvas, self._font_title, self._title, cx - tw * 0.5, self.s(68), tp, anchor="baseline")
        if self._subtitle:
            sp = skia.Paint(Color=skia.Color(self._body[0], self._body[1], self._body[2], int(215 * t_in)))
            sw = self._font_sub.measure(self._subtitle)[0]
            ds(self.canvas, self._font_sub, self._subtitle, cx - sw * 0.5, self.s(104), sp, anchor="baseline")

    def _draw_card_frame(
        self, x: float, y: float, w: float, h: float, bar_h: float, t_in: float
    ) -> None:
        rect = skia.Rect.MakeXYWH(x, y, w, h)
        rrect = skia.RRect.MakeRectXY(rect, self.s(14), self.s(14))

        glow_p = skia.Paint(
            Color=skia.Color(self._accent[0], self._accent[1], self._accent[2], int(34 * t_in)),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=self.s(12),
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(self.s(10.0))),
            AntiAlias=True,
        )
        self.canvas.drawRRect(rrect, glow_p)

        bg_p = skia.Paint(Color=skia.Color(self._card[0], self._card[1], self._card[2], int(245 * t_in)), AntiAlias=True)
        self.canvas.drawRRect(rrect, bg_p)

        bd_p = skia.Paint(
            Color=skia.Color(self._border[0], self._border[1], self._border[2], int(220 * t_in)),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=self.s(2),
            AntiAlias=True,
        )
        self.canvas.drawRRect(rrect, bd_p)

        if self._window_chrome and bar_h > 0:
            dot_y = y + bar_h * 0.5
            dot_r = self.s(5.5)
            for idx, col in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
                dp = skia.Paint(Color=skia.Color(col[0], col[1], col[2], int(220 * t_in)), AntiAlias=True)
                self.canvas.drawCircle(x + self.s(20) + idx * self.s(18), dot_y, dot_r, dp)

            up = skia.Paint(Color=skia.Color(self._muted[0], self._muted[1], self._muted[2], int(210 * t_in)))
            ds(self.canvas, self._font_chrome, self._url_bar, x + w * 0.5, dot_y, up, anchor="center")

    def _draw_mock_ui(self, x: float, y: float, w: float, h: float, t_in: float) -> None:
        """Fallback mock workspace surface clipped to the rounded frame interior."""
        inner_r = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x, y, w, h), self.s(10), self.s(10))
        self.canvas.save()
        self.canvas.clipRRect(inner_r, skia.ClipOp.kIntersect, True)
        surf_p = skia.Paint(Color=skia.Color(self._surface[0], self._surface[1], self._surface[2], int(255 * t_in)), AntiAlias=True)
        self.canvas.drawRect(skia.Rect.MakeXYWH(x, y, w, h), surf_p)
        sidebar_w = w * 0.22
        sb_p = skia.Paint(Color=skia.Color(self._border[0], self._border[1], self._border[2], int(95 * t_in)))
        self.canvas.drawRect(skia.Rect.MakeXYWH(x, y, sidebar_w, h), sb_p)
        box_p = skia.Paint(
            Color=skia.Color(self._accent[0], self._accent[1], self._accent[2], int(40 * t_in)),
            AntiAlias=True,
        )
        self.canvas.drawRRect(
            skia.RRect.MakeRectXY(
                skia.Rect.MakeXYWH(x + sidebar_w + self.s(24), y + self.s(24), w * 0.55, h * 0.48),
                self.s(8), self.s(8),
            ),
            box_p,
        )
        self.canvas.restore()

    def _draw_cursor_and_ring(
        self,
        frame: int,
        rx: float,
        ry: float,
        rw: float,
        rh: float,
        crop: Tuple[float, float, float, float],
        t_in: float,
    ) -> None:
        t_sec = self._map_frame_to_cursor_time(frame)
        res = self._eval_cursor_at_time(t_sec)
        if res is None:
            cx = rx + rw * 0.55
            cy = ry + rh * 0.45
            pulse = (frame % 45) / 45.0
        else:
            nx, ny, pulse = res
            cx_n = (nx - crop[0]) / max(1e-4, crop[2])
            cy_n = (ny - crop[1]) / max(1e-4, crop[3])
            if not (0.0 <= cx_n <= 1.0 and 0.0 <= cy_n <= 1.0):
                return
            cx = rx + cx_n * rw
            cy = ry + cy_n * rh

        if pulse >= 0.0:
            ring_r = self.s(12) + self.s(42) * eout(pulse)
            fade = max(0.0, 1.0 - pulse) * t_in
            tiers = [
                (int(90 * fade),  self.s(10),  self.s(6.0), self._accent),
                (int(180 * fade), self.s(5),   self.s(2.5), self._accent),
                (int(255 * fade), self.s(2.5), 0.0,         self._accent),
                (int(240 * fade), self.s(1.0), 0.0,         (255, 255, 255)),
            ]
            for alpha, sw, blur, rgb in tiers:
                rp = skia.Paint(
                    Color=skia.Color(rgb[0], rgb[1], rgb[2], alpha),
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=sw,
                    AntiAlias=True,
                )
                if blur > 0:
                    rp.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(blur)))
                self.canvas.drawCircle(cx, cy, ring_r, rp)

        ptr_s = self.s(22)
        path = skia.Path()
        path.moveTo(cx, cy)
        path.lineTo(cx, cy + ptr_s)
        path.lineTo(cx + ptr_s * 0.34, cy + ptr_s * 0.72)
        path.lineTo(cx + ptr_s * 0.68, cy + ptr_s * 0.66)
        path.close()
        fill_p = skia.Paint(Color=skia.Color(255, 255, 255, int(245 * t_in)), AntiAlias=True)
        edge_p = skia.Paint(
            Color=skia.Color(self._bg[0], self._bg[1], self._bg[2], int(230 * t_in)),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=self.s(2),
            AntiAlias=True,
        )
        self.canvas.drawPath(path, fill_p)
        self.canvas.drawPath(path, edge_p)

    def _draw_footer_caption(self, frame: int, t_in: float) -> None:
        t_cap = eio(min(1.0, frame / 16.0)) * t_in
        cp = skia.Paint(Color=skia.Color(self._muted[0], self._muted[1], self._muted[2], int(230 * t_cap)))
        cw = self._font_caption.measure(self._caption)[0]
        ds(self.canvas, self._font_caption, self._caption, self.render_w * 0.5 - cw * 0.5, self.render_h - self.s(32), cp, anchor="baseline")
