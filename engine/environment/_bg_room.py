"""
engine/environment/_bg_room.py
Procedural Studio Room Backdrop for talking-presenter Shorts and split-screen stages.
Provides architectural wall textures, acoustic slats, practical key light halos,
and depth bokeh while baking static wall shading once for fast CPU/GPU rendering.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple
import skia

from ._bg_base import AnimatedBackground, _bake_dithered_backdrop, _resolve_surface_size

__all__ = ["STUDIO_ROOM_PRESETS", "StudioRoomBackdrop"]

STUDIO_ROOM_PRESETS: Dict[str, Dict[str, Any]] = {
    "podcast_studio": {
        "wall_top": (24, 22, 30),
        "wall_bottom": (12, 11, 16),
        "focal_glow": (48, 36, 56),
        "key_light": (255, 196, 130),
        "rim_light": (56, 189, 248),
        "slat_color": (38, 33, 44),
        "molding_color": (52, 46, 58),
    },
    "modern_office": {
        "wall_top": (18, 26, 42),
        "wall_bottom": (9, 14, 24),
        "focal_glow": (32, 48, 78),
        "key_light": (165, 215, 255),
        "rim_light": (0, 229, 255),
        "slat_color": (28, 38, 58),
        "molding_color": (44, 58, 86),
    },
    "minimal_editorial": {
        "wall_top": (20, 22, 28),
        "wall_bottom": (10, 11, 15),
        "focal_glow": (38, 42, 54),
        "key_light": (245, 232, 210),
        "rim_light": (168, 85, 247),
        "slat_color": (30, 33, 42),
        "molding_color": (48, 52, 64),
    },
}


class StudioRoomBackdrop(AnimatedBackground):
    """
    Stateless studio-room wall/desk backdrop intended for the presenter stage
    in 9:16 split Shorts or full-screen talking-head beats.
    """

    def __init__(
        self,
        width: int,
        height: int,
        preset: str = "podcast_studio",
        scale: Optional[float] = None,
        slats: bool = True,
        bokeh_count: int = 10,
        key_color: Optional[Tuple[int, int, int]] = None,
        rim_color: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        super().__init__(width, height, scale=scale)
        cfg = STUDIO_ROOM_PRESETS.get(preset.lower(), STUDIO_ROOM_PRESETS["podcast_studio"])
        self.wall_top = tuple(cfg["wall_top"])
        self.wall_bottom = tuple(cfg["wall_bottom"])
        self.focal_glow = tuple(cfg["focal_glow"])
        self.key_light = tuple(key_color) if key_color is not None else tuple(cfg["key_light"])
        self.rim_light = tuple(rim_color) if rim_color is not None else tuple(cfg["rim_light"])
        self.slat_color = tuple(cfg["slat_color"])
        self.molding_color = tuple(cfg["molding_color"])
        self.slats = bool(slats)
        self.bokeh_count = max(0, int(bokeh_count))

        self._baked_wall = self._bake_room_architecture()
        self._bokeh_specs = [
            (
                0.08 + ((i * 0.6180339) % 0.84),
                0.18 + ((i * 0.3819660) % 0.68),
                24.0 + (i % 4) * 18.0,
                0.35 + (i % 5) * 0.14,
                i * 1.37,
            )
            for i in range(self.bokeh_count)
        ]

    def _bake_room_architecture(self) -> skia.Image:
        """Bakes static wall gradient, acoustic slats, and trim once per scene."""
        w = float(self.width)
        h = float(self.height)
        sc = max(0.35, float(self.scale))
        rad_focal = max(w, h) * 0.65
        fr, fg, fb = [c / 255.0 for c in self.focal_glow]
        br, bg_c, bb = [c / 255.0 for c in self.wall_bottom]
        base_shader = skia.GradientShader.MakeRadial(
            center=(w * 0.48, h * 0.52),
            radius=max(1.0, rad_focal),
            colors=[skia.Color4f(fr, fg, fb, 1.0), skia.Color4f(br, bg_c, bb, 1.0)],
        )
        surf = _bake_dithered_backdrop(
            self.width, self.height,
            base_paint=skia.Paint(Shader=base_shader),
            bg_color=self.wall_bottom, dither=False,
        )
        c = surf.getCanvas()
        wall_grad = skia.GradientShader.MakeLinear(
            points=[(0.0, 0.0), (0.0, h)],
            colors=[
                skia.Color4f(self.wall_top[0] / 255.0, self.wall_top[1] / 255.0, self.wall_top[2] / 255.0, 0.55),
                skia.Color4f(br, bg_c, bb, 0.85),
            ],
        )
        c.drawRect(skia.Rect.MakeXYWH(0.0, 0.0, w, h), skia.Paint(Shader=wall_grad))
        if self.slats:
            slat_w = 18.0 * sc
            gap = 34.0 * sc
            sr, sg, sb = [v / 255.0 for v in self.slat_color]
            slat_paint = skia.Paint(Color4f=skia.Color4f(sr, sg, sb, 0.36), AntiAlias=True)
            for wing_start, wing_end in ((0.0, w * 0.28), (w * 0.72, w)):
                x = wing_start + 8.0 * sc
                while x + slat_w < wing_end:
                    c.drawRect(skia.Rect.MakeXYWH(x, 0.0, slat_w, h), slat_paint)
                    x += gap
        mr, mg, mb = [v / 255.0 for v in self.molding_color]
        c.drawLine(
            0.0, h * 0.82, w, h * 0.82,
            skia.Paint(Color4f=skia.Color4f(mr, mg, mb, 0.45), StrokeWidth=max(1.0, 2.0 * sc), AntiAlias=True),
        )
        dithered = _bake_dithered_backdrop(
            self.width,
            self.height,
            base_paint=skia.Paint(Shader=surf.makeImageSnapshot().makeShader(skia.SamplingOptions(skia.FilterMode.kLinear))),
            bg_color=self.wall_bottom,
            dither=True,
        )
        return dithered.makeImageSnapshot()

    def draw(
        self,
        surface: Any,
        frame: int = 0,
        time_sec: Optional[float] = None,
        y_top: float = 0.0,
    ) -> None:
        """Draws the baked room wall plus fast unblurred practical lamp glow and bokeh."""
        canvas = surface.canvas if hasattr(surface, "canvas") else surface
        t = float(time_sec) if time_sec is not None else float(frame) / 30.0
        surf_w, surf_h = _resolve_surface_size(surface, self.width, self.height)
        w = float(surf_w)
        h = float(surf_h)
        sc = max(0.35, float(self.scale) * min(w / float(self.width), h / float(self.height)))

        if surf_w == self._baked_wall.width() and surf_h == self._baked_wall.height():
            canvas.drawImage(self._baked_wall, 0.0, 0.0)
        else:
            canvas.drawImageRect(
                self._baked_wall,
                skia.Rect.MakeWH(w, h),
                skia.SamplingOptions(skia.FilterMode.kLinear),
            )

        # Fast radial practical studio lighting & soft gradient bokeh (no per-frame Blur Filter overhead)
        pulse = 0.92 + 0.08 * math.sin(t * 1.4)
        kr, kg, kb = [c / 255.0 for c in self.key_light]
        key_cx, key_cy = w * 0.18, float(y_top) + (h - float(y_top)) * 0.42
        key_r = max(w, h) * 0.50
        key_grad = skia.GradientShader.MakeRadial(
            center=(key_cx, key_cy), radius=key_r,
            colors=[skia.Color4f(kr, kg, kb, 0.15 * pulse), skia.Color4f(kr, kg, kb, 0.0)],
        )
        canvas.drawCircle(key_cx, key_cy, key_r, skia.Paint(Shader=key_grad))

        rr, rg, rb = [c / 255.0 for c in self.rim_light]
        rim_cx, rim_cy = w * 0.84, float(y_top) + (h - float(y_top)) * 0.35
        rim_r = max(w, h) * 0.42
        rim_grad = skia.GradientShader.MakeRadial(
            center=(rim_cx, rim_cy), radius=rim_r,
            colors=[skia.Color4f(rr, rg, rb, 0.12 * pulse), skia.Color4f(rr, rg, rb, 0.0)],
        )
        canvas.drawCircle(rim_cx, rim_cy, rim_r, skia.Paint(Shader=rim_grad))

        span_h = max(120.0, h - float(y_top))
        for nx, ny, base_rad, speed, phase in self._bokeh_specs:
            bx = (nx + 0.015 * math.sin(t * speed + phase)) * w
            by = float(y_top) + (ny + 0.02 * math.cos(t * speed * 0.8 + phase)) * span_h
            rad = base_rad * sc * 1.35
            b_a = 0.07 + 0.04 * (0.5 + 0.5 * math.sin(t * speed * 1.5 + phase))
            c_rgb = (kr, kg, kb) if int(phase * 10) % 2 == 0 else (rr, rg, rb)
            b_grad = skia.GradientShader.MakeRadial(
                center=(bx, by), radius=max(2.0, rad),
                colors=[skia.Color4f(c_rgb[0], c_rgb[1], c_rgb[2], b_a), skia.Color4f(c_rgb[0], c_rgb[1], c_rgb[2], 0.0)],
            )
            canvas.drawCircle(bx, by, rad, skia.Paint(Shader=b_grad))
