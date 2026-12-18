"""
Block: UIZoomSpotlight
Zooms into a UI element (screenshot or area) with animated spotlight ring,
cursor pulse, and annotation arrow. Only combined can do this natively in Skia.
"""
from __future__ import annotations

import math
from engine.blocks import BlockSpec, register_block
from engine.blocks._helpers import ds, eio, eout, init_block_scene
from engine.scene.scene import GameScene

__all__ = ["UIZoomSpotlight"]


@register_block
class UIZoomSpotlight(GameScene):
    """
    Spotlights a UI region: dark overlay + circular cutout + zoom + annotation.
    Can render from a palette card mock-up when no screenshot is provided.

    BlockSpec.text slots:
        "title"       — annotation text shown beside spotlight
        "ui_label"    — optional label drawn inside mock UI card
        "caption"     — bottom caption line

    BlockSpec.extras:
        "spot_x"      (float, 0.0–1.0, default 0.5) — spotlight centre X (normalised)
        "spot_y"      (float, 0.0–1.0, default 0.4) — spotlight centre Y (normalised)
        "spot_radius" (int logical px, default 220) — spotlight radius
        "zoom_frames" (int, default 30) — frames to reach final zoom
        "accent_key"  (str, default "ACCENT")
        "cursor_pulse" (bool, default True) — show animated cursor at spot centre
    """

    @classmethod
    def from_spec(cls, spec: BlockSpec, **scene_kwargs) -> "UIZoomSpotlight":
        return init_block_scene(cls, spec, **scene_kwargs)

    def setup(self) -> None:
        self._do_setup()

    def _do_setup(self) -> None:
        spec = self._spec
        self._title        = spec.txt("title", "")
        self._ui_label     = spec.txt("ui_label", "Dashboard")
        self._caption      = spec.txt("caption", "")
        self._spot_nx      = float(spec.ext("spot_x", 0.5))
        self._spot_ny      = float(spec.ext("spot_y", 0.4))
        self._spot_r_logic = float(spec.ext("spot_radius", 220))
        self._zoom_dur     = max(1, int(spec.ext("zoom_frames", 30)))
        self._akey         = str(spec.ext("accent_key", "ACCENT"))
        self._cursor_p     = bool(spec.ext("cursor_pulse", True))

        self._font_title   = self.get_font("Inter_24pt-Bold.ttf", 34)
        self._font_label   = self.get_font("Inter_24pt-Bold.ttf", 28)
        self._font_caption = self.get_font("Inter_24pt-Regular.ttf", 24)

        self._accent = spec.color(self._akey, (0, 229, 255))
        self._white  = spec.color("WHITE", (255, 255, 255))
        self._muted  = spec.color("MUTED", (138, 160, 194))
        self._card   = spec.color("CARD", (12, 18, 34))
        self._border = spec.color("BORDER", (28, 40, 68))
        self._setup_done = True

    def draw(self, frame: int) -> None:
        if not self._setup_done:
            self._do_setup()
        self.clear()
        sx = float(self._spot_nx * self.render_w)
        sy = float(self._spot_ny * self.render_h)
        spot_r = float(self.s(self._spot_r_logic))
        t = eout(min(1.0, frame / float(self._zoom_dur)))

        self._draw_mock_ui()
        self._draw_spotlight_overlay(sx, sy, spot_r, t)
        self._draw_zoomed_interior(sx, sy, spot_r, t)
        self._draw_spotlight_ring(sx, sy, spot_r, t)
        if self._cursor_p:
            self._draw_cursor_pulse(sx, sy, frame)
        if self._title:
            self._draw_annotation(frame, sx, sy, spot_r)
        if self._caption:
            self._draw_caption(frame)

    def _draw_mock_ui(self) -> None:
        """Draw a mock UI card representing the app screen being spotlit."""
        import skia
        cx, cy = self.render_w // 2, self.render_h // 2
        w, h = int(self.render_w * 0.75), int(self.render_h * 0.70)
        rect = skia.Rect.MakeXYWH(cx - w // 2, cy - h // 2, w, h)
        p = skia.Paint(AntiAlias=True)
        p.setColor(skia.Color(self._card[0], self._card[1], self._card[2], 240))
        self.canvas.drawRoundRect(rect, self.s(16), self.s(16), p)
        p2 = skia.Paint(AntiAlias=True)
        p2.setColor(skia.Color(self._border[0], self._border[1], self._border[2], 150))
        p2.setStyle(skia.Paint.kStroke_Style)
        p2.setStrokeWidth(self.s(1))
        self.canvas.drawRoundRect(rect, self.s(16), self.s(16), p2)

        lp = skia.Paint(Color=skia.Color(self._muted[0], self._muted[1], self._muted[2], 130))
        ds(self.canvas, self._font_label, self._ui_label, cx, cy, lp, anchor="center")

    def _draw_spotlight_overlay(self, sx: float, sy: float, r: float, t: float) -> None:
        """True circular cutout dark overlay using kEvenOdd Path."""
        import skia
        alpha = int(185 * t)
        if alpha <= 0:
            return
        path = skia.Path()
        path.setFillType(skia.PathFillType.kEvenOdd)
        path.addRect(skia.Rect.MakeXYWH(0.0, 0.0, float(self.render_w), float(self.render_h)))
        path.addCircle(sx, sy, r)
        p = skia.Paint(Color=skia.Color(0, 0, 0, alpha), AntiAlias=True)
        self.canvas.drawPath(path, p)

    def _draw_zoomed_interior(self, sx: float, sy: float, r: float, t: float) -> None:
        """Magnifies the UI region inside the circular spotlight hole around (sx, sy)."""
        import skia
        zoom_sc = 1.0 + 0.35 * t
        if zoom_sc <= 1.001:
            return
        clip_p = skia.Path()
        clip_p.addCircle(sx, sy, r)
        self.canvas.save()
        self.canvas.clipPath(clip_p, skia.ClipOp.kIntersect, True)
        bg = self.bg_color
        fill_bg = skia.Paint(Color=skia.Color(int(bg[0]), int(bg[1]), int(bg[2]), 255))
        self.canvas.drawCircle(sx, sy, r, fill_bg)
        self.canvas.translate(sx, sy)
        self.canvas.scale(zoom_sc, zoom_sc)
        self.canvas.translate(-sx, -sy)
        self._draw_mock_ui()
        self.canvas.restore()

    def _draw_spotlight_ring(self, sx: float, sy: float, r: float, t: float) -> None:
        """4-tier luminous ring around spotlight."""
        import skia
        alpha = int(255 * t)
        tiers = [
            (60,  self.s(14), self.s(12.0)),
            (160, self.s(7),  self.s(2.5)),
            (255, self.s(3),  0.0),
            (220, self.s(1),  0.0),
        ]
        for idx, (tier_a, tier_w, blur) in enumerate(tiers):
            rr, gg, bb = self._accent if idx < 3 else (255, 255, 255)
            p = skia.Paint(AntiAlias=True)
            p.setColor(skia.Color(rr, gg, bb, int(tier_a * alpha / 255)))
            p.setStyle(skia.Paint.kStroke_Style)
            p.setStrokeWidth(tier_w)
            if blur > 0:
                p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(blur)))
            self.canvas.drawCircle(sx, sy, r, p)

    def _draw_cursor_pulse(self, sx: float, sy: float, frame: int) -> None:
        import skia
        pulse_t = (frame % 30) / 30.0
        pulse_r = self.s(12) + self.s(8) * math.sin(pulse_t * math.pi * 2)
        alpha = int(220 * (1.0 - pulse_t * 0.5))
        p = skia.Paint(AntiAlias=True)
        p.setColor(skia.Color(self._accent[0], self._accent[1], self._accent[2], alpha))
        p.setStyle(skia.Paint.kStroke_Style)
        p.setStrokeWidth(self.s(2))
        self.canvas.drawCircle(sx, sy, pulse_r, p)

        dp = skia.Paint(Color=skia.Color(255, 255, 255, 220), AntiAlias=True)
        self.canvas.drawCircle(sx, sy, self.s(4), dp)

    def _draw_annotation(self, frame: int, sx: float, sy: float, spot_r: float) -> None:
        import skia
        appear = self._zoom_dur
        if frame < appear:
            return
        t = eio(min(1.0, (frame - appear) / 18))
        alpha = int(255 * t)
        x = sx + spot_r + self.s(24)
        p = skia.Paint(Color=skia.Color(self._white[0], self._white[1], self._white[2], alpha))
        ds(self.canvas, self._font_title, self._title, x, sy, p, anchor="midleft")

    def _draw_caption(self, frame: int) -> None:
        import skia
        appear = self._zoom_dur + 10
        if frame < appear:
            return
        t = eio(min(1.0, (frame - appear) / 14))
        alpha = int(200 * t)
        cx = self.render_w // 2
        cy = self.render_h - self.s(64)
        p = skia.Paint(Color=skia.Color(self._muted[0], self._muted[1], self._muted[2], alpha))
        w = self._font_caption.measure(self._caption)[0]
        ds(self.canvas, self._font_caption, self._caption, cx - w * 0.5, cy, p, anchor="baseline")
