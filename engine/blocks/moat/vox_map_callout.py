"""
Block: VoxMapCallout
Renders an animated 3D globe or 2D map region with a callout pin and label.
Leverages the engine's cartography / maps subsystem — unique to combined.
"""
from __future__ import annotations

import math
from engine.blocks import BlockSpec, register_block
from engine.blocks._helpers import ds, eio, eout, init_block_scene, line_height, wrap_text
from engine.scene.scene import GameScene

__all__ = ["VoxMapCallout"]


@register_block
class VoxMapCallout(GameScene):
    """
    Globe or map region with animated pin drop and callout annotation.
    Falls back to a stylised circle-with-crosshair if maps module unavailable.

    BlockSpec.text slots:
        "title"       — annotation heading
        "location"    — location name shown on pin label
        "caption"     — optional body below

    BlockSpec.extras:
        "lat"         (float, default 28.6) — latitude (for globe positioning)
        "lon"         (float, default 77.2) — longitude
        "zoom"        (float, default 1.0)  — globe zoom
        "accent_key"  (str, default "ACCENT")
        "pin_frames"  (int, default 20) — frames for pin drop animation
    """

    @classmethod
    def from_spec(cls, spec: BlockSpec, **scene_kwargs) -> "VoxMapCallout":
        return init_block_scene(cls, spec, **scene_kwargs)

    def setup(self) -> None:
        self._do_setup()

    def _do_setup(self) -> None:
        spec = self._spec
        self._title    = spec.txt("title", "")
        self._location = spec.txt("location", "New Delhi, India")
        self._caption  = spec.txt("caption", "")
        self._lat      = float(spec.ext("lat", 28.6))
        self._lon      = float(spec.ext("lon", 77.2))
        self._zoom     = float(spec.ext("zoom", 1.0))
        self._akey     = str(spec.ext("accent_key", "ACCENT"))
        self._pin_dur  = max(1, int(spec.ext("pin_frames", 20)))

        self._font_title    = self.get_font("Inter_24pt-Bold.ttf", 36)
        self._font_location = self.get_font("Inter_24pt-Bold.ttf", 28)
        self._font_caption  = self.get_font("Inter_24pt-Regular.ttf", 22)

        self._accent = spec.color(self._akey, (0, 229, 255))
        self._white  = spec.color("WHITE", (255, 255, 255))
        self._muted  = spec.color("MUTED", (138, 160, 194))
        self._card   = spec.color("CARD", (12, 18, 34))
        self._border = spec.color("BORDER", (28, 40, 68))

        self._has_maps = False
        try:
            from engine.maps import draw_cartographic_globe, lat_lon_to_xy  # noqa: F401
            self._has_maps = True
        except Exception:
            self._has_maps = False

        self._setup_done = True

    def _globe_geometry(self) -> tuple[float, float, float]:
        cx = self.render_w * 0.34
        cy = self.render_h * 0.5
        base_r = min(self.s(250), self.render_w * 0.22)
        r = base_r * max(0.5, min(1.5, self._zoom))
        return cx, cy, r

    def draw(self, frame: int) -> None:
        if not self._setup_done:
            self._do_setup()
        self.clear()
        cx, cy, r = self._globe_geometry()
        drew_globe = False
        if self._has_maps:
            drew_globe = self._draw_globe(frame, cx, cy, r)
        if not drew_globe:
            self._draw_fallback_globe(frame, cx, cy, r)
        self._draw_pin(frame, cx, cy, r, used_maps=drew_globe)
        self._draw_callout(frame, cx, r)

    def _draw_globe(self, frame: int, cx: float, cy: float, r: float) -> bool:
        from engine.maps import draw_cartographic_globe
        t = eout(min(1.0, frame / 20))
        try:
            draw_cartographic_globe(
                self.canvas,
                center_lat=self._lat,
                center_lon=self._lon,
                zoom=self._zoom,
                width=self.render_w,
                height=self.render_h,
                center=(cx, cy),
                radius=r,
                alpha=t,
                glow_color=self._accent,
            )
            return True
        except Exception:
            return False

    def _draw_fallback_globe(self, frame: int, cx: float, cy: float, r: float) -> None:
        import skia
        t = eout(min(1.0, frame / 20))
        for ga, gr in [(40, self.s(20.0)), (120, 0.0)]:
            p = skia.Paint(AntiAlias=True)
            p.setColor(skia.Color(self._accent[0], self._accent[1], self._accent[2], int(ga * t)))
            if gr > 0:
                p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(gr)))
            self.canvas.drawCircle(cx, cy, r, p)

        line_paint = skia.Paint(AntiAlias=True)
        line_paint.setColor(skia.Color(self._accent[0], self._accent[1], self._accent[2], int(40 * t)))
        line_paint.setStrokeWidth(self.s(1))
        line_paint.setStyle(skia.Paint.kStroke_Style)
        for n in range(5):
            frac = -0.6 + n * 0.3
            x_off = r * frac
            h = math.sqrt(max(0.0, r * r - x_off * x_off))
            self.canvas.drawLine(cx + x_off, cy - h, cx + x_off, cy + h, line_paint)
        for n in range(4):
            frac = -0.5 + n * 0.33
            y_off = r * frac
            rr = math.sqrt(max(0.0, r * r - y_off * y_off))
            self.canvas.drawOval(
                skia.Rect.MakeLTRB(cx - rr, cy + y_off - self.s(4), cx + rr, cy + y_off + self.s(4)),
                line_paint,
            )

    def _draw_pin(self, frame: int, cx: float, cy: float, r: float, used_maps: bool) -> None:
        import skia
        t = eout(min(1.0, frame / float(self._pin_dur)))
        alpha = int(255 * t)

        pin_x = cx + r * 0.6 * (self._lon / 180.0)
        pin_y = cy - r * 0.6 * (self._lat / 90.0)
        if used_maps:
            try:
                from engine.maps import lat_lon_to_xy
                pt = lat_lon_to_xy(
                    self._lat, self._lon,
                    center_lat=self._lat, center_lon=self._lon,
                    zoom=self._zoom, width=self.render_w, height=self.render_h,
                    projection="orthographic", globe_center=(cx, cy), globe_radius=r,
                )
                if len(pt) >= 2:
                    pin_x, pin_y = float(pt[0]), float(pt[1])
            except Exception:
                pass
        pin_drop = self.s(30) * (1.0 - t)

        for ga, gr in [(60, self.s(8.0)), (200, 0.0)]:
            p = skia.Paint(AntiAlias=True)
            p.setColor(skia.Color(
                self._accent[0], self._accent[1], self._accent[2],
                int(ga * alpha / 255),
            ))
            if gr > 0:
                p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(gr)))
            self.canvas.drawCircle(pin_x, pin_y + pin_drop, self.s(10), p)

        rip_t = (frame % 30) / 30.0
        rip_r = self.s(10) + self.s(20) * rip_t
        rip_a = int(180 * (1.0 - rip_t) * alpha / 255)
        rp = skia.Paint(AntiAlias=True)
        rp.setColor(skia.Color(self._accent[0], self._accent[1], self._accent[2], rip_a))
        rp.setStyle(skia.Paint.kStroke_Style)
        rp.setStrokeWidth(self.s(2))
        self.canvas.drawCircle(pin_x, pin_y + pin_drop, rip_r, rp)

    def _draw_callout(self, frame: int, cx: float, r: float) -> None:
        import skia
        appear = self._pin_dur
        if frame < appear:
            return
        t = eio(min(1.0, (frame - appear) / 18))
        alpha = int(255 * t)
        x = max(self.render_w * 0.5 + self.s(20), cx + r + self.s(40))
        w = min(self.s(460), max(self.s(260), self.render_w - x - self.s(48)))
        pad = self.s(24)
        max_w = w - pad * 2

        cap_lines = wrap_text(self._font_caption, self._caption, max_w) if self._caption else []
        cap_stride = line_height(self._font_caption, 1.3)
        h = self.s(150 if not self._title else 170) + (len(cap_lines) * cap_stride + self.s(10) if cap_lines else 0)
        y = self.render_h * 0.5 - h * 0.5

        rect = skia.Rect.MakeXYWH(x, y, w, h)
        p_card = skia.Paint(AntiAlias=True)
        p_card.setColor(skia.Color(self._card[0], self._card[1], self._card[2], alpha))
        self.canvas.drawRoundRect(rect, self.s(12), self.s(12), p_card)

        p_brd = skia.Paint(AntiAlias=True)
        p_brd.setColor(skia.Color(self._border[0], self._border[1], self._border[2], alpha // 2))
        p_brd.setStyle(skia.Paint.kStroke_Style)
        p_brd.setStrokeWidth(self.s(1))
        self.canvas.drawRoundRect(rect, self.s(12), self.s(12), p_brd)

        ty = y + pad
        lp = skia.Paint(Color=skia.Color(self._accent[0], self._accent[1], self._accent[2], alpha))
        ds(self.canvas, self._font_location, self._location, x + pad, ty, lp, anchor="topleft")
        ty += line_height(self._font_location, 1.35)

        if self._title:
            tp = skia.Paint(Color=skia.Color(self._white[0], self._white[1], self._white[2], alpha))
            ds(self.canvas, self._font_title, self._title, x + pad, ty, tp, anchor="topleft")
            ty += line_height(self._font_title, 1.3)

        if cap_lines:
            cp = skia.Paint(Color=skia.Color(self._muted[0], self._muted[1], self._muted[2], alpha))
            for li, line in enumerate(cap_lines):
                ds(self.canvas, self._font_caption, line, x + pad, ty + li * cap_stride, cp, anchor="topleft")
