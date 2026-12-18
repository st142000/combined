"""
Block: SplitPresenterCard
50/50 vertical split: left = accent card with large stat or icon,
right = headline + body text. Use for feature reveals, side-by-side data points.
"""
from __future__ import annotations

from engine.blocks import BlockSpec, register_block
from engine.blocks._helpers import ds, eio, eout, init_block_scene, line_height, wrap_text
from engine.scene.scene import GameScene

__all__ = ["SplitPresenterCard"]


@register_block
class SplitPresenterCard(GameScene):
    """
    50/50 split layout: left panel (accent card with large value),
    right panel (headline + body). Panels slide in from opposite sides.

    BlockSpec.text slots:
        "left_value"   — large value / icon in left panel (e.g. "98%", "✓", "3x")
        "left_label"   — small caption below the value
        "headline"     — right-panel heading
        "body"         — right-panel body paragraph
        "tag"          — optional pill label above headline (e.g. "NEW", "PRO")

    BlockSpec.extras:
        "accent_key"   (str, default "ACCENT")
        "slide_frames" (int, default 22)
    """

    @classmethod
    def from_spec(cls, spec: BlockSpec, **scene_kwargs) -> "SplitPresenterCard":
        return init_block_scene(cls, spec, **scene_kwargs)

    def setup(self) -> None:
        self._do_setup()

    def _do_setup(self) -> None:
        spec = self._spec
        self._left_val   = spec.txt("left_value", "98%")
        self._left_lbl   = spec.txt("left_label", "")
        self._headline   = spec.txt("headline", "Headline")
        self._body       = spec.txt("body", "")
        self._tag        = spec.txt("tag", "")
        self._akey       = str(spec.ext("accent_key", "ACCENT"))
        self._slide_dur  = max(1, int(spec.ext("slide_frames", 22)))

        self._font_val   = self.get_font("Inter_24pt-Bold.ttf", 110)
        self._font_lbl   = self.get_font("Inter_24pt-Regular.ttf", 28)
        self._font_head  = self.get_font("Inter_24pt-Bold.ttf", 52)
        self._font_body  = self.get_font("Inter_24pt-Regular.ttf", 30)
        self._font_tag   = self.get_font("Inter_24pt-Bold.ttf", 22)

        self._accent  = spec.color(self._akey, (0, 229, 255))
        self._white   = spec.color("WHITE", (255, 255, 255))
        self._body_c  = spec.color("TEXT_BODY", (212, 224, 244))
        self._muted   = spec.color("MUTED", (138, 160, 194))
        self._card    = spec.color("CARD", (12, 18, 34))
        self._surface = spec.color("SURFACE", (9, 13, 26))
        self._border  = spec.color("BORDER", (28, 40, 68))
        self._setup_done = True

    def draw(self, frame: int) -> None:
        if not self._setup_done:
            self._do_setup()
        self.clear()
        t = eout(min(1.0, frame / float(self._slide_dur)))

        panel_w = self.render_w // 2 - self.s(48)
        panel_h = int(self.render_h * 0.72)
        cy = self.render_h // 2

        slide_x = int(self.s(60) * (1.0 - t))
        left_x = self.s(24) - slide_x
        self._draw_left_panel(left_x, cy - panel_h // 2, panel_w, panel_h, int(255 * t))

        right_x = self.render_w // 2 + self.s(24) + slide_x
        self._draw_right_panel(right_x, cy - panel_h // 2, panel_w, panel_h, int(255 * t), frame)

    def _draw_left_panel(self, x: float, y: float, w: float, h: float, alpha: int) -> None:
        import skia
        rect = skia.Rect.MakeXYWH(x, y, w, h)
        paint = skia.Paint(AntiAlias=True)
        paint.setColor(skia.Color(
            min(255, self._accent[0] // 8 + self._card[0]),
            min(255, self._accent[1] // 8 + self._card[1]),
            min(255, self._accent[2] // 8 + self._card[2]),
            alpha,
        ))
        self.canvas.drawRoundRect(rect, self.s(16), self.s(16), paint)

        p2 = skia.Paint(AntiAlias=True)
        p2.setColor(skia.Color(self._accent[0], self._accent[1], self._accent[2], alpha // 2))
        p2.setStyle(skia.Paint.kStroke_Style)
        p2.setStrokeWidth(self.s(2))
        self.canvas.drawRoundRect(rect, self.s(16), self.s(16), p2)

        cx = x + w * 0.5
        cy = y + h * 0.5
        p_val = skia.Paint(Color=skia.Color(self._white[0], self._white[1], self._white[2], alpha))
        val_y = cy - (self.s(24) if self._left_lbl else 0.0)
        ds(self.canvas, self._font_val, self._left_val, cx, val_y, p_val, anchor="center")

        if self._left_lbl:
            p_lbl = skia.Paint(Color=skia.Color(self._muted[0], self._muted[1], self._muted[2], alpha))
            lines = wrap_text(self._font_lbl, self._left_lbl, w - self.s(48))
            stride = line_height(self._font_lbl, 1.25)
            lbl_y0 = cy + self.s(66)
            for li, line in enumerate(lines):
                ds(self.canvas, self._font_lbl, line, cx, lbl_y0 + li * stride, p_lbl, anchor="center")

    def _draw_right_panel(self, x: float, y: float, w: float, h: float, alpha: int, frame: int) -> None:
        import skia
        rect = skia.Rect.MakeXYWH(x, y, w, h)
        paint = skia.Paint(AntiAlias=True)
        paint.setColor(skia.Color(self._card[0], self._card[1], self._card[2], alpha))
        self.canvas.drawRoundRect(rect, self.s(16), self.s(16), paint)

        p2 = skia.Paint(AntiAlias=True)
        p2.setColor(skia.Color(self._border[0], self._border[1], self._border[2], alpha // 2))
        p2.setStyle(skia.Paint.kStroke_Style)
        p2.setStrokeWidth(self.s(1))
        self.canvas.drawRoundRect(rect, self.s(16), self.s(16), p2)

        pad = self.s(40)
        tx = x + pad
        ty = y + pad
        max_w = max(self.s(80), w - pad * 2)

        if self._tag:
            tp = skia.Paint(Color=skia.Color(self._accent[0], self._accent[1], self._accent[2], alpha))
            ds(self.canvas, self._font_tag, f"[ {self._tag} ]", tx, ty, tp, anchor="topleft")
            ty += line_height(self._font_tag, 1.55)

        t_text = eio(min(1.0, max(0.0, frame - 8) / 18))
        alpha_t = int(255 * t_text)
        p_h = skia.Paint(Color=skia.Color(self._white[0], self._white[1], self._white[2], alpha_t))
        head_lines = wrap_text(self._font_head, self._headline, max_w)
        head_stride = line_height(self._font_head, 1.22)
        for li, line in enumerate(head_lines):
            ds(self.canvas, self._font_head, line, tx, ty + li * head_stride, p_h, anchor="topleft")
        ty += max(1, len(head_lines)) * head_stride + self.s(16)

        if self._body:
            appear = 16
            if frame >= appear:
                t_b = eio(min(1.0, (frame - appear) / 18))
                ab = int(220 * t_b)
                p_b = skia.Paint(Color=skia.Color(self._body_c[0], self._body_c[1], self._body_c[2], ab))
                body_lines = wrap_text(self._font_body, self._body, max_w)
                body_stride = line_height(self._font_body, 1.32)
                for li, line in enumerate(body_lines):
                    ds(self.canvas, self._font_body, line, tx, ty + li * body_stride, p_b, anchor="topleft")
