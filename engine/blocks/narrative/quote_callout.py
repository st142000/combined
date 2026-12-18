"""
Block: QuoteCallout
Styled pull-quote block with animated quotation mark, speaker attribution line,
and left accent bar. Use for testimonials, expert citations, key statements.
"""
from __future__ import annotations

from engine.blocks import BlockSpec, register_block
from engine.blocks._helpers import ds, eio, init_block_scene, line_height, wrap_text
from engine.scene.scene import GameScene

__all__ = ["QuoteCallout"]


@register_block
class QuoteCallout(GameScene):
    """
    Animated pull-quote with large quotation mark glyph, body text, and speaker.

    BlockSpec.text slots:
        "quote"       — the quote body
        "speaker"     — attribution (name, title)
        "source"      — optional source/publication

    BlockSpec.extras:
        "accent_key"  (str, default "ACCENT")
        "bar_width"   (int, default 6) — left accent bar thickness in logical px
    """

    @classmethod
    def from_spec(cls, spec: BlockSpec, **scene_kwargs) -> "QuoteCallout":
        return init_block_scene(cls, spec, **scene_kwargs)

    def setup(self) -> None:
        self._do_setup()

    def _do_setup(self) -> None:
        spec = self._spec
        self._quote    = spec.txt("quote", "Great design is invisible.")
        self._speaker  = spec.txt("speaker", "")
        self._source   = spec.txt("source", "")
        self._akey     = str(spec.ext("accent_key", "ACCENT"))
        self._bar_w    = int(spec.ext("bar_width", 6))

        self._font_quote  = self.get_font("Inter_24pt-Bold.ttf", 46)
        self._font_qmark  = self.get_font("Inter_24pt-Bold.ttf", 120)
        self._font_attr   = self.get_font("Inter_24pt-Regular.ttf", 28)

        self._accent  = spec.color(self._akey, (0, 229, 255))
        self._white   = spec.color("WHITE", (255, 255, 255))
        self._body    = spec.color("TEXT_BODY", (212, 224, 244))
        self._muted   = spec.color("MUTED", (138, 160, 194))
        self._card    = spec.color("CARD", (12, 18, 34))
        self._border  = spec.color("BORDER", (28, 40, 68))
        self._setup_done = True

    def draw(self, frame: int) -> None:
        if not self._setup_done:
            self._do_setup()
        self.clear()
        quote_lines = wrap_text(self._font_quote, self._quote, self.s(820)) or [""]
        stride = line_height(self._font_quote, 1.25)
        card_h = max(self.s(340), int(self.s(180) + len(quote_lines) * stride))
        self._draw_card(frame, card_h)
        self._draw_qmark(frame, card_h)
        bottom_quote_y = self._draw_quote(frame, quote_lines, stride)
        self._draw_attribution(frame, bottom_quote_y + self.s(54))

    def _draw_card(self, frame: int, card_h: float) -> None:
        import skia
        t = eio(min(1.0, frame / 20))
        alpha = int(220 * t)
        cx, cy = self.render_w // 2, self.render_h // 2
        w, h = self.s(960), card_h
        rect = skia.Rect.MakeXYWH(cx - w * 0.5, cy - h * 0.5, w, h)

        paint = skia.Paint(AntiAlias=True)
        paint.setColor(skia.Color(self._card[0], self._card[1], self._card[2], alpha))
        self.canvas.drawRoundRect(rect, self.s(16), self.s(16), paint)

        paint2 = skia.Paint(AntiAlias=True)
        paint2.setColor(skia.Color(self._border[0], self._border[1], self._border[2], alpha))
        paint2.setStyle(skia.Paint.kStroke_Style)
        paint2.setStrokeWidth(self.s(1))
        self.canvas.drawRoundRect(rect, self.s(16), self.s(16), paint2)

        t2 = eio(min(1.0, frame / 14))
        bar_alpha = int(255 * t2)
        bar_h = h * t2
        bar_rect = skia.Rect.MakeXYWH(
            cx - w * 0.5, cy - h * 0.5, self.s(self._bar_w), bar_h
        )
        for tier_a, blur in [(70, self.s(8.0)), (180, self.s(2.0)), (255, 0.0)]:
            bp = skia.Paint(AntiAlias=True)
            bp.setColor(skia.Color(
                self._accent[0], self._accent[1], self._accent[2],
                int(tier_a * bar_alpha / 255),
            ))
            if blur > 0:
                bp.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(blur)))
            self.canvas.drawRect(bar_rect, bp)

    def _draw_qmark(self, frame: int, card_h: float) -> None:
        import skia
        t = eio(min(1.0, max(0.0, frame - 6) / 16))
        alpha = int(60 * t)
        cx = self.render_w // 2
        cy = self.render_h // 2 - card_h * 0.5 + self.s(110)
        paint = skia.Paint(Color=skia.Color(
            self._accent[0], self._accent[1], self._accent[2], alpha
        ))
        ds(self.canvas, self._font_qmark, "\u201c", cx - self.s(415), cy, paint, anchor="baseline")

    def _draw_quote(self, frame: int, lines: list[str], stride: float) -> float:
        import skia
        t = eio(min(1.0, max(0.0, frame - 10) / 20))
        alpha = int(255 * t)
        cx = self.render_w // 2
        has_attr = bool(self._speaker or self._source)
        block_h = len(lines) * stride
        start_y = self.render_h * 0.5 - block_h * 0.5 + stride * 0.62 - (self.s(22) if has_attr else 0.0)
        paint = skia.Paint(Color=skia.Color(
            self._white[0], self._white[1], self._white[2], alpha
        ))
        last_y = start_y
        for li, line in enumerate(lines):
            y = start_y + li * stride
            last_y = y
            w = self._font_quote.measure(line)[0]
            ds(self.canvas, self._font_quote, line, cx - w * 0.5, y, paint, anchor="baseline")
        return last_y

    def _draw_attribution(self, frame: int, y: float) -> None:
        import skia
        if not self._speaker and not self._source:
            return
        appear = 20
        if frame < appear:
            return
        t = eio(min(1.0, (frame - appear) / 16))
        alpha = int(200 * t)
        cx = self.render_w // 2
        if self._speaker and self._source:
            attr = f"{self._speaker}  ·  {self._source}"
        else:
            attr = self._speaker or self._source
        paint = skia.Paint(Color=skia.Color(
            self._muted[0], self._muted[1], self._muted[2], alpha
        ))
        w = self._font_attr.measure(attr)[0]
        ds(self.canvas, self._font_attr, attr, cx - w * 0.5, y, paint, anchor="baseline")
