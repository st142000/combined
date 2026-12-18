"""
Block: ThreeStepCascade
Three horizontal step cards that cascade in with staggered delay.
Icons (Unicode glyphs or number circles) + headline + body for each step.
Use for "How it works", "Three reasons why", process flows.
"""
from __future__ import annotations

from engine.blocks import BlockSpec, register_block
from engine.blocks._helpers import ds, eio, eout, init_block_scene, line_height, wrap_text
from engine.scene.scene import GameScene

__all__ = ["ThreeStepCascade"]


@register_block
class ThreeStepCascade(GameScene):
    """
    Three cards cascade in with stagger, each with number badge + heading + body.

    BlockSpec.text slots:
        "title"        — optional section title above cards
        "step1_head"   — step 1 heading
        "step1_body"   — step 1 body text
        "step2_head"   — step 2 heading
        "step2_body"   — step 2 body text
        "step3_head"   — step 3 heading
        "step3_body"   — step 3 body text
        "step1_icon"   — optional emoji/glyph (default "01")
        "step2_icon"   — optional emoji/glyph (default "02")
        "step3_icon"   — optional emoji/glyph (default "03")

    BlockSpec.extras:
        "stagger_frames" (int, default 10) — delay between each card appearing
        "card_appear_dur" (int, default 20) — frames for each card's enter animation
    """

    @classmethod
    def from_spec(cls, spec: BlockSpec, **scene_kwargs) -> "ThreeStepCascade":
        return init_block_scene(cls, spec, **scene_kwargs)

    def setup(self) -> None:
        self._do_setup()

    def _do_setup(self) -> None:
        spec = self._spec
        self._title    = spec.txt("title", "")
        self._steps = [
            (spec.txt(f"step{i}_icon", f"0{i}"),
             spec.txt(f"step{i}_head", f"Step {i}"),
             spec.txt(f"step{i}_body", ""))
            for i in range(1, 4)
        ]
        self._stagger  = int(spec.ext("stagger_frames", 10))
        self._dur      = max(1, int(spec.ext("card_appear_dur", 20)))

        self._font_title = self.get_font("Inter_24pt-Bold.ttf", 36)
        self._font_num   = self.get_font("Inter_24pt-Bold.ttf", 28)
        self._font_head  = self.get_font("Inter_24pt-Bold.ttf", 32)
        self._font_body  = self.get_font("Inter_24pt-Regular.ttf", 24)

        self._accent  = spec.color("ACCENT", (0, 229, 255))
        self._white   = spec.color("WHITE", (255, 255, 255))
        self._body_c  = spec.color("TEXT_BODY", (212, 224, 244))
        self._muted   = spec.color("MUTED", (138, 160, 194))
        self._card    = spec.color("CARD", (12, 18, 34))
        self._border  = spec.color("BORDER", (28, 40, 68))
        self._setup_done = True

    def draw(self, frame: int) -> None:
        if not self._setup_done:
            self._do_setup()
        self.clear()
        card_w = self.s(520)
        card_h = self.s(280)
        gap    = self.s(32)
        total_w = 3 * card_w + 2 * gap
        start_x = self.render_w // 2 - total_w // 2
        cy = self.render_h // 2 + (self.s(40) if self._title else 0)
        card_top_base = cy - card_h * 0.5
        if self._title:
            self._draw_title(frame, card_top_base - self.s(42))

        for i, (icon, head, body) in enumerate(self._steps):
            appear = i * self._stagger
            t = eout(min(1.0, max(0.0, frame - appear) / float(self._dur)))
            alpha = int(255 * t)
            if alpha <= 0:
                continue
            x = start_x + i * (card_w + gap)
            slide_y = self.s(30) * (1.0 - t)
            card_y = card_top_base + slide_y
            self._draw_card(x, card_y, card_w, card_h, alpha)
            self._draw_badge(icon, x + self.s(28), card_y + self.s(48), alpha)
            self._draw_step_text(head, body, x + self.s(28), card_y + self.s(112), card_w - self.s(56), alpha)

    def _draw_card(self, x: float, y: float, w: float, h: float, alpha: int) -> None:
        import skia
        rect = skia.Rect.MakeXYWH(x, y, w, h)
        paint = skia.Paint(AntiAlias=True)
        paint.setColor(skia.Color(self._card[0], self._card[1], self._card[2], alpha))
        self.canvas.drawRoundRect(rect, self.s(14), self.s(14), paint)
        paint2 = skia.Paint(AntiAlias=True)
        paint2.setColor(skia.Color(self._border[0], self._border[1], self._border[2], alpha))
        paint2.setStyle(skia.Paint.kStroke_Style)
        paint2.setStrokeWidth(self.s(1))
        self.canvas.drawRoundRect(rect, self.s(14), self.s(14), paint2)

    def _draw_badge(self, text: str, x: float, cy_badge: float, alpha: int) -> None:
        import skia
        r = self.s(26)
        paint = skia.Paint(AntiAlias=True)
        paint.setColor(skia.Color(self._accent[0], self._accent[1], self._accent[2], int(alpha * 0.18)))
        self.canvas.drawCircle(x + r, cy_badge, r, paint)
        paint2 = skia.Paint(Color=skia.Color(
            self._accent[0], self._accent[1], self._accent[2], alpha
        ))
        ds(self.canvas, self._font_num, text, x + r, cy_badge, paint2, anchor="center")

    def _draw_step_text(self, head: str, body: str, x: float, y: float, max_w: float, alpha: int) -> None:
        import skia
        paint_h = skia.Paint(Color=skia.Color(
            self._white[0], self._white[1], self._white[2], alpha
        ))
        head_lines = wrap_text(self._font_head, head, max_w)
        head_stride = line_height(self._font_head, 1.2)
        for li, line in enumerate(head_lines):
            ds(self.canvas, self._font_head, line, x, y + li * head_stride, paint_h, anchor="topleft")
        if body:
            paint_b = skia.Paint(Color=skia.Color(
                self._body_c[0], self._body_c[1], self._body_c[2], alpha
            ))
            body_y = y + max(1, len(head_lines)) * head_stride + self.s(8)
            body_lines = wrap_text(self._font_body, body, max_w)
            body_stride = line_height(self._font_body, 1.32)
            for li, line in enumerate(body_lines):
                ds(self.canvas, self._font_body, line, x, body_y + li * body_stride, paint_b, anchor="topleft")

    def _draw_title(self, frame: int, cy: float) -> None:
        import skia
        t = eio(min(1.0, frame / 16))
        alpha = int(255 * t)
        cx = self.render_w // 2
        paint = skia.Paint(Color=skia.Color(
            self._white[0], self._white[1], self._white[2], alpha
        ))
        w = self._font_title.measure(self._title)[0]
        ds(self.canvas, self._font_title, self._title, cx - w * 0.5, cy, paint, anchor="baseline")
