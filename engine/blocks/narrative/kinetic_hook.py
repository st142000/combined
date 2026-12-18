"""
Block: KineticHookTakeover
Full-screen kinetic typography hook — first 3 seconds must be visually arresting.
Large headline word-by-word cascade with accent underline reveal and glow burst.
60-30-10: BG void fills 60%, card surface ~30%, accent glow 10%.
4-tier luminous synthesis on accent underline stroke.
"""
from __future__ import annotations

from engine.blocks import BlockSpec, register_block
from engine.blocks._helpers import ds, eio, eout, init_block_scene, line_height, wrap_text
from engine.scene.scene import GameScene

__all__ = ["KineticHookTakeover"]


@register_block
class KineticHookTakeover(GameScene):
    """
    Full-canvas kinetic hook: headline words cascade in one-by-one with
    glowing accent underline. Ideal as the first beat of any video.

    BlockSpec.text slots:
        "headline"  — main hook text (up to 8 words)
        "subline"   — optional smaller line below (optional)

    BlockSpec.extras:
        "word_delay_frames" (int, default 6) — frames between each word appearing
        "glow_color_key"    (str, default "ACCENT") — palette key for glow
    """

    @classmethod
    def from_spec(cls, spec: BlockSpec, **scene_kwargs) -> "KineticHookTakeover":
        return init_block_scene(cls, spec, **scene_kwargs)

    def setup(self) -> None:
        self._spec_setup()

    def _spec_setup(self) -> None:
        spec = self._spec
        self._headline = spec.txt("headline", "What if your data could think?")
        self._subline  = spec.txt("subline", "")
        self._words    = self._headline.split()
        self._wdelay   = max(1, int(spec.ext("word_delay_frames", 6)))
        self._gckey    = spec.ext("glow_color_key", "ACCENT")

        self._font_hero  = self.get_font("Inter_24pt-Bold.ttf", 92)
        self._font_sub   = self.get_font("Inter_24pt-Regular.ttf", 36)

        self._accent     = spec.color(self._gckey, (0, 229, 255))
        self._text_main  = spec.color("WHITE", (255, 255, 255))
        self._text_body  = spec.color("TEXT_BODY", (212, 224, 244))
        self._muted      = spec.color("MUTED", (138, 160, 194))
        self._surface    = spec.color("SURFACE", (9, 13, 26))
        self._border     = spec.color("BORDER", (28, 40, 68))
        self._setup_done = True

    def draw(self, frame: int) -> None:
        if not self._setup_done:
            self._spec_setup()
        self.clear()
        self._draw_subtle_grid()
        bottom_y, max_line_w = self._draw_headline(frame)
        underline_y = bottom_y + self.s(22)
        self._draw_accent_underline(frame, underline_y, max_line_w)
        if self._subline:
            self._draw_subline(frame, underline_y + self.s(54))

    def _draw_subtle_grid(self) -> None:
        """Draw blueprint micro-grid for the BG surface (30% structural layer)."""
        import skia
        col = self._border
        paint = skia.Paint(Color=skia.Color(col[0], col[1], col[2], 45))
        canvas = self.canvas
        step = max(4.0, float(self.s(40)))
        cx, cy = self.render_w * 0.5, self.render_h * 0.5
        y = cy % step
        while y < self.render_h:
            canvas.drawLine(0.0, y, float(self.render_w), y, paint)
            y += step
        x = cx % step
        while x < self.render_w:
            canvas.drawLine(x, 0.0, x, float(self.render_h), paint)
            x += step

    def _draw_headline(self, frame: int) -> tuple[float, float]:
        """Draw wrapped headline words with upward slide-in, returning (last_baseline_y, max_line_w)."""
        import skia
        cx = self.render_w * 0.5
        max_w = self.render_w * 0.86
        lines = wrap_text(self._font_hero, self._headline, max_w) or [""]
        stride = line_height(self._font_hero, 1.15)
        first_base_y = self.render_h * 0.5 - self.s(40) - (len(lines) - 1) * stride * 0.45

        max_line_w = 0.0
        global_word_idx = 0
        space_w = self._font_hero.measure(" ")[0]
        last_base_y = first_base_y

        for li, line in enumerate(lines):
            words = line.split()
            if not words:
                continue
            word_ws = [self._font_hero.measure(w)[0] for w in words]
            total_w = sum(word_ws) + space_w * max(0, len(words) - 1)
            max_line_w = max(max_line_w, total_w)
            x = cx - total_w * 0.5
            base_y = first_base_y + li * stride
            last_base_y = base_y

            for wi, word in enumerate(words):
                appear_frame = global_word_idx * self._wdelay
                lead = 4 if global_word_idx == 0 else 0
                global_word_idx += 1
                if frame < appear_frame:
                    x += word_ws[wi] + space_w
                    continue
                t = eout(min(1.0, (frame + lead - appear_frame) / max(1, self._wdelay * 2)))
                alpha = int(255 * t)
                slide_y = self.s(28) * (1.0 - t)
                paint = skia.Paint(Color=skia.Color(
                    self._text_main[0], self._text_main[1], self._text_main[2], alpha
                ))
                ds(self.canvas, self._font_hero, word, x, base_y + slide_y, paint, anchor="baseline")
                x += word_ws[wi] + space_w

        return last_base_y, max(max_line_w, self.s(120))

    def _draw_subline(self, frame: int, first_base_y: float) -> None:
        """Draw wrapped subtitle below the underline with delayed fade-in."""
        import skia
        appear_frame = max(1, len(self._words)) * self._wdelay + 8
        if frame < appear_frame:
            return
        t = eio(min(1.0, (frame - appear_frame) / 20))
        alpha = int(220 * t)
        cx = self.render_w * 0.5
        paint = skia.Paint(Color=skia.Color(
            self._text_body[0], self._text_body[1], self._text_body[2], alpha
        ))
        lines = wrap_text(self._font_sub, self._subline, self.render_w * 0.80)
        stride = line_height(self._font_sub, 1.30)
        for li, line in enumerate(lines):
            w = self._font_sub.measure(line)[0]
            ds(self.canvas, self._font_sub, line, cx - w * 0.5, first_base_y + li * stride, paint, anchor="baseline")

    def _draw_accent_underline(self, frame: int, y: float, total_w: float) -> None:
        """
        4-tier luminous underline: Bloom → Aura → Core → Centerline.
        Anchors visual focus immediately on frame 0 and expands outward with headline cadence.
        """
        import skia
        span = max(18, len(self._words) * self._wdelay + 12)
        t = eout(min(1.0, (frame + 3) / span))
        cx = self.render_w * 0.5
        half = (total_w * 0.5) * (0.20 + 0.80 * t)

        tiers = [
            (90,  self.s(14), self.s(8.0)),
            (180, self.s(7),  self.s(2.5)),
            (255, self.s(3),  0.0),
            (245, self.s(1),  0.0),
        ]
        for i, (alpha, width, blur) in enumerate(tiers):
            r, g, b = self._accent if i < 3 else (255, 255, 255)
            paint = skia.Paint(AntiAlias=True)
            paint.setColor(skia.Color(r, g, b, alpha))
            paint.setStrokeWidth(width)
            paint.setStyle(skia.Paint.kStroke_Style)
            if blur > 0:
                paint.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(blur)))
            self.canvas.drawLine(cx - half, y, cx + half, y, paint)
