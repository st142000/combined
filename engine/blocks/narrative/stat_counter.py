"""
Block: StatCounterReveal
Animated counter that counts from 0 to a target number with accent glow on digits.
Ideal for data-driven hooks: "142,000 decisions per second".
"""
from __future__ import annotations

from engine.blocks import BlockSpec, register_block
from engine.blocks._helpers import ds, eio, eout_expo, init_block_scene
from engine.scene.scene import GameScene

__all__ = ["StatCounterReveal"]


@register_block
class StatCounterReveal(GameScene):
    """
    Counts a large number from count_from → count_to with eased acceleration,
    then holds. Displays formatted number + unit label below.

    BlockSpec.text slots:
        "stat"   — optional final display override (e.g. "142,000+") when count finishes
        "label"  — descriptor line below (e.g. "Decisions per second")
        "prefix" — optional prefix before number (e.g. "$", "+")
        "suffix" — optional suffix after number (e.g. "%", "x")

    BlockSpec.extras:
        "count_from"      (int,   default 0)
        "count_to"        (int,   default 1000)
        "count_frames"    (int,   default 60) — frames to animate count
        "separator"       (str,   default ",") — thousands separator
        "accent_key"      (str,   default "ACCENT")
    """

    @classmethod
    def from_spec(cls, spec: BlockSpec, **scene_kwargs) -> "StatCounterReveal":
        return init_block_scene(cls, spec, **scene_kwargs)

    def setup(self) -> None:
        self._do_setup()

    def _do_setup(self) -> None:
        spec = self._spec
        self._stat     = spec.txt("stat", "")
        self._label    = spec.txt("label", "")
        self._prefix   = spec.txt("prefix", "")
        self._suffix   = spec.txt("suffix", "")
        self._from     = int(spec.ext("count_from", 0))
        self._to       = int(spec.ext("count_to", 1000))
        self._dur      = max(1, int(spec.ext("count_frames", 60)))
        self._sep      = str(spec.ext("separator", ","))
        self._akey     = str(spec.ext("accent_key", "ACCENT"))

        self._font_num   = self.get_font("Inter_24pt-Bold.ttf", 120)
        self._font_label = self.get_font("Inter_24pt-Regular.ttf", 38)

        self._accent  = spec.color(self._akey, (0, 229, 255))
        self._white   = spec.color("WHITE", (255, 255, 255))
        self._muted   = spec.color("MUTED", (138, 160, 194))
        self._setup_done = True

    def draw(self, frame: int) -> None:
        if not self._setup_done:
            self._do_setup()
        self.clear()

        t_count = eout_expo(min(1.0, frame / float(self._dur)))
        current = self._from + (self._to - self._from) * t_count
        display = int(round(current))

        if t_count >= 1.0 and self._stat:
            num_str = f"{self._prefix}{self._stat}{self._suffix}"
        else:
            formatted = f"{display:,d}".replace(",", self._sep)
            num_str = f"{self._prefix}{formatted}{self._suffix}"

        cx = self.render_w // 2
        cy = self.render_h // 2 - self.s(28)

        self._draw_number(num_str, cx, cy, frame)
        self._draw_accent_rule(frame)
        self._draw_label(frame)

    def _draw_number(self, num_str: str, cx: int, cy: int, frame: int) -> None:
        import skia
        t_in = eio(min(1.0, frame / 12))
        alpha = int(255 * t_in)
        w = self._font_num.measure(num_str)[0]
        paint_glow = skia.Paint(Color=skia.Color(
            self._accent[0], self._accent[1], self._accent[2], int(75 * t_in)
        ))
        ds(self.canvas, self._font_num, num_str, cx - w * 0.5 + self.s(2), cy + self.s(2), paint_glow, anchor="baseline")

        paint = skia.Paint(Color=skia.Color(
            self._white[0], self._white[1], self._white[2], alpha
        ))
        ds(self.canvas, self._font_num, num_str, cx - w * 0.5, cy, paint, anchor="baseline")

    def _draw_label(self, frame: int) -> None:
        import skia
        if not self._label:
            return
        appear = self._dur + 6
        if frame < appear:
            return
        t = eio(min(1.0, (frame - appear) / 18))
        alpha = int(220 * t)
        cx = self.render_w // 2
        cy = self.render_h // 2 + self.s(82)
        paint = skia.Paint(Color=skia.Color(
            self._muted[0], self._muted[1], self._muted[2], alpha
        ))
        w = self._font_label.measure(self._label)[0]
        ds(self.canvas, self._font_label, self._label, cx - w * 0.5, cy, paint, anchor="baseline")

    def _draw_accent_rule(self, frame: int) -> None:
        import skia
        appear = self._dur
        if frame < appear:
            return
        t = min(1.0, (frame - appear) / 14)
        cx = self.render_w // 2
        cy = self.render_h // 2 + self.s(20)
        half = self.s(80) * t
        for i, (alpha, width, blur) in enumerate([
            (60, self.s(8), self.s(6.0)),
            (160, self.s(4), self.s(1.5)),
            (255, self.s(2), 0.0),
        ]):
            paint = skia.Paint(AntiAlias=True)
            r, g, b = self._accent if i < 2 else (255, 255, 255)
            paint.setColor(skia.Color(r, g, b, alpha))
            paint.setStrokeWidth(width)
            paint.setStyle(skia.Paint.kStroke_Style)
            if blur > 0:
                paint.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(blur)))
            self.canvas.drawLine(cx - half, cy, cx + half, cy, paint)
