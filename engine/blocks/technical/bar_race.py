"""
Block: AnimatedBarRace
Horizontal bar chart that animates bars growing from 0 to their target values.
Supports up to 8 bars. Use for rankings, comparisons, market-share reveals.
"""
from __future__ import annotations

from engine.blocks import BlockSpec, register_block
from engine.blocks._helpers import ds, eio, eout, init_block_scene
from engine.scene.scene import GameScene

__all__ = ["AnimatedBarRace"]


def _format_bar_value(value: float, unit: str) -> str:
    """Format numeric bar value cleanly across integers and small fractional quantities."""
    if abs(value - round(value)) < 1e-6:
        num = f"{int(round(value)):,d}"
    elif abs(value) < 1.0:
        num = f"{value:.2f}".rstrip("0").rstrip(".") or "0"
    else:
        num = f"{value:,.1f}"
    return f"{num}{unit}"


@register_block
class AnimatedBarRace(GameScene):
    """
    Animates horizontal bars from 0 to target values with stagger.

    BlockSpec.text slots:
        "title"       — chart title
        "labelN"      — bar N label (N = 1..8)
        "unitN"       — optional value unit suffix (e.g. "M", "%", "k")

    BlockSpec.extras:
        "values"          (list[float]) — bar target values, max 8
        "max_value"       (float) — axis max (default: max of values)
        "bar_count"       (int, default 5)
        "grow_frames"     (int, default 50)
        "stagger_frames"  (int, default 4)
        "highlight_idx"   (int, default 0) — which bar uses accent color
        "accent_key"      (str, default "ACCENT")
        "bar_colors"      (list[str]) — palette key per bar (optional)
    """

    @classmethod
    def from_spec(cls, spec: BlockSpec, **scene_kwargs) -> "AnimatedBarRace":
        return init_block_scene(cls, spec, **scene_kwargs)

    def setup(self) -> None:
        self._do_setup()

    def _do_setup(self) -> None:
        spec = self._spec
        self._title      = spec.txt("title", "")
        raw_vals         = spec.ext("values", [100, 80, 60, 40, 20])
        self._values     = [max(0.0, float(v)) for v in raw_vals[:8]]
        n                = max(1, int(spec.ext("bar_count", len(self._values) or 1)))
        self._values     = self._values[:n]
        self._n          = n
        self._max_v      = max(1e-6, float(spec.ext("max_value", max(self._values) if self._values else 1.0)))
        self._grow       = max(1, int(spec.ext("grow_frames", 50)))
        self._stagger    = max(1, int(spec.ext("stagger_frames", 4)))
        self._hl         = int(spec.ext("highlight_idx", 0))
        self._akey       = str(spec.ext("accent_key", "ACCENT"))
        self._bar_ckeys  = spec.ext("bar_colors", [])

        self._labels = [spec.txt(f"label{i+1}", f"Item {i+1}") for i in range(n)]
        self._units  = [spec.txt(f"unit{i+1}", "") for i in range(n)]

        self._font_title  = self.get_font("Inter_24pt-Bold.ttf", 34)
        self._font_label  = self.get_font("Inter_24pt-Bold.ttf", 26)
        self._font_val    = self.get_font("Inter_24pt-Bold.ttf", 26)

        self._accent    = spec.color(self._akey, (0, 229, 255))
        self._secondary = spec.color("SECONDARY", (56, 102, 255))
        self._white     = spec.color("WHITE", (255, 255, 255))
        self._muted     = spec.color("MUTED", (138, 160, 194))
        self._border    = spec.color("BORDER", (28, 40, 68))
        self._setup_done = True

    def _bar_color(self, i: int) -> tuple:
        if self._bar_ckeys and i < len(self._bar_ckeys):
            return self._spec.color(self._bar_ckeys[i], self._secondary)
        return self._accent if i == self._hl else self._secondary

    def draw(self, frame: int) -> None:
        if not self._setup_done:
            self._do_setup()
        self.clear()
        if self._title:
            self._draw_title(frame)
        self._draw_bars(frame)

    def _draw_title(self, frame: int) -> None:
        import skia
        t = eio(min(1.0, frame / 14))
        paint = skia.Paint(Color=skia.Color(
            self._white[0], self._white[1], self._white[2], int(255 * t)
        ))
        cx = self.render_w // 2
        w = self._font_title.measure(self._title)[0]
        ds(self.canvas, self._font_title, self._title, cx - w * 0.5, self.s(80), paint, anchor="baseline")

    def _draw_bars(self, frame: int) -> None:
        import skia
        bar_h = self.s(54)
        gap   = self.s(18)
        label_w = self.s(220)
        x0 = label_w + self.s(60)
        right_margin = self.s(220)
        bar_max_w = max(self.s(120), self.render_w - x0 - right_margin)
        total_h = self._n * (bar_h + gap) - gap
        y0 = self.render_h // 2 - total_h // 2 + (self.s(40) if self._title else 0)

        for i in range(self._n):
            appear = i * self._stagger
            t_grow = eout(min(1.0, max(0.0, frame - appear) / float(self._grow)))
            t_alpha = eio(min(1.0, max(0.0, frame - appear) / 12))
            alpha = int(255 * t_alpha)
            if alpha == 0:
                continue

            y = y0 + i * (bar_h + gap)
            mid_y = y + bar_h * 0.5
            value = self._values[i] if i < len(self._values) else 0.0
            ratio = min(1.0, max(0.0, value / max(1e-6, self._max_v)))
            bar_w = int(bar_max_w * ratio * t_grow)
            col = self._bar_color(i)

            tp = skia.Paint(AntiAlias=True)
            tp.setColor(skia.Color(self._border[0], self._border[1], self._border[2], alpha // 3))
            self.canvas.drawRoundRect(
                skia.Rect.MakeXYWH(x0, y, bar_max_w, bar_h), self.s(6), self.s(6), tp
            )

            if bar_w > 2:
                for tier_a, blur in [(50, self.s(8.0)), (200, 0.0)]:
                    bp = skia.Paint(AntiAlias=True)
                    bp.setColor(skia.Color(col[0], col[1], col[2], int(alpha * tier_a / 255)))
                    if blur > 0:
                        bp.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(blur)))
                    self.canvas.drawRoundRect(
                        skia.Rect.MakeXYWH(x0, y, bar_w, bar_h), self.s(6), self.s(6), bp
                    )

            lp = skia.Paint(Color=skia.Color(self._white[0], self._white[1], self._white[2], alpha))
            ds(self.canvas, self._font_label, self._labels[i], x0 - self.s(16), mid_y, lp, anchor="midright")

            if t_grow > 0.9:
                val_str = _format_bar_value(value, self._units[i])
                vp = skia.Paint(Color=skia.Color(col[0], col[1], col[2], alpha))
                ds(self.canvas, self._font_val, val_str, x0 + bar_w + self.s(14), mid_y, vp, anchor="midleft")
