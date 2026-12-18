"""
Block: AnimatedPieReveal
Animated donut/pie chart that sweeps arcs from 0 to target.
Segments reveal one-by-one with labels. Use for market share, budget split, etc.
"""
from __future__ import annotations

import math
from engine.blocks import BlockSpec, register_block
from engine.blocks._helpers import ds, eio, eout, init_block_scene
from engine.scene.scene import GameScene

__all__ = ["AnimatedPieReveal"]


@register_block
class AnimatedPieReveal(GameScene):
    """
    Donut/pie chart with animated arc sweeps and labelled segments.

    BlockSpec.text slots:
        "title"       — optional chart title
        "labelN"      — segment N label (N = 1..6)

    BlockSpec.extras:
        "values"       (list[float]) — segment values (auto-normalised to 100%)
        "seg_count"    (int, default 4)
        "donut"        (bool, default True) — hollow centre
        "sweep_frames" (int, default 60)
        "seg_colors"   (list[str]) — palette keys per segment
        "accent_key"   (str, default "ACCENT")
        "center_text"  (str) — text shown in donut hole
    """

    @classmethod
    def from_spec(cls, spec: BlockSpec, **scene_kwargs) -> "AnimatedPieReveal":
        return init_block_scene(cls, spec, **scene_kwargs)

    def setup(self) -> None:
        self._do_setup()

    def _do_setup(self) -> None:
        spec = self._spec
        self._title      = spec.txt("title", "")
        raw_vals         = spec.ext("values", [40, 25, 20, 15])
        n                = max(1, int(spec.ext("seg_count", len(raw_vals))))
        self._values     = [max(0.0, float(v)) for v in raw_vals[:n]]
        total            = sum(self._values) or 1.0
        self._fracs      = [v / total for v in self._values]
        self._labels     = [spec.txt(f"label{i+1}", f"Seg {i+1}") for i in range(n)]
        self._donut      = bool(spec.ext("donut", True))
        self._sweep      = max(1, int(spec.ext("sweep_frames", 60)))
        self._akey       = str(spec.ext("accent_key", "ACCENT"))
        self._ckeys      = spec.ext("seg_colors", ["ACCENT", "SECONDARY", "TERTIARY", "GOLD"])
        self._center_txt = str(spec.ext("center_text", ""))

        self._font_title  = self.get_font("Inter_24pt-Bold.ttf", 34)
        self._font_label  = self.get_font("Inter_24pt-Regular.ttf", 24)
        self._font_center = self.get_font("Inter_24pt-Bold.ttf", 44)
        self._font_pct    = self.get_font("Inter_24pt-Bold.ttf", 22)

        _fallbacks = [
            (0, 229, 255), (56, 102, 255), (160, 85, 255),
            (255, 204, 51), (255, 60, 125), (52, 211, 153),
        ]
        self._colors = [
            spec.color(self._ckeys[i], _fallbacks[i % len(_fallbacks)])
            if i < len(self._ckeys) else _fallbacks[i % len(_fallbacks)]
            for i in range(n)
        ]
        self._white = spec.color("WHITE", (255, 255, 255))
        self._muted = spec.color("MUTED", (138, 160, 194))
        self._setup_done = True

    def _pie_geometry(self) -> tuple[float, float, float]:
        cx = self.render_w * 0.36
        cy = self.render_h * (0.53 if self._title else 0.50)
        r  = min(self.render_w, self.render_h) * 0.27
        return cx, cy, r

    def draw(self, frame: int) -> None:
        if not self._setup_done:
            self._do_setup()
        self.clear()
        if self._title:
            self._draw_title(frame)
        self._draw_pie(frame)
        self._draw_legend(frame)
        if self._donut and self._center_txt:
            self._draw_center(frame)

    def _draw_title(self, frame: int) -> None:
        import skia
        t = eio(min(1.0, frame / 14))
        p = skia.Paint(Color=skia.Color(self._white[0], self._white[1], self._white[2], int(255 * t)))
        cx = self.render_w // 2
        w = self._font_title.measure(self._title)[0]
        ds(self.canvas, self._font_title, self._title, cx - w * 0.5, self.s(80), p, anchor="baseline")

    def _draw_pie(self, frame: int) -> None:
        import skia
        cx, cy, r = self._pie_geometry()
        inner_r = r * 0.52 if self._donut else 0.0

        t_global = eout(min(1.0, frame / float(self._sweep)))
        total_angle = 360.0 * t_global

        angle_offset = -90.0
        for i, frac in enumerate(self._fracs):
            seg_angle = frac * 360.0
            swept = min(seg_angle, max(0.0, total_angle - sum(f * 360.0 for f in self._fracs[:i])))
            if swept <= 0.0:
                continue
            col = self._colors[i % len(self._colors)]
            for ga, gr in [(50, self.s(10.0)), (200, 0.0)]:
                p = skia.Paint(AntiAlias=True)
                p.setColor(skia.Color(col[0], col[1], col[2], ga))
                if gr > 0:
                    p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(gr)))
                p.setStyle(skia.Paint.kFill_Style)
                self._draw_arc_segment(cx, cy, r, inner_r, angle_offset, swept, p)
            angle_offset += seg_angle

    def _draw_arc_segment(
        self, cx: float, cy: float, r: float, inner_r: float,
        start_deg: float, sweep_deg: float, paint,
    ) -> None:
        import skia
        if sweep_deg >= 359.95:
            path = skia.Path()
            path.setFillType(skia.PathFillType.kEvenOdd)
            path.addCircle(cx, cy, r)
            if inner_r > 0:
                path.addCircle(cx, cy, inner_r)
            self.canvas.drawPath(path, paint)
            return

        sweep = min(359.95, sweep_deg)
        path = skia.Path()
        oval = skia.Rect.MakeLTRB(cx - r, cy - r, cx + r, cy + r)
        start_rad = math.radians(start_deg)
        end_rad   = math.radians(start_deg + sweep)

        path.moveTo(cx + r * math.cos(start_rad), cy + r * math.sin(start_rad))
        path.arcTo(oval, start_deg, sweep, False)

        if inner_r > 0:
            path.lineTo(cx + inner_r * math.cos(end_rad), cy + inner_r * math.sin(end_rad))
            inner_oval = skia.Rect.MakeLTRB(cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r)
            path.arcTo(inner_oval, start_deg + sweep, -sweep, False)
        else:
            path.lineTo(cx, cy)
        path.close()
        self.canvas.drawPath(path, paint)

    def _draw_legend(self, frame: int) -> None:
        import skia
        appear = self._sweep + 4
        t = eio(min(1.0, max(0.0, frame - appear) / 18))
        if t <= 0:
            return
        cx, cy, r = self._pie_geometry()
        x0 = cx + r + self.s(72)
        stride = self.s(56)
        y0 = cy - len(self._fracs) * stride * 0.5 + stride * 0.5
        for i, (label, frac) in enumerate(zip(self._labels, self._fracs)):
            col = self._colors[i % len(self._colors)]
            y = y0 + i * stride
            dp = skia.Paint(Color=skia.Color(col[0], col[1], col[2], int(255 * t)), AntiAlias=True)
            self.canvas.drawCircle(x0 + self.s(10), y, self.s(8), dp)
            lp = skia.Paint(Color=skia.Color(self._white[0], self._white[1], self._white[2], int(220 * t)))
            ds(self.canvas, self._font_label, label, x0 + self.s(28), y - self.s(8), lp, anchor="midleft")
            pct_str = f"{frac * 100:.0f}%"
            pp = skia.Paint(Color=skia.Color(col[0], col[1], col[2], int(200 * t)))
            ds(self.canvas, self._font_pct, pct_str, x0 + self.s(28), y + self.s(18), pp, anchor="midleft")

    def _draw_center(self, frame: int) -> None:
        import skia
        appear = self._sweep // 2
        t = eio(min(1.0, max(0.0, frame - appear) / 16))
        alpha = int(255 * t)
        cx, cy, _ = self._pie_geometry()
        p = skia.Paint(Color=skia.Color(self._white[0], self._white[1], self._white[2], alpha))
        ds(self.canvas, self._font_center, self._center_txt, cx, cy, p, anchor="center")
