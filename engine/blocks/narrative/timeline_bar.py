"""
Block: TimelineProgressBar
Horizontal timeline / progress bar with labeled milestones.
Animates from left to right as the bar fills, then reveals milestone labels.
"""
from __future__ import annotations

from engine.blocks import BlockSpec, register_block
from engine.blocks._helpers import ds, eio, eout, init_block_scene
from engine.scene.scene import GameScene

__all__ = ["TimelineProgressBar"]


@register_block
class TimelineProgressBar(GameScene):
    """
    Animated horizontal timeline bar with milestone dots and labels.

    BlockSpec.text slots:
        "title"       — section title above bar
        "m1_label" … "m5_label"  — milestone labels (empty = skip)
        "m1_year"  … "m5_year"   — milestone sub-labels (e.g. year, date)

    BlockSpec.extras:
        "milestone_count" (int, default 3) — how many milestones to show
        "fill_frames"     (int, default 60) — frames to fill bar
        "accent_key"      (str, default "ACCENT")
        "active_milestone" (int, default -1) — which milestone to highlight (-1 = last reached)
    """

    @classmethod
    def from_spec(cls, spec: BlockSpec, **scene_kwargs) -> "TimelineProgressBar":
        return init_block_scene(cls, spec, **scene_kwargs)

    def setup(self) -> None:
        self._do_setup()

    def _do_setup(self) -> None:
        spec = self._spec
        self._title      = spec.txt("title", "")
        n = max(1, int(spec.ext("milestone_count", 3)))
        self._milestones = [
            (spec.txt(f"m{i}_label", f"Milestone {i}"),
             spec.txt(f"m{i}_year", ""))
            for i in range(1, n + 1)
        ]
        self._fill_frames = max(1, int(spec.ext("fill_frames", 60)))
        self._akey        = str(spec.ext("accent_key", "ACCENT"))
        self._active_m    = int(spec.ext("active_milestone", -1))

        self._font_title = self.get_font("Inter_24pt-Bold.ttf", 36)
        self._font_label = self.get_font("Inter_24pt-Bold.ttf", 26)
        self._font_year  = self.get_font("Inter_24pt-Regular.ttf", 22)

        self._accent  = spec.color(self._akey, (0, 229, 255))
        self._white   = spec.color("WHITE", (255, 255, 255))
        self._body    = spec.color("TEXT_BODY", (212, 224, 244))
        self._muted   = spec.color("MUTED", (138, 160, 194))
        self._border  = spec.color("BORDER", (28, 40, 68))
        self._setup_done = True

    def draw(self, frame: int) -> None:
        if not self._setup_done:
            self._do_setup()
        self.clear()
        if self._title:
            self._draw_title(frame)
        self._draw_bar(frame)
        self._draw_milestones(frame)

    def _draw_title(self, frame: int) -> None:
        import skia
        t = eio(min(1.0, frame / 14))
        alpha = int(255 * t)
        cx = self.render_w // 2
        cy = self.render_h // 2 - self.s(110)
        paint = skia.Paint(Color=skia.Color(
            self._white[0], self._white[1], self._white[2], alpha
        ))
        w = self._font_title.measure(self._title)[0]
        ds(self.canvas, self._font_title, self._title, cx - w * 0.5, cy, paint, anchor="baseline")

    def _draw_bar(self, frame: int) -> None:
        import skia
        bar_w = self.s(1200)
        bar_h = self.s(6)
        cx = self.render_w // 2
        cy = self.render_h // 2
        x0 = cx - bar_w // 2
        y0 = cy - bar_h // 2

        paint_track = skia.Paint(AntiAlias=True)
        paint_track.setColor(skia.Color(self._border[0], self._border[1], self._border[2], 180))
        self.canvas.drawRoundRect(
            skia.Rect.MakeXYWH(x0, y0, bar_w, bar_h), bar_h * 0.5, bar_h * 0.5, paint_track
        )

        t_fill = eio(min(1.0, frame / float(self._fill_frames)))
        fill_w = int(bar_w * t_fill)
        if fill_w > 2:
            for alpha, blur_r in [(60, self.s(8.0)), (180, self.s(2.0)), (255, 0.0)]:
                p = skia.Paint(AntiAlias=True)
                p.setColor(skia.Color(self._accent[0], self._accent[1], self._accent[2], alpha))
                if blur_r > 0:
                    p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(blur_r)))
                self.canvas.drawRoundRect(
                    skia.Rect.MakeXYWH(x0, y0, fill_w, bar_h), bar_h * 0.5, bar_h * 0.5, p
                )

    def _draw_milestones(self, frame: int) -> None:
        import skia
        n = len(self._milestones)
        if n == 0:
            return
        bar_w = self.s(1200)
        cx = self.render_w // 2
        cy = self.render_h // 2
        x0 = cx - bar_w // 2
        t_fill = eio(min(1.0, frame / float(self._fill_frames)))
        fill_x = x0 + bar_w * t_fill

        fracs = [0.5] if n == 1 else [i / (n - 1) for i in range(n)]
        dot_xs = [x0 + int(bar_w * frac) for frac in fracs]

        last_reached = -1
        for i, dx in enumerate(dot_xs):
            if fill_x >= dx - self.s(4):
                last_reached = i

        for i, ((label, year), dot_x) in enumerate(zip(self._milestones, dot_xs)):
            if fill_x < dot_x - self.s(4):
                continue

            reveal = min(1.0, max(0.0, (fill_x - (dot_x - self.s(4))) / max(1.0, float(self.s(24)))))
            t_dot = eout(reveal)
            alpha = int(255 * t_dot)
            if alpha <= 0:
                continue

            active = (self._active_m == i + 1) or (self._active_m == -1 and i == last_reached)
            dot_r = self.s(10 if active else 7)

            if active:
                for ga, gr in [(60, self.s(16.0)), (180, self.s(10.0))]:
                    gp = skia.Paint(AntiAlias=True)
                    gp.setColor(skia.Color(self._accent[0], self._accent[1], self._accent[2], int(ga * t_dot)))
                    gp.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(gr)))
                    self.canvas.drawCircle(dot_x, cy, dot_r * 1.5, gp)

            paint_dot = skia.Paint(AntiAlias=True)
            paint_dot.setColor(skia.Color(self._accent[0], self._accent[1], self._accent[2], alpha))
            self.canvas.drawCircle(dot_x, cy, dot_r, paint_dot)

            paint_label = skia.Paint(Color=skia.Color(
                self._white[0], self._white[1], self._white[2], alpha
            ))
            lw = self._font_label.measure(label)[0]
            ds(self.canvas, self._font_label, label, dot_x - lw * 0.5, cy - self.s(28), paint_label, anchor="baseline")
            if year:
                paint_year = skia.Paint(Color=skia.Color(
                    self._muted[0], self._muted[1], self._muted[2], alpha
                ))
                yw = self._font_year.measure(year)[0]
                ds(self.canvas, self._font_year, year, dot_x - yw * 0.5, cy + self.s(44), paint_year, anchor="baseline")
