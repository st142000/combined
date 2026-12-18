"""
Block: PhysicsDemo
Renders a live physics simulation (gravity, collisions) using the engine's
physics subsystem. Use for physics explainers, mechanics demonstrations.
"""
from __future__ import annotations

import random
from engine.blocks import BlockSpec, register_block
from engine.blocks._helpers import ds, eio, init_block_scene
from engine.scene.scene import GameScene

__all__ = ["PhysicsDemo"]


@register_block
class PhysicsDemo(GameScene):
    """
    Animated physics simulation: falling/bouncing balls with accent trails.
    Uses pure-math stateless simulation (position derived from frame, not state).

    BlockSpec.text slots:
        "title"        — optional label above scene
        "caption"      — bottom physics label (e.g. "F = ma", "g = 9.8 m/s²")

    BlockSpec.extras:
        "ball_count"       (int, default 5)
        "gravity"          (float, default 400.0) — logical px/s²
        "accent_key"       (str, default "ACCENT")
        "trail_frames"     (int, default 8) — length of motion trail
        "bounce_dampening" (float, default 0.75)
    """

    @classmethod
    def from_spec(cls, spec: BlockSpec, **scene_kwargs) -> "PhysicsDemo":
        return init_block_scene(cls, spec, **scene_kwargs)

    def setup(self) -> None:
        self._do_setup()

    def _do_setup(self) -> None:
        spec = self._spec
        self._title      = spec.txt("title", "")
        self._caption    = spec.txt("caption", "")
        self._n_balls    = max(1, int(spec.ext("ball_count", 5)))
        self._gravity    = float(spec.ext("gravity", 400.0))
        self._damp       = float(spec.ext("bounce_dampening", 0.75))
        self._trail      = max(0, int(spec.ext("trail_frames", 8)))
        self._akey       = str(spec.ext("accent_key", "ACCENT"))

        self._font_title   = self.get_font("Inter_24pt-Bold.ttf", 34)
        self._font_caption = self.get_font("Inter_24pt-Regular.ttf", 28)

        self._accent = spec.color(self._akey, (0, 229, 255))
        self._white  = spec.color("WHITE", (255, 255, 255))
        self._muted  = spec.color("MUTED", (138, 160, 194))

        rng = random.Random(42)
        fallback_colors = [
            (0, 229, 255), (56, 102, 255), (160, 85, 255),
            (255, 204, 51), (52, 211, 153), (255, 60, 125),
        ]
        self._balls = []
        for i in range(self._n_balls):
            x0 = rng.uniform(0.1, 0.9)
            y0 = rng.uniform(0.0, -0.3)
            vx = rng.uniform(-80.0, 80.0)
            vy = rng.uniform(50.0, 150.0)
            r_logical = rng.randint(14, 28)
            col = fallback_colors[i % len(fallback_colors)]
            self._balls.append({
                "x0_n": x0, "y0_n": y0,
                "vx_logical": vx, "vy_logical": vy,
                "r_logical": r_logical, "col": col,
            })
        self._setup_done = True

    def _simulate_ball_history(self, ball: dict, frame: int) -> tuple[float, list[tuple[float, float]]]:
        """Simulate ball once from frame 0..frame and return (radius_px, last_trail_plus_head_pts)."""
        fps = max(1, int(self.fps or 30))
        sc = float(self.s(1))
        g = self._gravity * sc
        x = ball["x0_n"] * self.render_w
        y = ball["y0_n"] * self.render_h
        vx = ball["vx_logical"] * sc
        vy = ball["vy_logical"] * sc
        r = float(self.s(ball["r_logical"]))
        dmp = self._damp
        floor_y = self.render_h - r - self.s(80)
        dt = 1.0 / float(fps)

        steps = max(0, int(frame))
        keep_n = self._trail + 1
        history: list[tuple[float, float]] = [(x, y)]
        for s_idx in range(1, steps + 1):
            vy += g * dt
            x += vx * dt
            y += vy * dt
            if y >= floor_y:
                y = floor_y
                vy = -vy * dmp
            if x < r:
                x, vx = r, abs(vx)
            elif x > self.render_w - r:
                x, vx = self.render_w - r, -abs(vx)
            if s_idx > steps - keep_n:
                history.append((x, y))
        return r, history[-keep_n:]

    def draw(self, frame: int) -> None:
        if not self._setup_done:
            self._do_setup()
        self.clear()
        self._draw_floor()
        if self._title:
            self._draw_title(frame)
        self._draw_balls(frame)
        if self._caption:
            self._draw_caption(frame)

    def _draw_floor(self) -> None:
        import skia
        y = self.render_h - self.s(80)
        for a, w in [(40, self.s(6)), (120, self.s(2)), (200, self.s(1))]:
            p = skia.Paint(AntiAlias=True)
            p.setColor(skia.Color(self._muted[0], self._muted[1], self._muted[2], a))
            p.setStrokeWidth(w)
            p.setStyle(skia.Paint.kStroke_Style)
            self.canvas.drawLine(self.s(60), y, self.render_w - self.s(60), y, p)

    def _draw_balls(self, frame: int) -> None:
        import skia
        for ball in self._balls:
            r, pts = self._simulate_ball_history(ball, frame)
            col = ball["col"]
            x, y = pts[-1]

            if len(pts) > 1 and self._trail > 0:
                n_trail = len(pts) - 1
                for idx, (tx, ty) in enumerate(pts[:-1]):
                    age = n_trail - idx
                    frac = age / float(max(1, self._trail))
                    trail_alpha = max(0, int(60 * (1.0 - frac)))
                    trail_r = max(1.0, r * (1.0 - frac * 0.5))
                    tp = skia.Paint(AntiAlias=True)
                    tp.setColor(skia.Color(col[0], col[1], col[2], trail_alpha))
                    self.canvas.drawCircle(tx, ty, trail_r, tp)

            for ga, gr in [(50, r * 0.8), (200, 0.0)]:
                bp = skia.Paint(AntiAlias=True)
                bp.setColor(skia.Color(col[0], col[1], col[2], ga))
                if gr > 0:
                    bp.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(gr)))
                self.canvas.drawCircle(x, y, r, bp)

    def _draw_title(self, frame: int) -> None:
        import skia
        t = eio(min(1.0, frame / 14))
        p = skia.Paint(Color=skia.Color(self._white[0], self._white[1], self._white[2], int(255 * t)))
        cx = self.render_w // 2
        w = self._font_title.measure(self._title)[0]
        ds(self.canvas, self._font_title, self._title, cx - w * 0.5, self.s(76), p, anchor="baseline")

    def _draw_caption(self, frame: int) -> None:
        import skia
        t = eio(min(1.0, frame / 14))
        p = skia.Paint(Color=skia.Color(self._muted[0], self._muted[1], self._muted[2], int(220 * t)))
        cx = self.render_w // 2
        w = self._font_caption.measure(self._caption)[0]
        ds(self.canvas, self._font_caption, self._caption, cx - w * 0.5, self.render_h - self.s(28), p, anchor="baseline")
