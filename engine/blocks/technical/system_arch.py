"""
Block: SystemArchDiagram
Animated system architecture diagram: nodes + directed arrows.
Nodes appear staggered, then arrows draw themselves between them.
"""
from __future__ import annotations

import math
from engine.blocks import BlockSpec, register_block
from engine.blocks._helpers import ds, eio, eout, init_block_scene
from engine.scene.scene import GameScene

__all__ = ["SystemArchDiagram"]


@register_block
class SystemArchDiagram(GameScene):
    """
    Builds a node-and-edge architecture diagram from spec.

    BlockSpec.text slots:
        "title"       — optional diagram title above
        "nodeN_label" — label for node N (N = 1..8)
        "nodeN_sub"   — optional sublabel/icon for node N
        "edgeN"       — edge spec "source_idx→target_idx" e.g. "1→2" (N = 1..12)

    BlockSpec.extras:
        "node_count"      (int, default 4) — how many nodes to place
        "layout"          (str, "row" | "circle" | "grid", default "row")
        "stagger_frames"  (int, default 8)
        "arrow_frames"    (int, default 16) — time to draw each arrow
        "accent_key"      (str, default "ACCENT")
    """

    @classmethod
    def from_spec(cls, spec: BlockSpec, **scene_kwargs) -> "SystemArchDiagram":
        return init_block_scene(cls, spec, **scene_kwargs)

    def setup(self) -> None:
        self._do_setup()

    def _do_setup(self) -> None:
        spec = self._spec
        self._title   = spec.txt("title", "")
        self._n       = max(1, int(spec.ext("node_count", 4)))
        self._layout  = str(spec.ext("layout", "row"))
        self._stagger = max(1, int(spec.ext("stagger_frames", 8)))
        self._adur    = max(1, int(spec.ext("arrow_frames", 16)))
        self._akey    = str(spec.ext("accent_key", "ACCENT"))

        self._nodes = [(spec.txt(f"node{i}_label", f"Node {i}"),
                        spec.txt(f"node{i}_sub", "")) for i in range(1, self._n + 1)]

        self._edges: list[tuple[int, int]] = []
        for ei in range(1, 13):
            raw = spec.txt(f"edge{ei}", "")
            if not raw:
                continue
            for sep in ("→", "->", "–>"):
                if sep in raw:
                    parts = raw.split(sep)
                    try:
                        src, dst = int(parts[0].strip()) - 1, int(parts[1].strip()) - 1
                        if 0 <= src < self._n and 0 <= dst < self._n:
                            self._edges.append((src, dst))
                    except (ValueError, IndexError):
                        pass
                    break

        self._font_title = self.get_font("Inter_24pt-Bold.ttf", 34)
        self._font_node  = self.get_font("Inter_24pt-Bold.ttf", 26)
        self._font_sub   = self.get_font("Inter_24pt-Regular.ttf", 20)

        self._accent = spec.color(self._akey, (0, 229, 255))
        self._white  = spec.color("WHITE", (255, 255, 255))
        self._muted  = spec.color("MUTED", (138, 160, 194))
        self._card   = spec.color("CARD", (12, 18, 34))
        self._border = spec.color("BORDER", (28, 40, 68))
        self._setup_done = True

    def _compute_positions(self, n: int, layout: str) -> list[tuple[float, float]]:
        cx, cy = self.render_w * 0.5, self.render_h * 0.5 + (self.s(20) if self._title else 0)
        if layout == "circle":
            if n == 1:
                return [(cx, cy)]
            r = min(self.render_w, self.render_h) * 0.3
            return [
                (cx + r * math.cos(2 * math.pi * i / n - math.pi / 2),
                 cy + r * math.sin(2 * math.pi * i / n - math.pi / 2))
                for i in range(n)
            ]
        if layout == "grid":
            cols = max(1, math.ceil(math.sqrt(n)))
            rows = max(1, math.ceil(n / cols))
            gx = self.render_w * 0.65 / (cols - 1) if cols > 1 else 0.0
            gy = self.render_h * 0.50 / (rows - 1) if rows > 1 else 0.0
            x_start = cx if cols == 1 else cx - self.render_w * 0.325
            y_start = cy if rows == 1 else cy - self.render_h * 0.25
            return [
                (x_start + (i % cols) * gx, y_start + (i // cols) * gy)
                for i in range(n)
            ]
        if n == 1:
            return [(cx, cy)]
        spacing = self.render_w * 0.75 / (n - 1)
        return [(cx - self.render_w * 0.375 + i * spacing, cy) for i in range(n)]

    def draw(self, frame: int) -> None:
        if not self._setup_done:
            self._do_setup()
        self.clear()
        positions = self._compute_positions(self._n, self._layout)
        if self._title:
            self._draw_title(frame)
        self._draw_edges(frame, positions)
        self._draw_nodes(frame, positions)

    def _draw_title(self, frame: int) -> None:
        import skia
        t = eio(min(1.0, frame / 14))
        paint = skia.Paint(Color=skia.Color(
            self._white[0], self._white[1], self._white[2], int(255 * t)
        ))
        cx = self.render_w // 2
        w = self._font_title.measure(self._title)[0]
        ds(self.canvas, self._font_title, self._title, cx - w * 0.5, self.s(80), paint, anchor="baseline")

    def _draw_nodes(self, frame: int, positions: list[tuple[float, float]]) -> None:
        import skia
        node_w, node_h = self.s(200), self.s(80)
        for i, ((x, y), (label, sub)) in enumerate(zip(positions, self._nodes)):
            appear = i * self._stagger
            t = eout(min(1.0, max(0.0, frame - appear) / float(self._stagger)))
            alpha = int(255 * t)
            if alpha <= 0:
                continue
            rect = skia.Rect.MakeXYWH(x - node_w * 0.5, y - node_h * 0.5, node_w, node_h)
            paint = skia.Paint(AntiAlias=True)
            paint.setColor(skia.Color(self._card[0], self._card[1], self._card[2], alpha))
            self.canvas.drawRoundRect(rect, self.s(10), self.s(10), paint)
            p2 = skia.Paint(AntiAlias=True)
            p2.setColor(skia.Color(self._accent[0], self._accent[1], self._accent[2], alpha // 2))
            p2.setStyle(skia.Paint.kStroke_Style)
            p2.setStrokeWidth(self.s(2))
            self.canvas.drawRoundRect(rect, self.s(10), self.s(10), p2)

            lp = skia.Paint(Color=skia.Color(self._white[0], self._white[1], self._white[2], alpha))
            lbl_y = y - (self.s(10) if sub else 0)
            ds(self.canvas, self._font_node, label, x, lbl_y, lp, anchor="center")
            if sub:
                sp = skia.Paint(Color=skia.Color(self._muted[0], self._muted[1], self._muted[2], alpha))
                ds(self.canvas, self._font_sub, sub, x, y + self.s(18), sp, anchor="center")

    def _draw_edges(self, frame: int, positions: list[tuple[float, float]]) -> None:
        import skia
        node_w, node_h = self.s(200), self.s(80)
        edge_start_frame = len(self._nodes) * self._stagger
        for ei, (si, di) in enumerate(self._edges):
            appear = edge_start_frame + ei * max(1, self._adur // 2)
            t = eio(min(1.0, max(0.0, frame - appear) / float(self._adur)))
            if t <= 0:
                continue
            sx, sy = positions[si]
            dx, dy = positions[di]
            alpha = int(255 * min(1.0, t * 2))

            if si == di:
                # Curved self-loop arching over top of the node (∩ in Y-down space)
                loop_r = self.s(34)
                loop_cy = sy - node_h * 0.5 - loop_r * 0.65
                loop_rect = skia.Rect.MakeXYWH(sx - loop_r, loop_cy - loop_r, loop_r * 2, loop_r * 2)
                sweep = 270.0 * t
                for tier_a, tier_w, blur in [(60, self.s(6), self.s(6.0)), (180, self.s(3), 0.0), (255, self.s(1), 0.0)]:
                    p = skia.Paint(AntiAlias=True)
                    p.setColor(skia.Color(self._accent[0], self._accent[1], self._accent[2], int(tier_a * alpha / 255)))
                    p.setStrokeWidth(tier_w)
                    p.setStyle(skia.Paint.kStroke_Style)
                    if blur > 0:
                        p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(blur)))
                    loop_path = skia.Path()
                    loop_path.addArc(loop_rect, 135.0, sweep)
                    self.canvas.drawPath(loop_path, p)
                continue

            angle = math.atan2(dy - sy, dx - sx)
            sx2 = sx + math.cos(angle) * node_w * 0.5
            sy2 = sy + math.sin(angle) * node_h * 0.5
            dx2 = dx - math.cos(angle) * node_w * 0.5
            dy2 = dy - math.sin(angle) * node_h * 0.5
            mx = sx2 + (dx2 - sx2) * t
            my = sy2 + (dy2 - sy2) * t

            for tier_a, tier_w, blur in [(60, self.s(6), self.s(6.0)), (180, self.s(3), 0.0), (255, self.s(1), 0.0)]:
                p = skia.Paint(AntiAlias=True)
                p.setColor(skia.Color(
                    self._accent[0], self._accent[1], self._accent[2],
                    int(tier_a * alpha / 255),
                ))
                p.setStrokeWidth(tier_w)
                p.setStyle(skia.Paint.kStroke_Style)
                if blur > 0:
                    p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(blur)))
                self.canvas.drawLine(sx2, sy2, mx, my, p)

            if t > 0.85:
                a_alpha = int(255 * min(1.0, (t - 0.85) / 0.15))
                ap = skia.Paint(Color=skia.Color(
                    self._accent[0], self._accent[1], self._accent[2], a_alpha
                ), AntiAlias=True)
                ar = self.s(10)
                ax1 = dx2 - ar * math.cos(angle - 0.5)
                ay1 = dy2 - ar * math.sin(angle - 0.5)
                ax2 = dx2 - ar * math.cos(angle + 0.5)
                ay2 = dy2 - ar * math.sin(angle + 0.5)
                path = skia.Path()
                path.moveTo(dx2, dy2)
                path.lineTo(ax1, ay1)
                path.lineTo(ax2, ay2)
                path.close()
                self.canvas.drawPath(path, ap)
