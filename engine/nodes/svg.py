"""
engine.nodes.svg
~~~~~~~~~~~~~~~~
Native vector SVG rendering node using Google Skia SVGDOM.
Renders resolution-independent vector illustrations directly to Skia canvas.
"""

from __future__ import annotations

from typing import Optional
import skia

from engine.core.surface import Surface
from engine.nodes.node import Node, normalize_opacity

__all__ = [
    "CheckMarkNode",
    "CrossMarkNode",
    "SVGNode",
]


class SVGNode(Node):
    """
    Native vector SVG renderer using Google Skia SVGDOM.
    Renders resolution-independent vector illustrations directly to the Skia canvas.
    """

    def __init__(self, path: str = "", width: Optional[int] = None, height: Optional[int] = None, **kwargs):
        """Initialize instance state."""
        super().__init__(**kwargs)
        self.path = path
        self.width = width
        self.height = height
        self._dom = None
        if path:
            self.load()

    def load(self):
        """Parse the SVG file into a Skia SVGDOM tree."""
        try:
            with open(self.path, "rb") as f:
                stream = skia.MemoryStream(f.read())
            self._dom = skia.SVGDOM.MakeFromStream(stream)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            print(f"  ✗ Error loading SVG {self.path}: {exc}")
            self._dom = None

    def draw(self, surface: Surface, camera=None):
        """Render the loaded SVGDOM onto ``surface`` through the active camera."""
        if not self.visible or self.opacity <= 0 or self._dom is None:
            return
        eff_alpha = normalize_opacity(self.opacity)
        if eff_alpha <= 0.0:
            return
        cx, cy, sc = self.resolve_screen_transform(surface, camera)

        container_size = self._dom.containerSize()
        orig_w = container_size.width() if container_size.width() > 0 else 100.0
        orig_h = container_size.height() if container_size.height() > 0 else 100.0

        if self.width is not None and self.height is not None:
            w_log, h_log = float(self.width), float(self.height)
        elif self.width is not None:
            w_log = float(self.width)
            h_log = orig_h * (w_log / orig_w)
        elif self.height is not None:
            h_log = float(self.height)
            w_log = orig_w * (h_log / orig_h)
        else:
            w_log, h_log = orig_w, orig_h

        target_w, target_h = w_log * sc, h_log * sc
        sx = target_w / orig_w
        sy = target_h / orig_h

        canvas = surface.canvas
        canvas.save()
        try:
            canvas.translate(float(cx), float(cy))
            if self.rotation != 0:
                canvas.rotate(-float(self.rotation))
            canvas.translate(-target_w * 0.5, -target_h * 0.5)
            canvas.scale(sx, sy)
            if eff_alpha < 1.0:
                canvas.saveLayer(skia.Rect.MakeWH(orig_w, orig_h), skia.Paint(Alphaf=float(eff_alpha)))
                try:
                    self._dom.render(canvas)
                finally:
                    canvas.restore()
            else:
                self._dom.render(canvas)
        finally:
            canvas.restore()


def _draw_glyph_path(surface: Surface, color, width: float, eff_alpha: float, path: skia.Path) -> None:
    """Strokes a vector glyph path with rounded caps and joins."""
    r_c, g_c, b_c = int(color[0]), int(color[1]), int(color[2])
    paint = skia.Paint(
        Color=skia.ColorSetARGB(int(round(eff_alpha * 255.0)), r_c, g_c, b_c),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=width,
        StrokeCap=skia.Paint.kRound_Cap,
        StrokeJoin=skia.Paint.kRound_Join,
        AntiAlias=True,
    )
    surface.canvas.drawPath(path, paint)


class CheckMarkNode(Node):
    """A checkmark (✓) inside a circle, drawn with crisp vector lines."""

    def __init__(self, size: float = 100.0, line_width: float = 0.0, circle_width: float = 0.0, **kwargs):
        """Initialize instance state."""
        kwargs.setdefault("color", (80, 255, 80))
        super().__init__(**kwargs)
        self.size = float(size)
        self.line_width = float(line_width) if line_width > 0 else max(4.0, self.size * 0.10)
        self.circle_width = float(circle_width) if circle_width > 0 else max(3.0, self.size * 0.0625)

    def draw(self, surface: Surface, camera=None):
        """Render the circular check mark glyph onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        eff_alpha = normalize_opacity(self.opacity)
        if eff_alpha <= 0.0:
            return
        cx, cy, sc = self.resolve_screen_transform(surface, camera)

        r = float(self.size * sc * 0.5)
        lw = max(2.0, float(self.line_width * sc))
        cw = max(2.0, float(self.circle_width * sc))

        # Circle outline
        surface.draw_circle((cx, cy), radius=r, color=self.color, width=cw, alpha=eff_alpha)

        p1 = (cx + -0.35 * r, cy + 0.05 * r)
        p2 = (cx + -0.05 * r, cy + 0.35 * r)
        p3 = (cx + 0.40 * r, cy + -0.35 * r)

        check_path = skia.Path()
        check_path.moveTo(float(p1[0]), float(p1[1]))
        check_path.lineTo(float(p2[0]), float(p2[1]))
        check_path.lineTo(float(p3[0]), float(p3[1]))
        _draw_glyph_path(surface, self.color, lw, eff_alpha, check_path)


class CrossMarkNode(Node):
    """A cross mark (✗) inside a circle, drawn with crisp vector lines."""

    def __init__(self, size: float = 100.0, line_width: float = 0.0, circle_width: float = 0.0, **kwargs):
        """Initialize instance state."""
        kwargs.setdefault("color", (255, 80, 80))
        super().__init__(**kwargs)
        self.size = float(size)
        self.line_width = float(line_width) if line_width > 0 else max(4.0, self.size * 0.10)
        self.circle_width = float(circle_width) if circle_width > 0 else max(3.0, self.size * 0.0625)

    def draw(self, surface: Surface, camera=None):
        """Render the circular cross mark glyph onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        eff_alpha = normalize_opacity(self.opacity)
        if eff_alpha <= 0.0:
            return
        cx, cy, sc = self.resolve_screen_transform(surface, camera)

        r = float(self.size * sc * 0.5)
        lw = max(2.0, float(self.line_width * sc))
        cw = max(2.0, float(self.circle_width * sc))

        # Circle outline
        surface.draw_circle((cx, cy), radius=r, color=self.color, width=cw, alpha=eff_alpha)

        p1 = (cx + -0.35 * r, cy + -0.35 * r)
        p2 = (cx + 0.35 * r, cy + 0.35 * r)
        p3 = (cx + -0.35 * r, cy + 0.35 * r)
        p4 = (cx + 0.35 * r, cy + -0.35 * r)

        cross_path = skia.Path()
        cross_path.moveTo(float(p1[0]), float(p1[1]))
        cross_path.lineTo(float(p2[0]), float(p2[1]))
        cross_path.moveTo(float(p3[0]), float(p3[1]))
        cross_path.lineTo(float(p4[0]), float(p4[1]))
        _draw_glyph_path(surface, self.color, lw, eff_alpha, cross_path)

