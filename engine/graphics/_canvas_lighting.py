"""Lighting, glow, gradient, and blueprint grid mixins for ``GraphicCanvas``."""

from typing import Any, Optional, Tuple, Union
import skia

from engine.core.surface import _parse_color, make_smooth_radial_glow_shader

__all__ = ["_GraphicCanvasLightingMixin"]


def _to_rgb_tuple(col: Any, default: Tuple[int, int, int] = (12, 18, 32)) -> Tuple[int, int, int]:
    """Converts an RGB tuple/list, packed ARGB int, or hex color string into ``(r, g, b)`` ints."""
    if isinstance(col, str):
        h = col.strip().lstrip("#")
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        if len(h) >= 6:
            try:
                return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
            except ValueError:
                return default
        return default
    if isinstance(col, (tuple, list)) and len(col) >= 3:
        return (
            max(0, min(255, int(round(col[0])))),
            max(0, min(255, int(round(col[1])))),
            max(0, min(255, int(round(col[2])))),
        )
    if isinstance(col, int):
        return ((col >> 16) & 0xFF, (col >> 8) & 0xFF, col & 0xFF)
    return default


class _GraphicCanvasLightingMixin:
    """Provides background gradients, studio bloom lighting, and blueprint grids."""

    def set_gradient_background(
        self,
        color_top: Any,
        color_bottom: Any,
        direction: str = "vertical",
    ) -> "GraphicCanvas":
        """Fills canvas with a smooth linear gradient."""
        c1 = _parse_color(_to_rgb_tuple(color_top), 1.0)
        c2 = _parse_color(_to_rgb_tuple(color_bottom), 1.0)
        if direction == "horizontal":
            pts = [skia.Point(0, 0), skia.Point(self.width, 0)]
        elif direction == "diagonal":
            pts = [skia.Point(0, 0), skia.Point(self.width, self.height)]
        else:
            pts = [skia.Point(0, 0), skia.Point(0, self.height)]
        shader = skia.GradientShader.MakeLinear(pts, [c1, c2], None, skia.TileMode.kClamp)
        self.canvas.drawRect(skia.Rect(0, 0, self.width, self.height), skia.Paint(Shader=shader))
        return self

    def draw_radial_glow(
        self,
        center: Tuple[float, float],
        radius: float,
        color: Tuple[int, int, int],
        alpha: float = 0.4,
        falloff: str = "gaussian",
        n_stops: int = 64,
    ) -> "GraphicCanvas":
        """Draws a soft atmospheric radial glow / spotlight with zero-banding Gaussian dither."""
        if float(radius) <= 0.0:
            return self
        _, paint = make_smooth_radial_glow_shader(
            center=center, radius=radius, color=_to_rgb_tuple(color, (255, 255, 255)), alpha=alpha, falloff=falloff, n_stops=n_stops,
        )
        self.canvas.drawCircle(skia.Point(float(center[0]), float(center[1])), float(radius), paint)
        return self

    def draw_studio_glow(
        self,
        center: Tuple[float, float],
        radius: Union[float, Tuple[float, float]],
        color: Tuple[int, int, int] = (255, 215, 0),
        intensity: float = 1.0,
        shape: str = "ellipse",
        rect_size: Optional[Tuple[float, float]] = None,
        corner_radius: float = 16.0,
        core_burn: bool = True,
        spread: float = 1.0,
    ) -> "GraphicCanvas":
        """Draws broadcast-grade physical optical bloom."""
        self.surface.draw_studio_glow(
            center=center, radius=radius, color=color, intensity=intensity, shape=shape,
            rect_size=rect_size, corner_radius=corner_radius, core_burn=core_burn, spread=spread,
        )
        return self

    def draw_focal_glow(
        self,
        center: Tuple[float, float],
        radius: Union[float, Tuple[float, float]],
        color: Tuple[int, int, int] = (255, 255, 255),
        alpha: float = 0.35,
        shape: str = "ellipse",
        rect_size: Optional[Tuple[float, float]] = None,
        corner_radius: float = 16.0,
        core_burn: bool = True,
    ) -> "GraphicCanvas":
        """Draws studio-grade optical glow with 5-octave dispersion kernel."""
        self.surface.draw_focal_glow(
            center=center, radius=radius, color=color, alpha=alpha, shape=shape,
            rect_size=rect_size, corner_radius=corner_radius, core_burn=core_burn,
        )
        return self

    def draw_ambient_lighting(
        self,
        center: Optional[Tuple[float, float]] = None,
        radius: Optional[float] = None,
        color: Tuple[int, int, int] = (255, 255, 255),
        alpha: float = 0.08,
        falloff: str = "smootherstep",
        n_stops: int = 96,
    ) -> "GraphicCanvas":
        """Broadcast-grade screen-space atmospheric wash spanning full canvas."""
        self.surface.draw_ambient_lighting(center=center, radius=radius, color=color, alpha=alpha, falloff=falloff, n_stops=n_stops)
        return self

    def draw_glow_circle(
        self,
        center: Tuple[float, float],
        radius: float,
        color: Tuple[int, int, int] = (255, 255, 255),
        glow_radius: Optional[float] = None,
        alpha: float = 1.0,
        glow_alpha: Optional[float] = None,
        core_alpha: float = 1.0,
        white_core: bool = True,
        white_core_radius: Optional[float] = None,
        pulse: float = 1.0,
    ) -> "GraphicCanvas":
        """Draws a glowing circle using 4-tier luminous vector synthesis."""
        self.surface.draw_glow_circle(
            center=center, radius=radius, color=color, glow_radius=glow_radius, alpha=alpha,
            glow_alpha=glow_alpha, core_alpha=core_alpha, white_core=white_core,
            white_core_radius=white_core_radius, pulse=pulse,
        )
        return self

    def draw_glow_line(
        self,
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        color: Tuple[int, int, int] = (255, 255, 255),
        width: float = 2.0,
        glow_width: Optional[float] = None,
        alpha: float = 1.0,
        white_core: bool = True,
    ) -> "GraphicCanvas":
        """Draws a multi-tier luminous laser line with continuous optical Gaussian falloff."""
        self.surface.draw_glow_line(p1=p1, p2=p2, color=color, width=width, glow_width=glow_width, alpha=alpha, white_core=white_core)
        return self

    def draw_blueprint_grid(
        self,
        micro_step: int = 40,
        major_step: int = 200,
        micro_color: Tuple[int, int, int] = (30, 55, 90),
        major_color: Tuple[int, int, int] = (50, 85, 135),
        alpha: float = 0.5,
        step: Optional[int] = None,
    ) -> "GraphicCanvas":
        """Draws precision technical blueprint micro & major grids."""
        eff_micro = max(1, int(step if step is not None else micro_step))
        eff_major = int(major_step)
        p_micro = skia.Paint(Color=_parse_color(_to_rgb_tuple(micro_color, (30, 55, 90)), alpha * 0.5), Style=skia.Paint.kStroke_Style, StrokeWidth=1.0, AntiAlias=True)
        p_major = skia.Paint(Color=_parse_color(_to_rgb_tuple(major_color, (50, 85, 135)), alpha), Style=skia.Paint.kStroke_Style, StrokeWidth=1.5, AntiAlias=True)
        for x in range(0, self.width + 1, eff_micro):
            paint = p_major if (eff_major > 0 and x % eff_major == 0) else p_micro
            self.canvas.drawLine(float(x), 0.0, float(x), float(self.height), paint)
        for y in range(0, self.height + 1, eff_micro):
            paint = p_major if (eff_major > 0 and y % eff_major == 0) else p_micro
            self.canvas.drawLine(0.0, float(y), float(self.width), float(y), paint)
        return self
