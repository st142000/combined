"""Scatter plot with glowing points and optional OLS regression trendline."""

import math
from typing import Any, Dict, List, Optional, Tuple

import skia

from engine.core.surface import Surface
from engine.utils.opts import expose_opts_signature, split_opts
from .palettes import GradientPalette, gradient_multicolor
from .axes import Axes

_SCATTER_OPT_DEFAULTS: Dict[str, Any] = {
    "default_palette": "NEON",
    "default_size": 4.0,
    "regression_line": False,
    "regression_color": (255, 190, 60),
    "regression_width": 2.5,
    "x_min": None,
    "x_max": None,
    "y_min": None,
    "y_max": None,
}


class ScatterPlot(Axes):
    """Animated 2D scatter plot with soft glow halos and optional OLS linear trendline."""

    def __init__(
        self,
        x=0,
        y=0,
        width=800,
        height=500,
        points: Optional[List[Dict]] = None,
        color=None,
        **kwargs,
    ):
        """Initialize instance state."""
        st, axes_kw = split_opts(kwargs, _SCATTER_OPT_DEFAULTS, reject_unknown=False)
        self.points = points or []
        self.default_palette = st["default_palette"]
        self.default_size = st["default_size"]
        self.color = color
        self.regression_line = bool(st["regression_line"])
        self.regression_color = st["regression_color"]
        self.regression_width = float(st["regression_width"])

        x_min, x_max, y_min, y_max = st["x_min"], st["x_max"], st["y_min"], st["y_max"]
        xs = [float(p.get("x", 0)) for p in self.points if p.get("x") is not None and math.isfinite(float(p.get("x", 0)))] if self.points else []
        ys = [float(p.get("y", 0)) for p in self.points if p.get("y") is not None and math.isfinite(float(p.get("y", 0)))] if self.points else []
        xs = xs or [0.0, 1.0]
        ys = ys or [0.0, 1.0]
        c_x_min, c_x_max = (min(xs) - 1, max(xs) + 1) if min(xs) == max(xs) else (min(xs), max(xs))
        c_y_min, c_y_max = (min(ys) - 1, max(ys) + 1) if min(ys) == max(ys) else (min(ys), max(ys))
        x_span, y_span = c_x_max - c_x_min, c_y_max - c_y_min
        super().__init__(
            x=x, y=y, width=width, height=height,
            x_min=x_min if x_min is not None else c_x_min - x_span * 0.1,
            x_max=x_max if x_max is not None else c_x_max + x_span * 0.1,
            y_min=y_min if y_min is not None else c_y_min - y_span * 0.1,
            y_max=y_max if y_max is not None else c_y_max + y_span * 0.1,
            **axes_kw,
        )
        self.color = color

    expose_opts_signature(__init__, _SCATTER_OPT_DEFAULTS)

    def _draw_scatter_points(self, surface: Surface, camera, sc: float, graph_prog: float,
                             dot_alpha: float, is_disapp: bool) -> List[Tuple[float, float]]:
        """Internal helper to draw scatter points."""
        if self.color is not None:
            pal = self.color if isinstance(self.color, list) else [self.color, self.color]
        else:
            pal = None

        n_pts = len(self.points)
        valid_pts = []
        for i, p in enumerate(self.points):
            raw_x, raw_y = p.get("x"), p.get("y")
            if raw_x is None or raw_y is None:
                continue
            try:
                xv, yv = float(raw_x), float(raw_y)
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(xv) and math.isfinite(yv)):
                continue
            valid_pts.append((xv, yv))
            if is_disapp or graph_prog >= 1.0:
                dot_scale, local_alpha = 1.0, dot_alpha
            else:
                p_start = (i / float(n_pts)) * 0.75
                p_end = p_start + 0.25
                if graph_prog <= p_start:
                    continue
                if graph_prog >= p_end:
                    dot_scale, local_alpha = 1.0, dot_alpha
                else:
                    norm_p = (graph_prog - p_start) / 0.25
                    dot_scale = 1.0 - (1.0 - norm_p) ** 3
                    local_alpha = dot_alpha * norm_p

            px, py = self.coords_to_px_float(xv, yv, camera, surface=surface)
            t = i / max(1, n_pts - 1)
            c1 = gradient_multicolor(t, pal) if pal else GradientPalette.sample(p.get("palette", self.default_palette), t)
            sz = max(1.5, float(p.get("size", self.default_size) * sc * dot_scale))
            glow_paint = skia.Paint(
                Color=skia.ColorSetARGB(int(local_alpha * 0.45 * 255), int(c1[0]), int(c1[1]), int(c1[2])),
                AntiAlias=True,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(1.0, sz * 1.5)),
            )
            surface.canvas.drawCircle(float(px), float(py), float(sz * 2.0), glow_paint)
            surface.canvas.drawCircle(
                float(px), float(py), float(sz),
                skia.Paint(Color=skia.ColorSetARGB(int(local_alpha * 255), int(c1[0]), int(c1[1]), int(c1[2])), AntiAlias=True)
            )
        return valid_pts

    def _draw_regression_line(self, surface: Surface, camera, valid_pts: List[Tuple[float, float]],
                              cx: float, cy: float, sc: float, dot_alpha: float,
                              graph_prog: float = 1.0, is_disapp: bool = False):
        """Internal helper to draw regression line."""
        if not (self.regression_line and len(valid_pts) >= 2 and dot_alpha > 0.0):
            return
        if is_disapp:
            reg_t, reg_alpha = 1.0, dot_alpha
        elif graph_prog >= 1.0:
            reg_t, reg_alpha = 1.0, dot_alpha
        elif graph_prog <= 0.65:
            return
        else:
            u = min(1.0, (graph_prog - 0.65) / 0.35)
            reg_t = u * u * (3.0 - 2.0 * u)
            reg_alpha = dot_alpha * reg_t
        n_v = float(len(valid_pts))
        mx = sum(pt[0] for pt in valid_pts) / n_v
        my = sum(pt[1] for pt in valid_pts) / n_v
        sxx = sum((pt[0] - mx) ** 2 for pt in valid_pts)
        if sxx <= 1e-12:
            return
        slope = sum((pt[0] - mx) * (pt[1] - my) for pt in valid_pts) / sxx
        intercept = my - slope * mx
        rx1, rx2 = float(self.x_min), float(self.x_max)
        px1, py1 = self.coords_to_px_float(rx1, slope * rx1 + intercept, camera, surface=surface)
        px2, py2 = self.coords_to_px_float(rx2, slope * rx2 + intercept, camera, surface=surface)
        end_x = float(px1 + (px2 - px1) * reg_t)
        end_y = float(py1 + (py2 - py1) * reg_t)
        tl_x, tl_y, w_px, h_px = self._compute_plot_rect(cx, cy, sc)
        surface.canvas.save()
        surface.canvas.clipRect(skia.Rect(float(tl_x), float(tl_y), float(tl_x + w_px), float(tl_y + h_px)))
        reg_paint = skia.Paint(
            Color=skia.ColorSetARGB(int(round(reg_alpha * 230.0)), int(self.regression_color[0]), int(self.regression_color[1]), int(self.regression_color[2])),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(1.5, float(self.regression_width * sc)),
            AntiAlias=True,
        )
        surface.canvas.drawLine(float(px1), float(py1), end_x, end_y, reg_paint)
        surface.canvas.restore()

    def draw(self, surface: Surface, camera=None):
        """Renders scatter points and regression trendline onto ``surface``."""
        if not self.visible or self.opacity <= 0 or not self.points:
            return
        self._sync_auto_progress(surface)
        self._current_surface = surface
        super().draw(surface, camera)
        graph_prog = self._get_graph_prog()
        if graph_prog <= 0.0:
            return
        is_disapp = self._is_disappearing
        dot_alpha = (self.opacity / 255.0) * (graph_prog if is_disapp else 1.0)
        if dot_alpha <= 0.0:
            return

        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        valid_pts = self._draw_scatter_points(surface, camera, sc, graph_prog, dot_alpha, is_disapp)
        self._draw_regression_line(surface, camera, valid_pts, cx, cy, sc, dot_alpha, graph_prog=graph_prog, is_disapp=is_disapp)


__all__ = ["ScatterPlot"]
