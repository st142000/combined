"""Continuous numerical Histogram visualization module."""

import math
from typing import Any, Dict, List, Optional, Union

import numpy as np

from engine.core.surface import Surface
from engine.utils.opts import expose_opts_signature
from ._bar_common import _MBarPlotBase
from .palettes import compute_graph_scale, normalize_unit_alpha

_HISTOGRAM_OPT_DEFAULTS: Dict[str, Any] = {
    "colors": None,
    "palette": None,
    "bar_color": (59, 130, 246),
    "negative_bar_color": (255, 90, 95),
    "fill_alpha": 1.0,
    "show_values": False,
    "value_font_size": 22,
    "value_color": (255, 255, 255),
    "show_y_grid": False,
    "y_grid_color": (45, 65, 100),
    "y_grid_alpha": 0.35,
    "x_min": None,
    "x_max": None,
    "y_min": 0.0,
    "y_max": None,
}


class Histogram(_MBarPlotBase):
    """
    Professional Histogram graph, correctly representing continuous numerical data.
    Bars touch each other (no gaps), and X-axis ticks represent bin boundaries
    rather than categorical centers.
    """

    def __init__(
        self,
        x=0,
        y=0,
        width=800,
        height=500,
        values: Optional[List[float]] = None,
        bin_start: float = 0.0,
        bin_width: float = 1.0,
        bins: Optional[Union[int, List[float]]] = None,
        **kwargs,
    ):
        """Initialize instance state."""
        st, axes_kw = self._prepare_bar_opts(kwargs, _HISTOGRAM_OPT_DEFAULTS)
        raw_vals = [float(v) for v in (values or []) if math.isfinite(float(v))]
        self._bin_edges = None
        if bins is not None and raw_vals:
            counts, edges = np.histogram(raw_vals, bins=bins)
            self.values = [float(c) for c in counts]
            self._bin_edges = [float(e) for e in edges]
            self.bin_start = self._bin_edges[0]
            self.bin_width = float(edges[1] - edges[0]) if len(edges) > 1 else float(bin_width)
        else:
            self.values = raw_vals
            self.bin_start = float(bin_start)
            self.bin_width = float(bin_width)

        self.colors = st["colors"]
        self.palette = st["palette"]
        self.bar_color = st["bar_color"]
        self.negative_bar_color = st["negative_bar_color"]
        self.fill_alpha = st["fill_alpha"]
        self.show_values = st["show_values"]
        self.value_font_size = st["value_font_size"]
        self.value_color = st["value_color"]

        y_min = st["y_min"]
        _max = max(self.values) if self.values else 100.0
        y_max = st["y_max"] if st["y_max"] is not None else ((_max * 1.15) if _max > 0 else 10.0)
        if y_max <= y_min:
            y_max = y_min + 10.0
        x_min = st["x_min"] if st["x_min"] is not None else self.bin_start
        default_x_max = self._bin_edges[-1] if self._bin_edges else (self.bin_start + max(1, len(self.values)) * self.bin_width)
        x_max = st["x_max"] if st["x_max"] is not None else default_x_max

        for k, val in (
            ("axis_width", 3.8), ("axis_extend", 16), ("axis_extend_negative", 16),
            ("arrow_size", 14), ("show_arrows", True), ("tick_font_size", 26),
            ("tick_length", 8.5), ("tick_width", 3.0), ("label_font_size", 26),
            ("origin_dot", False), ("axis_color", (110, 140, 185)),
            ("tick_color", (90, 120, 160)), ("tick_label_color", (215, 228, 248)),
        ):
            axes_kw.setdefault(k, val)

        super().__init__(x=x, y=y, width=width, height=height, x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max, **axes_kw)

    expose_opts_signature(__init__, _HISTOGRAM_OPT_DEFAULTS)

    def _draw_bins(self, surface: Surface, tl_x: float, tl_y: float, w_px: float, h_px: float,
                   base_y: int, g_scale: float, sc: float):
        """Internal helper to draw bins."""
        prog = self._get_graph_prog()
        if prog <= 0.0:
            return
        is_disapp = self._is_disappearing
        palette_colors = self._resolve_palette()
        n = len(self.values)
        eased_hist_prog = 1.0 if (prog >= 1.0 or is_disapp) else (1.0 - (1.0 - prog) ** 3)
        opacity_u = max(0.0, min(1.0, float(self.opacity) / 255.0))
        bar_fill_alpha = normalize_unit_alpha(self.fill_alpha, default=1.0) * opacity_u * (prog if is_disapp else 1.0)
        b_bw = max(1.0, 1.0 * sc)

        for i, val in enumerate(self.values):
            if self._bin_edges is not None and i + 1 < len(self._bin_edges):
                x_left, x_right = self._bin_edges[i], self._bin_edges[i + 1]
            else:
                x_left = self.bin_start + i * self.bin_width
                x_right = x_left + self.bin_width

            px_left = self._to_px_float(x_left, 0, tl_x, tl_y, w_px, h_px)[0]
            px_right = self._to_px_float(x_right, 0, tl_x, tl_y, w_px, h_px)[0]
            py_top = self._to_px_float(x_right, val * (1.0 if is_disapp else eased_hist_prog), tl_x, tl_y, w_px, h_px)[1]

            bar_w = max(1.0, float(px_right - px_left))
            bar_h = abs(float(base_y - py_top))
            bar_y = min(float(base_y), float(py_top))
            if not (bar_w > 0 and bar_h > 0 and bar_fill_alpha > 0):
                continue

            bar_c = self._resolve_bar_color(i, n, val, palette_colors)
            self._draw_shaded_bar(surface, (px_left, bar_y, bar_w, bar_h), bar_c, bar_fill_alpha, b_bw)
            try:
                self._draw_bar_value_label(
                    surface, (px_left, bar_y, bar_w, bar_h), val, prog, is_disapp, g_scale, sc,
                    style_opts=(14, 0.50, 5.0),
                )
            except (ValueError, TypeError, ZeroDivisionError, OverflowError):
                return

    def draw(self, surface: Surface, camera=None):
        """Renders binned histogram bars and axis overlays onto ``surface``."""
        if not self.visible or self.opacity <= 0 or not self.values:
            return
        self._sync_auto_progress(surface)
        self._current_surface = surface
        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        safe_sc = max(1e-6, float(sc))
        tl_x, tl_y, w_px, h_px = self._compute_plot_rect(cx, cy, sc)
        g_scale = compute_graph_scale(w_px / safe_sc, h_px / safe_sc)
        base_y = self._to_px(0, max(self.y_min, min(0, self.y_max)), tl_x, tl_y, w_px, h_px)[1]
        base_y = max(int(tl_y), min(int(tl_y + h_px), int(base_y)))

        self._draw_grid(surface, camera)
        self._draw_bins(surface, tl_x, tl_y, w_px, h_px, base_y, g_scale, sc)
        super().draw(surface, camera)


__all__ = ["Histogram"]
