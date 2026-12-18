"""Categorical Bar Chart visualization module."""

from typing import Any, Dict, List, Optional, Tuple

import skia

from engine.core.surface import Surface, _parse_color
from engine.utils.opts import expose_opts_signature
from ._bar_common import _MBarPlotBase
from .palettes import _load_font, compute_graph_scale, normalize_unit_alpha, FONT_BODY

_BAR_CHART_OPT_DEFAULTS: Dict[str, Any] = {
    "y_min": None,
    "y_max": None,
    "bar_gap": 0.30,
    "palette": None,
    "bar_color": (0, 210, 255),
    "negative_bar_color": (255, 90, 95),
    "colors": None,
    "show_values": True,
    "value_font_size": 26,
    "value_color": (255, 255, 255),
    "show_y_grid": False,
    "y_grid_color": (45, 65, 100),
    "y_grid_alpha": 0.35,
    "fill_alpha": 1.0,
}


class BarChart(_MBarPlotBase):
    """
    Professional Bar Chart with Skia-native sharp-cornered gradient bars,
    floating value pill badges, categorical X-axis ticks, and dynamic data binding.
    """

    def __init__(
        self,
        x=0,
        y=0,
        width=800,
        height=500,
        values: Optional[List[float]] = None,
        labels: Optional[List[str]] = None,
        **kwargs,
    ):
        """Initialize instance state."""
        st, axes_kw = self._prepare_bar_opts(kwargs, _BAR_CHART_OPT_DEFAULTS)
        self.values = [float(v) for v in (values if values is not None else [])]
        self.labels = [str(c) for c in (labels if labels is not None else [str(i + 1) for i in range(len(self.values))])]

        y_min, y_max = self._resolve_y_bounds(st["y_min"], st["y_max"])
        self.bar_gap = max(0.05, min(0.95, float(st["bar_gap"])))
        self.palette = st["palette"]
        self.bar_color = st["bar_color"]
        self.negative_bar_color = st["negative_bar_color"]
        self.colors = st["colors"]
        self.show_values = st["show_values"]
        self.value_font_size = st["value_font_size"]
        self.value_color = st["value_color"]
        self.fill_alpha = st["fill_alpha"]

        for k, val in (
            ("axis_width", 2.8), ("axis_extend", 16), ("axis_extend_negative", 16),
            ("arrow_size", 12), ("show_arrows", True), ("tick_font_size", 26),
            ("label_font_size", 28), ("origin_dot", False),
            ("axis_color", (110, 140, 185)), ("tick_color", (90, 120, 160)),
            ("tick_label_color", (215, 228, 248)),
        ):
            axes_kw.setdefault(k, val)
        axes_kw["x_step"] = 999999

        super().__init__(
            x=x, y=y, width=width, height=height,
            x_min=0, x_max=max(1, len(self.values)),
            y_min=y_min, y_max=y_max, **axes_kw
        )

    expose_opts_signature(__init__, _BAR_CHART_OPT_DEFAULTS)

    def _resolve_y_bounds(self, y_min, y_max) -> Tuple[float, float]:
        """Internal helper to resolve y bounds."""
        self._fixed_y_max = y_max is not None
        self._fixed_y_min = y_min is not None
        _min = min(self.values) if self.values else 0.0
        _max = max(self.values) if self.values else 100.0
        lo = y_min if y_min is not None else (_min * 1.15 if _min < 0 else 0.0)
        hi = y_max if y_max is not None else (_max * 1.15 if _max > 0 else (0.0 if _min < 0 else 100.0))
        if hi <= lo:
            hi = lo + 1.0
        return float(lo), float(hi)

    def _draw_bars(
        self, surface: Surface, plot_rect: Tuple[float, float, float, float],
        bar_geom: Tuple[int, float, float, float], g_scale: float, sc: float,
    ) -> None:
        """Internal helper to draw bars."""
        tl_x, tl_y, w_px, h_px = plot_rect
        base_y, col_w, gap, bar_w = bar_geom
        graph_prog = self._get_graph_prog()
        if graph_prog <= 0.0:
            return
        is_disapp = self._is_disappearing
        palette_colors = self._resolve_palette()
        n = len(self.values)
        b_bw = max(1.5, 1.8 * sc)
        opacity_u = max(0.0, min(1.0, float(self.opacity) / 255.0))
        bar_fill_alpha = normalize_unit_alpha(self.fill_alpha, default=1.0) * opacity_u * (graph_prog if is_disapp else 1.0)
        eased_bar_prog = 1.0 if (graph_prog >= 1.0 or is_disapp) else (1.0 - (1.0 - graph_prog) ** 3)

        for i, val in enumerate(self.values):
            bar_c = self._resolve_bar_color(i, n, val, palette_colors)
            bar_x = tl_x + i * col_w + gap
            py_y = self._to_px(0, val, tl_x, tl_y, w_px, h_px)[1]
            bar_h = abs(base_y - py_y) * (1.0 if is_disapp else eased_bar_prog)
            bar_y = min(base_y, py_y) if graph_prog >= 1.0 else (base_y - bar_h if val >= 0 else base_y)

            if bar_h > 0 and bar_fill_alpha > 0:
                self._draw_shaded_bar(
                    surface, (bar_x, bar_y, bar_w, bar_h), bar_c, bar_fill_alpha, b_bw
                )
            self._draw_bar_value_label(
                surface, (bar_x, bar_y, bar_w, bar_h), val, graph_prog, is_disapp, g_scale, sc,
                style_opts=(18, 0.58, 6.0),
            )

    def _draw_categorical_labels(
        self, surface: Surface, plot_rect: Tuple[float, float, float, float],
        base_y: int, col_w: float, n: int, g_scale: float, sc: float,
    ) -> None:
        """Internal helper to draw categorical labels."""
        if not (self.show_tick_labels and self.labels):
            return
        tl_x, tl_y, w_px, h_px = plot_rect
        axes_prog = self._get_axes_prog()
        is_disapp = self._is_disappearing
        tick_prog = axes_prog if is_disapp else (max(0.0, min(1.0, (axes_prog - 0.55) / 0.30)) if axes_prog > 0 else 0.0)
        tick_op_val = int(self.opacity * max(0.0, min(1.0, self.tick_alpha)) * tick_prog)
        if tick_op_val <= 0:
            return

        eff_tick_size = max(int(20 * sc), min(int(self.tick_font_size * g_scale * sc), int(col_w * 0.65)))
        tick_font = _load_font(eff_tick_size, name=FONT_BODY)
        tl = max(1.0, float(self.tick_length * sc))
        tw = max(1.0, float((self.tick_width if self.tick_width is not None else self.axis_width) * sc))
        tick_paint = skia.Paint(Color=_parse_color(self.tick_color, tick_op_val / 255.0), StrokeWidth=tw, StrokeCap=skia.Paint.kButt_Cap, AntiAlias=True)

        if self.tick_side == "both":
            dy1, dy2 = -tl, tl
        elif self.tick_side == "positive":
            dy1, dy2 = -tl, 0
        else:
            dy1, dy2 = 0, tl

        lbl_offset = max(8, int(10 * g_scale * sc))
        has_negative = any(v < 0 for v in self.values)
        label_base_y = (tl_y + h_px) if has_negative else base_y
        extra_neg_clear = 0.0
        if has_negative and self.show_values:
            min_val_py = max(float(self._to_px_float(0, v, tl_x, tl_y, w_px, h_px)[1]) for v in self.values if v < 0)
            v_dist_est = int(max(8, 12 * g_scale) * sc)
            val_h_est = max(int(18 * sc), int(self.value_font_size * g_scale * sc))
            extra_neg_clear = max(0.0, (min_val_py + v_dist_est + val_h_est) + int(6 * sc) - (label_base_y + tl + lbl_offset))

        for i, label_str in enumerate(self.labels):
            if i >= n:
                break
            center_x = float(tl_x + (i + 0.5) * col_w)
            surface.canvas.drawLine(center_x, float(base_y + dy1), center_x, float(base_y + dy2), tick_paint)
            tick_font.draw_to_canvas(
                surface.canvas, label_str, (center_x, label_base_y + tl + lbl_offset + extra_neg_clear),
                color=self.tick_label_color, anchor="midtop", alpha=tick_op_val / 255.0,
            )

    def draw(self, surface: Surface, camera=None):
        """Renders bars, axes grid lines, and value labels onto ``surface``."""
        if not self.visible or self.opacity <= 0:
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
        n = len(self.values)
        if n == 0:
            super().draw(surface, camera)
            return

        col_w = w_px / float(n)
        gap = col_w * self.bar_gap / 2.0
        bar_w = max(4.0 * sc, col_w - gap * 2.0)

        plot_rect = (tl_x, tl_y, w_px, h_px)
        self._draw_bars(surface, plot_rect, (base_y, col_w, gap, bar_w), g_scale, sc)
        super().draw(surface, camera)
        self._draw_categorical_labels(surface, plot_rect, base_y, col_w, n, g_scale, sc)


__all__ = ["BarChart"]
