"""Shared bar-based plot utilities for BarChart and Histogram."""

from typing import Dict, Any, Tuple

import skia

from engine.core.surface import Surface
from engine.utils.opts import split_opts
from .palettes import _load_font, GradientPalette, gradient_multicolor, normalize_unit_alpha, FONT_TITLE
from .axes import Axes


class _MBarPlotBase(Axes):
    """Shared color resolution, gradient bar rendering, and floating value labels."""

    @staticmethod
    def _prepare_bar_opts(kwargs: Dict[str, Any], defaults: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Splits subclass options and maps legacy ``y_grid_*`` flags onto base ``Axes`` keys."""
        had_show_y_grid = "show_y_grid" in kwargs
        st, axes_kw = split_opts(kwargs, defaults, reject_unknown=False)
        if "fill_alpha" in st:
            st["fill_alpha"] = normalize_unit_alpha(st["fill_alpha"], default=1.0)
        if had_show_y_grid:
            axes_kw["show_y_grid"] = bool(st["show_y_grid"])
        axes_kw.setdefault("grid_color", st["y_grid_color"])
        axes_kw.setdefault("grid_alpha", st["y_grid_alpha"])
        return st, axes_kw

    @property
    def y_grid_color(self) -> Tuple[int, ...]:
        """Backward-compatible alias for ``Axes.grid_color``."""
        return self.grid_color

    @y_grid_color.setter
    def y_grid_color(self, val: Tuple[int, ...]) -> None:
        self.grid_color = tuple(val)

    @property
    def y_grid_alpha(self) -> float:
        """Backward-compatible alias for ``Axes.grid_alpha``."""
        return self.grid_alpha

    @y_grid_alpha.setter
    def y_grid_alpha(self, val: float) -> None:
        self.grid_alpha = max(0.0, min(1.0, float(val)))

    def _resolve_bar_color(self, i: int, n: int, val: float, palette_colors) -> Tuple:
        """Internal helper to resolve bar color."""
        if self.colors and i < len(self.colors) and self.colors[i] is not None:
            return self.colors[i]
        if palette_colors:
            return gradient_multicolor(i / max(1, n - 1), palette_colors)
        return self.negative_bar_color if val < 0 else self.bar_color

    @staticmethod
    def _draw_shaded_bar(
        surface: Surface, rect_xywh: Tuple[float, float, float, float],
        bar_c: Tuple, bar_fill_alpha: float, stroke_w: float,
    ):
        """Internal helper to draw a crisp sharp-cornered shaded bar."""
        bar_x, bar_y, bar_w, bar_h = rect_xywh
        top_col = (min(255, max(0, int(bar_c[0] * 1.08))), min(255, max(0, int(bar_c[1] * 1.08))), min(255, max(0, int(bar_c[2] * 1.08))))
        bot_col = (min(255, max(0, int(bar_c[0] * 0.88))), min(255, max(0, int(bar_c[1] * 0.88))), min(255, max(0, int(bar_c[2] * 0.88))))
        eff_alpha = normalize_unit_alpha(bar_fill_alpha, default=1.0)
        alpha_u8 = max(0, min(255, int(round(255.0 * eff_alpha))))

        shader = skia.GradientShader.MakeLinear(
            [skia.Point(bar_x, bar_y), skia.Point(bar_x, bar_y + bar_h)],
            [
                skia.ColorSetARGB(alpha_u8, top_col[0], top_col[1], top_col[2]),
                skia.ColorSetARGB(alpha_u8, bot_col[0], bot_col[1], bot_col[2]),
            ],
        )
        bar_rect = skia.Rect.MakeXYWH(bar_x, bar_y, bar_w, bar_h)
        fill_paint = skia.Paint(Shader=shader, AntiAlias=True)
        stroke_paint = skia.Paint(
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=stroke_w,
            Color=skia.ColorSetARGB(max(0, min(255, int(round(alpha_u8 * 0.90)))), min(255, max(0, int(bar_c[0] * 1.25))), min(255, max(0, int(bar_c[1] * 1.25))), min(255, max(0, int(bar_c[2] * 1.25)))),
            AntiAlias=True,
        )
        surface.canvas.drawRect(bar_rect, fill_paint)
        surface.canvas.drawRect(bar_rect.makeInset(stroke_w * 0.5, stroke_w * 0.5), stroke_paint)

    def _draw_bar_value_label(
        self, surface: Surface, rect_xywh: Tuple[float, float, float, float],
        val: float, graph_prog: float, is_disapp: bool, g_scale: float, sc: float,
        style_opts: Tuple[int, float, float] = (18, 0.58, 6.0),
    ):
        """Internal helper to draw bar value label."""
        bar_x, bar_y, bar_w, bar_h = rect_xywh
        min_font_px, max_ratio, slide_px = style_opts
        val_prog = graph_prog if is_disapp else max(0.0, min(1.0, (graph_prog - 0.55) / 0.40))
        if not (self.show_values and val_prog > 0.0 and bar_h > 0):
            return
        val_ease = 1.0 - (1.0 - val_prog) ** 3
        val_str = f"{int(round(val))}" if abs(val - round(val)) < 1e-4 else f"{val:.1f}"
        eff_v_size = max(int(min_font_px * sc), min(int(self.value_font_size * g_scale * sc), int(bar_w * max_ratio)))
        v_font = _load_font(eff_v_size, name=FONT_TITLE)
        v_alpha = float(self.opacity * val_ease) / 255.0
        y_slide = int(round((1.0 - val_ease) * slide_px * sc)) if not is_disapp else 0
        v_dist = int(max(8, 12 * g_scale) * sc)
        target_x = bar_x + bar_w * 0.5
        if val >= 0:
            target_y = (bar_y - v_dist) + y_slide
            v_anchor = "midbottom"
        else:
            target_y = (bar_y + bar_h + v_dist) - y_slide
            v_anchor = "midtop"

        v_font.draw_to_canvas(surface.canvas, val_str, (target_x, target_y + max(1.0, 1.2 * sc)), color=(10, 14, 24), anchor=v_anchor, alpha=0.75 * v_alpha)
        v_font.draw_to_canvas(surface.canvas, val_str, (target_x, target_y), color=self.value_color, anchor=v_anchor, alpha=v_alpha)

    def _resolve_palette(self):
        """Internal helper to resolve palette."""
        if isinstance(self.palette, str) and self.palette:
            return GradientPalette.get(self.palette)
        return self.palette


__all__ = ["_MBarPlotBase"]
