"""2D Correlation & Intensity Heatmap Matrix visualization module (Heatmap)."""

import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import skia

from engine.core.surface import Surface
from engine.nodes import Node
from engine.utils.opts import expose_opts_signature, split_opts
from .palettes import GradientPalette, _GraphProgressMixin, gradient_multicolor, get_graph_font, compute_graph_scale, FONT_TITLE, FONT_CODE

_HEATMAP_OPT_DEFAULTS: Dict[str, Any] = {
    "progress": None,
    "animate": None,
    "start_time": None,
    "duration": None,
    "v_min": None,
    "v_max": None,
    "show_values": True,
    "value_format": "{:.2f}",
    "cell_border_color": (20, 28, 44),
    "cell_border_width": 1.0,
    "cell_padding_x": 18.0,
    "font_size": 25,
    "label_font_size": 26,
    "label_gap": 18.0,
    "label_color": (225, 235, 255),
}


class Heatmap(_GraphProgressMixin, Node):
    """
    2D Correlation & Intensity Heatmap Matrix.
    Renders continuous gradient color mapping with customizable palettes, cell values,
    row/column labels, and subpixel cell borders.
    """

    _clamp_progress = True

    def __init__(
        self,
        data: Union[List[List[float]], np.ndarray],
        x: int = 0,
        y: int = 0,
        width: int = 500,
        height: int = 400,
        row_labels: Optional[List[str]] = None,
        col_labels: Optional[List[str]] = None,
        palette: str = "VIRIDIS",
        title: str = "",
        **kwargs,
    ):
        """Initialize instance state."""
        st, node_kw = split_opts(kwargs, _HEATMAP_OPT_DEFAULTS)
        self.show_values = st["show_values"]
        self.value_format = st["value_format"]
        self.cell_border_color = st["cell_border_color"]
        self.cell_border_width = st["cell_border_width"]
        self.font_size = st["font_size"]
        self.label_font_size = st["label_font_size"]
        self.label_color = st["label_color"]
        super().__init__(x=x, y=y, **node_kw)

        self.data = np.asarray(data, dtype=np.float64)
        if self.data.ndim == 1:
            self.data = self.data.reshape(1, -1)
        self.width, self.height = width, height
        self.row_labels, self.col_labels = row_labels, col_labels
        self.palette_name = palette
        self.palette = GradientPalette.get(palette, GradientPalette.VIRIDIS) if isinstance(palette, str) else (palette or GradientPalette.VIRIDIS)
        self._init_value_bounds(st["v_min"], st["v_max"])
        self.cell_padding_x = float(st["cell_padding_x"])
        self.label_gap = float(st["label_gap"])
        self.title = title
        self._init_reveal_state(
            progress=st["progress"],
            animate=st["animate"],
            start_time=st["start_time"],
            duration=st["duration"],
        )

    expose_opts_signature(__init__, _HEATMAP_OPT_DEFAULTS)

    def _init_value_bounds(self, v_min: Optional[float], v_max: Optional[float]) -> None:
        """Internal helper to init value bounds."""
        if self.data.size == 0 or not np.any(np.isfinite(self.data)):
            self.v_min = 0.0 if v_min is None else float(v_min)
            self.v_max = 1.0 if v_max is None else float(v_max)
        else:
            self.v_min = float(np.nanmin(self.data)) if v_min is None else float(v_min)
            self.v_max = float(np.nanmax(self.data)) if v_max is None else float(v_max)
        if not math.isfinite(self.v_min):
            self.v_min = 0.0
        if not math.isfinite(self.v_max) or self.v_max == self.v_min:
            self.v_max = self.v_min + 1.0

    def _compute_cell_font(self, cw: float, rh: float, sc: float, g_scale: float):
        """Internal helper to compute cell font."""
        val_font = get_graph_font(self.font_size, sc, self.width, self.height, name=FONT_CODE, min_size=10)
        if not (self.show_values and self.font_size > 0):
            return val_font
        sample_vals = [float(v) for v in self.data.flat if math.isfinite(float(v))]
        if not sample_vals:
            return val_font
        pad_x = max(4.0, float(self.cell_padding_x * sc * g_scale * 0.6))
        max_text_w = max(8.0, cw - 2.0 * pad_x)
        max_text_h = max(8.0, rh * 0.56)
        max_w_measured = max(val_font.measure(self.value_format.format(v))[0] for v in sample_vals)
        if max_w_measured > 0:
            fit_ratio = min(1.0, max_text_w / float(max_w_measured), max_text_h / max(1.0, float(val_font.measure("0")[1])))
            if fit_ratio < 0.99:
                val_font = get_graph_font(max(9.0, float(self.font_size) * fit_ratio), sc, self.width, self.height, name=FONT_CODE, min_size=9)
        return val_font

    def _compute_margins(self, label_font, sc: float, g_scale: float, gap_px: float) -> Tuple[float, float]:
        """Internal helper to compute margins."""
        left_margin = 0.0
        if self.row_labels:
            max_lw = 0.0
            for lbl in self.row_labels:
                b = skia.Rect()
                label_font.skia_font.measureText(str(lbl), bounds=b)
                max_lw = max(max_lw, float(b.width()))
            left_margin = max_lw + gap_px + int(round(6.0 * sc * g_scale))

        top_margin = 0.0
        if self.col_labels:
            max_lh = 0.0
            for lbl in self.col_labels:
                b = skia.Rect()
                label_font.skia_font.measureText(str(lbl), bounds=b)
                max_lh = max(max_lh, float(b.height()))
            top_margin = max_lh + gap_px + int(round(6.0 * sc * g_scale))
        return left_margin, top_margin

    def _draw_grid_skeleton(
        self, canvas, origin: Tuple[float, float], dims: Tuple[int, int],
        cell_sz: Tuple[float, float], bw: float, base_opacity: float, frame_prog: float,
    ) -> None:
        """Internal helper to draw grid skeleton."""
        tl_x, tl_y = origin
        n_rows, n_cols = dims
        cw, rh = cell_sz
        b_col = self.cell_border_color
        frame_bg = skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style, Color=skia.ColorSetARGB(int(round(base_opacity * frame_prog * 40)), 22, 30, 48))
        frame_border = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=bw, Color=skia.ColorSetARGB(int(round(base_opacity * frame_prog * 110)), int(b_col[0]), int(b_col[1]), int(b_col[2])))
        for r in range(n_rows):
            for c in range(n_cols):
                rect = skia.Rect(float(tl_x + c * cw), float(tl_y + r * rh), float(tl_x + (c + 1) * cw), float(tl_y + (r + 1) * rh))
                canvas.drawRect(rect, frame_bg)
                canvas.drawRect(rect, frame_border)

    def _draw_axis_labels(
        self, canvas, label_font, origin: Tuple[float, float], dims: Tuple[int, int],
        cell_sz: Tuple[float, float], gap_px: float, sc: float, lbl_opacity: float,
    ) -> None:
        """Internal helper to draw axis labels."""
        if lbl_opacity <= 0.0:
            return
        tl_x, tl_y = origin
        n_rows, n_cols = dims
        cw, rh = cell_sz
        lbl_paint = skia.Paint(Color=skia.ColorSetARGB(int(round(lbl_opacity * 255)), int(self.label_color[0]), int(self.label_color[1]), int(self.label_color[2])), AntiAlias=True)
        lbl_shadow = skia.Paint(Color=skia.ColorSetARGB(int(round(0.65 * lbl_opacity * 255)), 10, 14, 24), AntiAlias=True)

        if self.col_labels:
            for c_idx, clabel in enumerate(self.col_labels[:n_cols]):
                cl_str = str(clabel)
                b = skia.Rect()
                label_font.skia_font.measureText(cl_str, bounds=b)
                start_x = tl_x + (c_idx + 0.5) * cw - (b.left() + b.right()) / 2.0
                baseline_y = tl_y - gap_px - b.bottom()
                canvas.drawString(cl_str, float(start_x), float(baseline_y + max(1.0, 1.2 * sc)), label_font.skia_font, lbl_shadow)
                canvas.drawString(cl_str, float(start_x), float(baseline_y), label_font.skia_font, lbl_paint)

        if self.row_labels:
            for r_idx, rlabel in enumerate(self.row_labels[:n_rows]):
                rl_str = str(rlabel)
                b = skia.Rect()
                label_font.skia_font.measureText(rl_str, bounds=b)
                start_x = tl_x - gap_px - b.right()
                baseline_y = tl_y + (r_idx + 0.5) * rh - (b.top() + b.bottom()) / 2.0
                canvas.drawString(rl_str, float(start_x), float(baseline_y + max(1.0, 1.2 * sc)), label_font.skia_font, lbl_shadow)
                canvas.drawString(rl_str, float(start_x), float(baseline_y), label_font.skia_font, lbl_paint)

    def _draw_cells(
        self, canvas, val_font, origin: Tuple[float, float], dims: Tuple[int, int],
        cell_sz: Tuple[float, float], bw: float, anim_state: Tuple[float, float, bool],
    ) -> None:
        """Internal helper to draw cells."""
        tl_x, tl_y = origin
        n_rows, n_cols = dims
        cw, rh = cell_sz
        base_opacity, data_prog, is_disapp = anim_state
        max_diag = max(1.0, float((n_rows - 1) + (n_cols - 1)))
        b_col = self.cell_border_color
        for r in range(n_rows):
            for c in range(n_cols):
                cell_diag = (r + c) / max_diag
                if data_prog < 1.0 and cell_diag > data_prog * 1.15:
                    continue
                cell_trans = 1.0 if data_prog >= 1.0 else min(1.0, (data_prog * 1.15 - cell_diag) / 0.15)
                if cell_trans <= 0.0:
                    continue
                c_eff_op = base_opacity * (cell_trans if not is_disapp else data_prog)
                val = float(self.data[r, c])
                if not math.isfinite(val):
                    rgb = (30, 38, 56)
                else:
                    t = (val - self.v_min) / (self.v_max - self.v_min) if self.v_max > self.v_min else 0.5
                    rgb = gradient_multicolor(max(0.0, min(1.0, t)), self.palette)

                cell_x, cell_y = float(tl_x + c * cw), float(tl_y + r * rh)
                rect = skia.Rect(cell_x, cell_y, cell_x + float(cw), cell_y + float(rh))
                canvas.drawRect(rect, skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style, Color=skia.ColorSetARGB(int(round(c_eff_op * 255.0)), int(rgb[0]), int(rgb[1]), int(rgb[2]))))
                canvas.drawRect(rect.makeInset(bw * 0.5, bw * 0.5), skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=bw, Color=skia.ColorSetARGB(int(round(c_eff_op * 200.0)), int(b_col[0]), int(b_col[1]), int(b_col[2]))))

                if self.show_values and self.font_size > 0:
                    val_str = self.value_format.format(val) if math.isfinite(val) else "nan"
                    lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                    txt_col = (15, 20, 30) if lum > 140 else (245, 250, 255)
                    val_font.draw_to_canvas(canvas, val_str, (cell_x + cw * 0.5, cell_y + rh * 0.5), color=txt_col, anchor="center", alpha=c_eff_op)

    def draw(self, surface: Surface, camera=None):
        """Renders heatmap cells, color bar, and annotations onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        self._sync_auto_progress(surface)
        n_rows, n_cols = self.data.shape
        prog_clamped = max(0.0, min(1.0, float(self.progress)))
        if n_rows == 0 or n_cols == 0 or prog_clamped <= 0:
            return
        if prog_clamped >= 1.0:
            self._drawn_full = True

        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        g_scale = compute_graph_scale(self.width, self.height)
        label_font = get_graph_font(self.label_font_size, sc, self.width, self.height, name=FONT_TITLE, min_size=18)

        w_grid, h_grid = int(round(self.width * sc)), int(round(self.height * sc))
        cw, rh = w_grid / float(n_cols), h_grid / float(n_rows)
        val_font = self._compute_cell_font(cw, rh, sc, g_scale)
        gap_px = max(8.0, float(self.label_gap * sc * g_scale))
        left_margin, top_margin = self._compute_margins(label_font, sc, g_scale, gap_px)

        tl_x = float(cx - (w_grid + left_margin) / 2.0 + left_margin)
        tl_y = float(cy - (h_grid + top_margin) / 2.0 + top_margin)
        is_disapp = self._is_disappearing
        base_opacity = self.opacity / 255.0
        frame_prog = prog_clamped if is_disapp else min(1.0, prog_clamped / 0.30)
        data_prog = prog_clamped if is_disapp else max(0.0, min(1.0, (prog_clamped - 0.20) / 0.80))
        bw = max(1.0, float(self.cell_border_width * sc))

        origin, dims, cell_sz = (tl_x, tl_y), (n_rows, n_cols), (cw, rh)
        if frame_prog > 0.0 and prog_clamped < 1.0:
            self._draw_grid_skeleton(surface.canvas, origin, dims, cell_sz, bw, base_opacity, frame_prog)
        lbl_opacity = base_opacity * frame_prog
        self._draw_axis_labels(surface.canvas, label_font, origin, dims, cell_sz, gap_px, sc, lbl_opacity)
        if data_prog > 0.0:
            self._draw_cells(surface.canvas, val_font, origin, dims, cell_sz, bw, (base_opacity, data_prog, is_disapp))

        if self.title and lbl_opacity > 0:
            t_font = get_graph_font(max(20, int(round(self.label_font_size * 1.35))), sc, self.width, self.height, name=FONT_TITLE, min_size=20)
            t_pad = max(12, int(round(14 * sc * g_scale)))
            t_font.draw_to_canvas(surface.canvas, self.title, (tl_x + w_grid * 0.5, tl_y - top_margin - t_pad), color=(240, 245, 255), anchor="midbottom", alpha=lbl_opacity)


__all__ = ["Heatmap"]
