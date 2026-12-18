"""
2D/3D Coordinate Axes Layout and Rendering Mixin for `Axes`.
Provides `_AxisRenderCtx` and `_AxesRenderMixin` so `Axes` methods operate
on a compact render-context dataclass without 19–25 argument lists.
"""

import math
from typing import Any, Dict, Tuple

import skia

from engine.core.rect import Rect
from engine.core.surface import Surface, _parse_color
from ._axes_helpers import (
    _AxisRenderCtx,
    resolve_tick_label_collisions as _helper_resolve_tick_collisions,
)
from .palettes import FONT_TITLE, FONT_BODY, compute_graph_scale, get_graph_font


class _AxesRenderMixin:
    """Layout computation, tick rendering, collision resolution, and chrome for `Axes`."""

    def _estimate_x_end_padding(self, val: float, sc: float) -> int:
        """Internal helper to estimate x end padding."""
        try:
            label = f"{int(round(val))}" if (self.tick_label_decimals == 0 and abs(val - round(val)) < 1e-5) else f"{val:.{self.tick_label_decimals}f}".rstrip("0").rstrip(".")
            return int(round(len(label) * 0.45 * self.tick_font_size * sc))
        except (TypeError, ValueError, OverflowError):
            return int(round(14 * sc))

    def _resolve_axis_extensions(self, sc: float, arr_head_len: int) -> Tuple:
        """Internal helper to resolve axis extensions."""
        extra_label_pad_right, extra_label_pad_left = self._estimate_x_end_padding(self.x_max, sc), self._estimate_x_end_padding(self.x_min, sc)
        is_bi_x = (self.x_scale == "linear" and self.x_min < 0 and self.x_max > 0) and not self.exclude_negative
        has_arrow_x_start = self.show_arrows and (is_bi_x or (not self.exclude_negative and self.x_min < 0))
        is_bi_y = (self.y_scale == "linear" and self.y_min < 0 and self.y_max > 0) and not self.exclude_negative
        has_arrow_y_start = self.show_arrows and (is_bi_y or (not self.exclude_negative and self.y_min < 0))

        min_rx = int(round((22 * sc) + extra_label_pad_right)) if self.show_arrows else int(round(16 * sc))
        ext_xr_val = self.axis_extend_x_right if self.axis_extend_x_right is not None else (self.axis_extend_x if self.axis_extend_x is not None else self.axis_extend)
        base_ext_xr = max(min_rx, int(ext_xr_val * sc))
        ext_xl_val = self.axis_extend_x_left if self.axis_extend_x_left is not None else (self.axis_extend_x if self.axis_extend_x is not None else self.axis_extend)
        base_ext_xl = max(int(round((22 * sc) + extra_label_pad_left)), int(ext_xl_val * sc)) if has_arrow_x_start else max(0, int(round((self.axis_extend_negative if self.axis_extend_negative is not None else ext_xl_val) * sc)))

        min_ty = int(round(26 * sc)) if self.show_arrows else int(round(16 * sc))
        base_ext_yt = max(min_ty, int((self.axis_extend_y_top if self.axis_extend_y_top is not None else self.axis_extend) * sc))
        ext_yb_val = self.axis_extend_y_bottom if self.axis_extend_y_bottom is not None else self.axis_extend
        base_ext_yb = max(int(round(26 * sc)), int(ext_yb_val * sc)) if has_arrow_y_start else max(0, int(round((self.axis_extend_negative if self.axis_extend_negative is not None else ext_yb_val) * sc)))

        return (
            is_bi_x, is_bi_y, has_arrow_x_start, has_arrow_y_start,
            base_ext_xl + (arr_head_len if has_arrow_x_start else 0), base_ext_xr + (arr_head_len if self.show_arrows else 0),
            base_ext_yb + (arr_head_len if has_arrow_y_start else 0), base_ext_yt + (arr_head_len if self.show_arrows else 0),
        )

    def _compute_axis_layout(
        self, plot_rect: Tuple[float, float, float, float], sc: float,
        stroke_dims: Tuple[float, float, float, int],
    ) -> Dict[str, Any]:
        """Internal helper to compute axis layout."""
        tl_x, tl_y, w_px, h_px = plot_rect
        tl, tls, ax_w, arr_head_len = stroke_dims
        is_bi_x, is_bi_y, has_arrow_x_start, has_arrow_y_start, ext_x_start, ext_x_end, ext_y_bot, ext_y_top = self._resolve_axis_extensions(sc, arr_head_len)
        x_start_px, x_full_end_px = float(tl_x) - ext_x_start, float(tl_x + w_px) + ext_x_end
        y_start_px, y_full_end_px = float(tl_y + h_px) + ext_y_bot, float(tl_y) - ext_y_top

        ox, oy = self._to_px_float(
            self.x_min if self.x_scale == "log" else 0.0,
            self.y_min if self.y_scale == "log" else 0.0,
            tl_x, tl_y, w_px, h_px,
        )
        y_pos_cfg = self.y_axis_position
        ox = float(tl_x + w_px) if y_pos_cfg == "right" else (float(tl_x) if y_pos_cfg == "left" else max(float(tl_x), min(float(tl_x + w_px), float(ox))))
        x_pos_cfg = self.x_axis_position
        oy = float(tl_y) if x_pos_cfg == "top" else (float(tl_y + h_px) if x_pos_cfg == "bottom" else max(float(tl_y), min(float(tl_y + h_px), float(oy))))

        half_ax_w = ax_w * 0.5
        both_axes = self.show_x_axis and self.show_y_axis
        x_draw_start = min(float(x_start_px), ox - half_ax_w) if (both_axes and ext_x_start <= 0) else float(x_start_px)
        y_draw_start = max(float(y_start_px), oy + half_ax_w) if (both_axes and ext_y_bot <= 0) else float(y_start_px)

        return {
            "is_bi_x": is_bi_x, "is_bi_y": is_bi_y,
            "has_arrow_x_start": has_arrow_x_start, "has_arrow_y_start": has_arrow_y_start,
            "x_start_px": x_start_px, "x_full_end_px": x_full_end_px,
            "y_start_px": y_start_px, "y_full_end_px": y_full_end_px,
            "x_draw_start": x_draw_start, "y_draw_start": y_draw_start,
            "ox": ox, "oy": oy, "tick_offsets": self._compute_tick_offsets(tl, tls),
        }

    def _draw_axes_lines_and_frame(self, ctx: _AxisRenderCtx) -> None:
        """Internal helper to draw axes lines and frame."""
        if ctx.line_prog <= 0 or ctx.axis_alpha <= 0:
            return
        layout, surface = ctx.layout, ctx.surface
        if self.box_mode:
            box_alpha = max(0.0, min(1.0, float(ctx.axis_alpha) * (1.0 if ctx.is_disapp else ctx.line_prog) / 255.0))
            bw_val = max(1.0, float(self.box_width * ctx.sc)) if self.box_width is not None else max(1.0, float(2.0 * ctx.sc))
            surface.draw_rect(Rect(ctx.tl_x, ctx.tl_y, ctx.w_px, ctx.h_px), color=self.box_color[:3], width=bw_val, alpha=box_alpha)

        ox, oy = layout["ox"], layout["oy"]
        x_start_px, x_full_end_px, x_draw_start = layout["x_start_px"], layout["x_full_end_px"], layout["x_draw_start"]
        y_start_px, y_full_end_px, y_draw_start = layout["y_start_px"], layout["y_full_end_px"], layout["y_draw_start"]

        if self.show_x_axis:
            if self.show_arrows:
                if layout["is_bi_x"]:
                    self.draw_arrow(surface, ox, oy, x_full_end_px, oy, color=self.axis_color, alpha=ctx.axis_alpha, thickness=ctx.ax_w, arrowhead_size=ctx.arr, progress=ctx.line_prog, bidirectional=False)
                    self.draw_arrow(surface, ox, oy, x_start_px, oy, color=self.axis_color, alpha=ctx.axis_alpha, thickness=ctx.ax_w, arrowhead_size=ctx.arr, progress=ctx.line_prog, bidirectional=False)
                else:
                    bidi = not self.exclude_negative and (self.x_min < 0)
                    self.draw_arrow(surface, x_draw_start, oy, x_full_end_px, oy, color=self.axis_color, alpha=ctx.axis_alpha, thickness=ctx.ax_w, arrowhead_size=ctx.arr, progress=ctx.line_prog, bidirectional=bidi)
            elif self.x_scale == "linear" and self.x_min < 0 and self.x_max > 0:
                pos_len, neg_len = int(round((x_full_end_px - ox) * ctx.line_prog)), int(round((ox - x_start_px) * ctx.line_prog))
                if pos_len > 0:
                    surface.draw_rect((ox, oy - ctx.ax_w * 0.5, pos_len, ctx.ax_w), color=self.axis_color[:3], alpha=ctx.axis_alpha / 255.0)
                if neg_len > 0:
                    surface.draw_rect((ox - neg_len, oy - ctx.ax_w * 0.5, neg_len, ctx.ax_w), color=self.axis_color[:3], alpha=ctx.axis_alpha / 255.0)
            else:
                x_end_px = x_draw_start + (x_full_end_px - x_draw_start) * ctx.line_prog
                rect_x = Rect(0, 0, max(1.0, x_end_px - x_draw_start), ctx.ax_w)
                rect_x.midleft = (x_draw_start, oy)
                surface.draw_rect(rect_x, color=self.axis_color[:3], alpha=ctx.axis_alpha / 255.0)

        if self.show_y_axis:
            if self.show_arrows:
                if layout["is_bi_y"]:
                    self.draw_arrow(surface, ox, oy, ox, y_full_end_px, color=self.axis_color, alpha=ctx.axis_alpha, thickness=ctx.ax_w, arrowhead_size=ctx.arr, progress=ctx.line_prog, bidirectional=False)
                    self.draw_arrow(surface, ox, oy, ox, y_start_px, color=self.axis_color, alpha=ctx.axis_alpha, thickness=ctx.ax_w, arrowhead_size=ctx.arr, progress=ctx.line_prog, bidirectional=False)
                else:
                    bidi = not self.exclude_negative and (self.y_min < 0)
                    self.draw_arrow(surface, ox, y_draw_start, ox, y_full_end_px, color=self.axis_color, alpha=ctx.axis_alpha, thickness=ctx.ax_w, arrowhead_size=ctx.arr, progress=ctx.line_prog, bidirectional=bidi)
            elif self.y_scale == "linear" and self.y_min < 0 and self.y_max > 0:
                pos_len, neg_len = int(round((oy - y_full_end_px) * ctx.line_prog)), int(round((y_start_px - oy) * ctx.line_prog))
                if pos_len > 0:
                    surface.draw_rect((ox - ctx.ax_w * 0.5, oy - pos_len, ctx.ax_w, pos_len), color=self.axis_color[:3], alpha=ctx.axis_alpha / 255.0)
                if neg_len > 0:
                    surface.draw_rect((ox - ctx.ax_w * 0.5, oy, ctx.ax_w, neg_len), color=self.axis_color[:3], alpha=ctx.axis_alpha / 255.0)
            else:
                y_end_px = y_draw_start - (y_draw_start - y_full_end_px) * ctx.line_prog
                rect_y = Rect(0, 0, ctx.ax_w, max(1.0, y_draw_start - y_end_px))
                rect_y.midbottom = (ox, y_draw_start)
                surface.draw_rect(rect_y, color=self.axis_color[:3], alpha=ctx.axis_alpha / 255.0)

    @staticmethod
    def _tick_ink_box(
        ax: float, ay: float, w: float, anchor_str: str,
        single_h: float, font_top_margin: float, font_bottom_margin: float,
    ) -> Tuple[float, float, float, float]:
        """Internal helper to tick ink box."""
        norm = anchor_str.lower().replace("_", "").replace("-", "")
        bx = ax - w * 0.5 if norm in ("center", "midtop", "midbottom", "topcenter", "bottomcenter") else (ax - w if "right" in norm else ax)
        by = ay if "top" in norm else (ay - single_h * 0.5 if norm in ("center", "midleft", "midright") else ay - single_h)
        return (bx, by + font_top_margin, bx + w, by + single_h - font_bottom_margin)

    def _plan_x_tick_labels(self, ctx: _AxisRenderCtx, oy: float, visible_x_ticks: list) -> list:
        """Internal helper to plan x tick labels."""
        if not (self.show_tick_labels and visible_x_ticks):
            return []
        if self.tick_side == "positive":
            anchor, pos_y = "midbottom", (oy - ctx.tl - ctx.x_offset_px) + ctx.font_bottom_margin
        else:
            anchor, pos_y = "midtop", (oy + ctx.tl + ctx.x_offset_px) - ctx.font_top_margin

        lbl_candidates = [
            (xv, px_i, fmt := self._format_tick(xv, "x"), ctx.tick_font.measure(fmt)[0])
            for xv, px_i in visible_x_ticks
            if not (self.skip_zero_label and abs(xv) < 1e-9)
        ]
        x_stride = 1
        if len(lbl_candidates) >= 2:
            min_dx = min(abs(lbl_candidates[i + 1][1] - lbl_candidates[i][1]) for i in range(len(lbl_candidates) - 1))
            max_lw = max(item[3] for item in lbl_candidates)
            min_pad = max(8.0 * ctx.sc, 10.0 * ctx.g_scale * ctx.sc)
            if min_dx > 1e-3 and (max_lw + min_pad) > min_dx:
                x_stride = int(math.ceil((max_lw + min_pad) / min_dx))

        planned_x_labels, last_lbl_right = [], None
        min_pad = max(6.0 * ctx.sc, 8.0 * ctx.g_scale * ctx.sc)
        is_top_twin = self.x_axis_position == "top"
        for idx, (_, px_i, fmt, lw) in enumerate(lbl_candidates):
            if (x_stride > 1 and idx % x_stride != 0) or (is_top_twin and abs(px_i - ctx.tl_x) < max(lw * 0.5 + 8.0 * ctx.sc, ctx.arr_head_len * 0.8)):
                continue
            if last_lbl_right is not None and (px_i - lw * 0.5) < (last_lbl_right + min_pad):
                continue
            planned_x_labels.append((px_i, pos_y, anchor, fmt, self._tick_ink_box(px_i, pos_y, lw, anchor, ctx.single_h, ctx.font_top_margin, ctx.font_bottom_margin)))
            last_lbl_right = px_i + lw * 0.5
        return planned_x_labels

    def _draw_x_ticks_and_plan(self, ctx: _AxisRenderCtx, x_major, x_minor_ticks) -> list:
        """Internal helper to draw x ticks and plan."""
        layout, surface = ctx.layout, ctx.surface
        ox, oy = layout["ox"], layout["oy"]
        x_start_px, x_full_end_px, has_arrow_x_start = layout["x_start_px"], layout["x_full_end_px"], layout["has_arrow_x_start"]
        x_dy1, x_dy2, _, _, x_mdy1, x_mdy2, _, _ = layout["tick_offsets"]

        for xv in x_minor_ticks:
            if (self.exclude_negative and xv < -1e-9) or (self.skip_zero_tick and abs(xv) < 1e-9):
                continue
            px, _ = self._to_px_float(xv, self.y_min, ctx.tl_x, ctx.tl_y, ctx.w_px, ctx.h_px)
            px_i = int(round(px))
            if px_i < int(ctx.tl_x) - 1 or px_i > int(ctx.tl_x + ctx.w_px) + 1:
                continue
            if self.show_arrows and self.is_in_arrowhead(px_i, x_start_px, x_full_end_px, ctx.arr, bidirectional=has_arrow_x_start):
                continue
            surface.canvas.drawLine(float(px_i), float(oy + x_mdy1), float(px_i), float(oy + x_mdy2), ctx.tick_minor_paint)

        visible_x_ticks = []
        for xv in x_major:
            if (self.exclude_negative and xv < -1e-9) or (self.skip_zero_tick and abs(xv) < 1e-9):
                continue
            px, _ = self._to_px_float(xv, self.y_min, ctx.tl_x, ctx.tl_y, ctx.w_px, h_px := ctx.h_px)
            px_i = int(round(px))
            if px_i < int(ctx.tl_x) - 1 or px_i > int(ctx.tl_x + ctx.w_px) + 1:
                continue
            if self.show_arrows and self.is_in_arrowhead(px_i, x_start_px, x_full_end_px, ctx.arr, bidirectional=has_arrow_x_start):
                continue
            surface.canvas.drawLine(float(px_i), float(oy + x_dy1), float(px_i), float(oy + x_dy2), ctx.tick_paint)
            visible_x_ticks.append((xv, px_i))

        return self._plan_x_tick_labels(ctx, oy, visible_x_ticks)

    def _resolve_y_tick_label_pos(self, ctx: _AxisRenderCtx, yv: float, py_i: int) -> Tuple[float, float, str, str]:
        """Internal helper to resolve y tick label pos."""
        layout = ctx.layout
        ox, oy = layout["ox"], layout["oy"]
        fmt = self._format_tick(yv, "y")
        anchor = "midleft" if self.tick_side == "positive" else "midright"
        pos_x = (ox + ctx.tl + ctx.y_offset_px) if self.tick_side == "positive" else (ox - ctx.tl - ctx.y_offset_px)
        lbl_y, lbl_anchor = float(py_i), anchor
        if not (self.show_x_axis and abs(py_i - oy) < max(10.0 * ctx.sc, self.tick_font_size * 0.45 * ctx.sc)):
            return pos_x, lbl_y, lbl_anchor, fmt
        on_x_side = (self.tick_side != "positive" and layout["x_start_px"] < pos_x) or (self.tick_side == "positive" and pos_x < layout["x_full_end_px"])
        if not on_x_side:
            return pos_x, lbl_y, lbl_anchor, fmt
        if abs(py_i - (ctx.tl_y + ctx.h_px)) < 4.0 * ctx.sc:
            lbl_y = oy + ctx.tl + ctx.x_offset_px * 0.75
            lbl_anchor = "topright" if self.tick_side != "positive" else "topleft"
        elif abs(py_i - ctx.tl_y) < 4.0 * ctx.sc:
            lbl_y = oy - ctx.tl - ctx.x_offset_px * 0.75
            lbl_anchor = "bottomright" if self.tick_side != "positive" else "bottomleft"
        return pos_x, lbl_y, lbl_anchor, fmt

    def _draw_y_ticks_and_plan(self, ctx: _AxisRenderCtx, y_major, y_minor_ticks) -> list:
        """Internal helper to draw y ticks and plan."""
        layout, surface = ctx.layout, ctx.surface
        ox = layout["ox"]
        y_start_px, y_full_end_px, has_arrow_y_start = layout["y_start_px"], layout["y_full_end_px"], layout["has_arrow_y_start"]
        _, _, y_dx1, y_dx2, _, _, y_mdx1, y_mdx2 = layout["tick_offsets"]

        for yv in y_minor_ticks:
            if (self.exclude_negative and yv < -1e-9) or (self.skip_zero_tick and abs(yv) < 1e-9):
                continue
            _, py = self._to_px_float(self.x_min, yv, ctx.tl_x, ctx.tl_y, ctx.w_px, ctx.h_px)
            py_i = int(round(py))
            if py_i < int(ctx.tl_y) - 1 or py_i > int(ctx.tl_y + ctx.h_px) + 1:
                continue
            if self.show_arrows and self.is_in_arrowhead(py_i, y_start_px, y_full_end_px, ctx.arr, bidirectional=has_arrow_y_start):
                continue
            surface.canvas.drawLine(float(ox + y_mdx1), float(py_i), float(ox + y_mdx2), float(py_i), ctx.tick_minor_paint)

        planned_y_labels = []
        for yv in y_major:
            if (self.exclude_negative and yv < -1e-9) or (self.skip_zero_tick and abs(yv) < 1e-9):
                continue
            _, py = self._to_px_float(self.x_min, yv, ctx.tl_x, ctx.tl_y, ctx.w_px, ctx.h_px)
            py_i = int(round(py))
            if py_i < int(ctx.tl_y) - 1 or py_i > int(ctx.tl_y + ctx.h_px) + 1:
                continue
            if self.show_arrows and self.is_in_arrowhead(py_i, y_start_px, y_full_end_px, ctx.arr, bidirectional=has_arrow_y_start):
                continue
            surface.canvas.drawLine(float(ox + y_dx1), float(py_i), float(ox + y_dx2), float(py_i), ctx.tick_paint)

            if self.show_tick_labels and not (self.skip_zero_label and abs(yv) < 1e-9):
                pos_x, lbl_y, lbl_anchor, fmt = self._resolve_y_tick_label_pos(ctx, yv, py_i)
                lw_y = ctx.tick_font.measure(fmt)[0]
                planned_y_labels.append((pos_x, lbl_y, lbl_anchor, fmt, self._tick_ink_box(pos_x, lbl_y, lw_y, lbl_anchor, ctx.single_h, ctx.font_top_margin, ctx.font_bottom_margin)))
        return planned_y_labels

    def _draw_ticks_and_labels(self, ctx: _AxisRenderCtx, x_major, x_minor_ticks, y_major, y_minor_ticks) -> None:
        """Internal helper to draw ticks and labels."""
        tick_color_argb = _parse_color(self.tick_color, ctx.tick_op / 255.0)
        ctx.tick_paint = skia.Paint(Color=tick_color_argb, StrokeWidth=ctx.tw, StrokeCap=skia.Paint.kButt_Cap, AntiAlias=True)
        ctx.tick_minor_paint = skia.Paint(Color=tick_color_argb, StrokeWidth=max(1.0, ctx.tw * 0.75), StrokeCap=skia.Paint.kButt_Cap, AntiAlias=True)

        x_off_cfg = self.x_tick_label_offset if self.x_tick_label_offset is not None else self.tick_label_offset
        y_off_cfg = self.y_tick_label_offset if self.y_tick_label_offset is not None else self.tick_label_offset
        ctx.x_offset_px = max(6, int(min(32.0, max(8.0, float(x_off_cfg) * ctx.g_scale)) * ctx.sc))
        ctx.y_offset_px = max(6, int(min(32.0, max(8.0, float(y_off_cfg) * ctx.g_scale)) * ctx.sc))

        t_metrics = ctx.tick_font.skia_font.getMetrics() if self.show_tick_labels else None
        ctx.font_top_margin = max(0.0, float(-t_metrics.fAscent - t_metrics.fCapHeight)) if t_metrics is not None else 0.0
        ctx.font_bottom_margin = max(0.0, float(t_metrics.fDescent)) if t_metrics is not None else 0.0
        ctx.single_h = float(-t_metrics.fAscent + t_metrics.fDescent) if t_metrics is not None else 0.0

        planned_x = self._draw_x_ticks_and_plan(ctx, x_major, x_minor_ticks) if self.show_x_axis else []
        planned_y = self._draw_y_ticks_and_plan(ctx, y_major, y_minor_ticks) if self.show_y_axis else []

        if self.show_tick_labels:
            skip_x, skip_y = _helper_resolve_tick_collisions(planned_x, planned_y, ctx.layout["ox"], ctx.layout["oy"], ctx.sc, ctx.g_scale)
            for xi, (px_i, pos_y, anchor, fmt, _) in enumerate(planned_x):
                if xi not in skip_x:
                    ctx.tick_font.draw_to_canvas(ctx.surface.canvas, fmt, (px_i, pos_y), color=self.tick_label_color, anchor=anchor, alpha=ctx.tick_op / 255.0)
            for yi, (pos_x, lbl_y, lbl_anchor, fmt, _) in enumerate(planned_y):
                if yi not in skip_y:
                    ctx.tick_font.draw_to_canvas(ctx.surface.canvas, fmt, (pos_x, lbl_y), color=self.tick_label_color, anchor=lbl_anchor, alpha=ctx.tick_op / 255.0)

    def _axis_label_clearance(self, ctx: _AxisRenderCtx, base_px: float = 10.0) -> int:
        """Computes arrowhead-to-label gap scaled proportionally to the graph's logical diagonal."""
        safe_sc = max(1e-6, float(ctx.sc))
        diag = math.hypot(ctx.w_px / safe_sc, ctx.h_px / safe_sc)
        size_factor = max(0.45, min(1.35, diag / 710.2))
        return max(4, int(round(float(base_px) * size_factor * ctx.sc)))

    def _draw_origin_and_axis_labels(self, ctx: _AxisRenderCtx, y_major) -> None:
        """Internal helper to draw origin and axis labels."""
        layout, surface = ctx.layout, ctx.surface
        ox, oy = layout["ox"], layout["oy"]
        x_start_px, x_full_end_px = layout["x_start_px"], layout["x_full_end_px"]
        y_start_px, y_full_end_px = layout["y_start_px"], layout["y_full_end_px"]

        if self.origin_dot and self.x_scale == "linear" and self.y_scale == "linear":
            r = max(ctx.ax_w * 0.5 + 2.0, float(self.origin_dot_radius * ctx.sc))
            if r > 0:
                surface.draw_circle((ox, oy), radius=r, color=self.origin_dot_color[:3], alpha=ctx.tick_op / 255.0)

        if self.origin_label:
            origin_off_px = int(self.tick_label_offset * ctx.sc)
            anchor = "topright" if self.tick_side == "positive" else "topleft"
            pos_x = (ox - ctx.tl - origin_off_px) if self.tick_side == "positive" else (ox + ctx.tl + origin_off_px)
            ctx.tick_font.draw_to_canvas(surface.canvas, self.origin_label, (pos_x, oy + origin_off_px), color=self.tick_label_color, anchor=anchor, alpha=ctx.tick_op / 255.0)

        if self.axes_letter:
            letter_clearance = self._axis_label_clearance(ctx, base_px=9.0)
            if self.show_x_axis:
                ctx.label_font.draw_to_canvas(surface.canvas, "X", (x_full_end_px + letter_clearance + int(self.label_offset * ctx.sc), oy), color=self.tick_label_color, anchor="midleft", alpha=(ctx.op * ctx.title_prog) / 255.0)
            if self.show_y_axis:
                ctx.label_font.draw_to_canvas(surface.canvas, "Y", (ox, y_full_end_px - letter_clearance - int(self.label_offset * ctx.sc)), color=self.tick_label_color, anchor="midbottom", alpha=(ctx.op * ctx.title_prog) / 255.0)

        lbl_clearance = self._axis_label_clearance(ctx, base_px=10.0)
        if not self.show_labels:
            return

        title_alpha = (ctx.op * ctx.title_prog) / 255.0
        if self.x_label:
            eff_x_start = max(x_start_px, ox) if self.exclude_negative else x_start_px
            if self.x_axis_position == "top":
                cx_lbl = (ctx.tl_x + ctx.tl_x + ctx.w_px) * 0.5
                bot_lbl = oy - ctx.tl - ctx.x_offset_px - (int(24 * ctx.g_scale * ctx.sc) if self.show_tick_labels else 0) - int(self.x_label_offset * ctx.sc)
                ctx.label_font.draw_to_canvas(surface.canvas, self.x_label, (cx_lbl, bot_lbl), color=self.label_color, anchor="midbottom", alpha=title_alpha)
            elif self.exclude_negative:
                cx_lbl = (eff_x_start + x_full_end_px) * 0.5
                top_lbl = oy + ctx.x_offset_px + (int(20 * ctx.g_scale * ctx.sc) if self.show_tick_labels else 0) + int(self.x_label_offset * ctx.sc)
                ctx.label_font.draw_to_canvas(surface.canvas, self.x_label, (cx_lbl, top_lbl), color=self.label_color, anchor="midtop", alpha=title_alpha)
            else:
                ctx.label_font.draw_to_canvas(surface.canvas, self.x_label, (x_full_end_px + lbl_clearance + int(self.x_label_offset * ctx.sc), oy), color=self.label_color, anchor="midleft", alpha=title_alpha)

        if self.y_label:
            eff_y_start = min(y_start_px, oy) if self.exclude_negative else y_start_px
            if self.y_axis_position == "right":
                lbl_cy = float(ctx.tl_y + ctx.h_px * 0.5)
                max_yt_w = max(ctx.tick_font.measure(self._format_tick(yv, "y"))[0] for yv in y_major) if (self.show_tick_labels and y_major) else 0.0
                left_edge = float(ox + ctx.tl + ctx.y_offset_px + max_yt_w + int(14 * ctx.g_scale * ctx.sc) + int(self.y_label_offset * ctx.sc))
                _, text_h = ctx.label_font.measure(self.y_label)
                self._draw_rotated_label(surface, ctx.label_font, self.y_label, left_edge + float(text_h) * 0.5, lbl_cy, 90.0, title_alpha)
            elif self.exclude_negative:
                lbl_cy = float((eff_y_start + y_full_end_px) * 0.5)
                right_edge = float(ox - ctx.y_offset_px - (int(18 * ctx.g_scale * ctx.sc) if self.show_tick_labels else 0) - int(self.y_label_offset * ctx.sc))
                _, text_h = ctx.label_font.measure(self.y_label)
                self._draw_rotated_label(surface, ctx.label_font, self.y_label, right_edge - float(text_h) / 2.0, lbl_cy, -90.0, title_alpha)
            else:
                ctx.label_font.draw_to_canvas(surface.canvas, self.y_label, (ox, y_full_end_px - lbl_clearance - int(self.y_label_offset * ctx.sc)), color=self.label_color, anchor="midbottom", alpha=title_alpha)

    def _draw_rotated_label(self, surface: Surface, font, text: str, cx: float, cy: float, angle_deg: float, alpha_norm: float) -> None:
        """Internal helper to draw rotated label."""
        surface.canvas.save()
        surface.canvas.translate(cx, cy)
        surface.canvas.rotate(angle_deg)
        font.draw_to_canvas(surface.canvas, text, (0.0, 0.0), color=self.label_color, anchor="center", alpha=alpha_norm)
        surface.canvas.restore()

    def _draw_z_axis(self, ctx: _AxisRenderCtx) -> None:
        """Internal helper to draw z axis."""
        surface = ctx.surface
        ox, oy = ctx.layout["ox"], ctx.layout["oy"]
        z_rad = math.radians(float(self.z_angle))
        ux_z, uy_z = math.cos(z_rad), -math.sin(z_rad)
        z_len = min(ctx.w_px, ctx.h_px) * float(self.z_length_scale)
        z_span = max(1e-9, float(self.z_max - self.z_min))
        z_origin_t = max(0.0, min(1.0, (0.0 - self.z_min) / z_span)) if (self.z_min < 0 < self.z_max) else 0.0
        z_start_x, z_start_y = ox - ux_z * (z_len * z_origin_t), oy - uy_z * (z_len * z_origin_t)
        z_end_x, z_end_y = ox + ux_z * (z_len * (1.0 - z_origin_t)), oy + uy_z * (z_len * (1.0 - z_origin_t))

        if self.show_arrows:
            bidi_z = (not self.exclude_negative) and (self.z_min < 0 < self.z_max)
            self.draw_arrow(surface, z_start_x, z_start_y, z_end_x, z_end_y, color=self.axis_color, alpha=ctx.axis_alpha, thickness=ctx.ax_w, arrowhead_size=ctx.arr, progress=ctx.line_prog, bidirectional=bidi_z)
        else:
            surface.draw_line((z_start_x, z_start_y), (z_start_x + (z_end_x - z_start_x) * ctx.line_prog, z_start_y + (z_end_y - z_start_y) * ctx.line_prog), color=self.axis_color[:3], width=ctx.ax_w, alpha=ctx.axis_alpha / 255.0)

        if ctx.tick_op > 0 and ctx.tick_paint is not None:
            z_majors, _ = self._ticks_for_axis(self.z_min, self.z_max, self.z_step, 0, self.zticks)
            px_perp_x, px_perp_y = -uy_z, ux_z
            z_arr_pad = ctx.arr_head_len + 6.0 * ctx.sc if self.show_arrows else 4.0 * ctx.sc
            z_candidates = []
            for zv in z_majors:
                if (self.exclude_negative and zv < -1e-9) or (self.skip_zero_tick and abs(zv) < 1e-9):
                    continue
                tz = (zv - self.z_min) / z_span
                if (1.0 - tz) * z_len < z_arr_pad or (self.show_arrows and not self.exclude_negative and self.z_min < 0 < self.z_max and tz * z_len < z_arr_pad):
                    continue
                zx, zy = z_start_x + (z_end_x - z_start_x) * tz, z_start_y + (z_end_y - z_start_y) * tz
                surface.canvas.drawLine(float(zx - px_perp_x * ctx.tl * 0.7), float(zy - px_perp_y * ctx.tl * 0.7), float(zx + px_perp_x * ctx.tl * 0.7), float(zy + px_perp_y * ctx.tl * 0.7), ctx.tick_paint)
                if self.show_tick_labels and not (self.skip_zero_label and abs(zv) < 1e-9):
                    z_fmt = f"{int(round(zv))}" if abs(zv - round(zv)) < 1e-5 else f"{zv:.2f}".rstrip('0').rstrip('.')
                    zw, zh = ctx.tick_font.measure(z_fmt)
                    z_candidates.append((zx, zy, z_fmt, zw, zh))

            z_stride = 1
            if len(z_candidates) >= 2:
                dz_px = math.hypot(z_candidates[1][0] - z_candidates[0][0], z_candidates[1][1] - z_candidates[0][1])
                max_zh = max(c[4] for c in z_candidates)
                if dz_px > 1e-3 and (max_zh + 8.0 * ctx.sc) > dz_px:
                    z_stride = int(math.ceil((max_zh + 8.0 * ctx.sc) / dz_px))
            z_lbl_anchor = "midleft" if px_perp_x >= 0 else "midright"
            for idx, (zx, zy, z_fmt, _, _) in enumerate(z_candidates):
                if z_stride > 1 and (idx % z_stride != 0):
                    continue
                ctx.tick_font.draw_to_canvas(surface.canvas, z_fmt, (zx + px_perp_x * (ctx.tl + 8 * ctx.sc), zy + px_perp_y * (ctx.tl + 8 * ctx.sc)), color=self.tick_label_color, anchor=z_lbl_anchor, alpha=ctx.tick_op / 255.0)

        if self.show_labels and self.z_label and ctx.title_prog > 0:
            lbl_c = max(14, int(20 * ctx.g_scale * ctx.sc)) + (ctx.arr_head_len * 0.35 if self.show_arrows else 0)
            ctx.label_font.draw_to_canvas(surface.canvas, self.z_label, (z_end_x + ux_z * lbl_c, z_end_y + uy_z * lbl_c), color=self.label_color, anchor="center", alpha=(ctx.op * ctx.title_prog) / 255.0)

    def _draw_main_title(self, ctx: _AxisRenderCtx, cx: float) -> None:
        """Internal helper to draw main title."""
        lbl_clearance_t = self._axis_label_clearance(ctx, base_px=10.0)
        letter_clearance_t = self._axis_label_clearance(ctx, base_px=9.0)
        safe_sc = max(1e-6, float(ctx.sc))
        font = get_graph_font(self.label_font_size * 1.35, ctx.sc, ctx.w_px / safe_sc, ctx.h_px / safe_sc, name=FONT_TITLE, min_size=22)
        title_pad = int(max(16, 26 * ctx.g_scale) * ctx.sc)
        y_full_end_px = ctx.layout["y_full_end_px"]
        y_top_bound = y_full_end_px if self.show_y_axis else float(ctx.tl_y)
        axis_top_gap = int(round(max(10, 14 * ctx.g_scale) * ctx.sc))
        title_y = min(ctx.tl_y - title_pad, y_top_bound - axis_top_gap)
        if self.show_labels and self.y_label and not self.exclude_negative:
            _, y_lbl_h = ctx.label_font.measure(self.y_label)
            title_y = min(title_y, y_full_end_px - lbl_clearance_t - int(self.y_label_offset * ctx.sc) - float(y_lbl_h) - int(10 * ctx.sc))
        if self.axes_letter and self.show_y_axis:
            _, y_let_h = ctx.label_font.measure("Y")
            title_y = min(title_y, y_full_end_px - letter_clearance_t - int(self.label_offset * ctx.sc) - float(y_let_h) - int(10 * ctx.sc))
        font.draw_to_canvas(ctx.surface.canvas, self.title, (cx, title_y), color=self.label_color, anchor="midbottom", alpha=(ctx.op * ctx.title_prog) / 255.0)

    def _draw_grid(self, surface: Surface, camera=None) -> None:
        """Draws optional Cartesian major-tick gridlines once per frame pass."""
        if getattr(self, "_grid_drawn_in_pass", False):
            return
        self._grid_drawn_in_pass = True
        self._sync_auto_progress(surface)
        if not self.visible or self.opacity <= 0 or not (self.show_x_grid or self.show_y_grid):
            return

        axes_prog = self._get_axes_prog()
        if axes_prog <= 0.0:
            return
        if self._is_disappearing:
            tick_prog = axes_prog
        else:
            raw_tp = max(0.0, min(1.0, (axes_prog - 0.55) / 0.30))
            tick_prog = raw_tp * raw_tp * (3.0 - 2.0 * raw_tp)

        grid_alpha_u8 = int(round(255.0 * self.grid_alpha * (self.opacity / 255.0) * tick_prog))
        if grid_alpha_u8 <= 0:
            return

        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        tl_x, tl_y, w_px, h_px = self._compute_plot_rect(cx, cy, sc)
        if w_px <= 0.0 or h_px <= 0.0:
            return

        ox, oy = self._to_px_float(
            self.x_min if self.x_scale == "log" else 0.0,
            self.y_min if self.y_scale == "log" else 0.0,
            tl_x, tl_y, w_px, h_px,
        )
        y_pos_cfg, x_pos_cfg = self.y_axis_position, self.x_axis_position
        ox = float(tl_x + w_px) if y_pos_cfg == "right" else (float(tl_x) if y_pos_cfg == "left" else max(float(tl_x), min(float(tl_x + w_px), float(ox))))
        oy = float(tl_y) if x_pos_cfg == "top" else (float(tl_y + h_px) if x_pos_cfg == "bottom" else max(float(tl_y), min(float(tl_y + h_px), float(oy))))

        stroke_w = max(0.5, float(self.grid_width * sc))
        paint_kw: Dict[str, Any] = {
            "Style": skia.Paint.kStroke_Style,
            "Color": skia.ColorSetARGB(grid_alpha_u8, int(self.grid_color[0]), int(self.grid_color[1]), int(self.grid_color[2])),
            "StrokeWidth": stroke_w,
            "AntiAlias": True,
        }
        if self.grid_style == "dashed":
            dash_on, dash_off = max(0.5, float(6.0 * sc)), max(0.5, float(4.0 * sc))
            paint_kw["PathEffect"] = skia.DashPathEffect.Make([dash_on, dash_off], 0.0)
        elif self.grid_style == "dotted":
            paint_kw["StrokeCap"] = skia.Paint.kRound_Cap
            dot_len, dot_gap = max(0.5, float(1.0 * sc)), max(0.5, float(5.0 * sc))
            paint_kw["PathEffect"] = skia.DashPathEffect.Make([dot_len, dot_gap], 0.0)
        grid_paint = skia.Paint(**paint_kw)

        x_ref = self.x_min if self.x_scale == "log" else 0.0
        y_ref = self.y_min if self.y_scale == "log" else 0.0

        if self.show_x_grid:
            x_majors = self._get_axis_ticks_cached("x")[0]
            for xv in x_majors:
                if self.exclude_negative and xv < -1e-9:
                    continue
                gx, _ = self._to_px_float(xv, y_ref, tl_x, tl_y, w_px, h_px)
                if not math.isfinite(gx) or gx < tl_x - 0.5 or gx > tl_x + w_px + 0.5:
                    continue
                if self.show_y_axis and abs(gx - ox) < 1.5:
                    continue
                surface.canvas.drawLine(float(gx), float(tl_y), float(gx), float(tl_y + h_px), grid_paint)

        if self.show_y_grid:
            y_majors = self._get_axis_ticks_cached("y")[0]
            for yv in y_majors:
                if self.exclude_negative and yv < -1e-9:
                    continue
                _, gy = self._to_px_float(x_ref, yv, tl_x, tl_y, w_px, h_px)
                if not math.isfinite(gy) or gy < tl_y - 0.5 or gy > tl_y + h_px + 0.5:
                    continue
                if self.show_x_axis and abs(gy - oy) < 1.5:
                    continue
                surface.canvas.drawLine(float(tl_x), float(gy), float(tl_x + w_px), float(gy), grid_paint)

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the coordinate axes, grid lines, ticks, and labels onto ``surface``."""
        try:
            if not self.visible or self.opacity <= 0:
                return
            self._sync_auto_progress(surface)
            self._current_surface = surface
            cx, cy, sc = self.resolve_screen_transform(surface, camera)
            tl_x, tl_y, w_px, h_px = self._compute_plot_rect(cx, cy, sc)
            op = self.opacity
            prog = self._get_axes_prog()
            if prog <= 0.0:
                return
            if prog >= 1.0:
                self._drawn_full = True

            is_disapp = self._is_disappearing
            if is_disapp:
                line_prog, axis_alpha, tick_prog, title_prog = 1.0, int(op * prog), prog, prog
            else:
                raw_lp = min(1.0, prog / 0.55)
                line_prog = 1.0 - (1.0 - raw_lp) ** 3
                axis_alpha = op
                raw_tp = max(0.0, min(1.0, (prog - 0.55) / 0.30))
                tick_prog = raw_tp * raw_tp * (3.0 - 2.0 * raw_tp)
                raw_title = max(0.0, min(1.0, (prog - 0.75) / 0.25))
                title_prog = raw_title * raw_title * (3.0 - 2.0 * raw_title)

            self._draw_grid(surface, camera)
            safe_sc = max(1e-6, float(sc))
            g_scale = compute_graph_scale(w_px / safe_sc, h_px / safe_sc)
            tl, tls = max(1.0, float(self.tick_length * sc)), max(1.0, float(self.tick_minor_length * sc))
            ax_w, arr = max(2.5, float(self.axis_width * sc)), max(6, int(round(self.arrow_size * sc)))
            arr_head_len = int(math.ceil(arr * 1.6))
            ctx = _AxisRenderCtx(
                surface=surface,
                layout=self._compute_axis_layout((tl_x, tl_y, w_px, h_px), sc, (tl, tls, ax_w, arr_head_len)),
                tl_x=tl_x, tl_y=tl_y, w_px=w_px, h_px=h_px, sc=sc, g_scale=g_scale,
                tl=tl, tw=max(1.5, float(self.tick_width * sc)), ax_w=ax_w, arr=arr, arr_head_len=arr_head_len,
                tick_font=get_graph_font(self.tick_font_size, sc, w_px / safe_sc, h_px / safe_sc, name=FONT_BODY, min_size=20),
                label_font=get_graph_font(self.label_font_size, sc, w_px / safe_sc, h_px / safe_sc, name=FONT_TITLE, min_size=20),
                op=op, axis_alpha=axis_alpha, tick_op=int(op * max(0.0, min(1.0, self.tick_alpha)) * tick_prog),
                line_prog=line_prog, title_prog=title_prog, is_disapp=is_disapp,
            )
            x_major, x_minor_ticks = self._get_axis_ticks_cached("x")
            y_major, y_minor_ticks = self._get_axis_ticks_cached("y")
            self._draw_axes_lines_and_frame(ctx)
            if ctx.tick_op > 0:
                self._draw_ticks_and_labels(ctx, x_major, x_minor_ticks, y_major, y_minor_ticks)
                self._draw_origin_and_axis_labels(ctx, y_major)
            if self.show_z and line_prog > 0 and axis_alpha > 0:
                self._draw_z_axis(ctx)
            if self.title and title_prog > 0:
                self._draw_main_title(ctx, cx)
        finally:
            self._grid_drawn_in_pass = False

__all__ = ["_AxesRenderMixin"]
