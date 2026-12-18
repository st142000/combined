"""
Curve, Area-Fill, Dot, Head, and Formula Rendering Mixin (`_LineGraphCurveMixin`) for `LineGraph`.
"""

import math
from typing import Any, List

import skia

from engine.core.surface import Surface
from engine.typesetting import Formula
from .palettes import gradient_multicolor, normalize_unit_alpha


class _LineGraphCurveMixin:
    """Area fills, fill-between bands, glowing ribbons, markers, and formula labels for `LineGraph`."""

    def _draw_series_area_fills(
        self,
        surface: Surface,
        camera: Any,
        prepared_series: List[dict],
        tl_y: float,
        h_px: float,
        plot_clip: skia.Rect,
        graph_prog: float,
        is_disapp: bool,
    ) -> None:
        """Internal helper to draw series area fills."""
        _, raw_base_y = self.coords_to_px_float(0, max(self.y_min, min(0, self.y_max)), camera, surface=surface)
        base_y = max(float(tl_y), min(float(tl_y + h_px), float(raw_base_y)))
        for pdata in prepared_series:
            s = pdata["s"]
            draw_branches = pdata["draw_branches"]
            draw_pts = pdata["draw_pts"]
            s_fill = s.get("fill", self.fill)
            s_fill_alpha = normalize_unit_alpha(s.get("fill_alpha", self.fill_alpha), default=0.35)
            opacity_u = max(0.0, min(1.0, float(self.opacity) / 255.0))
            fill_a = max(0.0, min(1.0, s_fill_alpha * opacity_u * (graph_prog if is_disapp else 1.0)))
            if not (s_fill and len(draw_pts) >= 2 and fill_a > 0):
                continue

            colors_list = s.get("fill_colors") or [pdata["primary_color"], pdata["primary_color"]]
            c0, c1 = colors_list[0], colors_list[-1]
            min_y_val = min(p[1] for p in draw_pts)
            max_y_val = max(base_y, max(p[1] for p in draw_pts))
            shader = skia.GradientShader.MakeLinear(
                points=[(0.0, float(min_y_val)), (0.0, float(max_y_val))],
                colors=[
                    skia.ColorSetARGB(int(round(fill_a * 255.0)), int(c0[0]), int(c0[1]), int(c0[2])),
                    skia.ColorSetARGB(int(round(fill_a * 40.0)), int(c1[0]), int(c1[1]), int(c1[2])),
                ],
            )
            paint_fill = skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style, Shader=shader)
            surface.canvas.save()
            surface.canvas.clipRect(plot_clip)
            for br in draw_branches:
                if len(br) < 2:
                    continue
                fpath = skia.Path()
                fpath.moveTo(float(br[0][0]), float(base_y))
                for p in br:
                    fpath.lineTo(float(p[0]), float(p[1]))
                fpath.lineTo(float(br[-1][0]), float(base_y))
                fpath.close()
                surface.canvas.drawPath(fpath, paint_fill)
            surface.canvas.restore()

    def _draw_fill_between_overlays(
        self,
        surface: Surface,
        camera: Any,
        plot_clip: skia.Rect,
        graph_prog: float,
        is_disapp: bool,
    ) -> None:
        """Internal helper to draw fill between overlays."""
        for fb in self.fill_between:
            s1_idx, s2_idx = fb.get("s1", 0), fb.get("s2", None)
            if s1_idx >= len(self.series):
                continue
            f1 = self.series[s1_idx].get("func") or self.series[s1_idx].get("function")
            if f1 is None:
                continue
            f2 = (self.series[s2_idx].get("func") or self.series[s2_idx].get("function")) if (s2_idx is not None and s2_idx < len(self.series)) else (lambda _x: 0.0)
            fb_col = fb.get("color", (0, 200, 255))
            fb_alpha = float(fb.get("alpha", 0.25))
            if fb_alpha > 1.0:
                fb_alpha /= 255.0
            total_fb_a = fb_alpha * (self.opacity / 255.0) * (graph_prog if is_disapp else 1.0)
            if total_fb_a <= 0.0:
                continue

            fb_x_min = max(self.x_min, float(fb.get("x_min", self.x_min)))
            fb_x_max = min(self.x_max, float(fb.get("x_max", self.x_max)))
            n_samples = max(20, int(fb.get("resolution", self.resolution)))
            raw_pts1, raw_pts2 = [], []
            for i in range(n_samples):
                xv = fb_x_min + (fb_x_max - fb_x_min) * (i / max(1, n_samples - 1))
                try:
                    y1, y2 = f1(xv), (f2(xv) if callable(f2) else 0.0)
                    if math.isfinite(y1) and math.isfinite(y2):
                        raw_pts1.append((xv, y1))
                        raw_pts2.append((xv, y2))
                except (TypeError, ValueError, ZeroDivisionError, ArithmeticError, OverflowError):
                    pass

            pts1 = self.batch_coords_to_px_float(raw_pts1, camera, surface=surface)
            pts2 = self.batch_coords_to_px_float(raw_pts2, camera, surface=surface)
            if len(pts1) < 2 or len(pts2) < 2:
                continue

            fb_path = skia.Path()
            fb_path.moveTo(float(pts1[0][0]), float(pts1[0][1]))
            for p in pts1[1:]:
                fb_path.lineTo(float(p[0]), float(p[1]))
            for p in reversed(pts2):
                fb_path.lineTo(float(p[0]), float(p[1]))
            fb_path.close()
            paint_fb = skia.Paint(
                AntiAlias=True,
                Style=skia.Paint.kFill_Style,
                Color=skia.ColorSetARGB(int(round(total_fb_a * 255.0)), int(fb_col[0]), int(fb_col[1]), int(fb_col[2])),
            )
            surface.canvas.save()
            surface.canvas.clipRect(plot_clip)
            surface.canvas.drawPath(fb_path, paint_fb)
            surface.canvas.restore()

    def _draw_series_ribbons(
        self,
        surface: Surface,
        prepared_series: List[dict],
        plot_clip: skia.Rect,
        eff_sc: float,
        graph_prog: float,
        is_disapp: bool,
    ) -> None:
        """Internal helper to draw series ribbons."""
        line_alpha_norm = (self.opacity / 255.0) * (graph_prog if is_disapp else 1.0)
        if line_alpha_norm <= 0.0:
            return
        col_a = int(round(line_alpha_norm * 255.0))
        for pdata in prepared_series:
            s = pdata["s"]
            draw_branches, draw_pts, pal = pdata["draw_branches"], pdata["draw_pts"], pdata["pal"]
            base_w = max(2.0, float(s.get("line_width", self.line_width) * eff_sc))
            s_glow, c_solid = s.get("glow", self.glow), s.get("color")

            paint_line = skia.Paint(
                AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=base_w,
                StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join,
            )
            if c_solid:
                paint_line.setColor(skia.ColorSetARGB(col_a, int(c_solid[0]), int(c_solid[1]), int(c_solid[2])))
            elif pal and len(pal) >= 2 and draw_pts:
                grad_colors = [skia.ColorSetARGB(col_a, int(c[0]), int(c[1]), int(c[2])) for c in pal]
                pos = [i / max(1, len(pal) - 1) for i in range(len(pal))]
                xs_p = [float(p[0]) for p in draw_pts]
                x0, x1 = min(xs_p), max(xs_p)
                if abs(x1 - x0) >= 1e-3:
                    grad_pts = [(x0, 0.0), (x1, 0.0)]
                else:
                    ys_p = [float(p[1]) for p in draw_pts]
                    y0, y1 = min(ys_p), max(ys_p)
                    grad_pts = [(0.0, y0), (0.0, y1)] if abs(y1 - y0) >= 1e-3 else None
                if grad_pts is not None:
                    paint_line.setShader(skia.GradientShader.MakeLinear(
                        points=grad_pts, colors=grad_colors, positions=pos,
                    ))
                else:
                    paint_line.setColor(grad_colors[0])
            else:
                paint_line.setColor(skia.ColorSetARGB(col_a, 255, 255, 255))

            surface.canvas.save()
            surface.canvas.clipRect(plot_clip)
            for br in draw_branches:
                if len(br) < 2:
                    continue
                lpath = skia.Path()
                lpath.moveTo(float(br[0][0]), float(br[0][1]))
                for p in br[1:]:
                    lpath.lineTo(float(p[0]), float(p[1]))
                if s_glow:
                    bloom_paint = skia.Paint(paint_line)
                    bloom_paint.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(base_w * 1.5)))
                    bloom_paint.setAlpha(int(round(col_a * 0.45)))
                    surface.canvas.drawPath(lpath, bloom_paint)
                surface.canvas.drawPath(lpath, paint_line)
            surface.canvas.restore()

    def _draw_series_dots_and_heads(
        self,
        surface: Surface,
        camera: Any,
        prepared_series: List[dict],
        eff_sc: float,
        graph_prog: float,
        is_disapp: bool,
    ) -> None:
        """Internal helper to draw series dots and heads."""
        line_alpha_norm = (self.opacity / 255.0) * (graph_prog if is_disapp else 1.0)
        for pdata in prepared_series:
            s, draw_pts, pal = pdata["s"], pdata["draw_pts"], pdata["pal"]
            s_show_dots = s.get("show_dots", self.show_dots)
            s_dot_radius = s.get("dot_radius", self.dot_radius)
            if (self.show_dots or s_show_dots) and s_dot_radius > 0 and line_alpha_norm > 0:
                if self.smooth and "values" in s:
                    vals = s.get("values", [])
                    x_vals = [self.x_min + (self.x_max - self.x_min) * (i / max(1, len(vals) - 1)) for i in range(len(vals))]
                    dot_data = [
                        (xv, float(v)) for xv, v in zip(x_vals, vals)
                        if v is not None and math.isfinite(float(v))
                    ]
                else:
                    dot_data = pdata["pts_data"]
                r_dot = max(2.0, float(round(s_dot_radius * eff_sc)))
                span_px = max(1.0, draw_pts[-1][0] - draw_pts[0][0])
                for dx_val, dy_val in dot_data:
                    px_x, px_y = self.coords_to_px_float(dx_val, dy_val, camera, surface=surface)
                    if not is_disapp and px_x > draw_pts[-1][0]:
                        continue
                    c = s.get("color") or gradient_multicolor((px_x - draw_pts[0][0]) / span_px, pal)
                    cr, cg, cb = int(c[0]), int(c[1]), int(c[2])
                    surface.canvas.drawCircle(float(px_x), float(px_y), r_dot * 2.4, skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style, Color=skia.ColorSetARGB(int(round(line_alpha_norm * 80.0)), cr, cg, cb)))
                    surface.canvas.drawCircle(float(px_x), float(px_y), r_dot, skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style, Color=skia.ColorSetARGB(int(round(line_alpha_norm * 255.0)), cr, cg, cb)))

            s_show_head = bool(s.get("show_head_dot", self.show_head_dot))
            if s_show_head and not is_disapp and 0.0 < graph_prog < 1.0 and len(draw_pts) > 0:
                c = s.get("color") or gradient_multicolor(1.0, pal)
                r_head = max(4.0, float(round(s.get("line_width", self.line_width) * 2.4 * eff_sc)))
                bx, by = float(pdata["head_float_x"]), float(pdata["head_float_y"])
                cr, cg, cb = int(c[0]), int(c[1]), int(c[2])
                op_norm = self.opacity / 255.0
                surface.canvas.drawCircle(bx, by, r_head * 2.4, skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style, Color=skia.ColorSetARGB(int(round(op_norm * 80.0)), cr, cg, cb)))
                surface.canvas.drawCircle(bx, by, r_head, skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style, Color=skia.ColorSetARGB(int(round(op_norm * 255.0)), cr, cg, cb)))
                surface.canvas.drawCircle(bx, by, max(1.5, r_head * 0.45), skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style, Color=skia.ColorSetARGB(int(round(op_norm * 255.0)), 255, 255, 255)))

    def _draw_series_formulas(
        self,
        surface: Surface,
        prepared_series: List[dict],
        eff_sc: float,
        graph_prog: float,
        is_disapp: bool,
    ) -> None:
        """Internal helper to draw series formulas."""
        if not self.show_formula or graph_prog <= 0.0:
            return
        formula_prog = self._get_formula_prog()
        if formula_prog <= 0.0 and not is_disapp:
            return
        for pdata in prepared_series:
            s, pts, primary_color = pdata["s"], pdata["pts"], pdata["primary_color"]
            if "formula" not in s or not pts:
                continue
            target_font_size = max(16, int(round(s.get("formula_size", self.formula_size) * eff_sc)))
            glow_enabled = s.get("formula_glow", False)
            if "_formula_obj" not in s:
                s["_formula_obj"] = Formula(
                    s["formula"], font_size=target_font_size, color=primary_color,
                    glow=glow_enabled, glow_color=primary_color if glow_enabled else None,
                    setup=s.get("setup", s.get("preamble", r"\usepackage{amsmath}\usepackage{amssymb}")),
                )
            f_obj = s["_formula_obj"]
            if f_obj.font_size != target_font_size:
                f_obj.font_size = target_font_size
            if f_obj.expression != s["formula"]:
                f_obj.expression = s["formula"]
            if f_obj.color[:3] != tuple(primary_color)[:3]:
                f_obj.color = primary_color
            f_obj.symbol_progress = 1.0 if is_disapp else formula_prog
            f_obj.opacity = int(self.opacity * (graph_prog if is_disapp else formula_prog))
            f_obj.x = pts[-1][0] + max(8, int(round(16 * eff_sc)))
            f_obj.y = pts[-1][1] - f_obj.get_height() + int(f_obj.font_size * 0.4)
            f_obj.draw(surface, camera=False)


__all__ = ["_LineGraphCurveMixin"]
