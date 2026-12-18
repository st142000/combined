"""Definite integral & Riemann sum numerical visualization (RiemannArea)."""

import math
from typing import Callable, Optional, Tuple

import numpy as np
import skia

from engine.core.rect import Rect
from engine.core.surface import Surface
from engine.typesetting._spark_anim import draw_luminous_pulse_path
from .palettes import GradientPalette, gradient_multicolor, get_graph_font, compute_graph_scale, FONT_CODE
from ._riemann_math import _RiemannMathMixin
from .axes import Axes


class RiemannArea(_RiemannMathMixin, Axes):
    """
    Visualizes definite integrals via discrete Riemann sum rectangles, trapezoids, and parabolas.
    Supports standard evaluation rules:
      - "midpoint", "left", "right", "trapezoid", "simpson", "upper", "lower".
    """

    def __init__(
        self,
        func: Callable[[float], float],
        a: float,
        b: float,
        n: float = 10.0,
        evaluation: str = "midpoint",
        **opts,
    ):
        """Initialize instance state."""
        self.func, self.a, self.b, self.n, self.evaluation = func, a, b, n, evaluation
        self.palette = opts.pop("palette", "NEON")
        self.fill_opacity = opts.pop("fill_opacity", 150)
        self.outline_color = opts.pop("outline_color", None)
        self.outline_width = opts.pop("outline_width", 1)
        color = opts.pop("color", None)
        self.show_stats = bool(opts.pop("show_stats", False))
        self.stats_position = opts.pop("stats_position", "top-right")
        self.stats_pos = opts.pop("stats_pos", None)
        self.stats_font_size = int(opts.pop("stats_font_size", 18))
        self.height_progress = 1.0
        self.show_curve = bool(opts.pop("show_curve", False))
        self.curve_color = opts.pop("curve_color", (255, 255, 255))
        self.curve_width = float(opts.pop("curve_width", 4.0))
        self.curve_progress = opts.pop("curve_progress", None)
        self.show_head_dot = bool(opts.pop("show_head_dot", True))
        self.glow = bool(opts.pop("glow", False))
        axes_duration = opts.pop("axes_duration", 0.5)
        self.axes_duration = axes_duration
        self.curve_duration = opts.pop("curve_duration", 0.65)
        area_duration = opts.pop("area_duration", None)
        self.area_duration = area_duration
        graph_duration = opts.pop("graph_duration", 0.65)
        self.graph_duration = graph_duration if area_duration is None else area_duration
        self.outline_opacity = float(opts.pop("outline_opacity", 255.0))
        self.continuous_progress = float(opts.pop("continuous_progress", 0.0))
        self.highlight_intensity: float = max(0.0, float(opts.pop("highlight_intensity", 0.0)))
        self.highlight_slice = opts.pop("highlight_slice", None)
        self.highlight_slices = opts.pop("highlight_slices", None)
        self.highlight_x = opts.pop("highlight_x", None)
        self.highlight_color = opts.pop("highlight_color", (255, 220, 80))
        self.highlight_dim: float = float(opts.pop("highlight_dim", 0.35))
        self.highlight_dx_base: bool = bool(opts.pop("highlight_dx_base", True))

        opts.setdefault("x_min", -10.0)
        opts.setdefault("x_max", 10.0)
        opts.setdefault("y_min", -10.0)
        opts.setdefault("y_max", 10.0)
        opts.setdefault("width", 800)
        opts.setdefault("height", 500)
        super().__init__(axes_duration=axes_duration, graph_duration=self.graph_duration, **opts)
        self.color = color

    def _get_total_duration(self) -> float:
        """Return total duration."""
        c_dur = self.curve_duration if self.show_curve else 0.0
        a_dur = self.area_duration if self.area_duration is not None else self.graph_duration
        return max(0.0, float(self.axes_duration + c_dur + a_dur))

    def _get_axes_prog(self) -> float:
        """Return axes prog."""
        if self._is_disappearing:
            return max(0.0, min(1.0, float(self.progress)))
        if self.axes_progress is not None:
            return max(0.0, min(1.0, float(self.axes_progress)))
        total = self._get_total_duration()
        if total <= 0:
            return 1.0
        split = self.axes_duration / total
        p = max(0.0, min(1.0, float(self.progress)))
        if p >= split:
            return 1.0
        return max(0.0, p / split) if split > 0 else 1.0

    def _get_curve_prog(self) -> float:
        """Return curve prog."""
        if self._is_disappearing:
            return max(0.0, min(1.0, float(self.progress)))
        if self.curve_progress is not None:
            return max(0.0, min(1.0, float(self.curve_progress)))
        if not self.show_curve:
            return 0.0
        total = self._get_total_duration()
        if total <= 0:
            return 1.0
        axes_split = self.axes_duration / total
        curve_split = (self.axes_duration + self.curve_duration) / total
        p = max(0.0, min(1.0, float(self.progress)))
        if p <= axes_split:
            return 0.0
        if p >= curve_split:
            return 1.0
        return max(0.0, min(1.0, (p - axes_split) / (curve_split - axes_split))) if curve_split > axes_split else 1.0

    def _get_area_prog(self) -> float:
        """Return area prog."""
        if self._is_disappearing:
            return max(0.0, min(1.0, float(self.progress)))
        if self.graph_progress is not None:
            return max(0.0, min(1.0, float(self.graph_progress)))
        total = self._get_total_duration()
        if total <= 0:
            return 1.0
        start_split = ((self.axes_duration + self.curve_duration) if self.show_curve else self.axes_duration) / total
        p = max(0.0, min(1.0, float(self.progress)))
        if p <= start_split:
            return 0.0
        if p >= 1.0:
            return 1.0
        return max(0.0, min(1.0, (p - start_split) / (1.0 - start_split))) if start_split < 1.0 else 1.0

    def _get_graph_prog(self) -> float:
        """Return graph prog."""
        return self._get_area_prog()

    def _draw_continuous_area(
        self, surface: Surface, camera, w_px: float, plot_clip: skia.Rect,
        pal, anim: Tuple[float, float, float, float, float, bool],
    ) -> None:
        """Internal helper to draw continuous area."""
        zero_py, h_prog, slab_prog, cont_prog, sc, is_disapp = anim
        c_fill_a = (self.fill_opacity / 255.0) * (self.opacity / 255.0) * cont_prog * (slab_prog if is_disapp else 1.0)
        if c_fill_a <= 0.0:
            return

        surface.canvas.save()
        surface.canvas.clipRect(plot_clip)
        n_samples = max(120, int(w_px * 0.9))
        curve_pts = []
        for x_val in np.linspace(self.a, self.b, n_samples):
            try:
                y_val = self.func(float(x_val))
                if y_val is None or not math.isfinite(y_val):
                    continue
                px, py = self.coords_to_px_float(float(x_val), float(y_val), camera, surface=surface)
                curve_pts.append((float(px), float(zero_py + (py - zero_py) * h_prog)))
            except (TypeError, ValueError, ZeroDivisionError, ArithmeticError, OverflowError):
                continue

        if len(curve_pts) >= 2:
            px_start_x, px_end_x = curve_pts[0][0], curve_pts[-1][0]
            half_w = max(1.5, float(self.curve_width * sc * 0.5))
            fpath = skia.Path()
            fpath.moveTo(px_start_x, zero_py)
            fpath.lineTo(px_start_x, curve_pts[0][1])
            for pt in curve_pts[1:]:
                fpath.lineTo(pt[0], pt[1])
            fpath.lineTo(px_end_x + half_w, curve_pts[-1][1])
            fpath.lineTo(px_end_x + half_w, zero_py)
            fpath.close()

            min_y_val = min(pt[1] for pt in curve_pts)
            max_y_val = max(zero_py, max(pt[1] for pt in curve_pts))
            c_col0, c_col1 = pal[0], pal[-1]
            paint_cont = skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style)
            paint_cont.setShader(skia.GradientShader.MakeLinear(
                points=[(0.0, float(min_y_val)), (0.0, float(max_y_val))],
                colors=[
                    skia.ColorSetARGB(int(round(c_fill_a * 255.0)), int(c_col0[0]), int(c_col0[1]), int(c_col0[2])),
                    skia.ColorSetARGB(int(round(c_fill_a * 180.0)), int(c_col1[0]), int(c_col1[1]), int(c_col1[2])),
                ],
            ))
            surface.canvas.drawPath(fpath, paint_cont)
        surface.canvas.restore()

    def set_highlight(
        self,
        intensity: float,
        slice_index: Optional[int] = None,
        x: Optional[float] = None,
        color=None,
        slices=None,
    ) -> "RiemannArea":
        """Highlights specific Riemann slice(s) or the slice containing ``x`` synchronously."""
        self.highlight_intensity = max(0.0, float(intensity))
        if slice_index is not None:
            self.highlight_slice = slice_index
        if slices is not None:
            self.highlight_slices = list(slices)
        if x is not None:
            self.highlight_x = float(x)
        if color is not None:
            self.highlight_color = tuple(color[:3])
        return self

    def _has_slice_target(self) -> bool:
        """True when an explicit slice index or x coordinate filter is configured."""
        return (self.highlight_slice is not None) or (self.highlight_slices is not None) or (self.highlight_x is not None)

    def _is_slab_highlighted(self, idx: int, n_int: int, xi: float, xi_next: float) -> bool:
        """Returns True if slab ``idx`` matches active highlight filters."""
        if self.highlight_intensity <= 0.01:
            return False
        if not self._has_slice_target():
            return True
        if self.highlight_slice is not None:
            target_idx = int(n_int // 2) if self.highlight_slice == "mid" else (
                (int(self.highlight_slice) % n_int) if int(self.highlight_slice) < 0 else int(self.highlight_slice)
            )
            if idx == target_idx:
                return True
        if self.highlight_slices is not None:
            norm = {(int(s) % n_int if int(s) < 0 else int(s)) for s in self.highlight_slices}
            if idx in norm:
                return True
        if self.highlight_x is not None:
            lo, hi = min(xi, xi_next), max(xi, xi_next)
            if lo <= float(self.highlight_x) <= hi:
                return True
        return False

    def _eval_rect_slab_height(self, xi: float, xi_next: float, dx: float) -> Optional[float]:
        """Internal helper to eval rect slab height."""
        if self.evaluation in ("upper", "lower"):
            return self._eval_extremum(xi, dx, pick_max=(self.evaluation == "upper"))
        x_eval = xi if self.evaluation == "left" else (xi_next if self.evaluation == "right" else xi + dx / 2.0)
        try:
            y_eval = self.func(x_eval)
            return float(y_eval) if math.isfinite(y_eval) else None
        except (TypeError, ValueError, ZeroDivisionError, ArithmeticError, OverflowError):
            return None

    def _draw_trapezoid_slab(
        self, surface: Surface, camera, slab_x: Tuple[float, float, float, float],
        px_bounds: Tuple[float, float, float, float, float, float],
        h_prog: float, paint_fill: skia.Paint, paint_out: Optional[skia.Paint],
    ) -> Optional[skia.Path]:
        """Internal helper to draw trapezoid slab and return its path."""
        xi, xi_next, _, fraction = slab_x
        x_left, _, x_end_curr, _, _, zero_py = px_bounds
        try:
            y_left, y_right = self.func(xi), self.func(xi_next)
        except (TypeError, ValueError, ZeroDivisionError, ArithmeticError, OverflowError):
            return None
        if not (math.isfinite(y_left) and math.isfinite(y_right)):
            return None
        _, py_left = self.coords_to_px_float(0, y_left, camera, surface=surface)
        _, py_right = self.coords_to_px_float(0, y_right, camera, surface=surface)
        eff_py_left = zero_py + (py_left - zero_py) * h_prog
        eff_py_right = zero_py + (py_right - zero_py) * h_prog

        poly = skia.Path()
        poly.moveTo(x_left, zero_py)
        poly.lineTo(x_left, float(eff_py_left))
        poly.lineTo(x_end_curr, float(eff_py_left + (eff_py_right - eff_py_left) * fraction))
        poly.lineTo(x_end_curr, zero_py)
        poly.close()
        surface.canvas.drawPath(poly, paint_fill)
        if paint_out:
            surface.canvas.drawPath(poly, paint_out)
        return poly

    def _draw_simpson_slab(
        self, surface: Surface, camera, slab_x: Tuple[float, float, float, float],
        px_bounds: Tuple[float, float, float, float, float, float],
        h_prog: float, paint_fill: skia.Paint, paint_out: Optional[skia.Paint],
    ) -> Optional[skia.Path]:
        """Internal helper to draw simpson slab and return its path."""
        xi, xi_next, dx, fraction = slab_x
        x_left, x_right, x_end_curr, _, _, zero_py = px_bounds
        try:
            y0, ym, y1 = float(self.func(xi)), float(self.func(xi + dx * 0.5)), float(self.func(xi_next))
        except (TypeError, ValueError, ZeroDivisionError, ArithmeticError, OverflowError):
            return None
        if not (math.isfinite(y0) and math.isfinite(ym) and math.isfinite(y1)):
            return None

        poly = skia.Path()
        poly.moveTo(x_left, zero_py)
        for k in range(15):
            s_t = fraction * (k / 14.0)
            l0 = (s_t - 0.5) * (s_t - 1.0) / 0.5
            lm = -s_t * (s_t - 1.0) / 0.25
            l1 = s_t * (s_t - 0.5) / 0.5
            _, py_p = self.coords_to_px_float(0, l0 * y0 + lm * ym + l1 * y1, camera, surface=surface)
            poly.lineTo(float(x_left + (x_right - x_left) * s_t), float(zero_py + (py_p - zero_py) * h_prog))
        poly.lineTo(float(x_end_curr), zero_py)
        poly.close()
        surface.canvas.drawPath(poly, paint_fill)
        if paint_out:
            surface.canvas.drawPath(poly, paint_out)
        return poly

    def _draw_single_slab(
        self, surface: Surface, camera, slab_x: Tuple[float, float, float, float],
        px_bounds: Tuple[float, float, float, float, float, float],
        h_prog: float, paint_fill: skia.Paint, paint_out: Optional[skia.Paint],
    ) -> Optional[skia.Path]:
        """Internal helper to draw single slab and return its outline path."""
        if self.evaluation == "trapezoid":
            return self._draw_trapezoid_slab(surface, camera, slab_x, px_bounds, h_prog, paint_fill, paint_out)
        if self.evaluation == "simpson":
            return self._draw_simpson_slab(surface, camera, slab_x, px_bounds, h_prog, paint_fill, paint_out)

        xi, xi_next, dx, _ = slab_x
        _, _, _, x_rect_l, x_rect_r, zero_py = px_bounds
        y_eval = self._eval_rect_slab_height(xi, xi_next, dx)
        if y_eval is None:
            return None
        _, py_eval = self.coords_to_px_float(0, y_eval, camera, surface=surface)
        eff_py = zero_py + (py_eval - zero_py) * h_prog
        y_top, y_bot = min(zero_py, float(eff_py)), max(zero_py, float(eff_py))
        rect = skia.Rect(x_rect_l, y_top, x_rect_r, y_top + max(1.0, y_bot - y_top))
        surface.canvas.drawRect(rect, paint_fill)
        if paint_out:
            surface.canvas.drawRect(rect, paint_out)
        poly = skia.Path()
        poly.addRect(rect)
        return poly

    def _draw_discrete_slabs(
        self, surface: Surface, camera, plot_clip: skia.Rect, pal,
        anim: Tuple[float, float, float, float, float, bool], out_opacity_prop: float,
    ) -> None:
        """Internal helper to draw discrete slabs."""
        zero_py, h_prog, slab_prog, cont_prog, sc, is_disapp = anim
        discrete_blend = 1.0 - cont_prog
        n_int = max(1, int(self.n))
        dx = (self.b - self.a) / float(n_int)
        eased_p = (slab_prog * slab_prog * (3.0 - 2.0 * slab_prog)) if (slab_prog < 1.0 and not is_disapp) else slab_prog
        float_idx = n_int * (1.0 if is_disapp else eased_p)
        fill_a = (self.fill_opacity / 255.0) * (self.opacity / 255.0) * discrete_blend * (slab_prog if is_disapp else 1.0)
        outline_a = (self.opacity / 255.0) * out_opacity_prop * discrete_blend * (slab_prog if is_disapp else 1.0)
        hl_i = float(getattr(self, "highlight_intensity", 0.0))
        hl_col = self.highlight_color or (255, 220, 80)
        dim_factor = max(0.15, 1.0 - self.highlight_dim * min(1.0, hl_i)) if (hl_i > 0.01 and self._has_slice_target()) else 1.0

        paint_out_base = None
        if self.outline_color and outline_a > 0:
            oc = self.outline_color
            paint_out_base = skia.Paint(
                AntiAlias=True, Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(1.0, float(self.outline_width * sc)),
                Color=skia.ColorSetARGB(int(round(outline_a * dim_factor * 255.0)), int(oc[0]), int(oc[1]), int(oc[2])),
            )

        surface.canvas.save()
        surface.canvas.clipRect(plot_clip)
        half_w = max(1.5, float(self.curve_width * sc * 0.5))
        highlighted_queue = []

        for i in range(n_int):
            if not is_disapp and (i >= float_idx or slab_prog <= 0.0) and slab_prog < 1.0:
                break
            fraction = 1.0 if is_disapp else min(1.0, float_idx - i)
            xi = self.a + i * dx
            xi_next = xi + dx
            col = gradient_multicolor(i / max(1, n_int - 1) if n_int > 1 else 0.5, pal)
            px_x, _ = self.coords_to_px_float(xi, 0, camera, surface=surface)
            px_x_next, _ = self.coords_to_px_float(xi_next, 0, camera, surface=surface)
            x_left, x_right = float(px_x), float(px_x_next)
            if i == n_int - 1:
                x_right += half_w if x_right >= x_left else -half_w
            x_end_curr = x_left + (x_right - x_left) * fraction
            x_rect_l, x_rect_r = min(x_left, x_end_curr), max(x_left, x_end_curr)
            if x_rect_r - x_rect_l < 1.0:
                x_rect_r = x_rect_l + 1.0
            px_bounds = (x_left, x_right, x_end_curr, x_rect_l, x_rect_r, zero_py)
            slab_x = (xi, xi_next, dx, fraction)

            if self._is_slab_highlighted(i, n_int, xi, xi_next):
                highlighted_queue.append((col, slab_x, px_bounds))
                continue

            col_a = int(round(fill_a * dim_factor * 255.0))
            paint_fill = skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style, Color=skia.ColorSetARGB(col_a, int(col[0]), int(col[1]), int(col[2])))
            self._draw_single_slab(surface, camera, slab_x, px_bounds, h_prog, paint_fill, paint_out_base)

        for col, slab_x, px_bounds in highlighted_queue:
            blend = min(0.75, 0.45 * min(1.5, hl_i))
            hi_rgb = tuple(int(col[k] + (hl_col[k] - col[k]) * blend) for k in range(3))
            hi_alpha = min(255, int(round(min(1.0, fill_a * (1.0 + 0.55 * min(1.0, hl_i))) * 255.0)))
            paint_hi = skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style, Color=skia.ColorSetARGB(hi_alpha, *hi_rgb))
            poly = self._draw_single_slab(surface, camera, slab_x, px_bounds, h_prog, paint_hi, None)
            if poly is not None:
                draw_luminous_pulse_path(
                    surface.canvas, poly, hl_col, hl_i,
                    base_stroke=max(1.8, float(self.outline_width * sc * 1.4)), sc=sc,
                    alpha_01=min(1.0, (self.opacity / 255.0) * discrete_blend),
                )
            if self.highlight_dx_base:
                _, _, _, xr_l, xr_r, z_py = px_bounds
                base_p = skia.Path()
                base_p.moveTo(float(xr_l), float(z_py))
                base_p.lineTo(float(xr_r), float(z_py))
                draw_luminous_pulse_path(
                    surface.canvas, base_p, hl_col, min(1.5, hl_i * 1.25),
                    base_stroke=max(2.5, float(3.2 * sc)), sc=sc,
                    alpha_01=min(1.0, (self.opacity / 255.0) * discrete_blend),
                )
        surface.canvas.restore()

    def _append_curve_sample(
        self, x_val: float, camera, surface: Surface, tl_y: float, h_px: float,
        curve_branches: list, cur_branch: list,
    ) -> list:
        """Internal helper to append curve sample."""
        try:
            y_val = self.func(float(x_val))
            if y_val is None or not math.isfinite(y_val):
                raise ValueError("non-finite y")
            px, py = self.coords_to_px_float(x_val, y_val, camera, surface=surface)
            if not (math.isfinite(px) and math.isfinite(py)):
                raise ValueError("non-finite px")
        except (TypeError, ValueError, ZeroDivisionError, ArithmeticError, OverflowError):
            if len(cur_branch) >= 2:
                curve_branches.append(cur_branch)
            return []

        if cur_branch:
            prev_x, prev_y = cur_branch[-1]
            if abs(px - prev_x) <= 1e-4 and abs(py - prev_y) <= 1e-4:
                return cur_branch
            cross_asym = (prev_y < tl_y and py > tl_y + h_px) or (prev_y > tl_y + h_px and py < tl_y)
            if cross_asym and abs(py - prev_y) > h_px * 0.75:
                if len(cur_branch) >= 2:
                    curve_branches.append(cur_branch)
                return [(float(px), float(py))]
        cur_branch.append((float(px), float(py)))
        return cur_branch

    def _draw_function_curve(
        self, surface: Surface, camera, plot_bounds: Tuple[float, float, float],
        plot_clip: skia.Rect, c_prog: float, sc: float, is_disapp: bool,
    ) -> None:
        """Internal helper to draw function curve."""
        tl_y, w_px, h_px = plot_bounds
        n_samples = max(100, int(w_px * 0.8))
        xs = np.linspace(self.x_min, self.x_max, n_samples)
        float_idx = (len(xs) - 1) * c_prog
        idx0 = int(float_idx)
        frac = float_idx - idx0
        active_xs = list(xs[:idx0 + 1])
        if frac > 0 and idx0 < len(xs) - 1:
            active_xs.append(xs[idx0] + (xs[idx0 + 1] - xs[idx0]) * frac)

        curve_branches, cur_branch = [], []
        for x_val in active_xs:
            cur_branch = self._append_curve_sample(x_val, camera, surface, tl_y, h_px, curve_branches, cur_branch)
        if len(cur_branch) >= 2:
            curve_branches.append(cur_branch)

        pts = [p for br in curve_branches for p in br]
        if len(pts) < 2:
            return

        path_c = skia.Path()
        for br in curve_branches:
            path_c.moveTo(float(br[0][0]), float(br[0][1]))
            if len(br) == 2:
                path_c.lineTo(float(br[1][0]), float(br[1][1]))
            else:
                for i in range(len(br) - 1):
                    p0, p1 = br[i], br[i + 1]
                    path_c.quadTo(float(p0[0]), float(p0[1]), float((p0[0] + p1[0]) * 0.5), float((p0[1] + p1[1]) * 0.5))
                path_c.lineTo(float(br[-1][0]), float(br[-1][1]))

        c_col = self.curve_color
        c_alpha = int(round((self.opacity / 255.0) * min(1.0, c_prog * 1.5) * 255.0))
        c_width = float(self.curve_width * sc)
        c_paint = skia.Paint(
            AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, c_width),
            StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join,
            Color=skia.ColorSetARGB(c_alpha, int(c_col[0]), int(c_col[1]), int(c_col[2])),
        )
        surface.canvas.save()
        surface.canvas.clipRect(plot_clip)
        if self.glow:
            bloom_paint = skia.Paint(c_paint)
            bloom_paint.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(c_width * 1.5)))
            bloom_paint.setAlpha(int(round(c_alpha * 0.45)))
            surface.canvas.drawPath(path_c, bloom_paint)
        surface.canvas.drawPath(path_c, c_paint)
        surface.canvas.restore()

        if self.show_head_dot and not is_disapp and 0.0 < c_prog < 1.0:
            hx, hy = float(pts[-1][0]), float(pts[-1][1])
            r_head = max(4.0, float(round(self.curve_width * 2.2 * sc)))
            cr, cg, cb = int(c_col[0]), int(c_col[1]), int(c_col[2])
            op_norm = self.opacity / 255.0
            surface.canvas.drawCircle(hx, hy, r_head * 2.4, skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style, Color=skia.ColorSetARGB(int(round(op_norm * 80.0)), cr, cg, cb)))
            surface.canvas.drawCircle(hx, hy, r_head, skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style, Color=skia.ColorSetARGB(int(round(op_norm * 255.0)), cr, cg, cb)))
            surface.canvas.drawCircle(hx, hy, max(1.5, r_head * 0.45), skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style, Color=skia.ColorSetARGB(int(round(op_norm * 255.0)), 255, 255, 255)))

    def _draw_stats_hud(self, surface: Surface, tl_x: float, tl_y: float, w_px: float, h_px: float,
                        slab_prog: float, sc: float, is_disapp: bool):
        """Internal helper to draw stats hud."""
        hud_prog = slab_prog if is_disapp else max(0.0, min(1.0, (slab_prog - 0.70) / 0.30))
        if not (self.show_stats and hud_prog > 0.0):
            return
        hud_ease = 1.0 - (1.0 - hud_prog) ** 3
        exact = self.compute_exact_integral()
        approx = self.compute_approx_integral()
        err = abs(exact - approx)
        n_int = max(1, int(self.n))
        hud_lines = [
            f"∫ f(x)dx = {exact:+.4f}",
            f"∑ ({self.evaluation}) = {approx:+.4f} (n={n_int})",
            f"Error   = {err:.4e}",
        ]

        g_scale = compute_graph_scale(self.width, self.height)
        font = get_graph_font(self.stats_font_size, sc, self.width, self.height, name=FONT_CODE, min_size=14)
        widths_and_heights = [font.measure(line) for line in hud_lines]
        max_w = int(math.ceil(max(w for w, _ in widths_and_heights))) if widths_and_heights else 0
        line_h = int(math.ceil(widths_and_heights[0][1])) if widths_and_heights else 16
        pad_x, pad_y = int(round(12 * sc * g_scale)), int(round(8 * sc * g_scale))
        box_w = max_w + pad_x * 2
        box_h = line_h * len(hud_lines) + pad_y * 2 + int(round(4 * sc * (len(hud_lines) - 1)))
        pos_map = {
            "top-left": (float(tl_x + 16.0 * sc), float(tl_y + 12.0 * sc)),
            "top-center": (float(tl_x + (w_px - box_w) * 0.5), float(tl_y + 12.0 * sc)),
            "bottom-right": (float(tl_x + w_px - box_w - 14.0 * sc), float(tl_y + h_px - box_h - 14.0 * sc)),
        }
        hud_x, hud_y = (int(self.stats_pos[0]), int(self.stats_pos[1])) if self.stats_pos is not None else pos_map.get(
            self.stats_position, (float(tl_x + w_px - box_w - 14.0 * sc), float(tl_y + 12.0 * sc))
        )

        hud_alpha = (self.opacity / 255.0) * hud_ease
        surface.draw_rect(
            Rect(hud_x, hud_y, box_w, box_h),
            color=(10, 16, 26), border_radius=float(6.0 * sc), border_color=(0, 200, 255),
            border_width=max(1.0, float(1.2 * sc)), alpha=0.96 * hud_alpha,
        )
        curr_y = hud_y + pad_y
        for line in hud_lines:
            font.draw_to_canvas(surface.canvas, line, (float(hud_x + pad_x), float(curr_y)), color=(220, 240, 255), anchor="topleft", alpha=hud_alpha)
            curr_y += line_h + int(round(4 * sc))

    def draw(self, surface: Surface, camera=None):
        """Renders Riemann rectangles/trapezoids along the curve onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        self._sync_auto_progress(surface)
        self._current_surface = surface

        axes_prog = self._get_axes_prog()
        c_prog = self._get_curve_prog()
        slab_prog = self._get_area_prog()
        if axes_prog <= 0.0 and c_prog <= 0.0 and slab_prog <= 0.0:
            return

        is_disapp = self._is_disappearing
        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        tl_x, tl_y, w_px, h_px = self._compute_plot_rect(cx, cy, sc)
        clip_pad = max(6.0, float(self.curve_width * sc * 1.5))
        clip_w, clip_h = w_px + clip_pad * 2.0, h_px + clip_pad * 2.0
        if clip_w <= 0.0 or clip_h <= 0.0:
            return
        plot_clip = skia.Rect(tl_x - clip_pad, tl_y - clip_pad, tl_x - clip_pad + clip_w, tl_y - clip_pad + clip_h)

        cont_prog = max(0.0, min(1.0, float(self.continuous_progress)))
        out_opacity_prop = float(self.outline_opacity) / 255.0
        pal = (self.color if isinstance(self.color, list) else [self.color, self.color]) if self.color is not None else GradientPalette.get(self.palette)
        h_prog = float(self.height_progress)
        _, zero_py = self.coords_to_px_float(0, max(self.y_min, min(0, self.y_max)), camera, surface=surface)
        zero_py = float(zero_py)

        self._draw_grid(surface, camera)
        anim = (zero_py, h_prog, slab_prog, cont_prog, sc, is_disapp)
        if slab_prog > 0.0 and cont_prog > 0.0:
            self._draw_continuous_area(surface, camera, w_px, plot_clip, pal, anim)
        if slab_prog > 0.0 and self.n >= 1 and cont_prog < 1.0:
            self._draw_discrete_slabs(surface, camera, plot_clip, pal, anim, out_opacity_prop)

        super().draw(surface, camera)

        if self.show_curve and c_prog > 0.0:
            self._draw_function_curve(surface, camera, (tl_y, w_px, h_px), plot_clip, c_prog, sc, is_disapp)
        self._draw_stats_hud(surface, tl_x, tl_y, w_px, h_px, slab_prog, sc, is_disapp)

    def to_3d_revolution(
        self,
        axis: str = "x",
        sweep_progress: float = 1.0,
        discrete: bool = True,
        match_screen_scale: bool = True,
        **opts,
    ):
        """Creates a ``SolidOfRevolution3D`` matching this Riemann area's curve, bars, and screen scale."""
        from engine.geometry.three_d.bridge import SolidOfRevolution3D

        if match_screen_scale:
            _, _, w_px, h_px = self._compute_plot_rect(self.x, self.y, self.scale)
            ox_w, oy_w = self.coords_to_world(0.0, 0.0)
            x_scale = w_px / max(1e-9, self.x_max - self.x_min)
            y_scale = h_px / max(1e-9, self.y_max - self.y_min)
            offset = (ox_w, -oy_w)
        else:
            x_scale, y_scale, offset = 1.0, 1.0, (0.0, 0.0)

        pal = (self.color if isinstance(self.color, list) else [self.color]) if self.color is not None else GradientPalette.get(self.palette)
        opts.setdefault("fill_color", tuple(int(c) for c in pal[0][:3]))
        opts.setdefault("discrete_disks", max(1, int(self.n)) if discrete else None)
        opts.setdefault("evaluation", self.evaluation)
        return SolidOfRevolution3D(
            func=self.func,
            x_range=(self.a, self.b),
            axis=axis,
            sweep_progress=sweep_progress,
            x_scale=x_scale,
            y_scale=y_scale,
            profile_offset=offset,
            **opts,
        )


Axes.register_widget_factory("RiemannArea", RiemannArea)

__all__ = ["RiemannArea"]
