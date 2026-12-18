"""
Continuous mathematical functions f(x) and line graphs.
Features 16x MSAA curve ribbons, dynamic glows, area fills, tangents, and intersections.
"""

import math
from typing import List, Tuple, Optional

import skia

from engine.core.surface import Surface
from ._function_curves import _LineGraphCurveMixin
from ._function_extrema import GraphExtremum, _LineGraphExtremaMixin
from ._function_overlays import _LineGraphOverlayMixin
from .axes import Axes
from .overlays import Tangent, Secant, ProjectionLines, IntersectionMarker
from .palettes import GradientPalette


class LineGraph(_LineGraphCurveMixin, _LineGraphExtremaMixin, _LineGraphOverlayMixin, Axes):
    """
    Professional Line Graph system, building upon the Axes framework.
    Features elegant line rendering, glow effects, beautiful gradient fills,
    and tangent/intersection markers.
    """

    def __init__(
        self,
        x=0, y=0, width=900, height=500,
        x_min: float = -10.0, x_max: float = 10.0,
        y_min: float = None, y_max: float = None,
        series: list = None,
        resolution: int = 300,
        **opts,
    ):
        """Initialize instance state."""
        final_y_min, final_y_max = self._compute_initial_y_bounds(
            series, x_min, x_max, y_min, y_max, resolution, opts.get("x_scale", "linear")
        )
        self.series = series or []
        self.resolution = resolution
        self.line_width = float(opts.pop("line_width", 4.0))
        self.glow = bool(opts.pop("glow", False))
        self.fill = bool(opts.pop("fill", False))
        self.fill_alpha = float(opts.pop("fill_alpha", 0.35))
        self.smooth = bool(opts.pop("smooth", True))
        self.show_dots = bool(opts.pop("show_dots", False))
        self.dot_radius = int(opts.pop("dot_radius", 6))
        self.show_head_dot = bool(opts.pop("show_head_dot", True))
        self.curve_progress: Optional[float] = opts.pop("curve_progress", None)
        self.overlay_progress: Optional[float] = opts.pop("overlay_progress", None)
        self.show_formula = bool(opts.pop("show_formula", False))
        self.formula_size = int(opts.pop("formula_size", 38))
        self.formula_duration = opts.pop("formula_duration", 0.4) if self.show_formula else 0.0
        self.tangents = list(opts.pop("tangents", None) or [])
        self.secants = list(opts.pop("secants", None) or [])
        self.projections = list(opts.pop("projections", None) or [])
        self.fill_between = list(opts.pop("fill_between", None) or [])
        self.intersections = list(opts.pop("intersections", None) or [])

        super().__init__(
            x=x, y=y, width=width, height=height,
            x_min=x_min, x_max=x_max, y_min=final_y_min, y_max=final_y_max, **opts,
        )

    @staticmethod
    def _sample_x_grid(v_min: float, v_max: float, count: int, scale: str = "linear") -> List[float]:
        """Internal helper to sample x grid."""
        steps = max(1, count - 1)
        if scale == "log" and v_min > 0 and v_max > v_min:
            l0, l1 = math.log10(v_min), math.log10(v_max)
            return [10 ** (l0 + (l1 - l0) * (i / steps)) for i in range(count)]
        return [v_min + (v_max - v_min) * (i / steps) for i in range(count)]

    @staticmethod
    def _collect_finite_samples(fn, xs) -> List[float]:
        """Evaluates `fn` across `xs`, keeping only finite real outputs."""
        vals = []
        for xv in xs:
            try:
                yv = fn(xv)
                if yv is not None and math.isfinite(yv):
                    vals.append(float(yv))
            except (TypeError, ValueError, ZeroDivisionError, ArithmeticError, OverflowError):
                pass
        return vals

    @classmethod
    def _extract_series_y_values(cls, s: dict, x_min: float, x_max: float, resolution: int, x_scale: str) -> List[float]:
        """Internal helper to extract series y values."""
        func = s.get("func") or s.get("function")
        if func:
            return cls._collect_finite_samples(func, cls._sample_x_grid(x_min, x_max, resolution, x_scale))
        if s.get("parametric") or ("x_func" in s and "y_func" in s):
            return cls._collect_finite_samples(
                s.get("y_func"), cls._sample_x_grid(s.get("t_min", x_min), s.get("t_max", x_max), resolution),
            )
        vals = []
        for v in s.get("values", []):
            try:
                fv = float(v)
                if math.isfinite(fv):
                    vals.append(fv)
            except (TypeError, ValueError):
                pass
        return vals

    @classmethod
    def _compute_initial_y_bounds(
        cls, series, x_min: float, x_max: float, y_min: Optional[float],
        y_max: Optional[float], resolution: int, x_scale: str,
    ) -> Tuple[float, float]:
        """Internal helper to compute initial y bounds."""
        all_vals = []
        for s in (series or ()):
            all_vals.extend(cls._extract_series_y_values(s, x_min, x_max, resolution, x_scale))

        if y_min is None and y_max is None:
            if all_vals:
                abs_max = max(abs(min(all_vals)), abs(max(all_vals)))
                final_y_max = abs_max * 1.1
                final_y_min = -final_y_max
            else:
                final_y_min, final_y_max = -10.0, 10.0
        else:
            final_y_min = y_min if y_min is not None else (min(0, min(all_vals)) if all_vals else 0)
            final_y_max = y_max if y_max is not None else (max(all_vals) * 1.1 if all_vals else 10.0)

        if final_y_min == final_y_max:
            final_y_min -= 1
            final_y_max += 1
        return final_y_min, final_y_max

    def attach_tangent(self, series_index: int = 0, x_target: float = 0.0, length: int = 100, color=(255, 255, 255), **kwargs):
        """Attach tangent."""
        tangent = Tangent(series_index=series_index, x_target=x_target, length=length, color=color, **kwargs)
        self.tangents.append(tangent)
        return tangent

    def attach_secant(self, series_index: int = 0, x1: float = 0.0, x2: float = 1.0, length: Optional[float] = None, color=(255, 200, 50), **kwargs):
        """Attach secant."""
        secant = Secant(series_index=series_index, x1=x1, x2=x2, length=length, color=color, **kwargs)
        self.secants.append(secant)
        return secant

    def attach_projection(self, series_index: int = 0, x_target: float = 0.0, **kwargs):
        """Attach projection."""
        proj = ProjectionLines(series_index=series_index, x_target=x_target, **kwargs)
        self.projections.append(proj)
        return proj

    _FILL_BETWEEN_KEYS = frozenset({"x_min", "x_max", "resolution"})
    _SERIES_KEYS = frozenset({
        "func", "function", "parametric", "x_func", "y_func", "t_min", "t_max",
        "values", "palette", "color", "fill", "fill_alpha", "fill_colors",
        "line_width", "glow", "show_dots", "dot_radius", "show_head_dot", "label",
        "formula", "formula_size", "formula_glow", "preamble", "setup",
    })

    def attach_fill_between(self, s1: int = 0, s2: Optional[int] = None, color=(0, 200, 255), alpha: float = 0.25, **kwargs):
        """Attach fill between."""
        unknown = set(kwargs) - self._FILL_BETWEEN_KEYS
        if unknown:
            raise TypeError(f"attach_fill_between() got unexpected keyword argument(s): {', '.join(sorted(unknown))}")
        fb = {"s1": s1, "s2": s2, "color": color, "alpha": alpha, **kwargs}
        self.fill_between.append(fb)
        return fb

    def update_series(self, index: int, **kwargs):
        """Update series."""
        unknown = set(kwargs) - self._SERIES_KEYS
        if unknown:
            raise TypeError(f"update_series() got unexpected keyword argument(s): {', '.join(sorted(unknown))}")
        if 0 <= index < len(self.series):
            self.series[index].update(kwargs)

    def track_intersection(self, series_index_1: int, series_index_2: int, color=(255, 255, 255), radius: int = 8, **kwargs):
        """Track intersection."""
        marker = IntersectionMarker(series_index_1, series_index_2, color=color, radius=radius, **kwargs)
        self.intersections.append(marker)
        return marker

    @staticmethod
    def _catmull_rom_spline(p0, p1, p2, p3, num_points=10):
        """Internal helper to catmull rom spline."""
        pts = []
        for i in range(num_points):
            t = i / num_points
            t2, t3 = t * t, t * t * t
            x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
            y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
            pts.append((x, y))
        return pts

    @staticmethod
    def _smooth_points(points, num_interp=10):
        """Internal helper to smooth points."""
        if len(points) < 3:
            return points
        p_first = (2 * points[0][0] - points[1][0], 2 * points[0][1] - points[1][1])
        p_last = (2 * points[-1][0] - points[-2][0], 2 * points[-1][1] - points[-2][1])
        extended = [p_first] + points + [p_last]
        smoothed = []
        for i in range(len(extended) - 3):
            smoothed.extend(LineGraph._catmull_rom_spline(extended[i], extended[i + 1], extended[i + 2], extended[i + 3], num_interp))
        smoothed.append(points[-1])
        return smoothed

    # ── Series sampling & branch reveal helpers ──────────────────

    @staticmethod
    def _append_seg_point(segments_data: list, cur_seg: list, pt: Optional[Tuple[float, float]]) -> None:
        """Internal helper to append seg point."""
        if pt is not None:
            cur_seg.append(pt)
            return
        if len(cur_seg) >= 2:
            segments_data.append(list(cur_seg))
        cur_seg.clear()

    def _sample_series_segments(self, s: dict) -> List[List[Tuple[float, float]]]:
        """Internal helper to sample series segments."""
        segments_data: List[List[Tuple[float, float]]] = []
        cur_seg: List[Tuple[float, float]] = []
        func = s.get("func") or s.get("function")
        if func:
            for xv in self._sample_x_grid(self.x_min, self.x_max, self.resolution, self.x_scale):
                try:
                    yv = func(xv)
                    pt = (xv, float(yv)) if (yv is not None and math.isfinite(yv)) else None
                except (TypeError, ValueError, ZeroDivisionError, ArithmeticError, OverflowError):
                    pt = None
                self._append_seg_point(segments_data, cur_seg, pt)
            self._append_seg_point(segments_data, cur_seg, None)
            return segments_data

        if s.get("parametric") or ("x_func" in s and "y_func" in s):
            x_fn, y_fn = s.get("x_func"), s.get("y_func")
            for tv in self._sample_x_grid(s.get("t_min", self.x_min), s.get("t_max", self.x_max), self.resolution):
                try:
                    xv, yv = x_fn(tv), y_fn(tv)
                    pt = (float(xv), float(yv)) if (xv is not None and yv is not None and math.isfinite(xv) and math.isfinite(yv)) else None
                except (TypeError, ValueError, ZeroDivisionError, ArithmeticError, OverflowError):
                    pt = None
                self._append_seg_point(segments_data, cur_seg, pt)
            self._append_seg_point(segments_data, cur_seg, None)
            return segments_data

        vals = s.get("values", [])
        if len(vals) < 2:
            return segments_data
        for x, y in zip(self._sample_x_grid(self.x_min, self.x_max, len(vals)), vals):
            pt = (x, float(y)) if (y is not None and math.isfinite(y)) else None
            self._append_seg_point(segments_data, cur_seg, pt)
        self._append_seg_point(segments_data, cur_seg, None)
        if self.smooth and len(segments_data) == 1 and len(segments_data[0]) >= 3:
            segments_data[0] = self._smooth_points(segments_data[0], num_interp=max(5, self.resolution // len(vals)))
        return segments_data

    @staticmethod
    def _split_asymptotes_px(raw_px, tl_y: float, h_px: float) -> List[List[Tuple[float, float]]]:
        """Internal helper to split asymptotes px."""
        branches = []
        cur = []
        top_lim = float(tl_y)
        bot_lim = float(tl_y + h_px)
        y_clamp_lo = top_lim - max(100.0, float(h_px) * 3.0)
        y_clamp_hi = bot_lim + max(100.0, float(h_px) * 3.0)

        for px, py in raw_px:
            if not (math.isfinite(px) and math.isfinite(py)):
                if len(cur) >= 2:
                    branches.append(cur)
                cur = []
                continue
            c_pt = (float(px), max(y_clamp_lo, min(y_clamp_hi, float(py))))
            if cur:
                prev_x, prev_y = cur[-1]
                if abs(c_pt[0] - prev_x) <= 1e-4 and abs(c_pt[1] - prev_y) <= 1e-4:
                    continue
                cross_opp = ((prev_y < top_lim and c_pt[1] > bot_lim) or (prev_y > bot_lim and c_pt[1] < top_lim))
                if cross_opp and abs(c_pt[1] - prev_y) > float(h_px) * 0.75:
                    if len(cur) >= 2:
                        branches.append(cur)
                    cur = [c_pt]
                    continue
            cur.append(c_pt)
        if len(cur) >= 2:
            branches.append(cur)
        return branches

    @staticmethod
    def _apply_branch_reveal(all_branches, pts, raw_gp: float, is_disapp: bool):
        """Internal helper to apply branch reveal."""
        if is_disapp:
            return all_branches, pts[-1][0], pts[-1][1]
        eased_gp = (raw_gp * raw_gp * (3.0 - 2.0 * raw_gp)) if raw_gp < 1.0 else 1.0
        float_idx = (len(pts) - 1) * eased_gp
        target_count = int(float_idx) + 1
        frac = float_idx - int(float_idx)

        draw_branches = []
        consumed = 0
        head_x, head_y = pts[0]
        for br in all_branches:
            if consumed >= target_count:
                break
            take = min(len(br), target_count - consumed)
            sub = list(br[:take])
            head_x, head_y = sub[-1]
            if take < len(br) and consumed + take == target_count and frac > 0:
                ex = br[take - 1][0] + (br[take][0] - br[take - 1][0]) * frac
                ey = br[take - 1][1] + (br[take][1] - br[take - 1][1]) * frac
                sub.append((float(ex), float(ey)))
                head_x, head_y = ex, ey
            if len(sub) >= 2:
                draw_branches.append(sub)
            consumed += take
        return draw_branches, head_x, head_y

    def _prepare_series_curves(self, surface: Surface, camera, tl_y: float, h_px: float, eff_graph_prog: float, is_disapp: bool):
        """Internal helper to prepare series curves."""
        prepared = []
        for s in self.series:
            segments_data = self._sample_series_segments(s)
            if not segments_data:
                continue
            all_branches = []
            pts_data = []
            for seg in segments_data:
                pts_data.extend(seg)
                raw_px = self.batch_coords_to_px_float(seg, camera, surface=surface)
                all_branches.extend(self._split_asymptotes_px(raw_px, tl_y, h_px))
            pts = [pt for br in all_branches for pt in br]
            if len(pts) < 2:
                continue
            draw_branches, head_x, head_y = self._apply_branch_reveal(all_branches, pts, eff_graph_prog, is_disapp)
            draw_pts = [pt for br in draw_branches for pt in br]
            if len(draw_pts) < 2:
                continue
            pal = GradientPalette.get(s.get("palette", "NEON"))
            primary_color = s.get("color") or pal[0]
            prepared.append({
                "s": s,
                "pts_data": pts_data,
                "pts": pts,
                "draw_branches": draw_branches,
                "draw_pts": draw_pts,
                "head_float_x": head_x,
                "head_float_y": head_y,
                "pal": pal,
                "primary_color": primary_color,
            })
        return prepared

    def _get_graph_prog(self) -> float:
        """Return curve drawing progress, honoring explicit ``curve_progress`` when set."""
        if self._is_disappearing:
            return max(0.0, min(1.0, float(self.progress)))
        if self.curve_progress is not None:
            return max(0.0, min(1.0, float(self.curve_progress)))
        return super()._get_graph_prog()

    def draw(self, surface: Surface, camera=None):
        """Renders the plotted function curve, asymptotes, and markers onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        self._sync_auto_progress(surface)
        self._current_surface = surface
        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        graph_prog = self._get_graph_prog()
        if graph_prog <= 0.0:
            super().draw(surface, camera)
            return

        eff_sc = sc
        tl_x, tl_y, w_px, h_px = self._compute_plot_rect(cx, cy, sc)
        clip_pad = max(6.0, float(self.line_width * eff_sc * 1.5))
        plot_clip = skia.Rect(float(tl_x - clip_pad), float(tl_y - clip_pad), float(tl_x + w_px + clip_pad), float(tl_y + h_px + clip_pad))
        is_disapp = self._is_disappearing

        prepared_series = self._prepare_series_curves(surface, camera, tl_y, h_px, graph_prog, is_disapp)

        self._draw_grid(surface, camera)
        if w_px + clip_pad * 2.0 > 0 and h_px + clip_pad * 2.0 > 0:
            self._draw_series_area_fills(surface, camera, prepared_series, tl_y, h_px, plot_clip, graph_prog, is_disapp)
            self._draw_fill_between_overlays(surface, camera, plot_clip, graph_prog, is_disapp)

        super().draw(surface, camera)

        if w_px + clip_pad * 2.0 > 0 and h_px + clip_pad * 2.0 > 0:
            self._draw_series_ribbons(surface, prepared_series, plot_clip, eff_sc, graph_prog, is_disapp)
        self._draw_series_dots_and_heads(surface, camera, prepared_series, eff_sc, graph_prog, is_disapp)
        self._draw_series_formulas(surface, prepared_series, eff_sc, graph_prog, is_disapp)

        if is_disapp:
            ov_fade = graph_prog
        elif self.overlay_progress is not None:
            ov_fade = max(0.0, min(1.0, float(self.overlay_progress)))
        elif graph_prog >= 1.0:
            ov_fade = 1.0
        elif graph_prog > 0.85:
            u = (graph_prog - 0.85) / 0.15
            ov_fade = u * u * (3.0 - 2.0 * u)
        else:
            ov_fade = 0.0
        overlay_alpha = int(round(self.opacity * ov_fade))
        if ov_fade > 0.0 and overlay_alpha > 0:
            placed_badges: list = []
            if self.tangents:
                self._draw_tangent_overlays(surface, camera, sc, eff_sc, overlay_alpha, placed_badges)
            if self.secants:
                self._draw_secant_overlays(surface, camera, sc, eff_sc, overlay_alpha, placed_badges)
            if self.projections:
                self._draw_projection_overlays(surface, camera, sc, eff_sc, overlay_alpha, placed_badges)
            if self.intersections:
                self._draw_intersection_overlays(surface, camera, sc, eff_sc, overlay_alpha, placed_badges)

    def set_overlay_highlight(self, target, intensity: float, color=None, part=None) -> "LineGraph":
        """Sets synchronized highlight intensity on matching overlay instances or tags."""
        for group in (self.tangents, self.secants, self.projections, self.intersections):
            for ov in group:
                if ov is target or (isinstance(target, str) and getattr(ov, "tag", None) == target):
                    if hasattr(ov, "set_highlight"):
                        ov.set_highlight(intensity, color=color, part=part)
        return self

    def to_3d_revolution(
        self,
        series_index: int = 0,
        x_range: Optional[Tuple[float, float]] = None,
        inner_series_index: Optional[int] = None,
        axis: str = "x",
        sweep_progress: float = 1.0,
        match_screen_scale: bool = True,
        **opts,
    ):
        """Rotates a 2D curve (or washer region between two series) into a 3D solid of revolution."""
        from engine.geometry.three_d.bridge import SolidOfRevolution3D

        s_outer = self.series[series_index]
        f_outer = s_outer.get("func") or s_outer.get("function")
        if f_outer is None:
            raise ValueError("LineGraph.to_3d_revolution() requires a functional series ('func').")
        f_inner = None
        if inner_series_index is not None:
            s_in = self.series[inner_series_index]
            f_inner = s_in.get("func") or s_in.get("function")

        if match_screen_scale:
            _, _, w_px, h_px = self._compute_plot_rect(self.x, self.y, self.scale)
            ox_w, oy_w = self.coords_to_world(0.0, 0.0)
            x_scale = w_px / max(1e-9, self.x_max - self.x_min)
            y_scale = h_px / max(1e-9, self.y_max - self.y_min)
            offset = (ox_w, -oy_w)
        else:
            x_scale, y_scale, offset = 1.0, 1.0, (0.0, 0.0)

        xr = x_range if x_range is not None else (self.x_min, self.x_max)
        s_col = s_outer.get("color", (0, 220, 255))
        opts.setdefault("fill_color", tuple(int(c) for c in s_col[:3]))
        return SolidOfRevolution3D(
            func=f_outer,
            inner_func=f_inner,
            x_range=xr,
            axis=axis,
            sweep_progress=sweep_progress,
            x_scale=x_scale,
            y_scale=y_scale,
            profile_offset=offset,
            **opts,
        )


Axes.register_widget_factory("LineGraph", LineGraph)
Axes.register_widget_factory("Tangent", Tangent)
Axes.register_widget_factory("Secant", Secant)
Axes.register_widget_factory("ProjectionLines", ProjectionLines)

__all__ = ["LineGraph", "GraphExtremum"]
