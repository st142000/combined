"""
Polar coordinate system and dynamic harmonic function plotting r = f(theta).
Features radial and angular ticks, concentric grid circles, dynamic tracer vectors,
polar area fills, and polar tangent line analysis.
"""

import math
from typing import List, Tuple, Callable
import skia

from engine.core.rect import Rect
from engine.core.surface import Surface
from .palettes import get_graph_font, compute_graph_scale, normalize_unit_alpha, FONT_BODY, FONT_CODE
from .axes import Axes


# ════════════════════════════════════════════════════════════════════
# POLAR GRAPH
# ════════════════════════════════════════════════════════════════════

class PolarGraph(Axes):
    """
    Pedagogical Polar Graph system with concentric grid rings and radial spokes.
    Supports dynamic harmonic rose curves r(theta, t), rotating radius tracer arms,
    polar area fills, and polar differential tangent vectors.
    """
    def __init__(
        self,
        func: Callable[[float], float],
        theta_min: float = 0.0,
        theta_max: float = 2.0 * math.pi,
        resolution: int = 200,
        width: int = 500,
        height: int = 500,
        x: int = 0,
        y: int = 0,
        r_max: float = 10.0,
        r_min: float = 0.0,
        **opts,
    ):
        """Initialize instance state."""
        self.func = func
        self.theta_min, self.theta_max, self.resolution = theta_min, theta_max, resolution
        self.r_max, self.r_min = r_max, r_min
        color = opts.pop("color", (0, 255, 200))
        line_width = opts.pop("line_width", 4.0)
        self._init_polar_style(color, opts)

        if self.show_polar_grid:
            opts.setdefault("show_x_axis", False)
            opts.setdefault("show_y_axis", False)
        equal_aspect = opts.pop("equal_aspect", True)
        super().__init__(
            x=x, y=y, width=width, height=height,
            x_min=-r_max, x_max=r_max, y_min=-r_max, y_max=r_max,
            equal_aspect=equal_aspect, **opts,
        )
        self.color, self.line_width = color, line_width

    def _init_polar_style(self, color: Tuple, opts: dict) -> None:
        """Internal helper to init polar style."""
        self.glow = bool(opts.pop("glow", True))
        self.fill = bool(opts.pop("fill", False))
        self.fill_alpha = normalize_unit_alpha(opts.pop("fill_alpha", 0.22), default=0.22)
        self.fill_color = opts.pop("fill_color", None) or color
        self.show_radius_vector = bool(opts.pop("show_radius_vector", True))
        self.tracer_theta = opts.pop("tracer_theta", None)
        self.show_tracer_label = bool(opts.pop("show_tracer_label", False))
        self.show_tangent = bool(opts.pop("show_tangent", False))
        self.tangent_theta = opts.pop("tangent_theta", None)
        self.tangent_length = float(opts.pop("tangent_length", 90.0))
        self.tangent_color = opts.pop("tangent_color", None) or (255, 220, 80)
        has_polar_grid = "show_polar_grid" in opts
        has_show_grid = "show_grid" in opts
        sg_val = opts.pop("show_grid", None)
        if has_polar_grid:
            self.show_polar_grid = bool(opts.pop("show_polar_grid"))
        elif has_show_grid:
            self.show_polar_grid = bool(sg_val)
        else:
            self.show_polar_grid = True
        self.theta_direction = int(opts.pop("theta_direction", 1))
        self.theta_offset = float(opts.pop("theta_offset", 0.0))
        self.rlabel_position = float(opts.pop("rlabel_position", 22.5))
        radial_ticks = int(opts.pop("radial_ticks", 4))
        angular_ticks = int(opts.pop("angular_ticks", 12))
        rticks, thetaticks = opts.pop("rticks", None), opts.pop("thetaticks", None)
        self.rticks = rticks if rticks is not None else [self.r_max * (i / radial_ticks) for i in range(1, radial_ticks + 1)]
        self.thetaticks = thetaticks if thetaticks is not None else [360.0 * (i / angular_ticks) for i in range(angular_ticks)]
        self.polar_grid_color = opts.pop("polar_grid_color", (100, 140, 190))
        self.polar_grid_alpha = int(opts.pop("polar_grid_alpha", 110))
        self.show_polar_labels = bool(opts.pop("show_polar_labels", True))

    def update_func(self, new_func: Callable[[float], float]):
        """Dynamically updates the mathematical polar radius function r(theta)."""
        self.func = new_func

    @property
    def show_grid(self) -> bool:
        """Mirrors ``show_polar_grid`` so polar charts expose a consistent grid flag."""
        return bool(self.show_polar_grid)

    @show_grid.setter
    def show_grid(self, value: bool) -> None:
        self.show_polar_grid = bool(value)

    def _transform_theta(self, theta: float) -> float:
        """Internal helper to transform theta."""
        return self.theta_direction * theta + self.theta_offset

    def _draw_polar_grid(self, surface: Surface, camera):
        """Internal helper to draw polar grid."""
        axes_prog = self._get_axes_prog()
        if axes_prog <= 0.0:
            return
        self._current_surface = surface
        ox, oy = self.coords_to_px_float(0, 0, camera, surface=surface)
        _, _, sc = self.resolve_screen_transform(surface, camera)
        is_disapp = self._is_disappearing
        rx, _ = self.coords_to_px_float(self.r_max, 0, camera, surface=surface)
        r_max_px = float(abs(rx - ox))

        self._draw_polar_rings_and_spokes(surface, camera, ox, oy, r_max_px, sc, axes_prog, is_disapp)
        self._draw_polar_tick_labels(surface, camera, sc, axes_prog, is_disapp)

    def _draw_polar_rings_and_spokes(
        self, surface: Surface, camera, ox: float, oy: float, r_max_px: float,
        sc: float, axes_prog: float, is_disapp: bool
    ):
        """Internal helper to draw polar rings and spokes."""
        num_rings = len(self.rticks)
        for i, r_val in enumerate(self.rticks):
            if r_val < self.r_min or r_val > self.r_max:
                continue
            rx, _ = self.coords_to_px_float(r_val, 0, camera, surface=surface)
            r_px = float(abs(rx - ox))
            if is_disapp:
                ring_eased, ring_a = 1.0, int(self.polar_grid_alpha * (self.opacity / 255.0) * axes_prog)
            else:
                stagger_prog = max(0.0, min(1.0, (axes_prog - (i / max(1, num_rings)) * 0.24) / 0.36))
                ring_eased = 1.0 - (1.0 - stagger_prog) ** 3
                ring_a = int(round(self.polar_grid_alpha * (self.opacity / 255.0) * stagger_prog))
            if ring_a > 0 and ring_eased > 0.001:
                surface.draw_circle((ox, oy), radius=r_px * ring_eased, color=self.polar_grid_color[:3], width=max(1.0, 1.0 * sc), alpha=ring_a / 255.0)

        for deg in self.thetaticks:
            display_angle = self._transform_theta(math.radians(deg))
            if is_disapp:
                ray_eased, ray_a = 1.0, int(self.polar_grid_alpha * (self.opacity / 255.0) * axes_prog)
            else:
                ray_raw = max(0.0, min(1.0, (axes_prog - 0.18) / 0.44))
                ray_eased = 1.0 - (1.0 - ray_raw) ** 3
                ray_a = int(round(self.polar_grid_alpha * (self.opacity / 255.0) * ray_raw))
            if ray_a > 0 and ray_eased > 0.001:
                ex, ey = self.coords_to_px_float(self.r_max * math.cos(display_angle), self.r_max * math.sin(display_angle), camera, surface=surface)
                surface.draw_line((ox, oy), (ox + (ex - ox) * ray_eased, oy + (ey - oy) * ray_eased), color=self.polar_grid_color[:3], width=max(1.0, 1.0 * sc), alpha=ray_a / 255.0)

        if is_disapp:
            outer_eased, outer_a = 1.0, int(self.polar_grid_alpha * (self.opacity / 255.0) * axes_prog)
        else:
            outer_raw = max(0.0, min(1.0, (axes_prog - 0.25) / 0.38))
            outer_eased = 1.0 - (1.0 - outer_raw) ** 3
            outer_a = int(round(self.polar_grid_alpha * (self.opacity / 255.0) * outer_raw))
        if outer_a > 0 and outer_eased > 0.001:
            surface.draw_circle((ox, oy), radius=r_max_px * outer_eased, color=self.polar_grid_color[:3], width=max(1.5, 2.0 * sc), alpha=outer_a / 255.0)

    def _draw_polar_tick_labels(self, surface: Surface, camera, sc: float, axes_prog: float, is_disapp: bool):
        """Internal helper to draw polar tick labels."""
        tick_prog = axes_prog if is_disapp else max(0.0, min(1.0, (axes_prog - 0.62) / 0.34))
        if not (self.show_polar_labels and tick_prog > 0):
            return
        lbl_alpha = (self.opacity / 255.0) * tick_prog
        r_font = get_graph_font(22, sc, self.width, self.height, name=FONT_BODY, min_size=16)
        label_angle_rad = self._transform_theta(math.radians(self.rlabel_position))
        for r_val in self.rticks:
            if self.r_min <= r_val <= self.r_max:
                lx, ly = self.coords_to_px_float(r_val * math.cos(label_angle_rad), r_val * math.sin(label_angle_rad), camera, surface=surface)
                r_font.draw_to_canvas(surface.canvas, f"{r_val:g}", (float(lx), float(ly)), color=self.polar_grid_color, anchor="center", alpha=lbl_alpha)

        th_font = get_graph_font(24, sc, self.width, self.height, name=FONT_BODY, min_size=17)
        for deg in self.thetaticks:
            display_angle = self._transform_theta(math.radians(deg))
            lx, ly = self.coords_to_px_float(self.r_max * 1.14 * math.cos(display_angle), self.r_max * 1.14 * math.sin(display_angle), camera, surface=surface)
            th_font.draw_to_canvas(surface.canvas, f"{deg:g}°", (float(lx), float(ly)), color=self.polar_grid_color, anchor="center", alpha=lbl_alpha)

    def _draw_polar_title(self, surface: Surface, camera, cx: float, tl_y: float, w_px: float, h_px: float, sc: float):
        """Internal helper to draw polar title."""
        axes_prog = self._get_axes_prog()
        if axes_prog <= 0:
            return
        is_disapp_ax = self._is_disappearing
        if is_disapp_ax:
            title_prog = axes_prog
        else:
            raw_tp = max(0.0, min(1.0, (axes_prog - 0.75) / 0.25))
            title_prog = raw_tp * raw_tp * (3.0 - 2.0 * raw_tp)
        if title_prog <= 0:
            return
        safe_sc = max(1e-6, float(sc))
        g_scale = compute_graph_scale(w_px / safe_sc, h_px / safe_sc)
        th_font = get_graph_font(24, sc, self.width, self.height, name=FONT_BODY, min_size=17)
        _, th_lbl_h = th_font.measure("0°")
        _, top_ang_y = self.coords_to_px_float(0.0, self.r_max * 1.14, camera, surface=surface)
        t_font = get_graph_font(self.label_font_size * 1.35, sc, w_px / safe_sc, h_px / safe_sc, min_size=22)
        title_pad = int(max(14, 18 * g_scale) * sc)
        title_y = min(tl_y - title_pad, top_ang_y - th_lbl_h * 0.5 - title_pad)
        t_font.draw_to_canvas(surface.canvas, self.title, (cx, title_y), color=self.label_color, anchor="midbottom", alpha=(self.opacity * title_prog) / 255.0)

    def _sample_polar_points(self, surface: Surface, camera, current_theta_max: float, eased_gp: float, is_disapp: bool) -> List[Tuple[float, float]]:
        """Internal helper to sample polar points."""
        pts = []
        n_steps = max(3, int(self.resolution if is_disapp else max(3, self.resolution * eased_gp)))
        for i in range(n_steps):
            theta = self.theta_min + (current_theta_max - self.theta_min) * (i / max(1, n_steps - 1))
            display_angle = self._transform_theta(theta)
            try:
                r = self.func(theta)
            except (TypeError, ValueError, ZeroDivisionError, ArithmeticError, OverflowError):
                continue
            if r is None or not math.isfinite(r):
                continue
            px, py = self.coords_to_px_float(r * math.cos(display_angle), r * math.sin(display_angle), camera, surface=surface)
            if not pts or (abs(px - pts[-1][0]) > 1e-4 or abs(py - pts[-1][1]) > 1e-4):
                pts.append((px, py))
        return pts

    def _draw_polar_curve_and_fill(self, surface: Surface, pts: List[Tuple[float, float]], ox: float, oy: float, sc: float, curve_alpha: float):
        """Internal helper to draw polar curve and fill."""
        if curve_alpha <= 0.0:
            return
        if self.fill and len(pts) >= 3:
            fc = self.fill_color
            eff_fa = max(0.0, min(1.0, normalize_unit_alpha(self.fill_alpha, default=0.22) * float(curve_alpha)))
            fill_path = skia.Path()
            fill_path.moveTo(float(ox), float(oy))
            for p in pts:
                fill_path.lineTo(float(p[0]), float(p[1]))
            fill_path.close()
            surface.canvas.drawPath(
                fill_path,
                skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style, Color=skia.ColorSetARGB(max(0, min(255, int(round(eff_fa * 255.0)))), int(fc[0]), int(fc[1]), int(fc[2])))
            )

        if len(pts) >= 2:
            path = skia.Path()
            path.moveTo(float(pts[0][0]), float(pts[0][1]))
            for p in pts[1:]:
                path.lineTo(float(p[0]), float(p[1]))

            line_w = max(2.0, float(self.line_width * sc))
            col_a = max(0, min(255, int(round(max(0.0, min(1.0, float(curve_alpha))) * 255.0))))
            col_r, col_g, col_b = int(self.color[0]), int(self.color[1]), int(self.color[2])
            paint = skia.Paint(
                AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=line_w,
                Color=skia.ColorSetARGB(col_a, col_r, col_g, col_b),
                StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join,
            )
            if self.glow:
                bloom_paint = skia.Paint(paint)
                bloom_paint.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(line_w * 1.5)))
                bloom_paint.setAlpha(int(round(col_a * 0.45)))
                surface.canvas.drawPath(path, bloom_paint)
            surface.canvas.drawPath(path, paint)

    def _draw_polar_tangent_line(
        self, surface: Surface, camera, th_t: float, sc: float, curve_alpha: float
    ) -> None:
        """Internal helper to draw polar tangent line."""
        h = 1e-5
        phi = self._transform_theta(th_t)
        try:
            r0 = float(self.func(th_t))
            r_plus = float(self.func(th_t + h))
            r_minus = float(self.func(th_t - h))
        except (ValueError, ZeroDivisionError, OverflowError, ArithmeticError, TypeError):
            return
        if not (math.isfinite(r0) and math.isfinite(r_plus) and math.isfinite(r_minus)):
            return
        dr = (r_plus - r_minus) / (2.0 * h)
        d_phi = float(self.theta_direction)
        dx_math = dr * math.cos(phi) - r0 * d_phi * math.sin(phi)
        dy_math = dr * math.sin(phi) + r0 * d_phi * math.cos(phi)

        p_cx, p_cy = self.coords_to_px_float(r0 * math.cos(phi), r0 * math.sin(phi), camera, surface=surface)
        p_tx, p_ty = self.coords_to_px_float(r0 * math.cos(phi) + dx_math, r0 * math.sin(phi) + dy_math, camera, surface=surface)
        if not (math.isfinite(p_cx) and math.isfinite(p_cy) and math.isfinite(p_tx) and math.isfinite(p_ty)):
            return
        m_px = (p_ty - p_cy) / (p_tx - p_cx) if p_tx != p_cx else float('inf')
        l_half = float(self.tangent_length * sc / 2.0)
        if m_px != float('inf'):
            tdx = l_half / math.sqrt(1.0 + m_px ** 2)
            tdy = m_px * tdx
        else:
            tdx, tdy = 0.0, l_half
        surface.draw_line(
            (int(round(p_cx - tdx)), int(round(p_cy - tdy))),
            (int(round(p_cx + tdx)), int(round(p_cy + tdy))),
            color=self.tangent_color, width=max(1.5, float(2.4 * sc)), alpha=curve_alpha * 0.95
        )

    def _draw_polar_tracer_badge(
        self, surface: Surface, hx: float, hy: float, r_active: float, th_active: float,
        plot_rect: Tuple[float, float, float, float], sc: float, curve_alpha: float
    ) -> None:
        """Internal helper to draw polar tracer badge."""
        tl_x, tl_y, w_px, h_px = plot_rect
        deg_val = math.degrees(th_active) % 360.0
        coord_str = f"r={r_active:.2f}, θ={deg_val:.1f}°"
        g_scale = compute_graph_scale(self.width, self.height)
        font = get_graph_font(18, sc, self.width, self.height, name=FONT_CODE, min_size=14)
        tw, th = font.measure(coord_str)
        pw = int(math.ceil(tw)) + int(round(12 * sc * g_scale))
        ph = int(math.ceil(th)) + int(round(6 * sc * g_scale))

        badge_x = float(hx + 12.0 * sc)
        if badge_x + pw > tl_x + w_px - 8.0 * sc:
            badge_x = float(hx - pw - 12.0 * sc)
        badge_x = max(float(tl_x + 8.0 * sc), min(float(tl_x + w_px - pw - 8.0 * sc), badge_x))

        badge_y = float(hy - math.ceil(th) - 8.0 * sc)
        if badge_y < tl_y + 8.0 * sc:
            badge_y = float(hy + 12.0 * sc)
        badge_y = max(float(tl_y + 8.0 * sc), min(float(tl_y + h_px - ph - 8.0 * sc), badge_y))

        alpha_norm = max(0.0, min(1.0, curve_alpha / 255.0 if curve_alpha > 1 else curve_alpha))
        surface.draw_rect(
            Rect(badge_x, badge_y, pw, ph),
            color=(12, 18, 30), border_radius=float(4.0 * sc), border_color=(0, 220, 255),
            border_width=max(1.0, float(1.0 * sc)), alpha=0.94 * alpha_norm
        )
        font.draw_to_canvas(
            surface.canvas, coord_str,
            (float(badge_x + 6.0 * sc * g_scale), float(badge_y + 3.0 * sc * g_scale)),
            color=(240, 250, 255), anchor="topleft",
            alpha=0.94 * alpha_norm
        )

    def _draw_polar_tracer_and_tangent(
        self, surface: Surface, camera, pts: List[Tuple[float, float]],
        origin_px: Tuple[float, float], plot_rect: Tuple[float, float, float, float],
        sc: float, tracer_state: Tuple[float, float, float, bool],
    ) -> None:
        """Internal helper to draw polar tracer and tangent."""
        curve_alpha, graph_prog, current_theta_max, is_disapp = tracer_state
        if len(pts) < 2 or curve_alpha <= 0.0:
            return
        ox, oy = origin_px
        is_drawing = (graph_prog < 1.0 and not is_disapp)
        if is_drawing:
            hx, hy = pts[-1]
            th_active = current_theta_max
            show_rad_vec = True
        elif self.tracer_theta is not None:
            th_active = float(self.tracer_theta)
            show_rad_vec = self.show_radius_vector
        else:
            hx, hy = pts[-1]
            th_active = current_theta_max
            show_rad_vec = self.show_radius_vector

        try:
            r_active = float(self.func(th_active))
        except (ValueError, ZeroDivisionError, OverflowError, ArithmeticError, TypeError):
            return
        if not math.isfinite(r_active):
            return
        if not is_drawing and self.tracer_theta is not None:
            disp_a = self._transform_theta(th_active)
            hx, hy = self.coords_to_px_float(r_active * math.cos(disp_a), r_active * math.sin(disp_a), camera, surface=surface)
            if not (math.isfinite(hx) and math.isfinite(hy)):
                return

        if show_rad_vec:
            surface.draw_line((ox, oy), (hx, hy), color=self.color, width=max(1.2, float(2.0 * sc)), alpha=curve_alpha * 0.85)

        rad = max(4.5, float(5.8 * sc))
        col_r, col_g, col_b = int(self.color[0]), int(self.color[1]), int(self.color[2])
        surface.canvas.drawCircle(float(hx), float(hy), rad * 2.6, skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style, Color=skia.ColorSetARGB(int(round(curve_alpha * 90.0)), col_r, col_g, col_b)))
        surface.canvas.drawCircle(float(hx), float(hy), rad, skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style, Color=skia.ColorSetARGB(int(round(curve_alpha * 255.0)), col_r, col_g, col_b)))
        surface.canvas.drawCircle(float(hx), float(hy), max(1.5, rad * 0.45), skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style, Color=skia.ColorSetARGB(int(round(curve_alpha * 240.0)), 255, 255, 255)))

        active_tan_th = self.tangent_theta if self.tangent_theta is not None else (self.tracer_theta if self.show_tangent else None)
        if self.show_tangent and active_tan_th is not None and not is_drawing:
            self._draw_polar_tangent_line(surface, camera, float(active_tan_th), sc, curve_alpha)
        if self.show_tracer_label and not is_drawing:
            self._draw_polar_tracer_badge(surface, hx, hy, r_active, th_active, plot_rect, sc, curve_alpha)

    def draw(self, surface: Surface, camera=None):
        """Renders polar grid, curve, and angular labels onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        self._sync_auto_progress(surface)
        self._current_surface = surface
        if self.show_polar_grid:
            self._draw_polar_grid(surface, camera)

        orig_title = self.title
        if self.title and self.show_polar_grid and self.show_polar_labels:
            self.title = ""
        super().draw(surface, camera)
        self.title = orig_title

        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        tl_x, tl_y, w_px, h_px = self._compute_plot_rect(cx, cy, sc)
        if self.title and self.show_polar_grid and self.show_polar_labels:
            self._draw_polar_title(surface, camera, cx, tl_y, w_px, h_px, sc)

        graph_prog = self._get_graph_prog()
        if graph_prog <= 0.0:
            return
        if graph_prog >= 1.0:
            self._drawn_full = True

        is_disapp = self._is_disappearing
        eased_gp = graph_prog if is_disapp else ((graph_prog * graph_prog * (3.0 - 2.0 * graph_prog)) if graph_prog < 1.0 else 1.0)
        current_theta_max = self.theta_max if is_disapp else (self.theta_min + (self.theta_max - self.theta_min) * eased_gp)
        ox, oy = self.coords_to_px_float(0, 0, camera, surface=surface)

        pts = self._sample_polar_points(surface, camera, current_theta_max, eased_gp, is_disapp)
        curve_alpha = (self.opacity / 255.0) * (graph_prog if is_disapp else 1.0)
        self._draw_polar_curve_and_fill(surface, pts, ox, oy, sc, curve_alpha)
        self._draw_polar_tracer_and_tangent(
            surface, camera, pts, (ox, oy), (tl_x, tl_y, w_px, h_px), sc,
            (curve_alpha, graph_prog, current_theta_max, is_disapp),
        )


__all__ = ["PolarGraph"]
