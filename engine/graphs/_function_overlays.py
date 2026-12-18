"""
Differential Overlay Rendering Mixin (`Tangent`, `Secant`, `ProjectionLines`,
`IntersectionMarker`) and HUD Badge Placement for `LineGraph`.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Tuple

import skia

from engine.core.rect import Rect
from engine.core.surface import Surface
from engine.typesetting._spark_anim import draw_luminous_pulse_path
from .overlays import IntersectionMarker, ProjectionLines, Secant, Tangent
from .palettes import FONT_CODE, get_graph_font


@dataclass(slots=True)
class _HudBadgeStyle:
    """Visual container styling for floating graph HUD badges."""

    bg_color: Tuple[int, int, int] = (14, 20, 32)
    border_radius_px: int = 4
    bg_alpha: Optional[float] = None
    border_color: Optional[Tuple[int, int, int]] = None
    border_width: Optional[int] = None


class _LineGraphOverlayMixin:
    """Overlay renderers (tangents, secants, projections, intersections, HUD badges) for `LineGraph`."""

    @staticmethod
    def _place_badge(placed_badges: list, bx: float, by: float, bw: float, bh: float, eff_sc: float) -> Tuple[float, float]:
        """Internal helper to place badge."""
        gap = max(4.0, 6.0 * eff_sc)
        candidates = [(0.0, 0.0)]
        for step in range(1, 7):
            dy_step = step * (bh + gap)
            candidates.append((0.0, -dy_step))
            candidates.append((0.0, dy_step))
        for ox_s, oy_s in candidates:
            cx0, cy0 = bx + ox_s, by + oy_s
            overlaps = any(
                not (cx0 + bw <= px0 - 2 or cx0 >= px0 + pw0 + 2 or cy0 + bh <= py0 - 2 or cy0 >= py0 + ph0 + 2)
                for (px0, py0, pw0, ph0) in placed_badges
            )
            if not overlaps:
                placed_badges.append((cx0, cy0, bw, bh))
                return cx0, cy0
        placed_badges.append((bx, by, bw, bh))
        return bx, by

    @staticmethod
    def _draw_hud_badge(
        surface: Surface,
        font: Any,
        text: str,
        pos: Tuple[float, float],
        text_color: Tuple[int, ...],
        render_ctx: Tuple[int, float],
        placed_badges: list,
        size: Tuple[int, int, float, float],
        style: Optional[_HudBadgeStyle] = None,
    ) -> None:
        """Internal helper to draw hud badge."""
        bx0, by0 = pos
        alpha_255, eff_sc = render_ctx
        bw, bh, pad_x, pad_y = size
        st = style if style is not None else _HudBadgeStyle()
        rx, ry = _LineGraphOverlayMixin._place_badge(placed_badges, bx0, by0, float(bw), float(bh), eff_sc)
        rect_kwargs: dict = {
            "color": st.bg_color,
            "border_radius": st.border_radius_px,
            "alpha": st.bg_alpha if st.bg_alpha is not None else (alpha_255 * 0.9) / 255.0,
        }
        if st.border_color is not None:
            rect_kwargs["border_color"] = st.border_color
        if st.border_width is not None:
            rect_kwargs["border_width"] = st.border_width
        surface.draw_rect(Rect(int(round(rx)), int(round(ry)), bw, bh), **rect_kwargs)
        font.draw_to_canvas(
            surface.canvas, text, (float(rx + pad_x), float(ry + pad_y)),
            color=text_color, anchor="topleft", alpha=alpha_255 / 255.0,
        )

    @staticmethod
    def _draw_glow_dot(
        surface: Surface, px_x: float, px_y: float, radius: float,
        color, alpha_255: int, halo_scale: float = 2.2, halo_alpha_ratio: float = 0.35,
    ) -> None:
        """Internal helper to draw glow dot."""
        surface.draw_circle((px_x, px_y), radius=radius * halo_scale, color=color, alpha=(alpha_255 * halo_alpha_ratio) / 255.0)
        surface.draw_circle((px_x, px_y), radius=radius, color=color, alpha=alpha_255 / 255.0)
        surface.draw_circle((px_x, px_y), radius=max(1.0, radius * 0.45), color=(255, 255, 255), alpha=alpha_255 / 255.0)

    def _badge_metrics(self, font: Any, label_str: str, eff_sc: float, px_pad: int = 4, py_pad: int = 2) -> Tuple[int, int, float, float]:
        """Internal helper to badge metrics."""
        tw, th = font.measure(label_str)
        pad_x, pad_y = float(round(px_pad * eff_sc)), float(round(py_pad * eff_sc))
        bw = int(math.ceil(tw)) + int(round(px_pad * 2 * eff_sc))
        bh = int(math.ceil(th)) + int(round(py_pad * 2 * eff_sc))
        return bw, bh, pad_x, pad_y

    @staticmethod
    def _glow_segment(
        surface: Surface, p0: Tuple[float, float], p1: Tuple[float, float],
        overlay: Any, default_color: Tuple[int, ...], width: float, eff_sc: float, alpha_255: int,
    ) -> None:
        """Draws optional 4-tier luminous highlight along a straight graph overlay segment."""
        hl_i = float(getattr(overlay, "highlight_intensity", 0.0))
        if hl_i <= 0.01:
            return
        seg = skia.Path()
        seg.moveTo(float(p0[0]), float(p0[1]))
        seg.lineTo(float(p1[0]), float(p1[1]))
        col = getattr(overlay, "highlight_color", None) or default_color
        draw_luminous_pulse_path(
            surface.canvas, seg, col, hl_i,
            base_stroke=max(1.5, float(width)), sc=eff_sc, alpha_01=alpha_255 / 255.0,
        )

    def _draw_tangent_overlays(self, surface: Surface, camera, sc: float, eff_sc: float, tangent_alpha: int, placed_badges: list) -> None:
        """Internal helper to draw tangent overlays."""
        for tangent in self.tangents:
            if tangent.series_index >= len(self.series):
                continue
            func = self.series[tangent.series_index].get("func") or self.series[tangent.series_index].get("function")
            if func is None:
                continue
            x_target, h = tangent.x_target, 1e-5
            try:
                y0 = func(x_target)
                m_math = (func(x_target + h) - func(x_target - h)) / (2.0 * h)
                if not (math.isfinite(y0) and math.isfinite(m_math)):
                    continue
            except (TypeError, ValueError, ZeroDivisionError, ArithmeticError, OverflowError):
                continue

            px_x, py_y = self.coords_to_px_float(x_target, y0, camera, surface=surface)
            eps_x = max(1e-7, abs(x_target) * 1e-4 if self.x_scale == "log" else abs(self.x_max - self.x_min) * 1e-4)
            if self.y_scale == "log" and y0 > 0 and y0 + m_math * eps_x <= 0 and abs(m_math) > 1e-12:
                eps_x = min(eps_x, (0.25 * y0) / abs(m_math))
            px_x2, py_y2 = self.coords_to_px_float(x_target + eps_x, y0 + m_math * eps_x, camera, surface=surface)
            m_px = (py_y2 - py_y) / (px_x2 - px_x) if px_x2 != px_x else float('inf')

            l_half = max(1.0, float(tangent.length * eff_sc / 2.0))
            dx, dy = (l_half / math.sqrt(1.0 + m_px ** 2), 0.0) if m_px != float('inf') else (0.0, l_half)
            if m_px != float('inf'):
                dy = m_px * dx

            if tangent.show_projections:
                _, zero_py = self.coords_to_px_float(0, max(self.y_min, min(0, self.y_max)), camera, surface=surface)
                zero_px, _ = self.coords_to_px_float(max(self.x_min, min(0, self.x_max)), 0, camera, surface=surface)
                dash_paint = skia.Paint(
                    AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, float(1.4 * eff_sc)),
                    Color=skia.ColorSetARGB(int(round(tangent_alpha * 0.5)), int(tangent.color[0]), int(tangent.color[1]), int(tangent.color[2])),
                    PathEffect=skia.DashPathEffect.Make([5.0 * eff_sc, 3.0 * eff_sc], 0.0),
                )
                surface.canvas.drawLine(float(px_x), float(py_y), float(px_x), float(zero_py), dash_paint)
                surface.canvas.drawLine(float(px_x), float(py_y), float(zero_px), float(py_y), dash_paint)

            hl_i = float(getattr(tangent, "highlight_intensity", 0.0))
            hl_col = getattr(tangent, "highlight_color", None) or tangent.color
            lw = max(1.5, float(tangent.line_width * eff_sc))
            self._glow_segment(surface, (px_x - dx, py_y - dy), (px_x + dx, py_y + dy), tangent, tangent.color, lw, eff_sc, tangent_alpha)
            surface.draw_line((px_x - dx, py_y - dy), (px_x + dx, py_y + dy), color=tangent.color, width=lw, alpha=tangent_alpha / 255.0)
            if tangent.show_dot:
                dot_r = max(2.0, float(tangent.dot_radius * eff_sc * (1.0 + 0.35 * min(1.0, hl_i))))
                self._draw_glow_dot(
                    surface, px_x, py_y, dot_r, hl_col if hl_i > 0.1 else (tangent.dot_color or tangent.color),
                    tangent_alpha, halo_scale=2.2 + 1.2 * min(1.0, hl_i),
                )

            if tangent.show_slope:
                try:
                    label_str = tangent.slope_format.format(slope=m_math, x=x_target, y=y0)
                except (KeyError, ValueError, TypeError):
                    label_str = f"m = {m_math:+.2f}"
                font = get_graph_font(tangent.font_size, sc, self.width, self.height, name=FONT_CODE, min_size=14)
                sz = self._badge_metrics(font, label_str, eff_sc)
                badge_style = _HudBadgeStyle(
                    border_radius_px=int(round(4 * eff_sc)),
                    border_color=tuple(hl_col[:3]) if hl_i > 0.05 else None,
                    border_width=max(1, int(round(1.5 * eff_sc))) if hl_i > 0.05 else None,
                )
                self._draw_hud_badge(
                    surface, font, label_str,
                    (px_x + tangent.label_offset[0] * eff_sc - sz[2], py_y + tangent.label_offset[1] * eff_sc - sz[3]),
                    hl_col if hl_i > 0.25 else tangent.label_color, (tangent_alpha, eff_sc), placed_badges, sz,
                    badge_style,
                )

    def _draw_secant_triangle(
        self, surface: Surface, secant: Any, sc: float, eff_sc: float, sec_alpha: int,
        placed_badges: list, coords_px: Tuple[float, float, float, float, float, float], delta_math: Tuple[float, float, float, float],
    ) -> None:
        """Internal helper to draw secant triangle."""
        p1_x, p1_y, p2_x, p2_y, pc_x, pc_y = coords_px
        dx_math, dy_math, x_diff, y_diff = delta_math
        hl_i = float(getattr(secant, "highlight_intensity", 0.0))
        hl_part = str(getattr(secant, "highlight_part", "all")).lower()
        hl_col = getattr(secant, "highlight_color", None) or secant.triangle_color

        tri_path = skia.Path()
        tri_path.moveTo(float(p1_x), float(p1_y))
        tri_path.lineTo(float(pc_x), float(pc_y))
        tri_path.lineTo(float(p2_x), float(p2_y))
        tri_path.close()
        tc = secant.triangle_color
        ta = min(0.75, float(secant.triangle_alpha * (1.0 + 0.85 * min(1.0, hl_i)) * (sec_alpha / 255.0)))
        surface.canvas.drawPath(tri_path, skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style, Color=skia.ColorSetARGB(int(round(ta * 255.0)), int(tc[0]), int(tc[1]), int(tc[2]))))
        dash_paint = skia.Paint(
            AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, float(1.5 * eff_sc)),
            Color=skia.ColorSetARGB(int(round(sec_alpha * 0.7)), int(tc[0]), int(tc[1]), int(tc[2])),
            PathEffect=skia.DashPathEffect.Make([4.0 * eff_sc, 3.0 * eff_sc], 0.0),
        )
        if hl_i > 0.01 and hl_part in ("all", "dx"):
            self._glow_segment(surface, (p1_x, p1_y), (pc_x, pc_y), secant, hl_col, 2.2 * eff_sc, eff_sc, sec_alpha)
        if hl_i > 0.01 and hl_part in ("all", "dy"):
            self._glow_segment(surface, (pc_x, pc_y), (p2_x, p2_y), secant, hl_col, 2.2 * eff_sc, eff_sc, sec_alpha)
        surface.canvas.drawLine(float(p1_x), float(p1_y), float(pc_x), float(pc_y), dash_paint)
        surface.canvas.drawLine(float(pc_x), float(pc_y), float(p2_x), float(p2_y), dash_paint)

        if not secant.show_dx_dy_labels:
            return
        font = get_graph_font(max(14, secant.font_size - 1), sc, self.width, self.height, name=FONT_CODE, min_size=13)
        pad_x, pad_y = int(round(5 * eff_sc)), int(round(2 * eff_sc))
        dx_str, dy_str = f"Δx={dx_math:+.2f}", f"Δy={dy_math:+.2f}"
        dx_w, dx_h = font.measure(dx_str)
        dy_w, dy_h = font.measure(dy_str)
        dx_hi = hl_i > 0.05 and hl_part in ("all", "dx")
        dy_hi = hl_i > 0.05 and hl_part in ("all", "dy")
        badge_bg_alpha = 0.92 * max(0.0, min(1.0, sec_alpha / 255.0))
        st_dx = _HudBadgeStyle(
            bg_color=(12, 18, 30), border_radius_px=int(round(3 * eff_sc)), bg_alpha=badge_bg_alpha,
            border_color=tuple(hl_col[:3]) if dx_hi else (int(tc[0]), int(tc[1]), int(tc[2])),
            border_width=max(1, int(round((2.0 if dx_hi else 0.8) * eff_sc))),
        )
        st_dy = _HudBadgeStyle(
            bg_color=(12, 18, 30), border_radius_px=int(round(3 * eff_sc)), bg_alpha=badge_bg_alpha,
            border_color=tuple(hl_col[:3]) if dy_hi else (int(tc[0]), int(tc[1]), int(tc[2])),
            border_width=max(1, int(round((2.0 if dy_hi else 0.8) * eff_sc))),
        )
        self._draw_hud_badge(
            surface, font, dx_str,
            ((p1_x + pc_x) / 2.0 - dx_w / 2.0 - pad_x, pc_y + (5 * eff_sc if y_diff >= 0 else -dx_h - 5 * eff_sc) - pad_y),
            hl_col if dx_hi else tc, (sec_alpha, eff_sc), placed_badges,
            (int(math.ceil(dx_w)) + pad_x * 2, int(math.ceil(dx_h)) + pad_y * 2, pad_x, pad_y), st_dx,
        )
        self._draw_hud_badge(
            surface, font, dy_str,
            (pc_x + (7 * eff_sc if x_diff >= 0 else -dy_w - 7 * eff_sc) - pad_x, (pc_y + p2_y) / 2.0 - dy_h / 2.0 - pad_y),
            hl_col if dy_hi else tc, (sec_alpha, eff_sc), placed_badges,
            (int(math.ceil(dy_w)) + pad_x * 2, int(math.ceil(dy_h)) + pad_y * 2, pad_x, pad_y), st_dy,
        )

    def _draw_secant_overlays(self, surface: Surface, camera, sc: float, eff_sc: float, sec_alpha: int, placed_badges: list) -> None:
        """Internal helper to draw secant overlays."""
        for secant in self.secants:
            if secant.series_index >= len(self.series):
                continue
            func = self.series[secant.series_index].get("func") or self.series[secant.series_index].get("function")
            if func is None:
                continue
            x1, x2 = secant.x1, secant.x2
            try:
                y1, y2 = func(x1), func(x2)
                if not (math.isfinite(y1) and math.isfinite(y2)):
                    continue
            except (TypeError, ValueError, ZeroDivisionError, ArithmeticError, OverflowError):
                continue

            dx_math, dy_math = x2 - x1, y2 - y1
            slope_math = (dy_math / dx_math) if abs(dx_math) > 1e-7 else float('inf')
            p1_x, p1_y = self.coords_to_px_float(x1, y1, camera, surface=surface)
            p2_x, p2_y = self.coords_to_px_float(x2, y2, camera, surface=surface)
            pc_x, pc_y = self.coords_to_px_float(x2, y1, camera, surface=surface)

            if secant.show_triangle and abs(dx_math) > 1e-4:
                self._draw_secant_triangle(
                    surface, secant, sc, eff_sc, sec_alpha, placed_badges,
                    (p1_x, p1_y, p2_x, p2_y, pc_x, pc_y), (dx_math, dy_math, x2 - x1, y2 - y1),
                )

            m_px = (p2_y - p1_y) / (p2_x - p1_x) if p2_x != p1_x else float('inf')
            l_ext = float(secant.length * eff_sc) if secant.length else math.hypot(p2_x - p1_x, p2_y - p1_y) * 1.3
            dx = (l_ext / 2.0) / math.sqrt(1.0 + m_px ** 2) if m_px != float('inf') else 0.0
            dy = m_px * dx if m_px != float('inf') else l_ext / 2.0
            mid_px, mid_py = (p1_x + p2_x) / 2.0, (p1_y + p2_y) / 2.0
            hl_i = float(getattr(secant, "highlight_intensity", 0.0))
            hl_part = str(getattr(secant, "highlight_part", "all")).lower()
            hl_col = getattr(secant, "highlight_color", None) or secant.color
            sec_w = max(1.5, float(secant.line_width * eff_sc))
            if hl_i > 0.01 and hl_part in ("all", "slope"):
                self._glow_segment(surface, (mid_px - dx, mid_py - dy), (mid_px + dx, mid_py + dy), secant, hl_col, sec_w, eff_sc, sec_alpha)
            surface.draw_line(
                (int(round(mid_px - dx)), int(round(mid_py - dy))),
                (int(round(mid_px + dx)), int(round(mid_py + dy))),
                color=secant.color, width=sec_w, alpha=sec_alpha / 255.0,
            )
            if secant.show_dots:
                r = max(2.0, float(secant.dot_radius * eff_sc * (1.0 + 0.3 * min(1.0, hl_i))))
                for pt_x, pt_y in ((p1_x, p1_y), (p2_x, p2_y)):
                    self._draw_glow_dot(surface, pt_x, pt_y, r, secant.color, sec_alpha, halo_scale=2.0 + min(1.0, hl_i))

            if secant.show_slope and slope_math != float('inf'):
                try:
                    sl_str = secant.slope_format.format(slope=slope_math, dx=dx_math, dy=dy_math)
                except (KeyError, ValueError, TypeError):
                    sl_str = f"Δy/Δx = {slope_math:+.2f}"
                font = get_graph_font(secant.font_size, sc, self.width, self.height, name=FONT_CODE, min_size=14)
                sz = self._badge_metrics(font, sl_str, eff_sc)
                self._draw_hud_badge(
                    surface, font, sl_str,
                    (mid_px + secant.label_offset[0] * eff_sc - sz[2], mid_py + secant.label_offset[1] * eff_sc - sz[3]),
                    secant.color, (sec_alpha, eff_sc), placed_badges, sz,
                    _HudBadgeStyle(border_radius_px=int(round(4 * eff_sc))),
                )

    def _draw_projection_overlays(self, surface: Surface, camera, sc: float, eff_sc: float, p_alpha: int, placed_badges: list) -> None:
        """Internal helper to draw projection overlays."""
        for proj in self.projections:
            if proj.series_index >= len(self.series):
                continue
            func = self.series[proj.series_index].get("func") or self.series[proj.series_index].get("function")
            if func is None:
                continue
            try:
                y_val = func(proj.x_target)
                if not math.isfinite(y_val):
                    continue
            except (TypeError, ValueError, ZeroDivisionError, ArithmeticError, OverflowError):
                continue

            px_x, py_y = self.coords_to_px_float(proj.x_target, y_val, camera, surface=surface)
            _, zero_py = self.coords_to_px_float(0, max(self.y_min, min(0, self.y_max)), camera, surface=surface)
            zero_px, _ = self.coords_to_px_float(max(self.x_min, min(0, self.x_max)), 0, camera, surface=surface)
            p_paint = skia.Paint(
                AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, float(proj.line_width * eff_sc)),
                Color=skia.ColorSetARGB(int(round(p_alpha * 0.65)), int(proj.color[0]), int(proj.color[1]), int(proj.color[2])),
            )
            if proj.dashed:
                p_paint.setPathEffect(skia.DashPathEffect.Make([5.0 * eff_sc, 3.0 * eff_sc], 0.0))
            hl_i = float(getattr(proj, "highlight_intensity", 0.0))
            hl_col = getattr(proj, "highlight_color", None) or proj.color
            pw = max(1.0, float(proj.line_width * eff_sc))
            if proj.show_x_line:
                self._glow_segment(surface, (px_x, py_y), (px_x, zero_py), proj, hl_col, pw, eff_sc, p_alpha)
                surface.canvas.drawLine(float(px_x), float(py_y), float(px_x), float(zero_py), p_paint)
            if proj.show_y_line:
                self._glow_segment(surface, (px_x, py_y), (zero_px, py_y), proj, hl_col, pw, eff_sc, p_alpha)
                surface.canvas.drawLine(float(px_x), float(py_y), float(zero_px), float(py_y), p_paint)
            if proj.show_dot:
                dot_r = max(2.0, float(proj.dot_radius * eff_sc * (1.0 + 0.35 * min(1.0, hl_i))))
                if hl_i > 0.05:
                    self._draw_glow_dot(surface, px_x, py_y, dot_r, hl_col, p_alpha, halo_scale=2.2 + min(1.0, hl_i))
                else:
                    surface.draw_circle((px_x, py_y), radius=dot_r, color=proj.color, alpha=p_alpha / 255.0)
            if proj.show_coordinates:
                try:
                    c_str = proj.coord_format.format(x=proj.x_target, y=y_val)
                except (KeyError, ValueError, TypeError):
                    c_str = f"({proj.x_target:.2f}, {y_val:.2f})"
                font = get_graph_font(proj.font_size, sc, self.width, self.height, name=FONT_CODE, min_size=14)
                off_x, off_y = getattr(proj, 'label_offset', (8, -16))
                sz = self._badge_metrics(font, c_str, eff_sc)
                self._draw_hud_badge(
                    surface, font, c_str,
                    (px_x + off_x * eff_sc - sz[2], py_y + off_y * eff_sc - sz[3]),
                    proj.color, (p_alpha, eff_sc), placed_badges, sz,
                    _HudBadgeStyle(border_radius_px=int(round(4 * eff_sc))),
                )

    @staticmethod
    def _safe_func_diff(f1, f2, xv: float) -> Optional[float]:
        """Internal helper to safe func diff."""
        try:
            v1, v2 = f1(xv), f2(xv)
            if math.isfinite(v1) and math.isfinite(v2):
                return float(v1 - v2)
        except (TypeError, ValueError, ZeroDivisionError, ArithmeticError, OverflowError):
            pass
        return None

    def _find_series_intersection(self, f1, f2) -> Optional[Tuple[float, float]]:
        """Internal helper to find series intersection."""
        n_scan = 80
        mid_x = (self.x_min + self.x_max) * 0.5
        brackets = []
        prev_x, prev_d = None, None
        for k in range(n_scan + 1):
            xv = self.x_min + (self.x_max - self.x_min) * (k / float(n_scan))
            dv = self._safe_func_diff(f1, f2, xv)
            if dv is not None and prev_d is not None and (prev_d == 0.0 or (prev_d * dv <= 0.0 and abs(dv - prev_d) < 1e3)):
                brackets.append((prev_x, xv, prev_d, dv))
            prev_x, prev_d = xv, dv

        x_est = None
        if brackets:
            lo, hi, flo, _ = min(brackets, key=lambda br: abs((br[0] + br[1]) * 0.5 - mid_x))
            for _ in range(32):
                m = 0.5 * (lo + hi)
                fm = self._safe_func_diff(f1, f2, m)
                if fm is None:
                    break
                x_est = m
                if abs(fm) < 1e-7 or abs(hi - lo) < 1e-9:
                    break
                if flo * fm <= 0.0:
                    hi = m
                else:
                    lo, flo = m, fm
        else:
            xt = mid_x
            span_x = self.x_max - self.x_min
            for _ in range(25):
                h = 1e-5
                d_val = self._safe_func_diff(f1, f2, xt)
                dp, dm = self._safe_func_diff(f1, f2, xt + h), self._safe_func_diff(f1, f2, xt - h)
                if d_val is None or dp is None or dm is None or abs(d_val) < 1e-6:
                    x_est = xt if d_val is not None and abs(d_val) < 1e-6 else x_est
                    break
                deriv = (dp - dm) / (2.0 * h)
                if not math.isfinite(deriv) or abs(deriv) < 1e-12:
                    break
                nxt = xt - d_val / deriv
                if not math.isfinite(nxt) or nxt < self.x_min - span_x or nxt > self.x_max + span_x:
                    break
                xt = x_est = nxt

        if x_est is None or not math.isfinite(x_est):
            return None
        d_final = self._safe_func_diff(f1, f2, x_est)
        if d_final is None or abs(d_final) > 1e-2:
            return None
        try:
            y_est = float(f1(x_est))
        except (TypeError, ValueError, ZeroDivisionError, ArithmeticError, OverflowError):
            return None
        return (x_est, y_est) if math.isfinite(y_est) else None

    def _draw_intersection_overlays(self, surface: Surface, camera, sc: float, eff_sc: float, inter_alpha: int, placed_badges: list) -> None:
        """Internal helper to draw intersection overlays."""
        for marker in self.intersections:
            if marker.s1 >= len(self.series) or marker.s2 >= len(self.series):
                continue
            f1 = self.series[marker.s1].get("func") or self.series[marker.s1].get("function")
            f2 = self.series[marker.s2].get("func") or self.series[marker.s2].get("function")
            if f1 is None or f2 is None:
                continue
            pt = self._find_series_intersection(f1, f2)
            if pt is None:
                continue
            x_est, y_est = pt
            px_x, py_y = self.coords_to_px_float(x_est, y_est, camera, surface=surface)
            hl_i = float(getattr(marker, "highlight_intensity", 0.0))
            hl_col = getattr(marker, "highlight_color", None) or marker.color
            self._draw_glow_dot(
                surface, px_x, py_y, max(2.0, float(marker.radius * eff_sc * (1.0 + 0.35 * min(1.0, hl_i)))),
                hl_col if hl_i > 0.1 else marker.color, inter_alpha,
                halo_scale=2.2 + 1.5 * min(1.0, hl_i), halo_alpha_ratio=0.4 + 0.25 * min(1.0, hl_i),
            )
            if getattr(marker, 'show_coordinates', False):
                coord_str = f"({x_est:.2f}, {y_est:.2f})"
                font = get_graph_font(marker.font_size, sc, self.width, self.height, name=FONT_CODE, min_size=14)
                m_off_x, m_off_y = getattr(marker, 'label_offset', (8, -16))
                sz = self._badge_metrics(font, coord_str, eff_sc)
                self._draw_hud_badge(
                    surface, font, coord_str,
                    (px_x + m_off_x * eff_sc - sz[2], py_y + m_off_y * eff_sc - sz[3]),
                    marker.color, (inter_alpha, eff_sc), placed_badges, sz,
                    _HudBadgeStyle(border_radius_px=int(round(4 * eff_sc))),
                )

    def _resolve_tangent_obj(self, tangent_or_index: Any = 0) -> Optional[Tangent]:
        """Resolves a ``Tangent`` object from an instance, tag name, or list index."""
        if isinstance(tangent_or_index, Tangent):
            return tangent_or_index
        if isinstance(tangent_or_index, str):
            for ov in self.tangents:
                if getattr(ov, "tag", None) == tangent_or_index:
                    return ov
            return None
        idx = int(tangent_or_index)
        return self.tangents[idx] if 0 <= idx < len(self.tangents) else None

    def get_tangent_screen_info(
        self,
        tangent_or_index: Any = 0,
        surface: Optional[Surface] = None,
        camera=None,
    ) -> Optional[Dict[str, Any]]:
        """Computes screen contact coordinates ``(px_x, py_y)`` and local slope for a tangent."""
        tan = self._resolve_tangent_obj(tangent_or_index)
        if tan is None or tan.series_index >= len(self.series):
            return None
        func = self.series[tan.series_index].get("func") or self.series[tan.series_index].get("function")
        if func is None:
            return None
        x_target, h = float(tan.x_target), 1e-5
        try:
            y0 = float(func(x_target))
            slope = float((func(x_target + h) - func(x_target - h)) / (2.0 * h))
        except (TypeError, ValueError, ZeroDivisionError, ArithmeticError, OverflowError):
            return None
        if not (math.isfinite(y0) and math.isfinite(slope)):
            return None
        px_x, py_y = self.coords_to_px_float(x_target, y0, camera, surface=surface)
        return {
            "px_x": float(px_x),
            "py_y": float(py_y),
            "x": x_target,
            "y": y0,
            "slope": slope,
            "color": tan.color,
            "tangent": tan,
        }

    def get_overlay_screen_pos(
        self,
        overlay_or_tag: Any,
        surface: Optional[Surface] = None,
        camera=None,
    ) -> Optional[Tuple[float, float]]:
        """Resolves screen-space coordinates for a ``Tangent``, ``Secant``, ``ProjectionLines``, or ``IntersectionMarker``."""
        target = overlay_or_tag
        if isinstance(overlay_or_tag, str):
            target = next(
                (
                    ov for grp in (self.tangents, self.secants, self.projections, self.intersections)
                    for ov in grp if getattr(ov, "tag", None) == overlay_or_tag
                ),
                None,
            )
        if isinstance(target, Tangent):
            info = self.get_tangent_screen_info(target, surface=surface, camera=camera)
            return (info["px_x"], info["py_y"]) if info is not None else None
        if isinstance(target, ProjectionLines) and target.series_index < len(self.series):
            func = self.series[target.series_index].get("func") or self.series[target.series_index].get("function")
            if func is not None:
                try:
                    raw_y = func(target.x_target)
                    y_val = float(raw_y) if raw_y is not None else None
                except (TypeError, ValueError, ZeroDivisionError, OverflowError, ArithmeticError):
                    y_val = None
                if y_val is not None and math.isfinite(y_val):
                    return tuple(float(v) for v in self.coords_to_px_float(target.x_target, y_val, camera, surface=surface))
        if isinstance(target, Secant) and target.series_index < len(self.series):
            func = self.series[target.series_index].get("func") or self.series[target.series_index].get("function")
            if func is not None:
                xm = 0.5 * (float(target.x1) + float(target.x2))
                try:
                    raw_ym = func(xm)
                    ym = float(raw_ym) if raw_ym is not None else None
                except (TypeError, ValueError, ZeroDivisionError, OverflowError, ArithmeticError):
                    ym = None
                if ym is not None and math.isfinite(ym):
                    return tuple(float(v) for v in self.coords_to_px_float(xm, ym, camera, surface=surface))
        if isinstance(target, IntersectionMarker) and target.s1 < len(self.series) and target.s2 < len(self.series):
            f1 = self.series[target.s1].get("func") or self.series[target.s1].get("function")
            f2 = self.series[target.s2].get("func") or self.series[target.s2].get("function")
            if f1 is not None and f2 is not None:
                pt = self._find_series_intersection(f1, f2)
                if pt is not None:
                    return tuple(float(v) for v in self.coords_to_px_float(pt[0], pt[1], camera, surface=surface))
        return None

    def draw_tangent_loupe(
        self,
        surface: Surface,
        tangent_or_index: Any = 0,
        camera=None,
        center: Optional[Tuple[float, float]] = None,
        radius: float = 95.0,
        zoom: float = 2.6,
        **loupe_opts: Any,
    ) -> Optional[Dict[str, Any]]:
        """Zooms a forensic magnifying loupe directly onto a ``Tangent`` point's local slope."""
        info = self.get_tangent_screen_info(tangent_or_index, surface=surface, camera=camera)
        if info is None:
            return None
        loupe_opts.setdefault("label", "LOCAL TANGENT")
        loupe_opts.setdefault("subtitle", f"x={info['x']:.2f}   m={info['slope']:+.2f}")
        loupe_opts.setdefault("reticle_color", info["color"][:3] if len(info["color"]) >= 3 else "cyan")
        src = loupe_opts.pop("source", surface)
        surface.draw_magnifying_loupe(
            source_pos=(info["px_x"], info["py_y"]),
            center=center,
            radius=radius,
            zoom=zoom,
            source=src,
            **loupe_opts,
        )
        return info

    def draw_overlay_loupe(
        self,
        surface: Surface,
        overlay_or_tag: Any,
        camera=None,
        center: Optional[Tuple[float, float]] = None,
        radius: float = 95.0,
        zoom: float = 2.5,
        **loupe_opts: Any,
    ) -> Optional[Tuple[float, float]]:
        """Zooms a magnifying loupe onto any ``LineGraph`` overlay contact or midpoint."""
        pos = self.get_overlay_screen_pos(overlay_or_tag, surface=surface, camera=camera)
        if pos is None:
            return None
        src = loupe_opts.pop("source", surface)
        surface.draw_magnifying_loupe(
            source_pos=pos, center=center, radius=radius, zoom=zoom, source=src, **loupe_opts,
        )
        return pos


__all__ = ["_HudBadgeStyle", "_LineGraphOverlayMixin"]
