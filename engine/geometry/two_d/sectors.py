"""2D circular and annular sector shapes: Sector2D, AnnularSector2D."""

import math
import skia
from typing import Optional, Tuple

from engine.core import Surface
from engine.typesetting import Formula
from engine.utils.math import clamp as _clamp
from ._geom_helpers import (
    _Draw2DFrame,
    _math_label,
    clamp_arc_sweep,
    draw_point_marker,
    draw_radial_angle_indicator,
    sector_point_from_proportion,
)
from .arcs import _arc_cardinal_pts
from .base import _Shape2DBase


class Sector2D(_Shape2DBase):
    """
    Animated circular or annular sector (pie slice).

    Mathematical parameters
    ─────────────────────────
    radius       : Outer radius of the sector in logical px.
    inner_radius : Inner radius for annular sector (default 0.0 for pure pie slice).
    start_angle  : Starting angle in degrees (0 = +X axis).
    arc_span     : Angular span in degrees.
    clockwise    : Sweep direction (False = CCW, True = CW).
    draw_mode    : 'continuous' (default) or 'fan'.
    """

    def __init__(self, radius: float = 90.0, inner_radius: float = 0.0, start_angle: float = 0.0, arc_span: float = 90.0, clockwise: bool = False, draw_mode: str = "continuous", **opts):
        """Initialize instance state."""
        r_out = radius
        span = arc_span
        opts.setdefault("fill", True)
        opts.setdefault("fill_color", (30, 160, 100))
        opts.setdefault("fill_opacity", 0.35)
        opts.setdefault("stroke_color", (50, 240, 140))
        opts.setdefault("stroke_width", 4.0)

        self.show_center = bool(opts.pop("show_center", False))
        self.center_name = opts.pop("center_name", None)
        self.show_radius = bool(opts.pop("show_radius", False))
        self.radius_name = opts.pop("radius_name", None)
        self.inner_radius_name = opts.pop("inner_radius_name", None)
        self.show_angle = bool(opts.pop("show_angle", False))
        self.minor_angle = bool(opts.pop("minor_angle", True))
        self.angle_label = opts.pop("angle_label", None)
        self.angle_font_size = opts.pop("angle_font_size", None)
        self.angle_radius = opts.pop("angle_radius", None)
        self.right_angle = bool(opts.pop("right_angle", False))
        self.right_angle_size = opts.pop("right_angle_size", None)
        sv = opts.pop("show_vertices", None)
        cd = opts.pop("cap_dots", False)
        self.cap_dots = bool(sv) if sv is not None else bool(cd)
        self.cap_radius = float(opts.pop("cap_radius", 0.0))
        vn = opts.pop("vertex_names", None)
        self.point_names = vn if vn is not None else opts.pop("point_names", None)

        super().__init__(**opts)
        r_out_val = max(0.0, float(r_out))
        self.radius = r_out_val
        self.inner_radius = max(0.0, min(r_out_val, float(inner_radius)))
        self.start_angle = float(start_angle)
        self.arc_span = float(span)
        self.clockwise = bool(clockwise)
        self.draw_mode = str(draw_mode).lower()

        self._formulas = {}
        self._init_labels()

    @property
    def show_vertices(self) -> bool:
        """Whether endpoint vertex cap dots are drawn."""
        return self.cap_dots

    @show_vertices.setter
    def show_vertices(self, val: bool):
        """Sets whether endpoint vertex cap dots are drawn."""
        self.cap_dots = bool(val)

    @property
    def vertex_names(self) -> Optional[Tuple[str, ...]]:
        """Names labeling the sector's arc endpoints."""
        return self.point_names

    @vertex_names.setter
    def vertex_names(self, val: Optional[Tuple[str, ...]]):
        """Updates endpoint vertex label names."""
        self.point_names = val
        self._formulas.clear()
        self._init_labels()

    def _init_labels(self):
        """Compile Formula labels internally."""
        col = self.stroke_color if self.stroke_color else (255, 255, 255)
        base_fs = self.font_size or max(28, min(80, int(self.radius * 0.24)))
        a_fs = self.angle_font_size if self.angle_font_size is not None else max(24, min(76, int(base_fs * 0.92)))

        if self.center_name:
            self._formulas['center'] = Formula(_math_label(self.center_name), font_size=base_fs, color=col)
        if self.point_names and len(self.point_names) >= 2:
            self._formulas['p0'] = Formula(_math_label(self.point_names[0]), font_size=base_fs, color=col)
            self._formulas['p1'] = Formula(_math_label(self.point_names[1]), font_size=base_fs, color=col)
        if self.radius_name:
            self._formulas['radius'] = Formula(_math_label(self.radius_name), font_size=base_fs, color=col)
        if self.inner_radius_name:
            self._formulas['inner_radius'] = Formula(_math_label(self.inner_radius_name), font_size=base_fs, color=col)

        if self.angle_label:
            if self.angle_label is True:
                ang = self.arc_span if not self.minor_angle else min(abs(self.arc_span), 360 - abs(self.arc_span))
                lbl = f"${int(ang)}^\\circ$"
            elif self.angle_label == "rad":
                ang = self.arc_span if not self.minor_angle else min(abs(self.arc_span), 360 - abs(self.arc_span))
                lbl = f"${math.radians(ang):.2f} \\text{{ rad}}$"
            else:
                lbl = _math_label(str(self.angle_label))
            self._formulas['angle'] = Formula(lbl, font_size=a_fs, color=col)

    @property
    def thickness(self) -> float:
        """Thickness."""
        return max(0.0, self.radius - self.inner_radius)

    @property
    def outer_arc_length(self) -> float:
        """Outer arc length."""
        return self.radius * math.radians(abs(self.arc_span))

    @property
    def inner_arc_length(self) -> float:
        """Inner arc length."""
        return self.inner_radius * math.radians(abs(self.arc_span))

    @property
    def arc_length(self) -> float:
        """Arc length."""
        return self.outer_arc_length

    @property
    def area(self) -> float:
        """Returns sector or annular sector area."""
        return 0.5 * (self.radius**2 - self.inner_radius**2) * math.radians(abs(self.arc_span))

    @property
    def sector_area(self) -> float:
        """Sector area."""
        return self.area

    @property
    def perimeter(self) -> float:
        """Perimeter."""
        if self.inner_radius > 0:
            return 2.0 * (self.radius - self.inner_radius) + (self.radius + self.inner_radius) * math.radians(abs(self.arc_span))
        return 2.0 * self.radius + self.radius * math.radians(abs(self.arc_span))

    @property
    def chord_length(self) -> float:
        """Chord length."""
        return 2.0 * self.radius * math.sin(math.radians(abs(self.arc_span)) / 2.0)

    def get_arc_center(self) -> Tuple[float, float]:
        """Return arc center."""
        return (float(self.x), float(self.y))

    def get_start_point(self) -> Tuple[float, float]:
        """Return start point."""
        r = float(self.radius) * float(self.scale)
        ang = math.radians(self.start_angle - self.rotation)
        return (self.x + r * math.cos(ang), self.y - r * math.sin(ang))

    def get_end_point(self) -> Tuple[float, float]:
        """Return end point."""
        r = float(self.radius) * float(self.scale)
        sw = -self.arc_span if self.clockwise else self.arc_span
        ang = math.radians(self.start_angle + sw - self.rotation)
        return (self.x + r * math.cos(ang), self.y - r * math.sin(ang))

    def get_midpoint(self) -> Tuple[float, float]:
        """Return midpoint."""
        r = float(self.radius) * float(self.scale)
        sw = -self.arc_span if self.clockwise else self.arc_span
        ang = math.radians(self.start_angle + sw / 2.0 - self.rotation)
        return (self.x + r * math.cos(ang), self.y - r * math.sin(ang))

    def point_from_proportion(self, alpha: float) -> Tuple[float, float]:
        """Point from proportion."""
        sc = float(self.scale)
        return sector_point_from_proportion(
            (self.x, self.y),
            float(self.radius) * sc,
            float(self.inner_radius) * sc,
            self.start_angle - self.rotation,
            -self.arc_span if self.clockwise else self.arc_span,
            alpha,
        )

    def get_bounding_box(self) -> Tuple[float, float, float, float]:
        """Return bounding box."""
        sc = float(self.scale)
        r_out, r_in = float(self.radius) * sc, float(self.inner_radius) * sc
        eff_start = self.start_angle - self.rotation
        sw = -self.arc_span if self.clockwise else self.arc_span
        pts = [self.get_start_point(), self.get_end_point(), self.get_midpoint()]
        pts.extend(_arc_cardinal_pts(self.x, self.y, r_out, eff_start, sw))
        if r_in > 0:
            a0, a1 = math.radians(eff_start), math.radians(eff_start + sw)
            pts.extend([
                (self.x + r_in * math.cos(a0), self.y - r_in * math.sin(a0)),
                (self.x + r_in * math.cos(a1), self.y - r_in * math.sin(a1)),
            ])
            pts.extend(_arc_cardinal_pts(self.x, self.y, r_in, eff_start, sw))
        else:
            pts.append((self.x, self.y))
        return (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))

    def _build_annular_perimeter_path(
        self, s: float, radii: Tuple[float, float],
        rects: Tuple[skia.Rect, skia.Rect], span_spec: Tuple[float, float, float], pts_geom: Tuple,
    ) -> skia.Path:
        """Internal helper to build annular perimeter path."""
        r_out, r_in = radii
        sk_rect_out, sk_rect_in = rects
        eff_start, total_span, end_deg = span_spec
        p_out0, _, p_in0, p_in1 = pts_geom
        rad_span = abs(math.radians(self.arc_span))
        L1, L2, L4 = float(r_out - r_in), float(r_out * rad_span), float(r_in * rad_span)
        L = max(1e-5, L1 + L2 + L1 + L4)
        f1, f2, f3, f4 = L1 / L, L2 / L, L1 / L, L4 / L
        path = skia.Path()
        path.moveTo(float(p_in0[0]), float(p_in0[1]))
        if s >= 0.999:
            path.lineTo(float(p_out0[0]), float(p_out0[1]))
            path.arcTo(sk_rect_out, float(-eff_start), clamp_arc_sweep(-total_span), False)
            path.lineTo(float(p_in1[0]), float(p_in1[1]))
            path.arcTo(sk_rect_in, float(-end_deg), clamp_arc_sweep(total_span), False)
            path.close()
        elif s <= f1:
            u = s / f1
            path.lineTo(float(p_in0[0] + (p_out0[0] - p_in0[0]) * u), float(p_in0[1] + (p_out0[1] - p_in0[1]) * u))
        elif s <= f1 + f2:
            path.lineTo(float(p_out0[0]), float(p_out0[1]))
            path.arcTo(sk_rect_out, float(-eff_start), clamp_arc_sweep(-(total_span * (s - f1) / f2)), False)
        elif s <= f1 + f2 + f3:
            u = (s - (f1 + f2)) / f3
            path.lineTo(float(p_out0[0]), float(p_out0[1]))
            path.arcTo(sk_rect_out, float(-eff_start), clamp_arc_sweep(-total_span), False)
            p_out1 = pts_geom[1]
            path.lineTo(float(p_out1[0] + (p_in1[0] - p_out1[0]) * u), float(p_out1[1] + (p_in1[1] - p_out1[1]) * u))
        else:
            u = (s - (f1 + f2 + f3)) / f4
            path.lineTo(float(p_out0[0]), float(p_out0[1]))
            path.arcTo(sk_rect_out, float(-eff_start), clamp_arc_sweep(-total_span), False)
            path.lineTo(float(p_in1[0]), float(p_in1[1]))
            path.arcTo(sk_rect_in, float(-end_deg), clamp_arc_sweep(total_span * u), False)
        return path

    def _build_sector_stroke_path(
        self, frame: _Draw2DFrame, radii: Tuple[float, float],
        rects: Tuple[skia.Rect, Optional[skia.Rect]], span_spec: Tuple[float, float, float], pts_geom: Tuple,
    ) -> skia.Path:
        """Internal helper to build sector stroke path."""
        r_out, r_in = radii
        sk_rect_out, sk_rect_in = rects
        eff_start, total_span, _ = span_spec
        lx, ly, s = frame.cx, frame.cy, frame.stroke_prog
        p_out0, p_out1, p_in0, _ = pts_geom
        if self.draw_mode == "fan":
            stroke_path = skia.Path()
            cur_span = total_span * s
            cur_end = eff_start + cur_span
            cur_rad = math.radians(cur_end)
            if r_in == 0:
                stroke_path.moveTo(float(lx), float(ly))
                stroke_path.lineTo(float(p_out0[0]), float(p_out0[1]))
                stroke_path.arcTo(sk_rect_out, float(-eff_start), clamp_arc_sweep(-cur_span), False)
                stroke_path.lineTo(float(lx), float(ly))
            else:
                cur_pin1 = (lx + r_in * math.cos(cur_rad), ly - r_in * math.sin(cur_rad))
                stroke_path.moveTo(float(p_in0[0]), float(p_in0[1]))
                stroke_path.lineTo(float(p_out0[0]), float(p_out0[1]))
                stroke_path.arcTo(sk_rect_out, float(-eff_start), clamp_arc_sweep(-cur_span), False)
                stroke_path.lineTo(float(cur_pin1[0]), float(cur_pin1[1]))
                stroke_path.arcTo(sk_rect_in, float(-cur_end), clamp_arc_sweep(cur_span), False)
            if s >= 0.999:
                stroke_path.close()
            return stroke_path

        if r_in > 0:
            return self._build_annular_perimeter_path(s, radii, rects, span_spec, pts_geom)

        stroke_path = skia.Path()
        L_arc = float(r_out * abs(math.radians(self.arc_span)))
        L = max(1e-5, 2.0 * float(r_out) + L_arc)
        f1, f2, f3 = float(r_out) / L, L_arc / L, float(r_out) / L
        stroke_path.moveTo(float(lx), float(ly))
        if s >= 0.999:
            stroke_path.lineTo(float(p_out0[0]), float(p_out0[1]))
            stroke_path.arcTo(sk_rect_out, float(-eff_start), clamp_arc_sweep(-total_span), False)
            stroke_path.lineTo(float(lx), float(ly))
            stroke_path.close()
        elif s <= f1:
            u = s / f1
            stroke_path.lineTo(float(lx + (p_out0[0] - lx) * u), float(ly + (p_out0[1] - ly) * u))
        elif s <= f1 + f2:
            stroke_path.lineTo(float(p_out0[0]), float(p_out0[1]))
            stroke_path.arcTo(sk_rect_out, float(-eff_start), clamp_arc_sweep(-(total_span * (s - f1) / f2)), False)
        else:
            u = (s - (f1 + f2)) / f3
            stroke_path.lineTo(float(p_out0[0]), float(p_out0[1]))
            stroke_path.arcTo(sk_rect_out, float(-eff_start), clamp_arc_sweep(-total_span), False)
            stroke_path.lineTo(float(p_out1[0] + (lx - p_out1[0]) * u), float(p_out1[1] + (ly - p_out1[1]) * u))
        return stroke_path

    def _draw_sector_body(
        self, frame: _Draw2DFrame, radii: Tuple[float, float],
        span_spec: Tuple[float, float, float], pts_geom: Tuple,
    ) -> None:
        """Internal helper to draw sector body."""
        r_out, r_in = radii
        eff_start, total_span, end_deg = span_spec
        sk_canvas, cx, cy = frame.canvas, frame.cx, frame.cy
        p_out0, p_out1, p_in0, p_in1 = pts_geom
        sk_canvas.save()
        sk_rect_out = skia.Rect(float(cx - r_out), float(cy - r_out), float(cx + r_out), float(cy + r_out))
        sk_rect_in = skia.Rect(float(cx - r_in), float(cy - r_in), float(cx + r_in), float(cy + r_in)) if r_in > 0 else None

        if frame.has_fill and frame.fill_a > 2:
            fill_path = skia.Path()
            if r_in == 0:
                fill_path.moveTo(float(cx), float(cy))
                fill_path.lineTo(float(p_out0[0]), float(p_out0[1]))
                fill_path.arcTo(sk_rect_out, float(-eff_start), clamp_arc_sweep(-total_span), False)
                fill_path.lineTo(float(cx), float(cy))
            else:
                fill_path.moveTo(float(p_in0[0]), float(p_in0[1]))
                fill_path.lineTo(float(p_out0[0]), float(p_out0[1]))
                fill_path.arcTo(sk_rect_out, float(-eff_start), clamp_arc_sweep(-total_span), False)
                fill_path.lineTo(float(p_in1[0]), float(p_in1[1]))
                fill_path.arcTo(sk_rect_in, float(-end_deg), clamp_arc_sweep(total_span), False)
            fill_path.close()
            sk_canvas.drawPath(fill_path, self._make_skia_fill_paint(frame.fill_prog, cx - r_out, cy - r_out, cx + r_out, cy + r_out))

        if frame.stroke_a > 2 and self.stroke_width > 0:
            stroke_path = self._build_sector_stroke_path(
                frame, radii, (sk_rect_out, sk_rect_in), span_spec, pts_geom,
            )
            bg_paint = self._make_skia_bg_paint(frame.sc, sharp_corners=True)
            if bg_paint is not None:
                sk_canvas.drawPath(stroke_path, bg_paint)
            sk_canvas.drawPath(stroke_path, self._make_skia_stroke_paint(frame.sw, frame.sc, frame.stroke_prog, frame.ep_shape, sharp_corners=True))
        sk_canvas.restore()

    def _draw_sector_annotations(
        self, frame: _Draw2DFrame, radii: Tuple[float, float], angles: Tuple[float, float, float],
        rim_pts: Tuple[Tuple[float, float], Tuple[float, float]], ep_extras: float,
    ) -> None:
        """Internal helper to draw sector annotations."""
        if ep_extras <= 0:
            return
        r_out, r_in = radii
        eff_start, total_span, a0 = angles
        p_out0, p_out1 = rim_pts
        surface, lx, ly = frame.surface, frame.cx, frame.cy
        sc, sw, stroke_a = frame.sc, frame.sw, frame.stroke_a
        col_s = (*self.stroke_color, stroke_a) if self.stroke_color else (255, 255, 255, stroke_a)
        pt_r = max(3.5 * sc, sw * 1.25)

        if self.cap_dots or self.point_names:
            t_cap = min(1.0, ep_extras / 0.25)
            if t_cap > 0:
                col_cap = (*col_s[:3], int(stroke_a * t_cap))
                draw_point_marker(surface, p_out0, pt_r, col_cap)
                draw_point_marker(surface, p_out1, pt_r, col_cap)
            if self.point_names and ep_extras > 0.25:
                t_pl = _clamp((ep_extras - 0.25) / 0.35)
                for pt, key in ((p_out0, 'p0'), (p_out1, 'p1')):
                    self._place_and_blit_formula(surface, key, pt[0], pt[1], pt[0] - lx, pt[1] - ly, sc, stroke_a, pt_r=pt_r, shape_size=r_out, alpha_mult=t_pl)

        if (self.center_name or self.show_center) and r_in == 0:
            if min(1.0, ep_extras / 0.25) > 0:
                draw_point_marker(surface, (lx, ly), pt_r, (*col_s[:3], int(stroke_a * min(1.0, ep_extras / 0.25))))
            if self.center_name and ep_extras > 0.25:
                rad_mid = math.radians(eff_start + total_span / 2.0)
                self._place_and_blit_formula(surface, 'center', lx, ly, -math.cos(rad_mid), math.sin(rad_mid), sc, stroke_a, pt_r=pt_r, shape_size=r_out, alpha_mult=_clamp((ep_extras - 0.25) / 0.35))

        if self.radius_name and ep_extras > 0.30:
            mid_r = (r_out + r_in) * 0.5
            self._place_and_blit_formula(surface, 'radius', lx + mid_r * math.cos(a0), ly - mid_r * math.sin(a0), math.sin(a0), math.cos(a0), sc, stroke_a, pt_r=sw, shape_size=r_out, alpha_mult=_clamp((ep_extras - 0.30) / 0.35))

        if self.inner_radius_name and r_in > 0 and ep_extras > 0.35:
            mid_r_in = r_in * 0.5
            a_in = math.radians(eff_start + total_span) if self.radius_name else a0
            self._place_and_blit_formula(surface, 'inner_radius', lx + mid_r_in * math.cos(a_in), ly - mid_r_in * math.sin(a_in), math.sin(a_in), math.cos(a_in), sc, stroke_a, pt_r=sw, shape_size=r_out, alpha_mult=_clamp((ep_extras - 0.35) / 0.35))

        if (self.show_angle or self.angle_label) and r_in == 0:
            t_aa = _clamp((ep_extras - 0.35) / 0.30)
            t_lbl = _clamp((ep_extras - 0.65) / 0.30) if ep_extras > 0.65 else 0.0
            draw_radial_angle_indicator(self, frame, r_out, eff_start, total_span, (t_aa, 0.28, 0.34, t_lbl))

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the 2D sector or annular sector onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        ep = self._eased()
        if ep <= 0:
            return
        has_extras = bool(self.show_radius or self.cap_dots or self.point_names or self.center_name or self.show_center or self.show_angle or self.angle_label or self.radius_name or self.inner_radius_name)
        ep_shape, ep_extras = self._split_extras_progress(ep, has_extras)
        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        r_out, r_in, sw = max(0.5, float(self.radius * sc)), max(0.0, float(self.inner_radius * sc)), max(1, round(self.stroke_width * sc)) | 1
        stroke_prog, fill_prog = self._compute_draw_progress(ep_shape)
        frame = _Draw2DFrame(
            surface=surface, canvas=surface.canvas if hasattr(surface, "canvas") else surface,
            cx=cx, cy=cy, sc=sc, sw=sw, stroke_prog=stroke_prog, fill_prog=fill_prog, ep_shape=ep_shape,
            has_fill=bool(self.fill and self.fill_color and self._fill_alpha() > 2),
            fill_a=int(self._fill_alpha() * fill_prog),
            stroke_a=int(self._stroke_alpha() * (min(1.0, stroke_prog * 10.0) if ep_shape < 0.999 else 1.0)),
        )
        eff_start, total_span = self.start_angle - self.rotation, (-self.arc_span if self.clockwise else self.arc_span)
        a0, a1 = math.radians(eff_start), math.radians(eff_start + total_span)
        p_out0, p_out1 = (cx + r_out * math.cos(a0), cy - r_out * math.sin(a0)), (cx + r_out * math.cos(a1), cy - r_out * math.sin(a1))
        p_in0 = (cx + r_in * math.cos(a0), cy - r_in * math.sin(a0)) if r_in > 0 else (cx, cy)
        p_in1 = (cx + r_in * math.cos(a1), cy - r_in * math.sin(a1)) if r_in > 0 else (cx, cy)
        self._draw_sector_body(frame, (r_out, r_in), (eff_start, total_span, eff_start + total_span), (p_out0, p_out1, p_in0, p_in1))
        self._draw_sector_annotations(frame, (r_out, r_in), (eff_start, total_span, a0), (p_out0, p_out1), ep_extras)


class AnnularSector2D(Sector2D):
    """Animated annular sector (ring wedge) defaulting to ``inner_radius=45.0``."""

    def __init__(
        self,
        radius: float = 90.0,
        inner_radius: float = 45.0,
        start_angle: float = 0.0,
        arc_span: float = 90.0,
        clockwise: bool = False,
        draw_mode: str = "continuous",
        **opts,
    ):
        """Initialize instance state."""
        super().__init__(
            radius=radius, inner_radius=inner_radius, start_angle=start_angle,
            arc_span=arc_span, clockwise=clockwise, draw_mode=draw_mode, **opts,
        )


__all__ = ["AnnularSector2D", "Sector2D"]
