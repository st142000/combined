"""2D elliptical shape: Ellipse2D."""

import math
import skia
from typing import Any, Optional, Tuple

from engine.core import Surface, _parse_color
from engine.shaders import get_shared_gl2d_renderer
from engine.typesetting import Formula
from engine.utils.math import clamp as _clamp
from ._geom_helpers import (
    _Draw2DFrame,
    _math_label,
    draw_point_marker,
)
from .base import _Shape2DBase


class Ellipse2D(_Shape2DBase):
    """
    Animated ellipse.

    Mathematical parameters
    ─────────────────────────
    semi_a       : Semi-major axis (half-width) in logical pixels.
    semi_b       : Semi-minor axis (half-height) in logical pixels.
    start_angle  : Sweep start in degrees.
    clockwise    : Sweep direction.

    Derived properties
    ───────────────────
    eccentricity, area, perimeter (Ramanujan approximation).
    """

    def __init__(self, width: Optional[float] = None, height: Optional[float] = None, semi_a: Optional[float] = None, semi_b: Optional[float] = None, start_angle: float = 90.0, clockwise: bool = False, **opts):
        """Initialize instance state."""
        resolved_a = semi_a if semi_a is not None else next((opts.pop(k) for k in ("radius_x", "rx", "a") if opts.get(k) is not None), width / 2.0 if width is not None else 120.0)
        resolved_b = semi_b if semi_b is not None else next((opts.pop(k) for k in ("radius_y", "ry", "b") if opts.get(k) is not None), height / 2.0 if height is not None else 70.0)
        for k in ("radius_x", "rx", "a", "radius_y", "ry", "b"):
            opts.pop(k, None)
        self.center_name = opts.pop("center_name", None)
        self.show_center = bool(opts.pop("show_center", False))
        self.show_axes = bool(opts.pop("show_axes", False))
        self.major_axis_name = opts.pop("major_axis_name", None)
        self.minor_axis_name = opts.pop("minor_axis_name", None)
        self.show_foci = bool(opts.pop("show_foci", False))
        self.foci_names = opts.pop("foci_names", None)
        self.show_vertices = bool(opts.pop("show_vertices", False))
        super().__init__(**opts)
        self.semi_a, self.semi_b = float(resolved_a), float(resolved_b)
        self.start_angle, self.clockwise = start_angle, clockwise
        self._formulas = {}
        self._init_labels()
        
    def _init_labels(self):
        """Internal helper to init labels."""
        col = self.stroke_color if self.stroke_color else (255, 255, 255)
        base_fs = self.font_size or max(28, min(80, int(min(self.semi_a, self.semi_b) * 0.24)))
        f_fs = max(24, min(76, int(base_fs * 0.90)))
        if self.center_name:
            self._formulas['center'] = Formula(_math_label(self.center_name), font_size=base_fs, color=col)
        if self.major_axis_name:
            self._formulas['major'] = Formula(_math_label(self.major_axis_name), font_size=base_fs, color=col)
        if self.minor_axis_name:
            self._formulas['minor'] = Formula(_math_label(self.minor_axis_name), font_size=base_fs, color=col)
        if self.foci_names and len(self.foci_names) == 2:
            self._formulas['f1'] = Formula(_math_label(self.foci_names[0]), font_size=f_fs, color=col)
            self._formulas['f2'] = Formula(_math_label(self.foci_names[1]), font_size=f_fs, color=col)

    @property
    def eccentricity(self) -> float:
        """Eccentricity."""
        a, b = max(self.semi_a, self.semi_b), min(self.semi_a, self.semi_b)
        return math.sqrt(1 - (b / a) ** 2) if a > 0 else 0.0

    @property
    def area(self) -> float:
        """Returns ellipse area ``pi * a * b``."""
        return math.pi * self.semi_a * self.semi_b

    @property
    def perimeter(self) -> float:
        """Ramanujan's second approximation."""
        a, b = self.semi_a, self.semi_b
        if a + b <= 0.0:
            return 0.0
        h = ((a - b) / (a + b)) ** 2
        return math.pi * (a + b) * (1 + (3 * h) / (10 + math.sqrt(4 - 3 * h)))

    @property
    def radius_x(self) -> float:
        """Radius x."""
        return self.semi_a

    @radius_x.setter
    def radius_x(self, val: float) -> None:
        """Radius x."""
        self.semi_a = float(val)

    @property
    def radius_y(self) -> float:
        """Radius y."""
        return self.semi_b

    @radius_y.setter
    def radius_y(self, val: float) -> None:
        """Radius y."""
        self.semi_b = float(val)

    @property
    def a(self) -> float:
        """Returns horizontal semi-axis ``semi_a``."""
        return self.semi_a

    @a.setter
    def a(self, val: float) -> None:
        """Sets horizontal semi-axis ``semi_a``."""
        self.semi_a = float(val)

    @property
    def b(self) -> float:
        """Returns vertical semi-axis ``semi_b``."""
        return self.semi_b

    @b.setter
    def b(self, val: float) -> None:
        """Sets vertical semi-axis ``semi_b``."""
        self.semi_b = float(val)

    @property
    def width(self) -> float:
        """Returns ellipse full width ``2 * semi_a``."""
        return self.semi_a * 2.0

    @width.setter
    def width(self, val: float) -> None:
        """Sets ellipse full width by updating ``semi_a``."""
        self.semi_a = float(val) / 2.0

    @property
    def height(self) -> float:
        """Returns ellipse full height ``2 * semi_b``."""
        return self.semi_b * 2.0

    @height.setter
    def height(self, val: float) -> None:
        """Sets ellipse full height by updating ``semi_b``."""
        self.semi_b = float(val) / 2.0

    @property
    def focal_distance(self) -> float:
        """Linear eccentricity c = sqrt(|a^2 - b^2|)."""
        return math.sqrt(abs(self.semi_a**2 - self.semi_b**2))

    @property
    def foci(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Returns the two foci (F1, F2) in World Space coordinates."""
        return self.get_foci()

    def get_foci(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Calculates (F1, F2) in World Space taking into account center and rotation."""
        c = self.focal_distance * float(self.scale)
        rad = math.radians(self.rotation)
        cos_r, sin_r = math.cos(rad), math.sin(rad)
        if self.semi_a >= self.semi_b:
            f1 = (self.x - c * cos_r, self.y - c * sin_r)
            f2 = (self.x + c * cos_r, self.y + c * sin_r)
        else:
            f1 = (self.x + c * sin_r, self.y - c * cos_r)
            f2 = (self.x - c * sin_r, self.y + c * cos_r)
        return (f1, f2)

    def surround(self, mobject: Any, buffer_factor: float = 1.2, buff: Optional[float] = None) -> 'Ellipse2D':
        """
        Modifies this ellipse to surround a given Node with a customizable buffer factor or padding buff.
        """
        bounds = self._extract_surround_bounds(mobject)
        if bounds is None:
            return self
        cx, cy, bw, bh = bounds
        self.x = float(cx)
        self.y = float(cy)
        if buff is not None:
            self.semi_a = (bw / 2.0) + float(buff)
            self.semi_b = (bh / 2.0) + float(buff)
        else:
            self.semi_a = (bw / 2.0) * float(buffer_factor)
            self.semi_b = (bh / 2.0) * float(buffer_factor)
        return self

    def get_start(self) -> Tuple[float, float]:
        """Returns the start point of the ellipse boundary."""
        return self.point_at_angle(self.start_angle)

    def get_end(self) -> Tuple[float, float]:
        """Returns the end point of the ellipse boundary."""
        sweep = -360.0 if self.clockwise else 360.0
        return self.point_at_angle(self.start_angle + sweep)

    def get_vertices(self) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
        """Returns the 4 extreme vertices (V1, V2 along major axis, B1, B2 along minor axis)."""
        rad = math.radians(self.rotation)
        cos_r, sin_r = math.cos(rad), math.sin(rad)
        sc = float(self.scale)
        a, b = self.semi_a * sc, self.semi_b * sc
        v1 = (self.x - a * cos_r, self.y - a * sin_r)
        v2 = (self.x + a * cos_r, self.y + a * sin_r)
        b1 = (self.x + b * sin_r, self.y - b * cos_r)
        b2 = (self.x - b * sin_r, self.y + b * cos_r)
        return (v1, v2, b1, b2)

    def point_at_angle(self, angle: float, in_degrees: bool = True) -> Tuple[float, float]:
        """Returns (x, y) along the ellipse perimeter at eccentric anomaly angle."""
        deg = angle if in_degrees else math.degrees(angle)
        rad_anom = math.radians(deg)
        rad_rot = math.radians(self.rotation)
        cos_rot, sin_rot = math.cos(rad_rot), math.sin(rad_rot)
        sc = float(self.scale)
        lx = self.semi_a * sc * math.cos(rad_anom)
        ly = -self.semi_b * sc * math.sin(rad_anom)
        rx = lx * cos_rot - ly * sin_rot
        ry = lx * sin_rot + ly * cos_rot
        return (self.x + rx, self.y + ry)

    def tangent_at_angle(self, angle: float, in_degrees: bool = True) -> Tuple[float, float]:
        """Returns unit tangent vector along the ellipse boundary."""
        deg = angle if in_degrees else math.degrees(angle)
        rad_anom = math.radians(deg)
        rad_rot = math.radians(self.rotation)
        cos_rot, sin_rot = math.cos(rad_rot), math.sin(rad_rot)
        lx = -self.semi_a * math.sin(rad_anom)
        ly = -self.semi_b * math.cos(rad_anom)
        rx = lx * cos_rot - ly * sin_rot
        ry = lx * sin_rot + ly * cos_rot
        mag = math.hypot(rx, ry)
        return (rx / mag, ry / mag) if mag > 1e-6 else (1.0, 0.0)

    def point_from_proportion(self, alpha: float) -> Tuple[float, float]:
        """
        Returns the perimeter coordinate at proportion alpha in [0, 1].
        Starts at start_angle and advances along the sweep direction.
        """
        sweep = -360.0 if self.clockwise else 360.0
        ang = self.start_angle + sweep * _clamp(alpha)
        return self.point_at_angle(ang, in_degrees=True)

    def get_bounding_box(self) -> Tuple[float, float, float, float]:
        """Exact rotated ellipse bounding box in World Space."""
        sc = float(self.scale)
        rad = math.radians(self.rotation)
        cos_r, sin_r = math.cos(rad), math.sin(rad)
        hw = math.sqrt((self.semi_a * sc * cos_r)**2 + (self.semi_b * sc * sin_r)**2)
        hh = math.sqrt((self.semi_a * sc * sin_r)**2 + (self.semi_b * sc * cos_r)**2)
        return (self.x - hw, self.y - hh, self.x + hw, self.y + hh)

    def _draw_ellipse_body(self, frame: _Draw2DFrame, ra: float, rb: float, pad: float) -> None:
        """Internal helper to draw ellipse body."""
        surface, sk_canvas, cx, cy = frame.surface, frame.canvas, frame.cx, frame.cy
        sc, sw, stroke_prog, fill_prog, ep_shape = frame.sc, frame.sw, frame.stroke_prog, frame.fill_prog, frame.ep_shape
        has_fill, fill_a, stroke_a = frame.has_fill, frame.fill_a, frame.stroke_a
        rad = math.radians(self.rotation)
        if self.sheen_factor > 0.0 and self.use_gl and not self.dash_stroke:
            gl2d = get_shared_gl2d_renderer(require=False)
            sweep = 360.0 * stroke_prog
            sweep_angles = (self.start_angle, -sweep if self.clockwise else sweep) if stroke_prog < 0.999 else None
            canvas_dim = int(max(ra, rb) * 2 + pad * 2)
            gl_surf = gl2d.render_sdf(
                width=canvas_dim, height=canvas_dim, shape_type=4,
                geom_params=(float(ra), float(rb), 0.0, 0.0),
                fill_color=self.fill_color if (has_fill and fill_prog > 0.001) else None,
                fill_alpha=(self._fill_alpha() / 255.0) * fill_prog,
                stroke_color=self.stroke_color,
                stroke_width=float(sw) if self.stroke_width > 0 else 0.0,
                stroke_alpha=(self._stroke_alpha() / 255.0) * (min(1.0, stroke_prog * 10.0) if ep_shape < 0.999 else 1.0),
                background_stroke_color=self.background_stroke_color,
                background_stroke_width=float(self.background_stroke_width * sc),
                background_stroke_alpha=self.background_stroke_opacity * (self.opacity / 255.0),
                gradient=self.gradient, gradient_angle=self.gradient_angle,
                rotation=rad, sweep_angles=sweep_angles,
                sheen_factor=self.sheen_factor, sheen_direction=self.sheen_direction,
            ) if gl2d is not None else None
            if gl_surf is not None:
                surface.blit(gl_surf, (cx - canvas_dim * 0.5, cy - canvas_dim * 0.5))
                return

        sk_canvas.save()
        if abs(self.rotation) > 1e-4:
            sk_canvas.rotate(self.rotation, float(cx), float(cy))
        sk_rect = skia.Rect(float(cx - ra), float(cy - rb), float(cx + ra), float(cy + rb))

        bg_paint = self._make_skia_bg_paint(sc)
        if bg_paint is not None:
            if stroke_prog < 0.999:
                sweep = 360.0 * stroke_prog
                sk_canvas.drawArc(sk_rect, float(-self.start_angle), float(-(-sweep if self.clockwise else sweep)), False, bg_paint)
            else:
                sk_canvas.drawOval(sk_rect, bg_paint)

        if has_fill and fill_a > 2:
            sk_canvas.drawOval(sk_rect, self._make_skia_fill_paint(fill_prog, cx - ra, cy - rb, cx + ra, cy + rb))

        if self.stroke_color and stroke_a > 2 and self.stroke_width > 0:
            stroke_paint = self._make_skia_stroke_paint(sw, sc, stroke_prog, ep_shape)
            if stroke_prog < 0.999:
                sweep = 360.0 * stroke_prog
                sk_canvas.drawArc(sk_rect, float(-self.start_angle), float(-(-sweep if self.clockwise else sweep)), False, stroke_paint)
            else:
                sk_canvas.drawOval(sk_rect, stroke_paint)
        sk_canvas.restore()

    def _draw_ellipse_axes_and_labels(
        self, frame: _Draw2DFrame, radii: Tuple[float, float],
        axes_vecs: Tuple[Tuple[float, float], Tuple[float, float]], ep_extras: float,
    ) -> None:
        """Internal helper to draw ellipse axes and labels."""
        surface, sk_canvas, lx, ly = frame.surface, frame.canvas, frame.cx, frame.cy
        sw, sc, stroke_a = frame.sw, frame.sc, frame.stroke_a
        ra, rb = radii
        u_maj, u_min = axes_vecs
        axis_ep = min(1.0, ep_extras / 0.33)
        ra_bound = max(1.0, ra - (sw / 2.0 if self.stroke_width > 0 else 0.0))
        rb_bound = max(1.0, rb - (sw / 2.0 if self.stroke_width > 0 else 0.0))
        line_paint = skia.Paint(
            Color=_parse_color(self.stroke_color or (255, 255, 255), (stroke_a / 255.0) * min(1.0, axis_ep * 1.5)),
            Style=skia.Paint.kStroke_Style, StrokeWidth=float(max(2, int(round(sw * 0.75)))),
            AntiAlias=True, StrokeCap=skia.Paint.kRound_Cap,
        )
        for cur_r, u_vec in ((ra_bound * axis_ep, u_maj), (rb_bound * axis_ep, u_min)):
            if cur_r > 0:
                sk_canvas.drawLine(
                    float(lx - cur_r * u_vec[0]), float(ly - cur_r * u_vec[1]),
                    float(lx + cur_r * u_vec[0]), float(ly + cur_r * u_vec[1]),
                    line_paint,
                )

        if self.major_axis_name and ep_extras >= 0.83:
            norm_maj = (u_maj[1], -u_maj[0]) if -u_maj[0] <= 0 else (-u_maj[1], u_maj[0])
            if self.show_foci:
                norm_maj = (-norm_maj[0], -norm_maj[1])
            self._place_and_blit_formula(
                surface, 'major', lx + (ra / 2.0) * u_maj[0], ly + (ra / 2.0) * u_maj[1],
                norm_maj[0], norm_maj[1], sc, stroke_a, pt_r=sw / 2.0, shape_size=max(ra, rb),
                alpha_mult=_clamp((ep_extras - 0.83) / 0.15),
            )
        if self.minor_axis_name and ep_extras >= 0.92:
            self._place_and_blit_formula(
                surface, 'minor', lx - (rb / 2.0) * u_min[0], ly - (rb / 2.0) * u_min[1],
                -u_maj[0], -u_maj[1], sc, stroke_a, pt_r=sw / 2.0, shape_size=max(ra, rb),
                alpha_mult=_clamp((ep_extras - 0.92) / 0.08),
            )

    def _draw_ellipse_annotations(self, frame: _Draw2DFrame, ra: float, rb: float, ep_extras: float) -> None:
        """Internal helper to draw ellipse annotations."""
        if not ((self.show_axes or self.center_name or self.show_center or self.show_foci or self.show_vertices) and ep_extras > 0):
            return
        surface, lx, ly = frame.surface, frame.cx, frame.cy
        sw, sc, stroke_a = frame.sw, frame.sc, frame.stroke_a
        rad = math.radians(self.rotation)
        cos_r, sin_r = math.cos(rad), math.sin(rad)
        u_maj, u_min = (cos_r, sin_r), (-sin_r, cos_r)
        col_s = (*self.stroke_color, stroke_a) if self.stroke_color else (255, 255, 255, stroke_a)
        pt_r = max(3.5 * sc, sw * 1.25)

        if self.show_axes:
            self._draw_ellipse_axes_and_labels(frame, (ra, rb), (u_maj, u_min), ep_extras)

        if (self.center_name or self.show_center) and ep_extras >= 0.33:
            draw_point_marker(surface, (lx, ly), pt_r, (*col_s[:3], int(stroke_a * _clamp((ep_extras - 0.33) / 0.12))))
            if self.center_name and ep_extras > 0.45:
                cdx, cdy = (-0.7071, 0.7071) if (self.minor_axis_name or self.show_axes) else (-0.7071, -0.7071)
                self._place_and_blit_formula(
                    surface, 'center', lx, ly, cdx, cdy, sc, stroke_a, pt_r=pt_r, shape_size=max(ra, rb),
                    alpha_mult=_clamp((ep_extras - 0.45) / 0.18),
                )

        if self.show_foci:
            c_dist = self.eccentricity * max(ra, rb)
            f_r = max(4.0 * sc, sw * 1.35)
            foci_axis = u_min if self.semi_b > self.semi_a else u_maj
            if self.semi_b > self.semi_a:
                norm_foci = u_maj if u_maj[0] >= 0 else (-u_maj[0], -u_maj[1])
            else:
                norm_foci = (u_maj[1], -u_maj[0]) if -u_maj[0] <= 0 else (-u_maj[1], u_maj[0])
            foci_specs = (
                (0.50, 0.58, 'f1', 0, lx - c_dist * foci_axis[0], ly - c_dist * foci_axis[1]),
                (0.66, 0.74, 'f2', 1, lx + c_dist * foci_axis[0], ly + c_dist * foci_axis[1]),
            )
            for t_pt, t_lbl, f_key, f_idx, fx, fy in foci_specs:
                if ep_extras >= t_pt:
                    draw_point_marker(surface, (fx, fy), f_r, (*col_s[:3], int(stroke_a * _clamp((ep_extras - t_pt) / 0.08))))
                    if self.foci_names and len(self.foci_names) > f_idx and ep_extras > t_lbl:
                        self._place_and_blit_formula(
                            surface, f_key, fx, fy, norm_foci[0], norm_foci[1],
                            sc, stroke_a, pt_r=f_r, shape_size=max(ra, rb),
                            alpha_mult=_clamp((ep_extras - t_lbl) / 0.15),
                        )

        if self.show_vertices:
            ra_b = max(1.0, ra - (sw / 2.0 if self.stroke_width > 0 else 0.0))
            rb_b = max(1.0, rb - (sw / 2.0 if self.stroke_width > 0 else 0.0))
            for px, py in (
                (lx - ra_b * u_maj[0], ly - ra_b * u_maj[1]), (lx + ra_b * u_maj[0], ly + ra_b * u_maj[1]),
                (lx - rb_b * u_min[0], ly - rb_b * u_min[1]), (lx + rb_b * u_min[0], ly + rb_b * u_min[1]),
            ):
                draw_point_marker(surface, (px, py), pt_r, col_s)

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the ellipse, foci, and axis guides onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        ep = self._eased()
        if ep <= 0:
            return
        has_extras = bool(self.show_axes or self.center_name or self.show_center or self.show_foci or self.show_vertices)
        ep_shape, ep_extras = self._split_extras_progress(ep, has_extras)

        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        ra, rb = max(0.5, float(self.semi_a * sc)), max(0.5, float(self.semi_b * sc))
        sw = max(0.5, float(self.stroke_width * sc))
        max_label_dim = max([max(f._bounding_box[2], f._bounding_box[3]) * sc for f in self._formulas.values()] + [100])
        pad = max(ra, rb, int(self.background_stroke_width * sc)) + int(max_label_dim) + 50

        stroke_prog, fill_prog = self._compute_draw_progress(ep_shape)
        has_fill = bool(self.fill and self.fill_color and self._fill_alpha() > 2)
        frame = _Draw2DFrame(
            surface=surface,
            canvas=surface.canvas if hasattr(surface, "canvas") else surface,
            cx=cx, cy=cy, sc=sc, sw=sw,
            stroke_prog=stroke_prog, fill_prog=fill_prog, ep_shape=ep_shape, has_fill=has_fill,
            fill_a=int(self._fill_alpha() * fill_prog),
            stroke_a=int(self._stroke_alpha() * (min(1.0, stroke_prog * 10.0) if ep_shape < 0.999 else 1.0)),
        )
        self._draw_ellipse_body(frame, ra, rb, pad)
        self._draw_ellipse_annotations(frame, ra, rb, ep_extras)


__all__ = ["Ellipse2D"]
