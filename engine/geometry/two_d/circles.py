"""2D circular shape: Circle2D."""

import math
import skia
from typing import Any, Optional, Tuple

from engine.core import Surface, _parse_color
from engine.shaders import get_shared_gl2d_renderer
from engine.typesetting import Formula
from engine.utils.opts import expose_opts_signature
from engine.utils.math import clamp as _clamp
from ._geom_helpers import (
    _Draw2DFrame,
    _math_label,
    draw_point_marker,
)
from .base import _Shape2DBase

_CIRCLE_OPT_DEFAULTS = {
    "center_name": None,
    "show_center": False,
    "show_radius": False,
    "radius_name": None,
    "radius_angle": 0.0,
    "radius_label_offset": 18.0,
    "radius_font_size": None,
}


class Circle2D(_Shape2DBase):
    """
    Animated circle.

    Mathematical parameters
    ─────────────────────────
    radius       : Radius in logical pixels.
    start_angle  : Angle (degrees) at which the draw sweep begins.
                   0° = 3-o'clock, 90° = 12-o'clock (y-axis up convention).
    clockwise    : Sweep direction.

    Animation
    ─────────
    progress=0 → dot,  progress=1 → full circle.
    The fill fades in together with the stroke sweep.
    """

    def __init__(
        self,
        radius:      Optional[float] = None,
        r:           Optional[float] = None,
        start_angle: float = 90.0,
        clockwise:   bool  = False,
        fill:        bool  = False,
        **kwargs,
    ):
        """Initialize a 2D animated circle with optional center and radius annotations."""
        center_name = kwargs.pop("center_name", _CIRCLE_OPT_DEFAULTS["center_name"])
        show_center = kwargs.pop("show_center", _CIRCLE_OPT_DEFAULTS["show_center"])
        show_radius = kwargs.pop("show_radius", _CIRCLE_OPT_DEFAULTS["show_radius"])
        radius_name = kwargs.pop("radius_name", _CIRCLE_OPT_DEFAULTS["radius_name"])
        radius_angle = kwargs.pop("radius_angle", _CIRCLE_OPT_DEFAULTS["radius_angle"])
        radius_label_offset = kwargs.pop("radius_label_offset", _CIRCLE_OPT_DEFAULTS["radius_label_offset"])
        radius_font_size = kwargs.pop("radius_font_size", _CIRCLE_OPT_DEFAULTS["radius_font_size"])
        super().__init__(fill=fill, **kwargs)
        r_val = radius if radius is not None else r if r is not None else 80.0
        self.radius              = float(r_val)
        self.start_angle         = start_angle
        self.clockwise           = clockwise
        self.center_name         = center_name
        self.show_center         = show_center
        self.show_radius         = show_radius
        self.radius_name         = radius_name
        self.radius_angle        = radius_angle
        self.radius_label_offset = radius_label_offset
        self.radius_font_size    = radius_font_size
        
        self._formulas = {}
        self._init_labels()

    expose_opts_signature(__init__, _CIRCLE_OPT_DEFAULTS)
        
    def _init_labels(self):
        """Internal helper to init labels."""
        col = self.stroke_color if self.stroke_color else (255, 255, 255)
        base_fs = self.font_size or max(28, min(80, int(self.radius * 0.24)))
        r_fs = self.radius_font_size if self.radius_font_size is not None else max(26, min(76, int(base_fs * 0.96)))
        if self.center_name:
            self._formulas['center'] = Formula(_math_label(self.center_name), font_size=base_fs, color=col)
        if self.radius_name:
            self._formulas['radius'] = Formula(_math_label(self.radius_name), font_size=r_fs, color=col)

    @property
    def diameter(self) -> float:
        """Diameter."""
        return self.radius * 2.0

    @diameter.setter
    def diameter(self, val: float) -> None:
        """Diameter."""
        self.radius = float(val) / 2.0

    @property
    def width(self) -> float:
        """Returns circle diameter (horizontal width)."""
        return self.radius * 2.0

    @width.setter
    def width(self, val: float) -> None:
        """Sets circle diameter from horizontal width."""
        self.radius = float(val) / 2.0

    @property
    def height(self) -> float:
        """Returns circle diameter (vertical height)."""
        return self.radius * 2.0

    @height.setter
    def height(self, val: float) -> None:
        """Sets circle diameter from vertical height."""
        self.radius = float(val) / 2.0

    @property
    def area(self) -> float:
        """Returns circle area ``pi * r**2``."""
        return math.pi * self.radius ** 2

    @property
    def circumference(self) -> float:
        """Circumference."""
        return 2.0 * math.pi * self.radius

    @property
    def perimeter(self) -> float:
        """Perimeter."""
        return self.circumference

    def get_radius(self) -> float:
        """Returns the radius of the circle in World Space."""
        return float(self.radius)

    @classmethod
    def from_three_points(cls, p1: Tuple[float, float], p2: Tuple[float, float], p3: Tuple[float, float], **kwargs) -> 'Circle2D':
        """
        Creates an Circle2D passing through three specified non-collinear 2D points.
        Uses the exact analytical circumcenter formula for three non-collinear points.
        """
        x1, y1 = float(p1[0]), float(p1[1])
        x2, y2 = float(p2[0]), float(p2[1])
        x3, y3 = float(p3[0]), float(p3[1])
        d = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
        if abs(d) < 1e-7:
            raise ValueError(f"Points {p1}, {p2}, {p3} are collinear; cannot determine a unique circle.")
        ux = ((x1**2 + y1**2) * (y2 - y3) + (x2**2 + y2**2) * (y3 - y1) + (x3**2 + y3**2) * (y1 - y2)) / d
        uy = ((x1**2 + y1**2) * (x3 - x2) + (x2**2 + y2**2) * (x1 - x3) + (x3**2 + y3**2) * (x2 - x1)) / d
        r = math.hypot(x1 - ux, y1 - uy)
        return cls(x=ux, y=uy, radius=r, **kwargs)

    def surround(self, mobject: Any, buffer_factor: float = 1.2, buff: Optional[float] = None) -> 'Circle2D':
        """Modifies this circle to surround a given Node with a customizable buffer factor or padding buff."""
        return super().surround(mobject, buffer_factor=buffer_factor, buff=buff)

    def get_start(self) -> Tuple[float, float]:
        """Returns the start point of the circle sweep."""
        return self.point_at_angle(self.start_angle)

    def get_end(self) -> Tuple[float, float]:
        """Returns the end point of the circle sweep."""
        sweep = -360.0 if self.clockwise else 360.0
        return self.point_at_angle(self.start_angle + sweep)

    def point_at_angle(self, angle: float, in_degrees: bool = True) -> Tuple[float, float]:
        """
        Returns the (x, y) coordinate along the circle perimeter at a specified angle.
        Incorporates circle center (self.x, self.y), self.scale, and self.rotation.
        """
        deg = angle if in_degrees else math.degrees(angle)
        rad = math.radians(deg - self.rotation)
        r = float(self.radius) * float(self.scale)
        return (self.x + r * math.cos(rad), self.y - r * math.sin(rad))

    def tangent_at_angle(self, angle: float, in_degrees: bool = True) -> Tuple[float, float]:
        """Returns the unit tangent vector (tx, ty) along the circle at a specified angle."""
        deg = angle if in_degrees else math.degrees(angle)
        rad = math.radians(deg - self.rotation)
        return (-math.sin(rad), -math.cos(rad))

    def normal_at_angle(self, angle: float, in_degrees: bool = True) -> Tuple[float, float]:
        """Returns the unit outward normal vector (nx, ny) at a specified angle."""
        deg = angle if in_degrees else math.degrees(angle)
        rad = math.radians(deg - self.rotation)
        return (math.cos(rad), -math.sin(rad))

    def arc_length(self, span: float = 360.0, in_degrees: bool = True) -> float:
        """Returns the arc length for an angular span."""
        deg = span if in_degrees else math.degrees(span)
        return self.radius * math.radians(abs(deg))

    def point_from_proportion(self, alpha: float) -> Tuple[float, float]:
        """
        Returns the perimeter coordinate at proportion alpha in [0, 1].
        Starts at start_angle and advances along the sweep direction.
        """
        sweep = -360.0 if self.clockwise else 360.0
        ang = self.start_angle + sweep * _clamp(alpha)
        return self.point_at_angle(ang, in_degrees=True)

    def get_bounding_box(self) -> Tuple[float, float, float, float]:
        """Returns (min_x, min_y, max_x, max_y) in World Space."""
        r = float(self.radius) * float(self.scale)
        return (self.x - r, self.y - r, self.x + r, self.y + r)

    def _draw_circle_body(self, frame: _Draw2DFrame, r: float, pad: float) -> None:
        """Internal helper to draw circle body."""
        surface, canvas, cx, cy = frame.surface, frame.canvas, frame.cx, frame.cy
        sc, sw, stroke_prog, fill_prog, ep_shape = frame.sc, frame.sw, frame.stroke_prog, frame.fill_prog, frame.ep_shape
        has_fill, fill_a, stroke_a = frame.has_fill, frame.fill_a, frame.stroke_a
        if self.sheen_factor != 0.0 and self.use_gl and not self.dash_stroke:
            gl2d = get_shared_gl2d_renderer(require=False)
            canvas_size = int(math.ceil(r * 2 + pad * 2))
            sweep = 360.0 * stroke_prog
            sweep_angles = (self.start_angle, -sweep if self.clockwise else sweep) if stroke_prog < 0.999 else None
            gl_surf = gl2d.render_sdf(
                width=canvas_size, height=canvas_size, shape_type=0,
                geom_params=(float(r), 0.0, 0.0, 0.0),
                fill_color=self.fill_color if (has_fill and fill_prog > 0.001) else None,
                fill_alpha=(self._fill_alpha() / 255.0) * fill_prog,
                stroke_color=self.stroke_color,
                stroke_width=float(sw) if self.stroke_width > 0 else 0.0,
                stroke_alpha=(self._stroke_alpha() / 255.0) * (min(1.0, stroke_prog * 10.0) if ep_shape < 0.999 else 1.0),
                background_stroke_color=self.background_stroke_color,
                background_stroke_width=float(self.background_stroke_width * sc),
                background_stroke_alpha=self.background_stroke_opacity * (self.opacity / 255.0),
                gradient=self.gradient, gradient_angle=self.gradient_angle,
                rotation=math.radians(self.rotation), sweep_angles=sweep_angles,
                sheen_factor=self.sheen_factor, sheen_direction=self.sheen_direction,
            ) if gl2d is not None else None
            if gl_surf is not None:
                surface.blit(gl_surf, (cx - canvas_size * 0.5, cy - canvas_size * 0.5))
                return

        canvas.save()
        bg_paint = self._make_skia_bg_paint(sc)
        if bg_paint is not None:
            if stroke_prog < 0.999:
                sk_rect = skia.Rect(float(cx - r), float(cy - r), float(cx + r), float(cy + r))
                sweep = 360.0 * stroke_prog
                sweep_angle = -sweep if self.clockwise else sweep
                canvas.drawArc(sk_rect, float(-(self.start_angle - self.rotation)), float(-sweep_angle), False, bg_paint)
            else:
                canvas.drawCircle(float(cx), float(cy), float(r), bg_paint)

        if has_fill and fill_a > 2:
            fill_paint = self._make_skia_fill_paint(fill_prog, cx - r, cy - r, cx + r, cy + r)
            canvas.drawCircle(float(cx), float(cy), float(r), fill_paint)

        if self.stroke_color and stroke_a > 2 and self.stroke_width > 0:
            stroke_paint = self._make_skia_stroke_paint(sw, sc, stroke_prog, ep_shape)
            if stroke_prog < 0.999:
                sk_rect = skia.Rect(float(cx - r), float(cy - r), float(cx + r), float(cy + r))
                sweep = 360.0 * stroke_prog
                sweep_angle = -sweep if self.clockwise else sweep
                canvas.drawArc(sk_rect, float(-(self.start_angle - self.rotation)), float(-sweep_angle), False, stroke_paint)
            else:
                canvas.drawCircle(float(cx), float(cy), float(r), stroke_paint)
        canvas.restore()

    def _draw_circle_annotations(self, frame: _Draw2DFrame, r: float, ep_extras: float) -> None:
        """Internal helper to draw circle annotations."""
        if not ((self.show_radius or self.center_name or self.radius_name or self.show_center) and ep_extras > 0):
            return
        surface, canvas, cx, cy = frame.surface, frame.canvas, frame.cx, frame.cy
        sw, sc, stroke_a = frame.sw, frame.sc, frame.stroke_a
        col_s = (*self.stroke_color, stroke_a) if self.stroke_color else (255, 255, 255, stroke_a)
        pt_r = max(3.5 * sc, sw * 1.25)

        if self.show_radius:
            r_boundary = max(1.0, r - (sw / 2.0 if self.stroke_width > 0 else 0.0))
            t_rad_line = min(1.0, ep_extras / 0.60)
            curr_r = r_boundary * t_rad_line
            eff_ang = self.radius_angle - self.rotation
            rad_ang = math.radians(eff_ang)
            if t_rad_line > 0:
                rad_paint = skia.Paint(
                    Color=_parse_color(self.stroke_color or (255, 255, 255), (stroke_a / 255.0) * min(1.0, t_rad_line * 1.5)),
                    Style=skia.Paint.kStroke_Style, StrokeWidth=float(max(2, int(round(sw * 0.75)))),
                    AntiAlias=True, StrokeCap=skia.Paint.kRound_Cap,
                )
                canvas.drawLine(float(cx), float(cy), float(cx + curr_r * math.cos(rad_ang)), float(cy - curr_r * math.sin(rad_ang)), rad_paint)

            if self.radius_name and ep_extras > 0.60:
                t_rl = _clamp((ep_extras - 0.60) / 0.35)
                mx = cx + (r_boundary / 2.0) * math.cos(rad_ang)
                my = cy - (r_boundary / 2.0) * math.sin(rad_ang)
                if isinstance(self.radius_label_offset, (tuple, list)) and len(self.radius_label_offset) == 2:
                    self._blit_formula(surface, 'radius', mx + self.radius_label_offset[0] * sc, my + self.radius_label_offset[1] * sc, sc, stroke_a, alpha_mult=t_rl)
                else:
                    perp_ang = math.radians(eff_ang + 90.0)
                    self._place_and_blit_formula(surface, 'radius', mx, my, math.cos(perp_ang), -math.sin(perp_ang), sc, stroke_a, pt_r=sw / 2.0, shape_size=r, alpha_mult=t_rl)

        if self.center_name or self.show_center:
            t_cp = min(1.0, ep_extras / 0.25)
            draw_point_marker(surface, (cx, cy), pt_r, (*col_s[:3], int(stroke_a * t_cp)))
            if self.center_name and ep_extras > 0.25:
                t_cl = _clamp((ep_extras - 0.25) / 0.35)
                if self.show_radius:
                    eff_ang = self.radius_angle - self.rotation
                    dx_c, dy_c = math.cos(math.radians(eff_ang + 150.0)), -math.sin(math.radians(eff_ang + 150.0))
                else:
                    dx_c, dy_c = -0.7071, -0.7071
                self._place_and_blit_formula(surface, 'center', cx, cy, dx_c, dy_c, sc, stroke_a, pt_r=pt_r, shape_size=r, alpha_mult=t_cl)

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the 2D circle, labels, and radius helpers onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        ep = self._eased()
        if ep <= 0:
            return
        has_extras = bool(self.show_radius or self.center_name or self.radius_name or self.show_center)
        ep_shape, ep_extras = self._split_extras_progress(ep, has_extras)

        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        r = max(0.5, float(self.radius * sc))
        max_label_dim = max([max(f._bounding_box[2], f._bounding_box[3]) * sc for f in self._formulas.values()] + [100])
        pad = max(r, int(self.background_stroke_width * sc)) + int(max_label_dim) + 50
        sw = max(0.5, float(self.stroke_width * sc))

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
        self._draw_circle_body(frame, r, pad)
        self._draw_circle_annotations(frame, r, ep_extras)


__all__ = ["Circle2D"]
