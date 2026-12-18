"""2D point marker and annular ring shapes: Dot2D and Ring2D."""

import math
import skia
from typing import Any, Optional, Sequence, Tuple, Union

from engine.core import Surface, _parse_color
from engine.shaders import get_shared_gl2d_renderer
from engine.typesetting import Formula
from engine.utils.math import clamp as _clamp
from ._geom_helpers import (
    _Draw2DFrame,
    _math_label,
    compute_label_pos,
    draw_point_marker,
)
from .base import _Shape2DBase
from .circles import Circle2D


class Dot2D(Circle2D):
    """
    Dot / LabeledDot Node: A filled circular point marker tailored for coordinates, nodes, and vertices.
    Supports optional pedagogical math label positioning via compute_label_pos.
    """

    def __init__(
        self,
        point: Optional[Union[Tuple[float, float], Sequence[float], str]] = None,
        radius: float = 6.0,
        color: Tuple[int, int, int] = (255, 255, 255),
        fill_opacity: float = 1.0,
        label: Optional[Union[str, Any]] = None,
        **kwargs,
    ):
        """Initialize instance state."""
        if isinstance(point, str):
            label = point if label is None else label
            point = None
        elif point is not None:
            kwargs["x"] = point[0]
            kwargs["y"] = point[1]

        kwargs.setdefault("stroke_width", 0.0)
        fc = kwargs.pop("fill_color", color)
        self.label = label if label is not None else kwargs.pop("name", kwargs.pop("text", None))
        self.label_direction = kwargs.pop("label_direction", (0.0, -1.0))
        self.label_font_size = kwargs.pop("label_font_size", kwargs.pop("font_size", 28))
        self.label_color = kwargs.pop("label_color", color)
        self.label_offset = kwargs.pop("label_offset", kwargs.pop("buff", None))

        super().__init__(
            radius=radius, color=color, fill=True, fill_color=fc,
            fill_opacity=fill_opacity, **kwargs,
        )
        self._dot_formula = None
        if self.label:
            try:
                self._dot_formula = (
                    self.label if isinstance(self.label, Formula)
                    else Formula(_math_label(str(self.label)), font_size=self.label_font_size, color=self.label_color)
                )
            except (TypeError, ValueError, RuntimeError):
                self._dot_formula = None

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the 2D shape onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        ep = self._eased()
        if ep <= 0:
            return
        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        r = max(1.0, float(self.radius * sc * ep))
        col = self.fill_color if self.fill else (self.color or (255, 255, 255))
        alpha = (self._fill_alpha() / 255.0) if self.fill else (self.opacity / 255.0)
        canvas = surface.canvas if hasattr(surface, "canvas") else surface
        canvas.drawCircle(
            float(cx), float(cy), r,
            skia.Paint(Color=_parse_color(col, alpha), Style=skia.Paint.kFill_Style, AntiAlias=True),
        )
        if self.stroke_width > 0 and self.stroke_color:
            canvas.drawCircle(
                float(cx), float(cy), r,
                skia.Paint(
                    Color=_parse_color(self.stroke_color, self._stroke_alpha() / 255.0),
                    Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, float(self.stroke_width * sc)), AntiAlias=True,
                ),
            )
        if self._dot_formula is not None:
            self._dot_formula.scale = sc
            fw, fh = self._dot_formula.get_width(), self._dot_formula.get_height()
            dx, dy = self.label_direction
            gap = (self.label_offset * sc) if self.label_offset is not None else None
            lx, ly = compute_label_pos(cx, cy, dx, dy, fw, fh, pt_r=r, gap=gap, sc=sc)
            self._dot_formula.opacity = int(round(self.opacity * ep))
            self._dot_formula.x = lx - fw / 2.0
            self._dot_formula.y = ly - fh / 2.0
            self._dot_formula.draw(surface, camera=False)


class Ring2D(_Shape2DBase):
    """Animated annular ring (donut / hollow circle) with inner/outer radius guides."""

    def __init__(
        self,
        outer_radius: float = 100.0,
        inner_radius: float = 60.0,
        start_angle: float = 90.0,
        clockwise: bool = False,
        draw_mode: str = "one_by_one",
        **opts,
    ):
        """Initialize instance state."""
        self.center_name = opts.pop("center_name", None)
        self.show_center = bool(opts.pop("show_center", False))
        self.show_outer_radius = bool(opts.pop("show_outer_radius", False))
        self.outer_radius_name = opts.pop("outer_radius_name", None)
        self.show_inner_radius = bool(opts.pop("show_inner_radius", False))
        self.inner_radius_name = opts.pop("inner_radius_name", None)
        self.radius_font_size = opts.pop("radius_font_size", None)
        self.outer_radius_font_size = opts.pop("outer_radius_font_size", None)
        self.inner_radius_font_size = opts.pop("inner_radius_font_size", None)

        super().__init__(**opts)
        self.outer_radius = outer_radius
        self.inner_radius = inner_radius
        self.start_angle = start_angle
        self.clockwise = clockwise
        self.draw_mode = draw_mode

        self._formulas = {}
        self._init_labels()

    def _init_labels(self):
        """Internal helper to init labels."""
        col = self.stroke_color if self.stroke_color else (255, 255, 255)
        base_fs = self.font_size or max(28, min(80, int(self.outer_radius * 0.24)))
        default_r_fs = max(24, min(76, int(base_fs * 0.92)))
        r_fs_out = self.outer_radius_font_size or self.radius_font_size or default_r_fs
        r_fs_in = self.inner_radius_font_size or self.radius_font_size or default_r_fs
        if self.center_name:
            self._formulas["center"] = Formula(_math_label(self.center_name), font_size=base_fs, color=col)
        if self.outer_radius_name:
            self._formulas["outer_radius"] = Formula(_math_label(self.outer_radius_name), font_size=r_fs_out, color=col)
        if self.inner_radius_name:
            self._formulas["inner_radius"] = Formula(_math_label(self.inner_radius_name), font_size=r_fs_in, color=col)

    @property
    def wall_thickness(self) -> float:
        """Wall thickness."""
        return self.outer_radius - self.inner_radius

    @property
    def thickness(self) -> float:
        """Thickness."""
        return self.wall_thickness

    @thickness.setter
    def thickness(self, val: float):
        """Thickness."""
        self.inner_radius = max(0.0, self.outer_radius - float(val))

    @property
    def width(self) -> float:
        """Returns outer bounding width ``2 * outer_radius``."""
        return 2.0 * self.outer_radius

    @width.setter
    def width(self, val: float):
        """Resizes ring outer and inner radii proportionally from outer width."""
        ratio = self.inner_radius / self.outer_radius if self.outer_radius > 0 else 0.5
        self.outer_radius = float(val) / 2.0
        self.inner_radius = self.outer_radius * ratio

    @property
    def height(self) -> float:
        """Returns outer bounding height ``2 * outer_radius``."""
        return 2.0 * self.outer_radius

    @height.setter
    def height(self, val: float):
        """Resizes ring proportionally from outer height."""
        self.width = val

    @property
    def area(self) -> float:
        """Returns annular area ``pi * (R**2 - r**2)``."""
        return math.pi * (self.outer_radius ** 2 - self.inner_radius ** 2)

    @property
    def R(self) -> float:
        """Returns outer radius ``R``."""
        return self.outer_radius

    @R.setter
    def R(self, val: float):
        """Sets outer radius ``R``."""
        self.outer_radius = float(val)

    @property
    def r(self) -> float:
        """Returns inner radius ``r``."""
        return self.inner_radius

    @r.setter
    def r(self, val: float):
        """Sets inner radius ``r``."""
        self.inner_radius = float(val)

    @property
    def mean_radius(self) -> float:
        """Mean radius."""
        return (self.outer_radius + self.inner_radius) / 2.0

    @property
    def outer_circumference(self) -> float:
        """Outer circumference."""
        return 2.0 * math.pi * self.outer_radius

    @property
    def inner_circumference(self) -> float:
        """Inner circumference."""
        return 2.0 * math.pi * self.inner_radius

    @property
    def perimeter(self) -> float:
        """Perimeter."""
        return 2.0 * math.pi * (self.outer_radius + self.inner_radius)

    def point_at_angle(self, angle: float, which: str = "mean", in_degrees: bool = True) -> Tuple[float, float]:
        """Point at angle."""
        deg = angle if in_degrees else math.degrees(angle)
        rad = math.radians(deg - self.rotation)
        rad_val = (self.outer_radius if which == "outer" else self.inner_radius if which == "inner" else self.mean_radius) * float(self.scale)
        return (self.x + rad_val * math.cos(rad), self.y - rad_val * math.sin(rad))

    def point_from_proportion(self, alpha: float, which: str = "mean") -> Tuple[float, float]:
        """Point from proportion."""
        p = _clamp(alpha)
        sweep = -360.0 * p if self.clockwise else 360.0 * p
        return self.point_at_angle(self.start_angle + sweep, which=which)

    def get_bounding_box(self) -> Tuple[float, float, float, float]:
        """Return bounding box."""
        R = float(self.outer_radius) * float(self.scale)
        return (self.x - R, self.y - R, self.x + R, self.y + R)

    def _draw_ring_stroke_pair(
        self, frame: _Draw2DFrame, radii: Tuple[float, float], eff_start: float,
        progs: Tuple[float, float], paint: skia.Paint,
    ) -> None:
        """Internal helper to draw ring stroke pair."""
        sk_canvas, cx, cy = frame.canvas, frame.cx, frame.cy
        for rad, s_prog in zip(radii, progs):
            if s_prog >= 0.999:
                sk_canvas.drawCircle(float(cx), float(cy), float(rad), paint)
            elif s_prog > 0.001:
                sk_rect = skia.Rect(float(cx - rad), float(cy - rad), float(cx + rad), float(cy + rad))
                swp = -360.0 * s_prog if self.clockwise else 360.0 * s_prog
                sk_canvas.drawArc(sk_rect, float(-eff_start), float(-swp), False, paint)

    def _draw_ring_body(
        self, frame: _Draw2DFrame, R_out: float, R_in: float, pad: int,
        eff_start: float, mode: str, progs: Tuple[float, float],
    ) -> None:
        """Internal helper to draw ring body."""
        surface, sk_canvas, cx, cy = frame.surface, frame.canvas, frame.cx, frame.cy
        sc, sw, stroke_prog, fill_prog, ep_shape = frame.sc, frame.sw, frame.stroke_prog, frame.fill_prog, frame.ep_shape
        W = H = int(R_out * 2 + pad * 2)
        if self.sheen_factor > 0.0 and self.use_gl and not self.dash_stroke and (stroke_prog >= 0.999 or mode in ("together", "simultaneous", "both")):
            gl2d = get_shared_gl2d_renderer(require=False)
            sweep = 360.0 * stroke_prog
            sweep_angles = (eff_start, -sweep if self.clockwise else sweep) if stroke_prog < 0.999 else None
            gl_surf = gl2d.render_sdf(
                width=max(1, W), height=max(1, H), shape_type=2,
                geom_params=(float(R_in), float(R_out), 0.0, 0.0),
                fill_color=self.fill_color if (frame.has_fill and fill_prog > 0.001) else None,
                fill_alpha=(self._fill_alpha() / 255.0) * fill_prog,
                stroke_color=self.stroke_color, stroke_width=float(sw) if self.stroke_width > 0 else 0.0,
                stroke_alpha=(self._stroke_alpha() / 255.0) * (min(1.0, stroke_prog * 10.0) if ep_shape < 0.999 else 1.0),
                background_stroke_color=self.background_stroke_color,
                background_stroke_width=float(self.background_stroke_width * sc),
                background_stroke_alpha=self.background_stroke_opacity * (self.opacity / 255.0),
                gradient=self.gradient, gradient_angle=self.gradient_angle,
                rotation=math.radians(self.rotation), sweep_angles=sweep_angles,
                sheen_factor=self.sheen_factor, sheen_direction=self.sheen_direction,
            ) if gl2d is not None else None
            if gl_surf is not None:
                surface.blit(gl_surf, (cx - W * 0.5, cy - H * 0.5))
                return

        sk_canvas.save()
        if frame.has_fill and frame.fill_a > 2:
            fill_paint = self._make_skia_fill_paint(fill_prog, cx - R_out, cy - R_out, cx + R_out, cy + R_out)
            fill_path = skia.Path()
            fill_path.addCircle(float(cx), float(cy), float(R_out))
            fill_path.addCircle(float(cx), float(cy), float(R_in))
            fill_path.setFillType(skia.PathFillType.kEvenOdd)
            sk_canvas.drawPath(fill_path, fill_paint)

        bg_paint = self._make_skia_bg_paint(sc)
        if bg_paint is not None:
            self._draw_ring_stroke_pair(frame, (R_out, R_in), eff_start, progs, bg_paint)
        if self.stroke_color and frame.stroke_a > 2 and self.stroke_width > 0:
            self._draw_ring_stroke_pair(frame, (R_out, R_in), eff_start, progs, self._make_skia_stroke_paint(sw, sc, stroke_prog, ep_shape))
        sk_canvas.restore()

    def _draw_ring_radius_guide(
        self, frame: _Draw2DFrame, radius_px: float, ang_deg: float, seg_ep: float, R_out: float,
        label_spec: Tuple[str, Optional[str], float, float, float], ep_extras: float,
    ) -> None:
        """Internal helper to draw ring radius guide."""
        label_key, label_text, label_mid_r, label_thresh, label_den = label_spec
        surface, sk_canvas, lx, ly = frame.surface, frame.canvas, frame.cx, frame.cy
        sw, sc, stroke_a = frame.sw, frame.sc, frame.stroke_a
        rad_ang = math.radians(ang_deg)
        r_bound = max(1.0, radius_px - (sw / 2.0 if self.stroke_width > 0 else 0.0))
        if seg_ep > 0:
            rx, ry = lx + (r_bound * seg_ep) * math.cos(rad_ang), ly - (r_bound * seg_ep) * math.sin(rad_ang)
            rad_paint = skia.Paint(
                Color=_parse_color(self.stroke_color or (255, 255, 255), (stroke_a / 255.0) * min(1.0, seg_ep * 1.5)),
                Style=skia.Paint.kStroke_Style, StrokeWidth=float(max(2, int(round(sw * 0.75)))),
                AntiAlias=True, StrokeCap=skia.Paint.kRound_Cap,
            )
            sk_canvas.drawLine(float(lx), float(ly), float(rx), float(ry), rad_paint)
        if label_text and ep_extras >= label_thresh:
            mx, my = lx + label_mid_r * math.cos(rad_ang), ly - label_mid_r * math.sin(rad_ang)
            perp_ang = math.radians(ang_deg + 90.0)
            self._place_and_blit_formula(
                surface, label_key, mx, my, math.cos(perp_ang), -math.sin(perp_ang),
                sc, stroke_a, pt_r=sw / 2.0, shape_size=R_out,
                alpha_mult=_clamp((ep_extras - label_thresh) / label_den),
            )

    def _draw_ring_annotations(
        self, frame: _Draw2DFrame, R_out: float, R_in: float, ep_extras: float,
    ) -> None:
        """Internal helper to draw ring annotations."""
        surface, lx, ly, sc, sw, stroke_a = frame.surface, frame.cx, frame.cy, frame.sc, frame.sw, frame.stroke_a
        if not ((self.center_name or self.show_center or self.show_outer_radius or self.outer_radius_name or self.show_inner_radius or self.inner_radius_name) and ep_extras > 0):
            return
        pt_r = max(3.5 * sc, sw * 1.25)
        if self.show_outer_radius:
            r_out_bound = max(1.0, R_out - (sw / 2.0 if self.stroke_width > 0 else 0.0))
            m_r = (R_in + r_out_bound) / 2.0 if self.show_inner_radius else (r_out_bound / 2.0)
            self._draw_ring_radius_guide(
                frame, R_out, -self.rotation, min(1.0, ep_extras / 0.33),
                R_out, ("outer_radius", self.outer_radius_name, m_r, 0.83, 0.15), ep_extras,
            )
        if self.show_inner_radius:
            ang_in = (45.0 if self.show_outer_radius else 0.0) - self.rotation
            self._draw_ring_radius_guide(
                frame, R_in, ang_in, min(1.0, (ep_extras - 0.33) / 0.33) if ep_extras > 0.33 else 0.0,
                R_out, ("inner_radius", self.inner_radius_name, R_in / 2.0, 0.92, 0.08), ep_extras,
            )
        if (self.center_name or self.show_center) and ep_extras >= 0.66:
            col_s = (*self.stroke_color, stroke_a) if self.stroke_color else (255, 255, 255, stroke_a)
            draw_point_marker(surface, (lx, ly), pt_r, (*col_s[:3], int(stroke_a * _clamp((ep_extras - 0.66) / 0.12))))
            if self.center_name and ep_extras > 0.78:
                self._place_and_blit_formula(
                    surface, "center", lx, ly, -0.7071, -0.7071, sc, stroke_a, pt_r=pt_r, shape_size=R_out,
                    alpha_mult=_clamp((ep_extras - 0.78) / 0.18),
                )

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the 2D shape onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        ep = self._eased()
        if ep <= 0:
            return
        has_extras = bool(
            self.center_name or self.show_center or self.show_outer_radius
            or self.outer_radius_name or self.show_inner_radius or self.inner_radius_name
        )
        ep_shape, ep_extras = self._split_extras_progress(ep, has_extras)

        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        R_out, R_in = max(0.5, float(self.outer_radius * sc)), max(0.5, float(self.inner_radius * sc))
        sw = max(1, round(self.stroke_width * sc)) | 1
        max_label_dim = max([max(f._bounding_box[2], f._bounding_box[3]) * sc for f in self._formulas.values()] + [100])
        pad = max(int(self.background_stroke_width * sc) + sw, sw) + int(max_label_dim) + 50

        stroke_prog, fill_prog = self._compute_draw_progress(ep_shape)
        has_fill = bool(self.fill and self.fill_color and self._fill_alpha() > 2)
        fill_a = int(self._fill_alpha() * fill_prog)
        stroke_a = int(self._stroke_alpha() * (min(1.0, stroke_prog * 10.0) if ep_shape < 0.999 else 1.0))

        eff_start = self.start_angle - self.rotation
        mode = self.draw_mode
        if mode in ("together", "simultaneous", "both"):
            s_out = s_in = stroke_prog
        elif mode == "inner_first":
            s_in, s_out = _clamp(stroke_prog / 0.5), _clamp((stroke_prog - 0.5) / 0.5)
        else:
            s_out, s_in = _clamp(stroke_prog / 0.5), _clamp((stroke_prog - 0.5) / 0.5)

        frame = _Draw2DFrame(
            surface=surface,
            canvas=surface.canvas if hasattr(surface, "canvas") else surface,
            cx=cx, cy=cy, sc=sc, sw=sw,
            stroke_prog=stroke_prog, fill_prog=fill_prog, ep_shape=ep_shape, has_fill=has_fill,
            fill_a=fill_a, stroke_a=stroke_a,
        )
        self._draw_ring_body(frame, R_out, R_in, pad, eff_start, mode, (s_out, s_in))
        self._draw_ring_annotations(frame, R_out, R_in, ep_extras)


__all__ = ["Dot2D", "Ring2D"]
