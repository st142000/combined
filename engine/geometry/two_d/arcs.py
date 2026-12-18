"""2D circular arc shape: Arc2D."""

import math
import skia
from typing import List, Optional, Tuple

from engine.core import Surface, _parse_color
from engine.shaders import get_shared_gl2d_renderer
from engine.typesetting import Formula
from engine.utils.math import clamp as _clamp
from ._geom_helpers import (
    _Draw2DFrame,
    _math_label,
    clamp_arc_sweep,
    draw_point_marker,
    draw_radial_angle_indicator,
)
from .base import _Shape2DBase


def _arc_cardinal_pts(cx: float, cy: float, r: float, start_deg: float, sweep_deg: float) -> List[Tuple[float, float]]:
    """Returns cardinal axis-extrema points (0/90/180/270 deg) lying within an arc sweep."""
    pts = []
    span = abs(sweep_deg)
    for c_deg in (0.0, 90.0, 180.0, 270.0):
        delta = ((c_deg - start_deg) % 360.0) if sweep_deg >= 0 else ((start_deg - c_deg) % 360.0)
        if delta <= span + 1e-6:
            rad = math.radians(c_deg)
            pts.append((cx + r * math.cos(rad), cy - r * math.sin(rad)))
    return pts


class Arc2D(_Shape2DBase):
    """
    Open arc / curved path with pedagogical angle & label features.
    Can act as a sector/pie slice if fill=True and show_radius=True.

    Mathematical parameters
    ─────────────────────────
    radius       : Arc radius in logical pixels.
    start_angle  : Start angle in degrees (90 = 12-o'clock).
    arc_span     : Total angular span in degrees (default 270°).
    clockwise    : Sweep direction.

    Pedagogical parameters
    ───────────────────────
    show_radius  : Whether to draw the radii lines from center to arc endpoints.
    cap_dots     : Whether to draw filled circles at the arc endpoints.
    cap_radius   : Radius of the cap dots in logical pixels.
    point_names  : Tuple of labels for the arc's endpoints (e.g., ("A", "B")).
    center_name  : Label for the center origin (e.g., "O").
    show_angle   : Draw a smaller inner arc to denote the angle between radii.
    minor_angle  : Whether the angle arc and label represent the shortest path (minor).
    angle_label  : True for exact degree value, "rad" for radians, or specific string (e.g. r"\\theta").
    """

    def __init__(self, radius: float = 90.0, start_angle: float = 135.0, arc_span: float = 270.0, clockwise: bool = False, **opts):
        """Initialize instance state."""
        opts.setdefault("fill_color", None)
        self.show_radius = bool(opts.pop("show_radius", False))
        sv, cap_dots = opts.pop("show_vertices", None), opts.pop("cap_dots", False)
        self.cap_dots = sv if sv is not None else cap_dots
        self.cap_radius = float(opts.pop("cap_radius", 0.0))
        vn, pn = opts.pop("vertex_names", None), opts.pop("point_names", None)
        self.point_names = vn if vn is not None else pn
        self.center_name = opts.pop("center_name", None)
        self.show_center = bool(opts.pop("show_center", False))
        self.show_angle = bool(opts.pop("show_angle", False))
        self.minor_angle = bool(opts.pop("minor_angle", True))
        self.angle_label = opts.pop("angle_label", None)
        self.angle_font_size = opts.pop("angle_font_size", None)
        self.angle_radius = opts.pop("angle_radius", None)
        self.right_angle = bool(opts.pop("right_angle", False))
        self.right_angle_size = opts.pop("right_angle_size", None)
        super().__init__(**opts)
        self.radius = radius
        self.start_angle = start_angle
        self.arc_span = arc_span
        self.clockwise = clockwise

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
        """Names labeling the arc endpoints."""
        return self.point_names

    @vertex_names.setter
    def vertex_names(self, val: Optional[Tuple[str, ...]]):
        """Updates endpoint vertex label names."""
        self.point_names = val
        self._formulas.clear()
        self._init_labels()

    def _init_labels(self):
        """Compile Formula labels internally."""
        # Formula color should default to stroke_color or white
        col = self.stroke_color if self.stroke_color else (255, 255, 255)
        base_fs = self.font_size or max(28, min(80, int(self.radius * 0.24)))
        a_fs = self.angle_font_size if self.angle_font_size is not None else max(24, min(76, int(base_fs * 0.92)))
        
        if self.center_name:
            self._formulas['center'] = Formula(_math_label(self.center_name), font_size=base_fs, color=col)
        
        if self.point_names and len(self.point_names) == 2:
            self._formulas['p0'] = Formula(_math_label(self.point_names[0]), font_size=base_fs, color=col)
            self._formulas['p1'] = Formula(_math_label(self.point_names[1]), font_size=base_fs, color=col)
            
        if self.angle_label:
            if self.angle_label is True:
                ang = self.arc_span if not self.minor_angle else min(abs(self.arc_span), 360 - abs(self.arc_span))
                lbl = f"${int(ang)}^\\circ$"
            elif self.angle_label == "rad":
                ang = self.arc_span if not self.minor_angle else min(abs(self.arc_span), 360 - abs(self.arc_span))
                rad = math.radians(ang)
                lbl = f"${rad:.2f} \\text{{ rad}}$"
            else:
                lbl = _math_label(str(self.angle_label))
            self._formulas['angle'] = Formula(lbl, font_size=a_fs, color=col)

    @property
    def arc_length(self) -> float:
        """Arc length."""
        return self.radius * math.radians(abs(self.arc_span))

    @property
    def area(self) -> float:
        """Returns circular sector area subtended by the arc."""
        return 0.5 * self.radius**2 * math.radians(abs(self.arc_span))

    @property
    def sector_area(self) -> float:
        """Area of the circular sector wedge."""
        return self.area

    @property
    def chord_length(self) -> float:
        """Length of the straight chord connecting the arc's endpoints."""
        return 2.0 * self.radius * math.sin(math.radians(abs(self.arc_span)) / 2.0)

    def get_arc_center(self) -> Tuple[float, float]:
        """Returns the origin center of the arc."""
        return (float(self.x), float(self.y))

    def get_start_point(self) -> Tuple[float, float]:
        """World Space coordinate of the arc's starting vertex."""
        r = float(self.radius) * float(self.scale)
        ang = math.radians(self.start_angle - self.rotation)
        return (self.x + r * math.cos(ang), self.y - r * math.sin(ang))

    def get_end_point(self) -> Tuple[float, float]:
        """World Space coordinate of the arc's terminating vertex."""
        r = float(self.radius) * float(self.scale)
        sw = -self.arc_span if self.clockwise else self.arc_span
        ang = math.radians(self.start_angle + sw - self.rotation)
        return (self.x + r * math.cos(ang), self.y - r * math.sin(ang))

    def get_midpoint(self) -> Tuple[float, float]:
        """World Space coordinate of the arc's angular midpoint."""
        r = float(self.radius) * float(self.scale)
        sw = -self.arc_span if self.clockwise else self.arc_span
        ang = math.radians(self.start_angle + sw / 2.0 - self.rotation)
        return (self.x + r * math.cos(ang), self.y - r * math.sin(ang))

    def point_at_angle(self, angle: float, in_degrees: bool = True) -> Tuple[float, float]:
        """Returns coordinate along the arc circle at angle."""
        r = float(self.radius) * float(self.scale)
        deg = angle if in_degrees else math.degrees(angle)
        rad = math.radians(deg - self.rotation)
        return (self.x + r * math.cos(rad), self.y - r * math.sin(rad))

    def point_from_proportion(self, alpha: float) -> Tuple[float, float]:
        """Returns coordinate along the arc span at proportion alpha in [0, 1]."""
        r = float(self.radius) * float(self.scale)
        p = _clamp(alpha)
        sw = -self.arc_span if self.clockwise else self.arc_span
        ang = math.radians(self.start_angle + sw * p - self.rotation)
        return (self.x + r * math.cos(ang), self.y - r * math.sin(ang))

    def get_bounding_box(self) -> Tuple[float, float, float, float]:
        """Return bounding box."""
        r = float(self.radius) * float(self.scale)
        sw = -self.arc_span if self.clockwise else self.arc_span
        pts = [self.get_start_point(), self.get_end_point(), self.get_midpoint()]
        pts.extend(_arc_cardinal_pts(self.x, self.y, r, self.start_angle - self.rotation, sw))
        if self.show_radius or self.show_center or self.fill:
            pts.append((self.x, self.y))
        min_x = min(p[0] for p in pts)
        max_x = max(p[0] for p in pts)
        min_y = min(p[1] for p in pts)
        max_y = max(p[1] for p in pts)
        return (min_x, min_y, max_x, max_y)

    def _draw_arc_body_gl(
        self, frame: _Draw2DFrame, r: float, pad: int, eff_start: float, sweep_param: float,
    ) -> bool:
        """Internal helper to draw arc body gl; returns True if rendered via GL."""
        surface, cx, cy = frame.surface, frame.cx, frame.cy
        W = H = int(r * 2 + pad * 2)
        gl2d = get_shared_gl2d_renderer(require=False)
        if gl2d is None:
            return False
        rendered = False
        if frame.has_fill and frame.fill_prog > 0.001:
            gl_fill = gl2d.render_sdf(
                width=max(1, W), height=max(1, H), shape_type=0,
                geom_params=(float(r), 0.0, 0.0, 0.0), fill_color=self.fill_color,
                fill_alpha=(self._fill_alpha() / 255.0) * frame.fill_prog, stroke_width=0.0,
                sweep_angles=(eff_start, sweep_param),
            )
            if gl_fill is not None:
                surface.blit(gl_fill, (cx - W * 0.5, cy - H * 0.5))
                rendered = True
        if frame.stroke_a > 2 and self.stroke_width > 0:
            gl_arc = gl2d.render_sdf(
                width=max(1, W), height=max(1, H), shape_type=3,
                geom_params=(float(r), 0.0, 0.0, 0.0), stroke_color=self.stroke_color,
                stroke_width=float(frame.sw),
                stroke_alpha=(self._stroke_alpha() / 255.0) * (min(1.0, frame.stroke_prog * 10.0) if frame.ep_shape < 0.999 else 1.0),
                background_stroke_color=self.background_stroke_color,
                background_stroke_width=float(self.background_stroke_width * frame.sc),
                background_stroke_alpha=self.background_stroke_opacity * (self.opacity / 255.0),
                sweep_angles=(eff_start, sweep_param),
            )
            if gl_arc is not None:
                surface.blit(gl_arc, (cx - W * 0.5, cy - H * 0.5))
                rendered = True
        return rendered

    def _draw_arc_body(
        self, frame: _Draw2DFrame, r: float, pad: int, span_geom: Tuple, is_sector_mode: bool,
    ) -> None:
        """Internal helper to draw arc body."""
        eff_start, sweep_param, pt0, pt1 = span_geom
        if not is_sector_mode and self.sheen_factor > 0.0 and self.use_gl and not self.dash_stroke:
            if self._draw_arc_body_gl(frame, r, pad, eff_start, sweep_param):
                return

        sk_canvas, cx, cy = frame.canvas, frame.cx, frame.cy
        sc, sw, stroke_prog, fill_prog, ep_shape = frame.sc, frame.sw, frame.stroke_prog, frame.fill_prog, frame.ep_shape
        sk_canvas.save()
        sk_rect = skia.Rect(float(cx - r), float(cy - r), float(cx + r), float(cy + r))

        if is_sector_mode:
            if frame.fill_a > 2:
                fill_path = skia.Path()
                fill_path.moveTo(float(cx), float(cy))
                fill_path.lineTo(float(pt0[0]), float(pt0[1]))
                fill_path.arcTo(sk_rect, float(-eff_start), clamp_arc_sweep(-sweep_param), False)
                fill_path.lineTo(float(cx), float(cy))
                fill_path.close()
                sk_canvas.drawPath(fill_path, self._make_skia_fill_paint(fill_prog, cx - r, cy - r, cx + r, cy + r))

            if frame.stroke_a > 2 and self.stroke_width > 0:
                stroke_path = self._build_closed_sector_path(cx, cy, r, sk_rect, span_geom, stroke_prog)
                bg_paint = self._make_skia_bg_paint(sc, sharp_corners=True)
                if bg_paint is not None:
                    sk_canvas.drawPath(stroke_path, bg_paint)
                sk_canvas.drawPath(stroke_path, self._make_skia_stroke_paint(sw, sc, stroke_prog, ep_shape, sharp_corners=True))
        else:
            bg_paint = self._make_skia_bg_paint(sc)
            if bg_paint is not None:
                sk_canvas.drawArc(sk_rect, float(-eff_start), float(-sweep_param), False, bg_paint)
            if frame.has_fill and frame.fill_a > 2:
                fill_path = skia.Path()
                fill_path.arcTo(sk_rect, float(-eff_start), clamp_arc_sweep(-sweep_param), False)
                fill_path.close()
                sk_canvas.drawPath(fill_path, self._make_skia_fill_paint(fill_prog, cx - r, cy - r, cx + r, cy + r))
            if self.stroke_color and frame.stroke_a > 2 and self.stroke_width > 0:
                sk_canvas.drawArc(sk_rect, float(-eff_start), float(-sweep_param), False, self._make_skia_stroke_paint(sw, sc, stroke_prog, ep_shape))

        sk_canvas.restore()

    def _build_closed_sector_path(
        self, cx: float, cy: float, r: float, sk_rect: skia.Rect, span_geom: Tuple, s: float,
    ) -> skia.Path:
        """Internal helper to build closed sector path."""
        eff_start, sweep_param, pt0, pt1 = span_geom
        L_arc = float(r) * abs(math.radians(self.arc_span))
        L = max(1e-5, 2.0 * float(r) + L_arc)
        f1, f2 = float(r) / L, L_arc / L
        f3 = float(r) / L

        stroke_path = skia.Path()
        stroke_path.moveTo(float(cx), float(cy))
        if s >= 0.999:
            stroke_path.lineTo(float(pt0[0]), float(pt0[1]))
            stroke_path.arcTo(sk_rect, float(-eff_start), clamp_arc_sweep(-sweep_param), False)
            stroke_path.lineTo(float(cx), float(cy))
            stroke_path.close()
        elif s <= f1:
            u = s / f1
            stroke_path.lineTo(float(cx + (pt0[0] - cx) * u), float(cy + (pt0[1] - cy) * u))
        elif s <= f1 + f2:
            stroke_path.lineTo(float(pt0[0]), float(pt0[1]))
            stroke_path.arcTo(sk_rect, float(-eff_start), clamp_arc_sweep(-(sweep_param * (s - f1) / f2)), False)
        else:
            u = (s - (f1 + f2)) / f3
            stroke_path.lineTo(float(pt0[0]), float(pt0[1]))
            stroke_path.arcTo(sk_rect, float(-eff_start), clamp_arc_sweep(-sweep_param), False)
            stroke_path.lineTo(float(pt1[0] + (cx - pt1[0]) * u), float(pt1[1] + (cy - pt1[1]) * u))
        return stroke_path

    def _draw_arc_annotations(
        self, frame: _Draw2DFrame, r: float, sweep: float, span_geom: Tuple, ep_extras: float, is_sector_mode: bool,
    ) -> None:
        """Internal helper to draw arc annotations."""
        if ep_extras <= 0:
            return
        eff_start, sweep_param, pt0, pt1 = span_geom
        surface, sk_canvas, lx, ly = frame.surface, frame.canvas, frame.cx, frame.cy
        sw, sc, stroke_a = frame.sw, frame.sc, frame.stroke_a
        col_s = (*self.stroke_color, stroke_a) if self.stroke_color else (255, 255, 255, stroke_a)
        pt_r = max(3.5 * sc, sw * 1.25)

        if self.show_radius and not is_sector_mode:
            t_rad = min(1.0, ep_extras / 0.40)
            if t_rad > 0:
                rad_paint = skia.Paint(
                    Color=_parse_color(self.stroke_color or (255, 255, 255), (stroke_a / 255.0) * min(1.0, t_rad * 1.5)),
                    Style=skia.Paint.kStroke_Style, StrokeWidth=float(max(2, int(round(sw * 0.85)))),
                    AntiAlias=True, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kMiter_Join, StrokeMiter=14.0,
                )
                path_radii = skia.Path()
                path_radii.moveTo(float(lx + (pt0[0] - lx) * t_rad), float(ly + (pt0[1] - ly) * t_rad))
                path_radii.lineTo(float(lx), float(ly))
                path_radii.lineTo(float(lx + (pt1[0] - lx) * t_rad), float(ly + (pt1[1] - ly) * t_rad))
                sk_canvas.drawPath(path_radii, rad_paint)

        if self.cap_dots or self.point_names:
            t_cap = min(1.0, ep_extras / 0.25)
            if t_cap > 0:
                col_cap = (*col_s[:3], int(stroke_a * t_cap))
                draw_point_marker(surface, pt0, pt_r, col_cap)
                draw_point_marker(surface, pt1, pt_r, col_cap)
            if self.point_names and ep_extras > 0.25:
                t_pl = _clamp((ep_extras - 0.25) / 0.35)
                for pt, key in ((pt0, 'p0'), (pt1, 'p1')):
                    self._place_and_blit_formula(surface, key, pt[0], pt[1], pt[0] - lx, pt[1] - ly, sc, stroke_a, pt_r=pt_r, shape_size=r, alpha_mult=t_pl)

        if self.center_name or self.show_center:
            t_cp = min(1.0, ep_extras / 0.25)
            if t_cp > 0:
                draw_point_marker(surface, (lx, ly), pt_r, (*col_s[:3], int(stroke_a * t_cp)))
            if self.center_name and ep_extras > 0.25:
                rad_mid = math.radians(eff_start + ((-sweep / 2) if self.clockwise else (sweep / 2)))
                self._place_and_blit_formula(surface, 'center', lx, ly, -math.cos(rad_mid), math.sin(rad_mid), sc, stroke_a, pt_r=pt_r, shape_size=r, alpha_mult=_clamp((ep_extras - 0.25) / 0.35))

        if self.show_angle and self.show_radius:
            t_aa = _clamp((ep_extras - 0.40) / 0.30)
            t_lbl = _clamp((ep_extras - 0.70) / 0.28) if ep_extras > 0.70 else 0.0
            draw_radial_angle_indicator(self, frame, r, eff_start, sweep_param, (t_aa, 0.25, 0.30, t_lbl))

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the 2D arc curve and endpoint markers onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        ep = self._eased()
        if ep <= 0:
            return
        has_extras = bool(
            self.show_radius or self.cap_dots or self.point_names or
            self.center_name or self.show_center or self.show_angle or self.angle_label
        )
        ep_shape, ep_extras = self._split_extras_progress(ep, has_extras)

        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        r = max(0.5, float(self.radius * sc))
        sw = max(1, round(self.stroke_width * sc)) | 1
        max_label_dim = max([max(f._bounding_box[2], f._bounding_box[3]) * sc for f in self._formulas.values()] + [100])
        pad = max(int(self.background_stroke_width * sc) + sw, sw) + int(max_label_dim) + 50

        stroke_prog, fill_prog = self._compute_draw_progress(ep_shape)
        has_fill = bool(self.fill and self.fill_color and self._fill_alpha() > 2)
        fill_a = int(self._fill_alpha() * fill_prog)
        stroke_a = int(self._stroke_alpha() * (min(1.0, stroke_prog * 10.0) if ep_shape < 0.999 else 1.0))

        is_sector_mode = bool(self.show_radius and has_fill)
        full_sweep = -self.arc_span if self.clockwise else self.arc_span
        sweep = self.arc_span * stroke_prog
        eff_start = self.start_angle - self.rotation
        sweep_param = full_sweep if is_sector_mode else (-sweep if self.clockwise else sweep)
        a0, a1 = math.radians(eff_start), math.radians(eff_start + sweep_param)
        span_geom = (eff_start, sweep_param, (cx + r * math.cos(a0), cy - r * math.sin(a0)), (cx + r * math.cos(a1), cy - r * math.sin(a1)))

        frame = _Draw2DFrame(
            surface=surface,
            canvas=surface.canvas if hasattr(surface, "canvas") else surface,
            cx=cx, cy=cy, sc=sc, sw=sw,
            stroke_prog=stroke_prog, fill_prog=fill_prog, ep_shape=ep_shape, has_fill=has_fill,
            fill_a=fill_a, stroke_a=stroke_a,
        )
        self._draw_arc_body(frame, r, pad, span_geom, is_sector_mode)
        self._draw_arc_annotations(frame, r, sweep, span_geom, ep_extras, is_sector_mode)


__all__ = ["Arc2D"]
