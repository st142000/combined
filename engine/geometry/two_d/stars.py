"""2D star polygon shape: Star2D."""

import math
import skia
from typing import Any, List, Optional, Tuple

from engine.core import Surface, _parse_color
from engine.typesetting import Formula
from engine.utils.math import clamp as _clamp
from ._geom_helpers import (
    _Draw2DFrame,
    _math_label,
    compute_outward_bisector,
    draw_point_marker,
    draw_polygon_angle_indicators,
    polygon_point_from_proportion,
)
from .base import _Shape2DBase


class Star2D(_Shape2DBase):
    """
    Animated n-pointed star with exact geometric inner-radius calculation,
    circumcircle guides, and outer/inner vertex labels.
    """

    def __init__(
        self,
        points: int = 5,
        outer_radius: float = 100.0,
        inner_radius: Optional[float] = None,
        density: int = 2,
        start_angle: float = 90.0,
        **opts,
    ):
        """Initialize instance state."""
        pts_count = points
        for k in ("n", "num_points", "n_points"):
            if k in opts:
                v = opts.pop(k)
                if v is not None:
                    pts_count = v
        r_out = outer_radius
        if "radius" in opts:
            rv = opts.pop("radius")
            if rv is not None:
                r_out = rv

        self.center_name = opts.pop("center_name", None)
        self.show_outer_circumcircle = bool(opts.pop("show_outer_circumcircle", False))
        self.show_inner_circumcircle = bool(opts.pop("show_inner_circumcircle", False))
        self.vertex_names = opts.pop("vertex_names", None)
        self.show_vertices = bool(opts.pop("show_vertices", False))
        self.show_angles = bool(opts.pop("show_angles", False))
        self.angle_radius = opts.pop("angle_radius", None)
        self.right_angle_size = opts.pop("right_angle_size", None)
        self.right_angle_style = opts.pop("right_angle_style", "square")
        self.show_angle_labels = bool(opts.pop("show_angle_labels", False))
        self.angle_font_size = opts.pop("angle_font_size", None)
        self._angle_deg_cache = {}

        super().__init__(**opts)
        self.points = max(3, int(pts_count))
        self.outer_radius = float(r_out)
        self.density = int(density)
        if inner_radius is not None:
            self.inner_radius = float(inner_radius)
        elif 0 < self.density < self.points / 2.0:
            d, pts = self.density, self.points
            self.inner_radius = float(
                self.outer_radius * math.cos(d * math.pi / pts) / math.cos((d - 1) * math.pi / pts)
            )
        else:
            self.inner_radius = float(self.outer_radius * 0.38196601125)
        self.start_angle = start_angle

        self._formulas = {}
        self._init_labels()

    def _init_labels(self):
        """Internal helper to init labels."""
        col = self.stroke_color if self.stroke_color else (255, 255, 255)
        base_fs = self.font_size or max(28, min(80, int(self.outer_radius * 0.24)))
        if self.center_name:
            self._formulas["center"] = Formula(_math_label(self.center_name), font_size=base_fs, color=col)
        if self.vertex_names and len(self.vertex_names) == self.points * 2:
            for i, name in enumerate(self.vertex_names):
                if name:
                    self._formulas[f"vertex_{i}"] = Formula(_math_label(name), font_size=base_fs, color=col)

    @property
    def radius(self) -> float:
        """Returns star outer tip radius."""
        return self.outer_radius

    @property
    def n(self) -> int:
        """Returns number of star points."""
        return self.points

    @property
    def num_points(self) -> int:
        """Num points."""
        return self.points

    @property
    def ratio(self) -> float:
        """Returns inner-to-outer star radius ratio."""
        return self.inner_radius / self.outer_radius if self.outer_radius > 0 else 0.0

    @property
    def tip_angle(self) -> float:
        """Tip angle."""
        return 180.0 / self.points

    def _star_vertices(self, cx: float, cy: float, R_out: float, R_in: float) -> List[Tuple[float, float]]:
        """Internal helper to star vertices."""
        pts = []
        for i in range(self.points * 2):
            R = R_out if i % 2 == 0 else R_in
            ang = math.radians(self.start_angle + i * 180.0 / self.points)
            pts.append((cx + R * math.cos(ang), cy - R * math.sin(ang)))
        return pts

    @property
    def area(self) -> float:
        """Returns star polygon area using shoelace vertices."""
        v = self._star_vertices(0, 0, self.outer_radius, self.inner_radius)
        n = len(v)
        return abs(sum(v[i][0] * v[(i + 1) % n][1] - v[(i + 1) % n][0] * v[i][1] for i in range(n))) / 2

    @property
    def perimeter(self) -> float:
        """Perimeter."""
        v = self._star_vertices(0, 0, self.outer_radius, self.inner_radius)
        n = len(v)
        return sum(math.hypot(v[(i + 1) % n][0] - v[i][0], v[(i + 1) % n][1] - v[i][1]) for i in range(n))

    def get_outer_vertices(self) -> List[Tuple[float, float]]:
        """Return outer vertices."""
        cx, cy, sc, tot_rot = self.x, self.y, self.scale, self.rotation
        R_out = self.outer_radius * sc
        return [
            (
                cx + R_out * math.cos(math.radians(self.start_angle + (2 * i) * 180.0 / self.points - tot_rot)),
                cy - R_out * math.sin(math.radians(self.start_angle + (2 * i) * 180.0 / self.points - tot_rot)),
            )
            for i in range(self.points)
        ]

    def get_inner_vertices(self) -> List[Tuple[float, float]]:
        """Return inner vertices."""
        cx, cy, sc, tot_rot = self.x, self.y, self.scale, self.rotation
        R_in = self.inner_radius * sc
        return [
            (
                cx + R_in * math.cos(math.radians(self.start_angle + (2 * i + 1) * 180.0 / self.points - tot_rot)),
                cy - R_in * math.sin(math.radians(self.start_angle + (2 * i + 1) * 180.0 / self.points - tot_rot)),
            )
            for i in range(self.points)
        ]

    def get_vertices(self) -> List[Tuple[float, float]]:
        """Return vertices."""
        cx, cy, sc, tot_rot = self.x, self.y, self.scale, self.rotation
        R_out, R_in = self.outer_radius * sc, self.inner_radius * sc
        pts = []
        for i in range(self.points * 2):
            R = R_out if i % 2 == 0 else R_in
            ang = math.radians(self.start_angle + i * 180.0 / self.points - tot_rot)
            pts.append((cx + R * math.cos(ang), cy - R * math.sin(ang)))
        return pts

    def get_bounding_box(self) -> Tuple[float, float, float, float]:
        """Return bounding box."""
        pts = self.get_vertices()
        return (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))

    def point_from_proportion(self, alpha: float) -> Tuple[float, float]:
        """Returns coordinate along star perimeter at proportion alpha in [0, 1]."""
        return polygon_point_from_proportion(self.get_vertices(), alpha)

    def _compute_star_miter_radii(
        self, R_out: float, R_in: float, sw: float
    ) -> Tuple[float, float, float, float]:
        """Internal helper to compute star miter radii."""
        theta_pt = math.pi / self.points
        hyp_out = math.hypot(R_out - R_in * math.cos(theta_pt), R_in * math.sin(theta_pt))
        sin_phi_out = (R_in * math.sin(theta_pt)) / hyp_out if hyp_out > 1e-4 else 1.0
        m_ext = (sw / 2.0) / sin_phi_out if (sw > 0 and sin_phi_out > 1e-4) else 0.0

        hyp_in = math.hypot(R_out * math.cos(theta_pt) - R_in, R_out * math.sin(theta_pt))
        sin_phi_in = (R_out * math.sin(theta_pt)) / hyp_in if hyp_in > 1e-4 else 1.0
        m_in = (sw / 2.0) / sin_phi_in if (sw > 0 and sin_phi_in > 1e-4) else 0.0
        return m_ext, m_in, R_out + m_ext, max(1.0, R_in - m_in)

    def _draw_star_circumcircles(
        self, sk_canvas: Any, lx: float, ly: float,
        R_c_out: float, R_c_in: float, lw_circ: int, stroke_a: int, ep_extras: float
    ) -> None:
        """Internal helper to draw star circumcircles."""
        t_circ = _clamp(ep_extras / 0.6)
        if t_circ <= 0 or not (self.show_outer_circumcircle or self.show_inner_circumcircle):
            return
        circ_paint = skia.Paint(
            Color=_parse_color(self.stroke_color or (255, 255, 255), (stroke_a / 255.0) * min(1.0, t_circ * 1.5)),
            Style=skia.Paint.kStroke_Style, StrokeWidth=float(lw_circ), AntiAlias=True,
        )
        start_ang, sweep_deg = self.start_angle - self.rotation, 360.0 * t_circ
        for enabled, r_c in ((self.show_outer_circumcircle, R_c_out), (self.show_inner_circumcircle, R_c_in)):
            if not enabled:
                continue
            if t_circ >= 0.999:
                sk_canvas.drawCircle(float(lx), float(ly), float(r_c), circ_paint)
            else:
                rect_c = skia.Rect.MakeXYWH(float(lx - r_c), float(ly - r_c), float(2.0 * r_c), float(2.0 * r_c))
                sk_canvas.drawArc(rect_c, float(-start_ang), float(-sweep_deg), False, circ_paint)

    def _draw_star_annotations(
        self, frame: _Draw2DFrame, poly: List[Tuple[float, float]],
        geom_radii: Tuple[float, float, float], ep_extras: float,
    ) -> None:
        """Internal helper to draw star annotations."""
        surface, lx, ly = frame.surface, frame.cx, frame.cy
        sc, sw, stroke_a = frame.sc, frame.sw, frame.stroke_a
        R_out, m_ext, m_in = geom_radii
        pt_r = max(3.5 * sc, sw * 1.25)
        shape_size = R_out * 2
        if self.center_name:
            t_c = _clamp(ep_extras / 0.3)
            if t_c > 0:
                col_c = (*self.stroke_color, int(stroke_a * min(1.0, t_c / 0.5))) if self.stroke_color else (255, 255, 255, int(stroke_a * min(1.0, t_c / 0.5)))
                draw_point_marker(surface, (lx, ly), pt_r, col_c)
                t_lbl = _clamp((t_c - 0.5) / 0.5)
                if t_lbl > 0:
                    self._place_and_blit_formula(surface, "center", lx, ly, -0.7071, -0.7071, sc, stroke_a, pt_r=pt_r, shape_size=shape_size, alpha_mult=t_lbl)

        total_pts = self.points * 2
        if self.vertex_names and len(self.vertex_names) == total_pts:
            for i, (vx, vy) in enumerate(poly):
                t_v = _clamp((ep_extras - (i / float(total_pts)) * 0.5) / 0.25)
                if t_v > 0:
                    dx, dy = compute_outward_bisector(poly, i)
                    eff_pt_r = max(pt_r if self.show_vertices else 0.0, m_ext if i % 2 == 0 else m_in)
                    self._place_and_blit_formula(surface, f"vertex_{i}", vx, vy, dx, dy, sc, stroke_a, pt_r=eff_pt_r, shape_size=shape_size, alpha_mult=t_v)

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the star polygon onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        ep = self._eased()
        if ep <= 0:
            return
        has_extras = bool(self.center_name or self.show_outer_circumcircle or self.show_inner_circumcircle or self.vertex_names or self.show_angles)
        ep_shape, ep_extras = self._split_extras_progress(ep, has_extras)
        cx, cy, sc = self.resolve_screen_transform(surface, camera)

        R_out, R_in = max(1.0, self.outer_radius * sc), max(1.0, self.inner_radius * sc)
        sw = max(1, round(self.stroke_width * sc)) | 1
        max_label_dim = max([max(f._bounding_box[2], f._bounding_box[3]) * sc for f in self._formulas.values()] + [100])
        pad = max(int(self.background_stroke_width * sc) + sw, sw) + int(max_label_dim) + 50
        m_ext, m_in, R_c_out, R_c_in = self._compute_star_miter_radii(R_out, R_in, sw)
        lw_circ = max(2, int(round(sw * 0.75)))
        W = H = int(max(R_c_out + lw_circ, R_out) * 2 + pad * 2)

        rad = math.radians(self.rotation)
        cos_r, sin_r = math.cos(rad), math.sin(rad)
        rot_pts = []
        for i in range(self.points * 2):
            R = R_out if i % 2 == 0 else R_in
            ang = math.radians(self.start_angle + i * 180.0 / self.points)
            vx, vy = R * math.cos(ang), -R * math.sin(ang)
            rot_pts.append((vx * cos_r - vy * sin_r, vx * sin_r + vy * cos_r) if self.rotation != 0 else (vx, vy))
        poly = [(cx + rx, cy + ry) for rx, ry in rot_pts]

        frame = self._make_draw_frame(surface, cx, cy, sc, sw, ep_shape)
        self._draw_polygon_body(frame, (W, H), rot_pts, poly)
        if self.show_vertices:
            self._draw_closed_vertex_markers(surface, poly, sw, sc, frame.stroke_a, ep_shape)
        if has_extras and ep_extras > 0:
            sk_canvas = surface.canvas if hasattr(surface, "canvas") else surface
            if self.show_angles:
                draw_polygon_angle_indicators(self, surface, sk_canvas, poly, (sw, sc, frame.stroke_a, ep_extras, R_out * 2.0))
            self._draw_star_circumcircles(sk_canvas, cx, cy, R_c_out, R_c_in, lw_circ, frame.stroke_a, ep_extras)
            self._draw_star_annotations(frame, poly, (R_out, m_ext, m_in), ep_extras)


__all__ = ["Star2D"]
