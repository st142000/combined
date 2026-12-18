"""2D right-angled triangle shape: RightTriangle2D."""

import math
import skia
from typing import Any, List, Sequence, Tuple

from engine.core import Surface, _parse_color
from engine.typesetting import Formula
from engine.utils.math import clamp as _clamp
from ._geom_helpers import (
    _math_label,
    draw_right_angle_square_at_vertex,
    polygon_point_from_proportion,
    resolve_interior_angle_radius,
    resolve_right_angle_size,
)
from .base import _Shape2DBase
from .triangles import _draw_triangle_labels, _interior_arc_span


class RightTriangle2D(_Shape2DBase):
    """
    Animated right-angled triangle tailored for trigonometry.

    Mathematical parameters
    ─────────────────────────
    base         : Length of the adjacent side (bottom).
    height       : Length of the opposite side (right).
    orientation  : Rotation offset in degrees (0 = right angle at bottom-left).

    Pedagogical features
    ────────────────────
    show_right_angle : Draw the classic square symbol at the 90 deg vertex.
    show_theta       : Draw an arc for the primary angle (between base and hypotenuse).
    theta_label      : LaTeX string for the primary angle.
    """

    def __init__(self, base: float = 160.0, height: float = 120.0, orientation: float = 0.0, **opts):
        """Initialize instance state."""
        self.show_right_angle = bool(opts.pop("show_right_angle", False))
        self.right_angle_size = opts.pop("right_angle_size", None)
        self.right_angle_style = opts.pop("right_angle_style", "square")
        self.show_theta = bool(opts.pop("show_theta", False))
        self.theta_radius = opts.pop("theta_radius", None)
        self.theta_label = opts.pop("theta_label", None)
        self.theta_font_size = opts.pop("theta_font_size", None)
        self.theta_offset = opts.pop("theta_offset", None)
        t_lbl_off = opts.pop("theta_label_offset", None)
        self.theta_label_offset = t_lbl_off if t_lbl_off is not None else self.theta_offset
        self.show_vertices = bool(opts.pop("show_vertices", False))
        self.vertex_names = opts.pop("vertex_names", None)
        self.vertex_font_size = opts.pop("vertex_font_size", None)
        self.vertex_label_offset = opts.pop("vertex_label_offset", None)
        self.side_names = opts.pop("side_names", None)
        self.side_font_size = opts.pop("side_font_size", None)
        self.side_label_offset = opts.pop("side_label_offset", None)

        super().__init__(**opts)
        self.base, self.height, self.orientation = base, height, orientation
        self._formulas = {}
        self._init_labels()

    def _init_labels(self):
        """Internal helper to init labels."""
        col = self.stroke_color if self.stroke_color else (255, 255, 255)
        min_dim = min(self.base, self.height)
        base_fs = self.font_size or max(28, min(80, int(min_dim * 0.12)))
        t_fs = (
            self.theta_font_size
            if self.theta_font_size is not None
            else max(24, min(70, int((self.theta_radius or min_dim * 0.3) * 0.28)))
        )
        v_fs = self.vertex_font_size if self.vertex_font_size is not None else base_fs
        s_fs = self.side_font_size if self.side_font_size is not None else base_fs

        if self.theta_label:
            self._formulas['theta'] = Formula(_math_label(str(self.theta_label)), font_size=t_fs, color=col)
        if self.vertex_names and len(self.vertex_names) == 3:
            for i, name in enumerate(self.vertex_names):
                if name:
                    self._formulas[f'vertex_{i}'] = Formula(_math_label(name), font_size=v_fs, color=col)
        if self.side_names and len(self.side_names) == 3:
            for i, name in enumerate(self.side_names):
                if name:
                    self._formulas[f'side_{i}'] = Formula(_math_label(name), font_size=s_fs, color=col)

    @property
    def a(self) -> float:
        """Returns horizontal leg length ``a`` (base)."""
        return self.base

    @property
    def b(self) -> float:
        """Returns vertical leg length ``b`` (height)."""
        return self.height

    @property
    def c(self) -> float:
        """Returns hypotenuse length ``c``."""
        return self.hypotenuse

    @property
    def hypotenuse(self) -> float:
        """Hypotenuse."""
        return math.hypot(self.base, self.height)

    @property
    def area(self) -> float:
        """Returns right triangle area ``0.5 * base * height``."""
        return 0.5 * self.base * self.height

    @property
    def perimeter(self) -> float:
        """Perimeter."""
        return self.base + self.height + self.hypotenuse

    @property
    def semiperimeter(self) -> float:
        """Semiperimeter."""
        return self.perimeter / 2.0

    @property
    def theta(self) -> float:
        """Returns base acute angle ``theta`` in radians."""
        return math.atan2(self.height, self.base)

    @property
    def theta_deg(self) -> float:
        """Theta deg."""
        return math.degrees(self.theta)

    @property
    def phi(self) -> float:
        """Returns complementary acute angle ``phi`` in radians."""
        return (math.pi / 2.0) - self.theta

    @property
    def phi_deg(self) -> float:
        """Returns complementary acute angle ``phi`` in degrees."""
        return math.degrees(self.phi)

    @property
    def inradius(self) -> float:
        """Inradius."""
        return (self.base + self.height - self.hypotenuse) / 2.0

    @property
    def circumradius(self) -> float:
        """Circumradius."""
        return self.hypotenuse / 2.0

    def get_vertices(self) -> List[Tuple[float, float]]:
        """Return vertices."""
        cx, cy = self.x, self.y
        sc = self.scale
        b, h = self.base * sc, self.height * sc
        canonical = [(-b / 2.0, -h / 2.0), (-b / 2.0, h / 2.0), (b / 2.0, h / 2.0)]
        rad = math.radians(self.orientation + self.rotation)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        return [(cx + (x * cos_a - y * sin_a), cy + (x * sin_a + y * cos_a)) for x, y in canonical]

    @property
    def incenter(self) -> Tuple[float, float]:
        """Incenter."""
        pts = self.get_vertices()
        a, b, c = self.base * self.scale, self.height * self.scale, self.hypotenuse * self.scale
        perim = a + b + c
        if perim <= 0:
            return (self.x, self.y)
        return (
            (a * pts[0][0] + c * pts[1][0] + b * pts[2][0]) / perim,
            (a * pts[0][1] + c * pts[1][1] + b * pts[2][1]) / perim,
        )

    @property
    def circumcenter(self) -> Tuple[float, float]:
        """Circumcenter."""
        pts = self.get_vertices()
        return ((pts[0][0] + pts[2][0]) / 2.0, (pts[0][1] + pts[2][1]) / 2.0)

    def get_bounding_box(self) -> Tuple[float, float, float, float]:
        """Return bounding box."""
        pts = self.get_vertices()
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return (min(xs), min(ys), max(xs), max(ys))

    def point_from_proportion(self, alpha: float) -> Tuple[float, float]:
        """Returns coordinate along triangle perimeter at proportion alpha in [0, 1]."""
        return polygon_point_from_proportion(self.get_vertices(), alpha)

    @property
    def vertices(self) -> List[Tuple[float, float]]:
        """Returns the 3 vertices in World Space (position, scale, orientation + rotation applied)."""
        return self.get_vertices()

    def _resolve_right_angle_size(self, min_leg_px: float, sc: float) -> float:
        """Returns screen-pixel right-angle marker size proportional to the triangle's shorter leg."""
        return resolve_right_angle_size(min_leg_px, sc, self.right_angle_size)

    def _draw_right_angle_marker(
        self, sk_canvas: Any, poly: Sequence[Tuple[float, float]],
        sw: float, sc: float, stroke_a: int, ep_extras: float,
    ) -> None:
        """Draws the 90-degree square or arc marker at right-angle vertex poly[1]."""
        t_ra = _clamp((ep_extras - 0.4) / 0.28)
        if t_ra <= 0:
            return
        p0, p1, p2 = poly[0], poly[1], poly[2]
        mag0 = math.hypot(p0[0] - p1[0], p0[1] - p1[1])
        mag2 = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        size = self._resolve_right_angle_size(min(mag0, mag2), sc)
        col = self.stroke_color or (255, 255, 255)
        alpha_u8 = int(_clamp(stroke_a * min(1.0, t_ra * 2.0), 0, 255))
        draw_right_angle_square_at_vertex(
            sk_canvas, p1, p0, p2, size, sw,
            (col[0], col[1], col[2], alpha_u8),
            t_draw=t_ra, style=self.right_angle_style,
        )

    def _draw_theta_marker(
        self, surface: Surface, sk_canvas: Any, poly: Sequence[Tuple[float, float]],
        sw: float, sc: float, stroke_a: int, ep_extras: float,
    ) -> None:
        """Draws the theta interior angle arc and formula label at vertex poly[2]."""
        t_th = _clamp((ep_extras - 0.65) / 0.3)
        if t_th <= 0:
            return
        p1, p2, p0 = poly[1], poly[2], poly[0]
        start_ang, end_ang, len_base, len_hyp = _interior_arc_span(p2, p1, p0)
        len_height = math.hypot(p0[0] - p1[0], p0[1] - p1[1])
        min_leg = min(len_base, len_height)

        ra_size = self._resolve_right_angle_size(min_leg, sc) if self.show_right_angle else 0.0
        avail_base = max(1.0, len_base - ra_size)
        arc_r = resolve_interior_angle_radius(
            min(len_base, len_hyp), end_ang - start_ang, sc,
            override=self.theta_radius, max_opp_dist=avail_base * 0.90,
        )

        t_arc_draw = min(1.0, t_th / 0.65)
        sweep_deg = float((end_ang - start_ang) * t_arc_draw)
        if t_arc_draw > 0 and sweep_deg > 0.001 and arc_r > 1.0:
            rect_arc = skia.Rect.MakeXYWH(float(p2[0] - arc_r), float(p2[1] - arc_r), float(2.0 * arc_r), float(2.0 * arc_r))
            arc_paint = skia.Paint(
                Color=_parse_color(self.stroke_color or (255, 255, 255), (stroke_a / 255.0) * min(1.0, t_arc_draw * 1.5)),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(1.2, float(sw) * 0.68),
                AntiAlias=True,
                StrokeCap=skia.Paint.kRound_Cap,
            )
            sk_canvas.drawArc(rect_arc, float(-start_ang), float(-sweep_deg), False, arc_paint)

        t_thl = _clamp((t_th - 0.65) / 0.35)
        if t_thl <= 0 or "theta" not in self._formulas:
            return
        f_th = self._formulas["theta"]
        f_th.scale = sc
        fw, fh = f_th.get_width(), f_th.get_height()
        th_gap = max(9.0 * sc, max(fh, 16.0 * sc) * 0.38)
        sin_ht = math.sin(math.radians(abs(end_ang - start_ang) / 2.0))
        sin_ht = sin_ht if sin_ht > 1e-4 else 0.3
        theta_dist = max(arc_r + max(fw, fh) / 2.0 + th_gap, ((max(fw, fh) / 2.0) + th_gap * 0.4) / sin_ht)
        mid_ang = math.radians((start_ang + end_ang) / 2.0)
        lx_lbl = p2[0] + math.cos(mid_ang) * theta_dist
        ly_lbl = p2[1] - math.sin(mid_ang) * theta_dist
        if self.theta_label_offset is not None:
            lx_lbl += self.theta_label_offset[0] * sc
            ly_lbl += self.theta_label_offset[1] * sc
        self._blit_formula(surface, "theta", lx_lbl, ly_lbl, sc, stroke_a, alpha_mult=t_thl)

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the right triangle, right-angle marker, and edge labels onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        ep = self._eased()
        if ep <= 0:
            return
        has_extras = bool(self.vertex_names or self.side_names or self.show_right_angle or self.show_theta or self.show_vertices)
        ep_shape, ep_extras = self._split_extras_progress(ep, has_extras)
        cx, cy, sc = self.resolve_screen_transform(surface, camera)

        b, h = max(1.0, float(self.base * sc)), max(1.0, float(self.height * sc))
        sw = max(0.5, float(self.stroke_width * sc))
        rad = math.radians(self.orientation + self.rotation)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        rot_pts = [(x * cos_a - y * sin_a, x * sin_a + y * cos_a) for x, y in ((-b / 2.0, -h / 2.0), (-b / 2.0, h / 2.0), (b / 2.0, h / 2.0))]

        max_label_dim = max([max(f._bounding_box[2], f._bounding_box[3]) * sc for f in self._formulas.values()] + [100])
        pad = max(int(self.background_stroke_width * sc) + sw, sw) + int(max_label_dim) + 60
        W = H = int(math.hypot(b / 2.0, h / 2.0) * 2 + pad * 2)
        poly = [(cx + rx, cy + ry) for rx, ry in rot_pts]

        frame = self._make_draw_frame(surface, cx, cy, sc, sw, ep_shape)
        stroke_a = frame.stroke_a
        self._draw_polygon_body(frame, (W, H), rot_pts, poly)
        if self.show_vertices:
            self._draw_closed_vertex_markers(surface, poly, sw, sc, stroke_a, ep_shape)

        if ep_extras > 0:
            sk_canvas = surface.canvas if hasattr(surface, "canvas") else surface
            _draw_triangle_labels(
                self, surface, poly, (sc, sw, stroke_a, ep_extras, max(b, h), 0.18),
                offsets=(self.vertex_label_offset, self.side_label_offset),
            )
            if self.show_right_angle:
                self._draw_right_angle_marker(sk_canvas, poly, sw, sc, stroke_a, ep_extras)
            if self.show_theta:
                self._draw_theta_marker(surface, sk_canvas, poly, sw, sc, stroke_a, ep_extras)


__all__ = ["RightTriangle2D"]
