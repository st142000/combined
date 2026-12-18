"""2D regular and arbitrary polygons: RegularPolygon2D and Polygon2D."""

import math
from typing import Any, List, Optional, Sequence, Tuple

from engine.core import Surface
from engine.typesetting import Formula
from engine.utils.math import clamp as _clamp
from ._geom_helpers import (
    _math_label,
    compute_edge_label_angle_deg,
    compute_outward_bisector,
    compute_polygon_area,
    draw_polygon_angle_indicators,
    get_outward_edge_normal,
    polygon_point_from_proportion,
)
from .base import _Shape2DBase
from .circles import Circle2D


class RegularPolygon2D(_Shape2DBase):
    """
    Animated regular n-gon.

    Mathematical parameters
    ─────────────────────────
    sides         : Number of sides (n ≥ 3).
    circumradius  : Distance from centre to each vertex (logical px).
    start_angle   : Angle of the first vertex in degrees (0 = rightward).

    Derived properties
    ───────────────────
    inradius, side_length, interior_angle, area, perimeter.
    """

    def __init__(self, sides: int = 6, circumradius: Optional[float] = None, radius: Optional[float] = None, start_angle: float = 90.0, **opts):
        """Initialize instance state."""
        n_sides = opts.pop("n", sides)
        self.show_vertices = bool(opts.pop("show_vertices", False))
        self.show_angles = bool(opts.pop("show_angles", False))
        self.angle_radius = opts.pop("angle_radius", None)
        self.right_angle_size = opts.pop("right_angle_size", None)
        self.right_angle_style = opts.pop("right_angle_style", "square")
        self.show_angle_labels = bool(opts.pop("show_angle_labels", True))
        self.angle_font_size = opts.pop("angle_font_size", None)
        self.vertex_names = opts.pop("vertex_names", None)
        self.side_names = opts.pop("side_names", None)
        self._angle_deg_cache = {}
        super().__init__(**opts)
        r = circumradius if circumradius is not None else (radius if radius is not None else 100.0)
        self.sides = max(3, int(n_sides))
        self.circumradius = float(r)
        self.start_angle = start_angle
        self._formulas = {}
        self._init_labels()
        
    def _init_labels(self):
        """Internal helper to init labels."""
        col = self.stroke_color if self.stroke_color else (255, 255, 255)
        base_fs = self.font_size or max(28, min(80, int(self.circumradius * 0.24)))
        v_fs = self.vertex_font_size or base_fs
        s_fs = self.side_font_size or max(24, min(76, int(base_fs * 0.90)))
        if self.vertex_names and len(self.vertex_names) == self.sides:
            for i, name in enumerate(self.vertex_names):
                if name: self._formulas[f'vertex_{i}'] = Formula(_math_label(name), font_size=v_fs, color=col)
        if self.side_names and len(self.side_names) == self.sides:
            for i, name in enumerate(self.side_names):
                if name: self._formulas[f'side_{i}'] = Formula(_math_label(name), font_size=s_fs, color=col)

    @property
    def radius(self) -> float:
        """Returns regular polygon circumradius."""
        return self.circumradius

    @property
    def n(self) -> int:
        """Returns number of polygon sides."""
        return self.sides

    @property
    def inradius(self) -> float:
        """Inradius."""
        return self.circumradius * math.cos(math.pi / self.sides)

    @property
    def side_length(self) -> float:
        """Side length."""
        return 2 * self.circumradius * math.sin(math.pi / self.sides)

    @property
    def interior_angle(self) -> float:
        """Interior angle."""
        return (self.sides - 2) * 180.0 / self.sides

    @property
    def central_angle(self) -> float:
        """Central angle."""
        return 360.0 / self.sides

    @property
    def central_angle_rad(self) -> float:
        """Central angle rad."""
        return 2.0 * math.pi / self.sides

    @property
    def exterior_angle(self) -> float:
        """Exterior angle."""
        return 360.0 / self.sides

    @property
    def area(self) -> float:
        """Returns regular polygon interior area."""
        return 0.5 * self.sides * self.circumradius ** 2 * math.sin(2 * math.pi / self.sides)

    @property
    def perimeter(self) -> float:
        """Perimeter."""
        return self.sides * self.side_length

    def get_vertices(self) -> List[Tuple[float, float]]:
        """Return vertices."""
        cx, cy = self.x, self.y
        sc = self.scale
        R = self.circumradius * sc
        pts = []
        tot_rot = self.rotation
        for i in range(self.sides):
            ang = math.radians(self.start_angle + i * 360.0 / self.sides - tot_rot)
            pts.append((cx + R * math.cos(ang), cy - R * math.sin(ang)))
        return pts

    def get_inscribed_circle(self, **kwargs) -> Any:
        """Return inscribed circle."""
        params = {
            "x": self.x,
            "y": self.y,
            "radius": self.inradius * self.scale,
            "stroke_color": self.stroke_color,
            "stroke_width": self.stroke_width,
            "fill": False,
        }
        params.update(kwargs)
        return Circle2D(**params)

    def get_circumscribed_circle(self, **kwargs) -> Any:
        """Return circumscribed circle."""
        params = {
            "x": self.x,
            "y": self.y,
            "radius": self.circumradius * self.scale,
            "stroke_color": self.stroke_color,
            "stroke_width": self.stroke_width,
            "fill": False,
        }
        params.update(kwargs)
        return Circle2D(**params)

    def get_bounding_box(self) -> Tuple[float, float, float, float]:
        """Return bounding box."""
        pts = self.get_vertices()
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return (min(xs), min(ys), max(xs), max(ys))

    def point_from_proportion(self, alpha: float) -> Tuple[float, float]:
        """Returns coordinate along polygon perimeter at proportion alpha in [0, 1]."""
        return polygon_point_from_proportion(self.get_vertices(), alpha)

    def _draw_reg_poly_annotations(
        self,
        surface: Surface,
        poly: List[Tuple[float, float]],
        R: float,
        sc: float,
        sw: float,
        stroke_a: int,
        ep_extras: float,
    ) -> None:
        """Draws vertex and side formula labels for RegularPolygon2D."""
        pt_r = max(3.5 * sc, sw * 1.25)
        shape_size = R * 2
        if self.vertex_names and len(self.vertex_names) == self.sides:
            eff_pt_r = pt_r if self.show_vertices else max(sw * 0.75, sw / 2.0)
            for i, (vx, vy) in enumerate(poly):
                t_v = _clamp((ep_extras - (i / float(self.sides)) * 0.5) / 0.25)
                if t_v > 0:
                    dx, dy = compute_outward_bisector(poly, i)
                    self._place_and_blit_formula(
                        surface, f"vertex_{i}", vx, vy, dx, dy, sc, stroke_a,
                        pt_r=eff_pt_r, shape_size=shape_size, alpha_mult=t_v,
                    )

        if self.side_names and len(self.side_names) == self.sides:
            area = compute_polygon_area(poly)
            rot_sides = bool(getattr(self, "rotate_side_labels", True))
            for i in range(self.sides):
                t_s = _clamp((ep_extras - (0.2 + (i / float(self.sides)) * 0.5)) / 0.25)
                if t_s > 0:
                    p1, p2 = poly[i], poly[(i + 1) % self.sides]
                    mx, my = (p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0
                    dx, dy = get_outward_edge_normal(p1, p2, area)
                    edge_rot = compute_edge_label_angle_deg(p1, p2) if rot_sides else 0.0
                    self._place_and_blit_formula(
                        surface, f"side_{i}", mx, my, dx, dy, sc, stroke_a,
                        pt_r=sw / 2.0, shape_size=shape_size, alpha_mult=t_s,
                        rotation=edge_rot,
                    )

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the 2D polygon and vertex annotations onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        ep = self._eased()
        if ep <= 0:
            return
        ep_shape, ep_extras = self._split_extras_progress(ep, bool(self.vertex_names or self.side_names or self.show_angles))
        cx, cy, sc = self.resolve_screen_transform(surface, camera)

        R = max(1.0, self.circumradius * sc)
        sw = max(1, round(self.stroke_width * sc)) | 1
        max_label_dim = max([max(f._bounding_box[2], f._bounding_box[3]) * sc for f in self._formulas.values()] + [100])
        pad = max(int(self.background_stroke_width * sc) + sw, sw) + int(max_label_dim) + 50
        W = H = int(R * 2 + pad * 2)

        rad = math.radians(self.rotation)
        cos_r, sin_r = math.cos(rad), math.sin(rad)
        rot_pts = []
        for i in range(self.sides):
            ang = math.radians(self.start_angle + i * 360.0 / self.sides)
            vx, vy = R * math.cos(ang), -R * math.sin(ang)
            rot_pts.append((vx * cos_r - vy * sin_r, vx * sin_r + vy * cos_r))
        poly = [(cx + rx, cy + ry) for rx, ry in rot_pts]

        frame = self._make_draw_frame(surface, cx, cy, sc, sw, ep_shape)
        self._draw_polygon_body(frame, (W, H), rot_pts, poly)
        if self.show_vertices:
            self._draw_closed_vertex_markers(surface, poly, sw, sc, frame.stroke_a, ep_shape)
        if (self.vertex_names or self.side_names or self.show_angles) and ep_extras > 0:
            if self.show_angles:
                draw_polygon_angle_indicators(self, surface, frame.canvas, poly, (sw, sc, frame.stroke_a, ep_extras, R * 2.0))
            if self.vertex_names or self.side_names:
                self._draw_reg_poly_annotations(surface, poly, R, sc, sw, frame.stroke_a, ep_extras)


# ─────────────────────────────────────────────────────────────────────────────
# Polygon2D
# ─────────────────────────────────────────────────────────────────────────────


class Polygon2D(_Shape2DBase):
    """
    Animated polygon specified by arbitrary vertices.
    Can be initialized with:
      Polygon2D((x0, y0), (x1, y1), (x2, y2), ...)
      or Polygon2D(vertices=[(x0, y0), (x1, y1), ...])

    Derived mathematical properties:
      vertices, area, perimeter, side_lengths, centroid, get_vertices(),
      get_bounding_box(), point_from_proportion()
    """

    @staticmethod
    def _polygon_centroid(pts: Sequence[Tuple[float, float]]) -> Tuple[float, float]:
        """Internal helper to polygon centroid."""
        n = len(pts)
        if n < 3:
            return (sum(p[0] for p in pts) / max(1, n), sum(p[1] for p in pts) / max(1, n))
        s_area = cx_sum = cy_sum = 0.0
        for i in range(n):
            x0, y0 = pts[i]
            x1, y1 = pts[(i + 1) % n]
            cross = x0 * y1 - x1 * y0
            s_area += cross
            cx_sum += (x0 + x1) * cross
            cy_sum += (y0 + y1) * cross
        s_area *= 0.5
        if abs(s_area) > 1e-6:
            return (cx_sum / (6.0 * s_area), cy_sum / (6.0 * s_area))
        return (sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n)

    def __init__(
        self,
        *vertices_args,
        vertices: Optional[Sequence[Tuple[float, float]]] = None,
        **kwargs,
    ):
        """Initialize instance state."""
        fill = kwargs.pop("fill", False)
        self.show_vertices = kwargs.pop("show_vertices", False)
        self.show_angles = bool(kwargs.pop("show_angles", False))
        self.angle_radius = kwargs.pop("angle_radius", None)
        self.right_angle_size = kwargs.pop("right_angle_size", None)
        self.right_angle_style = kwargs.pop("right_angle_style", "square")
        self.show_angle_labels = bool(kwargs.pop("show_angle_labels", True))
        self.angle_font_size = kwargs.pop("angle_font_size", None)
        self.vertex_names = kwargs.pop("vertex_names", None)
        self._angle_deg_cache = {}
        self.vertex_font_size = kwargs.pop("vertex_font_size", None)
        self.side_names = kwargs.pop("side_names", None)
        self.side_font_size = kwargs.pop("side_font_size", None)
        super().__init__(fill=fill, **kwargs)
        if len(vertices_args) == 1 and isinstance(vertices_args[0], (list, tuple)):
            raw_pts = list(vertices_args[0])
        elif vertices_args:
            raw_pts = list(vertices_args)
        elif vertices is not None:
            raw_pts = list(vertices)
        else:
            raw_pts = [(0.0, -50.0), (50.0, 50.0), (-50.0, 50.0)]
        self._raw_vertices = [(float(p[0]), float(p[1])) for p in raw_pts]
        c_x, c_y = self._polygon_centroid(self._raw_vertices)
        if "x" not in kwargs and "pos" not in kwargs:
            self.x = c_x
        if "y" not in kwargs and "pos" not in kwargs:
            self.y = c_y
        self._rel_vertices = [(p[0] - c_x, p[1] - c_y) for p in self._raw_vertices]
        self._formulas = {}
        self._init_labels()

    def _init_labels(self):
        """Internal helper to init labels."""
        col = self.stroke_color if self.stroke_color else (255, 255, 255)
        n = len(self._rel_vertices)
        if self._rel_vertices:
            xs = [p[0] for p in self._rel_vertices]
            ys = [p[1] for p in self._rel_vertices]
            min_dim = min(max(xs) - min(xs), max(ys) - min(ys)) if xs and ys else 200.0
        else:
            min_dim = 200.0
        base_fs = self.font_size or max(28, min(80, int(min_dim * 0.12)))
        v_fs = self.vertex_font_size or base_fs
        s_fs = self.side_font_size or max(24, min(76, int(base_fs * 0.90)))
        if self.vertex_names and len(self.vertex_names) == n:
            for i, name in enumerate(self.vertex_names):
                if name:
                    self._formulas[f'vertex_{i}'] = Formula(_math_label(name), font_size=v_fs, color=col)
        if self.side_names and len(self.side_names) == n:
            for i, name in enumerate(self.side_names):
                if name:
                    self._formulas[f'side_{i}'] = Formula(_math_label(name), font_size=s_fs, color=col)

    @property
    def vertices(self) -> List[Tuple[float, float]]:
        """Vertices."""
        return self.get_vertices()

    @property
    def area(self) -> float:
        """Returns polygon area using shoelace vertices."""
        n = len(self._rel_vertices)
        if n < 3:
            return 0.0
        sc = self.scale
        s = 0.0
        for i in range(n):
            x0, y0 = self._rel_vertices[i]
            x1, y1 = self._rel_vertices[(i + 1) % n]
            s += x0 * y1 - x1 * y0
        return abs(s) * 0.5 * (sc ** 2)

    @property
    def side_lengths(self) -> List[float]:
        """Side lengths."""
        n = len(self._rel_vertices)
        sc = self.scale
        lens = []
        for i in range(n):
            p0 = self._rel_vertices[i]
            p1 = self._rel_vertices[(i + 1) % n]
            lens.append(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) * sc)
        return lens

    @property
    def perimeter(self) -> float:
        """Perimeter."""
        return sum(self.side_lengths)

    @property
    def centroid(self) -> Tuple[float, float]:
        """Centroid."""
        pts = self.get_vertices()
        return (self.x, self.y) if len(pts) < 3 else self._polygon_centroid(pts)

    def get_vertices(self) -> List[Tuple[float, float]]:
        """Return vertices."""
        cx, cy = self.x, self.y
        sc = self.scale
        rad = math.radians(self.rotation)
        cos_r, sin_r = math.cos(rad), math.sin(rad)
        pts = []
        for rx, ry in self._rel_vertices:
            sx = rx * sc
            sy = ry * sc
            px = sx * cos_r - sy * sin_r
            py = sx * sin_r + sy * cos_r
            pts.append((cx + px, cy + py))
        return pts

    def get_bounding_box(self) -> Tuple[float, float, float, float]:
        """Return bounding box."""
        pts = self.get_vertices()
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return (min(xs), min(ys), max(xs), max(ys))

    def point_from_proportion(self, alpha: float) -> Tuple[float, float]:
        """Returns coordinate along polygon perimeter at proportion alpha in [0, 1]."""
        return polygon_point_from_proportion(self.get_vertices(), alpha)

    def _draw_custom_polygon_annotations(
        self,
        surface: Surface,
        poly: List[Tuple[float, float]],
        max_dist: float,
        sc: float,
        sw: int,
        stroke_a: int,
        ep_extras: float,
    ) -> None:
        """Draws vertex and side formula labels around an arbitrary Polygon2D."""
        pt_r = max(3.5 * sc, sw * 1.25)
        n_v = len(poly)
        shape_size = max_dist * 2
        if self.vertex_names and len(self.vertex_names) == n_v:
            eff_pt_r = pt_r if self.show_vertices else sw / 2.0
            for i, (vx, vy) in enumerate(poly):
                t_v = _clamp((ep_extras - (i / float(n_v)) * 0.5) / 0.25)
                if t_v > 0:
                    dx, dy = compute_outward_bisector(poly, i)
                    self._place_and_blit_formula(
                        surface, f"vertex_{i}", vx, vy, dx, dy, sc, stroke_a,
                        pt_r=eff_pt_r, shape_size=shape_size, alpha_mult=t_v,
                    )

        if self.side_names and len(self.side_names) == n_v:
            area = compute_polygon_area(poly)
            rot_sides = bool(getattr(self, "rotate_side_labels", True))
            for i in range(n_v):
                t_s = _clamp((ep_extras - (0.2 + (i / float(n_v)) * 0.5)) / 0.25)
                if t_s > 0:
                    p1, p2 = poly[i], poly[(i + 1) % n_v]
                    mx, my = (p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0
                    dx, dy = get_outward_edge_normal(p1, p2, area)
                    edge_rot = compute_edge_label_angle_deg(p1, p2) if rot_sides else 0.0
                    self._place_and_blit_formula(
                        surface, f"side_{i}", mx, my, dx, dy, sc, stroke_a,
                        pt_r=sw / 2.0, shape_size=shape_size, alpha_mult=t_s,
                        rotation=edge_rot,
                    )

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the 2D polygon and vertex annotations onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        ep = self._eased()
        if ep <= 0:
            return
        has_extras = bool(self.show_vertices or self.vertex_names or self.side_names or self.show_angles)
        ep_shape, ep_extras = self._split_extras_progress(ep, has_extras)

        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        if not self.get_vertices():
            return

        rad = math.radians(self.rotation)
        cos_r, sin_r = math.cos(rad), math.sin(rad)
        rot_pts = [((rx * sc) * cos_r - (ry * sc) * sin_r, (rx * sc) * sin_r + (ry * sc) * cos_r) for rx, ry in self._rel_vertices]

        sw = max(1, round(self.stroke_width * sc))
        max_dist = max(math.hypot(rx, ry) for rx, ry in rot_pts) if rot_pts else 100.0
        max_label_dim = max([max(f._bounding_box[2], f._bounding_box[3]) * sc for f in self._formulas.values()] + [100])
        pad = max(int(self.background_stroke_width * sc) + sw, sw) + int(max_label_dim) + 50
        W = H = int(max_dist * 2 + pad * 2)
        poly = [(cx + rx, cy + ry) for rx, ry in rot_pts]

        frame = self._make_draw_frame(surface, cx, cy, sc, sw, ep_shape)
        self._draw_polygon_body(frame, (W, H), rot_pts, poly)
        if self.show_vertices:
            self._draw_closed_vertex_markers(surface, poly, sw, sc, frame.stroke_a, ep_shape)
        if (self.vertex_names or self.side_names or self.show_angles) and ep_extras > 0:
            if self.show_angles:
                draw_polygon_angle_indicators(self, surface, frame.canvas, poly, (sw, sc, frame.stroke_a, ep_extras, max_dist * 2.0))
            if self.vertex_names or self.side_names:
                self._draw_custom_polygon_annotations(surface, poly, max_dist, sc, sw, frame.stroke_a, ep_extras)


__all__ = ["RegularPolygon2D", "Polygon2D"]
