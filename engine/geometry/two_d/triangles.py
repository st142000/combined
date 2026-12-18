"""2D triangular shape: Triangle2D."""

import math
import skia
from typing import Any, List, Optional, Sequence, Tuple

from engine.core import Surface, _parse_color
from engine.typesetting import Formula
from engine.utils.math import clamp as _clamp
from ._geom_helpers import (
    _math_label,
    compute_edge_label_angle_deg,
    compute_outward_bisector,
    compute_polygon_area,
    draw_point_marker,
    draw_polygon_angle_indicators,
    get_outward_edge_normal,
    polygon_point_from_proportion,
)
from .base import _Shape2DBase


def _tri_angle_deg(opp: float, a1: float, a2: float) -> float:
    """Computes interior triangle angle opposite side `opp` via the law of cosines."""
    cos_v = _clamp((a1 ** 2 + a2 ** 2 - opp ** 2) / (2.0 * a1 * a2), -1.0, 1.0)
    return math.degrees(math.acos(cos_v))


def _interior_arc_span(
    p_vertex: Tuple[float, float],
    p_arm1: Tuple[float, float],
    p_arm2: Tuple[float, float],
) -> Tuple[float, float, float, float]:
    """Returns (start_ang_deg, end_ang_deg, len1, len2) spanning the convex interior angle at p_vertex."""
    dx1, dy1 = p_arm1[0] - p_vertex[0], p_arm1[1] - p_vertex[1]
    dx2, dy2 = p_arm2[0] - p_vertex[0], p_arm2[1] - p_vertex[1]
    ang1 = math.degrees(math.atan2(-dy1, dx1)) % 360
    ang2 = math.degrees(math.atan2(-dy2, dx2)) % 360
    if (ang2 - ang1) % 360 > 180:
        start_ang = ang2
        end_ang = ang1 + 360 if ang1 < ang2 else ang1
    else:
        start_ang = ang1
        end_ang = ang2 + 360 if ang2 < ang1 else ang2
    return start_ang, end_ang, math.hypot(dx1, dy1), math.hypot(dx2, dy2)


def _draw_triangle_labels(
    shape: _Shape2DBase,
    surface: Surface,
    poly: Sequence[Tuple[float, float]],
    style: Tuple[float, float, int, float, float, float],
    offsets: Optional[Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]]] = None,
) -> None:
    """Draws vertex and side formula labels around a triangle."""
    sc, sw, stroke_a, ep_extras, shape_size, label_dur = style
    vertex_offset, side_offset = offsets if offsets is not None else (None, None)
    pt_r = max(3.5 * sc, sw * 1.25)
    v_off = vertex_offset if (isinstance(vertex_offset, (tuple, list)) and len(vertex_offset) == 2) else None
    s_off = side_offset if (isinstance(side_offset, (tuple, list)) and len(side_offset) == 2) else None

    if shape.vertex_names and len(shape.vertex_names) == 3:
        eff_pt_r = pt_r if shape.show_vertices else max(sw * 1.0, sw / 2.0)
        for i, (vx, vy) in enumerate(poly):
            t_v = _clamp((ep_extras - i * 0.1) / label_dur)
            if t_v > 0:
                dx, dy = compute_outward_bisector(poly, i)
                shape._place_and_blit_formula(
                    surface, f"vertex_{i}", vx, vy, dx, dy, sc, stroke_a,
                    pt_r=eff_pt_r, shape_size=shape_size, alpha_mult=t_v, offset_xy=v_off,
                )

    if shape.side_names and len(shape.side_names) == 3:
        area = compute_polygon_area(poly)
        rot_sides = bool(getattr(shape, "rotate_side_labels", True))
        for i in range(3):
            t_s = _clamp((ep_extras - (0.15 + i * 0.1)) / label_dur)
            if t_s > 0:
                p1, p2 = poly[i], poly[(i + 1) % 3]
                mx, my = (p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0
                nx, ny = get_outward_edge_normal(p1, p2, area)
                edge_rot = compute_edge_label_angle_deg(p1, p2) if rot_sides else 0.0
                shape._place_and_blit_formula(
                    surface, f"side_{i}", mx, my, nx, ny, sc, stroke_a,
                    pt_r=sw / 2.0, shape_size=shape_size, alpha_mult=t_s, offset_xy=s_off,
                    rotation=edge_rot,
                )


class Triangle2D(_Shape2DBase):
    """
    Animated triangle.

    Mathematical parameters
    ─────────────────────────
    vertices    : Three (x, y) offsets relative to the shape's centre.
                  If None, an equilateral triangle of `side` length is built.
    side        : Side length for the equilateral shortcut (ignored if
                  `vertices` is supplied).
    orientation : Rotation angle (degrees) applied to the equilateral preset.

    Derived properties
    ───────────────────
    area (Shoelace), perimeter, centroid, angles (law of cosines).
    """

    def __init__(self, *vertices_args, vertices: Optional[List[Tuple[float, float]]] = None, side: Optional[float] = None, orientation: float = 0.0, **opts):
        """Initialize instance state."""
        has_pos = "pos" in opts
        has_x, has_y = ("x" in opts or has_pos), ("y" in opts or has_pos)
        pt1 = next((opts.pop(k) for k in ("p1", "v1", "a") if opts.get(k) is not None), None)
        pt2 = next((opts.pop(k) for k in ("p2", "v2", "b") if opts.get(k) is not None), None)
        pt3 = next((opts.pop(k) for k in ("p3", "v3", "c") if opts.get(k) is not None), None)
        for k in ("p1", "v1", "a", "p2", "v2", "b", "p3", "v3", "c"):
            opts.pop(k, None)
        base, height = opts.pop("base", None), opts.pop("height", None)

        self.center_name = opts.pop("center_name", None)
        self.vertex_names = opts.pop("vertex_names", None)
        self.vertex_font_size = opts.pop("vertex_font_size", None)
        self.side_names = opts.pop("side_names", None)
        self.side_font_size = opts.pop("side_font_size", None)
        self.show_angles = opts.pop("show_angles", False)
        self.angle_radius = opts.pop("angle_radius", None)
        self.angle_font_size = opts.pop("angle_font_size", None)
        self.show_angle_labels = bool(opts.pop("show_angle_labels", True))
        self.right_angle_style = opts.pop("right_angle_style", "square")
        self.right_angle_size = opts.pop("right_angle_size", None)
        self.show_vertices = opts.pop("show_vertices", False)
        self._angle_deg_cache = {}
        super().__init__(**opts)
        self.orientation = orientation

        if pt1 is not None and pt2 is not None and pt3 is not None:
            vertices = [pt1, pt2, pt3]
        elif len(vertices_args) == 3:
            vertices = list(vertices_args)
        elif len(vertices_args) == 1 and isinstance(vertices_args[0], (list, tuple)):
            vertices = list(vertices_args[0])

        self._init_triangle_geometry(vertices, side, base, height, orientation, has_x, has_y)
        self._formulas = {}
        self._init_labels()

    def _init_triangle_geometry(self, vertices, side, base, height, orientation: float, has_x: bool, has_y: bool) -> None:
        """Internal helper to init triangle geometry."""
        if vertices is not None:
            raw = [(float(v[0]), float(v[1])) for v in vertices]
            cx_v, cy_v = sum(v[0] for v in raw) / 3.0, sum(v[1] for v in raw) / 3.0
            if not has_x:
                self.x = cx_v
            if not has_y:
                self.y = cy_v
            self._rel_vertices = [(v[0] - cx_v, v[1] - cy_v) for v in raw]
            self.side = math.hypot(raw[1][0] - raw[0][0], raw[1][1] - raw[0][1])
        elif base is not None and height is not None:
            b, h = float(base), float(height)
            self.side = math.hypot(b / 2.0, h)
            unrot = [(0.0, -h * 2.0 / 3.0), (b / 2.0, h / 3.0), (-b / 2.0, h / 3.0)]
            ca, sa = math.cos(math.radians(orientation)), math.sin(math.radians(orientation))
            self._rel_vertices = [(x * ca - y * sa, x * sa + y * ca) for x, y in unrot]
        else:
            self.side = float(side if side is not None else 160.0)
            self._rel_vertices = self._equilateral(self.side, orientation)
        
    def _init_labels(self):
        """Internal helper to init labels."""
        col = self.stroke_color if self.stroke_color else (255, 255, 255)
        min_side = min([math.hypot(self.vertices[(i+1)%3][0] - self.vertices[i][0], self.vertices[(i+1)%3][1] - self.vertices[i][1]) for i in range(3)])
        base_fs = self.font_size or max(28, min(80, int(min_side * 0.12)))
        v_fs = self.vertex_font_size or base_fs
        s_fs = self.side_font_size or max(24, min(76, int(base_fs * 0.90)))
        if self.center_name:
            self._formulas['center'] = Formula(_math_label(self.center_name), font_size=base_fs, color=col)
        if self.vertex_names and len(self.vertex_names) == 3:
            for i, name in enumerate(self.vertex_names):
                if name: self._formulas[f'vertex_{i}'] = Formula(_math_label(name), font_size=v_fs, color=col)
        if self.side_names and len(self.side_names) == 3:
            for i, name in enumerate(self.side_names):
                if name: self._formulas[f'side_{i}'] = Formula(_math_label(name), font_size=s_fs, color=col)
        if self.show_angles:
            pass

    @staticmethod
    def _equilateral(
        side: float, angle_offset: float = 0.0,
    ) -> List[Tuple[float,float]]:
        """Internal helper to equilateral."""
        h = side * math.sqrt(3) / 2
        pts = [
            (0.0,        -h * 2 / 3),
            ( side / 2,   h / 3),
            (-side / 2,   h / 3),
        ]
        rad = math.radians(angle_offset)
        ca, sa = math.cos(rad), math.sin(rad)
        return [(x * ca - y * sa, x * sa + y * ca) for x, y in pts]

    @property
    def area(self) -> float:
        """Returns triangle area computed from vertex determinant."""
        (x1,y1),(x2,y2),(x3,y3) = self.vertices
        return abs((x1*(y2-y3) + x2*(y3-y1) + x3*(y1-y2)) / 2)

    @property
    def perimeter(self) -> float:
        """Perimeter."""
        v = self.vertices
        return sum(
            math.hypot(v[(i+1)%3][0]-v[i][0], v[(i+1)%3][1]-v[i][1])
            for i in range(3)
        )

    @property
    def centroid(self) -> Tuple[float,float]:
        """Centroid."""
        xs = [p[0] for p in self.vertices]
        ys = [p[1] for p in self.vertices]
        return (sum(xs)/3, sum(ys)/3)

    @property
    def angles_deg(self) -> Tuple[float, float, float]:
        """Angles deg."""
        a, b, c = self.side_lengths
        return (_tri_angle_deg(a, b, c), _tri_angle_deg(b, a, c), _tri_angle_deg(c, a, b))

    @property
    def angles_rad(self) -> Tuple[float, float, float]:
        """Angles in radians."""
        return tuple(math.radians(deg) for deg in self.angles_deg)

    @property
    def side_lengths(self) -> Tuple[float, float, float]:
        """Lengths of sides opposite to vertices A, B, C: (BC, CA, AB)."""
        v = self.vertices
        return (
            math.hypot(v[2][0] - v[1][0], v[2][1] - v[1][1]),
            math.hypot(v[0][0] - v[2][0], v[0][1] - v[2][1]),
            math.hypot(v[1][0] - v[0][0], v[1][1] - v[0][1]),
        )

    @property
    def a(self) -> float:
        """Returns side length opposite vertex A."""
        return self.side_lengths[0]

    @property
    def b(self) -> float:
        """Returns side length opposite vertex B."""
        return self.side_lengths[1]

    @property
    def c(self) -> float:
        """Returns side length opposite vertex C."""
        return self.side_lengths[2]

    @property
    def semiperimeter(self) -> float:
        """Semiperimeter."""
        return self.perimeter / 2.0

    @property
    def inradius(self) -> float:
        """Radius of the incircle r = Area / s."""
        s = self.semiperimeter
        return (self.area / s) if s > 0 else 0.0

    @property
    def circumradius(self) -> float:
        """Radius of the circumcircle R = (a*b*c) / (4*Area)."""
        a, b, c = self.side_lengths
        ar = self.area
        return (a * b * c) / (4.0 * ar) if ar > 0 else 0.0

    @property
    def vertices(self) -> List[Tuple[float, float]]:
        """Returns the 3 vertices in World Space (position, scale, rotation applied)."""
        return self.get_vertices()

    @vertices.setter
    def vertices(self, vals: Sequence[Tuple[float, float]]) -> None:
        """Vertices."""
        raw = [(float(v[0]), float(v[1])) for v in vals]
        cx_v = sum(v[0] for v in raw) / 3.0
        cy_v = sum(v[1] for v in raw) / 3.0
        self.x = cx_v
        self.y = cy_v
        self._rel_vertices = [(v[0] - cx_v, v[1] - cy_v) for v in raw]
        for k in [k for k in self._formulas if k.startswith("angle_")]:
            del self._formulas[k]

    def get_vertices(self) -> List[Tuple[float, float]]:
        """Returns the 3 vertices in World Space, taking into account position, scale, and rotation."""
        sc = float(self.scale)
        rad = math.radians(self.rotation)
        cos_r, sin_r = math.cos(rad), math.sin(rad)
        return [
            (self.x + (vx * cos_r - vy * sin_r) * sc, self.y + (vx * sin_r + vy * cos_r) * sc)
            for vx, vy in self._rel_vertices
        ]

    @property
    def incenter(self) -> Tuple[float, float]:
        """World Space coordinates of the triangle's incenter."""
        v = self.get_vertices()
        a, b, c = self.side_lengths
        p = a + b + c
        if p <= 0: return (self.x, self.y)
        ix = (a * v[0][0] + b * v[1][0] + c * v[2][0]) / p
        iy = (a * v[0][1] + b * v[1][1] + c * v[2][1]) / p
        return (ix, iy)

    @property
    def circumcenter(self) -> Tuple[float, float]:
        """World Space coordinates of the triangle's circumcenter."""
        (x1, y1), (x2, y2), (x3, y3) = self.get_vertices()
        d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
        if abs(d) < 1e-6:
            return (self.x, self.y)
        ux = ((x1**2 + y1**2) * (y2 - y3) + (x2**2 + y2**2) * (y3 - y1) + (x3**2 + y3**2) * (y1 - y2)) / d
        uy = ((x1**2 + y1**2) * (x3 - x2) + (x2**2 + y2**2) * (x1 - x3) + (x3**2 + y3**2) * (x2 - x1)) / d
        return (ux, uy)

    @property
    def world_centroid(self) -> Tuple[float, float]:
        """World Space coordinates of the triangle centroid G."""
        v = self.get_vertices()
        return (sum(p[0] for p in v) / 3.0, sum(p[1] for p in v) / 3.0)

    def get_centroid(self) -> Tuple[float, float]:
        """Returns World Space centroid coordinates."""
        return self.world_centroid

    @property
    def orthocenter(self) -> Tuple[float, float]:
        """World Space coordinates of the orthocenter H = 3G - 2O (Euler line)."""
        (gx, gy) = self.world_centroid
        (ox, oy) = self.circumcenter
        return (3.0 * gx - 2.0 * ox, 3.0 * gy - 2.0 * oy)

    def point_from_proportion(self, alpha: float) -> Tuple[float, float]:
        """Returns coordinate along triangle perimeter at proportion alpha in [0, 1]."""
        return polygon_point_from_proportion(self.get_vertices(), alpha)

    @property
    def is_equilateral(self) -> bool:
        """Is equilateral."""
        a, b, c = self.side_lengths
        return abs(a - b) < 1e-3 and abs(b - c) < 1e-3

    @property
    def is_isosceles(self) -> bool:
        """Is isosceles."""
        a, b, c = self.side_lengths
        return abs(a - b) < 1e-3 or abs(b - c) < 1e-3 or abs(c - a) < 1e-3

    @property
    def is_right_angled(self) -> bool:
        """Is right angled."""
        return any(abs(deg - 90.0) < 1e-2 for deg in self.angles_deg)

    def get_bounding_box(self) -> Tuple[float, float, float, float]:
        """Return bounding box."""
        v = self.get_vertices()
        min_x = min(p[0] for p in v)
        max_x = max(p[0] for p in v)
        min_y = min(p[1] for p in v)
        max_y = max(p[1] for p in v)
        return (min_x, min_y, max_x, max_y)

    def _draw_angle_arcs(
        self, surface: Surface, sk_canvas: Any, poly: Sequence[Tuple[float, float]],
        sw: float, sc: float, stroke_a: int, ep_extras: float, shape_size: float,
    ) -> None:
        """Draws shape-proportional interior angle arcs, 90° right-angle squares, and degree labels at each vertex."""
        draw_polygon_angle_indicators(self, surface, sk_canvas, poly, (sw, sc, stroke_a, ep_extras, shape_size))

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the triangle, markers, and edge annotations onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        ep = self._eased()
        if ep <= 0:
            return
        has_extras = bool(self.center_name or self.vertex_names or self.side_names or self.show_angles)
        ep_shape, ep_extras = self._split_extras_progress(ep, has_extras)
        cx, cy, sc = self.resolve_screen_transform(surface, camera)

        rad = math.radians(self.rotation)
        cos_r, sin_r = math.cos(rad), math.sin(rad)
        rot_pts = []
        max_r = 0.0
        for vx, vy in self._rel_vertices:
            dx, dy = vx * sc, vy * sc
            max_r = max(max_r, math.hypot(dx, dy))
            rot_pts.append((dx * cos_r - dy * sin_r, dx * sin_r + dy * cos_r))

        sw = max(0.5, float(self.stroke_width * sc))
        max_label_dim = max([max(f._bounding_box[2], f._bounding_box[3]) * sc for f in self._formulas.values()] + [100])
        pad = max(int(self.background_stroke_width * sc) + sw, sw) + int(max_label_dim) + 50
        W = H = int(max_r * 2 + pad * 2)
        poly = [(cx + rx, cy + ry) for rx, ry in rot_pts]

        frame = self._make_draw_frame(surface, cx, cy, sc, sw, ep_shape)
        stroke_a = frame.stroke_a
        self._draw_polygon_body(frame, (W, H), rot_pts, poly)
        if self.show_vertices:
            self._draw_closed_vertex_markers(surface, poly, sw, sc, stroke_a, ep_shape)

        if has_extras and ep_extras > 0:
            shape_size = max(math.hypot(poly[(k + 1) % 3][0] - poly[k][0], poly[(k + 1) % 3][1] - poly[k][1]) for k in range(3))
            if self.center_name:
                t_c = _clamp(ep_extras / 0.25)
                if t_c > 0:
                    cx_c, cy_c = sum(p[0] for p in poly) / 3.0, sum(p[1] for p in poly) / 3.0
                    pt_r = max(3.5 * sc, sw * 1.25)
                    t_pt = min(1.0, t_c / 0.5)
                    col_c = (*self.stroke_color, int(stroke_a * t_pt)) if self.stroke_color else (255, 255, 255, int(stroke_a * t_pt))
                    draw_point_marker(surface, (cx_c, cy_c), pt_r, col_c)
                    t_lbl = _clamp((t_c - 0.5) / 0.5)
                    if t_lbl > 0:
                        self._place_and_blit_formula(surface, "center", cx_c, cy_c, -0.7071, -0.7071, sc, stroke_a, pt_r=pt_r, shape_size=shape_size, alpha_mult=t_lbl)
            _draw_triangle_labels(self, surface, poly, (sc, sw, stroke_a, ep_extras, shape_size, 0.2))
            if self.show_angles:
                sk_canvas = surface.canvas if hasattr(surface, "canvas") else surface
                self._draw_angle_arcs(surface, sk_canvas, poly, sw, sc, stroke_a, ep_extras, shape_size)


# ─────────────────────────────────────────────────────────────────────────────


__all__ = ["Triangle2D"]
