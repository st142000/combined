"""2D rectangular shapes: Rect2D and Square2D."""

import math
import skia
from typing import Any, Callable, List, Optional, Sequence, Tuple

from engine.core import Surface, _parse_color
from engine.shaders import get_shared_gl2d_renderer
from engine.typesetting import Formula
from engine.utils.math import clamp as _clamp
from ._geom_helpers import (
    _Draw2DFrame,
    _math_label,
    compute_edge_label_angle_deg,
    draw_point_marker,
    draw_polygon_angle_indicators,
    polygon_point_from_proportion,
    resolve_corner_point,
)
from .base import _Shape2DBase


def _draw_quad_diagonals(
    shape: _Shape2DBase,
    sk_canvas: Any,
    pts: Sequence[Tuple[float, float]],
    sw: float,
    stroke_a: int,
    ep_extras: float,
) -> None:
    """Draws animated diagonals across quadrilateral corners (0->2, 1->3)."""
    lw_diag = max(2, int(round(sw * 0.75)))
    col = shape.stroke_color or (255, 255, 255)
    for (i0, i1), delay in (((0, 2), 0.1), ((1, 3), 0.35)):
        d_ep = _clamp((ep_extras - delay) / 0.5)
        if d_ep <= 0:
            continue
        ex = pts[i0][0] + (pts[i1][0] - pts[i0][0]) * d_ep
        ey = pts[i0][1] + (pts[i1][1] - pts[i0][1]) * d_ep
        diag_paint = skia.Paint(
            Color=_parse_color(col, (stroke_a / 255.0) * min(1.0, d_ep * 1.5)),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=float(lw_diag),
            AntiAlias=True,
            StrokeCap=skia.Paint.kRound_Cap,
        )
        sk_canvas.drawLine(float(pts[i0][0]), float(pts[i0][1]), float(ex), float(ey), diag_paint)


def _draw_quad_annotations(
    shape: _Shape2DBase,
    surface: Surface,
    geom: Tuple[float, float, float, float],
    style: Tuple[float, float, int, float],
    rot_v: Callable[[float, float], Tuple[float, float]],
    corner_pts: Sequence[Tuple[float, float]],
) -> None:
    """Draws center, corner, and side labels for axis-aligned or rotated rectangles."""
    lx, ly, hw, hh = geom
    sc, sw, stroke_a, ep_extras = style
    pt_r = max(3.5 * sc, sw * 1.25)
    shape_size = max(hw * 2, hh * 2)

    if shape.center_name:
        t_c = _clamp(ep_extras / 0.3)
        if t_c > 0:
            t_pt = min(1.0, t_c / 0.5)
            col_c = (*shape.stroke_color, int(stroke_a * t_pt)) if shape.stroke_color else (255, 255, 255, int(stroke_a * t_pt))
            draw_point_marker(surface, (lx, ly), pt_r, col_c)
            t_lbl = _clamp((t_c - 0.5) / 0.5)
            if t_lbl > 0:
                cdx, cdy = rot_v(0.0, -1.0) if shape.show_diagonals else rot_v(-0.7071, -0.7071)
                shape._place_and_blit_formula(surface, "center", lx, ly, cdx, cdy, sc, stroke_a, pt_r=pt_r, shape_size=shape_size, alpha_mult=t_lbl)

    if shape.vertex_names and len(shape.vertex_names) == 4:
        bisectors = [rot_v(-0.7071, -0.7071), rot_v(0.7071, -0.7071), rot_v(0.7071, 0.7071), rot_v(-0.7071, 0.7071)]
        eff_pt_r = pt_r if shape.show_vertices else max(sw * 0.75, sw / 2.0)
        for i in range(4):
            t_v = _clamp((ep_extras - i * 0.12) / 0.25)
            if t_v > 0:
                bdx, bdy = bisectors[i]
                shape._place_and_blit_formula(
                    surface, f"corner_{i}", corner_pts[i][0], corner_pts[i][1], bdx, bdy, sc, stroke_a,
                    pt_r=eff_pt_r, shape_size=shape_size, alpha_mult=t_v,
                )

    if shape.side_names and len(shape.side_names) == 4:
        rot_sides = bool(getattr(shape, "rotate_side_labels", True))
        side_mids = [
            (lx + rot_v(0.0, -hh)[0], ly + rot_v(0.0, -hh)[1]),
            (lx + rot_v(hw, 0.0)[0],  ly + rot_v(hw, 0.0)[1]),
            (lx + rot_v(0.0, hh)[0],  ly + rot_v(0.0, hh)[1]),
            (lx + rot_v(-hw, 0.0)[0], ly + rot_v(-hw, 0.0)[1]),
        ]
        for i, (mx, my) in enumerate(side_mids):
            t_s = _clamp((ep_extras - (0.2 + i * 0.12)) / 0.25)
            if t_s > 0:
                p1, p2 = corner_pts[i], corner_pts[(i + 1) % 4]
                edge_rot = compute_edge_label_angle_deg(p1, p2) if rot_sides else 0.0
                shape._place_and_blit_formula(
                    surface, f"side_{i}", mx, my, mx - lx, my - ly, sc, stroke_a,
                    pt_r=sw / 2.0, shape_size=shape_size, alpha_mult=t_s,
                    rotation=edge_rot,
                )


class Rect2D(_Shape2DBase):
    """
    Animated rectangle.

    Mathematical parameters
    ─────────────────────────
    width, height : Side lengths in logical pixels.
    draw_order    : Tuple of sides to draw in sequence, e.g.
                    ('top','right','bottom','left').  Each side is revealed
                    proportionally as progress goes from 0 → 1.

    Derived properties
    ───────────────────
    aspect_ratio, diagonal, perimeter, area.
    """

    SIDES = ('top', 'right', 'bottom', 'left')

    def __init__(self, width: float = 200.0, height: float = 120.0, side_length: Optional[float] = None, draw_order: Tuple = ("top", "right", "bottom", "left"), start_angle: float = 90.0, clockwise: bool = True, **opts):
        """Initialize instance state."""
        self.center_name = opts.pop("center_name", None)
        self.vertex_names = opts.pop("vertex_names", None)
        self.show_diagonals = bool(opts.pop("show_diagonals", False))
        self.show_vertices = bool(opts.pop("show_vertices", False))
        self.show_angles = bool(opts.pop("show_angles", False) or opts.pop("show_right_angle", False) or opts.pop("show_right_angles", False))
        self.angle_radius = opts.pop("angle_radius", None)
        self.right_angle_size = opts.pop("right_angle_size", None)
        self.right_angle_style = opts.pop("right_angle_style", "square")
        self.show_angle_labels = bool(opts.pop("show_angle_labels", False))
        self.angle_font_size = opts.pop("angle_font_size", None)
        self.side_names = opts.pop("side_names", None)
        self.grid_xstep = opts.pop("grid_xstep", None)
        self.grid_ystep = opts.pop("grid_ystep", None)
        self.show_grid = bool(opts.pop("show_grid", False))
        self.grid_stroke_color = opts.pop("grid_stroke_color", None)
        self.grid_stroke_width = opts.pop("grid_stroke_width", 1.5)
        self.grid_stroke_opacity = opts.pop("grid_stroke_opacity", 0.45)

        super().__init__(**opts)
        if side_length is not None:
            self._width = self._height = float(side_length)
        else:
            self._width, self._height = float(width), float(height)
        self.draw_order, self.start_angle, self.clockwise = draw_order, start_angle, clockwise
        self._formulas = {}
        self._init_labels()
        
    def _init_labels(self):
        """Internal helper to init labels."""
        col = self.stroke_color if self.stroke_color else (255, 255, 255)
        min_dim = min(self.width, self.height)
        base_fs = self.font_size or max(28, min(80, int(min_dim * 0.12)))
        c_fs = self.corner_font_size or self.vertex_font_size or base_fs
        s_fs = self.side_font_size or max(24, min(76, int(base_fs * 0.90)))
        if self.center_name:
            self._formulas['center'] = Formula(_math_label(self.center_name), font_size=base_fs, color=col)
        if self.vertex_names and len(self.vertex_names) == 4:
            for i, name in enumerate(self.vertex_names):
                if name: self._formulas[f'corner_{i}'] = Formula(_math_label(name), font_size=c_fs, color=col)
        if self.side_names and len(self.side_names) == 4:
            for i, name in enumerate(self.side_names):
                if name: self._formulas[f'side_{i}'] = Formula(_math_label(name), font_size=s_fs, color=col)

    def _ensure_labels(self):
        """Internal helper to ensure labels."""
        if not self._formulas or (self.center_name and 'center' not in self._formulas) or \
           (self.vertex_names and 'corner_0' not in self._formulas) or \
           (self.side_names and 'side_0' not in self._formulas):
            self._init_labels()

    @property
    def width(self) -> float:
        """Returns rectangle width."""
        return self._width

    @width.setter
    def width(self, val: float):
        """Sets rectangle width."""
        self._width = float(val)

    @property
    def height(self) -> float:
        """Returns rectangle height."""
        return self._height

    @height.setter
    def height(self, val: float):
        """Sets rectangle height."""
        self._height = float(val)

    @property
    def aspect_ratio(self) -> float:
        """Aspect ratio."""
        return self.width / self.height if self.height else 0.0

    @aspect_ratio.setter
    def aspect_ratio(self, val: float):
        """Aspect ratio."""
        if self.height > 0:
            self.width = self.height * float(val)

    @property
    def diagonal(self) -> float:
        """Diagonal."""
        return math.hypot(self.width, self.height)

    @property
    def perimeter(self) -> float:
        """Perimeter."""
        return 2 * (self.width + self.height)

    @property
    def area(self) -> float:
        """Returns rectangle area ``width * height``."""
        return self.width * self.height

    def get_vertices(self) -> List[Tuple[float, float]]:
        """
        Returns the 4 corner vertices in clockwise order [top_left, top_right, bottom_right, bottom_left]
        in World Space, properly translated, scaled, and rotated.
        """
        sc = float(self.scale)
        hw = (self.width / 2.0) * sc
        hh = (self.height / 2.0) * sc
        canonical = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
        rad = math.radians(self.rotation)
        cos_r, sin_r = math.cos(rad), math.sin(rad)
        return [(self.x + x * cos_r - y * sin_r, self.y + x * sin_r + y * cos_r) for x, y in canonical]

    def get_corner(self, direction: Any = "UR") -> Tuple[float, float]:
        """
        Corner coordinate extractor.
        Accepts: 'UL', 'UR', 'DL', 'DR', 'top_left', 'top_right', 'bottom_left', 'bottom_right',
        or a vector/tuple (dx, dy). Returns exact rotated coordinates in World Space.
        """
        return resolve_corner_point(self.get_vertices(), direction, (float(self.x), float(self.y)))

    def get_start(self) -> Tuple[float, float]:
        """Return start."""
        return self.get_vertices()[0]

    def get_end(self) -> Tuple[float, float]:
        """Return end."""
        return self.get_vertices()[0]

    def surround(self, mobject: Any, buffer_factor: float = 1.2, buff: Optional[float] = None) -> "Rect2D":
        """Surround."""
        super().surround(mobject, buffer_factor=buffer_factor, buff=buff)
        return self

    def get_diagonals(self) -> Tuple[Tuple[Tuple[float, float], Tuple[float, float]], Tuple[Tuple[float, float], Tuple[float, float]]]:
        """Returns ((A, C), (B, D)) line segment pairs connecting opposing corners."""
        v = self.get_vertices()
        return ((v[0], v[2]), (v[1], v[3]))

    def get_bounding_box(self) -> Tuple[float, float, float, float]:
        """Return bounding box."""
        v = self.get_vertices()
        min_x = min(p[0] for p in v)
        max_x = max(p[0] for p in v)
        min_y = min(p[1] for p in v)
        max_y = max(p[1] for p in v)
        return (min_x, min_y, max_x, max_y)

    def point_from_proportion(self, alpha: float) -> Tuple[float, float]:
        """Returns perimeter coordinate at proportion alpha in [0, 1]."""
        return polygon_point_from_proportion(self.get_vertices(), alpha)

    def _build_side_path(
        self,
        pts: Sequence[Tuple[float, float]],
        geom_sides: dict,
        stroke_prog: float,
    ) -> skia.Path:
        """Builds a closed rectangle path when complete, or progressive edge path in draw_order."""
        path = skia.Path()
        if stroke_prog >= 0.999:
            path.moveTo(float(pts[0][0]), float(pts[0][1]))
            for p in pts[1:]:
                path.lineTo(float(p[0]), float(p[1]))
            path.close()
            return path
        total_p = max(1, len(self.draw_order)) * stroke_prog
        prev_end = None
        for idx, side in enumerate(self.draw_order):
            if idx >= total_p:
                break
            frac = _clamp(total_p - idx)
            if frac <= 0:
                continue
            gp1, gp2 = geom_sides[side]
            if prev_end is None or math.hypot(gp1[0] - prev_end[0], gp1[1] - prev_end[1]) > 1e-3:
                path.moveTo(float(gp1[0]), float(gp1[1]))
            end_x = float(gp1[0] + (gp2[0] - gp1[0]) * frac)
            end_y = float(gp1[1] + (gp2[1] - gp1[1]) * frac)
            path.lineTo(end_x, end_y)
            prev_end = (end_x, end_y)
        return path

    def _draw_rect_grid(
        self, sk_canvas: Any, center_xy: Tuple[float, float], half_extents: Tuple[float, float],
        style: Tuple[float, int, float], rot_v: Callable[[float, float], Tuple[float, float]],
    ) -> None:
        """Draws optional internal grid lines clipped cleanly inside the rectangle."""
        lx, ly = center_xy
        hw, hh = half_extents
        sc, stroke_a, ep_shape = style
        gx_step = self.grid_xstep or (self.width / 4.0 if self.show_grid else None)
        gy_step = self.grid_ystep or (self.height / 4.0 if self.show_grid else None)
        g_col = self.grid_stroke_color or self.stroke_color or (100, 160, 240)
        g_alpha = self.grid_stroke_opacity * (stroke_a / 255.0) * ep_shape
        g_paint = skia.Paint(
            Color=_parse_color(g_col, g_alpha),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=float(max(1.0, self.grid_stroke_width * sc)),
            AntiAlias=True,
        )
        if gx_step and gx_step > 1e-3:
            x_curr = -hw + gx_step * sc
            while x_curr < hw - 1e-3:
                rx1, ry1 = rot_v(x_curr, -hh)
                rx2, ry2 = rot_v(x_curr, hh)
                sk_canvas.drawLine(float(lx + rx1), float(ly + ry1), float(lx + rx2), float(ly + ry2), g_paint)
                x_curr += gx_step * sc
        if gy_step and gy_step > 1e-3:
            y_curr = -hh + gy_step * sc
            while y_curr < hh - 1e-3:
                rx1, ry1 = rot_v(-hw, y_curr)
                rx2, ry2 = rot_v(hw, y_curr)
                sk_canvas.drawLine(float(lx + rx1), float(ly + ry1), float(lx + rx2), float(ly + ry2), g_paint)
                y_curr += gy_step * sc

    def _draw_rect_body(
        self, frame: _Draw2DFrame, W: int, H: int, hw: float, hh: float, rad: float,
        pts: Sequence[Tuple[float, float]], geom_sides: dict,
    ) -> None:
        """Draws rectangle fill, background stroke, and primary progressive/complete stroke."""
        surface, sk_canvas, cx, cy = frame.surface, frame.canvas, frame.cx, frame.cy
        sc, sw, stroke_prog, fill_prog, ep_shape = frame.sc, frame.sw, frame.stroke_prog, frame.fill_prog, frame.ep_shape
        has_fill, fill_a, stroke_a = frame.has_fill, frame.fill_a, frame.stroke_a
        if has_fill and fill_a > 2:
            gl_rendered = False
            if self.sheen_factor != 0.0 and self.use_gl and fill_prog > 0.001:
                gl2d = get_shared_gl2d_renderer(require=False)
                if gl2d is not None:
                    gl_fill = gl2d.render_sdf(
                        width=max(1, W), height=max(1, H), shape_type=1,
                        geom_params=(float(hw * 2), float(hh * 2), 0.0, 0.0),
                        fill_color=self.fill_color, fill_alpha=(self._fill_alpha() / 255.0) * fill_prog,
                        stroke_color=None, stroke_width=0.0, stroke_alpha=0.0,
                        gradient=self.gradient, gradient_angle=self.gradient_angle, rotation=rad,
                        sheen_factor=self.sheen_factor, sheen_direction=self.sheen_direction,
                    )
                    if gl_fill is not None:
                        surface.blit(gl_fill, (cx - W * 0.5, cy - H * 0.5))
                        gl_rendered = True
            if not gl_rendered:
                fill_paint = self._make_skia_fill_paint(fill_prog, cx - hw, cy - hh, cx + hw, cy + hh)
                sk_canvas.save()
                if abs(self.rotation) > 1e-4:
                    sk_canvas.rotate(self.rotation, float(cx), float(cy))
                sk_canvas.drawRect(skia.Rect(float(cx - hw), float(cy - hh), float(cx + hw), float(cy + hh)), fill_paint)
                sk_canvas.restore()

        if (self.grid_xstep or self.grid_ystep or self.show_grid) and ep_shape > 0.05:
            cos_r, sin_r = math.cos(rad), math.sin(rad)
            self._draw_rect_grid(sk_canvas, (cx, cy), (hw, hh), (sc, stroke_a, ep_shape), lambda x, y: (x * cos_r - y * sin_r, x * sin_r + y * cos_r))

        if self.background_stroke_color:
            bg_paint = self._make_skia_bg_paint(sc, sharp_corners=True)
            if bg_paint is not None:
                sk_canvas.drawPath(self._build_side_path(pts, geom_sides, stroke_prog), bg_paint)

        if self.stroke_color and stroke_a > 2 and self.stroke_width > 0:
            stroke_paint = self._make_skia_stroke_paint(sw, sc, stroke_prog, ep_shape, sharp_corners=True)
            sk_canvas.drawPath(self._build_side_path(pts, geom_sides, stroke_prog), stroke_paint)

    def _draw_rect_vertex_markers(
        self, surface: Surface, pts: Sequence[Tuple[float, float]],
        sw: float, sc: float, stroke_a: int, ep_shape: float
    ) -> None:
        """Draws corner markers in the rectangle's draw_order sequence."""
        pt_r = max(3.5 * sc, sw * 1.25)
        col_v = (*self.stroke_color, stroke_a) if self.stroke_color else (255, 255, 255, stroke_a)
        n_sides = max(1, len(self.draw_order))
        side_end = {'top': 1 if self.clockwise else 0, 'right': 2 if self.clockwise else 1, 'bottom': 3 if self.clockwise else 2, 'left': 0 if self.clockwise else 3}
        side_start = {'top': 0 if self.clockwise else 1, 'right': 1 if self.clockwise else 2, 'bottom': 2 if self.clockwise else 3, 'left': 3 if self.clockwise else 0}
        corner_fracs = {side_start[self.draw_order[0]]: 0.0}
        for idx, side in enumerate(self.draw_order):
            corner_fracs[side_end[side]] = (idx + 1) / float(n_sides)
        for i in range(4):
            f_i = corner_fracs.get(i, 0.0)
            if ep_shape >= f_i:
                dt = _clamp((ep_shape - f_i) / 0.04) if ep_shape < 0.999 else 1.0
                draw_point_marker(surface, (pts[i][0], pts[i][1]), pt_r * min(1.0, 0.6 + 0.4 * dt), col_v)

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the 2D rectangle and corner/label annotations onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        ep = self._eased()
        if ep <= 0:
            return
        has_extras = bool(self.center_name or self.vertex_names or self.show_diagonals or self.side_names or self.show_angles)
        if has_extras:
            self._ensure_labels()
        ep_shape, ep_extras = self._split_extras_progress(ep, has_extras)

        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        hw, hh = self.width * sc / 2, self.height * sc / 2
        sw = max(0.5, float(self.stroke_width * sc))
        max_label_dim = max([max(f._bounding_box[2], f._bounding_box[3]) * sc for f in self._formulas.values()] + [100])
        pad = max(int(self.background_stroke_width * sc) + sw, sw) + int(max_label_dim) + 50
        diag = math.hypot(hw, hh)
        W = H = int(diag * 2 + pad * 2)

        stroke_prog, fill_prog = self._compute_draw_progress(ep_shape)
        has_fill = bool(self.fill and self.fill_color and self._fill_alpha() > 2)
        fill_a = int(self._fill_alpha() * fill_prog)
        stroke_a = int(self._stroke_alpha() * (min(1.0, stroke_prog * 10.0) if ep_shape < 0.999 else 1.0))

        rad = math.radians(self.rotation)
        cos_r, sin_r = math.cos(rad), math.sin(rad)
        rot_v = lambda x, y: (x * cos_r - y * sin_r, x * sin_r + y * cos_r)
        pts = [(cx + rx, cy + ry) for rx, ry in (rot_v(-hw, -hh), rot_v(hw, -hh), rot_v(hw, hh), rot_v(-hw, hh))]
        c0, c1, c2, c3 = pts
        geom_sides = {
            'top': (c0, c1) if self.clockwise else (c1, c0),
            'right': (c1, c2) if self.clockwise else (c2, c1),
            'bottom': (c2, c3) if self.clockwise else (c3, c2),
            'left': (c3, c0) if self.clockwise else (c0, c3),
        }

        frame = _Draw2DFrame(
            surface=surface,
            canvas=surface.canvas if hasattr(surface, "canvas") else surface,
            cx=cx, cy=cy, sc=sc, sw=sw,
            stroke_prog=stroke_prog, fill_prog=fill_prog, ep_shape=ep_shape, has_fill=has_fill,
            fill_a=fill_a, stroke_a=stroke_a,
        )
        self._draw_rect_body(frame, W, H, hw, hh, rad, pts, geom_sides)
        if self.show_vertices:
            self._draw_rect_vertex_markers(surface, pts, sw, sc, stroke_a, ep_shape)
        if has_extras and ep_extras > 0:
            if self.show_angles:
                draw_polygon_angle_indicators(
                    self, surface, frame.canvas, pts,
                    (sw, sc, stroke_a, ep_extras, max(hw * 2.0, hh * 2.0)),
                )
            if self.show_diagonals:
                _draw_quad_diagonals(self, frame.canvas, pts, sw, stroke_a, ep_extras)
            _draw_quad_annotations(self, surface, (cx, cy, hw, hh), (sc, sw, stroke_a, ep_extras), rot_v, pts)


__all__ = ["Rect2D"]
