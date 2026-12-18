"""2D rounded rectangular shapes: RoundRect2D and SurroundingRect2D."""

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
    compute_label_pos,
    draw_point_marker,
    resolve_corner_point,
)
from .base import _Shape2DBase
from .rectangles import _draw_quad_annotations, _draw_quad_diagonals


class RoundRect2D(_Shape2DBase):
    """
    Animated rounded rectangle.

    Mathematical parameters
    ─────────────────────────
    width, height  : Side lengths in logical pixels.
    corner_radius  : Radius of each corner arc in logical pixels.
                     Clamped to min(width, height) / 2.
    """

    def __init__(self, width: float = 240.0, height: float = 140.0, corner_radius: Optional[float] = None, start_angle: float = 90.0, clockwise: bool = True, **opts):
        """Initialize instance state."""
        cr = corner_radius if corner_radius is not None else next((opts.pop(k) for k in ("radius", "r") if opts.get(k) is not None), 24.0)
        opts.pop("radius", None)
        opts.pop("r", None)
        self.center_name = opts.pop("center_name", None)
        self.vertex_names = opts.pop("vertex_names", None)
        self.show_diagonals = bool(opts.pop("show_diagonals", False))
        self.side_names = opts.pop("side_names", None)
        self.show_vertices = bool(opts.pop("show_vertices", False))
        self.show_corner_radius = bool(opts.pop("show_corner_radius", False))
        self.radius_name = opts.pop("radius_name", None)
        self.radius_font_size = opts.pop("radius_font_size", None)

        super().__init__(**opts)
        self._width, self._height = float(width), float(height)
        self.corner_radius = float(cr)
        self.start_angle, self.clockwise = start_angle, clockwise
        self._formulas = {}
        self._init_labels()

    def _init_labels(self):
        """Internal helper to init labels."""
        col = self.stroke_color if self.stroke_color else (255, 255, 255)
        min_dim = min(self.width, self.height)
        base_fs = self.font_size or max(28, min(80, int(min_dim * 0.12)))
        c_fs = self.corner_font_size or self.vertex_font_size or base_fs
        s_fs = self.side_font_size or max(24, min(76, int(base_fs * 0.90)))
        r_fs = self.radius_font_size or s_fs
        if self.center_name:
            self._formulas['center'] = Formula(_math_label(self.center_name), font_size=base_fs, color=col)
        if self.vertex_names and len(self.vertex_names) == 4:
            for i, name in enumerate(self.vertex_names):
                if name:
                    self._formulas[f'corner_{i}'] = Formula(_math_label(name), font_size=c_fs, color=col)
        if self.side_names and len(self.side_names) == 4:
            for i, name in enumerate(self.side_names):
                if name:
                    self._formulas[f'side_{i}'] = Formula(_math_label(name), font_size=s_fs, color=col)
        if self.show_corner_radius or self.radius_name:
            self._formulas['radius'] = Formula(_math_label(self.radius_name or "r"), font_size=r_fs, color=col)

    def _ensure_labels(self):
        """Internal helper to ensure labels."""
        if (
            not self._formulas
            or (self.center_name and 'center' not in self._formulas)
            or (self.vertex_names and 'corner_0' not in self._formulas)
            or (self.side_names and 'side_0' not in self._formulas)
            or ((self.show_corner_radius or self.radius_name) and 'radius' not in self._formulas)
        ):
            self._init_labels()

    @property
    def width(self) -> float:
        """Returns rounded rectangle width."""
        return self._width

    @width.setter
    def width(self, val: float):
        """Sets rounded rectangle width."""
        self._width = float(val)

    @property
    def height(self) -> float:
        """Returns rounded rectangle height."""
        return self._height

    @height.setter
    def height(self, val: float):
        """Sets rounded rectangle height."""
        self._height = float(val)

    @property
    def aspect_ratio(self) -> float:
        """Aspect ratio."""
        return self.width / self.height if self.height else 0.0

    @property
    def _safe_radius(self) -> float:
        """Internal helper to safe radius."""
        return min(self.corner_radius, self.width / 2, self.height / 2)

    @property
    def area(self) -> float:
        """Returns rounded rectangle area subtracting corner cutoffs."""
        r = self._safe_radius
        return self.width * self.height - (4 - math.pi) * r * r

    @property
    def perimeter(self) -> float:
        """Perimeter."""
        r = self._safe_radius
        return 2 * (self.width + self.height) - 8 * r + 2 * math.pi * r

    def get_vertices(self) -> List[Tuple[float, float]]:
        """Returns the 8 boundary transition points in clockwise World Space."""
        sc = float(self.scale)
        hw, hh, cr = (self.width / 2.0) * sc, (self.height / 2.0) * sc, self._safe_radius * sc
        if cr <= 1e-4:
            canonical = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
        else:
            canonical = [
                (-hw + cr, -hh), (hw - cr, -hh), (hw, -hh + cr), (hw, hh - cr),
                (hw - cr, hh), (-hw + cr, hh), (-hw, hh - cr), (-hw, -hh + cr),
            ]
        rad = math.radians(self.rotation)
        cos_r, sin_r = math.cos(rad), math.sin(rad)
        return [(self.x + x * cos_r - y * sin_r, self.y + x * sin_r + y * cos_r) for x, y in canonical]

    def get_corners(self) -> List[Tuple[float, float]]:
        """Returns the 4 corner fillet apex points in World Space [TL, TR, BR, BL]."""
        sc = float(self.scale)
        hw, hh, cr = (self.width / 2.0) * sc, (self.height / 2.0) * sc, self._safe_radius * sc
        k = cr * (1.0 - math.sqrt(2.0) / 2.0)
        canonical = [(-hw + k, -hh + k), (hw - k, -hh + k), (hw - k, hh - k), (-hw + k, hh - k)]
        rad = math.radians(self.rotation)
        cos_r, sin_r = math.cos(rad), math.sin(rad)
        return [(self.x + x * cos_r - y * sin_r, self.y + x * sin_r + y * cos_r) for x, y in canonical]

    def get_corner(self, direction: Any = "UR") -> Tuple[float, float]:
        """Corner coordinate extractor in World Space on the rounded boundary."""
        return resolve_corner_point(self.get_corners(), direction, (float(self.x), float(self.y)))

    def get_start(self) -> Tuple[float, float]:
        """Return start."""
        return self.get_vertices()[0]

    def get_end(self) -> Tuple[float, float]:
        """Return end."""
        return self.get_vertices()[0]

    def surround(self, mobject: Any, buffer_factor: float = 1.2, buff: Optional[float] = None) -> "RoundRect2D":
        """Surround."""
        super().surround(mobject, buffer_factor=buffer_factor, buff=buff)
        return self

    def get_bounding_box(self) -> Tuple[float, float, float, float]:
        """Return bounding box."""
        if abs(self.rotation) < 1e-4:
            sc = float(self.scale)
            hw, hh = (self.width / 2.0) * sc, (self.height / 2.0) * sc
            return (self.x - hw, self.y - hh, self.x + hw, self.y + hh)
        all_pts = self.get_vertices() + self.get_corners()
        return (min(p[0] for p in all_pts), min(p[1] for p in all_pts), max(p[0] for p in all_pts), max(p[1] for p in all_pts))

    def point_from_proportion(self, alpha: float) -> Tuple[float, float]:
        """Returns perimeter coordinate at proportion alpha in [0, 1] in World Space."""
        p = _clamp(alpha)
        hw, hh, cr = self.width / 2.0, self.height / 2.0, self._safe_radius
        tot_p = self.perimeter
        if tot_p <= 0:
            return (float(self.x), float(self.y))
        dist = p * tot_p

        w_straight, h_straight = max(0.0, self.width - 2 * cr), max(0.0, self.height - 2 * cr)
        arc_len = 0.5 * math.pi * cr
        segs = [
            ('line', (-hw + cr, -hh), (hw - cr, -hh), w_straight),
            ('arc', (hw - cr, -hh + cr), -0.5 * math.pi, 0.0, arc_len),
            ('line', (hw, -hh + cr), (hw, hh - cr), h_straight),
            ('arc', (hw - cr, hh - cr), 0.0, 0.5 * math.pi, arc_len),
            ('line', (hw - cr, hh), (-hw + cr, hh), w_straight),
            ('arc', (-hw + cr, hh - cr), 0.5 * math.pi, math.pi, arc_len),
            ('line', (-hw, hh - cr), (-hw, -hh + cr), h_straight),
            ('arc', (-hw + cr, -hh + cr), math.pi, 1.5 * math.pi, arc_len),
        ]

        lx, ly = 0.0, 0.0
        for seg in segs:
            s_len = seg[-1]
            if dist <= s_len or seg is segs[-1]:
                frac = dist / s_len if s_len > 0 else 0.0
                if seg[0] == 'line':
                    p1, p2 = seg[1], seg[2]
                    lx, ly = p1[0] + (p2[0] - p1[0]) * frac, p1[1] + (p2[1] - p1[1]) * frac
                else:
                    center, a1, a2 = seg[1], seg[2], seg[3]
                    curr_a = a1 + (a2 - a1) * frac
                    lx, ly = center[0] + cr * math.cos(curr_a), center[1] + cr * math.sin(curr_a)
                break
            dist -= s_len

        sc = float(self.scale)
        rad = math.radians(self.rotation)
        cos_r, sin_r = math.cos(rad), math.sin(rad)
        return (self.x + (lx * cos_r - ly * sin_r) * sc, self.y + (lx * sin_r + ly * cos_r) * sc)

    def _draw_round_rect_skia(self, frame: _Draw2DFrame, hw: float, hh: float, cr: float) -> None:
        """Draws rounded rectangle using Skia analytic RRect (complete) or progressive polyline."""
        sk_canvas, lx, ly = frame.canvas, frame.cx, frame.cy
        sk_canvas.save()
        if abs(self.rotation) > 1e-4:
            sk_canvas.rotate(self.rotation, float(lx), float(ly))
        sk_rect = skia.Rect(float(lx - hw), float(ly - hh), float(lx + hw), float(ly + hh))
        rrect = skia.RRect.MakeRectXY(sk_rect, float(cr), float(cr))
        fill_paint = self._make_skia_fill_paint(frame.fill_prog, lx - hw, ly - hh, lx + hw, ly + hh) if (frame.has_fill and frame.fill_a > 2) else None
        bg_paint = self._make_skia_bg_paint(frame.sc)
        stroke_paint = self._make_skia_stroke_paint(frame.sw, frame.sc, frame.stroke_prog, frame.ep_shape) if (self.stroke_color and frame.stroke_a > 2 and self.stroke_width > 0) else None

        if frame.stroke_prog < 0.999:
            half_sw = frame.sw * 0.5 if (hw * 2 > frame.sw and hh * 2 > frame.sw) else 0.0
            pts_unrot = self._build_outline_pts(lx, ly, max(0.0, hw - half_sw), max(0.0, hh - half_sw), max(0.0, cr - half_sw), clockwise=self.clockwise)
            seg = self._interpolate_polyline(pts_unrot, frame.stroke_prog)
            seg_path = None
            if len(seg) >= 2:
                seg_path = skia.Path()
                seg_path.moveTo(float(seg[0][0]), float(seg[0][1]))
                for p in seg[1:]:
                    seg_path.lineTo(float(p[0]), float(p[1]))
            if bg_paint is not None and seg_path is not None:
                sk_canvas.drawPath(seg_path, bg_paint)
            if fill_paint is not None:
                sk_canvas.drawRRect(rrect, fill_paint)
            if stroke_paint is not None and seg_path is not None:
                sk_canvas.drawPath(seg_path, stroke_paint)
        else:
            if bg_paint is not None:
                bg_w = float(self.background_stroke_width * frame.sc)
                if cr > 0.0 and (hw * 2 > bg_w) and (hh * 2 > bg_w):
                    half_bg = bg_w * 0.5
                    sk_canvas.drawRRect(skia.RRect.MakeRectXY(sk_rect.makeInset(half_bg, half_bg), max(0.0, cr - half_bg), max(0.0, cr - half_bg)), bg_paint)
                else:
                    sk_canvas.drawRRect(rrect, bg_paint)
            if fill_paint is not None:
                sk_canvas.drawRRect(rrect, fill_paint)
            if stroke_paint is not None:
                if cr > 0.0 and (hw * 2 > frame.sw) and (hh * 2 > frame.sw):
                    half_sw = frame.sw * 0.5
                    stroke_cr = max(0.0, cr - half_sw)
                    sk_canvas.drawRRect(skia.RRect.MakeRectXY(sk_rect.makeInset(half_sw, half_sw), stroke_cr, stroke_cr), stroke_paint)
                else:
                    sk_canvas.drawRRect(rrect, stroke_paint)
        sk_canvas.restore()

    def _draw_round_rect_vertex_markers(
        self, surface: Surface, cpts: Sequence[Tuple[float, float]],
        hw: float, hh: float, sw: float, sc: float, stroke_a: int, ep_shape: float,
    ) -> None:
        """Draws vertex markers at rounded-corner apexes as outline progression passes them."""
        pt_r = max(3.5 * sc, sw * 1.25)
        col_v = (*self.stroke_color, stroke_a) if self.stroke_color else (255, 255, 255, stroke_a)
        P = 4.0 * hw + 4.0 * hh
        corner_fracs = (
            {1: hw / P, 2: (hw + 2.0 * hh) / P, 3: (3.0 * hw + 2.0 * hh) / P, 0: (3.0 * hw + 4.0 * hh) / P}
            if self.clockwise else
            {0: hw / P, 3: (hw + 2.0 * hh) / P, 2: (3.0 * hw + 2.0 * hh) / P, 1: (3.0 * hw + 4.0 * hh) / P}
        )
        for i in range(4):
            f_i = corner_fracs[i]
            if ep_shape >= f_i:
                dt = _clamp((ep_shape - f_i) / 0.04) if ep_shape < 0.999 else 1.0
                draw_point_marker(surface, (cpts[i][0], cpts[i][1]), pt_r * min(1.0, 0.6 + 0.4 * dt), col_v)

    def _draw_corner_radius_guide(
        self, frame: _Draw2DFrame, hw: float, hh: float, cr: float,
        ep_extras: float, rot_v: Callable[[float, float], Tuple[float, float]],
    ) -> None:
        """Draws dashed corner-radius vector and optional radius formula at the top-left fillet."""
        t_r = _clamp(ep_extras / 0.35)
        if t_r <= 0 or cr <= 4:
            return
        rcx, rcy = rot_v(-hw + cr, -hh + cr)
        cx_f, cy_f = frame.cx + rcx, frame.cy + rcy
        rpx, rpy = rot_v(-hw + cr - cr * 0.7071, -hh + cr - cr * 0.7071)
        px_f, py_f = frame.cx + rpx, frame.cy + rpy

        r_paint = skia.Paint(
            Color=_parse_color(self.stroke_color or (255, 255, 255), (frame.stroke_a / 255.0) * min(1.0, t_r * 1.5)),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=float(max(1.5, frame.sw * 0.75)),
            AntiAlias=True,
        )
        r_paint.setPathEffect(skia.DashPathEffect.Make([4.0 * frame.sc, 3.0 * frame.sc], 0.0))
        frame.canvas.drawLine(float(cx_f), float(cy_f), float(px_f), float(py_f), r_paint)

        col_cr = (*self.stroke_color, int(frame.stroke_a * t_r)) if self.stroke_color else (255, 255, 255, int(frame.stroke_a * t_r))
        draw_point_marker(frame.surface, (cx_f, cy_f), max(3.0 * frame.sc, frame.sw * 0.9), col_cr)

        if "radius" in self._formulas:
            self._formulas["radius"].scale = frame.sc
            rfw, rfh = self._formulas["radius"].get_width(), self._formulas["radius"].get_height()
            ndx, ndy = rot_v(0.7071, -0.7071)
            lbl_rx, lbl_ry = compute_label_pos(
                (cx_f + px_f) / 2.0, (cy_f + py_f) / 2.0, ndx, ndy, rfw, rfh,
                pt_r=frame.sw, gap=6.0 * frame.sc, sc=frame.sc, shape_size=cr * 2,
            )
            self._blit_formula(frame.surface, "radius", lbl_rx, lbl_ry, frame.sc, frame.stroke_a, alpha_mult=t_r)

    def _render_round_rect_body(
        self, frame: _Draw2DFrame, W: int, H: int, hw: float, hh: float, cr: float, rad: float,
    ) -> None:
        """Internal helper to render round rect body."""
        sweep = 360.0 * frame.stroke_prog
        sweep_angles = (self.start_angle, -sweep if self.clockwise else sweep) if frame.stroke_prog < 0.999 else None
        if self.sheen_factor > 0.0 and self.use_gl and not self.dash_stroke:
            gl2d = get_shared_gl2d_renderer(require=False)
            gl_surf = gl2d.render_sdf(
                width=max(1, W), height=max(1, H), shape_type=1,
                geom_params=(float(hw * 2), float(hh * 2), float(cr), 0.0),
                fill_color=self.fill_color if (frame.has_fill and frame.fill_prog > 0.001) else None,
                fill_alpha=(self._fill_alpha() / 255.0) * frame.fill_prog,
                stroke_color=self.stroke_color,
                stroke_width=float(frame.sw) if self.stroke_width > 0 else 0.0,
                stroke_alpha=(self._stroke_alpha() / 255.0) * (min(1.0, frame.stroke_prog * 10.0) if frame.ep_shape < 0.999 else 1.0),
                background_stroke_color=self.background_stroke_color,
                background_stroke_width=float(self.background_stroke_width * frame.sc),
                background_stroke_alpha=self.background_stroke_opacity * (self.opacity / 255.0),
                gradient=self.gradient, gradient_angle=self.gradient_angle, rotation=rad,
                sweep_angles=sweep_angles, sheen_factor=self.sheen_factor, sheen_direction=self.sheen_direction,
            ) if gl2d is not None else None
            if gl_surf is not None:
                frame.surface.blit(gl_surf, (frame.cx - W * 0.5, frame.cy - H * 0.5))
                return
        self._draw_round_rect_skia(frame, hw, hh, cr)

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the rounded rectangle onto ``surface``."""
        if not self.visible or self.opacity <= 0:
            return
        ep = self._eased()
        if ep <= 0:
            return
        has_extras = bool(self.center_name or self.vertex_names or self.show_diagonals or self.side_names or self.show_corner_radius or self.radius_name)
        if has_extras:
            self._ensure_labels()
        ep_shape, ep_extras = self._split_extras_progress(ep, has_extras)

        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        hw, hh = self.width * sc / 2, self.height * sc / 2
        cr = max(0.0, float(self._safe_radius * sc))
        sw = max(0.5, float(self.stroke_width * sc))
        max_label_dim = max([max(f._bounding_box[2], f._bounding_box[3]) * sc for f in self._formulas.values()] + [100])
        pad = max(int(self.background_stroke_width * sc) + sw, sw) + int(max_label_dim) + 50
        W = H = int(math.hypot(hw, hh) * 2 + pad * 2)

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

        rad = math.radians(self.rotation)
        cos_r, sin_r = math.cos(rad), math.sin(rad)
        rot_v = lambda x, y: (x * cos_r - y * sin_r, x * sin_r + y * cos_r)
        pts = [(cx + rx, cy + ry) for rx, ry in (rot_v(-hw, -hh), rot_v(hw, -hh), rot_v(hw, hh), rot_v(-hw, hh))]
        k_corner = cr * (1.0 - math.sqrt(2.0) / 2.0)
        cpts = [(cx + rx, cy + ry) for rx, ry in (rot_v(-hw + k_corner, -hh + k_corner), rot_v(hw - k_corner, -hh + k_corner), rot_v(hw - k_corner, hh - k_corner), rot_v(-hw + k_corner, hh - k_corner))]

        self._render_round_rect_body(frame, W, H, hw, hh, cr, rad)
        if self.show_vertices:
            self._draw_round_rect_vertex_markers(surface, cpts, hw, hh, sw, sc, frame.stroke_a, ep_shape)
        if ep_extras > 0 and (self.center_name or self.vertex_names or self.show_diagonals or self.side_names):
            if self.show_diagonals:
                _draw_quad_diagonals(self, frame.canvas, pts, sw, frame.stroke_a, ep_extras)
            _draw_quad_annotations(self, surface, (cx, cy, hw, hh), (sc, sw, frame.stroke_a, ep_extras), rot_v, cpts)
        if ep_extras > 0 and (self.show_corner_radius or self.radius_name):
            self._draw_corner_radius_guide(frame, hw, hh, cr, ep_extras, rot_v)

    @staticmethod
    def _build_outline_pts(
        cx: float, cy: float, hw: float, hh: float, cr: float, clockwise: bool = True,
    ) -> List[Tuple[float, float]]:
        """Internal helper to build outline pts."""
        cr = min(cr, hw, hh)
        if cr <= 0:
            pts = [(cx, cy - hh), (cx + hw, cy - hh), (cx + hw, cy + hh), (cx - hw, cy + hh), (cx - hw, cy - hh), (cx, cy - hh)]
            return pts if clockwise else list(reversed(pts))
        pts = [(cx, cy - hh), (cx + hw - cr, cy - hh)]
        for acx, acy, a0, a1 in (
            (cx + hw - cr, cy - hh + cr, 90, 0),
            (cx + hw - cr, cy + hh - cr, 0, -90),
            (cx - hw + cr, cy + hh - cr, -90, -180),
            (cx - hw + cr, cy - hh + cr, 180, 90),
        ):
            for k in range(1, 13):
                rad = math.radians(a0 + (a1 - a0) * k / 12)
                pts.append((acx + cr * math.cos(rad), acy - cr * math.sin(rad)))
            if acx > cx and acy < cy:
                pts.append((cx + hw, cy + hh - cr))
            elif acx > cx and acy > cy:
                pts.append((cx - hw + cr, cy + hh))
            elif acx < cx and acy > cy:
                pts.append((cx - hw, cy - hh + cr))
            else:
                pts.append((cx, cy - hh))
        return pts if clockwise else list(reversed(pts))


class SurroundingRect2D(RoundRect2D):
    """Animated surrounding rectangle encapsulating any Node or bounding box."""

    def __init__(
        self, mobject: Any = None, buff: float = 12.0, corner_radius: float = 8.0,
        color: Optional[Tuple[int, int, int]] = (255, 215, 0),
        stroke_color: Optional[Tuple[int, int, int]] = None,
        stroke_width: float = 3.0, fill: bool = False, **kwargs,
    ):
        """Initialize instance state."""
        super().__init__(
            width=100.0, height=100.0, corner_radius=corner_radius, color=color,
            stroke_color=stroke_color or color or (255, 215, 0), stroke_width=stroke_width, fill=fill, **kwargs,
        )
        self.buff = buff
        if mobject is not None:
            self.surround(mobject, buff=buff)

    def surround(self, mobject: Any, buff: Optional[float] = None) -> "SurroundingRect2D":
        """Surround ``mobject`` with optional padding ``buff``."""
        if buff is not None:
            self.buff = buff
        b = self.buff
        if hasattr(mobject, 'get_bounding_box'):
            box = mobject.get_bounding_box()
            if len(box) != 4:
                x_min, y_min, x_max, y_max = 0.0, 0.0, 100.0, 100.0
            elif box[2] < box[0] or box[3] < box[1] or hasattr(mobject, 'scale_factor'):
                x_min, y_min, x_max, y_max = float(box[0]), float(box[1]), float(box[0]) + float(box[2]), float(box[1]) + float(box[3])
            else:
                x_min, y_min, x_max, y_max = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        else:
            cx, cy = getattr(mobject, 'x', 0.0), getattr(mobject, 'y', 0.0)
            w = mobject.get_width() if hasattr(mobject, 'get_width') else getattr(mobject, 'width', 100.0)
            h = mobject.get_height() if hasattr(mobject, 'get_height') else getattr(mobject, 'height', 100.0)
            x_min, y_min, x_max, y_max = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        self.width, self.height = max(10.0, (x_max - x_min) + 2.0 * b), max(10.0, (y_max - y_min) + 2.0 * b)
        self.x, self.y = (x_min + x_max) / 2.0, (y_min + y_max) / 2.0
        return self

__all__ = ["RoundRect2D", "SurroundingRect2D"]
