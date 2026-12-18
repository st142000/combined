"""
engine/geometry/path_follower.py
Arbitrary Path-Following & Tangential Orientation Subsystem.

Provides broadcast-grade motion path guidance along arbitrary Bézier splines & vector curves:
- Arc-length parameterization for constant-speed navigation
- Automatic tangential orientation with C^1 continuous angular unwrapping
- Centrifugal curvature & banking tilt calculation
- Path trimming & luminous particle tracer strokes
- Context manager for drawing arbitrary graphics locked and oriented to curves
"""

import math
from dataclasses import dataclass
from typing import Tuple, List, Optional, Union, Any
from contextlib import contextmanager
import skia
from engine.core.font import draw_text_on_path
from engine.utils.opts import expose_opts_signature, extract_opts

_TRACE_HEAD_OPT_DEFAULTS = {
    "head_glow": True,
    "head_marker": True,
    "head_radius": 5.0,
}

_PATH_TEXT_STYLE_DEFAULTS = {
    "letter_spacing": 0.0,
    "reverse": False,
    "progress": 1.0,
    "shadow": False,
    "shadow_offset": (2.0, 2.0),
    "shadow_color": (0, 0, 0),
    "shadow_alpha": 0.5,
    "shadow_blur": 0.0,
    "stroke_width": 0.0,
    "stroke_color": (0, 0, 0),
    "stroke_alpha": 1.0,
    "bold": False,
    "italic": False,
}


@dataclass(frozen=True)
class PathSample:
    """Instantaneous spatial sample along a parameterized vector path."""
    x: float            # X coordinate on path
    y: float            # Y coordinate on path
    tan_x: float        # Tangent vector unit X
    tan_y: float        # Tangent vector unit Y
    angle_deg: float    # Forward orientation heading in degrees
    curvature: float    # Rate of angular change (deg/px)
    bank_deg: float     # Centrifugal banking/roll tilt in degrees
    distance: float     # Cumulative arc-length distance
    progress: float     # Normalized travel progress [0.0 - 1.0]

    def pos(self) -> Tuple[float, float]:
        """Returns sampled point coordinates ``(x, y)``."""
        return (self.x, self.y)

    def tangent(self) -> Tuple[float, float]:
        """Returns unit tangent direction ``(tan_x, tan_y)``."""
        return (self.tan_x, self.tan_y)


class PathFollower:
    """
    Parametric Path Follower & Tangential Guidance Controller.

    Takes any arbitrary `skia.Path` or point sequence and computes
    uniform arc-length progression, forward orientation heading,
    banking tilt, and glowing tracer strokes.
    """

    def __init__(
        self,
        path: Union[skia.Path, List[Tuple[float, float]]],
        closed: bool = False,
        auto_orient: bool = True,
        banking: bool = True,
        max_bank_deg: float = 28.0,
    ):
        """Initialize instance state."""
        if isinstance(path, skia.Path):
            self.path = path
        else:
            # Construct Skia path from list of points
            self.path = skia.Path()
            if len(path) > 0:
                self.path.moveTo(float(path[0][0]), float(path[0][1]))
                for pt in path[1:]:
                    self.path.lineTo(float(pt[0]), float(pt[1]))
                if closed:
                    self.path.close()

        self.closed = closed
        self.auto_orient = auto_orient
        self.banking = banking
        self.max_bank_deg = float(max_bank_deg)

        self.pm = skia.PathMeasure(self.path, self.closed)
        self.length = float(self.pm.getLength())

    def sample(self, progress: float) -> PathSample:
        """
        Samples the path at normalized progression progress in [0.0 - 1.0].
        Computes position, tangent heading, curvature, and bank angle.
        """
        p = max(0.0, min(1.0, float(progress)))
        dist = p * self.length

        if self.length < 1e-4:
            return PathSample(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, p)

        res = self.pm.getPosTan(dist)
        if res is None:
            return PathSample(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, dist, p)

        pos, tan = res
        x, y = float(pos.x()), float(pos.y())
        tx, ty = float(tan.x()), float(tan.y())

        raw_angle_deg = math.degrees(math.atan2(ty, tx))
        angle_deg = raw_angle_deg if self.auto_orient else 0.0

        # Compute curvature and banking tilt
        curv = 0.0
        bank_deg = 0.0
        if self.banking and self.length > 5.0:
            delta_d = min(8.0, self.length * 0.03)
            d_next = min(self.length, dist + delta_d)
            if d_next > dist:
                res_next = self.pm.getPosTan(d_next)
                if res_next is not None:
                    _, tan_next = res_next
                    ang_next = math.degrees(math.atan2(float(tan_next.y()), float(tan_next.x())))
                    # Unwrapped angular difference
                    diff = ((ang_next - raw_angle_deg + 180.0) % 360.0) - 180.0
                    curv = diff / (d_next - dist)
                    # Natural banking roll: bank proportional to curvature
                    bank_deg = max(-self.max_bank_deg, min(self.max_bank_deg, curv * 65.0))
            else:
                d_prev = max(0.0, dist - delta_d)
                if d_prev < dist:
                    res_prev = self.pm.getPosTan(d_prev)
                    if res_prev is not None:
                        _, tan_prev = res_prev
                        ang_prev = math.degrees(math.atan2(float(tan_prev.y()), float(tan_prev.x())))
                        diff = ((raw_angle_deg - ang_prev + 180.0) % 360.0) - 180.0
                        curv = diff / (dist - d_prev)
                        bank_deg = max(-self.max_bank_deg, min(self.max_bank_deg, curv * 65.0))

        return PathSample(
            x=x,
            y=y,
            tan_x=tx,
            tan_y=ty,
            angle_deg=angle_deg,
            curvature=curv,
            bank_deg=bank_deg,
            distance=dist,
            progress=p,
        )

    def get_subpath(self, start_progress: float = 0.0, end_progress: float = 1.0) -> skia.Path:
        """
        Extracts a trimmed segment of the path between start and end progression.
        """
        p0 = max(0.0, min(1.0, float(start_progress)))
        p1 = max(0.0, min(1.0, float(end_progress)))
        if p1 < p0:
            p0, p1 = p1, p0

        d0 = p0 * self.length
        d1 = p1 * self.length

        sub = skia.Path()
        if d1 > d0 + 1e-4:
            self.pm.getSegment(d0, d1, sub, startWithMoveTo=True)
        return sub

    @contextmanager
    def apply_transform(
        self,
        canvas: skia.Canvas,
        progress: float,
        offset: Tuple[float, float] = (0.0, 0.0),
        scale: float = 1.0,
        include_bank: bool = True,
    ):
        """
        Context manager applying coordinate translation, rotation, and banking
        to canvas at the given path progress.
        """
        sample = self.sample(progress)
        canvas.save()
        canvas.translate(sample.x + offset[0], sample.y + offset[1])

        if self.auto_orient and abs(sample.angle_deg) > 0.01:
            canvas.rotate(sample.angle_deg)

        if include_bank and self.banking and abs(sample.bank_deg) > 0.01:
            # Banking represented as subtle vertical shear and perspective scaling
            rad = math.radians(sample.bank_deg)
            cos_b = max(0.6, math.cos(rad))
            canvas.scale(1.0, cos_b)

        if abs(scale - 1.0) > 0.001:
            canvas.scale(scale, scale)

        try:
            yield sample
        finally:
            canvas.restore()

    @staticmethod
    def _draw_tracer_wake(sk_canvas, trail_path: skia.Path, rf: float, gf: float, bf: float, eff_a: float, width: float):
        """Internal helper to draw tracer wake."""
        if trail_path.isEmpty():
            return
        sk_canvas.drawPath(trail_path, skia.Paint(
            Color4f=skia.Color4f(rf, gf, bf, 0.35 * eff_a),
            Style=skia.Paint.kStroke_Style, StrokeWidth=width * 2.5,
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 3.5), AntiAlias=True,
        ))
        sk_canvas.drawPath(trail_path, skia.Paint(
            Color4f=skia.Color4f(rf, gf, bf, 0.90 * eff_a),
            Style=skia.Paint.kStroke_Style, StrokeWidth=width, AntiAlias=True,
        ))

    @staticmethod
    def _draw_tracer_head(sk_canvas, hx: float, hy: float, rf: float, gf: float, bf: float,
                          eff_a: float, head_radius: float, head_glow: bool):
        """Internal helper to draw tracer head."""
        if head_glow:
            sk_canvas.drawCircle(hx, hy, head_radius * 2.2, skia.Paint(
                Color4f=skia.Color4f(rf, gf, bf, 0.22 * eff_a),
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, head_radius * 2.8), AntiAlias=True,
            ))
            sk_canvas.drawCircle(hx, hy, head_radius * 1.3, skia.Paint(
                Color4f=skia.Color4f(rf, gf, bf, 0.50 * eff_a),
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, head_radius * 1.2), AntiAlias=True,
            ))
        sk_canvas.drawCircle(hx, hy, head_radius, skia.Paint(Color4f=skia.Color4f(rf, gf, bf, 0.95 * eff_a), AntiAlias=True))
        sk_canvas.drawCircle(hx, hy, head_radius * 0.45, skia.Paint(Color4f=skia.Color4f(1.0, 1.0, 1.0, 0.90 * eff_a), AntiAlias=True))

    @staticmethod
    def _draw_tracer_chevron(sk_canvas, hx: float, hy: float, angle_deg: float, head_radius: float, eff_a: float):
        """Internal helper to draw tracer chevron."""
        sk_canvas.save()
        sk_canvas.translate(hx, hy)
        sk_canvas.rotate(angle_deg)
        chevron = skia.Path()
        ch_sz = head_radius * 1.5
        chevron.moveTo(ch_sz, 0.0)
        chevron.lineTo(-ch_sz * 0.7, -ch_sz * 0.7)
        chevron.lineTo(-ch_sz * 0.3, 0.0)
        chevron.lineTo(-ch_sz * 0.7, ch_sz * 0.7)
        chevron.close()
        sk_canvas.drawPath(chevron, skia.Paint(Color4f=skia.Color4f(1.0, 1.0, 1.0, 0.90 * eff_a), AntiAlias=True))
        sk_canvas.restore()

    def draw_tracer(
        self,
        canvas: skia.Canvas,
        progress: float,
        trail_length: float = 160.0,
        color: Union[str, Tuple[int, int, int]] = (56, 189, 248),
        width: float = 3.0,
        alpha: float = 1.0,
        **head_opts: Any,
    ) -> None:
        """Renders an animated glowing comet path tracer with head particle and decaying wake.

        Optional keyword flags: `head_glow`, `head_marker`, `head_radius`.
        """
        st = extract_opts(head_opts, _TRACE_HEAD_OPT_DEFAULTS, "PathFollower.draw_tracer")
        head_glow = bool(st["head_glow"])
        head_marker = bool(st["head_marker"])
        head_radius = float(st["head_radius"])
        sk_canvas = canvas.canvas if hasattr(canvas, "canvas") else canvas
        eff_a = max(0.0, min(1.0, float(alpha)))
        p = max(0.0, min(1.0, float(progress)))
        if eff_a < 0.005 or p < 0.001 or self.length < 1e-3:
            return

        if isinstance(color, str):
            c_rgb = (56, 189, 248) if color.lower() == "cyan" else (234, 179, 8)
        else:
            c_rgb = (int(color[0]), int(color[1]), int(color[2]))
        rf, gf, bf = c_rgb[0] / 255.0, c_rgb[1] / 255.0, c_rgb[2] / 255.0

        start_p = max(0.0, p * self.length - float(trail_length)) / self.length
        self._draw_tracer_wake(sk_canvas, self.get_subpath(start_p, p), rf, gf, bf, eff_a, width)

        head = self.sample(p)
        self._draw_tracer_head(sk_canvas, head.x, head.y, rf, gf, bf, eff_a, head_radius, head_glow)
        if head_marker and self.auto_orient:
            self._draw_tracer_chevron(sk_canvas, head.x, head.y, head.angle_deg, head_radius, eff_a)

    def draw_text(
        self,
        canvas: skia.Canvas,
        text: str,
        font: Optional[Any] = "Inter",
        size: Union[int, float] = 24,
        align: str = "left",
        offset: float = 0.0,
        v_offset: float = 0.0,
        color: Any = (255, 255, 255),
        alpha: float = 1.0,
        **style_opts: Any,
    ) -> float:
        """Draws curved typography directly along this path.

        Optional keyword styles: `letter_spacing`, `reverse`, `progress`, `shadow`,
        `shadow_offset`, `shadow_color`, `shadow_alpha`, `shadow_blur`,
        `stroke_width`, `stroke_color`, `stroke_alpha`, `bold`, `italic`.
        """
        sk_canvas = canvas.canvas if hasattr(canvas, "canvas") else canvas
        st = extract_opts(style_opts, _PATH_TEXT_STYLE_DEFAULTS, "PathFollower.draw_text")
        return draw_text_on_path(
            canvas=sk_canvas,
            text=text,
            path=self.path,
            font=font,
            size=size,
            align=align,
            offset=offset,
            v_offset=v_offset,
            color=color,
            alpha=alpha,
            **st,
        )

    expose_opts_signature(draw_tracer, _TRACE_HEAD_OPT_DEFAULTS)
    expose_opts_signature(draw_text, _PATH_TEXT_STYLE_DEFAULTS)


# ─────────────────────────────────────────────────────────────────────────────
# CONVENIENCE PATH BUILDERS
# ─────────────────────────────────────────────────────────────────────────────

def create_arc_path(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    arc_height: float = 60.0,
) -> skia.Path:
    """
    Constructs a smooth quadratic Bézier arc between two points with peak arc_height.
    """
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])

    mid_x = (x1 + x2) * 0.5
    mid_y = (y1 + y2) * 0.5
    dx = x2 - x1
    dy = y2 - y1
    dist = math.sqrt(dx * dx + dy * dy)

    # Perpendicular unit normal
    if dist > 1e-4:
        nx = -dy / dist
        ny = dx / dist
    else:
        nx, ny = 0.0, -1.0

    ctrl_x = mid_x + nx * float(arc_height)
    ctrl_y = mid_y + ny * float(arc_height)

    path = skia.Path()
    path.moveTo(x1, y1)
    path.quadTo(ctrl_x, ctrl_y, x2, y2)
    return path


def create_catmull_rom_path(
    points: List[Tuple[float, float]],
    closed: bool = False,
    tension: float = 0.5,
) -> skia.Path:
    """
    Constructs a smooth C^1 continuous Catmull-Rom spline path passing through all points.
    """
    path = skia.Path()
    n = len(points)
    if n == 0:
        return path
    if n == 1:
        path.moveTo(float(points[0][0]), float(points[0][1]))
        return path
    if n == 2:
        path.moveTo(float(points[0][0]), float(points[0][1]))
        path.lineTo(float(points[1][0]), float(points[1][1]))
        return path

    pts = [list(pt) for pt in points]
    if closed:
        pts = [pts[-1]] + pts + [pts[0], pts[1]]
    else:
        pts = [pts[0]] + pts + [pts[-1]]

    path.moveTo(float(pts[1][0]), float(pts[1][1]))
    alpha = (1.0 - tension) * 0.5

    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        c1x = p1[0] + (p2[0] - p0[0]) * alpha
        c1y = p1[1] + (p2[1] - p0[1]) * alpha
        c2x = p2[0] - (p3[0] - p1[0]) * alpha
        c2y = p2[1] - (p3[1] - p1[1]) * alpha
        path.cubicTo(c1x, c1y, c2x, c2y, p2[0], p2[1])

    if closed:
        path.close()
    return path


def create_circle_path(
    center: Tuple[float, float],
    radius: float,
    start_angle_deg: float = 0.0,
    sweep_angle_deg: float = 360.0,
) -> skia.Path:
    """
    Constructs a circular or elliptical arc path for radial text, circular emblems,
    badges, compass roses, and circular orbital trajectories.
    """
    cx, cy = float(center[0]), float(center[1])
    r = float(radius)
    rect = skia.Rect.MakeXYWH(cx - r, cy - r, 2.0 * r, 2.0 * r)
    path = skia.Path()
    path.addArc(rect, float(start_angle_deg), float(sweep_angle_deg))
    return path


__all__ = [
    "PathSample",
    "PathFollower",
    "create_arc_path",
    "create_catmull_rom_path",
    "create_circle_path",
]

