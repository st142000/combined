"""
Shared 2D Geometric Math, Label Placement, and Draw-Frame Helpers.
"""

from dataclasses import dataclass
import math
from typing import Any, List, Optional, Sequence, Tuple
import skia

from engine.core import Surface, _parse_color
from engine.utils.math import clamp as _clamp


@dataclass(slots=True)
class _Draw2DFrame:
    """Per-frame resolved screen geometry and stroke/fill animation progress for 2D primitives."""

    surface: Surface
    canvas: Any
    cx: float
    cy: float
    sc: float
    sw: float
    stroke_prog: float
    fill_prog: float
    ep_shape: float
    has_fill: bool
    fill_a: int
    stroke_a: int


def _alpha(base: int, opacity_factor: float) -> int:
    """Internal helper to alpha."""
    return int(_clamp(base * opacity_factor, 0, 255))


def resolve_corner_point(
    corners: Sequence[Tuple[float, float]],
    direction: Any = "UR",
    fallback: Tuple[float, float] = (0.0, 0.0),
) -> Tuple[float, float]:
    """Resolves UL/UR/DR/DL string aliases or 2D direction vectors to one of [UL, UR, DR, DL]."""
    if len(corners) < 4:
        return fallback
    if isinstance(direction, (tuple, list)) and len(direction) >= 2:
        dx, dy = float(direction[0]), float(direction[1])
        if dx >= 0 and dy >= 0:
            return corners[1]
        if dx < 0 and dy >= 0:
            return corners[0]
        if dx >= 0 and dy < 0:
            return corners[2]
        return corners[3]
    d = str(direction).upper().replace('_', '').replace('+', '')
    if d in ("UL", "TOPLEFT", "TL", "UPLEFT"):
        return corners[0]
    if d in ("UR", "TOPRIGHT", "TR", "UPRIGHT"):
        return corners[1]
    if d in ("DR", "BOTTOMRIGHT", "BR", "DOWNRIGHT"):
        return corners[2]
    if d in ("DL", "BOTTOMLEFT", "BL", "DOWNLEFT"):
        return corners[3]
    return fallback


def _arc_points(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    start_deg: float,
    end_deg: float,
    steps: int = 120,
) -> List[Tuple[float, float]]:
    """Sample points along an elliptical arc (rx==ry -> circle)."""
    pts = []
    s_rad = math.radians(start_deg)
    e_rad = math.radians(end_deg)
    span = e_rad - s_rad
    for i in range(steps + 1):
        t = i / steps
        ang = s_rad + span * t
        pts.append((cx + rx * math.cos(ang), cy - ry * math.sin(ang)))
    return pts


def _math_label(lbl: Optional[str]) -> Optional[str]:
    """Ensures labels containing math syntax like underscores, carats, or TeX escapes are enclosed in $...$."""
    if not lbl:
        return lbl
    s = str(lbl)
    if not s.startswith('$') and ('_' in s or '^' in s or '\\' in s):
        return f"${s}$"
    return s


def compute_edge_label_angle_deg(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """
    Returns upright screen-space rotation angle in ``[-90.0, 90.0)`` degrees
    parallel to edge ``p1 -> p2`` so side labels stay aligned with the side
    and never render upside down.
    """
    dx, dy = float(p2[0] - p1[0]), float(p2[1] - p1[1])
    if math.hypot(dx, dy) < 1e-6:
        return 0.0
    ang = math.degrees(math.atan2(dy, dx))
    if ang >= 90.0:
        ang -= 180.0
    elif ang < -90.0:
        ang += 180.0
    if abs(ang - 90.0) < 1e-4:
        ang = -90.0
    return ang


def compute_label_pos(
    px: float,
    py: float,
    dx: float,
    dy: float,
    fw: float,
    fh: float,
    pt_r: float = 0.0,
    gap: Optional[float] = None,
    sc: float = 1.0,
    shape_size: Optional[float] = None,
    rotation_deg: float = 0.0,
) -> Tuple[float, float]:
    """
    Computes the exact center (lx, ly) to place an Formula label of size (fw, fh)
    so that its bounding box border is separated from a point dot / stroke boundary
    at (px, py) using exact ray-box clearance (accounting for optional ``rotation_deg``).
    """
    mag = math.hypot(dx, dy)
    ux, uy = (dx / mag, dy / mag) if mag > 1e-6 else (0.0, -1.0)
    if abs(rotation_deg) > 1e-4:
        rad = math.radians(rotation_deg)
        cos_r, sin_r = math.cos(rad), math.sin(rad)
        ax = abs(ux * cos_r + uy * sin_r)
        ay = abs(-ux * sin_r + uy * cos_r)
    else:
        ax, ay = abs(ux), abs(uy)
    if ax < 1e-5:
        d_box = fh / 2.0
    elif ay < 1e-5:
        d_box = fw / 2.0
    else:
        d_box = min((fw / 2.0) / ax, (fh / 2.0) / ay)

    eff_fh = max(fh, 18.0 * sc)
    prop_gap = max(12.0 * sc, eff_fh * 0.42 + pt_r * 0.18)

    if shape_size is not None and shape_size > 0:
        ref_size = 140.0 * sc
        if shape_size > ref_size:
            size_factor = min(1.6, 1.0 + 0.25 * math.log2(shape_size / ref_size + 0.5))
            prop_gap *= max(1.0, size_factor)

    effective_gap = max(gap, prop_gap) if gap is not None else prop_gap
    dist = pt_r + effective_gap + d_box
    return (px + ux * dist, py + uy * dist)


def compute_polygon_area(poly: Sequence[Tuple[float, float]]) -> float:
    """Computes signed area of a 2D polygon. Positive indicates clockwise winding in screen coordinates."""
    n = len(poly)
    if n < 3:
        return 0.0
    return 0.5 * sum(poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1] for i in range(n))


def polygon_point_from_proportion(vertices: Sequence[Tuple[float, float]], alpha: float) -> Tuple[float, float]:
    """Interpolates a point along the closed polygon boundary at proportion alpha in [0, 1]."""
    if not vertices:
        return (0.0, 0.0)
    n = len(vertices)
    if n == 1:
        return (float(vertices[0][0]), float(vertices[0][1]))
    p = _clamp(alpha)
    if p >= 0.999999:
        return (float(vertices[0][0]), float(vertices[0][1]))

    lens = []
    tot = 0.0
    for i in range(n):
        p0, p1 = vertices[i], vertices[(i + 1) % n]
        l = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        lens.append(l)
        tot += l

    if tot <= 1e-6:
        return (float(vertices[0][0]), float(vertices[0][1]))

    target = p * tot
    acc = 0.0
    for i in range(n):
        l = lens[i]
        if acc + l >= target or i == n - 1:
            frac = (target - acc) / l if l > 0 else 0.0
            p0, p1 = vertices[i], vertices[(i + 1) % n]
            return (p0[0] + (p1[0] - p0[0]) * frac, p0[1] + (p1[1] - p0[1]) * frac)
        acc += l
    return (float(vertices[0][0]), float(vertices[0][1]))


def compute_outward_bisector(poly: Sequence[Tuple[float, float]], i: int) -> Tuple[float, float]:
    """Computes the exact outward angle bisector unit vector at polygon vertex poly[i]."""
    n = len(poly)
    p_prev, p_curr, p_next = poly[(i - 1) % n], poly[i], poly[(i + 1) % n]
    v1x, v1y = p_prev[0] - p_curr[0], p_prev[1] - p_curr[1]
    v2x, v2y = p_next[0] - p_curr[0], p_next[1] - p_curr[1]
    l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
    if l1 < 1e-6 or l2 < 1e-6:
        return (0.0, -1.0)
    u1x, u1y = v1x / l1, v1y / l1
    u2x, u2y = v2x / l2, v2y / l2

    bx, by = u1x + u2x, u1y + u2y
    blen = math.hypot(bx, by)
    if blen < 1e-4:
        return (-u2y, u2x)
    nbx, nby = bx / blen, by / blen

    area = compute_polygon_area(poly)
    cross = -(u1x * u2y - u1y * u2x)
    is_convex = (cross * area >= 0) if abs(area) > 1e-6 else True
    return (-nbx, -nby) if is_convex else (nbx, nby)


def get_outward_edge_normal(p1: Tuple[float, float], p2: Tuple[float, float], area: float = 1.0) -> Tuple[float, float]:
    """Computes unit normal pointing strictly outward from the directed edge p1 -> p2."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    l = math.hypot(dx, dy)
    if l < 1e-6:
        return (0.0, -1.0)
    return (dy / l, -dx / l) if area >= 0 else (-dy / l, dx / l)


def draw_point_marker(
    surface: Surface,
    pos: Tuple[float, float],
    radius: float,
    color: Tuple[int, int, int, int],
    inner_color: Optional[Tuple[int, int, int, int]] = None,
) -> None:
    """Draws a crisp geometric point marker at float coordinates with proper alpha compositing."""
    if len(color) >= 4 and color[3] <= 0:
        return
    ir = max(3.0, float(radius))
    surface.draw_circle(pos[0], pos[1], ir, color=color)
    if inner_color and ir >= 5.0 and (len(inner_color) < 4 or inner_color[3] > 0):
        surface.draw_circle(pos[0], pos[1], max(2.0, ir - 2.0), color=inner_color)


def clamp_arc_sweep(sweep_deg: float) -> float:
    """Clamp full-turn sweeps below 360 deg so ``skia.Path.arcTo`` does not reduce them mod 360 to 0."""
    val = float(sweep_deg)
    return math.copysign(359.999, val) if abs(val) >= 360.0 else val


def sector_point_from_proportion(
    center: Tuple[float, float],
    r_out: float,
    r_in: float,
    eff_start: float,
    total_span: float,
    alpha: float,
) -> Tuple[float, float]:
    """Sample a boundary point along a circular or annular sector perimeter for ``alpha`` in [0, 1]."""
    p = _clamp(alpha)
    cx, cy = center
    rad_span = abs(math.radians(total_span))
    end_deg = eff_start + total_span
    a0, a1 = math.radians(eff_start), math.radians(end_deg)
    if r_in <= 0:
        total_len = max(1e-5, 2.0 * r_out + r_out * rad_span)
        f1, f2 = r_out / total_len, (r_out * rad_span) / total_len
        if f1 > 0 and p <= f1:
            u = p / f1
            return (cx + u * r_out * math.cos(a0), cy - u * r_out * math.sin(a0))
        if f2 > 0 and p <= f1 + f2:
            r_ang = math.radians(eff_start + total_span * ((p - f1) / f2))
            return (cx + r_out * math.cos(r_ang), cy - r_out * math.sin(r_ang))
        u = (p - (f1 + f2)) / max(1e-9, 1.0 - (f1 + f2))
        return (cx + (1.0 - u) * r_out * math.cos(a1), cy - (1.0 - u) * r_out * math.sin(a1))

    dr = r_out - r_in
    l2, l4 = r_out * rad_span, r_in * rad_span
    total_len = max(1e-5, dr + l2 + dr + l4)
    f1, f2, f3 = dr / total_len, l2 / total_len, dr / total_len
    if f1 > 0 and p <= f1:
        rc = r_in + (p / f1) * dr
        return (cx + rc * math.cos(a0), cy - rc * math.sin(a0))
    if f2 > 0 and p <= f1 + f2:
        r_ang = math.radians(eff_start + total_span * ((p - f1) / f2))
        return (cx + r_out * math.cos(r_ang), cy - r_out * math.sin(r_ang))
    if f3 > 0 and p <= f1 + f2 + f3:
        rc = r_out - ((p - (f1 + f2)) / f3) * dr
        return (cx + rc * math.cos(a1), cy - rc * math.sin(a1))
    r_ang = math.radians(end_deg - total_span * ((p - (f1 + f2 + f3)) / max(1e-9, 1.0 - (f1 + f2 + f3))))
    return (cx + r_in * math.cos(r_ang), cy - r_in * math.sin(r_ang))


def resolve_right_angle_size(
    min_leg_px: float,
    sc: float,
    override: Optional[float] = None,
) -> float:
    """Computes a shape-proportional, resolution-scaled 90° square size in screen pixels."""
    leg = max(0.0, float(min_leg_px))
    scale_px = max(1e-3, float(sc))
    if leg <= 1.0:
        return 0.0
    if override is not None:
        return min(leg * 0.45, max(1.0, float(override) * scale_px))
    return min(leg * 0.34, min(42.0 * scale_px, max(6.0 * scale_px, leg * 0.13)))


def resolve_interior_angle_radius(
    min_edge_px: float,
    angle_deg: float,
    sc: float,
    override: Optional[float] = None,
    max_opp_dist: Optional[float] = None,
) -> float:
    """Computes a shape-proportional interior angle arc radius safe against edge and opposite-wall collisions."""
    edge = max(0.0, float(min_edge_px))
    scale_px = max(1e-3, float(sc))
    if edge <= 1.0:
        return 0.0
    if override is not None:
        r_val = min(edge * 0.48, max(1.0, float(override) * scale_px))
    else:
        angle_factor = _clamp(60.0 / max(22.0, abs(float(angle_deg))), 0.85, 1.35)
        prop_r = edge * 0.15 * angle_factor
        r_val = min(edge * 0.34, min(48.0 * scale_px, max(6.0 * scale_px, prop_r)))
    if max_opp_dist is not None and max_opp_dist > 1e-4:
        r_val = min(r_val, float(max_opp_dist) * 0.72)
    return max(0.0, r_val)


def polygon_interior_arc_span(
    p_vertex: Tuple[float, float],
    p_prev: Tuple[float, float],
    p_next: Tuple[float, float],
    signed_area: Optional[float] = None,
) -> Tuple[float, float, float, float]:
    """Returns winding-aware interior (start_deg, end_deg, len_prev, len_next) at ``p_vertex``."""
    dx_prev, dy_prev = p_prev[0] - p_vertex[0], p_prev[1] - p_vertex[1]
    dx_next, dy_next = p_next[0] - p_vertex[0], p_next[1] - p_vertex[1]
    len1 = math.hypot(dx_prev, dy_prev)
    len2 = math.hypot(dx_next, dy_next)
    ang_prev = math.degrees(math.atan2(-dy_prev, dx_prev)) % 360.0
    ang_next = math.degrees(math.atan2(-dy_next, dx_next)) % 360.0
    if signed_area is None:
        # Fallback to shortest convex interior span for isolated 3-point corners.
        diff = (ang_next - ang_prev) % 360.0
        if diff <= 180.0:
            return ang_prev, ang_prev + diff, len1, len2
        return ang_next, ang_next + (360.0 - diff), len1, len2
    # In screen coords (y-down), positive shoelace area = CW winding -> interior sweeps CCW from ang_prev to ang_next.
    if signed_area >= 0.0:
        span = (ang_next - ang_prev) % 360.0
        start_ang = ang_prev
    else:
        span = (ang_prev - ang_next) % 360.0
        start_ang = ang_next
    return start_ang, start_ang + span, len1, len2


def _min_nonadjacent_edge_clearance(poly: Sequence[Tuple[float, float]], i: int) -> Optional[float]:
    """Computes minimum perpendicular clearance from vertex ``poly[i]`` to all non-adjacent polygon edges."""
    n = len(poly)
    if n < 3:
        return None
    px, py = poly[i]
    best: Optional[float] = None
    for j in range(n):
        if j == i or (j + 1) % n == i:
            continue
        ax, ay = poly[j]
        bx, by = poly[(j + 1) % n]
        vx, vy = bx - ax, by - ay
        len_sq = vx * vx + vy * vy
        if len_sq <= 1e-6:
            d = math.hypot(px - ax, py - ay)
        else:
            t = _clamp(((px - ax) * vx + (py - ay) * vy) / len_sq, 0.0, 1.0)
            proj_x, proj_y = ax + vx * t, ay + vy * t
            d = math.hypot(px - proj_x, py - proj_y)
        best = d if best is None else min(best, d)
    return best


def draw_right_angle_square_at_vertex(
    sk_canvas: Any,
    vertex: Tuple[float, float],
    arm1: Tuple[float, float],
    arm2: Tuple[float, float],
    size: float,
    sw: float,
    color_rgba: Tuple[int, int, int, int],
    *,
    t_draw: float = 1.0,
    style: str = "square",
) -> None:
    """Draws a proportional 90° right-angle square (or optional quarter arc) cleanly at ``vertex``."""
    t_c = _clamp(t_draw)
    if t_c <= 0.0 or size <= 1.0:
        return
    u1x, u1y = arm1[0] - vertex[0], arm1[1] - vertex[1]
    u2x, u2y = arm2[0] - vertex[0], arm2[1] - vertex[1]
    m1, m2 = math.hypot(u1x, u1y), math.hypot(u2x, u2y)
    if m1 < 1e-3 or m2 < 1e-3:
        return
    u1x, u1y = u1x / m1, u1y / m1
    u2x, u2y = u2x / m2, u2y / m2

    stroke_w = max(1.2, float(sw) * 0.68)
    paint_ra = skia.Paint(
        Color=skia.ColorSetARGB(int(color_rgba[3]), int(color_rgba[0]), int(color_rgba[1]), int(color_rgba[2])),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=stroke_w,
        AntiAlias=True,
        StrokeCap=skia.Paint.kRound_Cap if style == "arc" else skia.Paint.kSquare_Cap,
        StrokeJoin=skia.Paint.kRound_Join if style == "arc" else skia.Paint.kMiter_Join,
        StrokeMiter=14.0,
    )
    if style == "arc":
        ang1 = math.degrees(math.atan2(-u1y, u1x)) % 360.0
        ang2 = math.degrees(math.atan2(-u2y, u2x)) % 360.0
        diff = (ang2 - ang1) % 360.0
        start_a = ang1 if diff <= 180.0 else ang2
        span_a = diff if diff <= 180.0 else (360.0 - diff)
        rect_arc = skia.Rect.MakeXYWH(
            float(vertex[0] - size), float(vertex[1] - size),
            float(2.0 * size), float(2.0 * size),
        )
        sk_canvas.drawArc(rect_arc, float(-start_a), float(-span_a * t_c), False, paint_ra)
        return

    p0 = (vertex[0] + u1x * size, vertex[1] + u1y * size)
    corner = (vertex[0] + (u1x + u2x) * size, vertex[1] + (u1y + u2y) * size)
    p2 = (vertex[0] + u2x * size, vertex[1] + u2y * size)
    path_ra = skia.Path()
    path_ra.moveTo(float(p0[0]), float(p0[1]))
    if t_c <= 0.5:
        u = t_c * 2.0
        path_ra.lineTo(float(p0[0] + (corner[0] - p0[0]) * u), float(p0[1] + (corner[1] - p0[1]) * u))
    elif t_c < 0.999:
        u = (t_c - 0.5) * 2.0
        path_ra.lineTo(float(corner[0]), float(corner[1]))
        path_ra.lineTo(float(corner[0] + (p2[0] - corner[0]) * u), float(corner[1] + (p2[1] - corner[1]) * u))
    else:
        path_ra.lineTo(float(corner[0]), float(corner[1]))
        path_ra.lineTo(float(p2[0]), float(p2[1]))
    sk_canvas.drawPath(path_ra, paint_ra)


def draw_polygon_angle_indicators(
    shape: Any,
    surface: Surface,
    sk_canvas: Any,
    poly: Sequence[Tuple[float, float]],
    style: Tuple[float, float, int, float, float],
    *,
    draw_labels: Optional[bool] = None,
) -> None:
    """Draws shape-proportional interior angle arcs, 90° right-angle squares, and optional degree labels."""
    from engine.typesetting import Formula

    n = len(poly)
    if n < 3:
        return
    sw, sc, stroke_a, ep_extras, shape_size = style
    if stroke_a <= 0 or ep_extras <= 0:
        return

    show_labels = bool(getattr(shape, "show_angle_labels", True)) if draw_labels is None else bool(draw_labels)
    col_rgb = tuple(shape.stroke_color[:3]) if getattr(shape, "stroke_color", None) else (255, 255, 255)
    ra_style = str(getattr(shape, "right_angle_style", "square"))
    size_override = getattr(shape, "angle_radius", None)
    ra_override = getattr(shape, "right_angle_size", None)
    area = compute_polygon_area(poly)
    placed_centers: List[Tuple[float, float]] = []
    angle_cache = getattr(shape, "_angle_deg_cache", None)
    if angle_cache is None:
        angle_cache = {}
        shape._angle_deg_cache = angle_cache

    start_frac = 0.0 if n != 3 else 0.35
    stagger = 0.12 if n <= 4 else min(0.10, 0.45 / float(n))
    dur = 0.25 if n <= 4 else 0.22

    for i in range(n):
        t_a = _clamp((ep_extras - (start_frac + i * stagger)) / dur)
        if t_a <= 0.0:
            continue
        p1, p2, p3 = poly[(i - 1) % n], poly[i], poly[(i + 1) % n]
        start_ang, end_ang, len1, len2 = polygon_interior_arc_span(p2, p1, p3, signed_area=area)
        angle_deg = max(0.0, float(end_ang - start_ang))
        min_edge = min(len1, len2)
        if min_edge <= 1.0 or angle_deg <= 0.05:
            continue
        max_opp = _min_nonadjacent_edge_clearance(poly, i)

        t_arc_draw = min(1.0, t_a / 0.65)
        is_right = abs(angle_deg - 90.0) < 0.25 and ra_style != "arc"
        alpha_draw = int(_clamp(stroke_a * min(1.0, t_arc_draw * 1.5), 0, 255))
        if is_right:
            ra_sz = resolve_right_angle_size(min_edge, sc, ra_override if ra_override is not None else size_override)
            if max_opp is not None and max_opp > 1e-4:
                ra_sz = min(ra_sz, max_opp * 0.50)
            draw_right_angle_square_at_vertex(
                sk_canvas, p2, p1, p3, ra_sz, sw,
                (col_rgb[0], col_rgb[1], col_rgb[2], alpha_draw),
                t_draw=t_arc_draw, style=ra_style,
            )
            anchor_r = ra_sz * 1.4142
        else:
            anchor_r = resolve_interior_angle_radius(
                min_edge, angle_deg, sc, override=size_override, max_opp_dist=max_opp,
            )
            sweep_deg = float(angle_deg * t_arc_draw)
            if t_arc_draw > 0.0 and sweep_deg > 0.001 and anchor_r > 1.0:
                rect_arc = skia.Rect.MakeXYWH(
                    float(p2[0] - anchor_r), float(p2[1] - anchor_r),
                    float(2.0 * anchor_r), float(2.0 * anchor_r),
                )
                arc_paint = skia.Paint(
                    Color=_parse_color(col_rgb, (stroke_a / 255.0) * min(1.0, t_arc_draw * 1.5)),
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=max(1.2, float(sw) * 0.68),
                    AntiAlias=True,
                    StrokeCap=skia.Paint.kRound_Cap,
                )
                sk_canvas.drawArc(rect_arc, float(-start_ang), float(-sweep_deg), False, arc_paint)

        if not show_labels:
            continue
        t_al = _clamp((t_a - 0.65) / 0.35)
        if t_al <= 0.0:
            continue
        round_deg = int(round(angle_deg))
        key = f"angle_{i}"
        if key not in shape._formulas or angle_cache.get(i) != round_deg:
            min_edge_unscaled = min_edge / sc if sc > 0 else min_edge
            explicit_fs = getattr(shape, "angle_font_size", None)
            a_fs = explicit_fs if explicit_fs is not None else max(18, min(30, int(min_edge_unscaled * 0.14)))
            shape._formulas[key] = Formula(f"${round_deg}^\\circ$", font_size=a_fs, color=col_rgb)
            angle_cache[i] = round_deg
        shape._formulas[key].scale = sc
        fw, fh = shape._formulas[key].get_width(), shape._formulas[key].get_height()

        mid_ang = math.radians((start_ang + end_ang) / 2.0)
        dx_l, dy_l = math.cos(mid_ang), -math.sin(mid_ang)
        lw_arc = max(1.2, float(sw) * 0.68)
        lx_lbl, ly_lbl = compute_label_pos(
            p2[0] + dx_l * anchor_r, p2[1] + dy_l * anchor_r, dx_l, dy_l, fw, fh,
            pt_r=lw_arc * 0.5, sc=sc, shape_size=shape_size,
        )
        if 0.0 < angle_deg < 179.0:
            sin_ha = math.sin(math.radians(angle_deg * 0.5))
            if sin_ha > 0.05:
                req_corner_dist = ((max(fw, fh) * 0.5) + 6.0 * sc) / sin_ha
                if req_corner_dist > math.hypot(lx_lbl - p2[0], ly_lbl - p2[1]):
                    lx_lbl, ly_lbl = p2[0] + dx_l * req_corner_dist, p2[1] + dy_l * req_corner_dist
        # Skip interior numeric degree text when the corner/shape is too tight to fit without overlapping
        vx_l, vy_l = lx_lbl - p2[0], ly_lbl - p2[1]
        lbl_dist = math.hypot(vx_l, vy_l)
        cx_p = sum(pt[0] for pt in poly) / float(n)
        cy_p = sum(pt[1] for pt in poly) / float(n)
        center_dist = math.hypot(cx_p - p2[0], cy_p - p2[1])
        if min_edge < fw * 1.4 + 8.0 * sc:
            continue
        if max_opp is not None and lbl_dist + max(fw, fh) * 0.55 > max_opp * 0.80:
            continue
        if n >= 3 and angle_deg < 179.0 and lbl_dist > max(center_dist * 0.78, 1.0):
            continue
        pad_sep = 8.0 * sc
        if any(abs(lx_lbl - px_o) < fw + pad_sep and abs(ly_lbl - py_o) < fh + pad_sep for px_o, py_o in placed_centers):
            continue
        placed_centers.append((lx_lbl, ly_lbl))
        shape._blit_formula(surface, key, lx_lbl, ly_lbl, sc, stroke_a, alpha_mult=t_al)


def draw_radial_angle_indicator(
    shape: Any,
    frame: _Draw2DFrame,
    r: float,
    eff_start: float,
    total_span: float,
    arc_params: Tuple[float, float, float, float],
) -> None:
    """Draw interior angle arc (or right-angle square when requested) and optional angle label for circular arcs and sectors."""
    if getattr(shape, "minor_angle", False) and abs(total_span) > 180.0:
        total_span = (total_span - 360.0) if total_span > 0 else (total_span + 360.0)
    t_aa, angle_r_arc, angle_r_lbl, t_lbl = arc_params
    lx, ly, sw, sc = frame.cx, frame.cy, frame.sw, frame.sc
    r_px = max(0.0, float(r))
    scale_px = max(1e-3, float(sc))
    min_ar = min(r_px * 0.34, 6.0 * scale_px)
    max_ar = min(r_px * 0.42, 54.0 * scale_px)
    ar_override = getattr(shape, "angle_radius", None)
    if ar_override is not None:
        ar = min(r_px * 0.45, max(1.0, float(ar_override) * scale_px))
    else:
        ar = max(min_ar, min(max_ar, r_px * angle_r_arc)) if r_px > 1.0 else 0.0

    is_right = bool(getattr(shape, "right_angle", False)) and abs(abs(total_span) - 90.0) < 0.25
    if t_aa > 0 and ar > 1.0:
        if is_right:
            ra_sz = resolve_right_angle_size(r_px, scale_px, getattr(shape, "right_angle_size", None))
            a0 = math.radians(eff_start)
            a1 = math.radians(eff_start + total_span)
            arm1 = (lx + r_px * math.cos(a0), ly - r_px * math.sin(a0))
            arm2 = (lx + r_px * math.cos(a1), ly - r_px * math.sin(a1))
            col_rgb = tuple(shape.stroke_color[:3]) if shape.stroke_color else (255, 255, 255)
            alpha_ra = int(_clamp(shape._stroke_alpha() * min(1.0, t_aa * 1.5), 0, 255))
            draw_right_angle_square_at_vertex(
                frame.canvas, (lx, ly), arm1, arm2, ra_sz, sw,
                (col_rgb[0], col_rgb[1], col_rgb[2], alpha_ra),
                t_draw=min(1.0, t_aa), style="square",
            )
            ar = ra_sz * 1.4142
        else:
            paint_aa = skia.Paint(
                Color=_parse_color(shape.stroke_color or (255, 255, 255), (shape._stroke_alpha() / 255.0) * min(1.0, t_aa * 1.5)),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(1.2, float(sw) * 0.68),
                AntiAlias=True,
                StrokeCap=skia.Paint.kRound_Cap,
            )
            frame.canvas.drawArc(
                skia.Rect(float(lx - ar), float(ly - ar), float(lx + ar), float(ly + ar)),
                float(-eff_start),
                float(-(total_span * min(1.0, t_aa))),
                False,
                paint_aa,
            )
    if shape.angle_label and t_lbl > 0:
        rad_mid = math.radians(eff_start + total_span / 2.0)
        ratio = angle_r_lbl / max(1e-4, angle_r_arc)
        ar_l = max(ar + 4.0 * scale_px, min(r_px * 0.56, ar * ratio))
        dx_a, dy_a = math.cos(rad_mid), -math.sin(rad_mid)
        shape._place_and_blit_formula(
            frame.surface, "angle", lx + dx_a * ar_l, ly + dy_a * ar_l,
            dx_a, dy_a, sc, frame.stroke_a, pt_r=max(1.0, sw * 0.5), shape_size=r, alpha_mult=t_lbl,
        )


__all__ = [
    "_Draw2DFrame",
    "_alpha",
    "resolve_corner_point",
    "_arc_points",
    "_math_label",
    "compute_edge_label_angle_deg",
    "compute_label_pos",
    "compute_polygon_area",
    "polygon_point_from_proportion",
    "compute_outward_bisector",
    "get_outward_edge_normal",
    "draw_point_marker",
    "resolve_right_angle_size",
    "resolve_interior_angle_radius",
    "polygon_interior_arc_span",
    "draw_right_angle_square_at_vertex",
    "draw_polygon_angle_indicators",
    "draw_radial_angle_indicator",
    "clamp_arc_sweep",
    "sector_point_from_proportion",
]
