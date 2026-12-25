"""
Deformable limb mesh contour builder and matte/anatomical Skia renderer.
"""

import math
from typing import Any, Dict, List, Tuple
import skia

from engine.core.surface import Surface, _parse_color
from .._geom_math import _intersect_lines_2d, _intersect_polylines_2d
from .._opts import expose_opts_signature, extract_opts, rgb_luminance


def _skew_u(u: float, k: float) -> float:
    """Smooth C-infinity skew mapping `u in [0..1]` peaking at `k / (1 + k)`."""
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u / (u + k * (1.0 - u))


def _arm_upper_radius(t: float, r0: float, r1: float, muscle: float, is_sleeve: bool, is_bicep: bool) -> float:
    """Evaluates C1 anatomical radius profile along upper arm `t in [0..1]` (shoulder -> elbow)."""
    t = max(0.0, min(1.0, float(t)))
    smooth_t = t * t * (3.0 - 2.0 * t)
    base = r0 + (r1 - r0) * (0.75 * smooth_t + 0.25 * (t ** 1.25))
    amp = muscle * (0.62 if is_sleeve else 1.0)
    if amp <= 0.0:
        return base
    if is_bicep:
        u = max(0.0, min(1.0, (t - 0.10) / 0.84))
        return base + r0 * 0.145 * amp * ((math.sin(math.pi * _skew_u(u, 0.95))) ** 1.50)
    u_del = min(1.0, t / 0.40)
    deltoid = (math.sin(math.pi * _skew_u(u_del, 0.85))) ** 1.40 * (r0 * 0.060 * amp)
    u_tri = max(0.0, min(1.0, (t - 0.12) / 0.82))
    tricep = (math.sin(math.pi * _skew_u(u_tri, 0.65))) ** 1.50 * (r0 * 0.125 * amp)
    return base + deltoid + tricep


def _arm_forearm_radius(s: float, r1: float, r2: float, muscle: float, is_sleeve: bool, is_radial: bool) -> float:
    """Evaluates C1 anatomical radius profile along forearm `s in [0..1]` (elbow -> wrist)."""
    s = max(0.0, min(1.0, float(s)))
    smooth_s = s * s * (3.0 - 2.0 * s)
    base = r1 + (r2 - r1) * (0.45 * smooth_s + 0.55 * s)
    amp = muscle * (0.52 if is_sleeve else 1.0)
    if amp <= 0.0:
        return base
    if is_radial:
        u = min(1.0, s / 0.86)
        return base + r1 * 0.068 * amp * ((math.sin(math.pi * _skew_u(u, 0.52))) ** 1.50)
    u = min(1.0, s / 0.88)
    return base + r1 * 0.040 * amp * ((math.sin(math.pi * _skew_u(u, 0.60))) ** 1.50)


def _append_cap_arc(
    pts: List[Tuple[float, float]], cx: float, cy: float, radius: float,
    nx: float, ny: float, ux: float, uy: float, cap_steps: int,
) -> None:
    """Appends `cap_steps + 1` points along a semicircular end cap centered at `(cx, cy)`."""
    for i in range(cap_steps + 1):
        phi = math.pi * (i / float(cap_steps))
        c_p, s_p = math.cos(phi), math.sin(phi)
        pts.append((cx + radius * (nx * c_p + ux * s_p), cy + radius * (ny * c_p + uy * s_p)))


def _build_straight_limb_pts(g: Dict[str, Any]) -> List[Tuple[float, float]]:
    """Constructs boundary points for a collinear (straight) two-segment limb."""
    x0, y0, x1, y1, x2, y2 = g["x0"], g["y0"], g["x1"], g["y1"], g["x2"], g["y2"]
    r0, r1, r2 = g["r0"], g["r1"], g["r2"]
    d0x, d0y, d1x, d1y = g["d0x"], g["d0y"], g["d1x"], g["d1y"]
    n0x, n0y, n1x, n1y, u0x, u0y, u1x, u1y = g["n0x"], g["n0y"], g["n1x"], g["n1y"], g["u0x"], g["u0y"], g["u1x"], g["u1y"]
    muscle, is_sleeve, hint = g["muscle"], g["is_sleeve"], g["bicep_hint"]
    steps, cap_steps = 14, g["cap_steps"]
    plus_bi = (n0x * hint[0] + n0y * hint[1]) >= 0.0
    plus_rad = (n1x * hint[0] + n1y * hint[1]) >= 0.0

    pts: List[Tuple[float, float]] = []
    _append_cap_arc(pts, x0, y0, r0, -n0x, -n0y, -u0x, -u0y, cap_steps)
    if muscle > 0.0:
        for k in range(1, steps + 1):
            t = k / float(steps)
            r = _arm_upper_radius(t, r0, r1, muscle, is_sleeve, plus_bi)
            pts.append((x0 + d0x * t + r * n0x, y0 + d0y * t + r * n0y))
        for k in range(1, steps + 1):
            s = k / float(steps)
            r = _arm_forearm_radius(s, r1, r2, muscle, is_sleeve, plus_rad)
            pts.append((x1 + d1x * s + r * n1x, y1 + d1y * s + r * n1y))
    else:
        if g.get("trouser_contour", False):
            # Subtle tailored drape from hip -> knee -> mid-calf -> ankle instead of ruler-straight edges
            for side_s in (1.0, -1.0):
                ordered = range(1, steps + 1) if side_s > 0.0 else range(steps - 1, -1, -1)
                for k in ordered:
                    t = k / float(steps)
                    s_t = t * t * (3.0 - 2.0 * t)
                    base_r = r0 + (r2 - r0) * s_t
                    calf_flare = r0 * 0.032 * math.sin(math.pi * max(0.0, min(1.0, (t - 0.46) / 0.50)))
                    r_p = base_r + (r1 - 0.5 * (r0 + r2)) * (math.sin(math.pi * t) ** 1.2) + calf_flare
                    pts.append((x0 + (x2 - x0) * t + r_p * side_s * n0x, y0 + (y2 - y0) * t + r_p * side_s * n0y))
                if side_s > 0.0:
                    if g["flat_end"]:
                        pts.append((x2 - r2 * n1x, y2 - r2 * n1y))
                    else:
                        _append_cap_arc(pts, x2, y2, r2, n1x, n1y, u1x, u1y, cap_steps)
            return pts
        if abs(r1 - 0.5 * (r0 + r2)) > 0.25:
            pts.append((x1 + r1 * n0x, y1 + r1 * n0y))
        pts.append((x2 + r2 * n1x, y2 + r2 * n1y))

    if g["flat_end"]:
        pts.append((x2 - r2 * n1x, y2 - r2 * n1y))
    else:
        _append_cap_arc(pts, x2, y2, r2, n1x, n1y, u1x, u1y, cap_steps)

    if muscle > 0.0:
        for k in range(steps - 1, -1, -1):
            s = k / float(steps)
            r = _arm_forearm_radius(s, r1, r2, muscle, is_sleeve, not plus_rad)
            pts.append((x1 + d1x * s - r * n1x, y1 + d1y * s - r * n1y))
        for k in range(steps - 1, -1, -1):
            t = k / float(steps)
            r = _arm_upper_radius(t, r0, r1, muscle, is_sleeve, not plus_bi)
            pts.append((x0 + d0x * t - r * n0x, y0 + d0y * t - r * n0y))
    else:
        if abs(r1 - 0.5 * (r0 + r2)) > 0.25:
            pts.append((x1 - r1 * n0x, y1 - r1 * n0y))
        pts.append((x0 - r0 * n0x, y0 - r0 * n0y))
    return pts


def _append_inner_crease_pts(pts: List[Tuple[float, float]], g: Dict[str, Any], side: Dict[str, float]) -> None:
    """Appends intersected inner-joint crease points or anatomical inner contour vertices."""
    x0, y0, x1, y1, x2, y2 = g["x0"], g["y0"], g["x1"], g["y1"], g["x2"], g["y2"]
    r0, r1, r2, len0, len1 = g["r0"], g["r1"], g["r2"], g["len0"], g["len1"]
    d0x, d0y, d1x, d1y, u0x, u0y = g["d0x"], g["d0y"], g["d1x"], g["d1y"], g["u0x"], g["u0y"]
    in_n0x, in_n0y, in_n1x, in_n1y = side["in_n0x"], side["in_n0y"], side["in_n1x"], side["in_n1y"]
    theta, sin_theta = side["theta"], side["sin_theta"]

    if g["muscle"] <= 0.0:
        hit = _intersect_lines_2d(
            (x0 + r0 * in_n0x, y0 + r0 * in_n0y), (x1 + r1 * in_n0x, y1 + r1 * in_n0y),
            (x1 + r1 * in_n1x, y1 + r1 * in_n1y), (x2 + r2 * in_n1x, y2 + r2 * in_n1y),
        )
        if hit is not None and 0.10 <= hit[2] <= 1.02 and -0.02 <= hit[3] <= 0.90:
            pts.append((hit[0], hit[1]))
            return
        s_cl = max(0.0, min(r1 * math.tan(theta * 0.5), min(len0 - r0 * 0.25, len1 - r2 * 0.25)))
        pts.append((x1 + r1 * in_n0x - s_cl * u0x, y1 + r1 * in_n0y - s_cl * u0y))
        return

    steps, muscle, is_sleeve = 14, g["muscle"], g["is_sleeve"]
    in_up = [
        (x0 + d0x * (k / float(steps)) + _arm_upper_radius(k / float(steps), r0, r1, muscle, is_sleeve, side["in_bi"]) * in_n0x,
         y0 + d0y * (k / float(steps)) + _arm_upper_radius(k / float(steps), r0, r1, muscle, is_sleeve, side["in_bi"]) * in_n0y)
        for k in range(steps + 1)
    ]
    in_fo = [
        (x1 + d1x * (k / float(steps)) + _arm_forearm_radius(k / float(steps), r1, r2, muscle, is_sleeve, side["in_rad"]) * in_n1x,
         y1 + d1y * (k / float(steps)) + _arm_forearm_radius(k / float(steps), r1, r2, muscle, is_sleeve, side["in_rad"]) * in_n1y)
        for k in range(steps + 1)
    ]
    poly_hit = _intersect_polylines_2d(in_up, in_fo)
    if poly_hit is not None:
        seg_i, seg_j, ix, iy = poly_hit
        pts.extend(reversed(in_fo[seg_j + 1 : -1]))
        pts.append((ix, iy))
        pts.extend(reversed(in_up[1 : seg_i + 1]))
    elif sin_theta < 0.12:
        pts.extend(reversed(in_fo[:-1]))
        pts.extend(reversed(in_up[1:]))
    else:
        s_cl = max(0.0, min(r1 * math.tan(theta * 0.5), min(len0 - r0 * 0.25, len1 - r2 * 0.25)))
        pts.append((x1 + r1 * in_n0x - s_cl * u0x, y1 + r1 * in_n0y - s_cl * u0y))


def _build_bent_limb_pts(g: Dict[str, Any]) -> List[Tuple[float, float]]:
    """Constructs boundary points for an articulated (bent) two-segment limb."""
    x0, y0, x1, y1, x2, y2 = g["x0"], g["y0"], g["x1"], g["y1"], g["x2"], g["y2"]
    r0, r1, r2 = g["r0"], g["r1"], g["r2"]
    d0x, d0y, d1x, d1y = g["d0x"], g["d0y"], g["d1x"], g["d1y"]
    n0x, n0y, n1x, n1y, u0x, u0y, u1x, u1y = g["n0x"], g["n0y"], g["n1x"], g["n1y"], g["u0x"], g["u0y"], g["u1x"], g["u1y"]
    sign = 1.0 if g["cross"] < 0 else -1.0
    out_n0x, out_n0y, out_n1x, out_n1y = sign * n0x, sign * n0y, sign * n1x, sign * n1y
    in_n0x, in_n0y, in_n1x, in_n1y = -out_n0x, -out_n0y, -out_n1x, -out_n1y

    theta = math.acos(g["dot"])
    sin_theta = math.sin(theta)
    hint, steps = g["bicep_hint"], 14
    in_bi = True if sin_theta >= 0.22 else ((in_n0x * hint[0] + in_n0y * hint[1]) >= 0.0)
    in_rad = (in_n1x * hint[0] + in_n1y * hint[1]) >= 0.0

    pts: List[Tuple[float, float]] = []
    _append_cap_arc(pts, x0, y0, r0, in_n0x, in_n0y, -u0x, -u0y, g["cap_steps"])

    if g["muscle"] > 0.0:
        for k in range(1, steps):
            t = k / float(steps)
            r = _arm_upper_radius(t, r0, r1, g["muscle"], g["is_sleeve"], not in_bi)
            pts.append((x0 + d0x * t + r * out_n0x, y0 + d0y * t + r * out_n0y))

    if sin_theta > 1e-4:
        for i in range(g["arc_steps"] + 1):
            t = i / float(g["arc_steps"])
            w0, w1 = math.sin((1.0 - t) * theta) / sin_theta, math.sin(t * theta) / sin_theta
            pts.append((x1 + r1 * (w0 * out_n0x + w1 * out_n1x), y1 + r1 * (w0 * out_n0y + w1 * out_n1y)))
    else:
        pts.append((x1 + r1 * out_n0x, y1 + r1 * out_n0y))

    if g["muscle"] > 0.0:
        for k in range(1, steps):
            s = k / float(steps)
            r = _arm_forearm_radius(s, r1, r2, g["muscle"], g["is_sleeve"], not in_rad)
            pts.append((x1 + d1x * s + r * out_n1x, y1 + d1y * s + r * out_n1y))

    if g["flat_end"]:
        pts.extend(((x2 + r2 * out_n1x, y2 + r2 * out_n1y), (x2 + r2 * in_n1x, y2 + r2 * in_n1y)))
    else:
        _append_cap_arc(pts, x2, y2, r2, out_n1x, out_n1y, u1x, u1y, g["cap_steps"])

    _append_inner_crease_pts(pts, g, {
        "in_n0x": in_n0x, "in_n0y": in_n0y, "in_n1x": in_n1x, "in_n1y": in_n1y,
        "theta": theta, "sin_theta": sin_theta, "in_bi": in_bi, "in_rad": in_rad,
    })
    return pts


_LIMB_POLY_DEFAULTS: Dict[str, Any] = {
    "arc_steps": 16,
    "cap_steps": 12,
    "fillet_ratio": 0.25,
    "flat_end": False,
    "elbow_thickness": None,
    "end_thickness": None,
    "anatomical_profile": None,
    "trouser_contour": False,
}


def build_deformable_limb_polygon(
    p0: Tuple[float, float], p1: Tuple[float, float], p2: Tuple[float, float],
    thickness: float, **opts: Any,
) -> List[Tuple[float, float]]:
    """Builds a continuous non-overlapping 2D boundary polygon for a bent two-segment limb."""
    cfg = extract_opts(opts, _LIMB_POLY_DEFAULTS, "build_deformable_limb_polygon")
    x0, y0, x1, y1, x2, y2 = float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1])
    d0x, d0y = x1 - x0, y1 - y0
    len0 = math.hypot(d0x, d0y)
    u0x, u0y = (d0x / len0, d0y / len0) if len0 > 1e-4 else (0.0, 1.0)
    d1x, d1y = x2 - x1, y2 - y1
    len1 = math.hypot(d1x, d1y)
    u1x, u1y = (d1x / len1, d1y / len1) if len1 > 1e-4 else (u0x, u0y)
    cross, dot = u0x * u1y - u0y * u1x, max(-1.0, min(1.0, u0x * u1x + u0y * u1y))
    prof = cfg["anatomical_profile"] or {}
    geom = {
        "x0": x0, "y0": y0, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        "r0": float(thickness) * 0.5,
        "r1": float(cfg["elbow_thickness"] if cfg["elbow_thickness"] is not None else thickness) * 0.5,
        "r2": float(cfg["end_thickness"] if cfg["end_thickness"] is not None else thickness) * 0.5,
        "d0x": d0x, "d0y": d0y, "d1x": d1x, "d1y": d1y, "len0": len0, "len1": len1,
        "u0x": u0x, "u0y": u0y, "u1x": u1x, "u1y": u1y, "n0x": -u0y, "n0y": u0x, "n1x": -u1y, "n1y": u1x,
        "cross": cross, "dot": dot, "arc_steps": cfg["arc_steps"], "cap_steps": cfg["cap_steps"],
        "flat_end": cfg["flat_end"], "muscle": float(prof.get("muscle", 0.0)),
        "is_sleeve": bool(prof.get("is_sleeve", False)), "bicep_hint": prof.get("bicep_dir", (0.0, 0.0)),
        "trouser_contour": bool(cfg["trouser_contour"]),
    }
    pts = _build_straight_limb_pts(geom) if (abs(cross) < 1e-4 and dot > 0.999) else _build_bent_limb_pts(geom)
    cleaned: List[Tuple[float, float]] = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - cleaned[-1][0], p[1] - cleaned[-1][1]) > 0.25:
            cleaned.append(p)
    if len(cleaned) > 2 and math.hypot(cleaned[-1][0] - cleaned[0][0], cleaned[-1][1] - cleaned[0][1]) <= 0.25:
        cleaned.pop()
    return cleaned


expose_opts_signature(build_deformable_limb_polygon, _LIMB_POLY_DEFAULTS)


def _draw_contoured_limb_shading(
    canvas: skia.Canvas, path: skia.Path, p0: Tuple[float, float], p1: Tuple[float, float], p2: Tuple[float, float],
    thickness: float, color: Tuple[int, int, int], eff_a: float, edge_alpha: int, profile: Dict[str, Any],
    enable_25d: bool = True, light_angle: float = -42.0, depth_intensity: float = 1.0, elbow_crease: bool = False,
) -> None:
    """Applies pose-invariant 2.5D centerline studio highlight, contour depth rim, and elbow fabric folds."""
    is_sleeve, m_val = bool(profile.get("is_sleeve", False)), float(profile.get("muscle", 0.0))
    if enable_25d and depth_intensity > 0.01:
        # Axial-invariant centerline soft key highlight shifted slightly toward (lx, ly) inside clip:
        # upper-arm & tricep shading stays independent of wrist/forearm motion and never flips at any angle.
        rad = math.radians(float(light_angle))
        hl_off = float(thickness) * 0.11
        hx_off, hy_off = math.cos(rad) * hl_off, math.sin(rad) * hl_off
        hl_spine = skia.Path()
        hl_spine.moveTo(float(p0[0] + hx_off), float(p0[1] + hy_off))
        hl_spine.lineTo(float(p1[0] + hx_off), float(p1[1] + hy_off))
        hl_spine.lineTo(float(p2[0] + hx_off), float(p2[1] + hy_off))
        hl_a = min(255, max(0, int(round((11.0 if is_sleeve else 9.0) * float(depth_intensity) * eff_a))))
        canvas.drawPath(
            hl_spine,
            skia.Paint(
                Color=_parse_color((255, 250, 244, hl_a)),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(2.0, float(thickness) * 0.42),
                StrokeCap=skia.Paint.kRound_Cap,
                StrokeJoin=skia.Paint.kRound_Join,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(1.0, float(thickness) * 0.18)),
                AntiAlias=True,
            ),
        )

    if is_sleeve:
        rim_col, rim_a = (10, 12, 22), int(round(max(edge_alpha, 16) * 1.15 * eff_a))
    else:
        rim_col = (max(0, min(255, int(color[0] * 0.44))), max(0, min(255, int(color[1] * 0.27))), max(0, min(255, int(color[2] * 0.20))))
        rim_a = int(round(max(edge_alpha, 16) * 1.25 * eff_a))

    skip_rim = bool(profile.get("skip_shoulder_rim", False))
    thk = float(thickness)
    r_fade = thk * (1.18 if skip_rim else 0.92)
    rim_shader = skia.GradientShader.MakeRadial(
        center=skia.Point(float(p0[0]), float(p0[1])),
        radius=max(2.0, r_fade),
        colors=[_parse_color((*rim_col, 0)), _parse_color((*rim_col, 0)), _parse_color((*rim_col, rim_a))],
        positions=[0.0, 0.42 if skip_rim else 0.34, 1.0],
    )
    rim_paint = skia.Paint(
        Shader=rim_shader,
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=max(2.0, thk * 0.32),
        StrokeJoin=skia.Paint.kRound_Join,
        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.9, thk * 0.14)),
        AntiAlias=True,
    )
    canvas.drawPath(path, rim_paint)

    if elbow_crease and is_sleeve:
        dx0, dy0 = float(p1[0] - p0[0]), float(p1[1] - p0[1])
        dx1, dy1 = float(p2[0] - p1[0]), float(p2[1] - p1[1])
        l0, l1 = math.hypot(dx0, dy0), math.hypot(dx1, dy1)
        if l0 > 1e-3 and l1 > 1e-3:
            u0x, u0y = dx0 / l0, dy0 / l0
            u1x, u1y = dx1 / l1, dy1 / l1
            cross = u0x * u1y - u0y * u1x
            dot = max(-1.0, min(1.0, u0x * u1x + u0y * u1y))
            sin_t = abs(cross)
            if sin_t > 0.34 or dot < 0.88:
                bend_w = max(0.0, min(1.0, (sin_t - 0.30) / 0.55))
                if bend_w > 0.02:
                    sign = 1.0 if cross < 0.0 else -1.0
                    in_n = (-sign * (-u0y) - sign * (-u1y), -sign * u0x - sign * u1x)
                    in_len = max(1e-4, math.hypot(in_n[0], in_n[1]))
                    inx, iny = in_n[0] / in_len, in_n[1] / in_len
                    perp_x, perp_y = -iny, inx
                    r_el = float(thickness) * 0.40
                    cr_start = (p1[0] + inx * (r_el * 0.72), p1[1] + iny * (r_el * 0.72))
                    cr_mid = (p1[0] + inx * (r_el * 0.28) + perp_x * (r_el * 0.08), p1[1] + iny * (r_el * 0.28) + perp_y * (r_el * 0.08))
                    cr_end = (p1[0] - inx * (r_el * 0.14) + perp_x * (r_el * 0.05), p1[1] - iny * (r_el * 0.14) + perp_y * (r_el * 0.05))
                    crease_p = skia.Path()
                    crease_p.moveTo(float(cr_start[0]), float(cr_start[1]))
                    crease_p.quadTo(float(cr_mid[0]), float(cr_mid[1]), float(cr_end[0]), float(cr_end[1]))
                    cr_alpha = int(round(44.0 * bend_w * eff_a))
                    canvas.drawPath(
                        crease_p,
                        skia.Paint(
                            Color=_parse_color((8, 12, 24, cr_alpha)),
                            Style=skia.Paint.kStroke_Style,
                            StrokeWidth=max(1.0, float(thickness) * 0.055),
                            StrokeCap=skia.Paint.kRound_Cap,
                            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.6, float(thickness) * 0.04)),
                            AntiAlias=True,
                        ),
                    )

    if is_sleeve or m_val < 0.45:
        return
    bx, by = profile.get("bicep_dir", (0.0, 0.0))
    shift = float(thickness) * 0.10
    crest = skia.Path()
    crest.moveTo(float(p0[0] + bx * shift), float(p0[1] + by * shift))
    crest.lineTo(float(p1[0] + bx * (shift * 0.65)), float(p1[1] + by * (shift * 0.65)))
    crest.lineTo(float(p2[0] + bx * (shift * 0.35)), float(p2[1] + by * (shift * 0.35)))
    hl_a = int(round(min(22.0, 14.0 * m_val) * eff_a))
    canvas.drawPath(crest, skia.Paint(
        Color=_parse_color((255, 242, 230, hl_a)), Style=skia.Paint.kStroke_Style,
        StrokeWidth=max(1.5, float(thickness) * 0.28), StrokeCap=skia.Paint.kRound_Cap,
        StrokeJoin=skia.Paint.kRound_Join, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.8, float(thickness) * 0.13)), AntiAlias=True,
    ))


_LIMB_RENDER_DEFAULTS: Dict[str, Any] = {
    "end_color": None,
    "use_gl": True,
    "shade_matte": False,
    "top_ao": False,
    "edge_alpha": 26,
    "flat_end": False,
    "elbow_thickness": None,
    "end_thickness": None,
    "anatomical_profile": None,
    "enable_25d": True,
    "light_angle": -42.0,
    "depth_intensity": 1.0,
    "proximal_fade": False,
    "elbow_crease": False,
    "trouser_contour": False,
}


def render_deformable_limb(
    surface: Surface, p0: Tuple[float, float], p1: Tuple[float, float], p2: Tuple[float, float],
    thickness: float, color: Tuple[int, int, int], opacity: int = 255, **opts: Any,
) -> None:
    """Renders an organic deformable limb onto `surface` with optional cylindrical and anatomical shading."""
    cfg = extract_opts(opts, _LIMB_RENDER_DEFAULTS, "render_deformable_limb")
    if opacity <= 0 or thickness <= 0:
        return
    poly = build_deformable_limb_polygon(
        p0, p1, p2, thickness, flat_end=cfg["flat_end"], elbow_thickness=cfg["elbow_thickness"],
        end_thickness=cfg["end_thickness"], anatomical_profile=cfg["anatomical_profile"],
        trouser_contour=cfg["trouser_contour"],
    )
    if len(poly) < 3:
        return

    canvas = surface.canvas if hasattr(surface, "canvas") else surface
    eff_a = opacity / 255.0
    path = skia.Path()
    path.moveTo(float(poly[0][0]), float(poly[0][1]))
    for p in poly[1:]:
        path.lineTo(float(p[0]), float(p[1]))
    path.close()

    prox_fade = bool(cfg["proximal_fade"])
    if prox_fade:
        b = path.getBounds()
        pad = float(thickness) * 0.5
        layer_b = skia.Rect.MakeLTRB(b.fLeft - pad, b.fTop - pad, b.fRight + pad, b.fBottom + pad)
        canvas.saveLayer(layer_b, skia.Paint())

    canvas.drawPath(path, skia.Paint(Color=_parse_color(color, eff_a), Style=skia.Paint.kFill_Style, AntiAlias=True))

    end_col, shade_matte, top_ao = cfg["end_color"], cfg["shade_matte"], cfg["top_ao"]
    if not (shade_matte or top_ao):
        if end_col is not None and end_col != color:
            canvas.drawCircle(float(p2[0]), float(p2[1]), float(thickness * 0.5), skia.Paint(Color=_parse_color(end_col, eff_a), Style=skia.Paint.kFill_Style, AntiAlias=True))
    else:
        canvas.save()
        canvas.clipPath(path, doAntiAlias=True)
        if end_col is not None and end_col != color:
            canvas.drawCircle(float(p2[0]), float(p2[1]), float(thickness * 0.5), skia.Paint(Color=_parse_color(end_col, eff_a), Style=skia.Paint.kFill_Style, AntiAlias=True))
        dx, dy = float(p2[0] - p0[0]), float(p2[1] - p0[1])
        limb_len = max(1e-4, math.hypot(dx, dy))
        if shade_matte:
            prof = cfg["anatomical_profile"]
            if prof is not None:
                _draw_contoured_limb_shading(
                    canvas, path, p0, p1, p2, thickness, color, eff_a, cfg["edge_alpha"], prof,
                    enable_25d=bool(cfg["enable_25d"]),
                    light_angle=float(cfg["light_angle"]),
                    depth_intensity=float(cfg["depth_intensity"]),
                    elbow_crease=bool(cfg["elbow_crease"]),
                )
            else:
                # Smooth directional 5-stop cylindrical shading without a center 0.5 Mach-band kink or vertical stripe
                nx, ny, r_half = -dy / limb_len, dx / limb_len, float(thickness) * 0.52
                mid_x, mid_y = 0.5 * (p0[0] + p2[0]), 0.5 * (p0[1] + p2[1])
                lum_limb = rgb_luminance(color)
                kx = math.cos(math.radians(float(cfg["light_angle"])))
                lit_sign = -1.0 if kx < 0.0 else 1.0
                hi_a = int(round((8 if lum_limb < 75.0 else 18) * eff_a))
                sh_a = int(round(max(8.0, float(cfg["edge_alpha"]) * (0.72 if lum_limb < 75.0 else 1.0)) * eff_a))
                cyl_grad = skia.GradientShader.MakeLinear(
                    points=[
                        skia.Point(mid_x + lit_sign * nx * r_half, mid_y + lit_sign * ny * r_half),
                        skia.Point(mid_x - lit_sign * nx * r_half, mid_y - lit_sign * ny * r_half),
                    ],
                    colors=[
                        _parse_color((255, 250, 244, hi_a)),
                        _parse_color((255, 250, 244, hi_a // 2)),
                        _parse_color((0, 0, 0, 0)),
                        _parse_color((8, 10, 22, sh_a // 2)),
                        _parse_color((8, 10, 22, sh_a)),
                    ],
                    positions=[0.0, 0.22, 0.48, 0.78, 1.0],
                )
                canvas.drawPath(path, skia.Paint(Shader=cyl_grad, AntiAlias=True))
        if top_ao:
            prof_ao = cfg["anatomical_profile"] or {}
            inw_ao = prof_ao.get("inward_dir", (0.0, 0.0))
            ao_cx = float(p0[0] + inw_ao[0] * (thickness * 0.32))
            ao_cy = float(p0[1] + thickness * 0.18)
            ao_rad = max(4.0, float(thickness) * 0.85)
            top_grad = skia.GradientShader.MakeRadial(
                center=skia.Point(ao_cx, ao_cy),
                radius=ao_rad,
                colors=[_parse_color((8, 10, 22, int(round(24 * eff_a)))), _parse_color((8, 10, 22, 0))],
                positions=[0.0, 1.0],
            )
            canvas.drawPath(path, skia.Paint(Shader=top_grad, AntiAlias=True))
        canvas.restore()

    if prox_fade:
        ux_p, uy_p = float(p1[0] - p0[0]), float(p1[1] - p0[1])
        plen = math.hypot(ux_p, uy_p)
        if plen > 1e-3:
            ux_p, uy_p = ux_p / plen, uy_p / plen
            f_len = min(plen * 0.85, float(thickness) * 1.10)
            fade_shader = skia.GradientShader.MakeLinear(
                points=[skia.Point(float(p0[0] + ux_p * (float(thickness) * 0.08)), float(p0[1] + uy_p * (float(thickness) * 0.08))),
                        skia.Point(float(p0[0] + ux_p * f_len), float(p0[1] + uy_p * f_len))],
                colors=[skia.ColorSetARGB(0, 0, 0, 0), skia.ColorSetARGB(255, 0, 0, 0)],
                positions=[0.0, 1.0],
            )
            canvas.drawRect(layer_b, skia.Paint(Shader=fade_shader, BlendMode=skia.BlendMode.kDstIn, AntiAlias=True))
        canvas.restore()


expose_opts_signature(render_deformable_limb, _LIMB_RENDER_DEFAULTS)

__all__ = ["build_deformable_limb_polygon", "render_deformable_limb"]
