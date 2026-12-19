"""
Geometric contour math, projection helpers, and Skia drawing primitives for characters.
"""

import math
from typing import Any, List, Optional, Tuple, Union
import skia

from engine.core.rect import compute_viewport_fit
from engine.core.surface import Surface, _parse_color
from .types import FaceShape, HairStyle

# Ratio of ear height that rises above the glasses hinge / temple line (anatomical ear crest)
EAR_CREST_RATIO: float = 0.12


def get_cap_crown_width(hw: float, hair_style: Optional[Union[HairStyle, str]] = None) -> float:
    """Computes baseball cap crown width scaled gently to accommodate side hair volume."""
    hs_val = hair_style.value if hasattr(hair_style, "value") else str(hair_style or "").lower()
    if hs_val in ("bald", "mohawk"):
        return float(hw)
    scale_map = {"short": 1.04, "side_part": 1.04, "spiky": 1.05, "bun": 1.05, "medium": 1.07, "long": 1.07}
    return float(hw) * scale_map.get(hs_val, 1.05)


def _eval_face_shape_mod(
    shape_name: str,
    st: float,
    ct: float,
    jaw_width: float = 1.0,
    chin_length: float = 1.0,
    cheek_fullness: float = 1.0,
    forehead_height: float = 1.0,
    jaw_angle: float = 0.5,
) -> Tuple[float, float]:
    """Returns `(width_mod, y_coord_term)` for sculpted C1-smooth cranial and jaw silhouettes."""
    if "square" in shape_name:
        if st <= 0:
            mod, y_term = 1.0 - 0.032 * (st ** 2), st
        else:
            gonial = 0.85 * (st ** 3) * ((1.0 - st) ** 1.45)
            mod = 1.0 - 0.145 * (st ** 1.8) + gonial
            y_term = st + 0.048 * (ct ** 2) * (st ** 1.55) + 0.014 * (st ** 3) * (1.0 - ct ** 2)
    elif "round" in shape_name:
        if st <= 0:
            mod, y_term = 1.0 - 0.020 * (st ** 2), st
        else:
            mod, y_term = 1.0 - 0.065 * (st ** 1.8), st + 0.014 * (ct ** 2) * (st ** 1.5)
    elif "diamond" in shape_name:
        if st <= 0:
            mod, y_term = 1.0 - 0.065 * (st ** 2), st
        else:
            mod, y_term = 1.0 - 0.185 * (st ** 1.7), st + 0.022 * (st ** 2.2)
    elif "heart" in shape_name:
        if st <= 0:
            mod, y_term = 1.0 + 0.020 * (-st) * (1.0 + st), st
        else:
            mod, y_term = 1.0 - 0.20 * (st ** 1.7), st + 0.020 * (st ** 2.2)
    else:
        if st <= 0:
            mod, y_term = 1.0 - 0.045 * (st ** 2), st
        else:
            mod, y_term = 1.0 - 0.135 * (st ** 1.75), st + 0.022 * (st ** 2.4) * (1.0 - 0.45 * (ct ** 2))

    # Smooth C1-continuous per-region deformations (identity when all multipliers == 1.0)
    if cheek_fullness != 1.0:
        cheek_band = math.exp(-((st - 0.15) / 0.38) ** 2)
        mod *= 1.0 + (cheek_fullness - 1.0) * cheek_band
    if st > 0.0:
        if jaw_width != 1.0:
            jaw_band = (st ** 1.35) * (1.0 - 0.35 * (st ** 3))
            mod *= 1.0 + (jaw_width - 1.0) * jaw_band
        if abs(jaw_angle - 0.5) > 1e-4:
            # C1-continuous gonial corner modulation (0.5 = identity; >0.5 sharper/squarer, <0.5 softer/rounder)
            ja_delta = max(-0.5, min(0.5, float(jaw_angle) - 0.5)) * 2.0
            gonial_w = (st ** 2.6) * ((1.0 - st) ** 1.35) * 4.2
            mod *= 1.0 + 0.125 * ja_delta * gonial_w
            y_term += 0.022 * ja_delta * (ct ** 2) * (st ** 1.6)
        if chin_length != 1.0:
            y_term *= 1.0 + (chin_length - 1.0) * (st ** 1.5)
    elif forehead_height != 1.0:
        y_term *= 1.0 + (forehead_height - 1.0) * ((-st) ** 1.2)
    return mod, y_term


def get_face_points(
    face_shape: FaceShape,
    icx: float,
    icy: float,
    w: float,
    h: float,
    jaw_drop: float = 0.0,
    yaw: float = 0.0,
    jaw_width: float = 1.0,
    chin_length: float = 1.0,
    cheek_fullness: float = 1.0,
    forehead_height: float = 1.0,
    jaw_angle: float = 0.5,
    config: Optional[Any] = None,
) -> List[Tuple[float, float]]:
    """Computes C1-smooth contour points for OVAL, ROUND, SQUARE, DIAMOND, or HEART faces with optional 2.5D yaw, jaw articulation, and deformation."""
    if config is not None:
        if jaw_width == 1.0:
            jaw_width = float(getattr(config, "jaw_width", 1.0))
        if chin_length == 1.0:
            chin_length = float(getattr(config, "chin_length", 1.0))
        if cheek_fullness == 1.0:
            cheek_fullness = float(getattr(config, "cheek_fullness", 1.0))
        if forehead_height == 1.0:
            forehead_height = float(getattr(config, "forehead_height", 1.0))
        if abs(jaw_angle - 0.5) <= 1e-6:
            jaw_angle = float(getattr(config, "jaw_angle", 0.5))

    num_pts = max(360, int(round(math.pi * (w + h) * 0.5)))
    name = face_shape.value if hasattr(face_shape, "value") else str(face_shape).lower()
    y_clamped = max(-1.0, min(1.0, float(yaw)))
    j_clamped = max(0.0, min(1.0, float(jaw_drop)))
    hw = w * 0.5
    hh = h * 0.5
    yaw_rad = y_clamped * 0.48
    y_cos, y_sin = math.cos(yaw_rad), math.sin(yaw_rad)
    # Unified 3D craniofacial Z-axis (`hw = w/2`, so full-w anterior plane 0.335w = 0.670*hw):
    # - Cranial crown matches `_yaw_deform_hair_poly` (`+0.022*w*yaw` = `+0.044*hw*yaw` & `(1 - 0.056*yaw^2)`)
    # - Mid-face cheekbones bulge smoothly on turned face (`z_zygoma`)
    # - Anterior chin rotates at `0.675 * hw * sin(yaw)` (= 0.3375 * w * sin), locking directly onto mouth/nose/chin highlight!
    chin_shift_norm = 0.675 * y_sin
    w_scale_skull = 1.0 - 0.056 * (y_clamped ** 2)
    pts: List[Tuple[float, float]] = []
    for i in range(num_pts):
        theta = 2.0 * math.pi * i / float(num_pts)
        ct, st = math.cos(theta), math.sin(theta)
        mod, y_term = _eval_face_shape_mod(
            name,
            st,
            ct,
            jaw_width=jaw_width,
            chin_length=chin_length,
            cheek_fullness=cheek_fullness,
            forehead_height=forehead_height,
            jaw_angle=jaw_angle,
        )
        # Smooth lateral width: cranium follows rotated ellipsoid rim; lower jaw softly foreshortens via y_cos toward anterior chin
        st_pos = max(0.0, st)
        jaw_taper = (st_pos ** 1.15)
        lat_scale = w_scale_skull * (1.0 - jaw_taper) + max(0.86, y_cos) * jaw_taper
        px_mod = ct * mod * lat_scale
        if abs(y_clamped) > 1e-4:
            # C-infinity smooth turned-side weight (zero discontinuity at ct = 0 forehead/chin centerline)
            turn_w = 0.5 + 0.5 * math.tanh(2.4 * ct * y_clamped)
            cheek_band = math.exp(-((st - 0.04) / 0.38) ** 2)
            # Crown/temple shift (`+0.044*yaw`) fades smoothly into lower face where anterior facial Z dominates
            crown_shift = y_clamped * 0.044 * (1.0 - 0.72 * st_pos) * w_scale_skull
            # Turned-side zygomatic prominence wraps out cleanly past far eye/mouth while near side stays clean
            zygoma_shift = y_clamped * 0.072 * cheek_band * turn_w * abs(ct) ** 0.65
            # Anterior facial chin/mandible forward depth (`0.675 * sin(yaw)` at chin apex, tapering softly back to ears)
            chin_arc_w = (st_pos ** 1.25) * (1.0 - 0.38 * (ct * ct))
            px_mod += crown_shift + zygoma_shift + chin_shift_norm * chin_arc_w
        if j_clamped > 1e-4 and st > 0.0:
            chin_w = (st ** 1.35) * (0.45 + 0.55 * (1.0 - abs(ct)))
            y_term += j_clamped * 0.075 * chin_w
            px_mod -= ct * mod * lat_scale * j_clamped * 0.035 * (st ** 1.2)
        pts.append((float(icx + hw * px_mod), float(icy + hh * y_term)))
    return pts


def _bezier_pts(
    p0: Tuple[float, float], p1: Tuple[float, float],
    p2: Tuple[float, float], p3: Tuple[float, float], steps: int = 32,
) -> List[Tuple[float, float]]:
    """Evaluates a cubic Bezier spline at `steps + 1` uniform parameter values."""
    steps = max(1, int(steps))
    pts: List[Tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        it = 1.0 - t
        x = it ** 3 * p0[0] + 3 * it ** 2 * t * p1[0] + 3 * it * t ** 2 * p2[0] + t ** 3 * p3[0]
        y = it ** 3 * p0[1] + 3 * it ** 2 * t * p1[1] + 3 * it * t ** 2 * p2[1] + t ** 3 * p3[1]
        pts.append((float(x), float(y)))
    return pts


def _draw_smooth_line(surf: Surface, col: Any, p1: Tuple[float, float], p2: Tuple[float, float], width: float) -> None:
    """Draws an anti-aliased line segment with rounded end caps onto `surf`."""
    canvas = surf.canvas if hasattr(surf, "canvas") else surf
    paint = skia.Paint(
        Color=_parse_color(col), Style=skia.Paint.kStroke_Style,
        StrokeWidth=max(1.0, float(width)), StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True,
    )
    canvas.drawLine(float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1]), paint)


def _px(obj: Any, camera: Any, surface: Optional[Surface] = None) -> Tuple[float, float]:
    """Resolves `obj.pos` into surface pixel coordinates with subpixel precision."""
    if surface is not None and hasattr(obj, "resolve_point"):
        x, y = obj.pos
        return obj.resolve_point(x, y, surface, camera)
    x, y = obj.pos
    if camera:
        x, y = camera.transform(x, y)
    elif surface is not None and hasattr(surface, "get_size"):
        sw, sh = surface.get_size()
        res_sc, vx, vy, _, _ = compute_viewport_fit(sw, sh)
        return float(vx + x * res_sc), float(vy + y * res_sc)
    return float(x), float(y)


def _eff_sc(base_scale: float, camera: Any, surface: Optional[Surface] = None) -> float:
    """Computes effective pixel scale accounting for camera zoom or logical surface fit."""
    if camera:
        return base_scale * getattr(camera, "zoom", 1.0)
    if surface is not None and hasattr(surface, "get_size"):
        canvas = getattr(surface, "canvas", None)
        if getattr(surface, "_is_logical_scaled", False) or (canvas is not None and getattr(canvas, "_is_logical_scaled", False)):
            return base_scale
        res_sc = compute_viewport_fit(*surface.get_size())[0]
        if canvas is not None and hasattr(canvas, "getTotalMatrix") and abs(res_sc - 1.0) > 1e-4:
            mat = canvas.getTotalMatrix()
            if abs(mat.getScaleX() - res_sc) < 1e-3 and abs(mat.getScaleY() - res_sc) < 1e-3:
                return base_scale
        return base_scale * res_sc
    return base_scale


def _draw_circle_alpha(surface: Surface, pos: Tuple[float, float], r: float, color: Any, opacity: float) -> None:
    """Draws a filled anti-aliased circle at `pos` with 0-255 `opacity`."""
    if r <= 0 or opacity <= 0:
        return
    canvas = surface.canvas if hasattr(surface, "canvas") else surface
    paint = skia.Paint(Color=_parse_color(color, opacity / 255.0), Style=skia.Paint.kFill_Style, AntiAlias=True)
    canvas.drawCircle(float(pos[0]), float(pos[1]), float(r), paint)


def _draw_ellipse_alpha(surface: Surface, rect: Any, color: Any, opacity: float) -> None:
    """Draws a filled anti-aliased oval filling `rect` with 0-255 `opacity`."""
    if rect.width <= 0 or rect.height <= 0 or opacity <= 0:
        return
    canvas = surface.canvas if hasattr(surface, "canvas") else surface
    paint = skia.Paint(Color=_parse_color(color, opacity / 255.0), Style=skia.Paint.kFill_Style, AntiAlias=True)
    sk_rect = skia.Rect.MakeXYWH(float(rect.x), float(rect.y), float(rect.width), float(rect.height))
    canvas.drawOval(sk_rect, paint)


def _intersect_lines_2d(
    a0: Tuple[float, float], a1: Tuple[float, float],
    b0: Tuple[float, float], b1: Tuple[float, float],
) -> Optional[Tuple[float, float, float, float]]:
    """Returns `(ix, iy, t_a, t_b)` for 2D lines A0->A1 and B0->B1, or `None` if parallel."""
    dax, day = a1[0] - a0[0], a1[1] - a0[1]
    dbx, dby = b1[0] - b0[0], b1[1] - b0[1]
    denom = dax * dby - day * dbx
    if abs(denom) < 1e-6:
        return None
    rx, ry = b0[0] - a0[0], b0[1] - a0[1]
    t_a = (rx * dby - ry * dbx) / denom
    t_b = (rx * day - ry * dax) / denom
    return (a0[0] + t_a * dax, a0[1] + t_a * day, t_a, t_b)


def _intersect_polylines_2d(
    poly_a: List[Tuple[float, float]],
    poly_b: List[Tuple[float, float]],
) -> Optional[Tuple[int, int, float, float]]:
    """Finds intersection `(seg_i, seg_j, ix, iy)` closest to the end of `poly_a` and start of `poly_b`."""
    best: Optional[Tuple[float, int, int, float, float]] = None
    for i in range(len(poly_a) - 1):
        a0, a1 = poly_a[i], poly_a[i + 1]
        for j in range(len(poly_b) - 1):
            hit = _intersect_lines_2d(a0, a1, poly_b[j], poly_b[j + 1])
            if hit is not None and -1e-4 <= hit[2] <= 1.0001 and -1e-4 <= hit[3] <= 1.0001:
                score = (len(poly_a) - 1 - (i + hit[2])) + (j + hit[3])
                if best is None or score < best[0]:
                    best = (score, i, j, hit[0], hit[1])
    if best is None:
        return None
    return (best[1], best[2], best[3], best[4])


__all__ = [
    "EAR_CREST_RATIO",
    "_bezier_pts",
    "_draw_circle_alpha",
    "_draw_ellipse_alpha",
    "_draw_smooth_line",
    "_eff_sc",
    "_intersect_lines_2d",
    "_intersect_polylines_2d",
    "_px",
    "get_cap_crown_width",
    "get_face_points",
]
