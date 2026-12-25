"""
Front-view hair contours, chignon bun dome, and hat-cutout clipping helpers.
"""

import math
from typing import Any, Dict, List, Optional, Tuple
import skia

from engine.core.surface import Surface
from .._geom_math import _bezier_pts, get_cap_crown_width, get_face_points
from ._hair_spikes import _draw_mohawk_spikes
from .._opts import shade_rgb
from ..config import CharacterConfig
from ..types import FaceShape, HairStyle


def _get_hair_shades(hair_rgb: Tuple[int, int, int], opacity: int = 255) -> Tuple[int, int, int]:
    """Returns `(main, shadow, dark)` Skia ARGB integer colors for hair rendering."""
    c_main = skia.ColorSetARGB(opacity, *hair_rgb)
    c_shadow = skia.ColorSetARGB(opacity, *shade_rgb(hair_rgb, 0.68))
    c_dark = skia.ColorSetARGB(opacity, *shade_rgb(hair_rgb, 0.45))
    return c_main, c_shadow, c_dark


def _draw_bun_chignon(canvas: Optional[skia.Canvas], cx: float, hw: float, hh: float, head_top: float, c_main: int, c_shadow: int, head_yaw: float = 0.0) -> None:
    """Draws the spherical chignon bun dome and gather root crease line with 3D posterior yaw parallax."""
    if canvas is None:
        return
    yaw = max(-1.0, min(1.0, float(head_yaw)))
    yaw_rad = yaw * 0.48
    bx_cx = cx - (hw * 0.18) * math.sin(yaw_rad)
    bun_rx, bun_ry, apex_y = hw * 0.225 * max(0.75, math.cos(yaw_rad)), hh * 0.140, head_top - hh * 0.046
    bun_cy, base_y, seam_arch = apex_y - bun_ry * 0.65, apex_y + hh * 0.006, hh * 0.014
    phi_c = math.asin(max(0.0, min(0.999, (base_y - bun_cy) / bun_ry)))
    angles = [math.pi + phi_c + i * (-2.0 * phi_c - math.pi) / 63.0 for i in range(64)]
    arc_pts = [(bx_cx + bun_rx * math.cos(a), bun_cy - bun_ry * math.sin(a)) for a in angles]

    bun_path = skia.Path()
    bun_path.moveTo(float(arc_pts[0][0]), float(arc_pts[0][1]))
    for p in arc_pts[1:]:
        bun_path.lineTo(float(p[0]), float(p[1]))
    bun_path.quadTo(float(bx_cx), float(base_y - seam_arch), float(arc_pts[0][0]), float(arc_pts[0][1]))
    bun_path.close()
    canvas.drawPath(bun_path, skia.Paint(Color=c_main, Style=skia.Paint.kFill_Style, AntiAlias=True))

    r_path = skia.Path()
    r_path.moveTo(float(arc_pts[0][0]), float(arc_pts[0][1]))
    r_path.quadTo(float(bx_cx), float(base_y - seam_arch), float(arc_pts[-1][0]), float(arc_pts[-1][1]))
    canvas.drawPath(r_path, skia.Paint(Color=c_shadow, Style=skia.Paint.kStroke_Style, StrokeWidth=max(2.4, hh * 0.011), AntiAlias=True, StrokeCap=skia.Paint.kRound_Cap))


def _crown_arch_pts(
    cx: float, hw: float, hh: float, head_top: float, ear_root_x: float,
    bot_y_start: float, burn_y: float, side_x: float, apex_y: float, temple_y: float, apex_pt: Optional[Tuple[float, float]] = None,
) -> List[Tuple[float, float]]:
    """Builds the symmetric outer cranial cap contour for short, side-part, medium, and bun styles."""
    ax_pt = (cx, apex_y) if apex_pt is None else apex_pt
    ctrl_l = (cx - hw * 0.35, apex_y + hh * 0.005) if apex_pt is None else (cx - hw * 0.32, apex_y + hh * 0.004)
    ctrl_r = (cx + hw * 0.35, apex_y + hh * 0.005) if apex_pt is None else (cx + hw * 0.34, apex_y + hh * 0.006)
    return (
        _bezier_pts((cx - ear_root_x, bot_y_start), (cx - side_x * 0.99, burn_y - hh * 0.10), (cx - side_x, temple_y + hh * 0.06), (cx - side_x, temple_y), steps=28)[:-1]
        + _bezier_pts((cx - side_x, temple_y), (cx - side_x * 0.98, head_top + hh * 0.08), ctrl_l, ax_pt, steps=36)[:-1]
        + _bezier_pts(ax_pt, ctrl_r, (cx + side_x * 0.98, head_top + hh * 0.08), (cx + side_x, temple_y), steps=36)[:-1]
        + _bezier_pts((cx + side_x, temple_y), (cx + side_x, temple_y + hh * 0.06), (cx + side_x * 0.99, burn_y - hh * 0.10), (cx + ear_root_x, bot_y_start), steps=28)
    )


def _hairline_sideburns(b: Dict[str, Any], mid_segs: List[Tuple[float, float]], recess_r: Tuple[float, float], recess_l: Tuple[float, float]) -> List[Tuple[float, float]]:
    """Attaches tapered right and left sideburns around foreground hairline points."""
    return (
        b["bot_r"]
        + _bezier_pts((b["cx"] + b["burn_inner_bot_x"], b["bot_y_start"]), (b["cx"] + b["burn_inner_mid_x"], b["burn_mid_y"]), (b["cx"] + b["burn_inner_top_x"], b["burn_top_y"]), recess_r, steps=28)[:-1]
        + mid_segs
        + _bezier_pts(recess_l, (b["cx"] - b["burn_inner_top_x"], b["burn_top_y"]), (b["cx"] - b["burn_inner_mid_x"], b["burn_mid_y"]), (b["cx"] - b["burn_inner_bot_x"], b["bot_y_start"]), steps=28)[:-1]
        + b["bot_l"]
    )


def _front_poly_short_side_medium(style: HairStyle, b: Dict[str, Any]) -> Tuple[List[Tuple[float, float]], int]:
    """Builds the front hair polygon for SHORT, SIDE_PART, and MEDIUM styles and returns `(poly, outer_count)`."""
    cx, hw, hh, ht = b["cx"], b["hw"], b["hh"], b["head_top"]
    temple_y = ht + hh * 0.18
    if style == HairStyle.SHORT:
        outer = _crown_arch_pts(cx, hw, hh, ht, b["ear_root_x"], b["bot_y_start"], b["burn_y"], hw * 0.535, ht - hh * 0.050, temple_y)
        rec_r, rec_l, mid = (cx + hw * 0.365, ht + hh * 0.215), (cx - hw * 0.365, ht + hh * 0.215), (cx, ht + hh * 0.248)
        mids = _bezier_pts(rec_r, (cx + hw * 0.26, ht + hh * 0.235), (cx + hw * 0.13, ht + hh * 0.245), mid, steps=32)[:-1] + _bezier_pts(mid, (cx - hw * 0.13, ht + hh * 0.245), (cx - hw * 0.26, ht + hh * 0.235), rec_l, steps=32)[:-1]
        return outer + _hairline_sideburns(b, mids, rec_r, rec_l), len(outer)
    if style == HairStyle.SIDE_PART:
        outer = _crown_arch_pts(cx, hw, hh, ht, b["ear_root_x"], b["bot_y_start"], b["burn_y"], hw * 0.535, ht - hh * 0.055, temple_y)
        rec_r, rec_l, part = (cx + hw * 0.375, ht + hh * 0.215), (cx - hw * 0.375, ht + hh * 0.210), (cx - hw * 0.06, ht + hh * 0.232)
        mids = _bezier_pts(rec_r, (cx + hw * 0.26, ht + hh * 0.255), (cx + hw * 0.08, ht + hh * 0.250), part, steps=32)[:-1] + _bezier_pts(part, (cx - hw * 0.20, ht + hh * 0.215), (cx - hw * 0.30, ht + hh * 0.210), rec_l, steps=32)[:-1]
        return outer + _hairline_sideburns(b, mids, rec_r, rec_l), len(outer)

    apex_y = ht - hh * 0.058
    outer = _crown_arch_pts(cx, hw, hh, ht, b["ear_root_x"], b["bot_y_start"], b["burn_y"], hw * 0.528, apex_y, temple_y, apex_pt=(cx + hw * 0.04, apex_y - hh * 0.008))
    rec_r, rec_l, dip = (cx + hw * 0.365, ht + hh * 0.205), (cx - hw * 0.365, ht + hh * 0.210), (cx - hw * 0.10, ht + hh * 0.230)
    mids = _bezier_pts(rec_r, (cx + hw * 0.22, ht + hh * 0.245), (cx + hw * 0.04, ht + hh * 0.245), dip, steps=32)[:-1] + _bezier_pts(dip, (cx - hw * 0.22, ht + hh * 0.215), (cx - hw * 0.30, ht + hh * 0.208), rec_l, steps=32)[:-1]
    return outer + _hairline_sideburns(b, mids, rec_r, rec_l), len(outer)


def _front_poly_spiky_bun_long(style: HairStyle, b: Dict[str, Any]) -> Tuple[List[Tuple[float, float]], int, int, int]:
    """Builds the front hair polygon for SPIKY, BUN, and LONG styles and returns `(poly, outer_count, inner_start, inner_end)`."""
    cx, hw, hh, ht = b["cx"], b["hw"], b["hh"], b["head_top"]
    if style == HairStyle.SPIKY:
        side_x, temple_y = hw * 0.528, ht + hh * 0.18
        spikes_top = (
            (cx - hw * 0.42, ht + hh * 0.05, cx - hw * 0.48, ht - hh * 0.07),
            (cx - hw * 0.30, ht - hh * 0.02, cx - hw * 0.35, ht - hh * 0.15),
            (cx - hw * 0.16, ht - hh * 0.05, cx - hw * 0.19, ht - hh * 0.20),
            (cx, ht - hh * 0.06, cx + hw * 0.02, ht - hh * 0.23),
            (cx + hw * 0.16, ht - hh * 0.05, cx + hw * 0.20, ht - hh * 0.19),
            (cx + hw * 0.30, ht - hh * 0.02, cx + hw * 0.36, ht - hh * 0.14),
            (cx + hw * 0.42, ht + hh * 0.05, cx + hw * 0.48, ht - hh * 0.07),
        )
        top_spikes_pts: List[Tuple[float, float]] = []
        for bx, by, tx, ty in spikes_top:
            top_spikes_pts.extend(((tx, ty), (bx + hw * 0.03, by + hh * 0.02)))
        outer_l = _bezier_pts((cx - b["ear_root_x"], b["bot_y_start"]), (cx - side_x, b["burn_y"] - hh * 0.10), (cx - side_x, temple_y + hh * 0.06), (cx - side_x, temple_y), steps=32)[:-1]
        outer_r = _bezier_pts((cx + side_x, temple_y), (cx + side_x, temple_y + hh * 0.06), (cx + side_x, b["burn_y"] - hh * 0.10), (cx + b["ear_root_x"], b["bot_y_start"]), steps=32)
        outer = outer_l + [(cx - side_x, temple_y)] + top_spikes_pts + [(cx + side_x, temple_y)] + outer_r
        in_start = len(outer_l) + 1
        in_end = in_start + len(top_spikes_pts)
        rec_r, rec_l = (cx + hw * 0.365, ht + hh * 0.215), (cx - hw * 0.365, ht + hh * 0.215)
        tufts = [
            rec_r, (cx + hw * 0.28, ht + hh * 0.27), (cx + hw * 0.21, ht + hh * 0.23), (cx + hw * 0.11, ht + hh * 0.285),
            (cx + hw * 0.02, ht + hh * 0.235), (cx - hw * 0.08, ht + hh * 0.28), (cx - hw * 0.18, ht + hh * 0.23),
            (cx - hw * 0.26, ht + hh * 0.27), rec_l,
        ]
        return outer + _hairline_sideburns(b, tufts, rec_r, rec_l), len(outer), in_start, in_end

    if style == HairStyle.BUN:
        cr_apex = (ht - hh * 0.046) - hh * 0.018
        outer = _crown_arch_pts(cx, hw, hh, ht, b["ear_root_x"], b["bot_y_start"], b["burn_y"], hw * 0.525, cr_apex, ht + hh * 0.18)
        fringe_dip, corner_r, corner_l = (cx - hw * 0.05, ht + hh * 0.245), (cx + hw * 0.355, ht + hh * 0.215), (cx - hw * 0.355, ht + hh * 0.218)
        tr_s, tr_t, tl_t, tl_s = (cx + hw * 0.388, ht + hh * 0.270), (cx + hw * 0.290, ht + hh * 0.226), (cx - hw * 0.290, ht + hh * 0.228), (cx - hw * 0.388, ht + hh * 0.270)
        mids = (
            _bezier_pts(tr_s, corner_r, (cx + hw * 0.335, ht + hh * 0.218), tr_t, steps=24)[:-1]
            + _bezier_pts(tr_t, (cx + hw * 0.20, ht + hh * 0.236), (cx + hw * 0.08, ht + hh * 0.248), fringe_dip, steps=32)[:-1]
            + _bezier_pts(fringe_dip, (cx - hw * 0.18, ht + hh * 0.240), (cx - hw * 0.24, ht + hh * 0.232), tl_t, steps=32)[:-1]
            + _bezier_pts(tl_t, (cx - hw * 0.335, ht + hh * 0.220), corner_l, tl_s, steps=24)[:-1]
        )
        return outer + _hairline_sideburns(b, mids, tr_s, tl_s), len(outer), -1, -1

    apex, w_flair, tip_y = (cx, ht - max(2.0, hh * 0.018)), hw * 0.59, ht + hh * 1.15
    ear_l, ear_r, tip_l, tip_r = (cx - w_flair, ht + hh * 0.46), (cx + w_flair + hw * 0.01, ht + hh * 0.46), (cx - hw * 0.46, tip_y), (cx + hw * 0.46, tip_y)
    left_outer = _bezier_pts(apex, (cx - hw * 0.35, apex[1] - max(1.0, hh * 0.003)), (cx - w_flair * 0.95, ht + hh * 0.20), ear_l, steps=36)[:-1] + _bezier_pts(ear_l, (cx - w_flair * 1.01, ht + hh * 0.72), (cx - w_flair * 0.90, ht + hh * 0.96), tip_l, steps=36)
    right_outer = _bezier_pts(apex, (cx + hw * 0.35, apex[1] - max(1.0, hh * 0.003)), (cx + w_flair * 0.94, ht + hh * 0.20), ear_r, steps=36)[:-1] + _bezier_pts(ear_r, (cx + w_flair * 1.01, ht + hh * 0.72), (cx + w_flair * 0.90, ht + hh * 0.96), tip_r, steps=36)
    tip_in_l, tip_in_r = (cx - 0.35 * hw, tip_y - hh * 0.04), (cx + 0.35 * hw, tip_y - hh * 0.04)
    tip_l_rnd = _bezier_pts(tip_l, (tip_l[0] + 0.04 * hw, tip_y + hh * 0.02), (tip_in_l[0] - 0.02 * hw, tip_y + hh * 0.01), tip_in_l, steps=28)
    tip_r_rnd = _bezier_pts(tip_in_r, (tip_in_r[0] + 0.02 * hw, tip_y + hh * 0.01), (tip_r[0] - 0.04 * hw, tip_y + hh * 0.02), tip_r, steps=28)
    p_part, p_temple_r = (cx - hw * 0.14, ht + hh * 0.22), (cx + 0.33 * hw, ht + hh * 0.34)
    inner = (
        _bezier_pts(tip_in_l, (cx - 0.35 * hw, ht + hh * 0.90), (cx - 0.40 * hw, ht + hh * 0.65), (cx - 0.40 * hw, ht + hh * 0.44), steps=36)[:-1]
        + _bezier_pts((cx - 0.40 * hw, ht + hh * 0.44), (cx - 0.36 * hw, ht + hh * 0.34), (cx - 0.26 * hw, ht + hh * 0.24), p_part, steps=36)[:-1]
        + _bezier_pts(p_part, (cx + 0.04 * hw, ht + hh * 0.24), (cx + 0.18 * hw, ht + hh * 0.28), p_temple_r, steps=36)[:-1]
        + _bezier_pts(p_temple_r, (cx + 0.40 * hw, ht + hh * 0.44), (cx + 0.40 * hw, ht + hh * 0.65), (cx + 0.35 * hw, ht + hh * 0.90), steps=36)[:-1]
        + _bezier_pts((cx + 0.35 * hw, ht + hh * 0.90), (cx + 0.35 * hw, tip_r[1] - hh * 0.08), (tip_in_r[0] - 0.02 * hw, tip_r[1] - hh * 0.05), tip_in_r, steps=36)
    )
    in_start = len(left_outer) + len(tip_l_rnd) - 1
    in_end = in_start + len(inner) - 1
    return left_outer + tip_l_rnd[1:] + inner[1:] + tip_r_rnd[1:] + right_outer[::-1], 0, in_start, in_end


def _build_head_x_bounds_lookup(
    face_shape: FaceShape, cx: float, cy: float, hw: float, hh: float, yaw: float,
    config: Optional[CharacterConfig] = None,
) -> Any:
    """Builds an O(1) scanline lookup `(hmin, hmax)` of the exact rotated head contour from `get_face_points`."""
    h_pts = get_face_points(face_shape, cx, cy, hw, hh, yaw=yaw, config=config)
    n_p = len(h_pts)
    if n_p < 3:
        return lambda _y: (None, None)
    y_lo = min(p[1] for p in h_pts)
    y_hi = max(p[1] for p in h_pts)
    y_span = max(1e-4, y_hi - y_lo)
    n_bins = 128
    hmins: List[Optional[float]] = [None] * (n_bins + 1)
    hmaxs: List[Optional[float]] = [None] * (n_bins + 1)
    inv_span = n_bins / y_span

    # Single O(N) sweep over contour edges recording exact min/max X at every scanline bin
    for idx_e in range(n_p):
        x1, y1 = h_pts[idx_e]
        x2, y2 = h_pts[(idx_e + 1) % n_p]
        if y1 == y2:
            continue
        if y1 > y2:
            x1, y1, x2, y2 = x2, y2, x1, y1
        b0 = max(0, int(math.ceil((y1 - y_lo) * inv_span)))
        b1 = min(n_bins, int(math.floor((y2 - y_lo) * inv_span)))
        dy = y2 - y1
        for bi in range(b0, b1 + 1):
            yb = y_lo + (bi / float(n_bins)) * y_span
            t_e = (yb - y1) / dy
            xb = x1 + t_e * (x2 - x1)
            cur_min = hmins[bi]
            cur_max = hmaxs[bi]
            if cur_min is None or xb < cur_min:
                hmins[bi] = xb
            if cur_max is None or xb > cur_max:
                hmaxs[bi] = xb

    def _bounds_at_y(y_val: float) -> Tuple[Optional[float], Optional[float]]:
        if y_val < y_lo or y_val > y_hi:
            return None, None
        f_b = (y_val - y_lo) * inv_span
        i0 = max(0, min(n_bins - 1, int(math.floor(f_b))))
        i1 = i0 + 1
        frac = f_b - i0
        mn0, mx0 = hmins[i0], hmaxs[i0]
        mn1, mx1 = hmins[i1], hmaxs[i1]
        if mn0 is not None and mn1 is not None and mx0 is not None and mx1 is not None:
            return mn0 + (mn1 - mn0) * frac, mx0 + (mx1 - mx0) * frac
        if mn0 is not None and mx0 is not None:
            return mn0, mx0
        if mn1 is not None and mx1 is not None:
            return mn1, mx1
        return None, None

    return _bounds_at_y


def _yaw_deform_hair_poly(
    pts: List[Tuple[float, float]], cx: float, hw: float, head_yaw: float, outer_count: int = 0,
    inner_start: int = -1, inner_end: int = -1, z_depth_scale: float = 1.0,
    head_top: Optional[float] = None, hh: Optional[float] = None,
    crown_z_scale: Optional[float] = None, is_long: bool = False,
    face_shape: Optional[FaceShape] = None, config: Optional[CharacterConfig] = None,
) -> List[Tuple[float, float]]:
    """Deforms a front-hair polygon on a true 3D cranial ellipsoid locked to the exact rotated head contour."""
    yaw = max(-1.0, min(1.0, float(head_yaw)))
    if hw <= 1e-4 or not pts:
        return pts
    yaw_rad = yaw * 0.48
    y_cos, y_sin = math.cos(yaw_rad), math.sin(yaw_rad)
    yaw2 = yaw ** 2
    ayaw = abs(yaw)

    if head_top is not None and hh is not None and hh > 1e-4:
        cy_head = float(head_top) + float(hh) * 0.5
        half_hh = float(hh) * 0.5
    else:
        ys = [p[1] for p in pts]
        min_y, max_y = min(ys), max(ys)
        span_y = max(1e-4, max_y - min_y)
        cy_head = min_y + span_y * 0.65
        half_hh = max(1e-4, span_y * 0.65)

    eff_face_shape = face_shape if face_shape is not None else (
        getattr(config, "face_shape", FaceShape.OVAL) if config is not None else FaceShape.OVAL
    )
    bounds_at_y = _build_head_x_bounds_lookup(
        eff_face_shape, cx, cy_head, hw, half_hh * 2.0, yaw, config=config,
    )

    rx_ell = max(1e-4, hw * 0.505)
    rz_base = hw * 0.335
    has_separate_crown = (outer_count > 0 and inner_start >= 0 and inner_end > inner_start and inner_end <= outer_count)

    def _outer_rim_x(lx_val: float, v_val: float) -> float:
        if ayaw <= 1e-4:
            return cx + lx_val
        s_cheek = 0.5 * (1.0 + math.tanh((v_val + 0.22) * 3.6))
        s_neck_ease = 1.0 - 0.38 * (0.5 * (1.0 + math.tanh((v_val - 0.45) * 2.4))) if is_long else 1.0
        eff_cheek = s_cheek * s_neck_ease
        cx_skull = cx + yaw * hw * (0.018 + 0.022 * eff_cheek)
        w_skull = 1.0 - (0.056 - 0.036 * eff_cheek) * yaw2
        # Asymmetric 3D cranial envelope: far brow/forehead hair compresses along the curve while near occiput stays full
        far_w = 0.5 + 0.5 * math.tanh(3.2 * (lx_val / max(1e-4, hw * 0.5)) * yaw)
        upper_w = 0.5 * (1.0 - math.tanh((v_val + 0.26) * 4.0))
        far_compress = 1.0 - (0.072 * upper_w + 0.004 * (1.0 - upper_w)) * ayaw * far_w
        near_occiput = 1.0 + (0.040 * upper_w + 0.018 * (1.0 - upper_w)) * ayaw * (1.0 - far_w)
        occ_shift = -y_sin * hw * 0.026 * (0.5 * (1.0 - math.tanh((v_val + 0.35) * 3.0)))
        return cx_skull + occ_shift + lx_val * w_skull * far_compress * near_occiput

    n_pts = len(pts)
    # Short/sideburn styles: outer_count+0 and n_pts-1 are outer ear-root anchors; +1 and -2 are sideburn bottom midpoints
    has_sideburn_tips = (outer_count > 0 and not is_long and (n_pts - outer_count) >= 6)
    inner_skin_lo = (outer_count + 2) if has_sideburn_tips else inner_start
    inner_skin_hi = (n_pts - 2) if has_sideburn_tips else inner_end
    skin_inset = hw * 0.008
    outer_pad = hw * 0.006

    out: List[Tuple[float, float]] = []
    for i, (px, py) in enumerate(pts):
        lx = px - cx
        # Normalized vertical coordinate along head (-1=crown apex, 0=mid-ear/cy, +1=chin)
        v = (py - cy_head) / half_hh
        x_outer_rim = _outer_rim_x(lx, v)

        is_crown_zone = has_separate_crown and (inner_start <= i < inner_end)
        is_forehead_inner = (
            (outer_count > 0 and i >= outer_count)
            or (not has_separate_crown and inner_start >= 0 and inner_start <= i < inner_end)
        )
        if is_crown_zone:
            if ayaw <= 1e-4:
                out.append((float(px), float(py)))
                continue
            z_sc = float(crown_z_scale if crown_z_scale is not None else z_depth_scale)
            u_c = min(1.0, abs(lx) / max(1e-4, hw * 0.505))
            # Tether coronal spike roots smoothly at lateral temples while rotating crown peaks gently
            t_c = max(0.0, (u_c - 0.72) / 0.28)
            t_c = t_c * t_c * (3.0 - 2.0 * t_c)
            z_pt = rz_base * z_sc * math.sqrt(max(0.0, 1.0 - min(1.0, (abs(lx) / rx_ell) ** 2)))
            nx_crown = cx + lx * y_cos + z_pt * y_sin
            nx = nx_crown * (1.0 - t_c) + x_outer_rim * t_c
            out.append((float(nx), float(py)))
        elif is_forehead_inner:
            # True 3D cranial ellipsoid depth shrinking smoothly toward crown (eliminates cylindrical forehead overshoot!)
            v_dome = max(-0.96, min(0.0, v))
            dome_rem = max(0.0, 1.0 - (v_dome * v_dome) * 0.72)
            if is_long:
                # Forehead center part sits at anterior brow plane (~0.94); temple/cheek curtain stays at z_depth_scale (~0.35)
                u_fore = min(1.0, abs(lx) / max(1e-4, hw * 0.24))
                lat_w = 1.0 - (u_fore * u_fore * (3.0 - 2.0 * u_fore))
                vert_w = 0.5 - 0.5 * math.tanh((v + 0.36) * 5.0)
                z_sc = z_depth_scale + (0.94 - z_depth_scale) * lat_w * vert_w
            else:
                z_sc = z_depth_scale

            z_rad2 = max(0.0, dome_rem - (lx / rx_ell) ** 2)
            z_pt = rz_base * z_sc * math.sqrt(z_rad2)
            jaw_follow = 0.0
            if is_long:
                # Follow rotated lower jaw/cheek cleanly so long face-framing inner edges never slice across the far jaw
                jaw_w = 0.5 * (1.0 + math.tanh((v - 0.32) * 3.0))
                jaw_follow = jaw_w * hw * 0.155 * y_sin

            nx_ell = cx + lx * y_cos + z_pt * y_sin + jaw_follow
            hmin, hmax = bounds_at_y(py)
            if has_sideburn_tips:
                if inner_skin_lo <= i < inner_skin_hi:
                    # Hard mathematical invariant: skin-facing inner hairline stays inside rotated head silhouette (0 gap!)
                    nx = max(hmin + skin_inset, min(hmax - skin_inset, nx_ell)) if (hmin is not None and hmax is not None) else nx_ell
                else:
                    nx = x_outer_rim
                    if hmin is not None and hmax is not None and v < 0.15:
                        if lx > 0.0:
                            nx = max(nx, hmax + outer_pad)
                        elif lx < 0.0:
                            nx = min(nx, hmin - outer_pad)
            else:
                # Long-hair inner face-framing edge: guarantee zero gap on upper forehead/temple scalp (v <= 0.08)
                lim_l = _outer_rim_x(-hw * 0.502, v)
                lim_r = _outer_rim_x(+hw * 0.502, v)
                u_lat = min(1.0, abs(lx) / max(1e-4, hw * 0.505))
                r_t = max(0.0, (u_lat - 0.90) / 0.10)
                t_rim = r_t * r_t * (3.0 - 2.0 * r_t)
                nx = nx_ell * (1.0 - t_rim) + x_outer_rim * t_rim
                if v <= 0.08 and hmin is not None and hmax is not None:
                    nx = max(hmin + skin_inset, min(hmax - skin_inset, nx))
                nx = max(lim_l, min(lim_r, nx))
            out.append((float(nx), float(py)))
        else:
            nx = x_outer_rim
            # Guarantee outer hair cap never drops inside rotated head contour on upper skull/sideburns
            if v < 0.15:
                hmin, hmax = bounds_at_y(py)
                if hmin is not None and hmax is not None:
                    if lx > 0.0:
                        nx = max(nx, hmax + outer_pad)
                    elif lx < 0.0:
                        nx = min(nx, hmin - outer_pad)
            out.append((float(nx), float(py)))

    # Keep rounded sideburn bottom tip midpoints centered cleanly between outer & inner sideburn anchors
    if has_sideburn_tips:
        out[outer_count + 1] = (0.5 * (out[outer_count][0] + out[outer_count + 2][0]), out[outer_count + 1][1])
        out[n_pts - 2] = (0.5 * (out[n_pts - 3][0] + out[n_pts - 1][0]), out[n_pts - 2][1])
    return out


def _uses_parametric_textured_hair(style: Optional[HairStyle], config: Optional[CharacterConfig]) -> bool:
    """Returns True when Phase 3 parametric hair texture/length/volume/part overrides are active."""
    if config is None or style in (HairStyle.BALD, HairStyle.MOHAWK, None):
        return False
    tex = str(getattr(config, "hair_texture", "straight") or "straight").strip().lower()
    hlen = getattr(config, "hair_length", None)
    if tex in ("wavy", "curly", "coily") and (style in (HairStyle.LONG, HairStyle.MEDIUM) or (hlen is not None and float(hlen) >= 0.42)):
        return True
    if style == HairStyle.LONG and (
        hlen is not None
        or abs(float(getattr(config, "hair_part_position", 0.0))) > 0.02
        or abs(float(getattr(config, "hair_volume", 1.0)) - 1.0) > 0.02
    ):
        return True
    return False


def _build_parametric_cascading_hair_poly(
    cx: float, hw: float, hh: float, ht: float, config: CharacterConfig,
) -> Tuple[List[Tuple[float, float]], int, int]:
    """Builds a generalized C1-smooth cascading hair silhouette parameterized by texture, length, volume, and part."""
    tex = str(getattr(config, "hair_texture", "straight") or "straight").strip().lower()
    raw_len = getattr(config, "hair_length", None)
    length_norm = 0.75 if raw_len is None else max(0.25, min(1.0, float(raw_len)))
    vol = max(0.65, min(1.55, float(getattr(config, "hair_volume", 1.0))))
    part = max(-1.0, min(1.0, float(getattr(config, "hair_part_position", 0.0))))

    # Vertical span: 0.25 (bob/jaw ~0.92*hh) .. 0.75 (Flávia collarbone-chest ~1.49*hh) .. 1.00 (waist ~1.82*hh)
    tip_y_frac = 0.62 + length_norm * 1.16
    # Wave amplitude & frequency by hair texture
    wave_amp_map = {"straight": 0.008, "wavy": 0.032, "curly": 0.052, "coily": 0.044}
    wave_cycles_map = {"straight": 1.0, "wavy": 3.5, "curly": 5.5, "coily": 8.0}
    w_amp = wave_amp_map.get(tex, 0.030) * hw * (0.70 + 0.30 * vol)
    w_cyc = wave_cycles_map.get(tex, 3.5) * (0.65 + 0.50 * length_norm)
    width_scale = 0.52 + 0.088 * vol + (0.022 if tex == "curly" else (0.045 if tex == "coily" else 0.0))

    apex = (cx - part * 0.08 * hw, ht - max(2.2, hh * (0.022 + 0.016 * (vol - 1.0))))
    ear_l = (cx - width_scale * hw, ht + hh * 0.48)
    ear_r = (cx + (width_scale + 0.006) * hw, ht + hh * 0.48)

    def _side_cascade(sign: float) -> List[Tuple[float, float]]:
        ear_pt = ear_r if sign > 0 else ear_l
        ctrl_a = (cx + sign * (0.32 + 0.03 * (1.0 if sign > 0 else 0.0)) * hw, apex[1] + hh * 0.006)
        ctrl_b = (cx + sign * (width_scale * 0.96) * hw, ht + hh * 0.21)
        crown = _bezier_pts(apex, ctrl_a, ctrl_b, ear_pt, steps=28)[:-1]
        n_steps = 72
        cascade: List[Tuple[float, float]] = []
        y0 = ht + hh * 0.48
        y1 = ht + hh * tip_y_frac
        for k in range(n_steps + 1):
            t = k / float(n_steps)
            py = y0 + (y1 - y0) * t
            # Smooth taper toward curl tips with rhythmic wave crests along the outer contour
            base_w = (width_scale * (1.0 - 0.14 * (t ** 1.35)) - 0.12 * (t ** 3.2)) * hw
            wave_env = math.sin(math.pi * min(1.0, t * 1.08))
            wave = w_amp * wave_env * math.sin(2.0 * math.pi * w_cyc * t)
            px = cx + sign * (base_w + wave)
            cascade.append((float(px), float(py)))
        return crown + cascade

    outer_l = _side_cascade(-1.0)
    outer_r = _side_cascade(1.0)
    tip_l = outer_l[-1]
    tip_r = outer_r[-1]
    tip_in_l = (cx - 0.308 * hw, ht + hh * (tip_y_frac - 0.09))
    tip_in_r = (cx + 0.308 * hw, ht + hh * (tip_y_frac - 0.09))
    tip_l_rnd = _bezier_pts(tip_l, (tip_l[0] + 0.038 * hw, tip_l[1] + hh * 0.006), (tip_in_l[0] - 0.020 * hw, tip_in_l[1] + hh * 0.055), tip_in_l, steps=18)
    tip_r_rnd = _bezier_pts(tip_in_r, (tip_in_r[0] + 0.020 * hw, tip_in_r[1] + hh * 0.055), (tip_r[0] - 0.038 * hw, tip_r[1] + hh * 0.006), tip_r, steps=18)

    # Parting point shifts continuously with `hair_part_position` (-1..+1)
    p_part = (cx + part * 0.32 * hw, ht + hh * 0.205)
    cheek_l = (cx - 0.396 * hw, ht + hh * 0.44)
    cheek_r = (cx + 0.402 * hw, ht + hh * 0.44)
    jaw_l = (cx - 0.372 * hw, ht + hh * 0.76)
    jaw_r = (cx + 0.372 * hw, ht + hh * 0.76)
    neck_l = (cx - 0.328 * hw, ht + hh * min(1.08, tip_y_frac - 0.22))
    neck_r = (cx + 0.328 * hw, ht + hh * min(1.08, tip_y_frac - 0.22))
    chest_y = ht + hh * min(1.26, tip_y_frac - 0.12)
    chest_l = (cx - 0.354 * hw, chest_y)
    chest_r = (cx + 0.354 * hw, chest_y)

    inner = (
        _bezier_pts(tip_in_l, (cx - 0.304 * hw, 0.5 * (tip_in_l[1] + chest_y)), (cx - 0.348 * hw, chest_y + hh * 0.04), chest_l, steps=14)[:-1]
        + _bezier_pts(chest_l, (cx - 0.358 * hw, 0.5 * (chest_y + neck_l[1])), (cx - 0.326 * hw, neck_l[1] + hh * 0.05), neck_l, steps=14)[:-1]
        + _bezier_pts(neck_l, (cx - 0.336 * hw, 0.5 * (neck_l[1] + jaw_l[1])), (cx - 0.362 * hw, jaw_l[1] + hh * 0.08), jaw_l, steps=16)[:-1]
        + _bezier_pts(jaw_l, (cx - 0.388 * hw, ht + hh * 0.65), (cx - 0.398 * hw, ht + hh * 0.54), cheek_l, steps=18)[:-1]
        + _bezier_pts(cheek_l, (cx - 0.365 * hw, ht + hh * 0.29), (p_part[0] - 0.13 * hw, ht + hh * 0.212), p_part, steps=22)[:-1]
        + _bezier_pts(p_part, (p_part[0] + 0.18 * hw, ht + hh * 0.202), (cx + 0.33 * hw, ht + hh * 0.236), cheek_r, steps=26)[:-1]
        + _bezier_pts(cheek_r, (cx + 0.398 * hw, ht + hh * 0.54), (cx + 0.388 * hw, ht + hh * 0.65), jaw_r, steps=18)[:-1]
        + _bezier_pts(jaw_r, (cx + 0.362 * hw, jaw_r[1] + hh * 0.08), (cx + 0.336 * hw, 0.5 * (neck_r[1] + jaw_r[1])), neck_r, steps=16)[:-1]
        + _bezier_pts(neck_r, (cx + 0.326 * hw, neck_r[1] + hh * 0.05), (cx + 0.358 * hw, 0.5 * (chest_y + neck_r[1])), chest_r, steps=14)[:-1]
        + _bezier_pts(chest_r, (cx + 0.348 * hw, chest_y + hh * 0.04), (cx + 0.304 * hw, 0.5 * (tip_in_r[1] + chest_y)), tip_in_r, steps=14)
    )
    full_poly = outer_l + tip_l_rnd[1:] + inner[1:] + tip_r_rnd[1:] + outer_r[::-1]
    in_s = len(outer_l) + len(tip_l_rnd) - 1
    in_e = len(full_poly) - (len(outer_r) + len(tip_r_rnd) - 1)
    return full_poly, in_s, in_e


def _draw_parametric_bangs(
    canvas: Optional[skia.Canvas],
    cx: float, hw: float, hh: float, ht: float,
    config: Optional[CharacterConfig],
    hair_rgb: Tuple[int, int, int],
    head_yaw: float = 0.0,
) -> None:
    """Draws optional parametric bangs (side_sweep, curtain, straight, spiky) anchored to the forehead hairline."""
    if canvas is None or config is None:
        return
    bangs = str(getattr(config, "hair_bangs", "none") or "none").strip().lower()
    if bangs in ("", "none"):
        return
    yaw = max(-1.0, min(1.0, float(head_yaw)))
    yaw_r = yaw * 0.48
    yc, ys = math.cos(yaw_r), math.sin(yaw_r)
    part = max(-1.0, min(1.0, float(getattr(config, "hair_part_position", 0.0))))
    bx = cx + hw * 0.24 * ys
    bw = hw * 0.44 * max(0.72, yc)
    top_y = ht + hh * 0.14
    bot_y = ht + hh * 0.35
    c_main, c_shadow, _ = _get_hair_shades(hair_rgb, 255)

    p = skia.Path()
    if bangs == "straight":
        p.moveTo(float(bx - bw), float(top_y))
        p.lineTo(float(bx + bw), float(top_y))
        p.lineTo(float(bx + bw * 0.96), float(bot_y))
        p.quadTo(float(bx), float(bot_y + hh * 0.025), float(bx - bw * 0.96), float(bot_y))
        p.close()
    elif bangs == "side_sweep":
        sgn = 1.0 if part <= 0.0 else -1.0
        px_origin = bx - sgn * bw * 0.55
        p.moveTo(float(px_origin), float(top_y))
        p.quadTo(float(bx + sgn * bw * 0.35), float(top_y - hh * 0.02), float(bx + sgn * bw), float(top_y + hh * 0.10))
        p.quadTo(float(bx + sgn * bw * 0.55), float(bot_y + hh * 0.04), float(bx - sgn * bw * 0.25), float(bot_y - hh * 0.02))
        p.quadTo(float(px_origin), float(top_y + hh * 0.10), float(px_origin), float(top_y))
        p.close()
    elif bangs == "curtain":
        part_x = bx + part * bw * 0.45
        for side in (-1.0, 1.0):
            cp = skia.Path()
            cp.moveTo(float(part_x), float(top_y))
            cp.quadTo(float(part_x + side * bw * 0.45), float(top_y + hh * 0.02), float(bx + side * bw), float(bot_y + hh * 0.06))
            cp.quadTo(float(part_x + side * bw * 0.55), float(bot_y + hh * 0.02), float(part_x + side * bw * 0.12), float(top_y + hh * 0.14))
            cp.close()
            p.addPath(cp)
    elif bangs == "spiky":
        p.moveTo(float(bx - bw), float(top_y))
        p.lineTo(float(bx + bw), float(top_y))
        n_spikes = 5
        for k in range(n_spikes):
            t0 = 1.0 - (k / float(n_spikes))
            t1 = 1.0 - ((k + 1) / float(n_spikes))
            tm = 0.5 * (t0 + t1)
            x_tip = bx - bw + 2.0 * bw * tm
            x_val = bx - bw + 2.0 * bw * t1
            p.lineTo(float(x_tip), float(bot_y + hh * (0.04 if k % 2 == 0 else 0.01)))
            p.lineTo(float(x_val), float(top_y + hh * 0.11))
        p.close()
    else:
        return

    canvas.drawPath(p, skia.Paint(Color=c_main, Style=skia.Paint.kFill_Style, AntiAlias=True))
    canvas.drawPath(p, skia.Paint(Color=c_shadow, Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.6, hh * 0.004), AntiAlias=True))


def _get_hair_front_path(
    cx4: float, hw4: float, hh4: float, head_top4: float, style: HairStyle, head_yaw: float = 0.0,
    face_shape: Optional[FaceShape] = None, config: Optional[CharacterConfig] = None,
) -> Optional[skia.Path]:
    """Returns the vector `skia.Path` for the front hair silhouette with 3D cranial yaw deformation, or `None` for bald/mohawk."""
    if style in (HairStyle.BALD, HairStyle.MOHAWK, None):
        return None
    cx, hw, hh, ht = float(cx4), float(hw4), float(hh4), float(head_top4)
    ear_root_x, burn_y, burn_top_y = hw * 0.505, ht + hh * 0.560, ht + hh * 0.420
    burn_inner_top_x, burn_inner_mid_x, burn_inner_bot_x = hw * 0.420, hw * 0.455, hw * 0.465
    bot_y_start = burn_y - hh * 0.006
    b = {
        "cx": cx, "hw": hw, "hh": hh, "head_top": ht, "ear_root_x": ear_root_x,
        "burn_y": burn_y, "burn_top_y": burn_top_y, "burn_mid_y": ht + hh * (0.420 + 0.560) * 0.5,
        "burn_inner_top_x": burn_inner_top_x, "burn_inner_mid_x": burn_inner_mid_x, "burn_inner_bot_x": burn_inner_bot_x,
        "bot_y_start": bot_y_start,
        "bot_r": [(cx + ear_root_x, bot_y_start), (cx + (ear_root_x + burn_inner_bot_x) * 0.5, burn_y), (cx + burn_inner_bot_x, bot_y_start)],
        "bot_l": [(cx - burn_inner_bot_x, bot_y_start), (cx - (ear_root_x + burn_inner_bot_x) * 0.5, burn_y), (cx - ear_root_x, bot_y_start)],
    }
    if _uses_parametric_textured_hair(style, config):
        full_poly, in_s, in_e = _build_parametric_cascading_hair_poly(cx, hw, hh, ht, config)  # type: ignore[arg-type]
        full_poly = _yaw_deform_hair_poly(
            full_poly, cx, hw, head_yaw, inner_start=in_s, inner_end=in_e, z_depth_scale=0.35,
            head_top=ht, hh=hh, is_long=True, face_shape=face_shape, config=config,
        )
    elif style in (HairStyle.SHORT, HairStyle.SIDE_PART, HairStyle.MEDIUM):
        full_poly, n_outer = _front_poly_short_side_medium(style, b)
        full_poly = _yaw_deform_hair_poly(
            full_poly, cx, hw, head_yaw, outer_count=n_outer, head_top=ht, hh=hh,
            face_shape=face_shape, config=config,
        )
    elif style in (HairStyle.SPIKY, HairStyle.BUN, HairStyle.LONG):
        full_poly, n_outer, in_s, in_e = _front_poly_spiky_bun_long(style, b)
        if style == HairStyle.BUN:
            full_poly = _yaw_deform_hair_poly(
                full_poly, cx, hw, head_yaw, outer_count=n_outer, head_top=ht, hh=hh,
                face_shape=face_shape, config=config,
            )
        elif style == HairStyle.SPIKY:
            full_poly = _yaw_deform_hair_poly(
                full_poly, cx, hw, head_yaw, outer_count=n_outer, inner_start=in_s, inner_end=in_e,
                z_depth_scale=1.0, crown_z_scale=0.45, head_top=ht, hh=hh,
                face_shape=face_shape, config=config,
            )
        else:
            full_poly = _yaw_deform_hair_poly(
                full_poly, cx, hw, head_yaw, inner_start=in_s, inner_end=in_e, z_depth_scale=0.36,
                head_top=ht, hh=hh, is_long=True, face_shape=face_shape, config=config,
            )
    else:
        return None

    path = skia.Path()
    path.moveTo(float(full_poly[0][0]), float(full_poly[0][1]))
    for p in full_poly[1:]:
        path.lineTo(float(p[0]), float(p[1]))
    path.close()
    return path


def _draw_hair_25d_volume(
    canvas: skia.Canvas,
    path: skia.Path,
    cx4: float,
    hw4: float,
    hh4: float,
    head_top4: float,
    hair_rgb: Tuple[int, int, int],
    config: CharacterConfig,
    is_back: bool = False,
    head_yaw: float = 0.0,
) -> None:
    """Applies subtle 2.5D cranial crown sheen, depth falloff, and forehead drop shadow for hair."""
    if canvas is None or (config is not None and not getattr(config, "enable_25d", True)):
        return
    depth = max(0.0, float(getattr(config, "depth_intensity", 1.0) if config else 1.0))
    if depth <= 0.01:
        return
    ang_rad = math.radians(float(getattr(config, "light_angle", -42.0) if config else -42.0))
    kx_h, ky_h = math.cos(ang_rad), math.sin(ang_rad)
    vx_h, vy_h, vz_h = kx_h * 0.72, ky_h * 0.68, 0.78
    lx_h = vx_h / max(1e-6, math.sqrt(vx_h * vx_h + vy_h * vy_h + vz_h * vz_h))
    # Fixed world-space studio light tracks rotated cranial envelope center coherently with face dome & 3D suit
    yaw_c = max(-1.0, min(1.0, float(head_yaw)))
    yaw_x = (-yaw_c if is_back else yaw_c) * hw4 * 0.020
    hi_x = cx4 + lx_h * hw4 * 0.28 + yaw_x
    hi_y = head_top4 + hh4 * (0.28 if is_back else 0.14)
    rad = max(4.0, max(hw4, hh4) * (0.68 if is_back else 0.62))
    custom_hi = getattr(config, "hair_highlight_color", None) if config is not None else None
    if custom_hi is not None:
        hi_col = (int(custom_hi[0]), int(custom_hi[1]), int(custom_hi[2]))
    else:
        hi_col = tuple(min(255, int(round(c + (255 - c) * 0.18))) for c in hair_rgb[:3])
    sh_col = shade_rgb(hair_rgb, 0.56)

    canvas.save()
    canvas.clipPath(path, doAntiAlias=True)
    crown_grad = skia.GradientShader.MakeRadial(
        center=skia.Point(float(hi_x), float(hi_y)),
        radius=float(rad),
        colors=[
            skia.ColorSetARGB(int(round(min(255, 76 * depth))), *hi_col),
            skia.ColorSetARGB(0, *hair_rgb[:3]),
            skia.ColorSetARGB(int(round(min(255, (72 if is_back else 58) * depth))), *sh_col),
        ],
        positions=[0.0, 0.48, 1.0],
        mode=skia.TileMode.kClamp,
    )
    canvas.drawPath(path, skia.Paint(Shader=crown_grad, AntiAlias=True))
    canvas.restore()


def _draw_hair_front_view(
    surface: Surface, cx4: float, hw4: float, hh4: float, head_top4: float,
    config: CharacterConfig, hair_rgb: Tuple[int, int, int], head_yaw: float = 0.0,
) -> None:
    """Renders front-view hairstyles onto `surface.canvas` with 3D yaw deformation and 2.5D volume."""
    style = config.hair_style
    if style == HairStyle.MOHAWK:
        _draw_mohawk_spikes(surface, int(round(cx4)), int(round(hw4)), int(hh4), int(head_top4), config, hair_rgb, head_yaw=head_yaw)
        return
    c_main, c_shadow, _ = _get_hair_shades(hair_rgb, 255)
    canvas = getattr(surface, "canvas", surface)
    path = _get_hair_front_path(
        cx4, hw4, hh4, head_top4, style, head_yaw=head_yaw,
        face_shape=getattr(config, "face_shape", FaceShape.OVAL) if config is not None else FaceShape.OVAL,
        config=config,
    )
    if path:
        if getattr(config, "enable_25d", True) and style not in (HairStyle.BALD, HairStyle.MOHAWK, None):
            # Exact rotated head-contour clipped hairline contact shadow cast away from fixed studio key light (0 bleed!)
            yaw = max(-1.0, min(1.0, float(head_yaw)))
            ang_s = math.radians(float(getattr(config, "light_angle", -42.0) if config else -42.0))
            vx_s, vy_s, vz_s = math.cos(ang_s) * 0.72, math.sin(ang_s) * 0.68, 0.78
            inv_ns = 1.0 / max(1e-6, math.sqrt(vx_s * vx_s + vy_s * vy_s + vz_s * vz_s))
            lx_s, ly_s = vx_s * inv_ns, vy_s * inv_ns
            f_shape = getattr(config, "face_shape", FaceShape.OVAL) if config is not None else FaceShape.OVAL
            h_pts_sh = get_face_points(
                f_shape, float(cx4), float(head_top4) + float(hh4) * 0.5, float(hw4), float(hh4),
                yaw=yaw, config=config,
            )
            head_clip = skia.Path()
            if h_pts_sh:
                head_clip.moveTo(float(h_pts_sh[0][0]), float(h_pts_sh[0][1]))
                for pt_h in h_pts_sh[1:]:
                    head_clip.lineTo(float(pt_h[0]), float(pt_h[1]))
                head_clip.close()
            canvas.save()
            if h_pts_sh:
                canvas.clipPath(head_clip, doAntiAlias=True)
            canvas.clipRect(skia.Rect.MakeXYWH(
                float(cx4) - float(hw4) * 0.70, float(head_top4 + hh4 * 0.04),
                float(hw4) * 1.40, float(hh4 * 0.56),
            ))
            canvas.translate(float(-lx_s * hw4 * 0.012), float(max(0.8, -ly_s * hh4 * 0.024)))
            canvas.drawPath(
                path,
                skia.Paint(
                    Color=skia.ColorSetARGB(30, 35, 18, 8),
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(max(0.9, hh4 * 0.011))),
                    AntiAlias=True,
                ),
            )
            canvas.restore()
        canvas.drawPath(path, skia.Paint(Color=c_main, Style=skia.Paint.kFill_Style, AntiAlias=True))
        _draw_hair_25d_volume(canvas, path, cx4, hw4, hh4, head_top4, hair_rgb, config, is_back=False, head_yaw=head_yaw)
    _draw_parametric_bangs(canvas, float(cx4), float(hw4), float(hh4), float(head_top4), config, hair_rgb, head_yaw=head_yaw)
    if style == HairStyle.BUN:
        _draw_bun_chignon(canvas, float(cx4), float(hw4), float(hh4), float(head_top4), c_main, c_shadow, head_yaw=head_yaw)


def _get_hat_hair_cutout_paths(
    cx4: float, hw4: float, hh4: float, head_top4: float, hat_style: str, back_view: bool, hair_style: Optional[HairStyle] = None,
) -> Tuple[Optional[skia.Path], Optional[skia.Rect]]:
    """Computes vector difference clip paths so hair never protrudes above or outside hats."""
    cx_f, hw_f, hh_f, top_f = float(cx4), float(hw4), float(hh4), float(head_top4)
    if hat_style == "cap":
        crown_w4, apex_y4, base_y4 = float(get_cap_crown_width(hw_f, hair_style)), top_f - hh_f * 0.08, top_f + hh_f * 0.19
        half_w = crown_w4 * 0.5
        left_dome = _bezier_pts((cx_f - half_w, base_y4), (cx_f - half_w - max(1.0, hw_f * 0.008), base_y4 - (base_y4 - apex_y4) * 0.45), (cx_f - crown_w4 * 0.26, apex_y4), (cx_f, apex_y4), steps=16)
        dome_outer = left_dome[:-1] + [(cx_f + (cx_f - pt[0]), pt[1]) for pt in left_dome[::-1]]
    elif hat_style == "beanie":
        crown_w4, apex_y4, base_y4 = hw_f * 1.10, top_f - hh_f * 0.14, top_f + hh_f * 0.22
        half_cw = crown_w4 * 0.5
        dome_outer = [
            (cx_f - half_cw, base_y4), (cx_f - half_cw - max(1.0, hw_f * 0.01), top_f + hh_f * 0.02),
            (cx_f - crown_w4 * 0.42, apex_y4 + hh_f * 0.04), (cx_f - crown_w4 * 0.20, apex_y4),
            (cx_f, apex_y4 - max(1.0, hh_f * 0.005)), (cx_f + crown_w4 * 0.20, apex_y4),
            (cx_f + crown_w4 * 0.42, apex_y4 + hh_f * 0.04), (cx_f + half_cw + max(1.0, hw_f * 0.01), top_f + hh_f * 0.02),
            (cx_f + half_cw, base_y4),
        ]
    elif hat_style == "top_hat":
        crown_h4, base_y4 = hh_f * 0.62, top_f + hh_f * 0.11
        crown_top_y4, waist_y4 = base_y4 - crown_h4, base_y4 - crown_h4 * 0.48
        cw_top, cw_waist, cw_bot = hw_f * 0.78, hw_f * 0.69, hw_f * 0.72
        dome_outer = [
            (cx_f - cw_bot * 0.5, base_y4), (cx_f - cw_waist * 0.5, waist_y4), (cx_f - cw_top * 0.5, crown_top_y4),
            (cx_f, crown_top_y4 - max(2.0, hh_f * 0.04)), (cx_f + cw_top * 0.5, crown_top_y4),
            (cx_f + cw_waist * 0.5, waist_y4), (cx_f + cw_bot * 0.5, base_y4),
        ]
    else:
        return None, None

    sky_poly = [(-1e6, -1e6), (1e6, -1e6), (1e6, base_y4)] + dome_outer[::-1] + [(-1e6, base_y4)]
    p_sky = skia.Path()
    p_sky.moveTo(float(sky_poly[0][0]), float(sky_poly[0][1]))
    for p in sky_poly[1:]:
        p_sky.lineTo(float(p[0]), float(p[1]))
    p_sky.close()

    clear_rect = None
    if hat_style == "cap" and not back_view:
        crown_w4 = float(get_cap_crown_width(hw_f, hair_style))
        front_lip_y = base_y4 - max(2.0, hh_f * 0.012) + hh_f * 0.14
        mask_w = crown_w4 * 0.68
        clear_rect = skia.Rect.MakeXYWH(float(cx_f - mask_w * 0.5), float(top_f), float(mask_w), float(front_lip_y - top_f))
    return p_sky, clear_rect


__all__ = ["_draw_bun_chignon", "_draw_hair_25d_volume", "_draw_hair_front_view", "_get_hair_front_path", "_get_hair_shades", "_get_hat_hair_cutout_paths"]
