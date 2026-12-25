"""
Posterior cranial hair coverage, long-hair back drape, and back-view style renderers.
"""

from typing import List, Tuple
import skia

from engine.core.surface import Surface
from .._geom_math import _bezier_pts, get_face_points
from ._hair_front import _draw_bun_chignon, _draw_hair_25d_volume, _get_hair_shades
from ._hair_spikes import _draw_mohawk_back_view, _draw_spiky_back_view
from ..config import CharacterConfig
from ..types import FaceShape, HairStyle


def _draw_head_mask(mask_surf: Surface, icx: float, icy: float, hw: float, hh: float, face_shape: FaceShape) -> None:
    """Draws the head shape as a solid white mask used for clipping hair."""
    mask_surf.draw_polygon(get_face_points(face_shape, icx, icy, hw, hh), (255, 255, 255, 255))


def _build_long_hair_back_polygon(
    cx4: float, hw4: float, hh4: float, head_top4: float,
    length_override: float = 0.0, volume: float = 1.0,
) -> List[Tuple[float, float]]:
    """Computes a C1-continuous vector contour for posterior long-hair drape."""
    apex = (cx4, head_top4 - max(2.0, hh4 * 0.018))
    vol_c = max(0.65, min(1.55, float(volume)))
    w_flair = (0.59 * (0.85 + 0.15 * vol_c)) * hw4
    tip_frac = (0.62 + max(0.25, min(1.0, float(length_override))) * 1.16 - 0.06) if length_override > 0.0 else 1.15
    tip_y = head_top4 + hh4 * tip_frac
    ear_l, ear_r = (cx4 - w_flair, head_top4 + hh4 * 0.46), (cx4 + w_flair + 0.01 * hw4, head_top4 + hh4 * 0.46)
    p_pre_l, p_pre_r = (cx4 - 0.47 * hw4, tip_y - hh4 * 0.05), (cx4 + 0.47 * hw4, tip_y - hh4 * 0.05)

    left_outer = (
        _bezier_pts(apex, (cx4 - 0.35 * hw4, apex[1] - max(1.0, hh4 * 0.003)), (cx4 - w_flair * 0.95, head_top4 + hh4 * 0.20), ear_l, steps=36)[:-1]
        + _bezier_pts(ear_l, (cx4 - w_flair * 1.01, head_top4 + hh4 * 0.72), (cx4 - w_flair * 0.90, head_top4 + hh4 * 0.96), p_pre_l, steps=36)
    )
    right_outer = (
        _bezier_pts(apex, (cx4 + 0.35 * hw4, apex[1] - max(1.0, hh4 * 0.003)), (cx4 + w_flair * 0.94, head_top4 + hh4 * 0.20), ear_r, steps=36)[:-1]
        + _bezier_pts(ear_r, (cx4 + w_flair * 1.01, head_top4 + hh4 * 0.72), (cx4 + w_flair * 0.90, head_top4 + hh4 * 0.96), p_pre_r, steps=36)
    )
    corner_r = _bezier_pts(p_pre_r, (cx4 + 0.46 * hw4, tip_y + hh4 * 0.015), (cx4 + 0.40 * hw4, tip_y + hh4 * 0.025), (cx4 + 0.32 * hw4, tip_y + hh4 * 0.030), steps=24)
    bottom_arc = _bezier_pts((cx4 + 0.32 * hw4, tip_y + hh4 * 0.030), (cx4 + 0.16 * hw4, tip_y + hh4 * 0.045), (cx4 - 0.16 * hw4, tip_y + hh4 * 0.045), (cx4 - 0.32 * hw4, tip_y + hh4 * 0.030), steps=36)
    corner_l = _bezier_pts((cx4 - 0.32 * hw4, tip_y + hh4 * 0.030), (cx4 - 0.40 * hw4, tip_y + hh4 * 0.025), (cx4 - 0.46 * hw4, tip_y + hh4 * 0.015), p_pre_l, steps=24)
    return left_outer[::-1] + right_outer + corner_r[1:] + bottom_arc[1:] + corner_l[1:-1]


def _draw_hair_back_drape(
    surface: Surface, cx: float, cy: float, head_w: float, head_h: float, sc: float,
    config: CharacterConfig, opacity: int, head_yaw: float = 0.0,
) -> None:
    """Draws the back drape of long hair behind the neck and shoulders with 3D yaw parallax and foreshortening."""
    eff_op = max(0, min(255, int(opacity)))
    raw_len = getattr(config, "hair_length", None)
    has_drape = config.hair_style == HairStyle.LONG or (
        config.hair_style == HairStyle.MEDIUM and raw_len is not None and float(raw_len) >= 0.52
    )
    if not has_drape or eff_op <= 0:
        return
    hw4, hh4 = float(head_w * sc), float(head_h * sc)
    if hw4 <= 0 or hh4 <= 0:
        return
    fcx = float(cx)
    ht = float(cy) - hh4 * 0.5
    contour = _build_long_hair_back_polygon(
        fcx, hw4, hh4, ht,
        length_override=0.0 if raw_len is None else float(raw_len),
        volume=float(getattr(config, "hair_volume", 1.0)),
    )
    yaw = max(-1.0, min(1.0, float(head_yaw)))
    if abs(yaw) > 1e-4:
        w_scale = 1.0 - 0.062 * (yaw ** 2)
        deformed = []
        for px, py in contour:
            v_frac = max(0.0, min(1.2, (py - ht) / max(1e-4, hh4)))
            # Smoothly transition from behind-ear occiput shift (-0.012*yaw*hw4) toward torso/neck center (-0.004) at hem
            back_shift = -yaw * hw4 * (0.012 - 0.008 * min(1.0, max(0.0, (v_frac - 0.50) / 0.65)))
            nx = fcx + back_shift + (px - fcx) * w_scale
            deformed.append((float(nx), float(py)))
        contour = deformed
    path = skia.Path()
    path.moveTo(float(contour[0][0]), float(contour[0][1]))
    for p in contour[1:]:
        path.lineTo(float(p[0]), float(p[1]))
    path.close()
    r, g, b = config.get_hair_rgb()
    canvas = getattr(surface, "canvas", surface)
    canvas.drawPath(path, skia.Paint(AntiAlias=True, Color=skia.ColorSetARGB(eff_op, r, g, b)))


def _build_cranium_side(
    dims: Tuple[float, float, float, float, float, HairStyle],
    geom: Tuple[Tuple[float, float], float, float, float, float, float, Tuple[float, float]],
) -> Tuple[List[Tuple[float, float]], Tuple[float, float], List[Tuple[float, float]]]:
    """Builds one symmetric cranial hemisphere contour down to `mid_bottom`."""
    cx, hw, hh, head_top, sign, style = dims
    apex, base_nape_y, neck_w, side_flare, ear_tuck, droop, mid_bottom = geom
    if style == HairStyle.BUN:
        mid_start = (cx + sign * side_flare, head_top + hh * 0.18)
        top = _bezier_pts(apex, (cx + sign * hw * 0.32, apex[1] + hh * 0.005), (cx + sign * side_flare * 0.98, head_top + hh * 0.08), mid_start, steps=36)[:-1]
    else:
        mid_start = (cx + sign * side_flare, head_top + hh * 0.35)
        top = _bezier_pts(apex, (cx + sign * hw * 0.28, apex[1]), (cx + sign * side_flare * 1.01, head_top + hh * 0.14), mid_start, steps=36)[:-1]
    ear_pt = (cx + sign * ear_tuck, head_top + hh * 0.56)
    mid = _bezier_pts(mid_start, (cx + sign * side_flare * 0.99, head_top + hh * 0.44), (cx + sign * ear_tuck * 1.01, head_top + hh * 0.50), ear_pt, steps=32)[:-1]
    corner_start = (cx + sign * neck_w * 1.04, base_nape_y - hh * 0.032)
    taper = _bezier_pts(ear_pt, (cx + sign * ear_tuck * 0.94, head_top + hh * 0.70), (cx + sign * max(neck_w * 1.12, ear_tuck * 0.72), base_nape_y - hh * 0.055), corner_start, steps=28)[:-1]
    corner_end = (cx + sign * neck_w * 0.72, base_nape_y + droop * 0.46)
    fillet = _bezier_pts(corner_start, (cx + sign * neck_w * 0.98, base_nape_y - hh * 0.010), (cx + sign * neck_w * 0.84, base_nape_y + droop * 0.20), corner_end, steps=24)[:-1]
    bottom = _bezier_pts(corner_end, (cx + sign * neck_w * 0.40, base_nape_y + droop), (cx + sign * neck_w * 0.16, mid_bottom[1]), mid_bottom, steps=24)
    return top + mid + taper + fillet + bottom, corner_start, bottom


def _build_back_cranium(cx4: float, hw4: float, hh4: float, head_top4: float, style: HairStyle) -> Tuple[List[Tuple[float, float]], Tuple[float, float], Tuple[float, float], float, float, List[Tuple[float, float]]]:
    """Computes anatomical posterior cranium contours down to the nape for back-view hairstyles."""
    cx, hw, hh, head_top = float(cx4), float(hw4), float(hh4), float(head_top4)
    ratios = {
        HairStyle.MEDIUM: (0.916, 0.258, 0.478, 0.518),
        HairStyle.SPIKY: (0.910, 0.250, 0.474, 0.510),
        HairStyle.BUN: (0.925, 0.310, 0.492, 0.526),
    }
    nape_r, neck_r, ear_r, flare_r = ratios.get(style, (0.908, 0.245, 0.472, 0.508))
    apex = (cx, head_top - (hh * 0.064 if style == HairStyle.BUN else max(2.0, hh * 0.024)))
    base_nape_y, neck_w, side_flare, ear_tuck, droop = head_top + hh * nape_r, hw * neck_r, hw * flare_r, hw * ear_r, hh * 0.016
    mid_bottom = (cx, base_nape_y + droop)
    geom = (apex, base_nape_y, neck_w, side_flare, ear_tuck, droop, mid_bottom)

    full_r, cs_r, r_bot = _build_cranium_side((cx, hw, hh, head_top, 1.0, style), geom)
    full_l, cs_l, _ = _build_cranium_side((cx, hw, hh, head_top, -1.0, style), geom)
    float_pts = [(float(p[0]), float(p[1])) for p in (full_r + full_l[::-1][1:-1])]
    return float_pts, (float(cs_l[0]), float(cs_l[1])), (float(cs_r[0]), float(cs_r[1])), neck_w, mid_bottom[1], r_bot


def _draw_bun_back_view(
    surface: Surface, cx4: float, hw4: float, hh4: float, head_top4: float,
    hair_rgb: Tuple[int, int, int], hc: Tuple[int, ...], head_yaw: float = 0.0,
) -> None:
    """Renders posterior cranium for BUN style with spherical chignon and root crease line."""
    c_main, c_shadow, _ = _get_hair_shades(hair_rgb, 255)
    pts, _, _, _, _, _ = _build_back_cranium(cx4, hw4, hh4, head_top4, HairStyle.BUN)
    surface.draw_polygon(pts, hc)
    _draw_bun_chignon(getattr(surface, "canvas", surface), float(cx4), float(hw4), float(hh4), float(head_top4), c_main, c_shadow, head_yaw=head_yaw)


def _draw_hair_back_view(
    surface: Surface, cx4: float, hw4: float, hh4: float, head_top4: float,
    config: CharacterConfig, hair_rgb: Tuple[int, int, int], hc: Tuple[int, ...],
    head_yaw: float = 0.0,
) -> None:
    """Renders complete posterior hair coverage from crown down to the nape."""
    canvas = getattr(surface, "canvas", surface)
    if config.hair_style == HairStyle.LONG:
        contour = _build_long_hair_back_polygon(float(cx4), float(hw4), float(hh4), float(head_top4))
        path = skia.Path()
        path.moveTo(float(contour[0][0]), float(contour[0][1]))
        for p in contour[1:]:
            path.lineTo(float(p[0]), float(p[1]))
        path.close()
        canvas.drawPath(path, skia.Paint(AntiAlias=True, Color=skia.ColorSetARGB(255, *hair_rgb)))
        return
    if config.hair_style == HairStyle.SPIKY:
        _draw_spiky_back_view(surface, cx4, hw4, hh4, head_top4, config, hair_rgb, hc)
        return
    if config.hair_style == HairStyle.MOHAWK:
        _draw_mohawk_back_view(surface, int(cx4), int(hw4), int(hh4), int(head_top4), config, hair_rgb)
        return
    if config.hair_style == HairStyle.BUN:
        _draw_bun_back_view(surface, cx4, hw4, hh4, head_top4, hair_rgb, hc, head_yaw=head_yaw)
        return
    pts, _, _, _, _, _ = _build_back_cranium(cx4, hw4, hh4, head_top4, config.hair_style)
    if canvas is not None and len(pts) >= 3:
        path = skia.Path()
        path.moveTo(float(pts[0][0]), float(pts[0][1]))
        for p in pts[1:]:
            path.lineTo(float(p[0]), float(p[1]))
        path.close()
        canvas.drawPath(path, skia.Paint(AntiAlias=True, Color=skia.ColorSetARGB(255, *hair_rgb)))
        _draw_hair_25d_volume(canvas, path, cx4, hw4, hh4, head_top4, hair_rgb, config, is_back=True)
    else:
        surface.draw_polygon(pts, hc)


__all__ = [
    "_build_back_cranium",
    "_build_long_hair_back_polygon",
    "_draw_bun_back_view",
    "_draw_hair_back_drape",
    "_draw_hair_back_view",
    "_draw_head_mask",
]
