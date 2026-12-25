"""
Faceted punk mohawk and spiky tuft renderers for rigged 2D characters.
"""

import math
from typing import Dict, List, Tuple
import skia

from engine.core.surface import Surface
from .._geom_math import _bezier_pts
from .._opts import shade_rgb as _shade_rgb, shade_rgba as _shade_rgba
from ..config import CharacterConfig


SPIKY_TUFTS = [
    (-0.305, -0.035, 0.105, 0.090, -0.015),
    (-0.205, -0.025, 0.160, 0.115, -0.010),
    (-0.100, -0.010, 0.200, 0.125,  0.010),
    ( 0.010,  0.015, 0.215, 0.130,  0.015),
    ( 0.115,  0.035, 0.175, 0.125,  0.020),
    ( 0.215,  0.055, 0.140, 0.115,  0.025),
    ( 0.305,  0.050, 0.100, 0.090,  0.015),
]


def _mohawk_palette(config: CharacterConfig, hair_rgb: Tuple[int, int, int]) -> Dict[str, Tuple[int, int, int, int]]:
    """Derives the 5-tone dual-facet shading palette for mohawk spikes."""
    if config.hair_color == "pink" or hair_rgb in ((230, 100, 150), (235, 40, 130)):
        return {
            "shadow": (70, 10, 42, 255), "deep": (140, 18, 78, 255), "body": (235, 40, 130, 255),
            "hot": (255, 80, 170, 255), "spec": (255, 220, 245, 255),
        }
    r, g, b = hair_rgb
    return {
        "shadow": (max(0, int(r * 0.30)), max(0, int(g * 0.15)), max(0, int(b * 0.25)), 255),
        "deep": (max(0, int(r * 0.60)), max(0, int(g * 0.25)), max(0, int(b * 0.45)), 255),
        "body": (*hair_rgb, 255),
        "hot": _shade_rgba(hair_rgb, 1.20, 30),
        "spec": _shade_rgba(hair_rgb, 1.15, 130),
    }


def _mohawk_root_y(u_val: float, base_center_y: int, arc_h: int) -> int:
    """Computes curved cranial root elevation for a mohawk spike at horizontal fraction `u_val`."""
    return base_center_y - int(arc_h * (min(1.0, abs(u_val) / 0.130) ** 1.8))


def _draw_single_faceted_spike(
    surface: Surface, hw4: float, hh4: float, tip_x: float, tip_y: float,
    base_x: float, base_y: float, width: float, pal: Dict[str, Tuple[int, int, int, int]],
) -> None:
    """Draws one dual-faceted 3D spike with root shadow and specular ridge."""
    half_w = int(round(width * 0.5))
    mid_y = tip_y + int((base_y - tip_y) * 0.52)
    surface.draw_polygon([
        (base_x - half_w - max(1, int(hw4 * 0.003)), base_y), (tip_x - int(half_w * 0.55), mid_y),
        (tip_x, tip_y), (tip_x + int(half_w * 0.55), mid_y), (base_x + half_w + max(1, int(hw4 * 0.003)), base_y),
    ], pal["shadow"])
    surface.draw_polygon([(base_x - half_w, base_y), (tip_x - int(half_w * 0.40), mid_y), (tip_x, tip_y), (base_x, base_y)], pal["deep"])
    surface.draw_polygon([(base_x, base_y), (tip_x, tip_y), (tip_x + int(half_w * 0.40), mid_y), (base_x + half_w, base_y)], pal["hot"])
    surface.draw_polygon([
        (tip_x, tip_y), (tip_x + int(half_w * 0.18), mid_y), (base_x + int(half_w * 0.08), base_y),
        (tip_x + max(1, int(hw4 * 0.004)), tip_y + max(2, int(hh4 * 0.006))),
    ], pal["spec"])


def _draw_mohawk_spikes(
    surface: Surface, cx4: int, hw4: int, hh4: int, head_top4: int,
    config: CharacterConfig, hair_rgb: Tuple[int, int, int], head_yaw: float = 0.0,
) -> None:
    """Renders the 5-spike front-view mohawk crown projected along the 3D sagittal cranial crest."""
    pal = _mohawk_palette(config, hair_rgb)
    yaw = max(-1.0, min(1.0, float(head_yaw)))
    yaw_rad = yaw * 0.48
    y_cos, y_sin = math.cos(yaw_rad), math.sin(yaw_rad)

    base_w, base_h, base_center_y, arc_h = int(hw4 * 0.25), int(hh4 * 0.12), head_top4 + int(hh4 * 0.155), int(hh4 * 0.038)
    spikes = ((-0.08, -0.02, 0.115, 0.09), (0.08, 0.02, 0.115, 0.09), (-0.04, -0.01, 0.165, 0.10), (0.04, 0.01, 0.165, 0.10), (0.00, 0.00, 0.195, 0.11))

    canvas = getattr(surface, "canvas", surface)
    crest_top_y, crest_bot_y = head_top4 - max(2, int(hh4 * 0.022)), base_center_y + int(base_h * 0.20)
    crest_h, rad = crest_bot_y - crest_top_y, float(base_w / 2)

    def _spine_x(py: float) -> float:
        if abs(yaw) <= 1e-4:
            return float(cx4)
        span = max(1.0, float(crest_bot_y - crest_top_y))
        t_ant = max(0.0, min(1.0, (float(py) - float(crest_top_y)) / span))
        # Stay aligned along upper-frontal cranial crest (~0.21..0.26 * hw4) so spikes never lean backward
        z_s = hw4 * (0.21 + 0.05 * t_ant)
        return float(cx4) + z_s * y_sin

    p_l = skia.Paint(Color=skia.ColorSetARGB(pal["deep"][3], *pal["deep"][:3]), Style=skia.Paint.kFill_Style, AntiAlias=True)
    p_r = skia.Paint(Color=skia.ColorSetARGB(pal["hot"][3], *pal["hot"][:3]), Style=skia.Paint.kFill_Style, AntiAlias=True)

    # Curved 3D sagittal crest polygon with visible posterior fin thickness when yawed
    x_top, x_bot = _spine_x(crest_top_y + rad * 0.5), _spine_x(crest_bot_y - rad * 0.5)
    x_rear = float(cx4) + (hw4 * 0.04) * y_sin
    crest_half = rad * max(0.72, y_cos)
    sh_pad_x, sh_pad_y = float(hw4 * 0.006), float(hh4 * 0.004)
    n_arc = 12
    crest_pts: List[Tuple[float, float]] = []
    sh_pts: List[Tuple[float, float]] = []
    for s in range(n_arc + 1):
        ang = math.pi + (math.pi * s / n_arc)
        cos_a, sin_a = math.cos(ang), math.sin(ang)
        # Expand the trailing rear wall toward x_rear so the lateral mohawk profile opens naturally with yaw
        dx_a = cos_a * crest_half
        if (y_sin < 0.0 and cos_a > 0.0) or (y_sin > 0.0 and cos_a < 0.0):
            dx_a += (x_rear - x_top) * 0.55 * abs(cos_a)
        dy_a = sin_a * rad
        crest_pts.append((x_top + dx_a, float(crest_top_y) + rad + dy_a))
        sh_pts.append((x_top + dx_a * (1.0 + sh_pad_x / max(1.0, crest_half)), float(crest_top_y) + rad + dy_a - sh_pad_y))
    for s in range(n_arc + 1):
        ang = math.pi * s / n_arc
        cos_a, sin_a = math.cos(ang), math.sin(ang)
        dx_a = cos_a * crest_half
        if (y_sin < 0.0 and cos_a > 0.0) or (y_sin > 0.0 and cos_a < 0.0):
            dx_a += (x_rear - x_bot) * 0.35 * abs(cos_a)
        dy_a = sin_a * rad
        crest_pts.append((x_bot + dx_a, float(crest_bot_y) - rad + dy_a))
        sh_pts.append((x_bot + dx_a * (1.0 + sh_pad_x / max(1.0, crest_half)), float(crest_bot_y) - rad + dy_a + sh_pad_y))

    crest_path = skia.Path()
    crest_path.moveTo(float(crest_pts[0][0]), float(crest_pts[0][1]))
    for pt in crest_pts[1:]:
        crest_path.lineTo(float(pt[0]), float(pt[1]))
    crest_path.close()
    surface.draw_polygon(sh_pts, pal["shadow"])

    # Clip left/right shaded halves cleanly along the tilted 3D sagittal spine
    sp_top, sp_mid, sp_bot = _spine_x(crest_top_y - hh4 * 0.25), _spine_x(crest_top_y + crest_h * 0.5), _spine_x(crest_bot_y + hh4 * 0.25)
    for is_left, p in ((True, p_l), (False, p_r)):
        far_x = float(cx4 - hw4 * 2.0) if is_left else float(cx4 + hw4 * 2.0)
        clip_p = skia.Path()
        clip_p.moveTo(far_x, float(crest_top_y - hh4 * 0.5))
        clip_p.lineTo(sp_top, float(crest_top_y - hh4 * 0.25))
        clip_p.lineTo(sp_mid, float(crest_top_y + crest_h * 0.5))
        clip_p.lineTo(sp_bot, float(crest_bot_y + hh4 * 0.25))
        clip_p.lineTo(far_x, float(crest_bot_y + hh4 * 0.5))
        clip_p.close()
        canvas.save()
        canvas.clipPath(clip_p, doAntiAlias=True)
        canvas.drawPath(crest_path, p)
        canvas.restore()

    lat_sc = max(0.70, y_cos)
    for u, t_dx, th_r, w_r in spikes:
        tpy = head_top4 - int(th_r * hh4)
        ry_c = _mohawk_root_y(u, base_center_y, arc_h)
        w = int(w_r * hw4 * 0.50 * lat_sc)
        ry_l = _mohawk_root_y(u - (w_r * 0.50), base_center_y, arc_h)
        ry_r = _mohawk_root_y(u + (w_r * 0.50), base_center_y, arc_h)
        bcx = _spine_x(ry_c) + u * hw4 * y_cos
        tpx = _spine_x(tpy) + (u + t_dx) * hw4 * y_cos
        mid_y = tpy + int((ry_c - tpy) * 0.55)
        surface.draw_polygon([(bcx - w - max(1, int(hw4 * 0.003)), ry_l), (tpx - int(w * 0.55), mid_y), (tpx, tpy), (tpx + int(w * 0.55), mid_y), (bcx + w + max(1, int(hw4 * 0.003)), ry_r)], pal["shadow"])

    for u, t_dx, th_r, w_r in spikes:
        tpy = head_top4 - int(th_r * hh4)
        ry_c = _mohawk_root_y(u, base_center_y, arc_h)
        w = int(w_r * hw4 * 0.46 * lat_sc)
        ry_l = _mohawk_root_y(u - (w_r * 0.46), base_center_y, arc_h)
        ry_r = _mohawk_root_y(u + (w_r * 0.46), base_center_y, arc_h)
        bcx = _spine_x(ry_c) + u * hw4 * y_cos
        tpx = _spine_x(tpy) + (u + t_dx) * hw4 * y_cos
        mid_y = tpy + int((ry_c - tpy) * 0.52)
        surface.draw_polygon([(bcx - w, ry_l), (tpx - int(w * 0.40), mid_y), (tpx, tpy), (bcx, ry_c)], pal["deep"])
        surface.draw_polygon([(bcx, ry_c), (tpx, tpy), (tpx + int(w * 0.40), mid_y), (bcx + w, ry_r)], pal["hot"])
        surface.draw_polygon([(tpx, tpy), (tpx + int(w * 0.18), mid_y), (bcx + int(w * 0.08), ry_c), (tpx + max(1, int(hw4 * 0.004)), tpy + max(2, int(hh4 * 0.006)))], pal["spec"])

    # Rounded lower base & sagittal highlight ridge locked to the 3D forehead spine
    base_pts: List[Tuple[float, float]] = []
    for s in range(24):
        ang = (2.0 * math.pi * s) / 24.0
        by = float(base_center_y - base_h * 0.05) + math.sin(ang) * (base_h * 0.5)
        bx = _spine_x(by) + math.cos(ang) * crest_half
        base_pts.append((bx, by))
    base_poly_p = skia.Path()
    base_poly_p.moveTo(float(base_pts[0][0]), float(base_pts[0][1]))
    for pt in base_pts[1:]:
        base_poly_p.lineTo(float(pt[0]), float(pt[1]))
    base_poly_p.close()
    for is_left, p in ((True, p_l), (False, p_r)):
        far_x = float(cx4 - hw4 * 2.0) if is_left else float(cx4 + hw4 * 2.0)
        clip_p = skia.Path()
        clip_p.moveTo(far_x, float(crest_top_y - hh4 * 0.5))
        clip_p.lineTo(sp_top, float(crest_top_y - hh4 * 0.25))
        clip_p.lineTo(sp_mid, float(crest_top_y + crest_h * 0.5))
        clip_p.lineTo(sp_bot, float(crest_bot_y + hh4 * 0.25))
        clip_p.lineTo(far_x, float(crest_bot_y + hh4 * 0.5))
        clip_p.close()
        canvas.save()
        canvas.clipPath(clip_p, doAntiAlias=True)
        canvas.drawPath(base_poly_p, p)
        canvas.restore()

    y_hl0, y_hl1 = float(crest_top_y + rad * 0.15), float(base_center_y + base_h * 0.22)
    hl_paint = skia.Paint(
        Color=skia.ColorSetARGB(pal["spec"][3], *pal["spec"][:3]),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=max(1.0, float(hw4 * 0.012)),
        AntiAlias=True,
        StrokeCap=skia.Paint.kRound_Cap,
    )
    hl_path = skia.Path()
    hl_path.moveTo(_spine_x(y_hl0), y_hl0)
    hl_path.lineTo(_spine_x((y_hl0 + y_hl1) * 0.5), (y_hl0 + y_hl1) * 0.5)
    hl_path.lineTo(_spine_x(y_hl1), y_hl1)
    canvas.drawPath(hl_path, hl_paint)


def _draw_mohawk_back_view(surface: Surface, cx4: int, hw4: int, hh4: int, head_top4: int, config: CharacterConfig, hair_rgb: Tuple[int, int, int]) -> None:
    """Renders connected cascading 3D spikes for the punk mohawk in back view."""
    pal = _mohawk_palette(config, hair_rgb)
    bottom_root = 0.835
    tiers = (
        (bottom_root, 0.200, 0.165, 0.125, 0.082), (bottom_root - 0.135, 0.205, 0.180, 0.140, 0.090),
        (bottom_root - 0.270, 0.210, 0.195, 0.155, 0.098), (bottom_root - 0.405, 0.205, 0.205, 0.165, 0.105),
        (bottom_root - 0.540, 0.200, 0.215, 0.172, 0.115), (bottom_root - 0.675, 0.195, 0.222, 0.180, 0.115),
    )
    for root_rel, h_rel, span_rel, cw_rel, ww_rel in reversed(tiers):
        base_y = head_top4 + int(hh4 * root_rel)
        tip_y = base_y - int(hh4 * h_rel)
        span_w, cw, ww = int(hw4 * span_rel), int(hw4 * cw_rel), int(hw4 * ww_rel)
        _draw_single_faceted_spike(surface, hw4, hh4, cx4 - int(span_w * 0.48), tip_y + int(hh4 * 0.025), cx4 - int(span_w * 0.22), base_y, ww, pal)
        _draw_single_faceted_spike(surface, hw4, hh4, cx4 + int(span_w * 0.48), tip_y + int(hh4 * 0.025), cx4 + int(span_w * 0.22), base_y, ww, pal)
        _draw_single_faceted_spike(surface, hw4, hh4, cx4, tip_y, cx4, base_y, cw, pal)

    if not config.hat:
        for u, t_dx, th_r, w_r, root_dy in (
            (-0.115, -0.025, 0.120, 0.09, 0.025), (0.115, 0.025, 0.120, 0.09, 0.025),
            (-0.075, -0.018, 0.145, 0.10, 0.040), (0.075, 0.018, 0.145, 0.10, 0.040),
            (-0.035, -0.008, 0.175, 0.11, 0.055), (0.035, 0.008, 0.175, 0.11, 0.055),
            (0.000, 0.000, 0.195, 0.12, 0.065),
        ):
            _draw_single_faceted_spike(surface, hw4, hh4, cx4 + int((u + t_dx) * hw4), head_top4 - int(th_r * hh4), cx4 + int(u * hw4), head_top4 + int(hh4 * root_dy), int(w_r * hw4 * 0.45), pal)


def _spiky_fillet_side(
    cx4: float, hw4: float, hh4: float, head_top4: float, sign: float,
    Rx4: float, Ry4: float, cy_cap4: float, base_nape_y: float, droop: float, mid_bottom: Tuple[float, float],
) -> Tuple[List[Tuple[float, float]], Tuple[float, float]]:
    """Builds one side contour of the spiky posterior cranium and returns `(contour_pts, join_pt)`."""
    side_flare, ear_tuck, neck_w = hw4 * 0.510, hw4 * 0.474, hw4 * 0.250
    temple = (cx4 + sign * side_flare, head_top4 + hh4 * 0.35)
    join_x = cx4 + sign * 0.35 * hw4
    join_y = cy_cap4 - math.sqrt(max(0.0, 1.0 - ((join_x - cx4) / Rx4) ** 2)) * Ry4
    ell_pts = []
    for s in range(25):
        ex = join_x + (temple[0] - join_x) * (s / 24.0)
        ey = cy_cap4 - math.sqrt(max(0.0, 1.0 - ((ex - cx4) / Rx4) ** 2)) * Ry4
        ell_pts.append((float(ex), float(ey)))
    cs = (cx4 + sign * neck_w * 1.04, base_nape_y - hh4 * 0.032)
    ce = (cx4 + sign * neck_w * 0.72, base_nape_y + droop * 0.46)
    ear = (cx4 + sign * ear_tuck, head_top4 + hh4 * 0.56)
    fillet_pts = (
        _bezier_pts(ell_pts[-1], (cx4 + sign * side_flare * 0.99, head_top4 + hh4 * 0.44), (cx4 + sign * ear_tuck * 1.01, head_top4 + hh4 * 0.50), ear, steps=32)[:-1]
        + _bezier_pts(ear, (cx4 + sign * ear_tuck * 0.94, head_top4 + hh4 * 0.70), (cx4 + sign * max(neck_w * 1.12, ear_tuck * 0.72), base_nape_y - hh4 * 0.055), cs, steps=28)[:-1]
        + _bezier_pts(cs, (cx4 + sign * neck_w * 0.98, base_nape_y - hh4 * 0.010), (cx4 + sign * neck_w * 0.84, base_nape_y + droop * 0.20), ce, steps=24)[:-1]
        + _bezier_pts(ce, (cx4 + sign * neck_w * 0.40, base_nape_y + droop), (cx4 + sign * neck_w * 0.16, mid_bottom[1]), mid_bottom, steps=24)
    )
    return ell_pts[:-1] + fillet_pts, (join_x, join_y)


def _draw_spiky_tufts_back(
    surface: Surface, cx4: float, hw4: float, hh4: float, root_y4: float,
    join_l: Tuple[float, float], join_r: Tuple[float, float], back_tufts: List[Tuple[float, ...]],
    hc: Tuple[int, ...], hc_dark: Tuple[int, ...], hc_light: Tuple[int, ...],
) -> None:
    """Draws the 7 overlapping rear spiky crown tufts with inter-spike shadows and highlights."""
    for idx, (u, t_dx, th, hw_r, sw) in enumerate(back_tufts):
        ry = root_y4 + int((join_l[1] - root_y4) * (min(1.0, abs(u) / 0.35) ** 1.8))
        bcx4, tpx4, tpy4 = cx4 + int(u * hw4), cx4 + int((u + t_dx) * hw4), ry - int(th * hh4)
        w, mid_y4 = int(hw_r * hw4 * 0.52), ry - int(th * hh4 * 0.35)
        lw, rw = (0 if idx == 0 else w), (0 if idx == len(back_tufts) - 1 else w)
        if lw > 0 or rw > 0:
            surface.draw_polygon([
                (bcx4 - lw, ry + max(1, int(hh4 * 0.02))), (bcx4 - int(lw * 0.7) - int(sw * hw4), mid_y4),
                (tpx4, tpy4 + max(2, int(hh4 * 0.006))), (bcx4 + int(rw * 0.7), mid_y4), (bcx4 + rw, ry + max(1, int(hh4 * 0.02))),
            ], hc_dark)

    for idx, (u, t_dx, th, hw_r, sw) in enumerate(back_tufts):
        ry = root_y4 + int((join_l[1] - root_y4) * (min(1.0, abs(u) / 0.35) ** 1.8))
        bcx4, tpx4, tpy4 = cx4 + int(u * hw4), cx4 + int((u + t_dx) * hw4), ry - int(th * hh4)
        w, mid_y4, base_y = int(hw_r * hw4 * 0.46), ry - int(th * hh4 * 0.38), ry + max(4, int(hh4 * 0.04))
        if idx == 0:
            pts = [(join_l[0], join_l[1]), (bcx4 - int(w * 0.52), mid_y4), (tpx4, tpy4), (bcx4 + int(w * 0.50), mid_y4), (bcx4 + w, base_y), (join_l[0], base_y)]
        elif idx == len(back_tufts) - 1:
            pts = [(bcx4 - w, base_y), (bcx4 - int(w * 0.50), mid_y4), (tpx4, tpy4), (bcx4 + int(w * 0.52), mid_y4), (join_r[0], join_r[1]), (join_r[0], base_y)]
        else:
            pts = [(bcx4 - w, base_y), (bcx4 - int(w * 0.55) - int(sw * hw4 * 0.8), mid_y4), (tpx4, tpy4), (bcx4 + int(w * 0.55), mid_y4), (bcx4 + w, base_y)]
        surface.draw_polygon(pts, hc)
        rw_hl = int(w * 0.55) if idx != len(back_tufts) - 1 else int(w * 0.35)
        rl_hl = int(w * 0.15) if idx != len(back_tufts) - 1 else int(w * 0.1)
        surface.draw_polygon([(tpx4, tpy4), (bcx4 + rw_hl, mid_y4), (bcx4 + rl_hl, mid_y4 + max(2, int(hh4 * 0.006)))], hc_light)


def _draw_spiky_back_view(
    surface: Surface, cx4: float, hw4: float, hh4: float, head_top4: float,
    config: CharacterConfig, hair_rgb: Tuple[int, int, int], hc: Tuple[int, ...],
) -> None:
    """Renders posterior spiky haircut coverage seamlessly anchored to the skull contour."""
    hc_dark = (*_shade_rgb(hair_rgb, 0.76), 255)
    hc_light = (*_shade_rgb(hair_rgb, 1.15, 12), 255)
    cap_pad_x4, cap_lift_y4 = max(2, int(hw4 * 0.011)), max(2, int(hh4 * 0.018))
    rx4, ry4 = (hw4 + cap_pad_x4 * 2) / 2.0, (hh4 * 0.55) / 2.0
    cy_cap4, base_nape_y, droop = head_top4 - cap_lift_y4 + ry4, head_top4 + hh4 * 0.910, hh4 * 0.016
    mid_bottom = (cx4, base_nape_y + droop)
    left_contour, join_l = _spiky_fillet_side(cx4, hw4, hh4, head_top4, -1.0, rx4, ry4, cy_cap4, base_nape_y, droop, mid_bottom)
    right_contour, join_r = _spiky_fillet_side(cx4, hw4, hh4, head_top4, 1.0, rx4, ry4, cy_cap4, base_nape_y, droop, mid_bottom)
    root_y4 = head_top4 + hh4 * 0.03
    top_bridge = [
        (float(join_l[0] + (join_r[0] - join_l[0]) * (s / 32.0)),
         float((join_l[1] * (1.0 - s / 32.0) + join_r[1] * (s / 32.0)) * (1.0 - math.sin((s / 32.0) * math.pi)) + root_y4 * math.sin((s / 32.0) * math.pi)))
        for s in range(33)
    ]
    surface.draw_polygon(left_contour[::-1] + top_bridge + right_contour, hc)
    if not config.hat:
        back_tufts = [(-u, -t_dx, th * 0.85, hw_r, -sw) for u, t_dx, th, hw_r, sw in reversed(SPIKY_TUFTS)]
        _draw_spiky_tufts_back(surface, cx4, hw4, hh4, root_y4, join_l, join_r, back_tufts, hc, hc_dark, hc_light)


__all__ = ["SPIKY_TUFTS", "_draw_mohawk_back_view", "_draw_mohawk_spikes", "_draw_spiky_back_view"]
