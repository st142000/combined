"""
Structured vector hat renderers (baseball cap, knit beanie, top hat) for rigged 2D characters.
"""

import math
from typing import Dict, List, Tuple

from engine.core.rect import Rect
from engine.core.surface import Surface
from .._geom_math import _bezier_pts, get_cap_crown_width
from .._opts import shade_rgb as _shade_rgb
from ..config import CharacterConfig


def _cap_palette(c_base: Tuple[int, ...]) -> Dict[str, Tuple[int, int, int, int]]:
    """Derives solid opaque shading tones for a baseball cap."""
    r, g, b = c_base[:3]
    return {
        "body": (r, g, b, 255),
        "panel": (*_shade_rgb((r, g, b), 0.90), 255),
        "dark": (*_shade_rgb((r, g, b), 0.75), 255),
        "deep": (*_shade_rgb((r, g, b), 0.50), 255),
        "light": (*_shade_rgb((r, g, b), 1.20, 20), 255),
        "bill_top": (*_shade_rgb((r, g, b), 1.15, 15), 255),
        "bill_rim": (*_shade_rgb((r, g, b), 0.65), 255),
        "bill_hi": (*_shade_rgb((r, g, b), 1.35, 35), 255),
        "stitch": (*_shade_rgb((r, g, b), 1.35, 35), 255),
    }


def _draw_cap_squatchee(surf: Surface, apex_pt: Tuple[float, float], hw4: float, pal: Dict[str, Tuple[int, int, int, int]]) -> None:
    """Draws the top crown button on a baseball cap."""
    btn_r = max(2.0, float(hw4) * 0.038)
    surf.draw_circle(apex_pt, btn_r + 1.0, pal["deep"])
    surf.draw_circle(apex_pt, btn_r, pal["dark"])
    surf.draw_circle((apex_pt[0], apex_pt[1] - max(1.0, btn_r * 0.30)), max(1.0, btn_r * 0.45), pal["light"])


def _draw_cap_front(
    surf: Surface, cx4: float, hw4: float, hh4: float, apex_y4: float, base_y4: float, crown_w4: float,
    left_dome: List[Tuple[float, float]], dome_outer: List[Tuple[float, float]], pal: Dict[str, Tuple[int, int, int, int]], r_rgb: Tuple[int, int, int],
) -> None:
    """Renders the front-view baseball cap crown, side panels, seams, cantilevered bill, and stitch tracks."""
    half_w = crown_w4 * 0.5
    corner_l = (cx4 - half_w, base_y4)
    brow_arch_y = base_y4 - max(2.0, hh4 * 0.020)
    top_bill_l = _bezier_pts(corner_l, (cx4 - half_w * 0.55, brow_arch_y), (cx4 - half_w * 0.20, brow_arch_y), (cx4, brow_arch_y), steps=16)
    top_bill = top_bill_l[:-1] + [(cx4 + (cx4 - pt[0]), pt[1]) for pt in top_bill_l[::-1]]
    mid_mount = top_bill[len(top_bill) // 2]

    surf.draw_polygon(dome_outer + top_bill[::-1][1:-1], pal["body"])
    seam_l = min(top_bill, key=lambda pt: abs(pt[0] - (cx4 - crown_w4 * 0.26)))
    seam_r = (cx4 + (cx4 - seam_l[0]), seam_l[1])
    left_panel = left_dome + [seam_l]
    surf.draw_polygon(left_panel, pal["panel"])
    surf.draw_polygon([(cx4 + (cx4 - pt[0]), pt[1]) for pt in left_panel], pal["panel"])

    surf.draw_line((cx4 - 1.0, apex_y4), (cx4 - 1.0, mid_mount[1]), color=pal["deep"], width=2)
    surf.draw_line((cx4, apex_y4), (cx4, mid_mount[1]), color=pal["stitch"], width=1)
    surf.draw_line((cx4, apex_y4), seam_l, color=pal["deep"], width=2)
    surf.draw_line((cx4, apex_y4), seam_r, color=pal["deep"], width=2)

    bill_proj = hh4 * 0.14
    center_lip_y, wing_y, wing_x = base_y4 + bill_proj, base_y4 + bill_proj * 0.60, half_w * 0.92
    edge_l = _bezier_pts(corner_l, (cx4 - half_w, base_y4 + bill_proj * 0.20), (cx4 - half_w * 0.96, wing_y - bill_proj * 0.15), (cx4 - wing_x, wing_y), steps=16)
    edge_r = [(cx4 + (cx4 - pt[0]), pt[1]) for pt in edge_l[::-1]]
    lip_l = _bezier_pts((cx4 - wing_x, wing_y), (cx4 - half_w * 0.54, center_lip_y), (cx4 - half_w * 0.20, center_lip_y), (cx4, center_lip_y), steps=16)
    front_lip = lip_l[:-1] + [(cx4 + (cx4 - pt[0]), pt[1]) for pt in lip_l[::-1]]

    surf.draw_polygon(top_bill + edge_r[::-1] + front_lip[::-1] + edge_l[::-1], pal["bill_top"])
    surf.draw_lines(top_bill, color=pal["dark"], closed=False, width=1)

    outer_rim = edge_l + front_lip[1:-1] + edge_r
    rim_th_max, n_rim = max(2.0, hh4 * 0.024), len(outer_rim)
    lower_rim = [(pt[0], pt[1] + rim_th_max * math.pow(math.sin((i / max(1, n_rim - 1)) * math.pi), 1.2)) for i, pt in enumerate(outer_rim)]
    surf.draw_polygon(outer_rim + lower_rim[::-1], pal["bill_rim"])
    surf.draw_lines(front_lip, color=pal["bill_hi"], closed=False, width=1)
    for st_i, st_inset in enumerate((0.010, 0.024, 0.038)):
        dy_in = max(2.0 + st_i * 2.0, hh4 * st_inset)
        surf.draw_lines([(pt[0], pt[1] - dy_in) for pt in front_lip], color=(*_shade_rgb(r_rgb, 1.30, 30 - st_i * 6), 255), closed=False, width=1)
    _draw_cap_squatchee(surf, (cx4, apex_y4), hw4, pal)


def _draw_cap_back(
    surf: Surface, cx4: float, hw4: float, hh4: float, apex_y4: float, base_y4: float, crown_w4: float,
    left_dome: List[Tuple[float, float]], dome_outer: List[Tuple[float, float]], pal: Dict[str, Tuple[int, int, int, int]], r_rgb: Tuple[int, int, int],
) -> None:
    """Renders the rear-view baseball cap panels, closure strap, and snapback holes."""
    half_w, nape_dip = crown_w4 * 0.5, max(2.0, hh4 * 0.022)
    nape_r = _bezier_pts((cx4 + half_w, base_y4), (cx4 + crown_w4 * 0.25, base_y4 + nape_dip), (cx4 + crown_w4 * 0.10, base_y4 + nape_dip), (cx4, base_y4 + nape_dip), steps=16)
    nape_arc = nape_r[:-1] + [(cx4 + (cx4 - pt[0]), pt[1]) for pt in nape_r[::-1]]
    surf.draw_polygon(dome_outer + nape_arc[1:-1], pal["body"])

    top_l = min(left_dome, key=lambda pt: abs(pt[1] - (base_y4 - max(2.0, hh4 * 0.048))))
    top_strip_r = _bezier_pts((cx4 + (cx4 - top_l[0]), top_l[1]), (cx4 + crown_w4 * 0.25, top_l[1] + nape_dip), (cx4 + crown_w4 * 0.10, top_l[1] + nape_dip), (cx4, top_l[1] + nape_dip), steps=16)
    top_strip = top_strip_r[:-1] + [(cx4 + (cx4 - pt[0]), pt[1]) for pt in top_strip_r[::-1]]
    seam_l = min(top_strip, key=lambda pt: abs(pt[0] - (cx4 - crown_w4 * 0.26)))
    seam_r = (cx4 + (cx4 - seam_l[0]), seam_l[1])

    left_side = [(cx4, apex_y4), seam_l] + left_dome
    surf.draw_polygon(left_side, pal["panel"])
    surf.draw_polygon([(cx4 + (cx4 - pt[0]), pt[1]) for pt in left_side], pal["panel"])

    strip_poly = top_strip[::-1] + nape_arc
    surf.draw_polygon(strip_poly, (max(18, int(r_rgb[0] * 0.45)), max(18, int(r_rgb[1] * 0.45)), max(24, int(r_rgb[2] * 0.45)), 255))
    surf.draw_lines(strip_poly, color=pal["deep"], closed=True, width=1)
    surf.draw_lines(top_strip, color=pal["stitch"], closed=False, width=1)
    surf.draw_lines(nape_arc, color=pal["stitch"], closed=False, width=1)

    span = crown_w4 * 0.50
    hy = (top_l[1] + base_y4 + nape_dip) * 0.5
    for h_i in range(9):
        hx = cx4 + ((h_i - 4.0) / 4.0) * (span * 0.5)
        surf.draw_circle((hx, hy), 2, (80, 92, 110, 255))
        surf.draw_circle((hx, hy), 1, (14, 16, 22, 255))

    surf.draw_line((cx4, apex_y4), (cx4, top_l[1] + nape_dip + 1.0), color=pal["deep"], width=2)
    surf.draw_line((cx4, apex_y4), (seam_l[0], seam_l[1] + 1.0), color=pal["deep"], width=2)
    surf.draw_line((cx4, apex_y4), (seam_r[0], seam_r[1] + 1.0), color=pal["deep"], width=2)
    _draw_cap_squatchee(surf, (cx4, apex_y4), hw4, pal)


def _draw_baseball_cap(hi_surf: Surface, cx4: float, hw4: float, hh4: float, head_top4: float, config: CharacterConfig, back_view: bool = False) -> None:
    """Renders an athletic 6-panel baseball cap in front or rear orientation."""
    cx4, hw4, hh4, head_top4 = float(cx4), float(hw4), float(hh4), float(head_top4)
    c_base = config.hat_color[:3]
    pal = _cap_palette(c_base)
    crown_w4 = float(get_cap_crown_width(hw4, config.hair_style))
    apex_y4, base_y4 = head_top4 - hh4 * 0.08, head_top4 + hh4 * 0.19
    crown_h4, half_w = base_y4 - apex_y4, crown_w4 * 0.5
    left_dome = _bezier_pts((cx4 - half_w, base_y4), (cx4 - half_w - max(1.0, hw4 * 0.008), base_y4 - crown_h4 * 0.45), (cx4 - crown_w4 * 0.26, apex_y4), (cx4, apex_y4), steps=16)
    dome_outer = left_dome[:-1] + [(cx4 + (cx4 - pt[0]), pt[1]) for pt in left_dome[::-1]]
    if not back_view:
        _draw_cap_front(hi_surf, cx4, hw4, hh4, apex_y4, base_y4, crown_w4, left_dome, dome_outer, pal, c_base)
    else:
        _draw_cap_back(hi_surf, cx4, hw4, hh4, apex_y4, base_y4, crown_w4, left_dome, dome_outer, pal, c_base)


def _draw_knit_beanie(hi_surf: Surface, cx4: float, hw4: float, hh4: float, head_top4: float, config: CharacterConfig, back_view: bool = False) -> None:
    """Renders a ribbed knit fisherman beanie with folded cuff and woven patch."""
    cx4, hw4, hh4, head_top4 = float(cx4), float(hw4), float(hh4), float(head_top4)
    r, g, b = config.hat_color[:3]
    c_body, c_dark, c_deep = (r, g, b, 255), (*_shade_rgb((r, g, b), 0.74), 255), (*_shade_rgb((r, g, b), 0.50), 255)
    c_light, c_spec = (*_shade_rgb((r, g, b), 1.25, 20), 255), (*_shade_rgb((r, g, b), 1.40, 35), 255)
    crown_w4, apex_y4 = hw4 * 1.10, head_top4 - hh4 * 0.14
    cuff_top_y4, cuff_h4 = head_top4 + hh4 * 0.08, hh4 * 0.14

    hi_surf.draw_ellipse(Rect(cx4 - crown_w4 * 0.52, cuff_top_y4 + cuff_h4 - max(2.0, hh4 * 0.01), crown_w4 * 1.04, hh4 * 0.10), (0, 0, 0, 100))
    half_cw = crown_w4 * 0.5
    crown_pts = [
        (cx4 - half_cw, cuff_top_y4 + max(2.0, hh4 * 0.02)),
        (cx4 - half_cw - max(1.0, hw4 * 0.01), head_top4 + hh4 * 0.02),
        (cx4 - crown_w4 * 0.42, apex_y4 + hh4 * 0.04), (cx4 - crown_w4 * 0.20, apex_y4),
        (cx4, apex_y4 - max(1.0, hh4 * 0.005)), (cx4 + crown_w4 * 0.20, apex_y4),
        (cx4 + crown_w4 * 0.42, apex_y4 + hh4 * 0.04),
        (cx4 + half_cw + max(1.0, hw4 * 0.01), head_top4 + hh4 * 0.02),
        (cx4 + half_cw, cuff_top_y4 + max(2.0, hh4 * 0.02)),
    ]
    hi_surf.draw_polygon(crown_pts, c_body)
    hi_surf.draw_polygon([crown_pts[0], crown_pts[1], crown_pts[2], crown_pts[3], (cx4, apex_y4), (cx4 - crown_w4 * 0.20, cuff_top_y4)], c_dark)
    hi_surf.draw_polygon([crown_pts[8], crown_pts[7], crown_pts[6], crown_pts[5], (cx4, apex_y4), (cx4 + crown_w4 * 0.20, cuff_top_y4)], (*_shade_rgb((r, g, b), 0.65), 255))
    for dx in (0.0, -crown_w4 * 0.30, crown_w4 * 0.30):
        hi_surf.draw_line((cx4, apex_y4), (cx4 + dx, cuff_top_y4), color=c_deep, width=1)

    cuff_w4 = hw4 * 1.14
    cuff_rect = Rect(cx4 - cuff_w4 * 0.5, cuff_top_y4, cuff_w4, cuff_h4)
    cuff_rad = max(2.0, hw4 * 0.05)
    hi_surf.draw_rect(cuff_rect, c_body, border_radius=cuff_rad)
    hi_surf.draw_line((cuff_rect.x + cuff_rad, cuff_rect.y + 1.0), (cuff_rect.right - cuff_rad, cuff_rect.y + 1.0), color=c_spec, width=1)
    hi_surf.draw_line((cuff_rect.x + cuff_rad, cuff_rect.bottom - 1.0), (cuff_rect.right - cuff_rad, cuff_rect.bottom - 1.0), color=c_deep, width=1)
    for i in range(1, 20):
        rx = cuff_rect.x + i * (cuff_w4 / 20.0)
        if cuff_rect.x + 2.0 <= rx <= cuff_rect.right - 2.0:
            hi_surf.draw_line((rx, cuff_rect.y + 2.0), (rx, cuff_rect.bottom - 2.0), color=c_deep, width=1)
            hi_surf.draw_line((rx + 1.0, cuff_rect.y + 2.0), (rx + 1.0, cuff_rect.bottom - 2.0), color=c_light, width=1)

    if not back_view:
        pw, ph = hw4 * 0.16, cuff_h4 * 0.65
        pr = Rect(cx4 - cuff_w4 * 0.32, cuff_rect.y + (cuff_h4 - ph) * 0.5, pw, ph)
        bg, fg = ((245, 240, 230, 255), (30, 35, 45, 255)) if (r + g + b) < 380 else ((25, 28, 35, 255), (220, 215, 205, 255))
        hi_surf.draw_rect(pr.move(1, 2), (0, 0, 0, 100), border_radius=1)
        hi_surf.draw_rect(pr, bg, border_radius=1)
        hi_surf.draw_rect(pr, fg, width=1, border_radius=1)
        hi_surf.draw_line((pr.x + 2.0, pr.y + ph * 0.5), (pr.right - 2.0, pr.y + ph * 0.5), color=fg, width=1)


def _draw_top_hat_crown(
    surf: Surface, cx4: float, hw4: float, hh4: float, brim_cy4: float, brim_w4: float, brim_h4: float,
    c_silk: Tuple[int, int, int, int], c_rim_light: Tuple[int, int, int, int], rgb: Tuple[int, int, int],
) -> Tuple[float, float, float]:
    """Draws the Victorian top hat rear brim, flared hourglass crown, silk sheen, and lid."""
    crown_h4 = hh4 * 0.62
    bot_y, top_y = brim_cy4, brim_cy4 - crown_h4
    waist_y = bot_y - crown_h4 * 0.48
    cw_bot, cw_waist, cw_top = hw4 * 0.72, hw4 * 0.69, hw4 * 0.78

    back_brim = Rect(cx4 - brim_w4 * 0.5, brim_cy4 - brim_h4 * 0.5, brim_w4, brim_h4)
    surf.draw_ellipse(back_brim, (4, 4, 8, 255))
    ix, iy = max(1.0, hw4 * 0.008), max(1.0, hh4 * 0.008)
    surf.draw_ellipse(Rect(back_brim.x + ix, back_brim.y + iy, max(1.0, back_brim.width - ix * 2.0), max(1.0, back_brim.height - iy * 2.0)), c_silk)

    surf.draw_polygon([
        (cx4 - cw_bot * 0.5, bot_y), (cx4 - cw_waist * 0.5, waist_y), (cx4 - cw_top * 0.5, top_y),
        (cx4 + cw_top * 0.5, top_y), (cx4 + cw_waist * 0.5, waist_y), (cx4 + cw_bot * 0.5, bot_y),
    ], c_silk)
    for x_off, w_scale, col in (
        (cx4 - cw_top * 0.15, cw_top * 0.15, (*_shade_rgb(rgb, 1.0, 75), 125)),
        (cx4 - cw_top * 0.15 + cw_top * 0.06, cw_top * 0.06, (*_shade_rgb(rgb, 1.0, 135), 160)),
    ):
        surf.draw_polygon([
            (x_off, bot_y), (x_off - max(1.0, hw4 * 0.01), waist_y), (x_off - max(1.0, hw4 * 0.015), top_y),
            (x_off + w_scale - max(1.0, hw4 * 0.015), top_y), (x_off + w_scale - max(1.0, hw4 * 0.01), waist_y), (x_off + w_scale, bot_y),
        ], col)
    r_sh_w = cw_top * 0.18
    surf.draw_polygon([
        (cx4 + cw_bot * 0.5 - r_sh_w, bot_y), (cx4 + cw_waist * 0.5 - r_sh_w, waist_y), (cx4 + cw_top * 0.5 - r_sh_w, top_y),
        (cx4 + cw_top * 0.5, top_y), (cx4 + cw_waist * 0.5, waist_y), (cx4 + cw_bot * 0.5, bot_y),
    ], (0, 0, 0, 110))

    lid_h = max(2.0, hh4 * 0.12)
    lid_rect = Rect(cx4 - cw_top * 0.5, top_y - lid_h * 0.5, cw_top, lid_h)
    surf.draw_ellipse(lid_rect, c_silk)
    surf.draw_arc(lid_rect, c_rim_light, 0.0, math.pi, width=1)
    return cw_bot, bot_y, brim_h4


def _draw_top_hat(hi_surf: Surface, cx4: float, hw4: float, hh4: float, head_top4: float, config: CharacterConfig, back_view: bool = False) -> None:
    """Renders a Victorian silk plush top hat with ribbon band, buckle, and curled d'Orsay brim."""
    cx4, hw4, hh4, head_top4 = float(cx4), float(hw4), float(hh4), float(head_top4)
    r, g, b = config.hat_color[:3]
    c_silk = (max(8, r - 6), max(8, g - 6), max(12, b - 4), 255)
    c_rim_light = (*_shade_rgb((r, g, b), 1.0, 50), 200)
    brim_cy4, brim_w4, brim_h4 = head_top4 + hh4 * 0.11, hw4 * 1.25, max(2.0, hh4 * 0.18)
    cw_bot, bot_y, _ = _draw_top_hat_crown(hi_surf, cx4, hw4, hh4, brim_cy4, brim_w4, brim_h4, c_silk, c_rim_light, (r, g, b))

    band_h4 = max(2.0, hh4 * 0.12)
    band_y4 = bot_y - band_h4 + max(1.0, hh4 * 0.015)
    band_w4 = cw_bot + max(1.0, hw4 * 0.015)
    band_rect = Rect(cx4 - band_w4 * 0.5, band_y4, band_w4, band_h4)
    hi_surf.draw_rect(band_rect, (14, 18, 26, 255))
    ribbon_pad = max(1.0, hh4 * 0.012)
    if band_rect.height > ribbon_pad * 2.0:
        hi_surf.draw_rect(Rect(band_rect.x, band_rect.y + ribbon_pad, band_rect.width, band_rect.height - ribbon_pad * 2.0), (28, 38, 54, 255))
        for g_i in (1, 2):
            gy = band_rect.y + ribbon_pad + g_i * ((band_rect.height - ribbon_pad * 2.0) / 3.0)
            hi_surf.draw_line((band_rect.x, gy), (band_rect.right, gy), color=(*_shade_rgb((r, g, b), 1.0, 55), 180), width=1)

    if not back_view:
        bk_h = band_h4 + max(1.0, hh4 * 0.015)
        bk_rect = Rect(cx4 - cw_bot * 0.20, band_y4 - max(1.0, hh4 * 0.015) * 0.5, band_h4 * 0.85, bk_h)
        bk_rad = max(1.0, band_h4 * 0.15)
        hi_surf.draw_rect(bk_rect.move(1, 1), (0, 0, 0, 140), border_radius=bk_rad)
        hi_surf.draw_rect(bk_rect, (235, 195, 65, 255), border_radius=bk_rad)
        inner_bk = bk_rect.inflate(-max(2.0, band_h4 * 0.22), -max(2.0, band_h4 * 0.22))
        if inner_bk.width > 0.0 and inner_bk.height > 0.0:
            hi_surf.draw_rect(inner_bk, (14, 18, 26, 255), border_radius=max(1.0, bk_rad - 1.0))
            hi_surf.draw_line((inner_bk.centerx, inner_bk.y), (inner_bk.centerx, inner_bk.bottom), color=(255, 245, 160, 255), width=1)

    hi_surf.draw_ellipse(Rect(cx4 - brim_w4 * 0.44, brim_cy4, brim_w4 * 0.88, hh4 * 0.08), (0, 0, 0, 110))
    rim_mids = (0.50, 0.35, 0.32, 0.20) if not back_view else (0.35, 0.25, 0.20, 0.12)
    rim_pts = [
        (cx4 - brim_w4 * 0.5, brim_cy4), (cx4 - brim_w4 * 0.38, brim_cy4 + brim_h4 * rim_mids[1]),
        (cx4, brim_cy4 + brim_h4 * rim_mids[0]), (cx4 + brim_w4 * 0.38, brim_cy4 + brim_h4 * rim_mids[1]),
        (cx4 + brim_w4 * 0.5, brim_cy4), (cx4 + brim_w4 * 0.38, brim_cy4 + brim_h4 * rim_mids[3]),
        (cx4, brim_cy4 + brim_h4 * rim_mids[2]), (cx4 - brim_w4 * 0.38, brim_cy4 + brim_h4 * rim_mids[3]),
    ]
    hi_surf.draw_polygon(rim_pts, c_silk)
    if not back_view:
        hi_surf.draw_lines(rim_pts[:5], color=c_rim_light, closed=False, width=1)


__all__ = ["_draw_baseball_cap", "_draw_knit_beanie", "_draw_top_hat"]
