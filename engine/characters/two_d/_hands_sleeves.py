"""
Stylized sleeve caps and tailored long-sleeve cuff renderers for rigged 2D characters.
"""

import math
from typing import Tuple
import skia

from engine.core.surface import _parse_color
from .._opts import hoodie_rib_palette, rgb_luminance, shade_rgb as _shade_rgb
from ..types import ShirtStyle


def _draw_short_sleeve_cap(
    canvas: skia.Canvas, p0: Tuple[float, float], p1: Tuple[float, float], thick: float,
    shirt_color: Tuple[int, int, int], eff_a: float, muscle: float = 1.0,
) -> None:
    """Draws a tailored T-shirt short sleeve cap over the contoured deltoid and upper bicep."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    seg_len = math.hypot(dx, dy)
    if seg_len <= 1e-3:
        return
    ux, uy = dx / seg_len, dy / seg_len
    nx, ny = -uy, ux

    sleeve_len = min(seg_len * 0.58, max(thick * 0.85, seg_len - thick * 0.30))
    r_sh = thick * 0.51
    r_hem = max(thick * 0.59, r_sh * (1.06 + 0.12 * muscle) * 1.13)
    ex, ey = p0[0] + ux * sleeve_len, p0[1] + uy * sleeve_len
    k_sh = 0.5523 * r_sh
    p_top_l, p_top_r = (p0[0] + nx * r_sh, p0[1] + ny * r_sh), (p0[0] - nx * r_sh, p0[1] - ny * r_sh)
    p_cap_top = (p0[0] - ux * r_sh, p0[1] - uy * r_sh)
    p_hem_r, p_hem_l = (ex - nx * r_hem, ey - ny * r_hem), (ex + nx * r_hem, ey + ny * r_hem)
    p_hem_mid = (ex + ux * (thick * 0.08), ey + uy * (thick * 0.08))
    r_mid = 0.5 * (r_sh + r_hem) + r_sh * 0.04 * muscle
    p_mid_r = (p0[0] + ux * (sleeve_len * 0.52) - nx * r_mid, p0[1] + uy * (sleeve_len * 0.52) - ny * r_mid)
    p_mid_l = (p0[0] + ux * (sleeve_len * 0.52) + nx * r_mid, p0[1] + uy * (sleeve_len * 0.52) + ny * r_mid)

    path = skia.Path()
    path.moveTo(*p_top_l)
    path.cubicTo(p_top_l[0] - ux * k_sh, p_top_l[1] - uy * k_sh, p_cap_top[0] + nx * k_sh, p_cap_top[1] + ny * k_sh, *p_cap_top)
    path.cubicTo(p_cap_top[0] - nx * k_sh, p_cap_top[1] - ny * k_sh, p_top_r[0] - ux * k_sh, p_top_r[1] - uy * k_sh, *p_top_r)
    path.quadTo(*p_mid_r, *p_hem_r)
    path.quadTo(*p_hem_mid, *p_hem_l)
    path.quadTo(*p_mid_l, *p_top_l)
    path.close()

    sh_path = skia.Path()
    sh_off = thick * 0.14
    sh_path.moveTo(*p_hem_r)
    sh_path.quadTo(*p_hem_mid, *p_hem_l)
    sh_path.lineTo(p_hem_l[0] + ux * sh_off, p_hem_l[1] + uy * sh_off)
    sh_path.quadTo(p_hem_mid[0] + ux * sh_off, p_hem_mid[1] + uy * sh_off, p_hem_r[0] + ux * sh_off, p_hem_r[1] + uy * sh_off)
    sh_path.close()
    canvas.drawPath(
        sh_path,
        skia.Paint(
            Color=_parse_color((0, 0, 0, int(round(32 * eff_a)))),
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.7, thick * 0.045)),
            AntiAlias=True,
        ),
    )
    canvas.drawPath(path, skia.Paint(Color=_parse_color(shirt_color, eff_a), Style=skia.Paint.kFill_Style, AntiAlias=True))

    canvas.save()
    canvas.clipPath(path, doAntiAlias=True)
    mx, my = 0.5 * (p0[0] + ex), 0.5 * (p0[1] + ey)
    cyl = skia.GradientShader.MakeLinear(
        points=[skia.Point(mx - nx * r_hem, my - ny * r_hem), skia.Point(mx + nx * r_hem, my + ny * r_hem)],
        colors=[_parse_color((0, 0, 0, int(round(24 * eff_a)))), _parse_color((0, 0, 0, 0)), _parse_color((0, 0, 0, int(round(24 * eff_a))))],
        positions=[0.0, 0.5, 1.0],
    )
    canvas.drawPath(path, skia.Paint(Shader=cyl, AntiAlias=True))

    hem_line = skia.Path()
    hem_line.moveTo(*p_hem_r)
    hem_line.quadTo(*p_hem_mid, *p_hem_l)
    canvas.drawPath(hem_line, skia.Paint(Color=_parse_color(_shade_rgb(shirt_color, 0.72), eff_a * 0.72), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.8, thick * 0.052), StrokeCap=skia.Paint.kButt_Cap, AntiAlias=True))

    st_off = -thick * 0.08
    hem_st = skia.Path()
    hem_st.moveTo(p_hem_r[0] + ux * st_off, p_hem_r[1] + uy * st_off)
    hem_st.quadTo(p_hem_mid[0] + ux * st_off, p_hem_mid[1] + uy * st_off, p_hem_l[0] + ux * st_off, p_hem_l[1] + uy * st_off)
    canvas.drawPath(hem_st, skia.Paint(Color=_parse_color(_shade_rgb(shirt_color, 0.68), eff_a * 0.42), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.55, thick * 0.032), StrokeCap=skia.Paint.kButt_Cap, AntiAlias=True))
    canvas.restore()


def _draw_suit_cuff(
    canvas: skia.Canvas, cx: float, cy: float, ux: float, uy: float,
    thumb_n: Tuple[float, float], thick: float, shirt_color: Tuple[int, int, int], eff_a: float,
) -> None:
    """Draws a plain, straight-draped tailored suit sleeve hem blending smoothly into the sleeve with no banded cuff."""
    nx, ny = -uy, ux
    r = thick * 0.486
    band_h = thick * 0.16
    top_c = (cx - ux * band_h, cy - uy * band_h)
    bot_c = (cx + ux * (thick * 0.02), cy + uy * (thick * 0.02))
    r_top = thick * 0.484
    bev = min(thick * 0.045, band_h * 0.45)

    # Smooth straight-draped open jacket hem matching the sleeve width cleanly (zero gathered cuff band)
    jacket_hem = skia.Path()
    jacket_hem.moveTo(top_c[0] + nx * r_top, top_c[1] + ny * r_top)
    jacket_hem.lineTo(top_c[0] - nx * r_top, top_c[1] - ny * r_top)
    jacket_hem.lineTo(bot_c[0] - nx * r - ux * bev, bot_c[1] - ny * r - uy * bev)
    jacket_hem.quadTo(bot_c[0] - nx * r, bot_c[1] - ny * r, bot_c[0] - nx * (r - bev), bot_c[1] - ny * (r - bev))
    jacket_hem.quadTo(bot_c[0] + ux * (thick * 0.022), bot_c[1] + uy * (thick * 0.022), bot_c[0] + nx * (r - bev), bot_c[1] + ny * (r - bev))
    jacket_hem.quadTo(bot_c[0] + nx * r, bot_c[1] + ny * r, bot_c[0] + nx * r - ux * bev, bot_c[1] + ny * r - uy * bev)
    jacket_hem.close()

    # Feather top edge cleanly into the sleeve so there is no horizontal band seam
    v_fade = skia.GradientShader.MakeLinear(
        points=[skia.Point(*top_c), skia.Point(bot_c[0] + ux * (thick * 0.022), bot_c[1] + uy * (thick * 0.022))],
        colors=[
            _parse_color(shirt_color, 0.0),
            _parse_color(shirt_color, eff_a),
            _parse_color(shirt_color, eff_a),
        ],
        positions=[0.0, 0.42, 1.0],
    )
    canvas.drawPath(jacket_hem, skia.Paint(Shader=v_fade, AntiAlias=True))

    canvas.save()
    canvas.clipPath(jacket_hem, doAntiAlias=True)
    mx, my = 0.5 * (top_c[0] + bot_c[0]), 0.5 * (top_c[1] + bot_c[1])
    c_grad = skia.GradientShader.MakeLinear(
        points=[skia.Point(mx - nx * r_top, my - ny * r_top), skia.Point(mx + nx * r_top, my + ny * r_top)],
        colors=[
            _parse_color((8, 12, 26, int(round(36 * eff_a)))),
            _parse_color((8, 12, 26, int(round(8 * eff_a)))),
            _parse_color((255, 255, 255, int(round(10 * eff_a)))),
            _parse_color((8, 12, 26, int(round(8 * eff_a)))),
            _parse_color((8, 12, 26, int(round(40 * eff_a)))),
        ],
        positions=[0.0, 0.24, 0.50, 0.76, 1.0],
    )
    v_mask = skia.GradientShader.MakeLinear(
        points=[skia.Point(*top_c), skia.Point(bot_c[0] + ux * (thick * 0.022), bot_c[1] + uy * (thick * 0.022))],
        colors=[skia.ColorSetARGB(0, 255, 255, 255), skia.ColorSetARGB(255, 255, 255, 255)],
        positions=[0.0, 0.45],
    )
    canvas.drawPath(jacket_hem, skia.Paint(Shader=skia.Shaders.Blend(skia.BlendMode.kDstIn, c_grad, v_mask), AntiAlias=True))

    # Crisp clean tailored blind-hem edge fold at the open sleeve end (no inner elastic rib line)
    hem_line = skia.Path()
    hem_line.moveTo(bot_c[0] - nx * r, bot_c[1] - ny * r)
    hem_line.quadTo(bot_c[0] + ux * (thick * 0.022), bot_c[1] + uy * (thick * 0.022), bot_c[0] + nx * r, bot_c[1] + ny * r)
    canvas.drawPath(hem_line, skia.Paint(Color=_parse_color(_shade_rgb(shirt_color, 0.62), eff_a * 0.78), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.75, thick * 0.044), StrokeCap=skia.Paint.kButt_Cap, AntiAlias=True))
    canvas.restore()


def _draw_dress_shirt_cuff(
    canvas: skia.Canvas, cx: float, cy: float, ux: float, uy: float,
    thumb_n: Tuple[float, float], thick: float, shirt_color: Tuple[int, int, int], eff_a: float,
) -> None:
    """Draws a tailored dress-shirt barrel cuff flush with the lower arm thickness, with stitch seam & pearl button."""
    nx, ny, bx, by, r = -uy, ux, -thumb_n[0], -thumb_n[1], thick * 0.488
    band_h = thick * 0.26
    lum = rgb_luminance(shirt_color)
    cuff_col = _shade_rgb(shirt_color, 0.96) if lum > 140 else _shade_rgb(shirt_color, 1.04)

    top_c = (cx - ux * band_h, cy - uy * band_h)
    bot_c = (cx + ux * (thick * 0.03), cy + uy * (thick * 0.03))
    band = skia.Path()
    band.moveTo(top_c[0] + nx * r, top_c[1] + ny * r)
    band.quadTo(top_c[0] + ux * (thick * 0.02), top_c[1] + uy * (thick * 0.02), top_c[0] - nx * r, top_c[1] - ny * r)
    band.lineTo(bot_c[0] - nx * (r * 0.94), bot_c[1] - ny * (r * 0.94))
    band.quadTo(cx + ux * (thick * 0.065), cy + uy * (thick * 0.065), bot_c[0] + nx * (r * 0.94), bot_c[1] + ny * (r * 0.94))
    band.close()
    canvas.drawPath(band, skia.Paint(Color=_parse_color(cuff_col, eff_a), AntiAlias=True))

    canvas.save()
    canvas.clipPath(band, doAntiAlias=True)
    mx, my = cx - ux * (band_h * 0.45), cy - uy * (band_h * 0.45)
    c_grad = skia.GradientShader.MakeLinear(
        points=[skia.Point(mx - nx * r, my - ny * r), skia.Point(mx + nx * r, my + ny * r)],
        colors=[
            _parse_color((8, 12, 26, int(round(58 * eff_a)))),
            _parse_color((8, 12, 26, int(round(14 * eff_a)))),
            _parse_color((255, 255, 255, int(round(18 * eff_a)))),
            _parse_color((8, 12, 26, int(round(14 * eff_a)))),
            _parse_color((8, 12, 26, int(round(58 * eff_a)))),
        ],
        positions=[0.0, 0.24, 0.50, 0.76, 1.0],
    )
    canvas.drawPath(band, skia.Paint(Shader=c_grad, AntiAlias=True))
    canvas.drawPath(band, skia.Paint(Color=_parse_color(_shade_rgb(shirt_color, 0.65), eff_a * 0.68), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.7, thick * 0.045), StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True))
    canvas.restore()

    b_cx = float(cx + bx * (r * 0.50) - ux * (band_h * 0.46))
    b_cy = float(cy + by * (r * 0.50) - uy * (band_h * 0.46))
    b_r = max(0.85, thick * 0.048)
    canvas.drawCircle(b_cx, b_cy, float(b_r * 1.18), skia.Paint(Color=_parse_color(_shade_rgb(shirt_color, 0.55), eff_a * 0.65), AntiAlias=True))
    canvas.drawCircle(b_cx, b_cy, float(b_r), skia.Paint(Color=_parse_color((220, 226, 236), eff_a * 0.94), AntiAlias=True))


def _build_hoodie_cuff_geom(cx: float, cy: float, ux: float, uy: float, thick: float) -> Tuple[skia.Path, dict]:
    """Constructs a flush rounded knit hoodie cuff path covering the full sleeve thickness cleanly."""
    nx, ny = -uy, ux
    band_h, r_top, r_hem, arc_drop = thick * 0.34, thick * 0.492, thick * 0.466, thick * 0.050
    top_c = (cx - ux * band_h, cy - uy * band_h)
    bot_c = (cx + ux * (thick * 0.04), cy + uy * (thick * 0.04))
    p_tl, p_tr = (top_c[0] + nx * r_top, top_c[1] + ny * r_top), (top_c[0] - nx * r_top, top_c[1] - ny * r_top)
    p_top_mid = (top_c[0] + ux * arc_drop, top_c[1] + uy * arc_drop)
    r_corner = min(thick * 0.08, band_h * 0.35)
    p_br_turn = (bot_c[0] - nx * r_hem - ux * r_corner, bot_c[1] - ny * r_hem - uy * r_corner)
    p_br_hem = (bot_c[0] - nx * (r_hem - r_corner), bot_c[1] - ny * (r_hem - r_corner))
    p_bl_hem = (bot_c[0] + nx * (r_hem - r_corner), bot_c[1] + ny * (r_hem - r_corner))
    p_bl_turn = (bot_c[0] + nx * r_hem - ux * r_corner, bot_c[1] + ny * r_hem - uy * r_corner)
    p_bot_mid = (bot_c[0] + ux * arc_drop, bot_c[1] + uy * arc_drop)

    band = skia.Path()
    band.moveTo(*p_tl)
    band.quadTo(*p_top_mid, *p_tr)
    band.cubicTo(top_c[0] - nx * r_top + ux * (band_h * 0.38), top_c[1] - ny * r_top + uy * (band_h * 0.38), p_br_turn[0] - ux * (band_h * 0.25), p_br_turn[1] - uy * (band_h * 0.25), *p_br_turn)
    band.quadTo(bot_c[0] - nx * r_hem, bot_c[1] - ny * r_hem, *p_br_hem)
    band.quadTo(*p_bot_mid, *p_bl_hem)
    band.quadTo(bot_c[0] + nx * r_hem, bot_c[1] + ny * r_hem, *p_bl_turn)
    band.cubicTo(p_bl_turn[0] - ux * (band_h * 0.25), p_bl_turn[1] - uy * (band_h * 0.25), top_c[0] + nx * r_top + ux * (band_h * 0.38), top_c[1] + ny * r_top + uy * (band_h * 0.38), *p_tl)
    band.close()
    return band, {"top_c": top_c, "bot_c": bot_c, "p_tl": p_tl, "p_tr": p_tr, "p_top_mid": p_top_mid, "band_h": band_h, "r_top": r_top, "arc_drop": arc_drop}


def _draw_hoodie_cuff(
    canvas: skia.Canvas, cx: float, cy: float, ux: float, uy: float,
    thick: float, shirt_color: Tuple[int, int, int], eff_a: float,
) -> None:
    """Draws a plush cotton-knit hoodie sleeve cuff with cylindrical highlights and curl shadow."""
    nx, ny = -uy, ux
    band, g = _build_hoodie_cuff_geom(cx, cy, ux, uy, thick)
    top_c, bot_c, p_tl, p_tr, p_top_mid = g["top_c"], g["bot_c"], g["p_tl"], g["p_tr"], g["p_top_mid"]
    rib_pal = hoodie_rib_palette(shirt_color)
    cols = rib_pal["stops"]
    edge_a = int(rib_pal["edge_a"])

    band_grad = skia.GradientShader.MakeLinear(
        points=[skia.Point(*top_c), skia.Point(bot_c[0] + ux * (g["arc_drop"] * 0.5), bot_c[1] + uy * (g["arc_drop"] * 0.5))],
        colors=[_parse_color(c, eff_a) for c in cols], positions=[0.0, 0.38, 1.0],
    )
    canvas.drawPath(band, skia.Paint(Shader=band_grad, AntiAlias=True))

    canvas.save()
    canvas.clipPath(band, doAntiAlias=True)
    mx, my = 0.5 * (top_c[0] + bot_c[0]), 0.5 * (top_c[1] + bot_c[1])
    h_grad = skia.GradientShader.MakeLinear(
        points=[skia.Point(mx - nx * g["r_top"], my - ny * g["r_top"]), skia.Point(mx + nx * g["r_top"], my + ny * g["r_top"])],
        colors=[_parse_color((8, 12, 26, int(round(edge_a * eff_a)))), _parse_color((8, 12, 26, int(round(edge_a * 0.28 * eff_a)))), _parse_color((255, 255, 255, int(round(22 * eff_a)))), _parse_color((8, 12, 26, int(round(edge_a * 0.28 * eff_a)))), _parse_color((8, 12, 26, int(round(edge_a * eff_a))))],
        positions=[0.0, 0.24, 0.50, 0.76, 1.0],
    )
    canvas.drawPath(band, skia.Paint(Shader=h_grad, AntiAlias=True))

    seam = skia.Path()
    seam.moveTo(p_tl[0] + nx * 1.5, p_tl[1] + ny * 1.5)
    seam.quadTo(*p_top_mid, p_tr[0] - nx * 1.5, p_tr[1] - ny * 1.5)
    canvas.save()
    sh_shift = max(0.5, thick * 0.035)
    canvas.translate(ux * sh_shift, uy * sh_shift)
    canvas.drawPath(seam, skia.Paint(Color=_parse_color((8, 12, 26, int(round(28 * eff_a)))), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.7, thick * 0.052), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.8, thick * 0.065)), AntiAlias=True))
    canvas.restore()

    b_off, band_h = max(1.0, g["band_h"] * 0.25), g["band_h"]
    bot_clip = skia.Path()
    bot_clip.moveTo(p_tl[0] + nx * 2.0 + ux * b_off, p_tl[1] + ny * 2.0 + uy * b_off)
    bot_clip.lineTo(p_tr[0] - nx * 2.0 + ux * b_off, p_tr[1] - ny * 2.0 + uy * b_off)
    bot_clip.lineTo(p_tr[0] - nx * 2.0 + ux * (band_h * 1.6), p_tr[1] - ny * 2.0 + uy * (band_h * 1.6))
    bot_clip.lineTo(p_tl[0] + nx * 2.0 + ux * (band_h * 1.6), p_tl[1] + ny * 2.0 + uy * (band_h * 1.6))
    bot_clip.close()
    canvas.save()
    canvas.clipPath(bot_clip, doAntiAlias=False)
    canvas.drawPath(band, skia.Paint(Color=_parse_color((10, 15, 28, int(round(edge_a * 0.62 * eff_a)))), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.1, thick * 0.09), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.65, thick * 0.05)), AntiAlias=True))
    canvas.drawPath(band, skia.Paint(Color=_parse_color(rib_pal["seam"], eff_a * 0.52), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.6, thick * 0.044), AntiAlias=True))
    canvas.restore()

    # Subtle top seam stitch + soft plush crown sheen clipped strictly inside the cuff band
    canvas.drawPath(seam, skia.Paint(Color=_parse_color(rib_pal["seam"], eff_a * 0.48), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.5, thick * 0.036), AntiAlias=True))
    hi_off = max(0.35, thick * 0.022)
    fold_hi = skia.Path()
    fold_hi.moveTo(p_tl[0] + ux * hi_off, p_tl[1] + uy * hi_off)
    fold_hi.quadTo(p_top_mid[0] + ux * hi_off, p_top_mid[1] + uy * hi_off, p_tr[0] + ux * hi_off, p_tr[1] + uy * hi_off)
    canvas.drawPath(fold_hi, skia.Paint(Color=_parse_color(rib_pal["hi"], eff_a * 0.28), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.45, thick * 0.035), AntiAlias=True))
    canvas.restore()


def _draw_long_sleeve_cuff(
    canvas: skia.Canvas, cuff_px: Tuple[float, float], u1: Tuple[float, float], thumb_n: Tuple[float, float],
    thick: float, shirt_color: Tuple[int, int, int], shirt_style: ShirtStyle, eff_a: float,
) -> None:
    """Dispatches styled sleeve cuff drawing for suit, dress shirt, hoodie, or fallback sleeves."""
    cx, cy = cuff_px
    ux, uy = u1
    if shirt_style == ShirtStyle.SUIT:
        _draw_suit_cuff(canvas, cx, cy, ux, uy, thumb_n, thick, shirt_color, eff_a)
        return
    if shirt_style == ShirtStyle.DRESS_SHIRT:
        _draw_dress_shirt_cuff(canvas, cx, cy, ux, uy, thumb_n, thick, shirt_color, eff_a)
        return
    if shirt_style == ShirtStyle.HOODIE:
        _draw_hoodie_cuff(canvas, cx, cy, ux, uy, thick, shirt_color, eff_a)
        return

    nx, ny = -uy, ux
    band_h, r_top, r_bot = thick * 0.16, thick * 0.495, thick * 0.475
    lum = rgb_luminance(shirt_color)
    cuff_col = _shade_rgb(shirt_color, 1.0, 18) if lum < 45 else _shade_rgb(shirt_color, 0.84)
    p1_r, p1_l = (cx - nx * r_bot + ux * (thick * 0.04), cy - ny * r_bot + uy * (thick * 0.04)), (cx + nx * r_bot + ux * (thick * 0.04), cy + ny * r_bot + uy * (thick * 0.04))
    band = skia.Path()
    band.moveTo(cx + nx * r_top - ux * band_h, cy + ny * r_top - uy * band_h)
    band.lineTo(cx - nx * r_top - ux * band_h, cy - ny * r_top - uy * band_h)
    band.lineTo(*p1_r)
    band.quadTo(cx + ux * (thick * 0.10), cy + uy * (thick * 0.10), *p1_l)
    band.close()
    canvas.drawPath(band, skia.Paint(Color=_parse_color(cuff_col, eff_a), AntiAlias=True))

    rim = skia.Path()
    rim.moveTo(*p1_r)
    rim.quadTo(cx + ux * (thick * 0.10), cy + uy * (thick * 0.10), *p1_l)
    canvas.save()
    canvas.clipPath(band, doAntiAlias=True)
    canvas.drawPath(rim, skia.Paint(Color=_parse_color(_shade_rgb(shirt_color, 0.65), eff_a * 0.70), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.7, thick * 0.05), StrokeCap=skia.Paint.kButt_Cap, AntiAlias=True))
    canvas.restore()


__all__ = ["_draw_long_sleeve_cuff", "_draw_short_sleeve_cap"]
