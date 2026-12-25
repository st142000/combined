"""
Casual apparel renderers (hoodie, t-shirt, tank top) and standalone neckwear for characters.
"""

import math
from typing import Any, Dict, Optional, Tuple
import skia

from engine.core.rect import Rect
from engine.core.surface import Surface, _parse_color
from ._clothing_neckwear import _draw_bowtie, _draw_hoodie_grommet_and_aglet, _draw_rounded_neck_collar
from .._opts import hoodie_rib_palette, rgb_luminance, shade_rgb, shade_rgba, tank_trim_palette
from ._prim_torso import _get_shoulder_specs, get_shoulder_slope_y
from ..types import BodyType, ShirtStyle


def _hoodie_seam_y(x_val: float, itx: int, hip_half_w: float, band_top_y: int, seam_mid_drop: float) -> float:
    """Evaluates vertical drop of the curved hoodie waistband top seam at horizontal offset `x_val`."""
    u = max(-1.0, min(1.0, (x_val - itx) / hip_half_w))
    return band_top_y + seam_mid_drop * (1.0 - u * u)


def _draw_hoodie_waistband(
    canvas: Optional[skia.Canvas], p: Dict[str, Any], hip_half_w: float,
    hem_ctrl_drop: float, seam_mid_drop: float, band_top_y: int,
) -> None:
    """Draws the plush cotton-ribbed hoodie waistband flush to the bottom hem."""
    if canvas is None:
        return
    itx, tw, th, bot_y, r, g, b = p["itx"], p["tw"], p["th"], p["bot_y"], p["r"], p["g"], p["b"]
    is_3d = bool(p.get("is_3d_atlas"))
    span_w = max(hip_half_w + 4.0, float(tw) * 0.90) if is_3d else (hip_half_w + 4.0)
    bot_pad = float(bot_y) + (max(hem_ctrl_drop + 14.0, float(th) * 0.25) if is_3d else max(hem_ctrl_drop + 14.0, float(th) * 0.08))

    path_seam = skia.Path()
    path_seam.moveTo(float(itx - span_w), float(band_top_y))
    path_seam.quadTo(float(itx), float(band_top_y + hem_ctrl_drop), float(itx + span_w), float(band_top_y))
    path_band = skia.Path()
    path_band.moveTo(float(itx - span_w), float(band_top_y))
    path_band.quadTo(float(itx), float(band_top_y + hem_ctrl_drop), float(itx + span_w), float(band_top_y))
    path_band.lineTo(float(itx + span_w), bot_pad)
    path_band.lineTo(float(itx - span_w), bot_pad)
    path_band.close()

    rgb = (r, g, b)
    rib_pal = hoodie_rib_palette(rgb)
    edge_a = int(rib_pal["edge_a"])

    canvas.save()
    canvas.clipPath(path_band, doAntiAlias=True)
    rect_b = skia.Rect.MakeLTRB(float(itx - tw * (1.2 if is_3d else 1.0)), float(band_top_y - 2.0), float(itx + tw * (1.2 if is_3d else 1.0)), bot_pad)
    # 3D plush cushioned bevel gradient (tuck crease -> illuminated crown -> underside roll shadow)
    canvas.drawRect(rect_b, skia.Paint(Shader=skia.GradientShader.MakeLinear(
        points=[skia.Point(0.0, float(band_top_y)), skia.Point(0.0, float(bot_y + hem_ctrl_drop))],
        colors=[_parse_color((*c, 255)) for c in rib_pal["stops"]],
        positions=[0.0, 0.38, 1.0],
    ), Style=skia.Paint.kFill_Style, AntiAlias=True))

    if not is_3d:
        # Cylindrical torso wrap shadow & subtle center sheen
        canvas.drawRect(rect_b, skia.Paint(Shader=skia.GradientShader.MakeLinear(
            points=[skia.Point(float(itx - hip_half_w), 0.0), skia.Point(float(itx + hip_half_w), 0.0)],
            colors=[_parse_color(c) for c in ((8, 12, 26, edge_a), (8, 12, 26, int(edge_a * 0.28)), (255, 255, 255, 22), (8, 12, 26, int(edge_a * 0.28)), (8, 12, 26, edge_a))],
            positions=[0.0, 0.24, 0.50, 0.76, 1.0],
        ), AntiAlias=True))

    # Soft tucked fleece overhang shadow along the upper waistband seam
    canvas.save()
    canvas.translate(0.0, max(0.8, tw * 0.0065))
    canvas.drawPath(path_seam, skia.Paint(
        Color=_parse_color((8, 12, 26, 30)),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=max(1.0, tw * 0.011),
        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(max(1.1, tw * 0.015))),
        AntiAlias=True,
    ))
    canvas.restore()

    if not is_3d:
        canvas.save()
        canvas.clipRect(skia.Rect.MakeLTRB(float(itx - tw), float(band_top_y + 2.0), float(itx + tw), bot_pad), doAntiAlias=False)
        canvas.drawPath(p["torso_path"], skia.Paint(Color=_parse_color((10, 15, 28, int(edge_a * 0.62))), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.3, tw * 0.012), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(max(0.7, tw * 0.008))), AntiAlias=True))
        canvas.drawPath(p["torso_path"], skia.Paint(Color=_parse_color((*rib_pal["seam"], 86)), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.75, round(tw * 0.0055, 1)), AntiAlias=True))
        canvas.restore()
    canvas.restore()

    # Crisp waistband top seam stitch + soft fold highlight
    canvas.drawPath(path_seam, skia.Paint(Color=_parse_color((*rib_pal["seam"], 128)), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.65, tw * 0.005), AntiAlias=True))
    fold_hi = skia.Path()
    fold_hi.moveTo(float(itx - span_w), float(band_top_y + 0.9))
    fold_hi.quadTo(float(itx), float(band_top_y + hem_ctrl_drop + 0.9), float(itx + span_w), float(band_top_y + 0.9))
    canvas.drawPath(fold_hi, skia.Paint(Color=_parse_color((*rib_pal["hi"], 44)), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.55, tw * 0.0045), AntiAlias=True))


def _draw_pocket_cavities_and_fill(
    canvas: skia.Canvas, p: Dict[str, Any], path_pock: skia.Path,
    pts: Tuple[Tuple[float, float], ...], ctrls: Tuple[float, float, float, float],
    geom: Tuple[float, float, int],
) -> None:
    """Draws soft recessed hoodie pocket cavities, 3D drop shadow, and contoured fleece volume."""
    itx, tw, th, r, g, b = p["itx"], p["tw"], p["th"], p["r"], p["g"], p["b"]
    w_top_l, w_top_r, w_bot_l, w_bot_r = pts
    ctrl_l_x, ctrl_l_y, ctrl_r_x, ctrl_r_y = ctrls
    pock_top_y, seam_center_y, half_bot = geom
    rgb = (r, g, b)
    lum = rgb_luminance(rgb)
    cav_rgb = shade_rgb(rgb, 0.62 if lum > 180.0 else (0.38 if lum > 60.0 else 0.18))

    # Soft blurred ambient occlusion inside side hand openings (no hard crescent outline)
    cav_w = max(2.2, tw * 0.022)
    cav_blur = max(1.2, tw * 0.014)
    cav_a = 68 if lum > 180.0 else (92 if lum > 60.0 else 80)
    for sign, wt, wb, cx_c, cy_c in ((1, w_top_r, w_bot_r, ctrl_r_x, ctrl_r_y), (-1, w_top_l, w_bot_l, ctrl_l_x, ctrl_l_y)):
        pc = skia.Path()
        pc.moveTo(float(wt[0] - sign * cav_w * 0.2), float(wt[1] + 0.5))
        pc.quadTo(float(cx_c + sign * cav_w * 0.85), float(cy_c), float(wb[0] - sign * cav_w * 0.1), float(wb[1] - 0.6))
        pc.quadTo(float(cx_c - sign * cav_w * 0.35), float(cy_c), float(wt[0] - sign * cav_w * 0.2), float(wt[1] + 0.5))
        pc.close()
        canvas.drawPath(
            pc,
            skia.Paint(
                Color=_parse_color((*cav_rgb, cav_a)),
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(cav_blur)),
                AntiAlias=True,
            ),
        )
        # Subtle inner crevice shadow hugging the curved entry opening
        crev = skia.Path()
        crev.moveTo(float(wt[0]), float(wt[1] + 0.6))
        crev.quadTo(float(cx_c + sign * cav_w * 0.18), float(cy_c), float(wb[0]), float(wb[1] - 0.5))
        canvas.drawPath(
            crev,
            skia.Paint(
                Color=_parse_color((*cav_rgb, int(cav_a * 0.58))),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(0.8, tw * 0.010),
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(max(0.5, tw * 0.005))),
                AntiAlias=True,
            ),
        )

    # Soft multi-pass 3D pouch elevation shadow onto underlying hoodie fleece
    sh_a1 = 22 if lum > 180.0 else 36
    sh_a2 = 14 if lum > 180.0 else 22
    for dy_s, alpha_s, blur_s in ((max(0.9, th * 0.005), sh_a1, max(2.0, tw * 0.018)), (0.5, sh_a2, max(0.8, tw * 0.007))):
        canvas.save()
        canvas.translate(0.0, float(dy_s))
        canvas.drawPath(path_pock, skia.Paint(Color=_parse_color((10, 15, 28, alpha_s)), Style=skia.Paint.kFill_Style, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(blur_s)), AntiAlias=True))
        canvas.restore()

    # Contoured fleece pocket fill: gentle top catchlight -> natural body -> soft lower hem shade
    top_hi = 1.045 if lum < 180.0 else 1.02
    bot_shade = 0.94 if lum > 180.0 else (0.90 if lum > 45.0 else 0.94)
    canvas.drawPath(path_pock, skia.Paint(Shader=skia.GradientShader.MakeLinear(
        points=[skia.Point(0.0, float(pock_top_y)), skia.Point(0.0, float(seam_center_y))],
        colors=[_parse_color(shade_rgba(rgb, top_hi, 3 if lum < 180.0 else 1)), _parse_color(shade_rgba(rgb, 1.00)), _parse_color(shade_rgba(rgb, bot_shade))],
        positions=[0.0, 0.45, 1.0],
    ), Style=skia.Paint.kFill_Style, AntiAlias=True))

    canvas.save()
    canvas.clipPath(path_pock, doAntiAlias=True)
    # Subtle horizontal cylindrical wrap sheen matching torso volume
    canvas.drawPath(path_pock, skia.Paint(Shader=skia.GradientShader.MakeLinear(
        points=[skia.Point(float(itx - half_bot), 0.0), skia.Point(float(itx + half_bot), 0.0)],
        colors=[_parse_color((0, 0, 0, 10 if lum > 180.0 else 15)), _parse_color((255, 255, 255, 10 if lum < 180.0 else 6)), _parse_color((0, 0, 0, 10 if lum > 180.0 else 15))],
        positions=[0.0, 0.5, 1.0],
    ), AntiAlias=True))
    # Soft studio highlight lip along upper edge and pocket entry curves
    hi_col = (255, 255, 255, 42 if lum < 180.0 else 55) if lum < 60.0 else shade_rgba(rgb, 1.16, 14, alpha=58)
    p_lip = skia.Paint(Color=_parse_color(hi_col), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.75, tw * 0.008), StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True)
    canvas.drawLine(float(w_top_l[0] + tw * 0.015), float(pock_top_y + 0.8), float(w_top_r[0] - tw * 0.015), float(pock_top_y + 0.8), p_lip)
    for sign, wt, wb, cx_c, cy_c in ((1, w_top_r, w_bot_r, ctrl_r_x, ctrl_r_y), (-1, w_top_l, w_bot_l, ctrl_l_x, ctrl_l_y)):
        po = skia.Path()
        po.moveTo(float(wt[0] - sign * 0.7), float(wt[1] + 0.6))
        po.quadTo(float(cx_c - sign * 0.7), float(cy_c), float(wb[0] - sign * 0.7), float(wb[1]))
        canvas.drawPath(po, p_lip)
    canvas.restore()


def _draw_hoodie_pocket_and_stitch(
    canvas: skia.Canvas, p: Dict[str, Any],
    pocket_pts: Tuple[Tuple[float, float], ...],
    geom: Tuple[float, float, float, int, int],
) -> None:
    """Draws a smoothly rounded 3D kangaroo pouch with natural studio shadow depth and clean seams."""
    w_top_l, w_top_r, w_bot_l, w_bot_r, p_bot_l, p_bot_r = pocket_pts
    pock_top_y, seam_center_y, pock_bot_ctrl_y, half_bot, hand_h = geom
    itx, tw, r, g, b = p["itx"], p["tw"], p["r"], p["g"], p["b"]
    ctrl_r_x = w_top_r[0] + (w_bot_r[0] - w_top_r[0]) * 0.36 - (tw * 0.010)
    ctrl_r_y = pock_top_y + hand_h * 0.50
    ctrl_l_x = w_top_l[0] + (w_bot_l[0] - w_top_l[0]) * 0.36 + (tw * 0.010)
    ctrl_l_y = pock_top_y + hand_h * 0.50

    # Smoothly rounded top corners and gently tapered side tabs
    r_top = max(1.8, tw * 0.018)
    path_pock = skia.Path()
    path_pock.moveTo(float(w_top_l[0] + r_top), float(pock_top_y))
    path_pock.lineTo(float(w_top_r[0] - r_top), float(pock_top_y))
    path_pock.quadTo(float(w_top_r[0]), float(pock_top_y), float(w_top_r[0] + (w_bot_r[0] - w_top_r[0]) * 0.04), float(pock_top_y + r_top * 0.85))
    path_pock.quadTo(float(ctrl_r_x), float(ctrl_r_y), float(w_bot_r[0]), float(w_bot_r[1]))
    path_pock.lineTo(*map(float, p_bot_r))
    path_pock.quadTo(float(itx), float(pock_bot_ctrl_y), float(p_bot_l[0]), float(p_bot_l[1]))
    path_pock.lineTo(*map(float, w_bot_l))
    path_pock.quadTo(float(ctrl_l_x), float(ctrl_l_y), float(w_top_l[0] - (w_top_l[0] - w_bot_l[0]) * 0.04), float(pock_top_y + r_top * 0.85))
    path_pock.quadTo(float(w_top_l[0]), float(pock_top_y), float(w_top_l[0] + r_top), float(pock_top_y))
    path_pock.close()

    _draw_pocket_cavities_and_fill(
        canvas, p, path_pock, (w_top_l, w_top_r, w_bot_l, w_bot_r),
        (ctrl_l_x, ctrl_l_y, ctrl_r_x, ctrl_r_y), (pock_top_y, seam_center_y, half_bot),
    )

    # Subtle ambient perimeter definition (no harsh black outlines or boxy inner loops)
    rgb = (r, g, b)
    lum = rgb_luminance(rgb)
    seam_col = shade_rgba(rgb, 0.78 if lum > 180.0 else (0.68 if lum > 55.0 else 0.45), alpha=88 if lum > 55.0 else 110)
    canvas.drawPath(
        path_pock,
        skia.Paint(
            Color=_parse_color(seam_col),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(0.55, tw * 0.0052),
            StrokeJoin=skia.Paint.kRound_Join,
            StrokeCap=skia.Paint.kRound_Cap,
            AntiAlias=True,
        ),
    )


def _draw_hoodie_neckline_and_cords(surface: Surface, canvas: Optional[skia.Canvas], p: Dict[str, Any]) -> None:
    """Draws the aligned symmetric hood cowl neckline, metal grommets, cords, and aglets."""
    itx, tw, th, top_y, r, g, b, cfg, sf_est = p["itx"], p["tw"], p["th"], p["top_y"], p["r"], p["g"], p["b"], p["cfg"], p["sf_est"]
    rgb = (r, g, b)
    lum = rgb_luminance(rgb)
    c_flap_hi = shade_rgba(rgb, 1.02, 4)
    c_flap_lo = shade_rgba(rgb, 0.94 if lum > 180.0 else 0.92)
    c_seam = shade_rgba(rgb, 0.72 if lum > 180.0 else 0.58, alpha=165)
    c_hi = shade_rgba(rgb, 1.15, 10, alpha=50)
    tw_n, th_n = max(4, int(round(0.58 * 0.84 * sf_est))), max(4, int(round(0.76 * 1.03 * sf_est)))
    col_w = int(round(tw_n * 0.54)) + (1 if int(round(tw_n * 0.54)) % 2 else 0)
    col_h = int(th_n * 0.150)

    is_3d = bool(p.get("is_3d_atlas"))
    top_pad = max(2, int(round(th * 0.018))) if is_3d else 0
    y_3d_off = float(th) * 0.0025 if is_3d else 0.0
    if canvas is not None:
        # Build one perfectly symmetric cowl silhouette meeting cleanly at center seam `itx`
        hw_col = col_w * 0.46
        y_outer = float(top_y + y_3d_off + get_shoulder_slope_y(hw_col, float(tw), float(th), cfg))
        y_center_bot = float(top_y + y_3d_off + col_h * 0.88)
        y_base = float(top_y + y_3d_off + col_h * 0.98)

        if top_pad > 0:
            canvas.drawRect(
                skia.Rect.MakeLTRB(float(itx - hw_col), float(top_y - top_pad), float(itx + hw_col), y_outer + 2.0),
                skia.Paint(Color=_parse_color(c_flap_lo), Style=skia.Paint.kFill_Style, AntiAlias=True),
            )

        cowl = skia.Path()
        cowl.moveTo(float(itx - hw_col), y_outer)
        cowl.lineTo(float(itx + hw_col), y_outer)
        cowl.cubicTo(
            float(itx + col_w * 0.44), float(top_y + y_3d_off + col_h * 0.60),
            float(itx + col_w * 0.38), float(top_y + y_3d_off + col_h * 0.95),
            float(itx + col_w * 0.26), y_base,
        )
        cowl.quadTo(float(itx + col_w * 0.11), float(top_y + y_3d_off + col_h * 1.01), float(itx), y_center_bot)
        cowl.quadTo(float(itx - col_w * 0.11), float(top_y + y_3d_off + col_h * 1.01), float(itx - col_w * 0.26), y_base)
        cowl.cubicTo(
            float(itx - col_w * 0.38), float(top_y + y_3d_off + col_h * 0.95),
            float(itx - col_w * 0.44), float(top_y + y_3d_off + col_h * 0.60),
            float(itx - hw_col), y_outer,
        )
        cowl.close()

        sh_a = 26 if lum > 180.0 else 42
        canvas.save()
        canvas.translate(0.0, float(max(1.0, th * 0.008)))
        canvas.drawPath(cowl, skia.Paint(Color=_parse_color((10, 14, 24, sh_a)), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(max(1.0, tw * 0.012))), AntiAlias=True))
        canvas.restore()

        flap_sh = skia.GradientShader.MakeLinear(
            points=[skia.Point(0.0, y_outer), skia.Point(0.0, float(top_y + y_3d_off + col_h))],
            colors=[_parse_color(c_flap_lo), _parse_color(c_flap_hi)],
            positions=[0.0, 1.0],
        )
        canvas.drawPath(cowl, skia.Paint(Shader=flap_sh, Style=skia.Paint.kFill_Style, AntiAlias=True))

        # Crisp aligned outer cowl edge & highlight
        outer_edge = skia.Path()
        outer_edge.moveTo(float(itx - hw_col), y_outer)
        outer_edge.cubicTo(
            float(itx - col_w * 0.44), float(top_y + y_3d_off + col_h * 0.60),
            float(itx - col_w * 0.38), float(top_y + y_3d_off + col_h * 0.95),
            float(itx - col_w * 0.26), y_base,
        )
        outer_edge.quadTo(float(itx - col_w * 0.11), float(top_y + y_3d_off + col_h * 1.01), float(itx), y_center_bot)
        outer_edge.quadTo(float(itx + col_w * 0.11), float(top_y + y_3d_off + col_h * 1.01), float(itx + col_w * 0.26), y_base)
        outer_edge.cubicTo(
            float(itx + col_w * 0.38), float(top_y + y_3d_off + col_h * 0.95),
            float(itx + col_w * 0.44), float(top_y + y_3d_off + col_h * 0.60),
            float(itx + hw_col), y_outer,
        )
        # Subtle collar piping extending smoothly along the upper neck opening outside cowl flaps
        wing_w = max(hw_col * 1.45, tw * 0.24)
        wing_y = float(top_y + y_3d_off + max(0.8, th * 0.004))
        piping = skia.Path()
        piping.moveTo(float(itx - wing_w), wing_y + max(0.5, th * 0.008))
        piping.quadTo(float(itx - hw_col * 1.15), wing_y, float(itx - hw_col), y_outer)
        piping.moveTo(float(itx + hw_col), y_outer)
        piping.quadTo(float(itx + hw_col * 1.15), wing_y, float(itx + wing_w), wing_y + max(0.5, th * 0.008))
        canvas.drawPath(piping, skia.Paint(Color=_parse_color(c_seam), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.75, tw * 0.005), StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True))

        sw_seam = max(0.75, tw * 0.0055)
        canvas.drawPath(outer_edge, skia.Paint(Color=_parse_color(c_seam), Style=skia.Paint.kStroke_Style, StrokeWidth=sw_seam, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True))
        canvas.drawPath(outer_edge, skia.Paint(Color=_parse_color(c_hi), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.45, tw * 0.003), StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True))
        # Exact aligned vertical center seam joining left & right cowl halves
        canvas.drawLine(float(itx), float(top_y - top_pad), float(itx), y_center_bot, skia.Paint(Color=_parse_color(c_seam), Style=skia.Paint.kStroke_Style, StrokeWidth=sw_seam, StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True))
    else:
        for sign in (1, -1):
            t_pts = [(itx + sign * int(round((s / 8.0) * col_w * 0.46)), top_y - top_pad + int(get_shoulder_slope_y(float(int(round((s / 8.0) * col_w * 0.46))), float(tw), float(th), cfg))) for s in range(9)]
            out_bot = (itx + sign * int(col_w * 0.36), top_y + col_h)
            in_bot = (itx, top_y + int(col_h * 0.88))
            poly = t_pts + [out_bot, in_bot]
            surface.draw_polygon([(pt[0], pt[1] + 2) for pt in poly], (20, 25, 35, 45))
            surface.draw_polygon(poly, c_flap_hi)
            surface.draw_line(t_pts[-1], out_bot, c_seam, width=1)
            surface.draw_line(out_bot, in_bot, c_seam, width=1)
        surface.draw_line((itx, top_y - top_pad), (itx, top_y + int(col_h * 0.88)), c_seam, width=1)

    spacing, collar_y = int(round(tw_n * 0.118)), top_y + int(round(y_3d_off)) + int(col_h * 0.42)
    eyelet_r = max(2, int(round(tw_n * 0.046)))
    cord_w = max(1, int(round(tw_n * 0.026))) | 1
    aglet_w = max(cord_w + 2, int(round(tw_n * 0.038))) | 1
    geom = {
        "eyelet_r": eyelet_r, "R": eyelet_r, "BW": max(1, max(2, int(round(tw_n * 0.018)))),
        "IN_R": max(1, eyelet_r - max(2, int(round(tw_n * 0.018)))), "SH_R": eyelet_r + max(1, int(round(tw_n * 0.006))),
        "cord_len": int(th_n * 0.22), "cord_w": cord_w, "aglet_h": max(2, int(round(th_n * 0.072))), "aglet_w": aglet_w,
        "aglet_rad": max(0, int(round(tw_n * 0.012))), "crimp_y_off": max(1, int(round(th_n * 0.014))), "spec_w": max(1, int(round(tw_n * 0.009))),
    }
    for dx in (-spacing, spacing):
        _draw_hoodie_grommet_and_aglet(surface, itx + dx, collar_y, geom)


def _draw_hoodie_back_drape(
    canvas: Optional[skia.Canvas],
    itx: int,
    tw: int,
    th: int,
    top_y: int,
    rgb: Tuple[int, int, int],
    is_3d_atlas: bool = False,
) -> None:
    """Renders a realistic resting back-view hoodie hood drape and folded rim over the upper back."""
    if canvas is None or tw <= 0 or th <= 0:
        return
    lum = rgb_luminance(rgb)
    c_hi = shade_rgba(rgb, 1.07 if lum < 170.0 else 1.02)
    c_mid = shade_rgba(rgb, 0.94 if lum < 170.0 else 0.92)
    c_seam = shade_rgba(rgb, 0.64)
    c_rim = shade_rgba(rgb, 1.15 if lum < 180.0 else 1.04, alpha=95)

    hw_top = float(tw) * 0.205
    hw_mid = float(tw) * 0.260
    hw_bot = float(tw) * 0.175
    y_top = float(top_y) - (float(tw) * 0.04 if is_3d_atlas else max(1.5, float(th) * 0.015))
    drape_h = float(th) * 0.195
    y_mid = float(top_y) + drape_h * 0.56
    y_bot = float(top_y) + drape_h

    hood = skia.Path()
    hood.moveTo(float(itx) - hw_top, y_top)
    hood.cubicTo(
        float(itx) - hw_mid * 0.96, float(top_y) + drape_h * 0.22,
        float(itx) - hw_mid, y_mid,
        float(itx) - hw_bot, y_bot - drape_h * 0.12,
    )
    hood.quadTo(float(itx), y_bot + drape_h * 0.18, float(itx) + hw_bot, y_bot - drape_h * 0.12)
    hood.cubicTo(
        float(itx) + hw_mid, y_mid,
        float(itx) + hw_mid * 0.96, float(top_y) + drape_h * 0.22,
        float(itx) + hw_top, y_top,
    )
    hood.close()

    # Soft drop shadow cast onto the upper back below the resting hood fold
    canvas.save()
    canvas.translate(0.0, float(max(1.2, float(th) * 0.010)))
    canvas.drawPath(
        hood,
        skia.Paint(
            Color=_parse_color((8, 12, 24, 34 if lum > 180.0 else 50)),
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(max(1.2, float(tw) * 0.014))),
            AntiAlias=True,
        ),
    )
    canvas.restore()

    hood_grad = skia.GradientShader.MakeLinear(
        points=[skia.Point(0.0, y_top), skia.Point(0.0, y_bot)],
        colors=[_parse_color(c_mid), _parse_color(c_hi)],
        positions=[0.0, 1.0],
    )
    canvas.drawPath(hood, skia.Paint(Shader=hood_grad, Style=skia.Paint.kFill_Style, AntiAlias=True))

    # Folded bottom cuff contour & center seam fold line
    fold_rim = skia.Path()
    fold_rim.moveTo(float(itx) - hw_top, y_top)
    fold_rim.cubicTo(
        float(itx) - hw_mid * 0.96, float(top_y) + drape_h * 0.22,
        float(itx) - hw_mid, y_mid,
        float(itx) - hw_bot, y_bot - drape_h * 0.12,
    )
    fold_rim.quadTo(float(itx), y_bot + drape_h * 0.18, float(itx) + hw_bot, y_bot - drape_h * 0.12)
    fold_rim.cubicTo(
        float(itx) + hw_mid, y_mid,
        float(itx) + hw_mid * 0.96, float(top_y) + drape_h * 0.22,
        float(itx) + hw_top, y_top,
    )
    sw = max(0.75, float(tw) * 0.0055)
    canvas.drawPath(fold_rim, skia.Paint(Color=_parse_color(c_seam), Style=skia.Paint.kStroke_Style, StrokeWidth=sw, StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True))
    canvas.drawPath(fold_rim, skia.Paint(Color=_parse_color(c_rim), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.45, float(tw) * 0.003), StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True))
    canvas.drawLine(
        float(itx), float(top_y) + drape_h * 0.06, float(itx), y_bot + drape_h * 0.04,
        skia.Paint(Color=_parse_color((*c_seam[:3], 95)), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.65, float(tw) * 0.0045), StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True),
    )


def _draw_hoodie_torso(surface: Surface, canvas: Optional[skia.Canvas], p: Dict[str, Any]) -> None:
    """Renders the fleece hoodie waistband, kangaroo pocket, crossover collar, and drawstrings."""
    itx, tw, th, bot_y, c_br, cfg = p["itx"], p["tw"], p["th"], p["bot_y"], p["c_br"], p["cfg"]
    is_3d = bool(p.get("is_3d_atlas"))
    is_back = bool(p.get("is_back"))
    _, _, sh_x_spec, _, hem_r_spec, _, _, hem_arc_spec = _get_shoulder_specs(float(tw), float(th), float(c_br), cfg)
    hip_half_w = max(float(tw) * 0.25, float(sh_x_spec * max(hem_r_spec, 0.90)))
    hem_ctrl_drop = float(hem_arc_spec) if hem_arc_spec > 0.5 else float(th) * 0.024
    seam_mid_drop = hem_ctrl_drop * 0.5
    band_top_y = bot_y - max(4, int(th * 0.095))
    seam_center_y = _hoodie_seam_y(itx, itx, hip_half_w, band_top_y, seam_mid_drop)

    if is_back:
        if canvas is not None:
            canvas.save()
            canvas.clipPath(p["torso_path"], doAntiAlias=True)
            _draw_hoodie_waistband(canvas, p, hip_half_w, hem_ctrl_drop, seam_mid_drop, band_top_y)
            _draw_hoodie_back_drape(canvas, itx, tw, th, p["top_y"], (p["r"], p["g"], p["b"]), is_3d_atlas=is_3d)
            canvas.restore()
        return

    p_bot_w = int(round(tw * 0.56))
    half_bot, half_top = int(round(p_bot_w * 0.5)), int(round(p_bot_w * 0.30))
    pock_h = int(round(th * 0.298))
    pock_top_y, hand_h = seam_center_y - pock_h, int(round(pock_h * 0.74))
    w_top_l, w_top_r = (itx - half_top, pock_top_y), (itx + half_top, pock_top_y)
    w_bot_l, w_bot_r = (itx - half_bot, pock_top_y + hand_h), (itx + half_bot, pock_top_y + hand_h)
    y_sl, y_sr = _hoodie_seam_y(itx - half_bot, itx, hip_half_w, band_top_y, seam_mid_drop), _hoodie_seam_y(itx + half_bot, itx, hip_half_w, band_top_y, seam_mid_drop)
    p_bot_l, p_bot_r = (itx - half_bot, y_sl), (itx + half_bot, y_sr)

    if is_3d:
        _draw_hoodie_waistband(canvas, p, hip_half_w, hem_ctrl_drop, seam_mid_drop, band_top_y)
    if canvas is not None:
        canvas.save()
        canvas.clipPath(p["torso_path"], doAntiAlias=True)
    if not is_3d:
        _draw_hoodie_waistband(canvas, p, hip_half_w, hem_ctrl_drop, seam_mid_drop, band_top_y)
    if canvas is not None:
        _draw_hoodie_pocket_and_stitch(
            canvas, p, (w_top_l, w_top_r, w_bot_l, w_bot_r, p_bot_l, p_bot_r),
            (pock_top_y, seam_center_y, 2.0 * seam_center_y - 0.5 * (y_sl + y_sr), half_bot, hand_h),
        )
    else:
        p_pts = [w_top_l, w_top_r, w_bot_r, p_bot_r, p_bot_l, w_bot_l]
        rgb = (p["r"], p["g"], p["b"])
        surface.draw_polygon([(pt[0], pt[1] + 2) for pt in p_pts], (15, 20, 30, 45))
        surface.draw_polygon(p_pts, shade_rgba(rgb, 1.02))
        surface.draw_polygon(p_pts, shade_rgba(rgb, 0.60), width=1)
    if is_3d and canvas is not None:
        canvas.restore()
    _draw_hoodie_neckline_and_cords(surface, canvas, p)
    if not is_3d and canvas is not None:
        canvas.restore()


def _draw_tshirt_torso(surface: Surface, canvas: Optional[skia.Canvas], p: Dict[str, Any]) -> None:
    """Renders a crew-neck t-shirt collar, casual pocket or child emblem."""
    itx, tw, th, top_y, r, g, b, cfg, cid, body = p["itx"], p["tw"], p["th"], p["top_y"], p["r"], p["g"], p["b"], p["cfg"], p["cid"], p["body"]
    rgb = (r, g, b)
    is_child, is_casual = (cid == "child" or body == BodyType.CHILD), (cid == "casual")
    c_dark = shade_rgba(rgb, 0.72)
    rib_thick = max(2.0, tw * (0.040 if is_child else 0.038))
    collar_in_ry = max(rib_thick * 1.25, p["neck_cur_w"] * (0.38 if is_child else 0.34), th * (0.044 if is_child else 0.046))
    rib_base = (235, 68, 48, 255) if is_child else shade_rgba(rgb, 0.84)

    _draw_rounded_neck_collar(surface, (p["cx"], p["cy"]), p["torso_w"], p["torso_h"], p["sc"], p["neck_cur_w"], rib_thick, collar_in_ry, (rib_base, c_dark), cfg, shadow_alpha=46, is_3d_atlas=bool(p.get("is_3d_atlas")), torso_clip=(None if p.get("is_3d_atlas") else p.get("torso_path")))
    if canvas is not None:
        canvas.save()
        canvas.clipPath(p["torso_path"], doAntiAlias=True)

    if is_casual:
        pw = float(tw) * 0.212
        ph = pw * 1.14
        px = float(itx) + float(tw) * 0.072
        py = float(top_y) + float(th) * 0.228
        fold_h = ph * 0.23
        tip_drop = ph * 0.15
        # Lineless studio tailored chest pocket: soft cotton gradient, subtle tonal seam & fine dashed topstitch
        c_pock_hi = shade_rgba(rgb, 1.06, 4)
        c_pock_lo = shade_rgba(rgb, 0.97, 0)
        c_hem = shade_rgba(rgb, 0.91)
        c_seam = shade_rgba(rgb, 0.72, alpha=108)
        c_stitch = shade_rgba(rgb, 0.64, alpha=116)
        sw_seam = max(0.65, float(tw) * 0.0052)

        pock_pts = [
            (px, py),
            (px + pw, py),
            (px + pw, py + ph - tip_drop),
            (px + pw * 0.5, py + ph),
            (px, py + ph - tip_drop),
        ]
        if canvas is not None:
            pp = skia.Path()
            pp.moveTo(float(pock_pts[0][0]), float(pock_pts[0][1]))
            for pt in pock_pts[1:]:
                pp.lineTo(float(pt[0]), float(pt[1]))
            pp.close()

            # Soft downward fabric cast shadow under pocket (creates 3D separation without heavy border!)
            canvas.save()
            canvas.translate(max(0.4, pw * 0.015), max(1.1, ph * 0.052))
            canvas.drawPath(
                pp,
                skia.Paint(
                    Color=_parse_color((8, 14, 20, 48)),
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.9, pw * 0.042)),
                    AntiAlias=True,
                ),
            )
            canvas.restore()

            pock_grad = skia.GradientShader.MakeLinear(
                points=[skia.Point(0.0, float(py)), skia.Point(0.0, float(py + ph))],
                colors=[_parse_color(c_pock_hi), _parse_color(c_pock_lo)],
                positions=[0.0, 1.0],
            )
            canvas.drawPath(pp, skia.Paint(Shader=pock_grad, Style=skia.Paint.kFill_Style, AntiAlias=True))

            # Clean straight folded top hem band + delicate lip highlight
            canvas.drawRect(
                skia.Rect.MakeXYWH(float(px), float(py), float(pw), float(fold_h)),
                skia.Paint(Color=_parse_color(c_hem), Style=skia.Paint.kFill_Style, AntiAlias=True),
            )
            canvas.drawLine(
                float(px + sw_seam), float(py + sw_seam * 1.1), float(px + pw - sw_seam), float(py + sw_seam * 1.1),
                skia.Paint(Color=_parse_color((255, 255, 255, 48)), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.5, sw_seam * 0.7), AntiAlias=True),
            )

            # Tonal folded-hem crease + soft perimeter seam (lineless — zero black box!)
            seam_paint = skia.Paint(
                Color=_parse_color(c_seam),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=sw_seam,
                StrokeJoin=skia.Paint.kRound_Join,
                StrokeCap=skia.Paint.kRound_Cap,
                AntiAlias=True,
            )
            canvas.drawLine(float(px), float(py + fold_h), float(px + pw), float(py + fold_h), seam_paint)
            canvas.drawPath(pp, seam_paint)

            # Fine inset tonal cotton topstitching around pocket perimeter
            ins = max(1.0, pw * 0.048)
            pp_st = skia.Path()
            pp_st.moveTo(float(px + ins), float(py + fold_h + ins * 0.4))
            pp_st.lineTo(float(px + ins), float(py + ph - tip_drop - ins * 0.5))
            pp_st.lineTo(float(px + pw * 0.5), float(py + ph - ins * 0.9))
            pp_st.lineTo(float(px + pw - ins), float(py + ph - tip_drop - ins * 0.5))
            pp_st.lineTo(float(px + pw - ins), float(py + fold_h + ins * 0.4))
            stitch_paint = skia.Paint(
                Color=_parse_color(c_stitch),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(0.55, sw_seam * 0.78),
                PathEffect=skia.DashPathEffect.Make([max(1.8, pw * 0.055), max(1.4, pw * 0.040)], 0.0),
                AntiAlias=True,
            )
            canvas.drawPath(pp_st, stitch_paint)
            canvas.drawLine(
                float(px + ins * 0.5), float(py + fold_h - ins * 0.45),
                float(px + pw - ins * 0.5), float(py + fold_h - ins * 0.45),
                stitch_paint,
            )
        else:
            surface.draw_polygon(pock_pts, c_pock_hi)
            surface.draw_rect((px, py, pw, fold_h), c_hem)
            surface.draw_line((px, py + fold_h), (px + pw, py + fold_h), c_seam, width=1)
            surface.draw_polygon(pock_pts, c_seam, width=1)
    elif is_child:
        star_cx, star_cy, star_r = itx, top_y + int(th * 0.36), max(2, int(round(tw * 0.20)))
        star_pts = [(star_cx + math.cos(-math.pi / 2.0 + k * math.pi / 5.0) * (star_r if k % 2 == 0 else star_r * 0.382), star_cy + math.sin(-math.pi / 2.0 + k * math.pi / 5.0) * (star_r if k % 2 == 0 else star_r * 0.382)) for k in range(10)]
        surface.draw_polygon([(pt[0] + max(1.0, star_r * 0.04), pt[1] + max(1.0, star_r * 0.06)) for pt in star_pts], (20, 15, 10, 80))
        for k in range(10):
            surface.draw_polygon([(star_cx, star_cy), star_pts[k], star_pts[(k + 1) % 10]], (255, 218, 48, 255) if k % 2 == 0 else (235, 168, 16, 255))
        surface.draw_polygon(star_pts, (195, 135, 12, 255), width=1)
        surface.draw_circle((star_cx, star_cy), max(1, int(star_r * 0.12)), (255, 245, 180, 255))

    # Clean double-needle tonal bottom-hem topstitch across all T-shirts (tailored finish without outlines)
    if canvas is not None:
        bot_y = p["bot_y"]
        c_hem_st = shade_rgba(rgb, 0.68, alpha=76)
        c_hem_hi = (255, 255, 255, 26)
        hem_sw = max(0.55, float(tw) * 0.0042)
        hem_span = float(tw) * 0.92
        hem_dip = float(th) * 0.012
        for dy_h in (float(th) * 0.044, float(th) * 0.032):
            yh = float(bot_y) - dy_h
            hp_st = skia.Path()
            hp_st.moveTo(float(itx - hem_span), yh)
            hp_st.quadTo(float(itx), yh + hem_dip, float(itx + hem_span), yh)
            canvas.drawPath(
                hp_st,
                skia.Paint(
                    Color=_parse_color(c_hem_st),
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=hem_sw,
                    PathEffect=skia.DashPathEffect.Make([max(2.0, tw * 0.018), max(1.5, tw * 0.012)], 0.0),
                    AntiAlias=True,
                ),
            )
        yh_hi = float(bot_y) - float(th) * 0.025
        hp_hi = skia.Path()
        hp_hi.moveTo(float(itx - hem_span), yh_hi)
        hp_hi.quadTo(float(itx), yh_hi + hem_dip, float(itx + hem_span), yh_hi)
        canvas.drawPath(
            hp_hi,
            skia.Paint(Color=_parse_color(c_hem_hi), Style=skia.Paint.kStroke_Style, StrokeWidth=hem_sw * 0.9, AntiAlias=True),
        )
        canvas.restore()


def _draw_tank_armhole_trim(
    surface: Surface, canvas: Optional[skia.Canvas], p: Dict[str, Any], trim_w: float,
    rib_col: Optional[Tuple[int, ...]] = None, rib_edge: Optional[Tuple[int, ...]] = None,
) -> None:
    """Draws curved ribbed armhole binding trim wrapping around to tuck cleanly behind both arms."""
    itx, tw, th, top_y, r, g, b, cfg = p["itx"], p["tw"], p["th"], p["top_y"], p["r"], p["g"], p["b"], p["cfg"]
    fill_c = rib_col if rib_col is not None else shade_rgba((r, g, b), 1.14)
    edge_c = rib_edge
    arm_trim_w, scoop_w = max(2.0, tw * 0.032), int(round(p["neck_cur_w"] + trim_w * 2))
    for side in (-1, 1):
        if p["cid"] == "punk" or p["body"] == BodyType.SLIM:
            sh_frac = 0.175
        elif p["cid"] == "athlete" or p["body"] == BodyType.STOCKY:
            sh_frac = 0.105
        else:
            sh_frac = 0.070
        sh_off = max(6, int(tw * sh_frac))
        x0 = itx + side * (scoop_w / 2.0 + sh_off)
        p0 = (x0, top_y + get_shoulder_slope_y(float(abs(x0 - itx)), float(tw), float(th), cfg))
        p1 = (itx + side * max(abs(x0 - itx) * 1.04, tw * 0.28), top_y + th * 0.25)
        p2 = (itx + side * tw * 0.54, top_y + th * 0.30)
        if canvas is not None:
            pa = skia.Path()
            pa.moveTo(float(p0[0]), float(p0[1]))
            pa.quadTo(float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1]))
            canvas.drawPath(pa, skia.Paint(Color=_parse_color(fill_c), Style=skia.Paint.kStroke_Style, StrokeWidth=float(arm_trim_w), StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True))
            if edge_c is not None:
                canvas.drawPath(pa, skia.Paint(Color=_parse_color(edge_c), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.8, float(arm_trim_w * 0.25)), StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True))
        else:
            arm_pts = [(((1 - s / 16.0) ** 2) * p0[0] + 2 * (1 - s / 16.0) * (s / 16.0) * p1[0] + ((s / 16.0) ** 2) * p2[0], ((1 - s / 16.0) ** 2) * p0[1] + 2 * (1 - s / 16.0) * (s / 16.0) * p1[1] + ((s / 16.0) ** 2) * p2[1]) for s in range(17)]
            for i in range(len(arm_pts) - 1):
                surface.draw_line(arm_pts[i], arm_pts[i + 1], fill_c, width=int(arm_trim_w))


def _draw_tank_v_chevrons(
    surface: Surface,
    canvas: Optional[skia.Canvas],
    p: Dict[str, Any],
    bands: Tuple[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]], ...],
) -> None:
    """Draws straight-inked athletic chest V-chevrons uniformly across tank-top presets."""
    itx, tw, th, top_y = p["itx"], p["tw"], p["th"], p["top_y"]
    ch_w = float(tw) * 0.38
    ch_h = float(th) * 0.072
    ch_thick = max(1.8, float(tw) * 0.032)
    ch_gap = max(1.2, float(th) * 0.014)
    y_start = float(top_y) + float(th) * 0.245
    sw_ink = max(0.65, float(tw) * 0.0068)
    sh_dy = max(0.8, float(th) * 0.009)
    for idx, (fill_hi, fill_lo, ink_c) in enumerate(bands):
        y0 = y_start + idx * (ch_thick + ch_gap)
        poly = [
            (float(itx) - ch_w * 0.5, y0),
            (float(itx), y0 + ch_h),
            (float(itx) + ch_w * 0.5, y0),
            (float(itx) + ch_w * 0.5, y0 + ch_thick),
            (float(itx), y0 + ch_h + ch_thick),
            (float(itx) - ch_w * 0.5, y0 + ch_thick),
        ]
        if canvas is not None:
            vp = skia.Path()
            vp.moveTo(poly[0][0], poly[0][1])
            for pt in poly[1:]:
                vp.lineTo(pt[0], pt[1])
            vp.close()

            canvas.save()
            canvas.translate(0.0, sh_dy)
            canvas.drawPath(
                vp,
                skia.Paint(
                    Color=_parse_color((14, 16, 24, 72)),
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.7, tw * 0.008)),
                    AntiAlias=True,
                ),
            )
            canvas.restore()

            v_grad = skia.GradientShader.MakeLinear(
                points=[skia.Point(float(itx) - ch_w * 0.5, y0), skia.Point(float(itx) + ch_w * 0.5, y0)],
                colors=[_parse_color(fill_lo), _parse_color(fill_hi), _parse_color(fill_lo)],
                positions=[0.0, 0.5, 1.0],
            )
            canvas.drawPath(vp, skia.Paint(Shader=v_grad, Style=skia.Paint.kFill_Style, AntiAlias=True))
            canvas.drawPath(
                vp,
                skia.Paint(
                    Color=_parse_color(ink_c),
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=sw_ink,
                    StrokeJoin=skia.Paint.kMiter_Join,
                    AntiAlias=True,
                ),
            )
        else:
            surface.draw_polygon([(pt[0], pt[1] + sh_dy) for pt in poly], (15, 20, 30, 80))
            surface.draw_polygon(poly, fill_hi)
            surface.draw_polygon(poly, ink_c, width=1)


def _draw_tank_top_torso(surface: Surface, canvas: Optional[skia.Canvas], p: Dict[str, Any]) -> None:
    """Renders coordinated athletic-cut tank top trim and twin chest V-chevrons."""
    itx, tw, th, top_y, r, g, b, cfg, cid, body = p["itx"], p["tw"], p["th"], p["top_y"], p["r"], p["g"], p["b"], p["cfg"], p["cid"], p["body"]
    is_athlete, is_punk = (cid == "athlete" or body == BodyType.STOCKY), (cid == "punk")
    trim_w = max(2.0, tw * 0.036)
    scoop_ry = max(trim_w * 1.25, p["neck_cur_w"] * 0.34, th * 0.044)
    trim_fill, trim_edge = tank_trim_palette(cid, body, (r, g, b))
    _draw_rounded_neck_collar(surface, (p["cx"], p["cy"]), p["torso_w"], p["torso_h"], p["sc"], p["neck_cur_w"], trim_w, scoop_ry, (trim_fill, trim_edge), cfg, shadow_alpha=46, is_3d_atlas=bool(p.get("is_3d_atlas")), torso_clip=(None if p.get("is_3d_atlas") else p.get("torso_path")))

    if canvas:
        canvas.save()
        canvas.clipPath(p["torso_path"], doAntiAlias=True)

    if is_athlete:
        _draw_tank_v_chevrons(
            surface, canvas, p,
            (
                ((255, 255, 255, 255), (236, 240, 246, 255), (170, 178, 192, 235)),
                ((255, 224, 72, 255), (242, 188, 28, 255), (178, 132, 14, 235)),
            ),
        )
        if not p.get("is_3d_atlas"):
            _draw_tank_armhole_trim(surface, canvas, p, trim_w, trim_fill, trim_edge)
    elif is_punk:
        lt_cx, lt_cy, lt_w, lt_h = itx, top_y + int(th * 0.36), int(tw * 0.25), int(th * 0.28)
        l_pts = [
            (lt_cx + int(lt_w * 0.22), lt_cy - lt_h * 0.5), (lt_cx - int(lt_w * 0.46), lt_cy - int(lt_h * 0.02)),
            (lt_cx - int(lt_w * 0.06), lt_cy - int(lt_h * 0.02)), (lt_cx - int(lt_w * 0.22), lt_cy + lt_h * 0.5),
            (lt_cx + int(lt_w * 0.46), lt_cy + int(lt_h * 0.02)), (lt_cx + int(lt_w * 0.06), lt_cy + int(lt_h * 0.02)),
        ]
        surface.draw_polygon([(pt[0] + max(1.0, 2.2 * tw / 370.0), pt[1] + max(1.0, 2.8 * th / 520.0)) for pt in l_pts], (10, 10, 15, 180))
        surface.draw_polygon(l_pts, (255, 30, 140, 255))
        surface.draw_polygon(l_pts, (200, 20, 110, 255), width=1)
        for s_in, col in ((0.78, (255, 115, 195, 255)), (0.52, (255, 235, 250, 255)), (0.28, (255, 255, 255, 255))):
            surface.draw_polygon([(lt_cx + int((pt[0] - lt_cx) * s_in), lt_cy + int((pt[1] - lt_cy) * s_in)) for pt in l_pts], col)
        if not p.get("is_3d_atlas"):
            _draw_tank_armhole_trim(surface, canvas, p, trim_w, trim_fill, trim_edge)
    else:
        if not p.get("is_3d_atlas"):
            _draw_tank_armhole_trim(surface, canvas, p, trim_w, trim_fill, trim_edge)
    if canvas:
        canvas.restore()


def _draw_standalone_neckwear(surface: Surface, p: Dict[str, Any]) -> None:
    """Draws standalone necktie or bowtie accessories when worn over non-suit shirts."""
    itx, tw, th, top_y, cfg = p["itx"], p["tw"], p["th"], p["top_y"], p["cfg"]
    tr, tg, tb = p["tie_col"][:3]
    if p["is_necktie"] and p["style"] not in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT):
        t_base, t_dark = (tr, tg, tb, 255), shade_rgba((tr, tg, tb), 1.0, -45)
        kt_w, kb_w, k_h, ky = max(2, int(round(tw * 0.13))), max(2, int(round(tw * 0.09))), max(2, int(round(th * 0.10))), top_y + int(th * 0.02)
        k_pts = [(itx - kt_w * 0.5, ky), (itx + kt_w * 0.5, ky), (itx + kb_w * 0.5, ky + k_h), (itx - kb_w * 0.5, ky + k_h)]
        surface.draw_polygon([(pt[0], pt[1] + max(1, int(th * 0.007))) for pt in k_pts], t_dark)
        surface.draw_polygon(k_pts, t_base)
        surface.draw_polygon(k_pts, t_dark, width=1)
        tm_w, t_len, tip_h, blade_y = max(3, int(round(tw * 0.14))), int(th * 0.54), max(2, int(round(th * 0.08))), ky + k_h
        b_pts = [(itx - kb_w * 0.5, blade_y), (itx + kb_w * 0.5, blade_y), (itx + tm_w * 0.5, top_y + t_len - tip_h), (itx, top_y + t_len), (itx - tm_w * 0.5, top_y + t_len - tip_h)]
        surface.draw_polygon([(pt[0] + max(1, int(round(tw * 0.010))), pt[1] + max(1, int(round(th * 0.013)))) for pt in b_pts], (180, 185, 195, 255))
        surface.draw_polygon(b_pts, t_base)
    elif p["is_bowtie"] and not p.get("is_3d_atlas"):
        _draw_bowtie(surface, float(itx), float(top_y + th * 0.5), float(p["torso_w"]), float(p["torso_h"]), float(p["sc"]), cfg)


__all__ = [
    "_draw_hoodie_back_drape",
    "_draw_hoodie_torso",
    "_draw_standalone_neckwear",
    "_draw_tank_top_torso",
    "_draw_tshirt_torso",
]
