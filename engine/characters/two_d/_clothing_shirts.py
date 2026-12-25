"""
Tailored suit jacket and button-down dress shirt renderers for rigged 2D characters.
"""

import math
from typing import Any, Dict, Optional, Tuple
import skia

from engine.core.surface import Surface, _parse_color
from ._clothing_neckwear import _draw_shirt_button, resolve_dress_collar_metrics
from .._opts import rgb_luminance, shade_rgba
from ._prim_torso import get_shoulder_slope_y
from ..types import BodyType


def _draw_suit_necktie(
    surface: Surface, canvas: Optional[skia.Canvas], p: Dict[str, Any], gorge_w: float, v_top_y: int, button_y: int,
    *, draw_blade: bool = True, draw_knot: bool = True, clip_v: bool = True,
) -> None:
    """Draws a tailored silk necktie with contoured Half-Windsor knot, dimple crease, and woven sheen."""
    itx, tw, th, top_y = p["itx"], p["tw"], p["th"], p["top_y"]
    is_3d = bool(p.get("is_3d_atlas"))
    top_pad = max(2, int(round(th * 0.025))) if is_3d else 0
    tr, tg, tb = p["tie_col"][:3]
    t_rgb = (tr, tg, tb)
    t_base = (tr, tg, tb, 255)
    t_deep = shade_rgba(t_rgb, 0.68)
    t_dark = shade_rgba(t_rgb, 0.78, -22)
    t_hi = shade_rgba(t_rgb, 1.14, 14)

    m_tie = resolve_dress_collar_metrics(
        float(tw), float(th), float(p["neck_cur_w"]), p.get("cfg"),
        in_suit=clip_v, has_tie=True, has_bowtie=False, is_3d=is_3d,
    )
    knot_top_w = max(5.0, tw * 0.118)
    knot_bot_w = max(3.5, tw * 0.064)
    # Tuck the fuller Half-Windsor knot right at the top collar level cleanly beneath the collar V
    knot_top_y = float(top_y) + m_tie["meet_y_off"] + float(th) * 0.004
    blade_y = knot_top_y + float(th) * 0.068

    if draw_blade:
        if canvas is not None and clip_v:
            canvas.save()
            pv = skia.Path()
            pv.moveTo(float(itx - gorge_w), float(v_top_y - top_pad))
            pv.lineTo(float(itx + gorge_w), float(v_top_y - top_pad))
            pv.lineTo(float(itx), float(button_y))
            pv.close()
            canvas.clipPath(pv, doAntiAlias=True)

        tie_mid_w = float(tw * 0.110)
        b_bot_y = float(button_y + th * 0.10) if clip_v else float(button_y)
        tip_h = max(4.0, float(th) * 0.068) if not clip_v else 0.0
        b_pts = [
            (itx - knot_bot_w * 0.5, blade_y),
            (itx + knot_bot_w * 0.5, blade_y),
            (itx + tie_mid_w * 0.5, b_bot_y - tip_h),
            (itx - tie_mid_w * 0.5, b_bot_y - tip_h),
        ]
        if canvas is not None:
            pb = skia.Path()
            pb.moveTo(float(b_pts[0][0]), float(b_pts[0][1]))
            pb.lineTo(float(b_pts[1][0]), float(b_pts[1][1]))
            pb.quadTo(float(itx + tie_mid_w * 0.44), float(0.5 * (blade_y + b_bot_y - tip_h)), float(b_pts[2][0]), float(b_pts[2][1]))
            if not clip_v:
                pb.lineTo(float(itx), float(b_bot_y))
            pb.lineTo(float(b_pts[3][0]), float(b_pts[3][1]))
            pb.quadTo(float(itx - tie_mid_w * 0.44), float(0.5 * (blade_y + b_bot_y - tip_h)), float(b_pts[0][0]), float(b_pts[0][1]))
            pb.close()

            # Soft cast drop shadow onto shirt front
            canvas.save()
            canvas.translate(max(0.9, tw * 0.005), max(0.9, th * 0.006))
            canvas.drawPath(pb, skia.Paint(Color=_parse_color((10, 14, 24, 52)), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.8, tw * 0.009)), AntiAlias=True))
            canvas.restore()

            # Cylindrical multi-stop silk blade shading
            blade_sh = skia.GradientShader.MakeLinear(
                points=[skia.Point(float(itx - tie_mid_w * 0.5), 0.0), skia.Point(float(itx + tie_mid_w * 0.5), 0.0)],
                colors=[_parse_color(t_dark), _parse_color(t_base), _parse_color(t_hi), _parse_color(t_base), _parse_color(t_deep)],
                positions=[0.0, 0.22, 0.44, 0.70, 1.0],
            )
            canvas.drawPath(pb, skia.Paint(Shader=blade_sh, Style=skia.Paint.kFill_Style, AntiAlias=True))

            # Authentic soft-folded silk dimple pinch directly below the tie knot
            dim_h = max(3.5, th * 0.056)
            dim_w = max(1.0, knot_bot_w * 0.22)
            dp = skia.Path()
            dp.moveTo(float(itx - dim_w), blade_y)
            dp.lineTo(float(itx + dim_w), blade_y)
            dp.quadTo(float(itx + dim_w * 0.25), float(blade_y + dim_h * 0.55), float(itx), float(blade_y + dim_h))
            dp.quadTo(float(itx - dim_w * 0.25), float(blade_y + dim_h * 0.55), float(itx - dim_w), blade_y)
            dp.close()
            dimple_grad = skia.GradientShader.MakeLinear(
                points=[skia.Point(0.0, blade_y), skia.Point(0.0, blade_y + dim_h)],
                colors=[_parse_color((8, 10, 18, 72)), _parse_color((8, 10, 18, 0))],
                positions=[0.0, 1.0],
            )
            canvas.drawPath(
                dp,
                skia.Paint(
                    Shader=dimple_grad,
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.5, tw * 0.0028)),
                    AntiAlias=True,
                ),
            )

            # Under-knot overhang shadow + subtle tailored silk hem border
            under_knot = skia.GradientShader.MakeLinear(
                points=[skia.Point(0.0, blade_y), skia.Point(0.0, blade_y + max(2.5, th * 0.032))],
                colors=[_parse_color((8, 10, 18, 72)), _parse_color((8, 10, 18, 0))],
                positions=[0.0, 1.0],
            )
            canvas.drawPath(pb, skia.Paint(Shader=under_knot, AntiAlias=True))
            canvas.drawPath(pb, skia.Paint(Color=_parse_color(t_deep), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.55, tw * 0.0045), AntiAlias=True))
            if clip_v:
                canvas.restore()
        else:
            poly = b_pts if clip_v else b_pts[:3] + [(itx, b_bot_y), b_pts[3]]
            surface.draw_polygon(poly, t_base)
            surface.draw_line((itx, blade_y + 2), (itx, button_y), shade_rgba(t_rgb, 1.0, 30, alpha=140), width=max(1, int(tw * 0.007)))

    if not draw_knot:
        return

    if canvas is not None:
        canvas.save()
        canvas.clipRect(skia.Rect.MakeLTRB(float(itx - gorge_w), float(top_y - top_pad), float(itx + gorge_w), float(top_y + th * 2)), doAntiAlias=False)

    k_pts = [(itx - knot_top_w * 0.5, knot_top_y), (itx + knot_top_w * 0.5, knot_top_y), (itx + knot_bot_w * 0.5, blade_y), (itx - knot_bot_w * 0.5, blade_y)]
    if canvas is not None:
        pk = skia.Path()
        pk.moveTo(float(k_pts[0][0]), float(k_pts[0][1]))
        pk.quadTo(float(itx), float(knot_top_y - max(0.6, th * 0.003)), float(k_pts[1][0]), float(k_pts[1][1]))
        pk.cubicTo(
            float(itx + knot_top_w * 0.52), float(knot_top_y + (blade_y - knot_top_y) * 0.30),
            float(itx + knot_bot_w * 0.62), float(knot_top_y + (blade_y - knot_top_y) * 0.72),
            float(k_pts[2][0]), float(k_pts[2][1]),
        )
        pk.quadTo(float(itx), float(blade_y + max(1.0, th * 0.009)), float(k_pts[3][0]), float(k_pts[3][1]))
        pk.cubicTo(
            float(itx - knot_bot_w * 0.62), float(knot_top_y + (blade_y - knot_top_y) * 0.72),
            float(itx - knot_top_w * 0.52), float(knot_top_y + (blade_y - knot_top_y) * 0.30),
            float(k_pts[0][0]), float(k_pts[0][1]),
        )
        pk.close()

        canvas.save()
        canvas.translate(0.0, max(1.0, th * 0.008))
        canvas.drawPath(pk, skia.Paint(Color=_parse_color((8, 12, 22, 62)), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.8, tw * 0.008)), AntiAlias=True))
        canvas.restore()

        knot_h_grad = skia.GradientShader.MakeLinear(
            points=[skia.Point(float(itx - knot_top_w * 0.5), 0.0), skia.Point(float(itx + knot_top_w * 0.5), 0.0)],
            colors=[_parse_color(t_dark), _parse_color(t_base), _parse_color(t_hi), _parse_color(t_base), _parse_color(t_deep)],
            positions=[0.0, 0.22, 0.45, 0.72, 1.0],
        )
        canvas.drawPath(pk, skia.Paint(Shader=knot_h_grad, Style=skia.Paint.kFill_Style, AntiAlias=True))

        knot_v_grad = skia.GradientShader.MakeLinear(
            points=[skia.Point(0.0, knot_top_y), skia.Point(0.0, blade_y)],
            colors=[_parse_color((8, 10, 18, 48)), _parse_color((0, 0, 0, 0)), _parse_color((8, 10, 18, 56))],
            positions=[0.0, 0.42, 1.0],
        )
        canvas.drawPath(pk, skia.Paint(Shader=knot_v_grad, Style=skia.Paint.kFill_Style, AntiAlias=True))
        canvas.drawPath(pk, skia.Paint(Color=_parse_color(t_deep), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.60, tw * 0.0052), StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True))
    else:
        surface.draw_polygon(k_pts, t_base)
        surface.draw_polygon(k_pts, t_dark, width=1)
    if canvas is not None:
        canvas.restore()


def _draw_neck_separation_underpaint(
    canvas: Optional[skia.Canvas], p: Dict[str, Any], m: Dict[str, float],
) -> None:
    """Fills the top U/V collar separation with neck skin so 3D edges never halo white."""
    if canvas is None:
        return
    itx, th, top_y, cfg = p["itx"], p["th"], p["top_y"], p["cfg"]
    is_3d = bool(p.get("is_3d_atlas"))
    if is_3d and cfg is not None and bool(getattr(cfg, "layered_garments", False)):
        # Layered 3D garments have an open anatomical collar V around the real 3D sculpted neck —
        # never paint flat skin color onto the collar rim!
        return
    top_pad = max(2, int(round(th * 0.025))) if is_3d else 0
    neck_def = cfg.get_neck_color() if (cfg and hasattr(cfg, "get_neck_color")) else (205, 167, 129)
    skin_base = cfg.get_skin() if (cfg and hasattr(cfg, "get_skin")) else neck_def
    neck_rgb = tuple(int(round(neck_def[k] * 0.65 + skin_base[k] * 0.35)) for k in range(3))

    in_w = m["neck_in_w"]
    meet_x = m["meet_x_off"]
    y_neck = float(top_y) + m["neck_y_off"]
    y_meet = float(top_y) + m["meet_y_off"]

    sep_p = skia.Path()
    sep_p.moveTo(float(itx - in_w), float(top_y - top_pad))
    sep_p.lineTo(float(itx + in_w), float(top_y - top_pad))
    sep_p.lineTo(float(itx + in_w), y_neck)
    sep_p.lineTo(float(itx + meet_x), y_meet)
    sep_p.lineTo(float(itx - meet_x), y_meet)
    sep_p.lineTo(float(itx - in_w), y_neck)
    sep_p.close()
    canvas.drawPath(sep_p, skia.Paint(Color=_parse_color((*neck_rgb, 255)), Style=skia.Paint.kFill_Style, AntiAlias=True))


def _draw_shirt_collar_wings(
    surface: Surface, canvas: Optional[skia.Canvas], p: Dict[str, Any],
    shirt_rgb: Tuple[int, int, int], has_tie: bool = False, has_bowtie: bool = False, in_suit: bool = False,
) -> None:
    """Draws separate left & right folded dress-shirt collar wings framing the neck V and tie knot."""
    itx, tw, th, top_y, cfg = p["itx"], p["tw"], p["th"], p["top_y"], p["cfg"]
    is_3d = bool(p.get("is_3d_atlas"))
    lum = rgb_luminance(shirt_rgb)

    m = resolve_dress_collar_metrics(
        float(tw), float(th), float(p["neck_cur_w"]), cfg,
        in_suit=in_suit, has_tie=has_tie, has_bowtie=has_bowtie, is_3d=is_3d,
    )
    neck_w, neck_in_w, tip_w, col_h = m["neck_w"], m["neck_in_w"], m["tip_w"], m["col_h"]
    c_wing_hi = shade_rgba(shirt_rgb, 1.04, 6)
    c_wing_mid = shade_rgba(shirt_rgb, 1.01, 2) if lum > 140 else shade_rgba(shirt_rgb, 1.02, 4)
    c_wing_lo = shade_rgba(shirt_rgb, 0.945 if lum > 140 else 0.90)
    c_line = (30, 35, 45, 136 if lum > 140 else 195)
    sh_alpha = 86 if has_tie else 56
    sw_edge = max(0.55, float(tw) * 0.0046)

    is_layered_w = bool(is_3d and in_suit and cfg is not None and getattr(cfg, "layered_garments", False))
    y_neck = (float(top_y) - float(th) * 0.022) if is_layered_w else (float(top_y) + m["neck_y_off"])
    y_out_neck = y_neck + float(th) * (0.003 if in_suit else 0.0025)
    y_meet = float(top_y) + m["meet_y_off"]

    for side in (-1, 1):
        p_in_neck = (float(itx + side * neck_in_w), y_neck)
        p_out_neck = (float(itx + side * neck_w), y_out_neck)
        p_meet = (float(itx + side * m["meet_x_off"]), y_meet)
        p_tip = (float(itx + side * tip_w), float(top_y + col_h))
        ctrl_out = (
            float(itx + side * (neck_w * 0.54 + tip_w * 0.46)),
            float(y_out_neck + (p_tip[1] - y_out_neck) * 0.48),
        )
        if canvas is not None:
            path = skia.Path()
            path.moveTo(*p_in_neck)
            path.lineTo(*p_out_neck)
            path.quadTo(float(ctrl_out[0]), float(ctrl_out[1]), float(p_tip[0]), float(p_tip[1]))
            path.lineTo(float(p_meet[0]), float(p_meet[1]))
            path.lineTo(float(p_in_neck[0]), float(p_in_neck[1]))
            path.close()

            # Clip drop shadow strictly outside the neck U/V separation so neck skin stays spotless
            sh_clip = skia.Path()
            sh_clip.moveTo(float(p_in_neck[0]), float(p_in_neck[1]))
            sh_clip.lineTo(float(itx + side * max(neck_w, tip_w) * 1.4), float(y_out_neck))
            sh_clip.lineTo(float(itx + side * max(neck_w, tip_w) * 1.4), float(top_y + th * 0.35))
            sh_clip.lineTo(float(itx - side * tw * 0.15), float(top_y + th * 0.35))
            sh_clip.lineTo(float(itx - side * tw * 0.15), float(p_meet[1]))
            sh_clip.lineTo(float(p_meet[0]), float(p_meet[1]))
            sh_clip.lineTo(float(p_in_neck[0]), float(p_in_neck[1]))
            sh_clip.close()

            canvas.save()
            canvas.clipPath(sh_clip, doAntiAlias=True)
            canvas.translate(float(-side * max(0.5, tw * 0.0035)), float(max(1.2, th * 0.014)))
            canvas.drawPath(
                path,
                skia.Paint(
                    Color=_parse_color((10, 16, 30, sh_alpha)),
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(max(1.0, tw * 0.011))),
                    AntiAlias=True,
                ),
            )
            canvas.restore()

            wing_grad = skia.GradientShader.MakeLinear(
                points=[skia.Point(float(p_in_neck[0]), float(y_neck)), skia.Point(float(p_tip[0]), float(p_tip[1]))],
                colors=[_parse_color(c_wing_hi), _parse_color(c_wing_mid), _parse_color(c_wing_lo)],
                positions=[0.0, 0.55, 1.0],
            )
            canvas.drawPath(path, skia.Paint(Shader=wing_grad, Style=skia.Paint.kFill_Style, AntiAlias=True))

            # Crisp collar-wing border: straight top line from neck to tie knot + crisp outer/tip/collar rim
            p_edge = skia.Path()
            p_edge.moveTo(*p_out_neck)
            p_edge.quadTo(float(ctrl_out[0]), float(ctrl_out[1]), float(p_tip[0]), float(p_tip[1]))
            p_edge.lineTo(float(p_meet[0]), float(p_meet[1]))
            p_edge.lineTo(float(p_in_neck[0]), float(p_in_neck[1]))
            if not in_suit:
                p_edge.lineTo(*p_out_neck)
            canvas.drawPath(
                p_edge,
                skia.Paint(
                    Color=_parse_color(c_line),
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=sw_edge,
                    StrokeCap=skia.Paint.kRound_Cap,
                    StrokeJoin=skia.Paint.kRound_Join,
                    AntiAlias=True,
                ),
            )
        else:
            leaf = [p_in_neck, p_out_neck, ctrl_out, p_tip, p_meet]
            surface.draw_polygon([(pt[0], pt[1] + 1.5) for pt in leaf], (16, 22, 34, sh_alpha))
            surface.draw_polygon(leaf, c_wing_hi)
            surface.draw_line(p_out_neck, ctrl_out, c_line, width=1)
            surface.draw_line(ctrl_out, p_tip, c_line, width=1)
            surface.draw_line(p_tip, p_meet, c_line, width=1)
            surface.draw_line(p_meet, p_in_neck, c_line, width=1)


def _draw_suit_collar_and_lapels(
    surface: Surface, canvas: Optional[skia.Canvas], p: Dict[str, Any], gorge_w: float, v_h: int, v_top_y: int, button_y: int,
    lapel_base: Tuple[int, ...], lapel_dark: Tuple[int, ...],
    *, draw_shirt_collar: bool = False,
) -> None:
    """Draws tailored notched suit collars and curved lapels (plus optional shirt collar wings)."""
    itx, tw, th, top_y, r, g, b = p["itx"], p["tw"], p["th"], p["top_y"], p["r"], p["g"], p["b"]
    cfg = p.get("cfg")
    open_suit_front = (
        (cfg.is_open_blazer() if hasattr(cfg, "is_open_blazer") else bool(getattr(cfg, "open_suit_front", False)))
        if cfg is not None else False
    )
    is_3d = bool(p.get("is_3d_atlas"))
    is_layered = bool(cfg is not None and getattr(cfg, "layered_garments", False))
    has_inner_shirt = not (open_suit_front and not has_tie and not has_bow)
    # On layered 3D suits, extend BOTH suit upper collar (`|x| >= gorge_w`) AND white shirt gorge (`|x| <= gorge_w`)
    # smoothly up over the level 3D collar rim (`0.503*th`) so suit collar & shirt collar sit at the EXACT SAME LEVEL!
    top_pad = max(2, int(round(th * (0.048 if is_layered else 0.026)))) if is_3d else 0
    has_tie = bool(p["is_necktie"])
    has_bow = bool(p["is_bowtie"])

    if draw_shirt_collar and not (open_suit_front and not has_tie and not has_bow):
        _draw_shirt_collar_wings(surface, canvas, p, (250, 251, 254), has_tie=has_tie, has_bowtie=has_bow, in_suit=True)

    m_col = resolve_dress_collar_metrics(
        float(tw), float(th), float(p["neck_cur_w"]), cfg,
        in_suit=True, has_tie=has_tie, has_bowtie=has_bow, is_3d=is_3d,
    )
    neck_in_w = m_col["neck_in_w"]
    y_neck = float(top_y) + m_col["neck_y_off"]

    rgb = (r, g, b)
    lum = rgb_luminance(rgb)
    # Cohesive rolled satin sheen distributed evenly across BOTH upper collar and lower lapel (no upper-only hot spot)
    lap_hi = shade_rgba(rgb, 1.07, 6) if lum < 75 else shade_rgba(rgb, 1.03, 5)
    lap_mid = shade_rgba(rgb, 0.99, 2) if lum < 75 else shade_rgba(rgb, 0.96, 1)
    lap_lo = shade_rgba(rgb, 0.87) if lum < 75 else shade_rgba(rgb, 0.84)
    lap_edge = shade_rgba(rgb, 0.62, alpha=145)
    lap_hl_stroke = shade_rgba(rgb, 1.18, 10, alpha=58) if lum < 75 else shade_rgba(rgb, 1.14, 8, alpha=55)

    lapel_w = float(tw) * 0.106
    gorge_y = float(top_y) + float(th) * 0.080
    t_g = (gorge_y - float(top_y)) / max(1.0, float(button_y - top_y))
    x_gorge_off = float(gorge_w) * (1.0 - t_g * 0.72)
    step_y = float(top_y) + float(th) * 0.085
    sw_lap = max(0.55, float(tw) * 0.0048)

    for side in (-1, 1):
        gx_neck = float(itx + side * neck_in_w)
        gx = float(itx + side * gorge_w)
        gx_in = float(itx) + side * x_gorge_off
        col_out_x = gx + side * (lapel_w * 0.54)
        col_out_y = float(top_y) + get_shoulder_slope_y(float(gorge_w + lapel_w * 0.54), float(tw), float(th), cfg) - float(top_pad)
        col_tip_x = gx + side * (lapel_w * 0.78)
        notch_in = (gx + side * (lapel_w * 0.42), float(top_y) + float(th) * 0.096)
        lap_peak = (gx + side * (lapel_w * 1.04), float(top_y) + float(th) * 0.112)
        lap_ctrl = (
            0.5 * (lap_peak[0] + float(itx)) + side * (lapel_w * 0.14),
            0.5 * (lap_peak[1] + float(button_y)),
        )

        if canvas is not None:
            p_col = skia.Path()
            if is_3d and is_layered and has_inner_shirt:
                # Extend dark suit upper collar cleanly UP to the level 3D collar rim strictly OUTSIDE `gx` (`|x| >= gorge_w`)
                # so it stands at the EXACT SAME LEVEL as the white shirt collar without ever crossing above it!
                p_col.moveTo(gx, float(top_y - top_pad))
                p_col.lineTo(col_out_x, float(top_y - top_pad))
            else:
                p_col.moveTo(gx_neck, float(top_y - top_pad))
                p_col.lineTo(col_out_x, col_out_y)
            p_col.lineTo(col_tip_x, step_y)
            p_col.lineTo(float(notch_in[0]), float(notch_in[1]))
            p_col.lineTo(gx_in, gorge_y)
            p_col.lineTo(gx, y_neck)
            p_col.close()

            p_lap = skia.Path()
            p_lap.moveTo(gx_in, gorge_y)
            p_lap.lineTo(float(notch_in[0]), float(notch_in[1]))
            p_lap.lineTo(float(lap_peak[0]), float(lap_peak[1]))
            p_lap.quadTo(float(lap_ctrl[0]), float(lap_ctrl[1]), float(itx), float(button_y))
            p_lap.close()

            for path_l in (p_lap, p_col):
                if not (open_suit_front and not has_tie and not has_bow):
                    # Soft tailored drop shadow cast onto shirt V and suit chest
                    canvas.save()
                    canvas.translate(float(side * max(0.7, tw * 0.004)), float(max(0.9, th * 0.008)))
                    canvas.drawPath(
                        path_l,
                        skia.Paint(
                            Color=_parse_color((8, 12, 22, 54)),
                            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.9, tw * 0.009)),
                            AntiAlias=True,
                        ),
                    )
                    canvas.restore()

                # Distribute rolled satin sheen evenly across each piece's cross-section (outer roll -> mid cloth -> inner gorge/fold)
                if path_l is p_col:
                    g_p0 = skia.Point(float(col_out_x * 0.5 + col_tip_x * 0.5), float(col_out_y * 0.5 + step_y * 0.5))
                    g_p1 = skia.Point(float(gx * 0.45 + gx_in * 0.55), float((top_y + gorge_y) * 0.5))
                else:
                    g_p0 = skia.Point(float(lap_peak[0] * 0.55 + lap_ctrl[0] * 0.45), float(lap_peak[1] * 0.55 + lap_ctrl[1] * 0.45))
                    g_p1 = skia.Point(float(gx_in * 0.45 + float(itx) * 0.55), float((gorge_y + float(button_y)) * 0.5))
                l_grad = skia.GradientShader.MakeLinear(
                    points=[g_p0, g_p1],
                    colors=[_parse_color(lap_hi), _parse_color(lap_mid), _parse_color(lap_lo)],
                    positions=[0.0, 0.45, 1.0],
                )
                canvas.drawPath(path_l, skia.Paint(Shader=l_grad, Style=skia.Paint.kFill_Style, AntiAlias=True))

            # Subtle rolled satin highlight distributed continuously along both upper collar & lower lapel outer edges
            hl_col = skia.Path()
            hl_col.moveTo(float(col_out_x - side * sw_lap * 0.9), float(col_out_y + sw_lap * 0.5))
            hl_col.lineTo(float(col_tip_x - side * sw_lap * 1.0), float(step_y))
            hl_p = skia.Path()
            hl_p.moveTo(float(lap_peak[0] - side * sw_lap * 1.1), float(lap_peak[1] + sw_lap * 0.5))
            hl_p.quadTo(float(lap_ctrl[0] - side * sw_lap * 1.1), float(lap_ctrl[1]), float(itx + side * sw_lap * 0.8), float(button_y - sw_lap))
            hl_paint = skia.Paint(
                Color=_parse_color(lap_hl_stroke),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(0.55, sw_lap * 0.90),
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.35, sw_lap * 0.35)),
                AntiAlias=True,
            )
            canvas.drawPath(hl_col, hl_paint)
            canvas.drawPath(hl_p, hl_paint)

            edge_p = skia.Paint(
                Color=_parse_color(lap_edge),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=sw_lap,
                StrokeJoin=skia.Paint.kRound_Join,
                StrokeCap=skia.Paint.kRound_Cap,
                AntiAlias=True,
            )
            p_col_edge = skia.Path()
            p_col_edge.moveTo(col_out_x, float(top_y - top_pad) if (is_3d and is_layered and has_inner_shirt) else col_out_y)
            p_col_edge.lineTo(col_tip_x, step_y)
            p_col_edge.lineTo(float(notch_in[0]), float(notch_in[1]))
            p_col_edge.lineTo(gx_in, gorge_y)
            p_col_edge.lineTo(gx, y_neck)
            canvas.drawPath(p_col_edge, edge_p)
            canvas.drawPath(p_lap, edge_p)
            # Crisp recessed gorge seam line separating upper collar from lower lapel
            canvas.drawLine(float(gx_in), gorge_y, float(notch_in[0]), float(notch_in[1]), edge_p)
        else:
            collar_up = [(gx_neck, top_y - top_pad), (col_out_x, col_out_y), (col_tip_x, step_y), notch_in, (gx_in, gorge_y), (gx, y_neck)]
            lapel_low = [(gx_in, gorge_y), notch_in, lap_peak, lap_ctrl, (itx, button_y)]
            surface.draw_polygon(collar_up, lapel_base)
            surface.draw_polygon(collar_up, lapel_dark, width=1)
            surface.draw_polygon(lapel_low, lapel_base)
            surface.draw_polygon(lapel_low, lapel_dark, width=1)
            surface.draw_line((gx_in, gorge_y), notch_in, lapel_dark, width=1)


def _draw_suit_buttons_and_pockets(
    surface: Surface, canvas: Optional[skia.Canvas], p: Dict[str, Any], button_y: int,
    lapel_base: Tuple[int, ...], lapel_dark: Tuple[int, ...], lapel_light: Tuple[int, ...],
) -> None:
    """Draws center placket overlap, jacket buttons, and flapped waist pockets."""
    itx, tw, th, bot_y, r, g, b = p["itx"], p["tw"], p["th"], p["bot_y"], p["r"], p["g"], p["b"]
    cid, cfg, body = p["cid"], p["cfg"], p["body"]
    is_gent = (cid == "gentleman" or getattr(cfg, "hat_style", "") == "top_hat")
    is_woman = (cid in ("woman", "woman_leader") or "woman" in str(cid).lower() or getattr(cfg, "gender", "").lower() in ("female", "woman") or (body == BodyType.SLIM and cid not in ("punk", "student", "gentleman"))) and not is_gent
    btn_r = max(2, int(round(tw * (0.030 if is_woman else 0.036))))
    btn1_y = button_y + int(th * 0.075)
    btn2_y = btn1_y + int(th * 0.130)
    flap_w = max(int(round(btn_r * 2.2)), int(round(tw * 0.082)))
    edge_x = float(itx - flap_w)
    c_y = float(button_y + max(int(th * 0.032), int(flap_w * 0.45)))
    is_3d = bool(p.get("is_3d_atlas"))
    bot_hem_y = float(bot_y + (max(8, int(round(th * 0.032))) if is_3d else max(4, int(round(th * 0.040)))))

    if canvas is not None:
        seam_sw = max(1.0, float(tw) * (0.0062 if is_3d else 0.0085))
        seam_p = skia.Path()
        seam_p.moveTo(float(itx), float(button_y))
        seam_p.lineTo(edge_x, c_y)
        seam_p.lineTo(edge_x, bot_hem_y)
        if not is_3d:
            canvas.drawLine(
                edge_x - max(1.0, seam_sw * 0.95), c_y, edge_x - max(1.0, seam_sw * 0.95), bot_hem_y,
                skia.Paint(Color=_parse_color((0, 0, 0, 52)), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.3, seam_sw * 1.4), AntiAlias=True),
            )
        canvas.drawLine(
            edge_x + max(0.85, seam_sw * 0.90), c_y, edge_x + max(0.85, seam_sw * 0.90), bot_hem_y,
            skia.Paint(Color=_parse_color(lapel_light), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.70, seam_sw * 0.80), AntiAlias=True),
        )
        canvas.drawPath(
            seam_p,
            skia.Paint(Color=_parse_color(lapel_dark), Style=skia.Paint.kStroke_Style, StrokeWidth=seam_sw, StrokeJoin=skia.Paint.kRound_Join, StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True),
        )
    else:
        surface.draw_line((itx, button_y), (edge_x, c_y), lapel_dark, width=1)
        surface.draw_line((edge_x, c_y), (edge_x, bot_hem_y), lapel_dark, width=1)
        surface.draw_line((edge_x + 1, c_y), (edge_x + 1, bot_hem_y), lapel_light, width=1)

    btn_x = itx - max(1, int(round(tw * (0.008 if is_woman else 0.015))))
    lum = rgb_luminance((r, g, b))
    btn_rim_col = (95, 110, 135, 255) if lum < 65 else (60, 72, 95, 255)
    btn_base_col = (28, 34, 46, 255) if lum < 65 else (24, 28, 38, 255)
    btn_cup_col = (16, 20, 28, 255) if lum < 65 else (16, 20, 26, 255)
    btn_st_col = (85, 100, 125, 220) if lum < 65 else (55, 65, 82, 200)
    for by in (btn1_y, btn2_y):
        surface.draw_circle((btn_x + 1, by + 1), btn_r, (0, 0, 0, 75))
        surface.draw_circle((btn_x, by), btn_r, btn_base_col)
        surface.draw_circle((btn_x, by), btn_r, btn_rim_col, width=1)
        if btn_r >= 3:
            surface.draw_circle((btn_x, by), btn_r - 1, btn_cup_col)
            for dx in (-1, 1):
                for dy in (-1, 1):
                    surface.draw_rect((btn_x + dx, by + dy, 1, 1), btn_st_col)
        elif btn_r >= 2:
            surface.draw_rect((btn_x, by, 1, 1), btn_st_col)

    if is_3d:
        pk_gap, pkw = (int(tw * 0.122), int(tw * 0.192)) if is_woman else ((int(tw * 0.124), int(tw * 0.200)) if is_gent else (int(tw * 0.118), int(tw * 0.204)))
    else:
        pk_gap, pkw = (int(tw * 0.140), int(tw * 0.206)) if is_woman else ((int(tw * 0.140), int(tw * 0.218)) if is_gent else (int(tw * 0.128), int(tw * 0.226)))
    pkh, pky = max(4, int(th * 0.052)), btn2_y - int(max(4, int(th * 0.052)) * 0.20)
    pk_dy = max(0.5, float(th) * (0.0040 if is_3d else 0.0065))
    pk_sw = max(0.75, float(tw) * (0.0055 if is_3d else 0.0080))
    rad = max(1.2, min(float(pkh) * 0.40, float(tw) * (0.014 if is_3d else 0.022)))
    for side in (-1, 1):
        pkx = itx + (pk_gap if side == 1 else -pk_gap - pkw)
        if canvas is None:
            surface.draw_rect((pkx, pky, pkw, pkh), lapel_base, radius=rad)
            surface.draw_rect((pkx, pky, pkw, pkh), lapel_dark, width=1, radius=rad)
            continue
        for dy_s, col, st_w in ((pk_dy, (0, 0, 0, 45), 0.0), (0.0, lapel_base, 0.0), (0.0, lapel_dark, pk_sw)):
            rr = skia.RRect()
            ir = max(0.0, rad - st_w * 0.5)
            rect_f = skia.Rect.MakeXYWH(float(pkx), float(pky + dy_s), float(pkw), float(pkh))
            if st_w > 0.0:
                rect_f = rect_f.makeInset(st_w * 0.5, st_w * 0.5)
            rr.setRectRadii(rect_f, [skia.Point(0, 0), skia.Point(0, 0), skia.Point(ir, ir), skia.Point(ir, ir)])
            paint = skia.Paint(Color=_parse_color(col), Style=skia.Paint.kStroke_Style if st_w > 0 else skia.Paint.kFill_Style, StrokeWidth=st_w, AntiAlias=True)
            canvas.drawRRect(rr, paint)


def _draw_suit_torso(surface: Surface, canvas: Optional[skia.Canvas], p: Dict[str, Any]) -> None:
    """Renders the suit jacket V-opening, necktie tucked beneath shirt collar wings, notched lapels, buttons, and flap pockets."""
    itx, tw, th, top_y, r, g, b = p["itx"], p["tw"], p["th"], p["top_y"], p["r"], p["g"], p["b"]
    cfg = p.get("cfg")
    open_suit_front = bool(getattr(cfg, "open_suit_front", False)) if cfg is not None else False
    is_3d = bool(p.get("is_3d_atlas"))
    if canvas is not None and not is_3d:
        canvas.save()
        canvas.clipPath(p["torso_path"], doAntiAlias=True)
    has_tie = bool(p["is_necktie"])
    has_bow = bool(p["is_bowtie"])
    m = resolve_dress_collar_metrics(
        float(tw), float(th), float(p["neck_cur_w"]), cfg,
        in_suit=True, has_tie=has_tie, has_bowtie=has_bow, is_3d=is_3d,
    )
    gorge_w = m["gorge_w"]
    v_h = int(th * 0.48)
    button_y = top_y + v_h
    rgb = (r, g, b)
    lapel_base = shade_rgba(rgb, 0.88)
    lapel_dark = shade_rgba(rgb, 0.70)
    lapel_light = shade_rgba(rgb, 1.15)
    v_top_y = int(round(float(top_y) + m["neck_y_off"]))
    shirt_rgb = (250, 251, 254)
    if not (open_suit_front and not has_tie and not has_bow):
        is_layered_s = bool(is_3d and cfg is not None and getattr(cfg, "layered_garments", False))
        if is_layered_s and canvas is not None:
            # Fill crisp white dress-shirt band cleanly up to the 3D white shirt collar seam (`r_col_out`)
            # so zero dark suit cloth ever peeks between the folded collar wings and the 3D standing white collar!
            y_sh_pad = float(top_y) - float(th) * 0.048
            sh_gorge = skia.Path()
            # Keep white shirt gorge strictly inside `|x| <= gorge_w` so suit collar (`|x| >= gorge_w`) and shirt collar
            # meet cleanly along a razor-sharp vertical seam at the EXACT SAME LEVEL!
            sh_gorge.moveTo(float(itx - gorge_w), y_sh_pad)
            sh_gorge.lineTo(float(itx + gorge_w), y_sh_pad)
            sh_gorge.lineTo(float(itx + gorge_w), float(v_top_y))
            sh_gorge.lineTo(float(itx), float(button_y))
            sh_gorge.lineTo(float(itx - gorge_w), float(v_top_y))
            sh_gorge.close()
            canvas.drawPath(sh_gorge, skia.Paint(Color=skia.ColorSetARGB(255, 246, 248, 252), AntiAlias=True))
        else:
            surface.draw_polygon([(itx - gorge_w, float(v_top_y)), (itx + gorge_w, float(v_top_y)), (itx, button_y)], (246, 248, 252, 255))
        _draw_neck_separation_underpaint(canvas, p, m)
    if has_tie:
        _draw_suit_necktie(surface, canvas, p, gorge_w, v_top_y, button_y, draw_blade=True, draw_knot=True, clip_v=True)
    if not (open_suit_front and not has_tie and not has_bow):
        _draw_shirt_collar_wings(surface, canvas, p, shirt_rgb, has_tie=has_tie, has_bowtie=has_bow, in_suit=True)
    _draw_suit_collar_and_lapels(surface, canvas, p, gorge_w, v_h, v_top_y, button_y, lapel_base, lapel_dark, draw_shirt_collar=False)
    _draw_suit_buttons_and_pockets(surface, canvas, p, button_y, lapel_base, lapel_dark, lapel_light)
    if canvas is not None and not is_3d:
        canvas.restore()


def _dress_shirt_colors(r: int, g: int, b: int) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], tuple, float]:
    """Resolves placket fill, seam colors, button colors, and luminance for a dress shirt."""
    rgb = (r, g, b)
    lum = rgb_luminance((r, g, b))
    if lum > 140:
        pl_col = shade_rgba(rgb, 0.975)
        seam_col = shade_rgba(rgb, 0.75)
        seam_hl = shade_rgba(rgb, 1.04, 6)
        btn_args = (
            (*shade_rgba(rgb, 0.76)[:2], max(0, int(b * 0.78)), 255),
            (108, 114, 128, 245),
            (254, 255, 255, 255),
            (204, 210, 222, 255),
            (78, 86, 102, 245),
        )
    else:
        pl_col = shade_rgba(rgb, 1.05)
        seam_col = shade_rgba(rgb, 0.65)
        seam_hl = shade_rgba(rgb, 1.25)
        btn_args = (
            shade_rgba(rgb, 1.0, -20),
            (*shade_rgba(rgb, 1.0, 55)[:2], min(255, b + 65), 255),
            (*shade_rgba(rgb, 1.0, 30)[:2], min(255, b + 35), 255),
            (*shade_rgba(rgb, 1.0, 10)[:2], min(255, b + 15), 255),
            (220, 225, 235, 255),
        )
    return pl_col, seam_col, seam_hl, btn_args, lum


def _draw_dress_shirt_torso(surface: Surface, canvas: Optional[skia.Canvas], p: Dict[str, Any]) -> None:
    """Renders the center placket, sculpted buttons, and twin collar leaves for a dress shirt."""
    itx, tw, th, top_y, bot_y, r, g, b, cfg = p["itx"], p["tw"], p["th"], p["top_y"], p["bot_y"], p["r"], p["g"], p["b"], p["cfg"]
    is_3d = bool(p.get("is_3d_atlas"))
    if canvas is not None and not is_3d:
        canvas.save()
        canvas.clipPath(p["torso_path"], doAntiAlias=True)
    pl_col, seam_col, seam_hl, btn_args, _ = _dress_shirt_colors(r, g, b)
    pl_top = float(top_y)
    pl_bot = float(bot_y + (max(8, int(round(th * 0.032))) if is_3d else max(4, int(round(th * 0.040)))))
    pl_half = max(1, int(round(tw * 0.0725)))
    pl_w, pl_x = float(pl_half * 2), float(itx - pl_half)

    if canvas is not None:
        seam_sw = max(1.0, float(tw) * (0.0062 if is_3d else 0.0085))
        canvas.drawRect(skia.Rect.MakeLTRB(pl_x, pl_top, pl_x + pl_w, pl_bot), skia.Paint(Color=_parse_color(pl_col), Style=skia.Paint.kFill_Style, AntiAlias=True))
        for sx, col in ((pl_x, seam_col), (pl_x + pl_w, seam_col), (pl_x + max(0.95, seam_sw * 0.90), seam_hl)):
            canvas.drawLine(
                sx, pl_top, sx, pl_bot,
                skia.Paint(Color=_parse_color(col), Style=skia.Paint.kStroke_Style, StrokeWidth=seam_sw, AntiAlias=True),
            )
    else:
        surface.draw_rect((pl_x, pl_top, pl_w, pl_bot - pl_top), pl_col)
        surface.draw_line((pl_x, pl_top), (pl_x, pl_bot), seam_col, width=1)
        surface.draw_line((pl_x + pl_w, pl_top), (pl_x + pl_w, pl_bot), seam_col, width=1)
        surface.draw_line((pl_x + 1, pl_top), (pl_x + 1, pl_bot), seam_hl, width=1)
    btn_r = max(1.3, float(tw) * 0.032)
    for b_step in (0.14, 0.30, 0.48, 0.68, 0.88):
        _draw_shirt_button(surface, itx, float(top_y) + float(th) * b_step, btn_r, *btn_args)

    has_tie = bool(p["is_necktie"])
    has_bow = bool(p["is_bowtie"])
    m = resolve_dress_collar_metrics(
        float(tw), float(th), float(p["neck_cur_w"]), cfg,
        in_suit=False, has_tie=has_tie, has_bowtie=has_bow, is_3d=is_3d,
    )
    _draw_neck_separation_underpaint(canvas, p, m)
    if has_tie:
        _draw_suit_necktie(surface, canvas, p, float(tw), top_y, int(top_y + th * 0.62), draw_blade=True, draw_knot=True, clip_v=False)
    _draw_shirt_collar_wings(surface, canvas, p, (r, g, b), has_tie=has_tie, has_bowtie=has_bow, in_suit=False)
    if canvas is not None and not is_3d:
        canvas.restore()


__all__ = ["_draw_dress_shirt_torso", "_draw_suit_torso"]
