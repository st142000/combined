"""
Optical eyewear geometry, glass sheen, and frame rim rendering for rigged 2D characters.
"""

import math
from typing import Any, Dict, Tuple
import skia

from engine.core.rect import Rect
from engine.core.surface import Surface, _parse_color
from ._geom_math import get_face_points
from ._hair_front import _get_hair_front_path
from .config import CharacterConfig
from .types import HairStyle


def _draw_lens_glass_effect(
    canvas: skia.Canvas, lens_openings: skia.Path, light_angle: float = -42.0, head_yaw: float = 0.0,
) -> None:
    """Applies translucent glass tint and light/yaw-aware diagonal optical sheen inside all lens openings."""
    bounds = lens_openings.getBounds()
    if bounds.isEmpty():
        return
    cx, top_g, bot_g = float(bounds.centerX()), float(bounds.top()), float(bounds.bottom())
    lens_tint = skia.GradientShader.MakeLinear(
        points=[skia.Point(cx, top_g), skia.Point(cx, bot_g)],
        colors=[_parse_color((24, 44, 52, 74)), _parse_color((38, 62, 68, 48)), _parse_color((56, 78, 84, 24))],
        positions=[0.0, 0.55, 1.0],
    )
    canvas.drawPath(lens_openings, skia.Paint(Shader=lens_tint, AntiAlias=True))
    # Orient specular optical sheen cleanly toward fixed key light with subtle yaw shift across glass plane
    kx_g = math.cos(math.radians(float(light_angle)))
    l_x, r_x = float(bounds.left()), float(bounds.right())
    span_x = max(1.0, r_x - l_x)
    yaw_sh = max(-1.0, min(1.0, float(head_yaw))) * span_x * 0.08
    p0_x, p1_x = (r_x + yaw_sh, l_x + yaw_sh) if kx_g >= 0.0 else (l_x + yaw_sh, r_x + yaw_sh)
    sheen_grad = skia.GradientShader.MakeLinear(
        points=[skia.Point(p0_x, top_g), skia.Point(p1_x, bot_g)],
        colors=[_parse_color((255, 255, 255, 0)), _parse_color((255, 255, 255, 36)), _parse_color((220, 240, 255, 14)), _parse_color((255, 255, 255, 0))],
        positions=[0.12, 0.34, 0.56, 0.85],
    )
    canvas.drawPath(lens_openings, skia.Paint(Shader=sheen_grad, AntiAlias=True))


def _build_aviator_lens_path(cx: float, cy: float, rx: float, ry: float, is_right: bool) -> skia.Path:
    """Builds the anatomical teardrop aviator lens contour."""
    path = skia.Path()
    sign = 1.0 if not is_right else -1.0
    p_top_in, p_top_out = (cx + sign * rx * 0.84, cy - ry * 0.88), (cx - sign * rx * 0.60, cy - ry * 0.88)
    p_outer, p_bot_out = (cx - sign * rx * 0.94, cy - ry * 0.18), (cx - sign * rx * 0.70, cy + ry * 0.82)
    p_bot_tip, p_in_mid = (cx - sign * rx * 0.10, cy + ry * 0.95), (cx + sign * rx * 0.92, cy + ry * 0.12)

    path.moveTo(float(p_top_in[0]), float(p_top_in[1]))
    path.lineTo(float(p_top_out[0]), float(p_top_out[1]))
    path.cubicTo(float(cx - sign * rx * 0.82), float(cy - ry * 0.88), float(cx - sign * rx * 0.94), float(cy - ry * 0.52), float(p_outer[0]), float(p_outer[1]))
    path.cubicTo(float(cx - sign * rx * 0.94), float(cy + ry * 0.25), float(cx - sign * rx * 0.82), float(cy + ry * 0.68), float(p_bot_out[0]), float(p_bot_out[1]))
    path.cubicTo(float(cx - sign * rx * 0.52), float(cy + ry * 0.95), float(cx - sign * rx * 0.28), float(cy + ry * 0.95), float(p_bot_tip[0]), float(p_bot_tip[1]))
    path.cubicTo(float(cx + sign * rx * 0.22), float(cy + ry * 0.85), float(cx + sign * rx * 0.90), float(cy + ry * 0.52), float(p_in_mid[0]), float(p_in_mid[1]))
    path.cubicTo(float(cx + sign * rx * 0.92), float(cy - ry * 0.35), float(cx + sign * rx * 0.88), float(cy - ry * 0.80), float(p_top_in[0]), float(p_top_in[1]))
    path.close()
    return path


def _round_lens_geom(
    left_cx: float, right_cx: float, lens_cy: float, lens_r: float, sw: float,
    gw_scale: float, gh_scale: float, lens_openings: skia.Path,
    sx_l: float = 1.0, sx_r: float = 1.0,
) -> Dict[str, Any]:
    """Computes bridge/temple anchors and clear apertures for round/oval glasses with per-lens yaw foreshortening."""
    rx_l = max(float(lens_r * gw_scale * sx_l), 2.0)
    rx_r = max(float(lens_r * gw_scale * sx_r), 2.0)
    ry_lens = max(float(lens_r * gh_scale), 2.0)
    hinge_y = lens_cy - ry_lens * 0.22
    h_fac = math.sqrt(max(0.0, 1.0 - min(1.0, abs(hinge_y - lens_cy) / max(1.0, ry_lens)) ** 2))
    rim_l_x, rim_r_x = left_cx - rx_l * h_fac, right_cx + rx_r * h_fac
    br_y = lens_cy - ry_lens * 0.10
    b_fac = math.sqrt(max(0.0, 1.0 - min(1.0, abs(br_y - lens_cy) / max(1.0, ry_lens)) ** 2))
    ry_clear = max(1.0, ry_lens - float(sw) * 0.45)
    for ocx, rx_s in ((left_cx, rx_l), (right_cx, rx_r)):
        rx_c = max(1.0, rx_s - float(sw) * 0.45)
        lens_openings.addOval(skia.Rect.MakeXYWH(float(ocx - rx_c), float(lens_cy - ry_clear), float(rx_c * 2.0), float(ry_clear * 2.0)))
    return {
        "hinge_y": hinge_y, "rim_l_x": rim_l_x, "rim_r_x": rim_r_x,
        "start_l_x": rim_l_x + sw * 0.5, "start_r_x": rim_r_x - sw * 0.5,
        "br_y": br_y, "br_x0": left_cx + rx_l * b_fac, "br_x1": right_cx - rx_r * b_fac,
        "br_apex_y": br_y - max(2.0, ry_lens * 0.32),
        "rx_l": rx_l, "rx_r": rx_r, "ry_lens": ry_lens, "gw_scale": gw_scale, "gh_scale": gh_scale,
    }


def _square_lens_geom(
    left_cx: float, right_cx: float, lens_cy: float, hw: float, lens_r: float, sw: float, config: CharacterConfig,
    lens_openings: skia.Path, sx_l: float = 1.0, sx_r: float = 1.0,
) -> Dict[str, Any]:
    """Computes frame geometry and apertures for square and rounded-square frames with per-lens yaw foreshortening."""
    lw_base = float(lens_r * 2.12 * getattr(config, "glasses_width_scale", 1.0))
    lw_l, lw_r = max(2.0, lw_base * sx_l), max(2.0, lw_base * sx_r)
    lh = float(lens_r * 1.67 * getattr(config, "glasses_height_scale", 1.0))
    in_h = max(1.0, lh - sw * 0.90)
    std_r, bot_r = (0.090, 0.160) if config.glasses_style == "rounded_square" else (0.072, 0.130)
    b_std_base, b_bot_base = max(1.5, float(hw * std_r)), max(1.5, float(hw * bot_r))
    b_stds, b_bots, rim_offs = [], [], []
    hinge_y = lens_cy - lh * 0.22
    lens_ry = lh * 0.5
    dy_rel = abs(hinge_y - lens_cy)
    for is_r, (ocx, lw_s) in enumerate(((left_cx, lw_l), (right_cx, lw_r))):
        max_rad = float(min(lw_s, lh) * 0.5)
        b_s, b_b = min(b_std_base, max_rad), min(b_bot_base, max_rad)
        b_stds.append(b_s)
        b_bots.append(b_b)
        in_w = max(1.0, lw_s - sw * 0.90)
        in_s, in_b = max(0.5, b_s - sw * 0.45), max(0.5, b_b - sw * 0.45)
        rr = skia.RRect()
        radii = (
            [skia.Point(in_s, in_s), skia.Point(in_s, in_s), skia.Point(in_s, in_s), skia.Point(in_b, in_b)]
            if is_r else [skia.Point(in_s, in_s), skia.Point(in_s, in_s), skia.Point(in_b, in_b), skia.Point(in_s, in_s)]
        )
        rr.setRectRadii(skia.Rect.MakeXYWH(float(ocx - in_w * 0.5), float(lens_cy - in_h * 0.5), in_w, in_h), radii)
        lens_openings.addRRect(rr)
        lens_rx = lw_s * 0.5
        if dy_rel > (lens_ry - b_s):
            dy_c = dy_rel - (lens_ry - b_s)
            dx_corner = math.sqrt(max(0.0, b_s * b_s - dy_c * dy_c))
            rim_offs.append((lens_rx - b_s) + dx_corner)
        else:
            rim_offs.append(lens_rx)
    rim_l_x, rim_r_x = left_cx - rim_offs[0], right_cx + rim_offs[1]
    br_y = lens_cy - lh * 0.14
    return {
        "hinge_y": hinge_y, "rim_l_x": rim_l_x, "rim_r_x": rim_r_x,
        "start_l_x": rim_l_x + sw * 0.5, "start_r_x": rim_r_x - sw * 0.5,
        "br_y": br_y, "br_x0": left_cx + lw_l * 0.5, "br_x1": right_cx - lw_r * 0.5,
        "br_apex_y": br_y - max(2.0, lh * 0.10),
        "lens_w_l": lw_l, "lens_w_r": lw_r, "lens_h": lh,
        "b_std_l": b_stds[0], "b_std_r": b_stds[1], "b_bot_l": b_bots[0], "b_bot_r": b_bots[1],
    }


def _aviator_lens_geom(
    left_cx: float, right_cx: float, lens_cy: float, lens_r: float, sw: float, config: CharacterConfig,
    lens_openings: skia.Path, sx_l: float = 1.0, sx_r: float = 1.0,
) -> Dict[str, Any]:
    """Computes teardrop paths and bridge anchors for aviator sunglasses with per-lens yaw foreshortening."""
    rx_base = float(lens_r * 1.14 * getattr(config, "glasses_width_scale", 1.0))
    rx_l, rx_r = max(2.0, rx_base * sx_l), max(2.0, rx_base * sx_r)
    ry4 = float(lens_r * 1.16 * getattr(config, "glasses_height_scale", 1.0))
    path_l = _build_aviator_lens_path(left_cx, lens_cy, rx_l, ry4, is_right=False)
    path_r = _build_aviator_lens_path(right_cx, lens_cy, rx_r, ry4, is_right=True)
    lens_openings.addPath(path_l)
    lens_openings.addPath(path_r)
    br_y = lens_cy - ry4 * 0.28
    rim_l_x, rim_r_x = left_cx - rx_l * 0.94, right_cx + rx_r * 0.94
    return {
        "hinge_y": lens_cy - ry4 * 0.18, "rim_l_x": rim_l_x, "rim_r_x": rim_r_x,
        "start_l_x": rim_l_x + sw * 0.5, "start_r_x": rim_r_x - sw * 0.5,
        "br_y": br_y, "br_x0": left_cx + rx_l * 0.86, "br_x1": right_cx - rx_r * 0.86,
        "br_apex_y": br_y - max(2.0, ry4 * 0.12),
        "path_l": path_l, "path_r": path_r, "rx_l": rx_l, "rx_r": rx_r, "top_y4": lens_cy - ry4 * 0.88,
    }


def _build_head_and_cranial_mask(
    cx: float, cy: float, hw: float, hh: float, config: CharacterConfig, head_yaw: float = 0.0,
) -> Tuple[skia.Path, skia.Path]:
    """Builds `(head_path, cranial_mask)` so frame drop shadows clip strictly to skin and temples clip to head+hair."""
    pts_head = get_face_points(config.face_shape, cx, cy, hw, hh, yaw=head_yaw, config=config)
    head_path = skia.Path()
    head_path.moveTo(float(pts_head[0][0]), float(pts_head[0][1]))
    for p in pts_head[1:]:
        head_path.lineTo(float(p[0]), float(p[1]))
    head_path.close()
    mask = skia.Path()
    mask.addPath(head_path)
    if not getattr(config, "suppress_base_hair", False) and getattr(config, "hair_style", None) not in (HairStyle.BALD, HairStyle.MOHAWK):
        # Single source of truth: reuse yaw-deformed hair silhouette directly at unshifted `(cx, hw)`
        hair_path = _get_hair_front_path(
            float(cx), float(hw), hh, float(cy) - hh * 0.5, config.hair_style, head_yaw=head_yaw,
            face_shape=config.face_shape, config=config,
        )
        if hair_path:
            mask.addPath(hair_path)
    return head_path, mask


def _build_cranial_mask(cx: float, cy: float, hw: float, hh: float, config: CharacterConfig, head_yaw: float = 0.0) -> skia.Path:
    """Builds the exact union cranial + front-hair clip mask matching `hair.py` yaw parallax so temples stop flush at the hairline."""
    return _build_head_and_cranial_mask(cx, cy, hw, hh, config, head_yaw=head_yaw)[1]


def _draw_glasses_rims(
    surface: Surface, canvas: skia.Canvas, left_cx: float, right_cx: float, lens_cy: float,
    gc: Tuple[int, ...], sw: float, style: str, g: Dict[str, Any], p_conn: skia.Paint,
    head_clip: Any = None, light_angle: float = -42.0,
) -> None:
    """Draws light-aware head-clipped frame drop shadows followed by crisp frame rims and brow bar."""
    ang_g = math.radians(float(light_angle))
    vx_g, vy_g, vz_g = math.cos(ang_g) * 0.72, math.sin(ang_g) * 0.68, 0.78
    inv_ng = 1.0 / max(1e-6, math.sqrt(vx_g * vx_g + vy_g * vy_g + vz_g * vz_g))
    lx_g, ly_g = vx_g * inv_ng, vy_g * inv_ng
    sh_dx = float(-lx_g * sw * 0.42)
    sh_dy = float(max(0.8, -ly_g * sw * 0.62))

    if style in ("square", "rounded_square"):
        lh = float(g["lens_h"])
        rim_specs = (
            (0, left_cx, float(g["lens_w_l"]), max(1.0, float(g["b_std_l"])), max(1.0, float(g["b_bot_l"]))),
            (1, right_cx, float(g["lens_w_r"]), max(1.0, float(g["b_std_r"])), max(1.0, float(g["b_bot_r"]))),
        )
        if head_clip is not None:
            canvas.save()
            canvas.clipPath(head_clip, doAntiAlias=True)
        for is_r, ocx, lw_s, b_s, b_b in rim_specs:
            r_sh = Rect(ocx - lw_s * 0.5 + sh_dx, lens_cy - lh * 0.5 + sh_dy, lw_s, lh)
            bl, br = (b_b, b_s) if is_r else (b_s, b_b)
            surface.draw_rect(r_sh, (25, 15, 12, 34), width=sw, border_top_left_radius=b_s, border_top_right_radius=b_s, border_bottom_left_radius=bl, border_bottom_right_radius=br)
        if head_clip is not None:
            canvas.restore()
        for is_r, ocx, lw_s, b_s, b_b in rim_specs:
            r4 = Rect(ocx - lw_s * 0.5, lens_cy - lh * 0.5, lw_s, lh)
            bl, br = (b_b, b_s) if is_r else (b_s, b_b)
            surface.draw_rect(r4, gc, width=sw, border_top_left_radius=b_s, border_top_right_radius=b_s, border_bottom_left_radius=bl, border_bottom_right_radius=br)
        return
    if style == "aviator":
        p_rim = skia.Paint(Color=_parse_color(gc), Style=skia.Paint.kStroke_Style, StrokeWidth=float(sw), AntiAlias=True, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join)
        p_sh = skia.Paint(Color=_parse_color((20, 22, 28, 32)), Style=skia.Paint.kStroke_Style, StrokeWidth=float(sw), AntiAlias=True, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join)
        canvas.save()
        if head_clip is not None:
            canvas.clipPath(head_clip, doAntiAlias=True)
        canvas.translate(sh_dx, sh_dy)
        canvas.drawPath(g["path_l"], p_sh)
        canvas.drawPath(g["path_r"], p_sh)
        canvas.restore()
        canvas.drawPath(g["path_l"], p_rim)
        canvas.drawPath(g["path_r"], p_rim)
        canvas.drawLine(float(left_cx + g["rx_l"] * 0.84), float(g["top_y4"]), float(right_cx - g["rx_r"] * 0.84), float(g["top_y4"]), p_conn)
        return
    sh_col = (20, 22, 28, 30)
    r_l = Rect(left_cx - g["rx_l"], lens_cy - g["ry_lens"], g["rx_l"] * 2.0, g["ry_lens"] * 2.0)
    r_r = Rect(right_cx - g["rx_r"], lens_cy - g["ry_lens"], g["rx_r"] * 2.0, g["ry_lens"] * 2.0)
    if head_clip is not None:
        canvas.save()
        canvas.clipPath(head_clip, doAntiAlias=True)
    surface.draw_ellipse(Rect(r_l.x + sh_dx, r_l.y + sh_dy, r_l.width, r_l.height), sh_col, width=sw)
    surface.draw_ellipse(Rect(r_r.x + sh_dx, r_r.y + sh_dy, r_r.width, r_r.height), sh_col, width=sw)
    if head_clip is not None:
        canvas.restore()
    surface.draw_ellipse(r_l, gc, width=sw)
    surface.draw_ellipse(r_r, gc, width=sw)


def _draw_glasses(
    surface: Surface, cx: float, cy: float, head_w: float, head_h: float, sc: float,
    config: CharacterConfig, head_yaw: float = 0.0, gx_shift: float = 0.0, g_scale_x: float = 1.0,
    ear_pitch_dy: float = 0.0,
) -> None:
    """Renders 2.5D yaw-aware eyeglasses (bridge, temples, optical glass tint, and rims)."""
    hw, hh = float(head_w * sc), float(head_h * sc)
    gc = (*config.glasses_color[:3], 255)
    yaw_c = max(-1.0, min(1.0, float(head_yaw)))
    yaw_rad = yaw_c * 0.48
    y_cos, y_sin = math.cos(yaw_rad), math.sin(yaw_rad)
    exact_ex = 0.218 * hw * config.eye_spacing
    # Realistic vertex distance (+0.015*hw ahead of orbital eye plane z_eye=0.285*hw) & asymmetric lens foreshortening
    z_glasses = 0.300 * hw
    left_cx = float(cx + (-exact_ex * y_cos + z_glasses * y_sin))
    right_cx = float(cx + (exact_ex * y_cos + z_glasses * y_sin))
    lens_cy = float(cy + hh * 0.04)
    cos_pg = math.cos(0.24)
    sx_l = max(0.64, min(1.04, math.cos(yaw_rad - 0.24) / cos_pg))
    sx_r = max(0.64, min(1.04, math.cos(yaw_rad + 0.24) / cos_pg))
    sw_map = {"aviator": 0.028 * hw, "square": 0.031 * hw, "rounded_square": 0.031 * hw}
    lens_r = max(float(hw * 0.17 * config.eye_size * config.glasses_scale), 1.5)
    sw = min(max(0.5, sw_map.get(config.glasses_style, 0.036 * hw)), max(0.5, float(lens_r * 0.40)))

    lens_openings = skia.Path()
    if config.glasses_style in ("square", "rounded_square"):
        g = _square_lens_geom(left_cx, right_cx, lens_cy, hw, lens_r, sw, config, lens_openings, sx_l=sx_l, sx_r=sx_r)
    elif config.glasses_style == "aviator":
        g = _aviator_lens_geom(left_cx, right_cx, lens_cy, lens_r, sw, config, lens_openings, sx_l=sx_l, sx_r=sx_r)
    else:
        g = _round_lens_geom(left_cx, right_cx, lens_cy, lens_r, sw, getattr(config, "glasses_width_scale", 1.0), getattr(config, "glasses_height_scale", 1.0), lens_openings, sx_l=sx_l, sx_r=sx_r)

    canvas = getattr(surface, "canvas", surface)
    p_conn = skia.Paint(Color=_parse_color(gc), Style=skia.Paint.kStroke_Style, StrokeWidth=float(sw), AntiAlias=True, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join)
    p_temple = skia.Paint(Color=_parse_color(gc), Style=skia.Paint.kStroke_Style, StrokeWidth=float(sw), AntiAlias=True, StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join)

    br_span = g["br_x1"] - g["br_x0"]
    bridge = skia.Path()
    bridge.moveTo(float(g["br_x0"]), float(g["br_y"]))
    bridge.cubicTo(float(g["br_x0"] + br_span * 0.28), float(g["br_apex_y"]), float(g["br_x1"] - br_span * 0.28), float(g["br_apex_y"]), float(g["br_x1"]), float(g["br_y"]))

    hw_f, hh_f = float(head_w * sc), float(head_h * sc)
    head_clip_path, cranial_mask = _build_head_and_cranial_mask(float(cx), float(cy), hw_f, hh_f, config, head_yaw=head_yaw)
    if abs(gx_shift) > 0.01 or abs(g_scale_x - 1.0) > 0.001:
        # Map true cranial+hair silhouette back into the locally yaw-shifted glasses canvas space
        inv_sx = 1.0 / max(0.25, float(g_scale_x))
        mat = skia.Matrix()
        mat.preTranslate(float(cx), float(cy))
        mat.preScale(float(inv_sx), 1.0)
        mat.preTranslate(float(-(cx + gx_shift)), float(-cy))
        cranial_mask.transform(mat)
        head_clip_path.transform(mat)

    canvas.save()
    canvas.clipPath(lens_openings, skia.ClipOp.kDifference, doAntiAlias=True)
    canvas.clipPath(cranial_mask, skia.ClipOp.kIntersect, doAntiAlias=True)
    canvas.drawPath(bridge, p_conn)
    reach_l, reach_r = float(cx - hw_f * 0.85), float(cx + hw_f * 0.85)
    ear_y = float(g["hinge_y"]) + float(ear_pitch_dy)
    if g["start_l_x"] > reach_l:
        canvas.drawLine(float(g["start_l_x"]), float(g["hinge_y"]), reach_l, ear_y, p_temple)
    if g["start_r_x"] < reach_r:
        canvas.drawLine(float(g["start_r_x"]), float(g["hinge_y"]), reach_r, ear_y, p_temple)
    canvas.restore()

    l_ang_g = float(getattr(config, "light_angle", -42.0))
    _draw_lens_glass_effect(canvas, lens_openings, light_angle=l_ang_g, head_yaw=yaw_c)
    _draw_glasses_rims(
        surface, canvas, left_cx, right_cx, lens_cy, gc, sw, config.glasses_style, g, p_conn,
        head_clip=head_clip_path, light_angle=l_ang_g,
    )
    # Filled endpiece lugs anchoring each temple arm cleanly onto the outer lens rim contour
    lug_w, lug_h = float(sw * 1.10), float(sw * 1.30)
    lug_r = float(min(lug_w, lug_h) * 0.35)
    p_lug = skia.Paint(Color=_parse_color(gc), AntiAlias=True)
    for rim_x in (float(g["rim_l_x"]), float(g["rim_r_x"])):
        rr_lug = skia.RRect.MakeRectXY(
            skia.Rect.MakeXYWH(rim_x - lug_w * 0.5, float(g["hinge_y"]) - lug_h * 0.5, lug_w, lug_h),
            lug_r, lug_r,
        )
        canvas.drawRRect(rr_lug, p_lug)


__all__ = ["_build_aviator_lens_path", "_draw_glasses", "_draw_lens_glass_effect"]
