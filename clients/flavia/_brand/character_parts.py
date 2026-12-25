"""
Flávia Ceccato — Client-Specific Character Overlay Layers.

Renders Flávia's signature visual details that go beyond global engine presets:
- Soft rosy cheek blush (`flavia_face_makeup`)
- Soft wavy chestnut hair curls framing the face and shoulders (`flavia_wavy_hair`)
- Open black blazer inner plum/violet scalloped-lace V-neck top (`flavia_plum_lace_vneck`)
"""

import math
from typing import Tuple

import skia

from engine.characters import CharacterLayerContext, register_character_layer
from engine.characters._geom_math import _bezier_pts
from engine.characters.two_d._hair_front import _yaw_deform_hair_poly
from engine.characters.two_d._prim_torso import get_neck_specs
from engine.core.surface import _parse_color


def _clamp_u8(val: float) -> int:
    return max(0, min(255, int(round(val))))


def _shade(rgb: Tuple[int, int, int], mul: float, add: float = 0.0) -> Tuple[int, int, int]:
    return (
        _clamp_u8(rgb[0] * mul + add),
        _clamp_u8(rgb[1] * mul + add),
        _clamp_u8(rgb[2] * mul + add),
    )


def _draw_flavia_face_makeup(ctx: CharacterLayerContext) -> None:
    """Draws soft rosy cheek blush anchored to 3D zygomatic facial volume."""
    if ctx.is_back or ctx.canvas is None:
        return
    canvas = ctx.canvas
    w = float(ctx.width * ctx.sc)
    h = float(ctx.height * ctx.sc)
    if w <= 2.0 or h <= 2.0:
        return

    eff_a = max(0.0, min(1.0, ctx.opacity / 255.0))
    yaw = max(-1.0, min(1.0, float(ctx.yaw)))
    yaw_rad = yaw * 0.48
    y_cos, y_sin = math.cos(yaw_rad), math.sin(yaw_rad)
    cx = float(ctx.cx)
    cy = float(ctx.cy)

    # 1. Soft rosy-peach cheek blush anchored to exact 3D zygomatic ellipsoid (`z_cheek = 0.275 * w`)
    cheek_y = cy + h * 0.105
    cheek_dx = w * 0.235
    blush_base_r = max(2.0, w * 0.140)
    blush_rgb = (224, 118, 118)
    for side in (-1.0, 1.0):
        bx = cx + side * cheek_dx * y_cos + (w * 0.275) * y_sin
        dist_scale = max(0.38, min(1.06, y_cos - side * 0.34 * yaw))
        rx = blush_base_r * dist_scale
        ry = blush_base_r * 0.68
        bl_a = _clamp_u8(54 * eff_a * (0.55 + 0.45 * dist_scale))
        grad = skia.GradientShader.MakeRadial(
            center=(0.0, 0.0),
            radius=float(max(1.0, rx)),
            colors=[
                _parse_color((*blush_rgb, bl_a)),
                _parse_color((*blush_rgb, 0)),
            ],
            positions=[0.0, 1.0],
        )
        canvas.save()
        canvas.translate(float(bx), float(cheek_y))
        canvas.scale(1.0, float(ry / max(1.0, rx)))
        canvas.drawCircle(0.0, 0.0, float(rx), skia.Paint(Shader=grad, AntiAlias=True))
        canvas.restore()


def _build_flavia_wavy_silhouette(
    cx: float,
    hw: float,
    hh: float,
    ht: float,
    head_yaw: float,
) -> skia.Path:
    """Constructs Flávia's unified cascading wavy-hair silhouette falling past collarbones onto chest with 3D yaw."""
    apex = (cx + 0.03 * hw, ht - max(2.2, hh * 0.026))
    # 4 smooth rhythmic wave crests down each side (temple -> cheek -> collarbone -> upper chest) -> tapered curl tips
    ear_l, ear_r = (cx - 0.606 * hw, ht + hh * 0.48), (cx + 0.612 * hw, ht + hh * 0.48)
    tuck1_l, tuck1_r = (cx - 0.556 * hw, ht + hh * 0.70), (cx + 0.560 * hw, ht + hh * 0.70)
    crest2_l, crest2_r = (cx - 0.616 * hw, ht + hh * 0.86), (cx + 0.618 * hw, ht + hh * 0.86)
    tuck2_l, tuck2_r = (cx - 0.550 * hw, ht + hh * 1.01), (cx + 0.554 * hw, ht + hh * 1.01)
    crest3_l, crest3_r = (cx - 0.602 * hw, ht + hh * 1.15), (cx + 0.604 * hw, ht + hh * 1.15)
    tuck3_l, tuck3_r = (cx - 0.526 * hw, ht + hh * 1.27), (cx + 0.530 * hw, ht + hh * 1.27)
    crest4_l, crest4_r = (cx - 0.562 * hw, ht + hh * 1.37), (cx + 0.564 * hw, ht + hh * 1.37)
    tip_l, tip_r = (cx - 0.415 * hw, ht + hh * 1.49), (cx + 0.415 * hw, ht + hh * 1.49)
    tip_in_l, tip_in_r = (cx - 0.308 * hw, ht + hh * 1.40), (cx + 0.308 * hw, ht + hh * 1.40)

    outer_l = (
        _bezier_pts(apex, (cx - 0.31 * hw, apex[1] + hh * 0.004), (cx - 0.588 * hw, ht + hh * 0.21), ear_l, steps=28)[:-1]
        + _bezier_pts(ear_l, (cx - 0.620 * hw, ht + hh * 0.60), (cx - 0.582 * hw, ht + hh * 0.66), tuck1_l, steps=18)[:-1]
        + _bezier_pts(tuck1_l, (cx - 0.545 * hw, ht + hh * 0.76), (cx - 0.616 * hw, ht + hh * 0.80), crest2_l, steps=16)[:-1]
        + _bezier_pts(crest2_l, (cx - 0.616 * hw, ht + hh * 0.92), (cx - 0.558 * hw, ht + hh * 0.95), tuck2_l, steps=16)[:-1]
        + _bezier_pts(tuck2_l, (cx - 0.542 * hw, ht + hh * 1.07), (cx - 0.608 * hw, ht + hh * 1.10), crest3_l, steps=16)[:-1]
        + _bezier_pts(crest3_l, (cx - 0.594 * hw, ht + hh * 1.21), (cx - 0.538 * hw, ht + hh * 1.23), tuck3_l, steps=16)[:-1]
        + _bezier_pts(tuck3_l, (cx - 0.520 * hw, ht + hh * 1.31), (cx - 0.572 * hw, ht + hh * 1.33), crest4_l, steps=16)[:-1]
        + _bezier_pts(crest4_l, (cx - 0.546 * hw, ht + hh * 1.43), (cx - 0.482 * hw, ht + hh * 1.475), tip_l, steps=16)
    )
    outer_r = (
        _bezier_pts(apex, (cx + 0.34 * hw, apex[1] + hh * 0.010), (cx + 0.594 * hw, ht + hh * 0.21), ear_r, steps=28)[:-1]
        + _bezier_pts(ear_r, (cx + 0.624 * hw, ht + hh * 0.60), (cx + 0.585 * hw, ht + hh * 0.66), tuck1_r, steps=18)[:-1]
        + _bezier_pts(tuck1_r, (cx + 0.548 * hw, ht + hh * 0.76), (cx + 0.618 * hw, ht + hh * 0.80), crest2_r, steps=16)[:-1]
        + _bezier_pts(crest2_r, (cx + 0.618 * hw, ht + hh * 0.92), (cx + 0.562 * hw, ht + hh * 0.95), tuck2_r, steps=16)[:-1]
        + _bezier_pts(tuck2_r, (cx + 0.545 * hw, ht + hh * 1.07), (cx + 0.610 * hw, ht + hh * 1.10), crest3_r, steps=16)[:-1]
        + _bezier_pts(crest3_r, (cx + 0.596 * hw, ht + hh * 1.21), (cx + 0.542 * hw, ht + hh * 1.23), tuck3_r, steps=16)[:-1]
        + _bezier_pts(tuck3_r, (cx + 0.522 * hw, ht + hh * 1.31), (cx + 0.574 * hw, ht + hh * 1.33), crest4_r, steps=16)[:-1]
        + _bezier_pts(crest4_r, (cx + 0.548 * hw, ht + hh * 1.43), (cx + 0.482 * hw, ht + hh * 1.475), tip_r, steps=16)
    )
    tip_l_rnd = _bezier_pts(tip_l, (cx - 0.378 * hw, ht + hh * 1.495), (cx - 0.328 * hw, ht + hh * 1.455), tip_in_l, steps=18)
    tip_r_rnd = _bezier_pts(tip_in_r, (cx + 0.328 * hw, ht + hh * 1.455), (cx + 0.378 * hw, ht + hh * 1.495), tip_r, steps=18)

    p_part = (cx - 0.14 * hw, ht + hh * 0.205)
    cheek_l = (cx - 0.396 * hw, ht + hh * 0.44)
    cheek_r = (cx + 0.402 * hw, ht + hh * 0.44)
    jaw_l = (cx - 0.372 * hw, ht + hh * 0.76)
    jaw_r = (cx + 0.372 * hw, ht + hh * 0.76)
    neck_l = (cx - 0.328 * hw, ht + hh * 1.08)
    neck_r = (cx + 0.328 * hw, ht + hh * 1.08)
    chest_l = (cx - 0.354 * hw, ht + hh * 1.26)
    chest_r = (cx + 0.354 * hw, ht + hh * 1.26)

    inner = (
        _bezier_pts(tip_in_l, (cx - 0.304 * hw, ht + hh * 1.34), (cx - 0.348 * hw, ht + hh * 1.31), chest_l, steps=14)[:-1]
        + _bezier_pts(chest_l, (cx - 0.358 * hw, ht + hh * 1.20), (cx - 0.326 * hw, ht + hh * 1.14), neck_l, steps=14)[:-1]
        + _bezier_pts(neck_l, (cx - 0.336 * hw, ht + hh * 0.96), (cx - 0.362 * hw, ht + hh * 0.86), jaw_l, steps=16)[:-1]
        + _bezier_pts(jaw_l, (cx - 0.388 * hw, ht + hh * 0.65), (cx - 0.398 * hw, ht + hh * 0.54), cheek_l, steps=18)[:-1]
        + _bezier_pts(cheek_l, (cx - 0.365 * hw, ht + hh * 0.29), (cx - 0.270 * hw, ht + hh * 0.212), p_part, steps=22)[:-1]
        + _bezier_pts(p_part, (cx + 0.04 * hw, ht + hh * 0.202), (cx + 0.33 * hw, ht + hh * 0.236), cheek_r, steps=26)[:-1]
        + _bezier_pts(cheek_r, (cx + 0.398 * hw, ht + hh * 0.54), (cx + 0.388 * hw, ht + hh * 0.65), jaw_r, steps=18)[:-1]
        + _bezier_pts(jaw_r, (cx + 0.362 * hw, ht + hh * 0.86), (cx + 0.336 * hw, ht + hh * 0.96), neck_r, steps=16)[:-1]
        + _bezier_pts(neck_r, (cx + 0.326 * hw, ht + hh * 1.14), (cx + 0.358 * hw, ht + hh * 1.20), chest_r, steps=14)[:-1]
        + _bezier_pts(chest_r, (cx + 0.348 * hw, ht + hh * 1.31), (cx + 0.304 * hw, ht + hh * 1.34), tip_in_r, steps=14)
    )

    full_poly = outer_l + tip_l_rnd[1:] + inner[1:] + tip_r_rnd[1:] + outer_r[::-1]
    in_s = len(outer_l) + len(tip_l_rnd) - 1
    in_e = len(full_poly) - (len(outer_r) + len(tip_r_rnd) - 1)
    deformed = _yaw_deform_hair_poly(
        full_poly, cx, hw, head_yaw, inner_start=in_s, inner_end=in_e,
        z_depth_scale=0.35, head_top=ht, hh=hh, is_long=True,
    )

    path = skia.Path()
    path.moveTo(float(deformed[0][0]), float(deformed[0][1]))
    for px, py in deformed[1:]:
        path.lineTo(float(px), float(py))
    path.close()
    return path


def _draw_flavia_wavy_hair(ctx: CharacterLayerContext) -> None:
    """Renders Flávia's cascading chestnut-brown wavy locks cleanly in one uniform base color."""
    if ctx.is_back or ctx.canvas is None:
        return
    canvas = ctx.canvas
    hw = float(ctx.width * ctx.sc)
    hh = float(ctx.height * ctx.sc)
    if hw <= 2.0 or hh <= 2.0:
        return

    eff_a = max(0.0, min(1.0, ctx.opacity / 255.0))
    yaw = max(-1.0, min(1.0, float(ctx.yaw)))
    cx = float(ctx.cx)
    cy = float(ctx.cy)
    head_top = cy - hh * 0.5
    hair_rgb = ctx.config.get_hair_rgb()

    hair_path = _build_flavia_wavy_silhouette(cx, hw, hh, head_top, yaw)

    if getattr(ctx.config, "enable_25d", True):
        yaw = max(-1.0, min(1.0, float(ctx.yaw)))
        cx_clip = float(cx) + yaw * float(hw) * 0.025
        clip_w = float(hw) * 0.90 * (1.0 - 0.050 * (yaw ** 2))
        canvas.save()
        canvas.clipRect(skia.Rect.MakeXYWH(
            cx_clip - clip_w * 0.5, float(head_top + hh * 0.08),
            clip_w, float(hh * 0.40),
        ))
        canvas.translate(0.0, float(max(0.8, hh * 0.011)))
        canvas.drawPath(
            hair_path,
            skia.Paint(
                Color=skia.ColorSetARGB(_clamp_u8(28 * eff_a), 35, 18, 8),
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(max(0.8, hh * 0.010))),
                AntiAlias=True,
            ),
        )
        canvas.restore()

        # Subtle soft contact shadow under chest-draping curls over blazer lapels / shoulders
        canvas.save()
        canvas.clipRect(skia.Rect.MakeXYWH(
            float(cx - hw * 0.80), float(head_top + hh * 0.92),
            float(hw * 1.60), float(hh * 0.68),
        ))
        canvas.translate(float(max(0.6, hw * 0.008)), float(max(1.0, hh * 0.012)))
        canvas.drawPath(
            hair_path,
            skia.Paint(
                Color=skia.ColorSetARGB(_clamp_u8(34 * eff_a), 14, 10, 12),
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(max(1.0, hh * 0.014))),
                AntiAlias=True,
            ),
        )
        canvas.restore()

    solid_paint = skia.Paint(
        Color=_parse_color((*hair_rgb, _clamp_u8(255 * eff_a))),
        Style=skia.Paint.kFill_Style,
        AntiAlias=True,
    )
    canvas.drawPath(hair_path, solid_paint)


def _eval_quad_pt(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    t: float,
) -> Tuple[float, float]:
    """Evaluates a 2D quadratic Bezier curve at parameter t in [0, 1]."""
    u = 1.0 - t
    return (
        u * u * p0[0] + 2.0 * u * t * p1[0] + t * t * p2[0],
        u * u * p0[1] + 2.0 * u * t * p1[1] + t * t * p2[1],
    )


def _sample_v_scallop_arcs(
    pts: Tuple[Tuple[float, float], ...],
    arch_ratio: float = 0.56,
):
    """Computes chord segments, outward normals, and scalloped Bezier controls along an open polyline."""
    arcs = []
    for idx in range(len(pts) - 1):
        ax, ay = pts[idx]
        cx, cy = pts[idx + 1]
        dx = cx - ax
        dy = cy - ay
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-4:
            continue
        # Left-to-right curves have dx > 0, so (dy, -dx) always points upward into skin
        nx, ny = dy / seg_len, -dx / seg_len
        arch_h = seg_len * arch_ratio
        mx, my = (ax + cx) * 0.5, (ay + cy) * 0.5
        ctrl = (mx + nx * arch_h, my + ny * arch_h)
        arcs.append(((ax, ay), ctrl, (cx, cy), (nx, ny), seg_len, arch_h))
    return arcs


def _draw_flavia_plum_lace_vneck(ctx: CharacterLayerContext) -> None:
    """
    Replaces the suit's white inner shirt V-opening with Flávia's signature
    open black blazer over a realistic tailored plum silk-crepe & scalloped-lace V-neck top.
    """
    if ctx.is_back or ctx.canvas is None:
        return
    canvas = ctx.canvas
    tw = float(ctx.width * ctx.sc)
    th = float(ctx.height * ctx.sc)
    if tw <= 2.0 or th <= 2.0:
        return

    cfg = ctx.config
    bp = cfg.get_body_params()
    sf_est = tw / (0.58 * max(1e-4, bp.get("torso_w", 1.0)))
    _, _, neck_cur_w, _, _ = get_neck_specs(sf_est, cfg)

    itx = float(ctx.cx)
    top_y = float(ctx.cy) - th * 0.5
    v_h = th * 0.48
    button_y = top_y + v_h
    gorge_w = max(5.0, float(neck_cur_w) * 0.62)
    top_pad = max(2.0, th * 0.025) if ctx.is_3d_atlas else 0.0

    suit_rgb = tuple(cfg.shirt_color[:3])
    suit_dark = _shade(suit_rgb, 0.72)
    skin_neck = cfg.get_neck_color()
    skin_lit = cfg.get_skin()

    plum_hi = (164, 74, 188)
    plum_mid = (124, 42, 146)
    plum_deep = (74, 20, 96)
    plum_trim = (184, 98, 206)
    plum_shadow = (52, 12, 68)

    # Clip strictly inside the blazer's V-opening and feather seamlessly across top_y into PuppetNeck
    seam_over = max(top_pad, max(3.2, th * 0.028))
    v_top = top_y - seam_over
    y_cover = top_y - max(0.6, th * 0.005)
    top_w = gorge_w * 0.92
    v_path = skia.Path()
    v_path.moveTo(itx - top_w, v_top)
    v_path.lineTo(itx + top_w, v_top)
    v_path.lineTo(itx + gorge_w, y_cover)
    v_path.lineTo(itx, button_y - th * 0.002)
    v_path.lineTo(itx - gorge_w, y_cover)
    v_path.close()

    canvas.save()
    canvas.clipPath(v_path, doAntiAlias=True)

    # Feathered vertical skin gradient: alpha 0 at v_top -> opaque before top_y (no extra shadows)
    grad_end = top_y + v_h * 0.58
    t_solid = max(0.02, min(0.18, (y_cover - v_top) / max(1.0, grad_end - v_top)))
    skin_grad = skia.GradientShader.MakeLinear(
        points=[skia.Point(itx, v_top), skia.Point(itx, grad_end)],
        colors=[
            _parse_color((*skin_neck, 0)),
            _parse_color((*skin_neck, 132)),
            _parse_color((*skin_neck, 255)),
            _parse_color((*skin_lit, 255)),
        ],
        positions=[0.0, t_solid * 0.5, t_solid, 1.0],
    )
    canvas.drawPath(v_path, skia.Paint(Shader=skin_grad, AntiAlias=True))

    # Sample exact refined executive V-neckline spline left -> apex -> right
    lace_top_y = top_y + th * 0.068
    lace_v_y = top_y + th * 0.198
    n_side = 5
    p_l0 = (itx - gorge_w * 1.12, lace_top_y)
    p_l1 = (itx - gorge_w * 0.42, lace_v_y - th * 0.016)
    p_apex = (itx, lace_v_y)
    p_r1 = (itx + gorge_w * 0.42, lace_v_y - th * 0.016)
    p_r0 = (itx + gorge_w * 1.12, lace_top_y)

    v_spine_pts = [_eval_quad_pt(p_l0, p_l1, p_apex, i / float(n_side)) for i in range(n_side)]
    v_spine_pts.extend(_eval_quad_pt(p_apex, p_r1, p_r0, i / float(n_side)) for i in range(n_side + 1))
    scallop_arcs = _sample_v_scallop_arcs(tuple(v_spine_pts), arch_ratio=0.52)

    lace_rim_path = skia.Path()
    lace_path = skia.Path()
    if scallop_arcs:
        lace_rim_path.moveTo(*scallop_arcs[0][0])
        lace_path.moveTo(*scallop_arcs[0][0])
        for _, ctrl, end_pt, _, _, _ in scallop_arcs:
            lace_rim_path.quadTo(ctrl[0], ctrl[1], end_pt[0], end_pt[1])
            lace_path.quadTo(ctrl[0], ctrl[1], end_pt[0], end_pt[1])
    else:
        lace_rim_path.moveTo(*p_l0)
        lace_rim_path.lineTo(*p_apex)
        lace_rim_path.lineTo(*p_r0)
        lace_path.moveTo(*p_l0)
        lace_path.lineTo(*p_apex)
        lace_path.lineTo(*p_r0)

    lace_path.lineTo(itx + gorge_w * 1.12, button_y + th * 0.04)
    lace_path.lineTo(itx - gorge_w * 1.12, button_y + th * 0.04)
    lace_path.close()

    # Soft cast shadow where the lace edge rests against collarbone/chest skin
    canvas.save()
    canvas.translate(0.0, max(0.8, th * 0.008))
    canvas.drawPath(
        lace_rim_path,
        skia.Paint(
            Color=_parse_color((*_shade(skin_lit, 0.78), 85)),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(1.4, tw * 0.012),
            StrokeCap=skia.Paint.kRound_Cap,
            AntiAlias=True,
        ),
    )
    canvas.restore()

    # Tailored plum bodice base (3D cylindrical chest sheen + deep tucked shadow below)
    lace_grad = skia.GradientShader.MakeLinear(
        points=[skia.Point(itx, lace_top_y), skia.Point(itx, button_y)],
        colors=[_parse_color((*plum_hi, 255)), _parse_color((*plum_mid, 255)), _parse_color((*plum_deep, 255))],
        positions=[0.0, 0.42, 1.0],
    )
    canvas.drawPath(lace_path, skia.Paint(Shader=lace_grad, AntiAlias=True))

    # Interior tailoring: curved 3D bust volume, vertical fabric drape folds, and fused lace collar band
    canvas.save()
    canvas.clipPath(lace_path, doAntiAlias=True)

    # Horizontal bust roll-off so chest center catches soft light while sides tuck into coat
    cyl_grad = skia.GradientShader.MakeLinear(
        points=[skia.Point(itx - gorge_w, lace_v_y), skia.Point(itx + gorge_w, lace_v_y)],
        colors=[
            _parse_color((*plum_shadow, 115)),
            _parse_color((*plum_hi, 42)),
            _parse_color((*plum_shadow, 115)),
        ],
        positions=[0.0, 0.5, 1.0],
    )
    canvas.drawRect(
        skia.Rect.MakeXYWH(itx - gorge_w * 1.2, lace_top_y - th * 0.04, gorge_w * 2.4, button_y - lace_top_y + th * 0.08),
        skia.Paint(Shader=cyl_grad, AntiAlias=True),
    )

    # Soft central sternum pleat & tailored drape shadows descending toward blazer button
    drape_hi_p = skia.Paint(
        Color=_parse_color((208, 128, 224, 34)),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=max(1.2, tw * 0.014),
        StrokeCap=skia.Paint.kRound_Cap,
        AntiAlias=True,
    )
    drape_lo_p = skia.Paint(
        Color=_parse_color((*plum_shadow, 46)),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=max(1.0, tw * 0.011),
        StrokeCap=skia.Paint.kRound_Cap,
        AntiAlias=True,
    )
    band_h = max(3.2, th * 0.042)
    for side in (-1.0, 1.0):
        fold_x = itx + side * gorge_w * 0.18
        fold = skia.Path()
        fold.moveTo(fold_x * 0.999 + itx * 0.001, lace_v_y + band_h * 0.90)
        fold.quadTo(
            itx + side * gorge_w * 0.12,
            (lace_v_y + button_y) * 0.54,
            itx + side * gorge_w * 0.03,
            button_y - th * 0.01,
        )
        canvas.drawPath(fold, drape_lo_p)
        hl_fold = skia.Path()
        hl_fold.moveTo(itx + side * gorge_w * 0.27, lace_v_y + band_h * 0.95)
        hl_fold.quadTo(
            itx + side * gorge_w * 0.19,
            (lace_v_y + button_y) * 0.56,
            itx + side * gorge_w * 0.07,
            button_y - th * 0.015,
        )
        canvas.drawPath(hl_fold, drape_hi_p)

    # Integrated Chantilly lace trim collar band tucked neatly along the V-seam (zero detached dots)
    sl0 = (p_l0[0], p_l0[1] + band_h)
    sl1 = (p_l1[0], p_l1[1] + band_h)
    sapex = (p_apex[0], p_apex[1] + band_h)
    sr1 = (p_r1[0], p_r1[1] + band_h)
    sr0 = (p_r0[0], p_r0[1] + band_h)

    # Sheer darker-plum lace ribbon region between scalloped rim and smooth lower satin seam
    lace_band = skia.Path(lace_rim_path)
    lace_band.lineTo(*sr0)
    lace_band.quadTo(sr1[0], sr1[1], sapex[0], sapex[1])
    lace_band.quadTo(sl1[0], sl1[1], sl0[0], sl0[1])
    lace_band.close()
    canvas.drawPath(lace_band, skia.Paint(Color=_parse_color((*plum_shadow, 68)), AntiAlias=True))

    # Fine crossed tulle/lace lattice weave clipped strictly inside the collar band
    canvas.save()
    canvas.clipPath(lace_band, doAntiAlias=True)
    mesh_p = skia.Paint(
        Color=_parse_color((206, 126, 226, 62)),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=max(0.55, tw * 0.0032),
        AntiAlias=True,
    )
    mesh_step = max(2.2, tw * 0.016)
    band_top = lace_top_y - th * 0.04
    band_bot = lace_v_y + band_h + th * 0.02
    span_h = band_bot - band_top
    xx = itx - gorge_w * 1.4 - span_h
    while xx <= itx + gorge_w * 1.4 + span_h:
        canvas.drawLine(float(xx), float(band_top), float(xx + span_h * 0.72), float(band_bot), mesh_p)
        canvas.drawLine(float(xx), float(band_bot), float(xx + span_h * 0.72), float(band_top), mesh_p)
        xx += mesh_step
    canvas.restore()

    # Smooth satin piping curve separating the lace collar band from the solid silk bodice
    seam_path = skia.Path()
    seam_path.moveTo(*sl0)
    seam_path.quadTo(sl1[0], sl1[1], sapex[0], sapex[1])
    seam_path.quadTo(sr1[0], sr1[1], sr0[0], sr0[1])
    canvas.drawPath(
        seam_path,
        skia.Paint(
            Color=_parse_color((*plum_trim, 140)),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(0.75, tw * 0.005),
            StrokeCap=skia.Paint.kRound_Cap,
            StrokeJoin=skia.Paint.kRound_Join,
            AntiAlias=True,
        ),
    )

    # Delicate embroidered inner floral arch & center stitch tucked neatly inside each scallop lobe
    arch_thread_p = skia.Paint(
        Color=_parse_color((216, 146, 234, 155)),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=max(0.65, tw * 0.0042),
        StrokeCap=skia.Paint.kRound_Cap,
        AntiAlias=True,
    )
    stitch_p = skia.Paint(Color=_parse_color((226, 166, 240, 170)), AntiAlias=True)
    for a_pt, ctrl_pt, c_pt, nrm, seg_len, arch_h in scallop_arcs:
        ia = (a_pt[0] - nrm[0] * (band_h * 0.20) + (c_pt[0] - a_pt[0]) * 0.16, a_pt[1] - nrm[1] * (band_h * 0.20) + (c_pt[1] - a_pt[1]) * 0.16)
        ic = (c_pt[0] - nrm[0] * (band_h * 0.20) - (c_pt[0] - a_pt[0]) * 0.16, c_pt[1] - nrm[1] * (band_h * 0.20) - (c_pt[1] - a_pt[1]) * 0.16)
        ictrl = (ctrl_pt[0] - nrm[0] * (arch_h * 0.28), ctrl_pt[1] - nrm[1] * (arch_h * 0.28))
        petal = skia.Path()
        petal.moveTo(*ia)
        petal.quadTo(ictrl[0], ictrl[1], ic[0], ic[1])
        canvas.drawPath(petal, arch_thread_p)
        sx = (a_pt[0] + c_pt[0]) * 0.5 + nrm[0] * (arch_h * 0.16)
        sy = (a_pt[1] + c_pt[1]) * 0.5 + nrm[1] * (arch_h * 0.16)
        canvas.drawCircle(float(sx), float(sy), max(0.55, tw * 0.0042), stitch_p)

    # Crisply stitched scalloped cord along the joined lace outer edge
    canvas.drawPath(
        lace_rim_path,
        skia.Paint(
            Color=_parse_color((*plum_trim, 232)),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(0.95, tw * 0.007),
            StrokeCap=skia.Paint.kRound_Cap,
            StrokeJoin=skia.Paint.kRound_Join,
            AntiAlias=True,
        ),
    )

    canvas.restore()  # release lace_path clip
    canvas.restore()  # release v_path clip

    # Crisp dark blazer lapel inner edge border over the V-opening
    edge_p = skia.Paint(
        Color=_parse_color((*suit_dark, 220)),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=max(1.1, tw * 0.0085),
        StrokeCap=skia.Paint.kRound_Cap,
        AntiAlias=True,
    )
    canvas.drawLine(float(itx - gorge_w), float(top_y), float(itx), float(button_y), edge_p)
    canvas.drawLine(float(itx + gorge_w), float(top_y), float(itx), float(button_y), edge_p)


register_character_layer("flavia_face_makeup", _draw_flavia_face_makeup)
register_character_layer("flavia_wavy_hair", _draw_flavia_wavy_hair)
register_character_layer("flavia_plum_lace_vneck", _draw_flavia_plum_lace_vneck)

__all__ = [
    "_draw_flavia_face_makeup",
    "_draw_flavia_plum_lace_vneck",
    "_draw_flavia_wavy_hair",
]
