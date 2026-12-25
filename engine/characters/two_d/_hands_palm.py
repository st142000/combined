"""
Stylized sculpted vector hand geometry, anatomical thumb sculpting, and palm shading.
"""

import math
from typing import Dict, Optional, Tuple
import skia

from engine.core.surface import _parse_color
from .._opts import clamp_u8 as _clamp_u8, shade_rgb as _shade_rgb
from ..types import HandPose


def _smoothstep01(t: float) -> float:
    """Hermite smoothstep clamped to [0, 1]."""
    c = max(0.0, min(1.0, t))
    return c * c * (3.0 - 2.0 * c)


def _resolve_thumb_sign(u1x: float, u1y: float, is_left: bool) -> float:
    """Determines whether `+n = (-u1y, u1x)` or `-n` points toward the anatomical thumb side without overhead snaps."""
    nx, ny = -u1y, u1x
    inward_x = 1.0 if is_left else -1.0
    cross_torso = (is_left and u1x > 0.15) or ((not is_left) and u1x < -0.15)
    # Abducted/raised gestures or cross-torso poses keep thumb oriented toward upper edge (-y)
    if (u1y > -0.35 and (abs(u1x) > 0.40 or abs(u1y) < 0.35)) or (cross_torso and u1y > -0.55):
        return 1.0 if ny <= 0.0 else -1.0
    # Resting nearly vertical OR overhead waves: keep thumb continuously medial
    return 1.0 if (nx * inward_x) >= 0.0 else -1.0


def _resolve_thumb_roll(u1x: float, u1y: float, is_left: bool) -> Tuple[float, float]:
    """Returns `(start_sign, roll_rad)` for continuous 2.5D forearm pronation/supination without 180-deg snaps."""
    nx, ny = -u1y, u1x
    inward_x = 1.0 if is_left else -1.0
    medial_sign = 1.0 if (nx * inward_x) >= 0.0 else -1.0
    upper_sign = 1.0 if ny <= 0.0 else -1.0
    if medial_sign == upper_sign:
        return medial_sign, 0.0
    # Smoothly roll across edge-on profile without binary jumps at u1y == -0.35 or cross_torso
    w_raise = _smoothstep01((u1y + 0.45) / 0.20)
    w_horiz = _smoothstep01((0.40 - abs(u1y)) / 0.16)
    w_cross = _smoothstep01((inward_x * u1x - 0.02) / 0.18)
    w_abduct = _smoothstep01((abs(u1x) - 0.18) / 0.36)
    t_turn = max(w_horiz, w_cross, w_abduct) * w_raise
    return medial_sign, t_turn * math.pi


def _hand_pt(
    wrist_px: Tuple[float, float], u1: Tuple[float, float], thumb_n: Tuple[float, float],
    r: float, f: float, s: float, roll_rad: float = 0.0, f_scale: float = 1.0, s_scale: float = 1.0,
) -> Tuple[float, float]:
    """Maps hand-local `(forward, thumb_side)` normalized coords to pixel space with monotonic 2.5D roll."""
    if f > 0.0 and f_scale != 1.0:
        f = f * f_scale
    if roll_rad > 1e-4:
        c = math.cos(roll_rad)
        s = s * c
    if s_scale != 1.0:
        s = s * s_scale
    return (
        wrist_px[0] + (f * u1[0] + s * thumb_n[0]) * r,
        wrist_px[1] + (f * u1[1] + s * thumb_n[1]) * r,
    )


_HAND_CUBICS = {
    HandPose.POINT: (
        (-0.34, 0.92),
        (
            # Organic thenar flare -> slim thumb shaft -> rounded pad tucked smoothly beside index base
            ((0.28, 0.95), (0.86, 1.12), (1.36, 1.16)),
            ((1.78, 1.18), (2.14, 1.10), (2.28, 0.94)),
            ((2.36, 0.85), (2.30, 0.72), (2.14, 0.68)),
            ((1.96, 0.65), (1.88, 0.66), (1.82, 0.68)),
            ((2.50, 0.65), (3.98, 0.50), (5.08, 0.34)),
            ((5.52, 0.26), (5.50, -0.02), (5.02, -0.08)),
            ((3.82, -0.14), (2.68, -0.16), (2.24, -0.28)),
            ((2.06, -0.80), (1.48, -1.04), (0.58, -0.96)),
            ((-0.04, -0.92), (-0.22, -0.92), (-0.34, -0.92)),
        ),
    ),
    HandPose.OPEN: (
        (-0.34, 0.89),
        (
            # Refined poised open palm: preserved thumb size + proportional longer fingers
            ((0.29, 0.94), (0.82, 1.13), (1.28, 1.21)),
            ((1.77, 1.28), (2.29, 1.44), (2.68, 1.34)),
            ((2.84, 1.26), (2.82, 1.06), (2.62, 0.96)),
            ((2.32, 0.86), (2.02, 0.76), (1.77, 0.73)),
            ((2.46, 0.71), (4.00, 0.59), (4.86, 0.34)),
            ((5.12, 0.22), (5.20, 0.04), (5.06, -0.14)),
            ((4.96, -0.28), (4.68, -0.48), (4.22, -0.64)),
            ((3.24, -0.88), (2.12, -0.98), (1.02, -0.94)),
            ((0.26, -0.91), (-0.11, -0.89), (-0.34, -0.89)),
        ),
    ),
    HandPose.PEACE: (
        (-0.34, 0.92),
        (
            # Folded thumb over curled ulnar fingers + splayed V of index & middle fingers
            ((0.28, 0.95), (0.86, 1.12), (1.36, 1.16)),
            ((1.78, 1.18), (2.14, 1.10), (2.28, 0.94)),
            ((2.36, 0.85), (2.30, 0.72), (2.14, 0.68)),
            ((1.96, 0.65), (1.88, 0.66), (1.82, 0.68)),
            ((2.50, 0.68), (3.92, 0.78), (4.94, 0.76)),
            ((5.36, 0.74), (5.38, 0.44), (4.92, 0.36)),
            ((3.92, 0.24), (2.92, 0.14), (2.60, 0.12)),
            ((2.98, 0.04), (4.06, -0.04), (5.10, -0.14)),
            ((5.54, -0.18), (5.52, -0.46), (5.04, -0.52)),
            ((3.96, -0.58), (2.78, -0.52), (2.24, -0.56)),
            ((2.06, -0.84), (1.48, -1.04), (0.58, -0.96)),
            ((-0.04, -0.92), (-0.22, -0.92), (-0.34, -0.92)),
        ),
    ),
    HandPose.PINCH: (
        (-0.34, 0.89),
        (
            # Opposed thumb & index tips meeting in an O-pinch + softly cascading ulnar fingers
            ((0.28, 0.93), (0.84, 1.12), (1.34, 1.20)),
            ((1.88, 1.26), (2.52, 1.22), (3.08, 1.00)),
            ((3.48, 0.84), (3.76, 0.66), (3.78, 0.48)),
            ((3.80, 0.34), (3.62, 0.26), (3.44, 0.22)),
            ((3.72, 0.20), (4.08, 0.10), (4.10, -0.08)),
            ((4.12, -0.26), (3.86, -0.52), (3.44, -0.68)),
            ((2.82, -0.88), (1.96, -0.96), (1.08, -0.94)),
            ((0.28, -0.91), (-0.10, -0.89), (-0.34, -0.89)),
        ),
    ),
    HandPose.GRIP: (
        (-0.34, 0.88),
        (
            # C-shaped opposed grip: arched thumb + half-flexed finger silhouette
            ((0.28, 0.92), (0.84, 1.10), (1.34, 1.16)),
            ((1.82, 1.20), (2.26, 1.16), (2.40, 0.98)),
            ((2.48, 0.88), (2.38, 0.74), (2.18, 0.68)),
            ((1.96, 0.64), (1.84, 0.64), (1.74, 0.64)),
            ((2.32, 0.62), (3.14, 0.50), (3.48, 0.28)),
            ((3.70, 0.12), (3.70, -0.18), (3.44, -0.44)),
            ((3.10, -0.74), (2.28, -0.94), (1.22, -0.92)),
            ((0.36, -0.90), (-0.10, -0.88), (-0.34, -0.88)),
        ),
    ),
    HandPose.THUMBS_UP: (
        (-0.34, 0.90),
        (
            # Upright extended thumb + compact curled four-finger fist
            ((0.32, 0.96), (0.98, 1.30), (1.46, 1.88)),
            ((1.72, 2.24), (1.84, 2.66), (2.04, 2.70)),
            ((2.24, 2.72), (2.30, 2.34), (2.22, 1.82)),
            ((2.16, 1.38), (2.06, 1.02), (1.92, 0.80)),
            ((2.32, 0.70), (2.68, 0.50), (2.78, 0.14)),
            ((2.86, -0.18), (2.74, -0.60), (2.38, -0.86)),
            ((1.86, -1.04), (0.92, -0.98), (0.18, -0.92)),
            ((-0.06, -0.90), (-0.22, -0.90), (-0.34, -0.90)),
        ),
    ),
    HandPose.RELAXED: (
        (-0.34, 0.88),
        (
            # Exact De Casteljau 9-cubic RELAXED geometry matching OPEN segment-by-segment
            ((0.28, 0.92), (0.82, 1.10), (1.30, 1.18)),
            ((1.78, 1.24), (2.28, 1.32), (2.58, 1.18)),
            ((2.76, 1.10), (2.76, 0.90), (2.54, 0.80)),
            ((2.26, 0.72), (1.98, 0.68), (1.76, 0.68)),
            ((2.38, 0.66), (3.88, 0.54), (4.74, 0.30)),
            ((4.94, 0.24), (5.04, 0.13), (5.00, 0.00)),
            ((4.96, -0.13), (4.78, -0.28), (4.48, -0.42)),
            ((3.66, -0.78), (2.52, -0.94), (1.22, -0.92)),
            ((0.34, -0.90), (-0.10, -0.88), (-0.34, -0.88)),
        ),
    ),
}

_THUMB_VOLUME_ANCHORS: Dict[HandPose, Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]] = {
    # (thenar_highlight_fs, web_shadow_fs, distal_pad_fs)
    HandPose.OPEN: ((1.08, 0.63), (1.80, 0.75), (2.52, 1.16)),
    HandPose.RELAXED: ((1.06, 0.62), (1.78, 0.72), (2.44, 0.98)),
    HandPose.POINT: ((1.06, 0.64), (1.78, 0.70), (2.06, 0.88)),
    HandPose.PEACE: ((1.06, 0.64), (1.78, 0.70), (2.06, 0.88)),
    HandPose.PINCH: ((1.08, 0.64), (1.92, 0.74), (3.32, 0.74)),
    HandPose.GRIP: ((1.06, 0.62), (1.78, 0.70), (2.16, 0.92)),
    HandPose.THUMBS_UP: ((1.04, 0.66), (1.74, 0.84), (1.98, 2.38)),
}


def _resolve_open_blend(hand_pose: HandPose, hand_open: Optional[float]) -> Optional[float]:
    """Returns continuous [0..1] RELAXED->OPEN blend weight when applicable, else None."""
    if hand_pose not in (HandPose.RELAXED, HandPose.OPEN):
        return None
    if hand_open is None:
        return 1.0 if hand_pose == HandPose.OPEN else 0.0
    return max(0.0, min(1.0, float(hand_open)))


def _lerp_pt2(a: Tuple[float, float], b: Tuple[float, float], t: float) -> Tuple[float, float]:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def _resolve_hand_scales(hand_pose: HandPose) -> Tuple[float, float]:
    """Returns calibrated `(f_scale, s_scale)` matching slimmer forearm/wrist widths cleanly."""
    if hand_pose in (
        HandPose.RELAXED,
        HandPose.OPEN,
        HandPose.POINT,
        HandPose.PINCH,
        HandPose.GRIP,
        HandPose.PEACE,
        HandPose.THUMBS_UP,
    ):
        return (0.88, 0.85)
    return (1.0, 0.90)


def _resolve_hand_f_scale(hand_pose: HandPose) -> float:
    """Returns calibrated forward hand-length multiplier preserving compact curled fists and wrist heels."""
    return _resolve_hand_scales(hand_pose)[0]


def _draw_thumb_shading(
    canvas: skia.Canvas,
    hand_path: skia.Path,
    wrist_px: Tuple[float, float],
    u1: Tuple[float, float],
    thumb_n: Tuple[float, float],
    r: float,
    hand_pose: HandPose,
    skin_color: Tuple[int, int, int],
    eff_a: float,
    roll_rad: float,
    hand_open: Optional[float] = None,
    f_scale: Optional[float] = None,
    s_scale: Optional[float] = None,
) -> None:
    """Sculpts subtle 3D thenar eminence, distal thumb pad highlight, and purlicue web AO inside `hand_path`."""
    if r < 2.2 or hand_pose not in _THUMB_VOLUME_ANCHORS:
        return
    def_f, def_s = _resolve_hand_scales(hand_pose)
    eff_f_sc = def_f if f_scale is None else float(f_scale)
    eff_s_sc = def_s if s_scale is None else float(s_scale)
    abs_c = abs(math.cos(roll_rad)) if roll_rad > 1e-4 else 1.0
    t_open = _resolve_open_blend(hand_pose, hand_open)
    if t_open is not None:
        a0, a1 = _THUMB_VOLUME_ANCHORS[HandPose.RELAXED], _THUMB_VOLUME_ANCHORS[HandPose.OPEN]
        thenar_fs = _lerp_pt2(a0[0], a1[0], t_open)
        web_fs = _lerp_pt2(a0[1], a1[1], t_open)
        pad_fs = _lerp_pt2(a0[2], a1[2], t_open)
    else:
        thenar_fs, web_fs, pad_fs = _THUMB_VOLUME_ANCHORS[hand_pose]
    sh_rgb = _shade_rgb(skin_color, 0.62)

    canvas.save()
    canvas.clipPath(hand_path, doAntiAlias=True)

    # 1. Soft thenar mound + distal thumb pad studio highlight
    hi_a = int(round(20 * eff_a * (0.4 + 0.6 * abs_c)))
    for (f_h, s_h), rad_m in ((thenar_fs, 0.62), (pad_fs, 0.34)):
        hx, hy = _hand_pt(wrist_px, u1, thumb_n, r, f_h, s_h, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc)
        hr = max(1.0, r * rad_m)
        canvas.drawCircle(
            float(hx), float(hy), float(hr),
            skia.Paint(
                Shader=skia.GradientShader.MakeRadial(
                    center=skia.Point(float(hx), float(hy)),
                    radius=float(hr),
                    colors=[_parse_color((255, 250, 244, hi_a)), _parse_color((255, 250, 244, 0))],
                    positions=[0.0, 1.0],
                ),
                AntiAlias=True,
            ),
        )

    # 2. Warm purlicue web cavity shadow where thumb meets index base
    wx_s, wy_s = _hand_pt(wrist_px, u1, thumb_n, r, web_fs[0] - 0.08, web_fs[1] - 0.04, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc)
    wr = max(1.0, r * 0.34)
    canvas.drawCircle(
        float(wx_s), float(wy_s), float(wr),
        skia.Paint(
            Shader=skia.GradientShader.MakeRadial(
                center=skia.Point(float(wx_s), float(wy_s)),
                radius=float(wr),
                colors=[_parse_color((*sh_rgb, int(round(28 * eff_a * (0.4 + 0.6 * abs_c))))), _parse_color((*sh_rgb, 0))],
                positions=[0.0, 1.0],
            ),
            AntiAlias=True,
        ),
    )
    canvas.restore()


def _draw_fist_thumb(
    canvas: skia.Canvas,
    wrist_px: Tuple[float, float],
    u1: Tuple[float, float],
    thumb_n: Tuple[float, float],
    r: float,
    skin_color: Tuple[int, int, int],
    stroke_col: Tuple[int, int, int],
    fade_a: float,
    roll_rad: float,
    s_scale: float = 1.0,
) -> None:
    """Draws a dimensional fist thumb wrapping smoothly from the thenar pad over curled fingers."""
    wrap_cubics = (
        ((1.78, 0.94), (1.88, 0.62), (1.86, 0.14)),
        ((1.84, -0.06), (1.58, -0.10), (1.44, 0.04)),
        ((1.34, 0.18), (1.26, 0.48), (1.10, 0.72)),
    )
    thumb_fill = skia.Path()
    thumb_fill.moveTo(*_hand_pt(wrist_px, u1, thumb_n, r, 0.96, 1.00, roll_rad=roll_rad, s_scale=s_scale))
    thumb_fill.cubicTo(
        *_hand_pt(wrist_px, u1, thumb_n, r, 1.28, 1.03, roll_rad=roll_rad, s_scale=s_scale),
        *_hand_pt(wrist_px, u1, thumb_n, r, 1.44, 1.02, roll_rad=roll_rad, s_scale=s_scale),
        *_hand_pt(wrist_px, u1, thumb_n, r, 1.54, 1.01, roll_rad=roll_rad, s_scale=s_scale),
    )
    for c1, c2, end in wrap_cubics:
        thumb_fill.cubicTo(
            *_hand_pt(wrist_px, u1, thumb_n, r, *c1, roll_rad=roll_rad, s_scale=s_scale),
            *_hand_pt(wrist_px, u1, thumb_n, r, *c2, roll_rad=roll_rad, s_scale=s_scale),
            *_hand_pt(wrist_px, u1, thumb_n, r, *end, roll_rad=roll_rad, s_scale=s_scale),
        )
    thumb_fill.close()

    # Soft cast shadow beneath the distal thumb edge onto the curled index/middle fingers
    canvas.save()
    canvas.translate(float(u1[0] * r * (-0.07)), float(u1[1] * r * (-0.07)))
    canvas.drawPath(
        thumb_fill,
        skia.Paint(
            Color=_parse_color((42, 18, 6, int(round(34 * fade_a)))),
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.5, r * 0.09)),
            AntiAlias=True,
        ),
    )
    canvas.restore()

    # Seamless skin fill + subtle relief highlight on thumb shaft
    canvas.drawPath(thumb_fill, skia.Paint(Color=_parse_color(skin_color, fade_a), AntiAlias=True))
    hx, hy = _hand_pt(wrist_px, u1, thumb_n, r, 1.64, 0.34, roll_rad=roll_rad, s_scale=s_scale)
    hr = max(1.0, r * 0.38)
    canvas.save()
    canvas.clipPath(thumb_fill, doAntiAlias=True)
    canvas.drawCircle(
        float(hx), float(hy), float(hr),
        skia.Paint(
            Shader=skia.GradientShader.MakeRadial(
                center=skia.Point(float(hx), float(hy)),
                radius=float(hr),
                colors=[_parse_color((255, 250, 244, int(round(20 * fade_a)))), _parse_color((255, 250, 244, 0))],
                positions=[0.0, 1.0],
            ),
            AntiAlias=True,
        ),
    )
    canvas.restore()

    # Crisp open-ended contour around ONLY the wrapping thumb edge (tapered seamlessly at thenar root)
    p_start = _hand_pt(wrist_px, u1, thumb_n, r, 1.54, 1.01, roll_rad=roll_rad, s_scale=s_scale)
    p_end = _hand_pt(wrist_px, u1, thumb_n, r, 1.10, 0.72, roll_rad=roll_rad, s_scale=s_scale)
    thumb_edge = skia.Path()
    thumb_edge.moveTo(*p_start)
    for c1, c2, end in wrap_cubics:
        thumb_edge.cubicTo(
            *_hand_pt(wrist_px, u1, thumb_n, r, *c1, roll_rad=roll_rad, s_scale=s_scale),
            *_hand_pt(wrist_px, u1, thumb_n, r, *c2, roll_rad=roll_rad, s_scale=s_scale),
            *_hand_pt(wrist_px, u1, thumb_n, r, *end, roll_rad=roll_rad, s_scale=s_scale),
        )
    p_tip = _hand_pt(wrist_px, u1, thumb_n, r, 1.64, -0.04, roll_rad=roll_rad, s_scale=s_scale)
    edge_grad = skia.GradientShader.MakeLinear(
        points=[skia.Point(*p_tip), skia.Point(*p_end)],
        colors=[_parse_color(stroke_col, fade_a * 0.50), _parse_color(stroke_col, fade_a * 0.14)],
        positions=[0.35, 1.0],
    )
    canvas.drawPath(
        thumb_edge,
        skia.Paint(
            Shader=edge_grad,
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(0.55, r * 0.078),
            StrokeCap=skia.Paint.kRound_Cap,
            AntiAlias=True,
        ),
    )
    if r >= 4.0:
        ip_p = skia.Path()
        ip_p.moveTo(*_hand_pt(wrist_px, u1, thumb_n, r, 1.76, 0.38, roll_rad=roll_rad, s_scale=s_scale))
        ip_p.quadTo(
            *_hand_pt(wrist_px, u1, thumb_n, r, 1.62, 0.34, roll_rad=roll_rad, s_scale=s_scale),
            *_hand_pt(wrist_px, u1, thumb_n, r, 1.48, 0.38, roll_rad=roll_rad, s_scale=s_scale),
        )
        canvas.drawPath(ip_p, skia.Paint(
            Color=_parse_color(stroke_col, fade_a * 0.24),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(0.45, r * 0.052),
            StrokeCap=skia.Paint.kRound_Cap,
            AntiAlias=True,
        ))


def _draw_hand_detail_strokes(
    canvas: skia.Canvas, wrist_px: Tuple[float, float], u1: Tuple[float, float], thumb_n: Tuple[float, float],
    r: float, hand_pose: HandPose, skin_color: Tuple[int, int, int], stroke_col: Tuple[int, int, int],
    base_alpha: float, roll_rad: float = 0.0, is_back: bool = False, hand_open: Optional[float] = None,
    f_scale: Optional[float] = None, s_scale: Optional[float] = None,
) -> None:
    """Adds subtle inter-finger separation grooves and fist thumb shading."""
    palm_vis = abs(math.cos(roll_rad)) if roll_rad > 1e-4 else 1.0
    if r < 2.5 or hand_pose == HandPose.THINKING or palm_vis < 0.25 or is_back:
        return
    def_f, def_s = _resolve_hand_scales(hand_pose)
    eff_f_sc = def_f if f_scale is None else float(f_scale)
    eff_s_sc = def_s if s_scale is None else float(s_scale)
    fade_a = base_alpha * palm_vis
    detail_paint = skia.Paint(
        Color=_parse_color(stroke_col, fade_a * 0.48),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=max(0.55, r * 0.082),
        StrokeCap=skia.Paint.kRound_Cap,
        AntiAlias=True,
    )
    if hand_pose in (HandPose.OPEN, HandPose.RELAXED):
        t_open = _resolve_open_blend(hand_pose, hand_open) or 0.0

        # Clean inter-finger separation grooves interpolated smoothly across RELAXED -> OPEN
        g_relax = (((2.92, 0.14), (3.92, 0.14), (4.62, 0.08)), ((2.82, -0.22), (3.76, -0.24), (4.42, -0.30)))
        g_open = (((2.98, 0.17), (4.06, 0.18), (4.76, 0.14)), ((2.88, -0.19), (3.92, -0.21), (4.58, -0.26)))
        for ga, gb in zip(g_relax, g_open):
            pa, pb, pc = _lerp_pt2(ga[0], gb[0], t_open), _lerp_pt2(ga[1], gb[1], t_open), _lerp_pt2(ga[2], gb[2], t_open)
            gp = skia.Path()
            gp.moveTo(*_hand_pt(wrist_px, u1, thumb_n, r, *pa, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc))
            gp.quadTo(*_hand_pt(wrist_px, u1, thumb_n, r, *pb, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc), *_hand_pt(wrist_px, u1, thumb_n, r, *pc, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc))
            canvas.drawPath(gp, detail_paint)
        if t_open > 0.03:
            g3_paint = skia.Paint(
                Color=_parse_color(stroke_col, fade_a * 0.48 * t_open),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(0.55, r * 0.082),
                StrokeCap=skia.Paint.kRound_Cap,
                AntiAlias=True,
            )
            g3 = skia.Path()
            g3.moveTo(*_hand_pt(wrist_px, u1, thumb_n, r, 2.74, -0.49, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc))
            g3.quadTo(*_hand_pt(wrist_px, u1, thumb_n, r, 3.54, -0.53, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc), *_hand_pt(wrist_px, u1, thumb_n, r, 4.12, -0.57, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc))
            canvas.drawPath(g3, g3_paint)
    elif hand_pose == HandPose.POINT:
        for p_a, p_b in (((2.05, -0.34), (1.35, -0.32)), ((1.92, -0.62), (1.28, -0.60))):
            gp = skia.Path()
            gp.moveTo(*_hand_pt(wrist_px, u1, thumb_n, r, *p_a, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc))
            gp.lineTo(*_hand_pt(wrist_px, u1, thumb_n, r, *p_b, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc))
            canvas.drawPath(gp, detail_paint)
    elif hand_pose == HandPose.PEACE:
        for p_a, p_b in (((2.02, -0.58), (1.32, -0.56)), ((1.92, -0.78), (1.30, -0.76))):
            gp = skia.Path()
            gp.moveTo(*_hand_pt(wrist_px, u1, thumb_n, r, *p_a, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc))
            gp.lineTo(*_hand_pt(wrist_px, u1, thumb_n, r, *p_b, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc))
            canvas.drawPath(gp, detail_paint)
    elif hand_pose == HandPose.PINCH:
        pinch_arc = skia.Path()
        pinch_arc.moveTo(*_hand_pt(wrist_px, u1, thumb_n, r, 3.44, 0.22, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc))
        pinch_arc.quadTo(
            *_hand_pt(wrist_px, u1, thumb_n, r, 2.86, 0.28, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc),
            *_hand_pt(wrist_px, u1, thumb_n, r, 2.48, 0.46, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc),
        )
        canvas.drawPath(pinch_arc, detail_paint)
        for p_a, p_b in (((3.28, -0.18), (2.46, -0.18)), ((3.02, -0.50), (2.28, -0.50))):
            gp = skia.Path()
            gp.moveTo(*_hand_pt(wrist_px, u1, thumb_n, r, *p_a, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc))
            gp.lineTo(*_hand_pt(wrist_px, u1, thumb_n, r, *p_b, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc))
            canvas.drawPath(gp, detail_paint)
    elif hand_pose == HandPose.GRIP:
        for p_a, p_b in (((3.12, 0.14), (2.20, 0.12)), ((3.04, -0.26), (2.14, -0.26)), ((2.74, -0.58), (1.98, -0.58))):
            gp = skia.Path()
            gp.moveTo(*_hand_pt(wrist_px, u1, thumb_n, r, *p_a, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc))
            gp.lineTo(*_hand_pt(wrist_px, u1, thumb_n, r, *p_b, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc))
            canvas.drawPath(gp, detail_paint)
    elif hand_pose == HandPose.THUMBS_UP:
        for p_a, p_b in (((2.46, 0.24), (1.76, 0.22)), ((2.44, -0.18), (1.76, -0.18)), ((2.22, -0.54), (1.64, -0.54))):
            gp = skia.Path()
            gp.moveTo(*_hand_pt(wrist_px, u1, thumb_n, r, *p_a, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc))
            gp.lineTo(*_hand_pt(wrist_px, u1, thumb_n, r, *p_b, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc))
            canvas.drawPath(gp, detail_paint)
    elif hand_pose == HandPose.FIST:
        for p_a, p_b in (((2.38, 0.15), (1.72, 0.12)), ((2.32, -0.30), (1.68, -0.30))):
            gp = skia.Path()
            gp.moveTo(*_hand_pt(wrist_px, u1, thumb_n, r, *p_a, roll_rad=roll_rad, s_scale=eff_s_sc))
            gp.lineTo(*_hand_pt(wrist_px, u1, thumb_n, r, *p_b, roll_rad=roll_rad, s_scale=eff_s_sc))
            canvas.drawPath(gp, detail_paint)
        _draw_fist_thumb(canvas, wrist_px, u1, thumb_n, r, skin_color, stroke_col, fade_a, roll_rad, s_scale=eff_s_sc)


def _build_hand_path(
    wrist_px: Tuple[float, float], u1: Tuple[float, float], thumb_n: Tuple[float, float],
    r: float, hand_pose: HandPose, roll_rad: float = 0.0, hand_open: Optional[float] = None,
    f_scale: Optional[float] = None, s_scale: Optional[float] = None,
) -> Tuple[skia.Path, Optional[skia.Path]]:
    """Constructs a slender vector hand contour centered at `wrist_px` for `hand_pose`."""
    def_f, def_s = _resolve_hand_scales(hand_pose)
    eff_f_sc = def_f if f_scale is None else float(f_scale)
    eff_s_sc = def_s if s_scale is None else float(s_scale)
    path = skia.Path()
    if hand_pose == HandPose.THINKING:
        start = (-0.30, 0.90)
        cubics = (
            # Balanced, natural closed fist: smooth wrist blend -> contoured palm -> clean rounded knuckle crown
            ((0.28, 0.96), (0.86, 1.24), (1.38, 1.26)),
            ((1.88, 1.26), (2.26, 1.04), (2.46, 0.62)),
            ((2.58, 0.24), (2.56, -0.26), (2.36, -0.68)),
            ((2.10, -1.08), (1.68, -1.26), (1.16, -1.24)),
            ((0.64, -1.20), (0.12, -1.02), (-0.30, -0.90)),
        )
    elif hand_pose == HandPose.FIST:
        f_tip = 2.50
        start = (-0.35, 0.90)
        cubics = (
            ((0.32, 0.94), (0.98, 1.03), (1.56, 1.02)),
            ((1.98, 1.00), (2.34, 0.84), (2.62, 0.46)),
            ((f_tip, 0.10), (f_tip, -0.42), (2.14, -0.84)),
            ((1.44, -1.06), (0.40, -1.00), (-0.35, -0.90)),
        )
    else:
        t_open = _resolve_open_blend(hand_pose, hand_open)
        if t_open is not None:
            s0, c0 = _HAND_CUBICS[HandPose.RELAXED]
            s1, c1 = _HAND_CUBICS[HandPose.OPEN]
            start = _lerp_pt2(s0, s1, t_open)
            cubics = tuple(
                (_lerp_pt2(a[0], b[0], t_open), _lerp_pt2(a[1], b[1], t_open), _lerp_pt2(a[2], b[2], t_open))
                for a, b in zip(c0, c1)
            )
        else:
            start, cubics = _HAND_CUBICS.get(hand_pose, _HAND_CUBICS[HandPose.RELAXED])

    path.moveTo(*_hand_pt(wrist_px, u1, thumb_n, r, *start, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc))
    for c1, c2, end in cubics:
        path.cubicTo(
            *_hand_pt(wrist_px, u1, thumb_n, r, *c1, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc),
            *_hand_pt(wrist_px, u1, thumb_n, r, *c2, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc),
            *_hand_pt(wrist_px, u1, thumb_n, r, *end, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc),
        )
    path.close()
    return path, None


def _draw_sculpted_hand(
    canvas: skia.Canvas, wrist_px: Tuple[float, float], u1: Tuple[float, float], thumb_n: Tuple[float, float],
    hand_radius: float, skin_color: Tuple[int, int, int], hand_pose: HandPose, eff_a: float,
    is_back: bool = False, cast_shadow: bool = False, line_color: Optional[Tuple[int, int, int]] = None,
    roll_rad: float = 0.0, hand_open: Optional[float] = None, feather_wrist: bool = False,
) -> None:
    """Draws the sculpted vector hand in unified skin tone with 2.5D thumb volume and contour."""
    if eff_a <= 0.0 or hand_radius <= 0.5:
        return
    eff_f_sc, eff_s_sc = _resolve_hand_scales(hand_pose)
    path, _ = _build_hand_path(
        wrist_px, u1, thumb_n, hand_radius, hand_pose,
        roll_rad=roll_rad, hand_open=hand_open, f_scale=eff_f_sc, s_scale=eff_s_sc,
    )
    edge_sw = 2.0 * hand_radius * eff_s_sc * 0.48 * abs(math.sin(roll_rad)) if roll_rad > 1e-4 else 0.0
    if cast_shadow and not is_back and hand_pose != HandPose.THINKING:
        canvas.save()
        canvas.translate(float(hand_radius * 0.06), float(hand_radius * 0.22))
        sh_paint = skia.Paint(
            Color=_parse_color((42, 20, 8, int(round(30 * eff_a)))),
            Style=skia.Paint.kStrokeAndFill_Style if edge_sw > 0.1 else skia.Paint.kFill_Style,
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.8, hand_radius * 0.26)),
            AntiAlias=True,
        )
        if edge_sw > 0.1:
            sh_paint.setStrokeWidth(float(edge_sw))
            sh_paint.setStrokeJoin(skia.Paint.kRound_Join)
            sh_paint.setStrokeCap(skia.Paint.kRound_Cap)
        canvas.drawPath(path, sh_paint)
        canvas.restore()

    fill_style = skia.Paint.kStrokeAndFill_Style if edge_sw > 0.1 else skia.Paint.kFill_Style
    if feather_wrist:
        wf0 = _hand_pt(wrist_px, u1, thumb_n, hand_radius, -0.34, 0.0, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc)
        wf1 = _hand_pt(wrist_px, u1, thumb_n, hand_radius, 0.06, 0.0, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc)
        fill_paint = skia.Paint(
            Shader=skia.GradientShader.MakeLinear(
                points=[skia.Point(float(wf0[0]), float(wf0[1])), skia.Point(float(wf1[0]), float(wf1[1]))],
                colors=[_parse_color(skin_color, 0.0), _parse_color(skin_color, eff_a)],
                positions=[0.0, 1.0],
            ),
            Style=fill_style,
            AntiAlias=True,
        )
    else:
        fill_paint = skia.Paint(Color=_parse_color(skin_color, eff_a), Style=fill_style, AntiAlias=True)
    if edge_sw > 0.1:
        fill_paint.setStrokeWidth(float(edge_sw))
        fill_paint.setStrokeJoin(skia.Paint.kRound_Join)
        fill_paint.setStrokeCap(skia.Paint.kRound_Cap)
    canvas.drawPath(path, fill_paint)
    tx, ty = thumb_n
    u1x, u1y = u1
    wx, wy = wrist_px
    palm_shade = skia.GradientShader.MakeLinear(
        points=[
            skia.Point(wx + tx * hand_radius * 1.1 * eff_s_sc, wy + ty * hand_radius * 1.1 * eff_s_sc),
            skia.Point(wx - tx * hand_radius * 1.1 * eff_s_sc + u1x * hand_radius * 0.4, wy - ty * hand_radius * 1.1 * eff_s_sc + u1y * hand_radius * 0.4),
        ],
        colors=[_parse_color((255, 248, 240, int(round(10 * eff_a)))), _parse_color((0, 0, 0, 0)), _parse_color((60, 25, 10, int(round(9 * eff_a))))],
        positions=[0.0, 0.55, 1.0],
    )
    canvas.drawPath(path, skia.Paint(Shader=palm_shade, AntiAlias=True))
    if hand_pose == HandPose.THINKING:
        # Subtle rounded knuckle-dome highlight so the clean fist reads with natural 3D volume
        kx, ky = _hand_pt(wrist_px, u1, thumb_n, hand_radius, 1.68, 0.12, roll_rad=roll_rad, s_scale=eff_s_sc)
        kr = max(1.2, hand_radius * 1.15)
        canvas.save()
        canvas.clipPath(path, doAntiAlias=True)
        canvas.drawCircle(
            float(kx), float(ky), float(kr),
            skia.Paint(
                Shader=skia.GradientShader.MakeRadial(
                    center=skia.Point(float(kx), float(ky)),
                    radius=float(kr),
                    colors=[_parse_color((255, 250, 244, int(round(16 * eff_a)))), _parse_color((255, 250, 244, 0))],
                    positions=[0.0, 1.0],
                ),
                AntiAlias=True,
            ),
        )
        canvas.restore()
    _draw_thumb_shading(
        canvas, path, wrist_px, u1, thumb_n, hand_radius, hand_pose, skin_color, eff_a,
        roll_rad, hand_open=hand_open, f_scale=eff_f_sc, s_scale=eff_s_sc,
    )

    stroke_col = line_color[:3] if line_color is not None else _shade_rgb(skin_color, 0.78)
    detail_alpha = eff_a * (0.58 if (cast_shadow and hand_pose != HandPose.THINKING) else 0.50)

    # Lineless studio volume sculpting inside `path` (matches bare 2.5D/3D arms cleanly with zero outer ink border)
    canvas.save()
    canvas.clipPath(path, doAntiAlias=True)
    g_w0 = _hand_pt(wrist_px, u1, thumb_n, hand_radius, 0.05, 0.0, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc)
    g_w1 = _hand_pt(wrist_px, u1, thumb_n, hand_radius, 1.35, 0.0, roll_rad=roll_rad, f_scale=eff_f_sc, s_scale=eff_s_sc)
    rim_fade = skia.GradientShader.MakeLinear(
        points=[skia.Point(float(g_w0[0]), float(g_w0[1])), skia.Point(float(g_w1[0]), float(g_w1[1]))],
        colors=[_parse_color(stroke_col, 0.0), _parse_color(stroke_col, eff_a * 0.24)],
        positions=[0.0, 1.0],
    )
    canvas.drawPath(
        path,
        skia.Paint(
            Shader=rim_fade,
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(1.0, hand_radius * 0.22),
            StrokeJoin=skia.Paint.kRound_Join,
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.55, hand_radius * 0.09)),
            AntiAlias=True,
        ),
    )
    canvas.restore()

    if hand_pose == HandPose.THINKING:
        # Soft feather-blurred distal crown separation when fist rests directly against matching chin skin
        g_t0 = _hand_pt(wrist_px, u1, thumb_n, hand_radius, 0.90, 0.0, roll_rad=roll_rad, s_scale=eff_s_sc)
        g_t1 = _hand_pt(wrist_px, u1, thumb_n, hand_radius, 2.25, 0.0, roll_rad=roll_rad, s_scale=eff_s_sc)
        think_rim = skia.GradientShader.MakeLinear(
            points=[skia.Point(float(g_t0[0]), float(g_t0[1])), skia.Point(float(g_t1[0]), float(g_t1[1]))],
            colors=[_parse_color(stroke_col, 0.0), _parse_color(stroke_col, eff_a * 0.22)],
            positions=[0.0, 1.0],
        )
        canvas.drawPath(
            path,
            skia.Paint(
                Shader=think_rim,
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(0.70, hand_radius * 0.095),
                StrokeJoin=skia.Paint.kRound_Join,
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.35, hand_radius * 0.05)),
                AntiAlias=True,
            ),
        )
    _draw_hand_detail_strokes(
        canvas, wrist_px, u1, thumb_n, hand_radius, hand_pose, skin_color, stroke_col,
        detail_alpha, roll_rad=roll_rad, is_back=is_back, hand_open=hand_open, f_scale=eff_f_sc, s_scale=eff_s_sc,
    )


__all__ = [
    "_build_hand_path",
    "_clamp_u8",
    "_draw_sculpted_hand",
    "_resolve_hand_scales",
    "_resolve_thumb_roll",
    "_resolve_thumb_sign",
    "_shade_rgb",
]
