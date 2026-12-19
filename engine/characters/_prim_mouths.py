"""
Expressive 2.5D mouth and lip Node primitives with anatomical Cupid's bow contours,
soft skin-blended vermilion gradients (no dark outlines), and 3D scalloped teeth arches.
"""

import math
from typing import Any, Dict, List, Optional, Tuple
import skia

from engine.nodes import Node
from engine.core.surface import Surface, _parse_color
from ._opts import clamp_u8, store_bounded


_SMILE_PATH_CACHE: Dict[Tuple[int, int], skia.Path] = {}


def _get_smile_path(w: int, h: int) -> skia.Path:
    """Builds and caches a filled semicircular smile cavity path."""
    key = (w, h)
    if key in _SMILE_PATH_CACHE:
        return _SMILE_PATH_CACHE[key]
    path = skia.Path()
    path.moveTo(-w / 2.0, 0.0)
    path.lineTo(w / 2.0, 0.0)
    for i in range(1, 32):
        theta = math.pi * (i / 32.0)
        path.lineTo((w / 2.0) * math.cos(theta), h * math.sin(theta))
    path.close()
    return store_bounded(_SMILE_PATH_CACHE, key, path, max_entries=128)


def _lip_palette(color: Any, config: Optional[Any] = None) -> Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]:
    """Derives natural skin-harmonized lip vermilion, warm rose-umber parting tone, and soft lower-lip tone (never chalky white)."""
    custom_lip = getattr(config, "lip_color", None) if config is not None else None
    if custom_lip is not None and len(custom_lip) >= 3:
        lr, lg, lb = int(custom_lip[0]), int(custom_lip[1]), int(custom_lip[2])
        muted = (clamp_u8(lr), clamp_u8(lg), clamp_u8(lb))
        seam = (clamp_u8(lr * 0.56), clamp_u8(lg * 0.42), clamp_u8(lb * 0.44))
        lower_warm = (clamp_u8(lr * 0.94 + 14), clamp_u8(lg * 0.92 + 10), clamp_u8(lb * 0.92 + 12))
        return muted, seam, lower_warm

    skin = None
    if config is not None and hasattr(config, "get_skin"):
        try:
            skin = config.get_skin()
        except Exception:
            skin = None

    if skin is not None and len(skin) >= 3:
        sr, sg, sb = int(skin[0]), int(skin[1]), int(skin[2])
        lum = (0.299 * sr + 0.587 * sg + 0.114 * sb) / 255.0
        muted = (
            clamp_u8(sr * 0.72 + 44.0 * (0.30 + 0.70 * lum)),
            clamp_u8(sg * 0.52 + 24.0 * (0.30 + 0.70 * lum)),
            clamp_u8(sb * 0.50 + 24.0 * (0.30 + 0.70 * lum)),
        )
        # Healthy natural lower-lip tone (slightly warmer/fuller than shaded upper lip, blended toward skin—never white paste)
        lower_warm = (
            clamp_u8(muted[0] * 0.68 + sr * 0.32 + 6.0 * lum),
            clamp_u8(muted[1] * 0.68 + sg * 0.32 + 4.0 * lum),
            clamp_u8(muted[2] * 0.68 + sb * 0.32 + 3.0 * lum),
        )
    else:
        r, g, b = int(color[0]), int(color[1]), int(color[2])
        muted = (
            clamp_u8(r * 0.45 + 110),
            clamp_u8(g * 0.45 + 88),
            clamp_u8(b * 0.45 + 82),
        )
        lower_warm = (
            clamp_u8(muted[0] + 12),
            clamp_u8(muted[1] + 9),
            clamp_u8(muted[2] + 8),
        )

    # Warm rose-umber interior seam/corner tone (intentionally NEVER black)
    seam = (
        clamp_u8(muted[0] * 0.60),
        clamp_u8(muted[1] * 0.46),
        clamp_u8(muted[2] * 0.46),
    )
    return muted, seam, lower_warm


def _draw_lip_detail_highlights(
    canvas: skia.Canvas,
    lo_inner: List[Tuple[float, float]],
    lo_outer: List[Tuple[float, float]],
    p_lo_clip: Optional[skia.Path],
    hw: float,
    thickness_ref: float,
    cushion_color: Tuple[int, int, int],
    eff_a: float,
) -> None:
    """Adds subtle soft lower-lip cushion sheen (zero chalky stripes)."""
    if eff_a <= 0.02 or hw <= 1.5:
        return
    n_seg = len(lo_outer) - 1

    # Subtle satin skin-warm sheen centered smoothly on the lower-lip pillow curve (no twin white blobs)
    if n_seg >= 10 and p_lo_clip is not None:
        mid_i = n_seg // 2
        hx = float(lo_inner[mid_i][0])
        hy = float(0.62 * lo_inner[mid_i][1] + 0.38 * lo_outer[mid_i][1])
        hi_rx = max(1.4, hw * 0.34)
        hi_ry = max(0.8, thickness_ref * 0.28)
        sheen_rgb = (
            clamp_u8(cushion_color[0] + min(22.0, (255 - cushion_color[0]) * 0.16)),
            clamp_u8(cushion_color[1] + min(18.0, (242 - cushion_color[1]) * 0.14)),
            clamp_u8(cushion_color[2] + min(15.0, (232 - cushion_color[2]) * 0.12)),
        )
        hi_a = clamp_u8(32 * eff_a)
        if hi_a > 1:
            canvas.save()
            canvas.clipPath(p_lo_clip, doAntiAlias=True)
            hi_sh = skia.GradientShader.MakeRadial(
                center=(hx, hy),
                radius=float(hi_rx),
                colors=[_parse_color(sheen_rgb, hi_a / 255.0), _parse_color(sheen_rgb, 0.0)],
                positions=[0.0, 1.0],
            )
            canvas.drawOval(
                skia.Rect.MakeXYWH(float(hx - hi_rx), float(hy - hi_ry), float(hi_rx * 2.0), float(hi_ry * 2.0)),
                skia.Paint(Shader=hi_sh, AntiAlias=True),
            )
            canvas.restore()


def _draw_under_lip_shadow(
    canvas: skia.Canvas,
    hw: float,
    lo_outer: List[Tuple[float, float]],
    lip_thick_ref: float,
    eff_a: float,
    config: Optional[Any] = None,
    head_yaw: float = 0.0,
    yaw_scale: float = 1.0,
) -> None:
    """Renders a 3D-projected under-lip mentolabial shadow and soft trough hugging `lo_outer`."""
    if eff_a <= 0.01 or len(lo_outer) < 5 or hw <= 1.0:
        return
    en_25d = bool(getattr(config, "enable_25d", True)) if config is not None else True
    d = max(0.35, min(1.5, float(getattr(config, "depth_intensity", 1.0)) if (config and en_25d) else 0.55))
    ang = math.radians(float(getattr(config, "light_angle", -42.0)) if config is not None else -42.0)
    vx_m, vy_m, vz_m = math.cos(ang) * 0.72, math.sin(ang) * 0.68, 0.78
    inv_nm = 1.0 / max(1e-6, math.sqrt(vx_m * vx_m + vy_m * vy_m + vz_m * vz_m))
    lx_m, lz_m = vx_m * inv_nm, vz_m * inv_nm

    skin = None
    if config is not None and hasattr(config, "get_skin"):
        try:
            skin = config.get_skin()
        except Exception:
            skin = None
    if skin is not None and len(skin) >= 3:
        sr, sg, sb = int(skin[0]), int(skin[1]), int(skin[2])
        sh_rgb = (clamp_u8(sr * 0.72), clamp_u8(sg * 0.56), clamp_u8(sb * 0.47))
    else:
        sh_rgb = (95, 52, 38)

    yaw_val = max(-1.0, min(1.0, float(head_yaw)))
    ys_safe = max(0.55, float(yaw_scale))
    # C-infinity continuous 3D under-lip cast shadow along (-lx/lz) + lip-overhang parallax (zero kink at yaw=0!)
    yaw_rad_m = yaw_val * 0.48
    apex_shift_x = (-(lx_m / lz_m) * hw * 0.034 * math.cos(yaw_rad_m) - hw * 0.065 * math.sin(yaw_rad_m)) / ys_safe

    mid_x_ref = lo_outer[len(lo_outer) // 2][0]
    sub_pts = [pt for pt in lo_outer if abs(pt[0] - mid_x_ref) <= hw * 0.56]
    if len(sub_pts) < 3:
        sub_pts = lo_outer[len(lo_outer) // 4 : 3 * len(lo_outer) // 4 + 1]
    if len(sub_pts) < 3:
        return

    x_l, y_l = sub_pts[0]
    x_r, y_r = sub_pts[-1]
    mid_pt = sub_pts[len(sub_pts) // 2]
    drop_h = max(1.3, lip_thick_ref * 0.74)
    tuck_y = max(0.25, lip_thick_ref * 0.10)
    apex_x = mid_pt[0] + apex_shift_x
    apex_y = mid_pt[1] + drop_h

    p_cast = skia.Path()
    p_cast.moveTo(float(x_l), float(y_l - tuck_y * 0.3))
    for px, py in sub_pts[1:]:
        p_cast.lineTo(float(px), float(py - tuck_y))
    p_cast.quadTo(float((x_r + apex_x) * 0.50), float(mid_pt[1] + drop_h * 0.62), float(apex_x), float(apex_y))
    p_cast.quadTo(float((x_l + apex_x) * 0.50), float(mid_pt[1] + drop_h * 0.62), float(x_l), float(y_l - tuck_y * 0.3))
    p_cast.close()

    cast_a = clamp_u8(54 * d * eff_a)
    if cast_a > 2:
        cast_sh = skia.GradientShader.MakeLinear(
            points=[skia.Point(float(mid_pt[0]), float(mid_pt[1] - tuck_y)), skia.Point(float(apex_x), float(apex_y + 0.5))],
            colors=[_parse_color(sh_rgb, cast_a / 255.0), _parse_color(sh_rgb, 0.0)],
        )
        canvas.drawPath(
            p_cast,
            skia.Paint(
                Shader=cast_sh,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.65, hw * 0.032)),
                AntiAlias=True,
            ),
        )

    # Tight under-lip crease hugging central cushion tuck
    core_pts = [pt for pt in lo_outer if abs(pt[0] - mid_x_ref) <= hw * 0.36]
    if len(core_pts) >= 3:
        p_crease = skia.Path()
        p_crease.moveTo(float(core_pts[0][0]), float(core_pts[0][1] + tuck_y * 0.4))
        for px, py in core_pts[1:]:
            p_crease.lineTo(float(px), float(py + tuck_y * 0.9))
        crease_sh = skia.GradientShader.MakeLinear(
            points=[skia.Point(float(core_pts[0][0]), 0.0), skia.Point(float(core_pts[-1][0]), 0.0)],
            colors=[
                _parse_color(sh_rgb, 0.0),
                _parse_color(sh_rgb, clamp_u8(42 * d * eff_a) / 255.0),
                _parse_color(sh_rgb, 0.0),
            ],
            positions=[0.0, 0.5, 1.0],
        )
        canvas.drawPath(
            p_crease,
            skia.Paint(
                Shader=crease_sh,
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(0.55, hw * 0.022),
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.35, hw * 0.015)),
                AntiAlias=True,
            ),
        )


def _proj_mouth_arch_x(
    u: float,
    half_w: float,
    head_yaw: float,
    yaw_scale: float,
    z_peak: float = 0.06,
    z_corner: float = -0.18,
) -> float:
    """Projects normalized arch coord `u in [-1, 1]` onto a 3D curved lip/dental arch inside `_apply_mouth_yaw`."""
    yaw_val = max(-1.0, min(1.0, float(head_yaw)))
    yaw_rad = yaw_val * 0.48
    yc, ys_sin = math.cos(yaw_rad), math.sin(yaw_rad)
    ys_scale = max(0.55, float(yaw_scale))
    z_rel = half_w * (z_peak + (z_corner - z_peak) * (u * u))
    return (u * half_w * yc + z_rel * ys_sin) / ys_scale


def _eval_seam_wave(u: float, thickness: float, corner_flick: float) -> float:
    """Smooth anatomical lip parting curve harmonized with the Cupid's bow and corner posture (no roller-coaster waves)."""
    au = abs(u)
    tens_damp = 0.45 if corner_flick < 0.0 else 1.0
    m_micro = max(0.0, thickness) * 0.085 * tens_damp
    # Subtle natural central upper tubercle kiss-point + smooth lateral release
    tubercle = m_micro * (math.exp(-(au / 0.16) ** 2) - 0.38 * math.exp(-((au - 0.30) / 0.22) ** 2))
    # Monotonic oral posture sweep from central arch to smiling/frowning commissures
    macro_y = -corner_flick * (0.94 * (au ** 2.0) - 0.16 * (1.0 - au ** 2.0))
    return tubercle + macro_y


def _draw_closed_lips(
    canvas: skia.Canvas,
    hw: float,
    thickness: float,
    smile_lift: float,
    color: Tuple[int, int, int],
    seam_color: Tuple[int, int, int],
    eff_a: float,
    cushion_color: Tuple[int, int, int],
    base_y_tilt: float = 0.0,
    config: Optional[Any] = None,
    head_yaw: float = 0.0,
    yaw_scale: float = 1.0,
) -> None:
    """Renders closed lips with unified feathered outer vermilion, solid seam interior, and yaw-synced parting curve."""
    n_seg = 40
    lip_full = max(0.65, min(1.50, float(getattr(config, "lip_fullness", 1.0)) if config is not None else 1.0))
    half_t = max(1.35, thickness * 1.28 * lip_full)
    top_pts: List[Tuple[float, float]] = []
    mid_pts: List[Tuple[float, float]] = []
    bot_pts: List[Tuple[float, float]] = []

    for i in range(n_seg + 1):
        u = -1.0 + 2.0 * (i / float(n_seg))
        au = abs(u)
        px = _proj_mouth_arch_x(u, hw, head_yaw, yaw_scale, z_peak=0.06, z_corner=-0.18)
        py = _eval_seam_wave(u, half_t, smile_lift) + u * base_y_tilt
        # Unified smooth envelope converging to 0 cleanly at both mouth corners (|u|=1)
        up_env = max(0.0, 1.0 - au ** 2.0) ** 0.74
        lo_env = max(0.0, 1.0 - au ** 2.0) ** 0.64
        bow = 0.90 + 0.22 * math.exp(-((au - 0.23) / 0.19) ** 2) - 0.14 * math.exp(-(au / 0.12) ** 2)
        top_off = half_t * (0.02 + 0.98 * up_env) * bow
        bot_off = half_t * (0.02 + 0.98 * lo_env) * 1.38
        top_pts.append((px, py - top_off))
        mid_pts.append((px, py))
        bot_pts.append((px, py + bot_off))

    _draw_under_lip_shadow(
        canvas, hw, bot_pts, half_t * 1.05, eff_a,
        config=config, head_yaw=head_yaw, yaw_scale=yaw_scale,
    )

    # Normal vector perpendicular to tilted mouth chord so upper/lower lip gradients stay aligned on smirks & tilts
    chord_dx = max(1e-3, mid_pts[-1][0] - mid_pts[0][0])
    chord_dy = mid_pts[-1][1] - mid_pts[0][1]
    chord_len = math.hypot(chord_dx, chord_dy)
    nx_ch, ny_ch = -chord_dy / chord_len, chord_dx / chord_len
    mid_pt_c = mid_pts[n_seg // 2]
    mid_x_c, mid_y_c = mid_pt_c[0], mid_pt_c[1]

    # Overlap interior seam by `seam_pad` before clipping cleanly at `mid_pts` so outer edges stay crisp with ZERO seam blur-gap halo
    seam_pad = max(1.8, thickness * 0.30)
    pad_y = max(3.0, half_t * 2.2)

    p_upper_zone = skia.Path()
    p_upper_zone.moveTo(float(mid_pts[0][0] - nx_ch * pad_y * 0.25 - hw * 0.25), float(mid_pts[0][1] - ny_ch * pad_y))
    p_upper_zone.lineTo(float(mid_pts[-1][0] - nx_ch * pad_y * 0.25 + hw * 0.25), float(mid_pts[-1][1] - ny_ch * pad_y))
    for pt in reversed(mid_pts):
        p_upper_zone.lineTo(float(pt[0]), float(pt[1]))
    p_upper_zone.close()

    p_lower_zone = skia.Path()
    p_lower_zone.moveTo(float(mid_pts[0][0]), float(mid_pts[0][1]))
    for pt in mid_pts[1:]:
        p_lower_zone.lineTo(float(pt[0]), float(pt[1]))
    p_lower_zone.lineTo(float(mid_pts[-1][0] + nx_ch * pad_y * 0.25 + hw * 0.25), float(mid_pts[-1][1] + ny_ch * pad_y))
    p_lower_zone.lineTo(float(mid_pts[0][0] + nx_ch * pad_y * 0.25 - hw * 0.25), float(mid_pts[0][1] + ny_ch * pad_y))
    p_lower_zone.close()

    upper_shade = (
        clamp_u8(color[0] * 0.91),
        clamp_u8(color[1] * 0.89),
        clamp_u8(color[2] * 0.89),
    )

    # 1. Upper lip: blurred outer Cupid's bow edge into skin, solid seam contact down to `mid_pts`
    p_up_ext = skia.Path()
    p_up_ext.moveTo(*top_pts[0])
    for pt in top_pts[1:]:
        p_up_ext.lineTo(*pt)
    for pt in reversed(mid_pts):
        p_up_ext.lineTo(float(pt[0] + nx_ch * seam_pad), float(pt[1] + ny_ch * seam_pad))
    p_up_ext.close()

    canvas.save()
    canvas.clipPath(p_upper_zone, doAntiAlias=True)
    up_sh = skia.GradientShader.MakeLinear(
        points=[
            skia.Point(float(mid_x_c - nx_ch * half_t * 1.12), float(mid_y_c - ny_ch * half_t * 1.12)),
            skia.Point(float(mid_x_c + nx_ch * 0.5), float(mid_y_c + ny_ch * 0.5)),
        ],
        colors=[
            _parse_color(upper_shade, eff_a * 0.86),
            _parse_color(upper_shade, eff_a * 0.96),
        ],
        positions=[0.0, 1.0],
    )
    canvas.drawPath(
        p_up_ext,
        skia.Paint(
            Shader=up_sh,
            AntiAlias=True,
        ),
    )
    canvas.restore()

    # 2. Lower lip: solid seam contact at `mid_pts`, clean contoured lower edge
    p_lo_ext = skia.Path()
    p_lo_ext.moveTo(float(mid_pts[0][0] - nx_ch * seam_pad), float(mid_pts[0][1] - ny_ch * seam_pad))
    for pt in mid_pts[1:]:
        p_lo_ext.lineTo(float(pt[0] - nx_ch * seam_pad), float(pt[1] - ny_ch * seam_pad))
    for pt in reversed(bot_pts):
        p_lo_ext.lineTo(*pt)
    p_lo_ext.close()

    canvas.save()
    canvas.clipPath(p_lower_zone, doAntiAlias=True)
    lo_sh = skia.GradientShader.MakeLinear(
        points=[
            skia.Point(float(mid_x_c - nx_ch * 0.3), float(mid_y_c - ny_ch * 0.3)),
            skia.Point(float(mid_x_c + nx_ch * half_t * 1.46), float(mid_y_c + ny_ch * half_t * 1.46)),
        ],
        colors=[
            _parse_color(color, eff_a * 0.96),
            _parse_color(cushion_color, eff_a * 0.92),
            _parse_color(cushion_color, eff_a * 0.78),
        ],
        positions=[0.0, 0.52, 1.0],
    )
    canvas.drawPath(
        p_lo_ext,
        skia.Paint(
            Shader=lo_sh,
            AntiAlias=True,
        ),
    )

    # Clip satin sheen inside actual un-blurred lower lip shape
    p_lo_exact = skia.Path()
    p_lo_exact.moveTo(*mid_pts[0])
    for pt in mid_pts[1:]:
        p_lo_exact.lineTo(*pt)
    for pt in reversed(bot_pts):
        p_lo_exact.lineTo(*pt)
    p_lo_exact.close()
    _draw_lip_detail_highlights(
        canvas, mid_pts, bot_pts,
        p_lo_clip=p_lo_exact,
        hw=hw, thickness_ref=half_t * 1.05,
        cushion_color=cushion_color, eff_a=eff_a,
    )
    canvas.restore()

    # 3. Smooth quadratic-midpoint lip parting curve with 3D yaw-synced gradient stops & corner dimples
    p_seam = skia.Path()
    p_seam.moveTo(float(mid_pts[0][0]), float(mid_pts[0][1]))
    for idx_m in range(1, len(mid_pts) - 1):
        mx_n = 0.5 * (mid_pts[idx_m][0] + mid_pts[idx_m + 1][0])
        my_n = 0.5 * (mid_pts[idx_m][1] + mid_pts[idx_m + 1][1])
        p_seam.quadTo(float(mid_pts[idx_m][0]), float(mid_pts[idx_m][1]), float(mx_n), float(my_n))
    p_seam.lineTo(float(mid_pts[-1][0]), float(mid_pts[-1][1]))

    x0_s, x1_s = float(mid_pts[0][0]), float(mid_pts[-1][0])
    span_s = max(1e-3, x1_s - x0_s)
    u_center = max(0.22, min(0.78, (float(mid_x_c) - x0_s) / span_s))
    s_l = max(0.06, u_center - 0.28)
    s_r = min(0.94, u_center + 0.28)
    seam_grad = skia.GradientShader.MakeLinear(
        points=[skia.Point(x0_s, float(mid_pts[0][1])), skia.Point(x1_s, float(mid_pts[-1][1]))],
        colors=[
            _parse_color(seam_color, eff_a * 0.20),
            _parse_color(seam_color, eff_a * 0.66),
            _parse_color(seam_color, eff_a * 0.78),
            _parse_color(seam_color, eff_a * 0.66),
            _parse_color(seam_color, eff_a * 0.20),
        ],
        positions=[0.0, s_l, u_center, s_r, 1.0],
    )
    canvas.drawPath(
        p_seam,
        skia.Paint(
            Shader=seam_grad,
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(0.55, thickness * 0.145),
            StrokeCap=skia.Paint.kRound_Cap,
            StrokeJoin=skia.Paint.kRound_Join,
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.22, thickness * 0.042)),
            AntiAlias=True,
        ),
    )
    for cx_c, cy_c in (mid_pts[0], mid_pts[-1]):
        r_c = max(0.9, thickness * 0.56)
        c_sh = skia.GradientShader.MakeRadial(
            center=(float(cx_c), float(cy_c)),
            radius=float(r_c),
            colors=[_parse_color(seam_color, eff_a * 0.32), _parse_color(seam_color, 0.0)],
            positions=[0.0, 1.0],
        )
        canvas.drawCircle(float(cx_c), float(cy_c), float(r_c), skia.Paint(Shader=c_sh, AntiAlias=True))


def _arch_normal_cam(u: float, head_yaw: float, z_pk: float, z_cn: float) -> Tuple[float, float]:
    """Returns camera-space `(nx, nz)` outward surface normal on the 3D U-shaped dental arch at `u in [-1, 1]`."""
    dz_du = 2.0 * u * (z_cn - z_pk)
    nl_x, nl_z = -dz_du, 1.0
    n_len = max(1e-5, math.hypot(nl_x, nl_z))
    nl_x, nl_z = nl_x / n_len, nl_z / n_len
    yaw_rad = max(-1.0, min(1.0, float(head_yaw))) * 0.48
    yc, ys = math.cos(yaw_rad), math.sin(yaw_rad)
    return (nl_x * yc + nl_z * ys, -nl_x * ys + nl_z * yc)


def _draw_dental_arch(
    canvas: skia.Canvas,
    t_hw: float,
    teeth_top: float,
    teeth_bot_mid: float,
    teeth_band: float,
    opacity: float,
    vis: float,
    is_upper: bool = True,
    head_yaw: float = 0.0,
    yaw_scale: float = 1.0,
) -> None:
    """Draws a 3D curved U-arch dental ribbon with exact yaw-projected buccal falloff and sculpted enamel crowns."""
    if vis <= 0.005 or t_hw <= 1.2 or teeth_band <= 0.6:
        return

    n_arc = 48
    crown_pts: List[Tuple[float, float]] = []
    # Full dental arch extending smoothly from central incisors through premolars & molars into mouth corners
    seams = (0.0, 0.20, 0.36, 0.52, 0.69, 0.85) if is_upper else (0.0, 0.16, 0.32, 0.49, 0.67, 0.84)
    z_pk = -0.02 if is_upper else -0.07
    z_cn = -0.26 if is_upper else -0.26
    for i in range(n_arc + 1):
        u = -1.0 + 2.0 * (i / float(n_arc))
        au = abs(u)
        px = _proj_mouth_arch_x(u, t_hw, head_yaw, yaw_scale, z_peak=z_pk, z_corner=z_cn)
        # End teeth taper noticeably shorter toward mouth corners (Curve of Spee + perspective recession)
        arch_lift = (au ** 1.72) * teeth_band * (0.60 if is_upper else 0.56)
        lat_notch = 0.058 * teeth_band * math.exp(-((au - 0.28) / 0.085) ** 2)
        canine_tip = (0.042 if is_upper else 0.014) * teeth_band * math.exp(-((au - 0.44) / 0.075) ** 2)
        embrasure = 0.0
        for s in seams:
            d_s = abs(au - s)
            if d_s < 0.055:
                embrasure = max(embrasure, 0.095 * teeth_band * ((1.0 - d_s / 0.055) ** 1.35))
        if is_upper:
            py = teeth_bot_mid - arch_lift - lat_notch + canine_tip - embrasure
            py = max(teeth_top + max(0.5, teeth_band * 0.24), py)
        else:
            py = teeth_top + arch_lift + lat_notch + embrasure
            py = min(teeth_bot_mid - max(0.5, teeth_band * 0.24), py)
        crown_pts.append((px, py))

    x_left_t = min(pt[0] for pt in crown_pts)
    x_right_t = max(pt[0] for pt in crown_pts)
    span_x = max(1.0, x_right_t - x_left_t)
    p_teeth = skia.Path()
    if is_upper:
        p_teeth.moveTo(float(crown_pts[0][0]), teeth_top)
        p_teeth.lineTo(float(crown_pts[-1][0]), teeth_top)
        for px, py in reversed(crown_pts):
            p_teeth.lineTo(float(px), float(py))
    else:
        p_teeth.moveTo(float(crown_pts[0][0]), teeth_bot_mid)
        p_teeth.lineTo(float(crown_pts[-1][0]), teeth_bot_mid)
        for px, py in reversed(crown_pts):
            p_teeth.lineTo(float(px), float(py))
    p_teeth.close()

    if is_upper:
        v_colors = [
            skia.ColorSetARGB(clamp_u8(opacity * vis), 156, 120, 126),
            skia.ColorSetARGB(clamp_u8(opacity * vis), 234, 224, 214),
            skia.ColorSetARGB(clamp_u8(opacity * vis), 249, 247, 241),
            skia.ColorSetARGB(clamp_u8(opacity * vis), 236, 237, 240),
        ]
        v_pos = [0.0, 0.24, 0.72, 1.0]
    else:
        v_colors = [
            skia.ColorSetARGB(clamp_u8(opacity * vis), 242, 239, 232),
            skia.ColorSetARGB(clamp_u8(opacity * vis), 226, 219, 214),
            skia.ColorSetARGB(clamp_u8(opacity * vis), 174, 138, 144),
        ]
        v_pos = [0.0, 0.48, 1.0]

    t_grad = skia.GradientShader.MakeLinear(
        points=[skia.Point(0.0, float(teeth_top)), skia.Point(0.0, float(teeth_bot_mid))],
        colors=v_colors,
        positions=v_pos,
    )
    canvas.drawPath(p_teeth, skia.Paint(Shader=t_grad, AntiAlias=True))

    canvas.save()
    canvas.clipPath(p_teeth, doAntiAlias=True)
    # Mathematically exact 3D buccal corridor depth shading projected across exact arch coordinates `u_stops`
    eff_o = (opacity / 255.0) * vis
    u_stops = (-1.0, -0.78, -0.58, -0.36, -0.15, 0.0, 0.15, 0.36, 0.58, 0.78, 1.0)
    raw_stops: List[Tuple[float, Any]] = []
    for u_val in u_stops:
        px_u = _proj_mouth_arch_x(u_val, t_hw, head_yaw, yaw_scale, z_peak=z_pk, z_corner=z_cn)
        t_x = max(0.0, min(1.0, (px_u - x_left_t) / span_x))
        nx_c, nz_c = _arch_normal_cam(u_val, head_yaw, z_pk, z_cn)
        # Studio upper-left key light direction + camera facing term (smooth cosine wrap)
        ndotl = max(0.0, min(1.0, -0.34 * nx_c + 0.94 * max(0.0, nz_c)))
        facing = max(0.0, min(1.0, nz_c))
        wrap = (1.0 - facing) * 0.65 + (1.0 - ndotl) * 0.22
        corner_fade = max(0.0, (abs(u_val) - 0.62) / 0.38)
        sh_w = max(0.0, min(1.0, 0.72 * (wrap ** 1.25) + 0.36 * (corner_fade ** 1.25)))
        if sh_w < 0.05:
            col_s = skia.ColorSetARGB(0, 249, 247, 241)
        else:
            # Rich progressive oral shadow across receding canines, premolars, and low corner molars
            blend_c = min(1.0, (sh_w - 0.05) / 0.95)
            rc = int(round(122 * (1.0 - blend_c) + 56 * blend_c))
            gc = int(round(96 * (1.0 - blend_c) + 26 * blend_c))
            bc = int(round(104 * (1.0 - blend_c) + 34 * blend_c))
            sa = clamp_u8(186.0 * eff_o * (sh_w ** 1.02))
            col_s = skia.ColorSetARGB(sa, rc, gc, bc)
        raw_stops.append((t_x, col_s))

    # Ensure strictly ascending gradient stop positions (handles extreme yaw foreshortening cleanly)
    raw_stops.sort(key=lambda item: item[0])
    stop_pos: List[float] = []
    stop_cols: List[Any] = []
    for p_v, c_v in raw_stops:
        if stop_pos and p_v <= stop_pos[-1] + 1e-3:
            stop_pos[-1] = min(1.0, p_v)
            stop_cols[-1] = c_v
        else:
            stop_pos.append(p_v)
            stop_cols.append(c_v)
    if len(stop_pos) >= 2:
        corr_sh = skia.GradientShader.MakeLinear(
            points=[skia.Point(float(x_left_t), 0.0), skia.Point(float(x_right_t), 0.0)],
            colors=stop_cols,
            positions=stop_pos,
        )
        canvas.drawPath(p_teeth, skia.Paint(Shader=corr_sh, AntiAlias=True))

    # Individual 3D cylindrical tooth crown specular sheen + soft curvature scaled by camera-facing normal `nz_c`
    u_bounds = [-1.0, -0.85, -0.69, -0.52, -0.36, -0.20, 0.0, 0.20, 0.36, 0.52, 0.69, 0.85, 1.0] if is_upper else [-0.84, -0.67, -0.49, -0.32, -0.16, 0.0, 0.16, 0.32, 0.49, 0.67, 0.84]
    # Subtle vertical enamel crown height matching tapered end curve + occlusal bevel shadow
    for idx_t in range(len(u_bounds) - 1):
        ua, ub = u_bounds[idx_t], u_bounds[idx_t + 1]
        u_mid = 0.5 * (ua + ub)
        au_m = abs(u_mid)
        if au_m > 0.82:
            continue
        _, nz_m = _arch_normal_cam(u_mid, head_yaw, z_pk, z_cn)
        if nz_m < 0.35:
            continue
        xa = _proj_mouth_arch_x(ua, t_hw, head_yaw, yaw_scale, z_peak=z_pk, z_corner=z_cn)
        xb = _proj_mouth_arch_x(ub, t_hw, head_yaw, yaw_scale, z_peak=z_pk, z_corner=z_cn)
        tw_t = abs(xb - xa)
        if tw_t < 1.2:
            continue
        lift_m = (au_m ** 1.72) * teeth_band * (0.60 if is_upper else 0.56)
        x_spec = xa + (xb - xa) * 0.42
        if is_upper:
            y_s0 = teeth_top + teeth_band * 0.26
            y_s1 = max(y_s0 + 0.5, teeth_bot_mid - lift_m - teeth_band * 0.14)
        else:
            y_s0 = teeth_top + lift_m + teeth_band * 0.14
            y_s1 = max(y_s0 + 0.5, teeth_bot_mid - teeth_band * 0.24)
        sp_a = clamp_u8((46 if is_upper else 24) * eff_o * max(0.0, min(1.0, (nz_m - 0.35) / 0.60)) * max(0.2, 1.0 - au_m * 1.15))
        if sp_a > 2 and y_s1 > y_s0:
            canvas.drawLine(
                float(x_spec), float(y_s0), float(x_spec), float(y_s1),
                skia.Paint(
                    Color=skia.ColorSetARGB(sp_a, 255, 254, 252),
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=max(0.8, tw_t * 0.34),
                    StrokeCap=skia.Paint.kRound_Cap,
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.5, tw_t * 0.16)),
                    AntiAlias=True,
                ),
            )

    # Graduated vertical interdental grooves projected accurately (matching shorter tapered outer teeth)
    seam_w_base = max(0.55, t_hw * 0.017) if is_upper else max(0.45, t_hw * 0.015)
    for s in seams:
        u_list = (0.0,) if s == 0.0 else (-s, s)
        arch_lift_s = (s ** 1.72) * teeth_band * (0.60 if is_upper else 0.56)
        lat_notch_s = 0.058 * teeth_band * math.exp(-((s - 0.28) / 0.085) ** 2)
        canine_tip_s = (0.042 if is_upper else 0.014) * teeth_band * math.exp(-((s - 0.44) / 0.075) ** 2)
        emb_s = 0.095 * teeth_band
        if is_upper:
            p_top_g = float(teeth_top + teeth_band * 0.02)
            p_bot_g = float(max(teeth_top + max(0.4, teeth_band * 0.20), teeth_bot_mid - arch_lift_s - lat_notch_s + canine_tip_s - emb_s * 0.72))
        else:
            p_top_g = float(min(teeth_bot_mid - max(0.4, teeth_band * 0.20), teeth_top + arch_lift_s + lat_notch_s + emb_s * 0.72))
            p_bot_g = float(teeth_bot_mid - teeth_band * 0.02)
        for u_s in u_list:
            _, nz_s = _arch_normal_cam(u_s, head_yaw, z_pk, z_cn)
            fade = max(0.18, min(1.0, nz_s)) * max(0.32, 1.0 - s * 0.50)
            a_top = clamp_u8((112 if is_upper else 76) * eff_o * fade)
            a_mid = clamp_u8((64 if is_upper else 48) * eff_o * fade)
            a_bot = clamp_u8((122 if is_upper else 90) * eff_o * fade)
            if a_bot <= 2:
                continue
            xg_s = _proj_mouth_arch_x(u_s, t_hw, head_yaw, yaw_scale, z_peak=z_pk, z_corner=z_cn)
            g_sh = skia.GradientShader.MakeLinear(
                points=[skia.Point(float(xg_s), p_top_g), skia.Point(float(xg_s), p_bot_g)],
                colors=[
                    skia.ColorSetARGB(a_top, 118, 82, 88),
                    skia.ColorSetARGB(a_mid, 124, 102, 108),
                    skia.ColorSetARGB(a_bot, 92, 68, 76),
                ],
                positions=[0.0, 0.48, 1.0],
            )
            seam_w_s = max(0.42, seam_w_base * (0.65 + 0.35 * max(0.0, nz_s)))
            canvas.drawLine(
                float(xg_s), p_top_g, float(xg_s), p_bot_g,
                skia.Paint(
                    Shader=g_sh,
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=seam_w_s,
                    StrokeCap=skia.Paint.kRound_Cap,
                    AntiAlias=True,
                ),
            )
            # Subtle scalloped interdental gum papilla triangle at cervical contact
            if s <= (0.56 if is_upper else 0.49) and teeth_band > 2.0 and nz_s > 0.45:
                pap_r = max(0.8, t_hw * 0.026 * fade)
                pap_a = clamp_u8((60 if is_upper else 46) * eff_o * fade)
                if pap_a > 2:
                    p_pap = skia.Path()
                    if is_upper:
                        p_pap.moveTo(float(xg_s - pap_r), float(teeth_top))
                        p_pap.lineTo(float(xg_s + pap_r), float(teeth_top))
                        p_pap.lineTo(float(xg_s), float(teeth_top + teeth_band * 0.16))
                    else:
                        p_pap.moveTo(float(xg_s - pap_r), float(teeth_bot_mid))
                        p_pap.lineTo(float(xg_s + pap_r), float(teeth_bot_mid))
                        p_pap.lineTo(float(xg_s), float(teeth_bot_mid - teeth_band * 0.16))
                    p_pap.close()
                    canvas.drawPath(p_pap, skia.Paint(Color=skia.ColorSetARGB(pap_a, 186, 114, 124), AntiAlias=True))

    # Delicate occlusal biting-edge bevel shadow grounding the dental arch against the recessed cavity
    p_edge = skia.Path()
    p_edge.moveTo(float(crown_pts[0][0]), float(crown_pts[0][1]))
    for px_e, py_e in crown_pts[1:]:
        p_edge.lineTo(float(px_e), float(py_e))
    edge_a = clamp_u8((52 if is_upper else 38) * eff_o)
    if edge_a > 2:
        canvas.drawPath(
            p_edge,
            skia.Paint(
                Color=skia.ColorSetARGB(edge_a, 114, 86, 94),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(0.45, teeth_band * 0.055),
                StrokeCap=skia.Paint.kRound_Cap,
                AntiAlias=True,
            ),
        )

    canvas.restore()


def _sample_anatomical_open_mouth(
    hw: float,
    h_open: float,
    roundness: float,
    smile_bias: float,
    tuck: float,
    head_yaw: float = 0.0,
    yaw_scale: float = 1.0,
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]], float, float, float]:
    """
    Samples realistic upper/lower inner mouth curves with 3D cylindrical lip curvature under `head_yaw`:
    upper curve lifts over front teeth with natural Cupid's bow, and lower curve opens into a plush trapezoid-oval shelf.
    """
    n_seg = 28
    up_pts: List[Tuple[float, float]] = []
    lo_pts: List[Tuple[float, float]] = []

    corner_base = h_open * (-(0.02 + 0.24 * smile_bias) * (1.0 - 0.72 * roundness) + 0.015 * roundness)
    neg_emo = max(0.0, -smile_bias)
    pos_emo = max(0.0, smile_bias)
    bot_y = h_open * (0.68 - 0.18 * tuck) * (1.0 - 0.15 * neg_emo * (1.0 - roundness))
    min_up_y = corner_base
    max_up_y = corner_base

    z_pk_open = 0.06 + 0.02 * roundness
    z_cn_open = -0.18 + 0.06 * roundness
    arch_emo = 1.0 + 0.65 * neg_emo - 0.12 * min(0.6, pos_emo)
    for i in range(n_seg + 1):
        u = -1.0 + 2.0 * (i / float(n_seg))
        au = abs(u)
        px = _proj_mouth_arch_x(u, hw, head_yaw, yaw_scale, z_peak=z_pk_open, z_corner=z_cn_open)

        # Gentle smooth upper inner arch over incisors; bidirectional FACS commissure pull moves both lips identically at |u|=1
        smooth_arch = -h_open * 0.095 * arch_emo * (1.0 - roundness) * (1.0 - au ** 2.2)
        philtrum_dip = h_open * 0.012 * (1.0 - roundness) * math.exp(-(au / 0.14) ** 2)
        round_arch = -h_open * 0.24 * roundness * (1.0 - au ** 2.1)
        commissure_y = corner_base - (h_open * 0.08 * smile_bias) * (1.0 - 0.85 * roundness) * (au ** 2.5)
        py_up = commissure_y + smooth_arch + philtrum_dip + round_arch
        min_up_y = min(min_up_y, py_up)
        max_up_y = max(max_up_y, py_up)
        up_pts.append((px, py_up))

        # Plush wide lower shelf (2.15 power opens cleanly into a balanced anatomical oval)
        lo_shape = max(0.0, 1.0 - au ** (2.15 - 0.25 * roundness))
        py_lo = commissure_y * (au ** 2.2) + corner_base * (1.0 - (au ** 2.2)) + bot_y * lo_shape
        lo_pts.append((px, py_lo))

    center_up_y = up_pts[len(up_pts) // 2][1]
    return up_pts, lo_pts, min_up_y, center_up_y, bot_y


def _draw_sculpted_open_mouth(
    canvas: skia.Canvas,
    hw: float,
    up_pts: List[Tuple[float, float]],
    lo_pts: List[Tuple[float, float]],
    cav_top: float,
    teeth_anchor_bot: float,
    bot_y: float,
    lip_w: float,
    teeth_band: float,
    t_hw: float,
    teeth_vis: float,
    tongue_vis: float,
    lower_teeth_vis: float,
    t_hw_b: float,
    t_rise: float,
    muted_lip: Tuple[int, int, int],
    seam_lip: Tuple[int, int, int],
    cushion_lip: Tuple[int, int, int],
    opacity: float,
    eff_a: float,
    cav_op: float,
    is_oval: bool = False,
    config: Optional[Any] = None,
    head_yaw: float = 0.0,
    yaw_scale: float = 1.0,
    up_lip_mul: float = 1.0,
    lo_lip_mul: float = 1.0,
    tongue_tip_lift: float = 0.0,
) -> None:
    """Renders 3D oral cavity, scalloped upper/lower teeth arches, tongue, and zero-outline feathered lips."""
    p_mouth = skia.Path()
    p_mouth.moveTo(*up_pts[0])
    for pt in up_pts[1:]:
        p_mouth.lineTo(*pt)
    for pt in reversed(lo_pts):
        p_mouth.lineTo(*pt)
    p_mouth.close()

    # Soft recessed cavity depth gradient (no harsh exterior ink contour)
    cav_sh = skia.GradientShader.MakeLinear(
        points=[skia.Point(0.0, float(cav_top)), skia.Point(0.0, float(bot_y))],
        colors=[
            skia.ColorSetARGB(clamp_u8(255 * cav_op), 36, 10, 15),
            skia.ColorSetARGB(clamp_u8(255 * cav_op), 68, 17, 27),
            skia.ColorSetARGB(clamp_u8(255 * cav_op), 98, 28, 40),
        ],
        positions=[0.0, 0.55, 1.0],
    )
    canvas.drawPath(p_mouth, skia.Paint(Shader=cav_sh, AntiAlias=True))

    canvas.save()
    canvas.clipPath(p_mouth, doAntiAlias=True)

    if tongue_vis > 0.005:
        t_alpha = clamp_u8(opacity * tongue_vis)
        # Tongue dorsum sits inside oral floor behind lower teeth (z_peak=-0.12 at apex, -0.34 at lateral walls)
        tg_l = _proj_mouth_arch_x(-1.0, t_hw_b, head_yaw, yaw_scale, z_peak=-0.12, z_corner=-0.34)
        tg_r = _proj_mouth_arch_x(1.0, t_hw_b, head_yaw, yaw_scale, z_peak=-0.12, z_corner=-0.34)
        tg_tip_cx = _proj_mouth_arch_x(0.0, t_hw_b, head_yaw, yaw_scale, z_peak=-0.12, z_corner=-0.34)
        tg_base_cx = _proj_mouth_arch_x(0.0, t_hw_b, head_yaw, yaw_scale, z_peak=-0.28, z_corner=-0.34)
        p_tongue = skia.Path()
        p_tongue.moveTo(float(tg_l), bot_y + 1.5)
        p_tongue.cubicTo(
            float(tg_l * 0.55 + tg_tip_cx * 0.45), t_rise * 1.02,
            float(tg_r * 0.55 + tg_tip_cx * 0.45), t_rise * 1.02,
            float(tg_r), bot_y + 1.5,
        )
        p_tongue.close()
        t_sh = skia.GradientShader.MakeLinear(
            points=[skia.Point(float(tg_tip_cx), float(t_rise)), skia.Point(float(tg_base_cx), float(bot_y))],
            colors=[
                skia.ColorSetARGB(t_alpha, 214, 92, 108),
                skia.ColorSetARGB(t_alpha, 178, 56, 74),
                skia.ColorSetARGB(t_alpha, 128, 32, 46),
            ],
            positions=[0.0, 0.52, 1.0],
        )
        canvas.drawPath(p_tongue, skia.Paint(Shader=t_sh, AntiAlias=True))

        p_sulcus = skia.Path()
        p_sulcus.moveTo(float(tg_tip_cx), float(t_rise + (bot_y - t_rise) * 0.16))
        p_sulcus.lineTo(float(tg_base_cx), float(bot_y * 0.98))
        canvas.drawPath(
            p_sulcus,
            skia.Paint(
                Color=skia.ColorSetARGB(clamp_u8(56 * cav_op * tongue_vis), 98, 22, 34),
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(0.6, t_hw_b * 0.055),
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.4, t_hw_b * 0.035)),
                AntiAlias=True,
            ),
        )

    if lower_teeth_vis > 0.005:
        lt_band = max(1.2, teeth_band * 0.80)
        _draw_dental_arch(
            canvas, t_hw=t_hw * 0.92, teeth_top=bot_y - lt_band * 1.05,
            teeth_bot_mid=bot_y + 1.2, teeth_band=lt_band,
            opacity=opacity, vis=lower_teeth_vis, is_upper=False,
            head_yaw=head_yaw, yaw_scale=yaw_scale,
        )

    if teeth_vis > 0.005:
        teeth_top = cav_top - 1.0
        teeth_bot_mid = teeth_anchor_bot + teeth_band
        _draw_dental_arch(
            canvas, t_hw=t_hw, teeth_top=teeth_top,
            teeth_bot_mid=teeth_bot_mid, teeth_band=teeth_band,
            opacity=opacity, vis=teeth_vis, is_upper=True,
            head_yaw=head_yaw, yaw_scale=yaw_scale,
        )

    # Signature alveolar/dental tongue tip lift (`H` = L/TH) peeking cleanly right below upper incisors
    if tongue_tip_lift > 0.005 and tongue_vis > 0.005:
        tip_y = max(teeth_anchor_bot + teeth_band * 0.25, t_rise - teeth_band * 0.45 * tongue_tip_lift)
        tip_hw = max(1.2, t_hw_b * 0.52)
        tip_cx = _proj_mouth_arch_x(0.0, t_hw_b, head_yaw, yaw_scale, z_peak=-0.06, z_corner=-0.28)
        p_tip = skia.Path()
        p_tip.moveTo(float(tip_cx - tip_hw), float(bot_y * 0.65 + tip_y * 0.35))
        p_tip.quadTo(float(tip_cx), float(tip_y - teeth_band * 0.22 * tongue_tip_lift), float(tip_cx + tip_hw), float(bot_y * 0.65 + tip_y * 0.35))
        p_tip.close()
        canvas.drawPath(p_tip, skia.Paint(Color=skia.ColorSetARGB(clamp_u8(opacity * min(1.0, tongue_vis * tongue_tip_lift * 1.15)), 222, 108, 122), AntiAlias=True))

    # Soft overhanging upper-lip cast shadow across top neck of dental arch + crisp inner rim occlusion
    sh_drop = max(1.2, max(lip_w * 0.42, teeth_band * 0.34))
    p_lip_cast = skia.Path()
    p_lip_cast.moveTo(float(up_pts[0][0]), float(up_pts[0][1] - 2.0))
    for pt in up_pts[1:]:
        p_lip_cast.lineTo(float(pt[0]), float(pt[1] - 2.0))
    for pt in reversed(up_pts):
        p_lip_cast.lineTo(float(pt[0]), float(pt[1] + sh_drop))
    p_lip_cast.close()
    cast_sh = skia.GradientShader.MakeLinear(
        points=[skia.Point(0.0, float(cav_top)), skia.Point(0.0, float(teeth_anchor_bot + sh_drop))],
        colors=[
            skia.ColorSetARGB(clamp_u8(138 * cav_op), 50, 16, 24),
            skia.ColorSetARGB(clamp_u8(62 * cav_op), 72, 28, 38),
            skia.ColorSetARGB(0, 72, 28, 38),
        ],
        positions=[0.0, 0.52, 1.0],
    )
    canvas.drawPath(
        p_lip_cast,
        skia.Paint(
            Shader=cast_sh,
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.5, sh_drop * 0.26)),
            AntiAlias=True,
        ),
    )
    p_inner_top = skia.Path()
    p_inner_top.moveTo(*up_pts[0])
    for pt in up_pts[1:]:
        p_inner_top.lineTo(*pt)
    canvas.drawPath(
        p_inner_top,
        skia.Paint(
            Color=skia.ColorSetARGB(clamp_u8(78 * cav_op), 38, 10, 16),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(0.8, lip_w * 0.26),
            StrokeCap=skia.Paint.kRound_Cap,
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.4, lip_w * 0.12)),
            AntiAlias=True,
        ),
    )

    canvas.restore()

    # Build crisp sculpted vermilion lip ring AROUND the mouth opening (balanced fullness across open vowels)
    n_seg = len(up_pts) - 1
    up_outer: List[Tuple[float, float]] = []
    lo_outer: List[Tuple[float, float]] = []
    lip_full = max(0.65, min(1.50, float(getattr(config, "lip_fullness", 1.0)) if config is not None else 1.0))
    bow_h = lip_w * (1.16 if is_oval else 1.34) * max(0.75, float(up_lip_mul)) * lip_full
    lo_thick = lip_w * (1.42 if is_oval else 1.66) * max(0.70, float(lo_lip_mul)) * lip_full

    for i in range(n_seg + 1):
        u = -1.0 + 2.0 * (i / float(n_seg))
        au = abs(u)
        ux, uy = up_pts[i]
        lx, ly = lo_pts[i]
        up_env = max(0.0, 1.0 - au ** 2.0) ** 0.72
        lo_env = max(0.0, 1.0 - au ** 2.0) ** 0.62
        bow = (0.94 + 0.12 * math.exp(-((au - 0.22) / 0.20) ** 2) - 0.06 * math.exp(-(au / 0.12) ** 2)) if is_oval else (0.90 + 0.22 * math.exp(-((au - 0.22) / 0.19) ** 2) - 0.14 * math.exp(-(au / 0.12) ** 2))
        up_outer.append((ux, uy - bow_h * (0.018 + 0.982 * up_env) * bow))
        lo_outer.append((lx, ly + lo_thick * (0.018 + 0.982 * lo_env)))

    _draw_under_lip_shadow(
        canvas, hw, lo_outer, lo_thick, cav_op,
        config=config, head_yaw=head_yaw, yaw_scale=yaw_scale,
    )

    # Upper lip vermilion gradient (crisp Cupid's bow definition, zero outer mud blur)
    p_up_lip = skia.Path()
    p_up_lip.moveTo(*up_outer[0])
    for pt in up_outer[1:]:
        p_up_lip.lineTo(*pt)
    for pt in reversed(up_pts):
        p_up_lip.lineTo(*pt)
    p_up_lip.close()
    uv_sh = skia.GradientShader.MakeLinear(
        points=[skia.Point(0.0, float(cav_top - bow_h * 1.15)), skia.Point(0.0, float(cav_top + 1.5))],
        colors=[_parse_color(muted_lip, cav_op * 0.86), _parse_color(muted_lip, cav_op * 0.98)],
        positions=[0.0, 1.0],
    )
    canvas.drawPath(
        p_up_lip,
        skia.Paint(
            Shader=uv_sh,
            AntiAlias=True,
        ),
    )

    # Lower lip vermilion pillow (crisp contoured fullness with warm shaded highlight)
    p_lo_lip = skia.Path()
    p_lo_lip.moveTo(*lo_pts[0])
    for pt in lo_pts[1:]:
        p_lo_lip.lineTo(*pt)
    for pt in reversed(lo_outer):
        p_lo_lip.lineTo(*pt)
    p_lo_lip.close()
    lv_sh = skia.GradientShader.MakeLinear(
        points=[skia.Point(0.0, float(bot_y * 0.88)), skia.Point(0.0, float(bot_y + lo_thick * 1.12))],
        colors=[
            _parse_color(muted_lip, cav_op * 0.96),
            _parse_color(cushion_lip, cav_op * 0.92),
            _parse_color(cushion_lip, cav_op * 0.78),
        ],
        positions=[0.0, 0.52, 1.0],
    )
    canvas.drawPath(
        p_lo_lip,
        skia.Paint(
            Shader=lv_sh,
            AntiAlias=True,
        ),
    )

    _draw_lip_detail_highlights(
        canvas, lo_pts, lo_outer,
        p_lo_clip=p_lo_lip,
        hw=hw, thickness_ref=lip_w * 1.15,
        cushion_color=cushion_lip, eff_a=cav_op,
    )

    # Subtle corner dimple shadows
    if not is_oval:
        for cx_c, cy_c in (up_pts[0], up_pts[-1]):
            r_c = max(0.8, lip_w * 0.58)
            c_sh = skia.GradientShader.MakeRadial(
                center=(float(cx_c), float(cy_c)),
                radius=float(r_c),
                colors=[_parse_color(seam_lip, cav_op * 0.24), _parse_color(seam_lip, 0.0)],
                positions=[0.0, 1.0],
            )
            canvas.drawCircle(float(cx_c), float(cy_c), float(r_c), skia.Paint(Shader=c_sh, AntiAlias=True))


def _apply_mouth_yaw(canvas: skia.Canvas, node: Any) -> Tuple[float, float]:
    """Applies horizontal cosine foreshortening around mouth center under head yaw and returns `(yaw_scale, head_yaw)`."""
    ys = max(0.55, min(1.05, float(getattr(node, "yaw_scale", 1.0))))
    hy = max(-1.0, min(1.0, float(getattr(node, "head_yaw", 0.0))))
    if abs(ys - 1.0) > 1e-3:
        canvas.scale(ys, 1.0)
    return ys, hy


class PuppetSmile(Node):
    """Expressive 2.5D human smile primitive with recessed oral cavity, scalloped teeth arch, and sculpted lips."""

    def __init__(self, width: float, height: float, open_mouth: bool = True, config: Optional[Any] = None, **kwargs):
        """Initialize instance state."""
        self.config = config
        super().__init__(**kwargs)
        self.width = width
        self.height = height
        self.open_mouth = open_mouth
        self.yaw_scale: float = 1.0

    def _draw_open_smile(self, canvas: skia.Canvas, hw: float, h: float, ys: float, hy: float) -> None:
        """Renders sculpted 2.5D open smile with anatomical Cupid's bow and buccal corridor teeth."""
        eff_a = self.opacity / 255.0
        muted_lip, seam_lip, cushion_lip = _lip_palette(self.color, self.config)
        up_pts, lo_pts, min_up_y, max_up_y, bot_y = _sample_anatomical_open_mouth(
            hw=hw, h_open=h * 0.92, roundness=0.0, smile_bias=0.58, tuck=0.0,
            head_yaw=hy, yaw_scale=ys,
        )
        _draw_sculpted_open_mouth(
            canvas, hw, up_pts, lo_pts,
            cav_top=min_up_y, teeth_anchor_bot=max_up_y, bot_y=bot_y,
            lip_w=h * 0.235, teeth_band=h * 0.24, t_hw=hw * 1.03,
            teeth_vis=1.0, tongue_vis=0.86, lower_teeth_vis=0.78,
            t_hw_b=hw * 0.56, t_rise=bot_y * 0.42,
            muted_lip=muted_lip, seam_lip=seam_lip, cushion_lip=cushion_lip,
            opacity=self.opacity, eff_a=eff_a, cav_op=eff_a, is_oval=False,
            config=self.config, head_yaw=hy, yaw_scale=ys,
        )

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the smile onto `surface`."""
        if not self.visible or self.opacity <= 0:
            return
        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        w, h = max(2.0, self.width * sc), max(2.0, self.height * sc)
        hw = w * 0.5
        canvas = surface.canvas if hasattr(surface, "canvas") else surface
        canvas.save()
        canvas.translate(float(cx), float(cy))
        if abs(self.rotation) > 0.01:
            canvas.rotate(self.rotation)
        ys, hy = _apply_mouth_yaw(canvas, self)
        if self.open_mouth:
            self._draw_open_smile(canvas, hw, h, ys, hy)
        else:
            eff_a = self.opacity / 255.0
            muted_lip, seam_lip, cushion_lip = _lip_palette(self.color, self.config)
            _draw_closed_lips(
                canvas, hw, max(1.0, h * 0.30), h * 0.26, muted_lip, seam_lip, eff_a, cushion_lip,
                config=self.config, head_yaw=hy, yaw_scale=ys,
            )
        canvas.restore()


class PuppetFrown(Node):
    """Sculpted downturned sad mouth primitive with tapered corners and lower-lip tension."""

    def __init__(self, width: float, height: float, thickness: float = 0.02, config: Optional[Any] = None, **kwargs):
        """Initialize instance state."""
        self.config = config
        super().__init__(**kwargs)
        self.width = width
        self.height = height
        self.thickness = thickness

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the frown curve onto `surface`."""
        if not self.visible or self.opacity <= 0:
            return
        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        w = max(2.0, self.width * sc)
        hw, h = w * 0.5, max(2.0, self.height * sc)
        eff_a = self.opacity / 255.0
        muted_lip, seam_lip, cushion_lip = _lip_palette(self.color, self.config)
        canvas = surface.canvas if hasattr(surface, "canvas") else surface
        canvas.save()
        canvas.translate(float(cx), float(cy))
        if abs(self.rotation) > 0.01:
            canvas.rotate(self.rotation)
        ys, hy = _apply_mouth_yaw(canvas, self)
        _draw_closed_lips(
            canvas, hw, max(1.0, h * 0.46), -h * 0.44, muted_lip, seam_lip, eff_a, cushion_lip,
            config=self.config, head_yaw=hy, yaw_scale=ys,
        )
        canvas.restore()


class PuppetOpenMouth(Node):
    """Surprised 2.5D open gasp mouth with recessed cavity, scalloped upper teeth, tongue, and soft feathered lips."""

    def __init__(self, radius: float, config: Optional[Any] = None, **kwargs):
        """Initialize instance state."""
        self.config = config
        super().__init__(**kwargs)
        self.radius = radius

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the open gasp mouth onto `surface`."""
        if not self.visible or self.opacity <= 0:
            return
        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        r = max(1.0, self.radius * sc)
        w, h = max(2.0, r * 2.15), max(2.0, r * 1.72)
        hw, hh = w * 0.5, h * 0.5
        eff_a = self.opacity / 255.0
        muted_lip, seam_lip, cushion_lip = _lip_palette(self.color, self.config)
        canvas = surface.canvas if hasattr(surface, "canvas") else surface
        canvas.save()
        canvas.translate(float(cx), float(cy))
        if abs(self.rotation) > 0.01:
            canvas.rotate(self.rotation)
        ys, hy = _apply_mouth_yaw(canvas, self)

        n_seg = 28
        up_pts, lo_pts = [], []
        for i in range(n_seg + 1):
            u = -1.0 + 2.0 * (i / float(n_seg))
            px = _proj_mouth_arch_x(u, hw, hy, ys, z_peak=0.08, z_corner=-0.12)
            dy = hh * math.sqrt(max(0.0, 1.0 - u * u))
            up_pts.append((px, -dy))
            lo_pts.append((px, dy))

        _draw_sculpted_open_mouth(
            canvas, hw, up_pts, lo_pts,
            cav_top=-hh, teeth_anchor_bot=-hh, bot_y=hh,
            lip_w=h * 0.195, teeth_band=h * 0.16, t_hw=hw * 1.00,
            teeth_vis=0.86, tongue_vis=0.84, lower_teeth_vis=0.65,
            t_hw_b=hw * 0.60, t_rise=hh * 0.34,
            muted_lip=muted_lip, seam_lip=seam_lip, cushion_lip=cushion_lip,
            opacity=self.opacity, eff_a=eff_a, cav_op=eff_a, is_oval=True,
            config=self.config, head_yaw=hy, yaw_scale=ys,
        )
        canvas.restore()


class PuppetSmirk(Node):
    """Wry asymmetric 2.5D smirk with tapered corners and subtle cheek-fold accent for thinking poses."""

    def __init__(self, width: float, height: float, config: Optional[Any] = None, **kwargs):
        """Initialize instance state."""
        self.config = config
        super().__init__(**kwargs)
        self.width = width
        self.height = height

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders the asymmetric smirk onto `surface`."""
        if not self.visible or self.opacity <= 0:
            return
        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        w, h = max(2.0, self.width * sc), max(2.0, self.height * sc)
        hw = w * 0.5
        eff_a = self.opacity / 255.0
        muted_lip, seam_lip, cushion_lip = _lip_palette(self.color, self.config)
        canvas = surface.canvas if hasattr(surface, "canvas") else surface
        canvas.save()
        canvas.translate(float(cx), float(cy))
        if abs(self.rotation) > 0.01:
            canvas.rotate(self.rotation)
        ys, hy = _apply_mouth_yaw(canvas, self)

        thick_sm = max(1.0, h * 0.44)
        smile_sm = h * 0.14
        tilt_sm = -h * 0.24
        _draw_closed_lips(
            canvas, hw, thick_sm, smile_sm, muted_lip, seam_lip, eff_a, cushion_lip,
            base_y_tilt=tilt_sm, config=self.config, head_yaw=hy, yaw_scale=ys,
        )

        # Anchor cheek fold strictly to projected lifted corner `(rx_sm, ry_sm)` in 3D space with soft end fades
        rx_sm = _proj_mouth_arch_x(1.0, hw, hy, ys, z_peak=0.06, z_corner=-0.18)
        ry_sm = _eval_seam_wave(1.0, max(1.35, thick_sm * 1.28), smile_sm) + tilt_sm
        dx_top = _proj_mouth_arch_x(1.03, hw, hy, ys, z_peak=0.06, z_corner=-0.22)
        dx_mid = _proj_mouth_arch_x(1.09, hw, hy, ys, z_peak=0.06, z_corner=-0.26)
        dx_bot = _proj_mouth_arch_x(1.03, hw, hy, ys, z_peak=0.06, z_corner=-0.22)
        dy_span = max(1.2, h * 0.17)
        y_top_d, y_mid_d, y_bot_d = ry_sm - dy_span * 1.05, ry_sm - dy_span * 0.10, ry_sm + dy_span * 0.85

        p_dimple = skia.Path()
        p_dimple.moveTo(float(dx_top), float(y_top_d))
        p_dimple.quadTo(float(dx_mid), float(y_mid_d), float(dx_bot), float(y_bot_d))
        dimp_grad = skia.GradientShader.MakeLinear(
            points=[skia.Point(float(dx_top), float(y_top_d)), skia.Point(float(dx_bot), float(y_bot_d))],
            colors=[
                _parse_color(seam_lip, 0.0),
                _parse_color(seam_lip, eff_a * 0.30),
                _parse_color(seam_lip, 0.0),
            ],
            positions=[0.0, 0.50, 1.0],
        )
        canvas.drawPath(
            p_dimple,
            skia.Paint(
                Shader=dimp_grad,
                Style=skia.Paint.kStroke_Style,
                StrokeWidth=max(0.45, h * 0.085),
                StrokeCap=skia.Paint.kRound_Cap,
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.25, h * 0.04)),
                AntiAlias=True,
            ),
        )
        canvas.restore()


class PuppetPill(Node):
    """Sculpted closed neutral lips or tense compressed grimace primitive."""

    def __init__(self, width: float, height: float, tense: bool = False, config: Optional[Any] = None, **kwargs):
        """Initialize instance state."""
        self.config = config
        super().__init__(**kwargs)
        self.width = width
        self.height = height
        self.tense = tense

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders sculpted closed lips onto `surface`."""
        if not self.visible or self.opacity <= 0:
            return
        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        w, h = max(1.0, float(self.width * sc)), max(0.6, float(self.height * sc))
        if w <= 0.2:
            return
        eff_a = self.opacity / 255.0
        muted_lip, seam_lip, cushion_lip = _lip_palette(self.color, self.config)
        canvas = surface.canvas if hasattr(surface, "canvas") else surface
        canvas.save()
        canvas.translate(float(cx), float(cy))
        if abs(self.rotation) > 0.01:
            canvas.rotate(self.rotation)
        ys, hy = _apply_mouth_yaw(canvas, self)

        hw = w * 0.5
        if self.tense:
            tense_seam = (clamp_u8(seam_lip[0] * 0.85), clamp_u8(seam_lip[1] * 0.82), clamp_u8(seam_lip[2] * 0.82))
            _draw_closed_lips(
                canvas, hw, max(0.9, float(h) * 0.36), -float(h) * 0.24, muted_lip, tense_seam, eff_a, cushion_lip,
                config=self.config, head_yaw=hy, yaw_scale=ys,
            )
        else:
            _draw_closed_lips(
                canvas, hw, max(1.0, float(h) * 0.62), float(h) * 0.18, muted_lip, seam_lip, eff_a, cushion_lip,
                config=self.config, head_yaw=hy, yaw_scale=ys,
            )
        canvas.restore()


# 9 Artist-Sculpted Studio Viseme Poses (Preston-Blair / Rhubarb):
# (openness, width_scale, roundness, corner_lift, up_lip_mul, lo_lip_mul, teeth_up_vis, teeth_lo_vis, tongue_vis, tongue_tip_lift, bite_tuck, pressed_seal)
_VISEME_STUDIO_POSES: Dict[str, Tuple[float, ...]] = {
    "X": (0.00, 1.00, 0.00, 0.26, 1.00, 1.04, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00),  # Rest warm lips
    "A": (0.00, 1.00, 0.00, 0.04, 0.88, 0.86, 0.00, 0.00, 0.00, 0.00, 0.20, 1.00),  # Pressed M / B / P
    "B": (0.20, 1.03, 0.04, 0.18, 0.96, 1.00, 0.78, 0.46, 0.06, 0.00, 0.00, 0.00),  # Relaxed consonant / EE / S / T / K
    "C": (0.42, 1.04, 0.12, 0.22, 1.00, 1.04, 0.84, 0.62, 0.40, 0.04, 0.00, 0.00),  # Mid open E / AE
    "D": (0.68, 0.98, 0.20, 0.16, 1.04, 1.08, 0.82, 0.78, 0.62, 0.06, 0.00, 0.00),  # Conversational open AA / AH
    "E": (0.44, 0.84, 0.66, 0.06, 1.08, 1.12, 0.30, 0.26, 0.22, 0.00, 0.00, 0.00),  # Rounded mid O / ER
    "F": (0.24, 0.76, 0.92, 0.03, 1.14, 1.20, 0.00, 0.00, 0.00, 0.00, 0.08, 0.00),  # Pursed OO / UW / W
    "G": (0.13, 1.00, 0.04, 0.10, 1.02, 0.82, 0.92, 0.00, 0.00, 0.00, 0.64, 0.00),  # Upper teeth resting on tucked lower lip F / V
    "H": (0.36, 1.03, 0.08, 0.18, 1.00, 1.04, 0.84, 0.38, 0.90, 0.74, 0.00, 0.00),  # Tongue lift behind teeth L / TH
}


def resolve_viseme_pose(
    viseme_from: str = "X",
    viseme_to: str = "X",
    blend: float = 0.0,
) -> Tuple[float, ...]:
    """Interpolates vertex-morphed viseme studio controls continuously between two Rhubarb codes."""
    p0 = _VISEME_STUDIO_POSES.get((viseme_from or "X").upper()[:1], _VISEME_STUDIO_POSES["X"])
    p1 = _VISEME_STUDIO_POSES.get((viseme_to or "X").upper()[:1], p0)
    b = max(0.0, min(1.0, float(blend)))
    return tuple(a * (1.0 - b) + c * b for a, c in zip(p0, p1))


class PuppetTalkingMouth(Node):
    """Parametric & 9-viseme studio-morphed 2.5D mouth with scalloped teeth, tongue-tip, and F/V lip tuck."""

    def __init__(
        self,
        width: float,
        height: float,
        openness: float = 0.0,
        width_factor: float = 1.0,
        smile: float = 0.20,
        lip_tuck: float = 0.0,
        viseme_from: Optional[str] = None,
        viseme_to: Optional[str] = None,
        viseme_blend: float = 0.0,
        config: Optional[Any] = None,
        **kwargs,
    ):
        """Initialize talking mouth parameters."""
        self.config = config
        super().__init__(**kwargs)
        self.width = float(width)
        self.height = float(height)
        self.openness = max(0.0, min(1.0, float(openness)))
        self.width_factor = max(0.65, min(1.35, float(width_factor)))
        self.smile = float(smile)
        self.lip_tuck = max(0.0, min(1.0, float(lip_tuck)))
        self.viseme_from: Optional[str] = viseme_from
        self.viseme_to: Optional[str] = viseme_to
        self.viseme_blend: float = max(0.0, min(1.0, float(viseme_blend)))

    def draw(self, surface: Surface, camera=None) -> None:
        """Renders crisp sculpted 2.5D lips morphed across 9 Preston-Blair viseme poses or continuous parameters."""
        if not self.visible or self.opacity <= 0:
            return
        cx, cy, sc = self.resolve_screen_transform(surface, camera)
        vf_code = getattr(self, "viseme_from", None)
        if vf_code:
            (
                v_op, v_wf, roundness, c_lift_v,
                up_mul, lo_mul, v_teeth_up, v_teeth_lo,
                v_tongue, v_tip_lift, tuck, pressed_seal,
            ) = resolve_viseme_pose(vf_code, getattr(self, "viseme_to", None) or vf_code, getattr(self, "viseme_blend", 0.0))
            # Respect fused Rhubarb + acoustic syllable openness directly while letting pose drive shape/tuck/teeth
            op = max(0.0, min(1.0, float(self.openness)))
            wf_raw = 0.80 * v_wf + 0.20 * float(self.width_factor)
            # Relax wide lateral spread cleanly when jaw is nearly closed on pauses
            w_act = max(0.0, min(1.0, op / 0.14))
            wf = max(0.68, min(1.32, 1.0 + (wf_raw - 1.0) * (0.35 + 0.65 * w_act)))
        else:
            op = max(0.0, min(1.0, float(self.openness)))
            wf = max(0.65, min(1.35, float(self.width_factor)))
            tuck = max(0.0, min(1.0, float(getattr(self, "lip_tuck", 0.0))))
            roundness = max(0.0, min(1.0, (0.94 - wf) / 0.24))
            c_lift_v = 0.22
            up_mul, lo_mul = 1.0, 1.0
            v_teeth_up = max(0.0, 1.0 - roundness * 0.85)
            v_teeth_lo = max(0.0, min(1.0, op / 0.45)) * (1.0 - roundness * 0.80) * (1.0 - tuck)
            v_tongue = max(0.0, min(1.0, op / 0.35)) * max(0.0, min(1.0, (0.55 - tuck) / 0.25))
            v_tip_lift = 0.0
            pressed_seal = max(0.0, min(1.0, tuck * (1.0 - op * 4.0))) if op < 0.08 else 0.0

        # Rounding-aware FACS zygomaticus corner spread (smiles widen subtly on unrounded vowels; fades smoothly on O/W)
        emo_width = 1.0 + max(-0.07, min(0.11, float(self.smile) * 0.16)) * (1.0 - 0.80 * roundness)
        w = max(2.2, self.width * sc * wf * emo_width * (1.0 - 0.05 * op))
        hw = w * 0.5
        eff_a = self.opacity / 255.0
        muted_lip, seam_lip, cushion_lip = _lip_palette(self.color, self.config)
        canvas = surface.canvas if hasattr(surface, "canvas") else surface
        canvas.save()
        canvas.translate(float(cx), float(cy))
        if abs(self.rotation) > 0.01:
            canvas.rotate(self.rotation)
        ys, hy = _apply_mouth_yaw(canvas, self)

        h_open = max(0.8, self.height * sc * (0.06 + 1.55 * op))
        closed_thick = max(1.1, self.height * sc * (0.27 + 0.04 * tuck) * (0.5 * up_mul + 0.5 * lo_mul))
        sm_cl = max(-0.55, min(0.75, float(self.smile)))
        if sm_cl >= 0.0:
            closed_lift = self.height * sc * (0.04 + 0.28 * sm_cl + 0.05 * c_lift_v) * (1.0 - 0.82 * max(tuck, pressed_seal))
        else:
            closed_lift = self.height * sc * (0.04 + 0.34 * sm_cl + 0.03 * c_lift_v) * (1.0 - 0.72 * max(tuck, pressed_seal))

        if op <= 0.03:
            _draw_closed_lips(
                canvas, hw, closed_thick, closed_lift, muted_lip, seam_lip, eff_a, cushion_lip,
                config=self.config, head_yaw=hy, yaw_scale=ys,
            )
            canvas.restore()
            return

        # Morph continuously out of the exact closed parting curve `mid_y(u)` so there is ZERO double mouth or seam mismatch
        smile_bias = max(-0.55, min(0.75, 0.85 * float(self.smile) + 0.15 * c_lift_v))
        up_open, lo_open, _, _, _ = _sample_anatomical_open_mouth(
            hw=hw, h_open=h_open, roundness=roundness, smile_bias=smile_bias, tuck=tuck,
            head_yaw=hy, yaw_scale=ys,
        )
        t_center = max(0.0, min(1.0, (op - 0.03) / 0.16))
        t_center = t_center * t_center * (3.0 - 2.0 * t_center)
        gap_scale = max(0.0, min(1.0, (op - 0.03) / 0.11))
        gap_scale = gap_scale * gap_scale * (3.0 - 2.0 * gap_scale)

        n_m = len(up_open) - 1
        half_t_cl = max(1.35, closed_thick * 1.28)
        up_pts: List[Tuple[float, float]] = []
        lo_pts: List[Tuple[float, float]] = []
        min_up_y = 1e9
        for idx_u in range(n_m + 1):
            u = -1.0 + 2.0 * (idx_u / float(n_m))
            px = up_open[idx_u][0]
            mid_cl_y = _eval_seam_wave(u, half_t_cl, closed_lift)
            open_c_y = 0.5 * (up_open[idx_u][1] + lo_open[idx_u][1])
            half_gap = 0.5 * max(0.0, lo_open[idx_u][1] - up_open[idx_u][1]) * gap_scale
            cy_m = (1.0 - t_center) * mid_cl_y + t_center * open_c_y
            py_u = cy_m - half_gap
            py_l = cy_m + half_gap
            if py_u < min_up_y:
                min_up_y = py_u
            up_pts.append((px, py_u))
            lo_pts.append((px, py_l))

        max_up_y = up_pts[n_m // 2][1]
        bot_y = lo_pts[n_m // 2][1]
        lip_w_open = self.height * sc * (0.24 + 0.03 * op)
        lip_w_cl = half_t_cl / 1.32
        lip_w_eff = (1.0 - t_center) * lip_w_cl + t_center * lip_w_open

        seam_res = eff_a * (1.0 - gap_scale)
        tooth_open_gate = max(min(1.0, tuck * 2.5), min(1.0, op / 0.18))
        jaw_lo_gate = max(0.0, min(1.0, op / 0.25))
        teeth_vis = max(0.0, min(1.0, v_teeth_up * gap_scale * tooth_open_gate))
        teeth_band = min(self.height * sc * 0.25, max(1.0, h_open * 0.22) * (1.0 + 0.30 * tuck)) * (0.20 + 0.80 * teeth_vis)
        tongue_vis = max(0.0, min(1.0, v_tongue * gap_scale))
        lower_t_vis = max(0.0, min(1.0, v_teeth_lo * gap_scale * jaw_lo_gate))
        _draw_sculpted_open_mouth(
            canvas, hw, up_pts, lo_pts,
            cav_top=min_up_y, teeth_anchor_bot=max_up_y, bot_y=bot_y,
            lip_w=lip_w_eff, teeth_band=teeth_band, t_hw=hw * (1.03 - 0.06 * roundness),
            teeth_vis=teeth_vis, tongue_vis=tongue_vis, lower_teeth_vis=lower_t_vis,
            t_hw_b=hw * (0.56 - 0.10 * roundness), t_rise=bot_y - h_open * (0.24 + 0.10 * op),
            muted_lip=muted_lip, seam_lip=seam_lip, cushion_lip=cushion_lip,
            opacity=self.opacity, eff_a=eff_a, cav_op=eff_a, is_oval=(roundness > 0.65),
            config=self.config, head_yaw=hy, yaw_scale=ys,
            up_lip_mul=up_mul, lo_lip_mul=lo_mul, tongue_tip_lift=v_tip_lift,
        )

        # Residual parting crease along the exact center of the crack while lips just begin parting (`op <= 0.14`)
        if seam_res > 0.02:
            p_cr = skia.Path()
            m_pts = [(0.5 * (up_pts[k][0] + lo_pts[k][0]), 0.5 * (up_pts[k][1] + lo_pts[k][1])) for k in range(n_m + 1)]
            p_cr.moveTo(float(m_pts[0][0]), float(m_pts[0][1]))
            for k in range(1, n_m):
                p_cr.quadTo(
                    float(m_pts[k][0]), float(m_pts[k][1]),
                    float(0.5 * (m_pts[k][0] + m_pts[k + 1][0])),
                    float(0.5 * (m_pts[k][1] + m_pts[k + 1][1])),
                )
            p_cr.lineTo(float(m_pts[-1][0]), float(m_pts[-1][1]))
            x0_c, x1_c = float(m_pts[0][0]), float(m_pts[-1][0])
            sp_c = max(1e-3, x1_c - x0_c)
            uc_c = max(0.22, min(0.78, (float(m_pts[n_m // 2][0]) - x0_c) / sp_c))
            cr_grad = skia.GradientShader.MakeLinear(
                points=[skia.Point(x0_c, float(m_pts[0][1])), skia.Point(x1_c, float(m_pts[-1][1]))],
                colors=[
                    _parse_color(seam_lip, seam_res * 0.18),
                    _parse_color(seam_lip, seam_res * 0.68),
                    _parse_color(seam_lip, seam_res * 0.78),
                    _parse_color(seam_lip, seam_res * 0.68),
                    _parse_color(seam_lip, seam_res * 0.18),
                ],
                positions=[0.0, max(0.06, uc_c - 0.28), uc_c, min(0.94, uc_c + 0.28), 1.0],
            )
            canvas.drawPath(
                p_cr,
                skia.Paint(
                    Shader=cr_grad,
                    Style=skia.Paint.kStroke_Style,
                    StrokeWidth=max(0.50, closed_thick * 0.14),
                    StrokeCap=skia.Paint.kRound_Cap,
                    MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.22, closed_thick * 0.042)),
                    AntiAlias=True,
                ),
            )
        canvas.restore()


__all__ = [
    "PuppetFrown",
    "PuppetOpenMouth",
    "PuppetPill",
    "PuppetSmile",
    "PuppetSmirk",
    "PuppetTalkingMouth",
    "_get_smile_path",
    "resolve_viseme_pose",
]
