"""
Stylized sculpted vector leg, trouser-hem, and shoe/foot rendering for rigged 2D characters.
"""

import math
from typing import Any, Dict, Tuple
import skia

from engine.core.surface import Surface, _parse_color
from ._limb_mesh import render_deformable_limb
from .._opts import expose_opts_signature, extract_opts, rgb_luminance, shade_rgb
from ..types import ShirtStyle


def _resolve_outward_sign(u1y: float, is_left: bool) -> float:
    """Determines whether `+n = (-u1y, u1x)` or `-n` points anatomically outward for a foot."""
    nx = -u1y
    outward_x = -1.0 if is_left else 1.0
    if abs(nx) > 1e-4:
        return 1.0 if (nx * outward_x) >= 0.0 else -1.0
    return 1.0 if not is_left else -1.0


def _shoe_pt(
    ankle_px: Tuple[float, float], u1: Tuple[float, float], out_n: Tuple[float, float],
    r: float, f: float, s: float,
) -> Tuple[float, float]:
    """Maps shoe-local `(forward, side)` normalized coords to pixel coordinates."""
    return (
        ankle_px[0] + (f * u1[0] + s * out_n[0]) * r,
        ankle_px[1] + (f * u1[1] + s * out_n[1]) * r,
    )


def _build_shoe_path(
    ankle_px: Tuple[float, float], u1: Tuple[float, float], out_n: Tuple[float, float],
    r: float, is_dress: bool = False,
) -> skia.Path:
    """Builds a sculpted 3/4-front shoe silhouette tucked smoothly beneath the trouser cuff."""
    if is_dress:
        # Tailored executive dress shoe: sleek collar, sculpted medial arch, tapered almond toe
        s_col_in, s_col_out = -0.64, 0.66
        s_lat, s_med = 0.82, -0.66
        s_toe_out, s_toe_in = 0.48, -0.36
        tip_f, tip_s = 1.055, 0.06
        arch_f, arch_s = 0.14, -0.60
    else:
        # Clean court sneaker: structured sidewall, rounded toe box
        s_col_in, s_col_out = -0.66, 0.68
        s_lat, s_med = 0.90, -0.74
        s_toe_out, s_toe_in = 0.64, -0.50
        tip_f, tip_s = 1.04, 0.07
        arch_f, arch_s = 0.10, -0.68

    path = skia.Path()
    path.moveTo(*_shoe_pt(ankle_px, u1, out_n, r, -0.54, s_col_in))
    path.lineTo(*_shoe_pt(ankle_px, u1, out_n, r, -0.54, s_col_out))
    path.cubicTo(
        *_shoe_pt(ankle_px, u1, out_n, r, -0.22, s_col_out + 0.04),
        *_shoe_pt(ankle_px, u1, out_n, r, 0.14, s_lat * 0.94),
        *_shoe_pt(ankle_px, u1, out_n, r, 0.50, s_lat),
    )
    path.cubicTo(
        *_shoe_pt(ankle_px, u1, out_n, r, 0.78, s_lat * 0.96),
        *_shoe_pt(ankle_px, u1, out_n, r, 0.95, s_toe_out + 0.08),
        *_shoe_pt(ankle_px, u1, out_n, r, 0.985, s_toe_out),
    )
    path.cubicTo(
        *_shoe_pt(ankle_px, u1, out_n, r, tip_f, s_toe_out * 0.55),
        *_shoe_pt(ankle_px, u1, out_n, r, tip_f, s_toe_in * 0.45),
        *_shoe_pt(ankle_px, u1, out_n, r, 0.985, s_toe_in),
    )
    path.cubicTo(
        *_shoe_pt(ankle_px, u1, out_n, r, 0.92, s_med - 0.02),
        *_shoe_pt(ankle_px, u1, out_n, r, 0.52, s_med),
        *_shoe_pt(ankle_px, u1, out_n, r, arch_f, arch_s),
    )
    path.cubicTo(
        *_shoe_pt(ankle_px, u1, out_n, r, -0.14, arch_s - 0.01),
        *_shoe_pt(ankle_px, u1, out_n, r, -0.34, s_col_in),
        *_shoe_pt(ankle_px, u1, out_n, r, -0.54, s_col_in),
    )
    path.close()
    return path


def _draw_shoe_shadow_and_base(
    canvas: skia.Canvas, shoe_path: skia.Path, ankle_px: Tuple[float, float], u1: Tuple[float, float],
    out_n: Tuple[float, float], foot_r: float, shoe_color: Tuple[int, int, int], eff_a: float,
) -> None:
    """Draws the grounded floor contact oval shadow and solid shoe upper fill."""
    sh_off = max(0.7, foot_r * 0.14)
    canvas.save()
    canvas.translate(u1[0] * sh_off, u1[1] * sh_off)
    canvas.drawPath(shoe_path, skia.Paint(
        Color=_parse_color((6, 8, 16, int(round(52 * eff_a)))),
        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.9, foot_r * 0.16)), AntiAlias=True,
    ))
    canvas.restore()
    # Tight crisp floor contact ellipse directly under outsole
    cx, cy = _shoe_pt(ankle_px, u1, out_n, foot_r, 1.03, 0.08)
    rx, ry = max(1.5, foot_r * 0.72), max(0.7, foot_r * 0.12)
    canvas.save()
    canvas.translate(float(cx), float(cy))
    canvas.rotate(math.degrees(math.atan2(u1[1], u1[0])) - 90.0)
    canvas.drawOval(
        skia.Rect.MakeLTRB(-rx, -ry, rx, ry),
        skia.Paint(
            Color=_parse_color((4, 6, 12, int(round(62 * eff_a)))),
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.5, foot_r * 0.06)),
            AntiAlias=True,
        ),
    )
    canvas.restore()
    canvas.drawPath(shoe_path, skia.Paint(Color=_parse_color(shoe_color, eff_a), Style=skia.Paint.kFill_Style, AntiAlias=True))


def _draw_dress_shoe_details(
    canvas: skia.Canvas, ankle_px: Tuple[float, float], u1: Tuple[float, float], out_n: Tuple[float, float],
    foot_r: float, shoe_color: Tuple[int, int, int], lum: float, eff_a: float, is_back: bool,
) -> None:
    """Draws tailored Oxford vamp quarters, lace bars, cap-toe seam, specular leather sheen, and stacked welt sole."""
    if not is_back:
        # 1. Polished calfskin toe-cap & vamp specular reflection (subtle studio gloss preserving deep black leather)
        cap_c = _shoe_pt(ankle_px, u1, out_n, foot_r, 0.58, 0.08)
        cap_r = max(1.5, foot_r * 0.54)
        cap_a = int(round((26 if lum < 45 else 34) * eff_a))
        cap_grad = skia.GradientShader.MakeRadial(
            skia.Point(*cap_c), float(cap_r),
            [_parse_color((255, 250, 244, cap_a)), _parse_color((255, 250, 244, 0))],
            [0.0, 1.0], skia.TileMode.kClamp,
        )
        canvas.drawCircle(float(cap_c[0]), float(cap_c[1]), float(cap_r), skia.Paint(Shader=cap_grad, AntiAlias=True))

        # 2. Instep tongue shading & quarter-panel V-seam descending beneath trouser hem
        seam_dark = (6, 6, 10, int(round(92 * eff_a))) if lum < 55 else (*shade_rgb(shoe_color, 0.42), int(round(125 * eff_a)))
        seam_hi = (255, 250, 244, int(round((14 if lum < 55 else 26) * eff_a)))
        sw_fine = max(0.50, foot_r * 0.042)

        # Curved stitched cap-toe line across forefoot
        cap_line = skia.Path()
        cap_line.moveTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, 0.48, -0.80))
        cap_line.quadTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, 0.54, 0.06), *_shoe_pt(ankle_px, u1, out_n, foot_r, 0.48, 0.88))
        canvas.drawPath(cap_line, skia.Paint(Color=_parse_color(seam_dark), Style=skia.Paint.kStroke_Style, StrokeWidth=sw_fine * 1.15, AntiAlias=True))
        cap_bevel = skia.Path()
        cap_bevel.moveTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, 0.505, -0.78))
        cap_bevel.quadTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, 0.565, 0.06), *_shoe_pt(ankle_px, u1, out_n, foot_r, 0.505, 0.86))
        canvas.drawPath(cap_bevel, skia.Paint(Color=_parse_color(seam_hi), Style=skia.Paint.kStroke_Style, StrokeWidth=sw_fine * 0.80, AntiAlias=True))

        # Subtle instep throat / Oxford vamp seam & tonal lace bars
        tongue_shade = skia.Path()
        tongue_shade.moveTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, -0.35, -0.15))
        tongue_shade.lineTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, 0.14, -0.09))
        tongue_shade.quadTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, 0.21, 0.05), *_shoe_pt(ankle_px, u1, out_n, foot_r, 0.14, 0.19))
        tongue_shade.lineTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, -0.35, 0.24))
        tongue_shade.close()
        canvas.drawPath(tongue_shade, skia.Paint(Color=_parse_color((0, 0, 0, int(round(44 * eff_a)))), AntiAlias=True))

        q_path = skia.Path()
        q_path.moveTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, -0.32, -0.19))
        q_path.quadTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, 0.14, -0.12), *_shoe_pt(ankle_px, u1, out_n, foot_r, 0.20, 0.05))
        q_path.quadTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, 0.14, 0.22), *_shoe_pt(ankle_px, u1, out_n, foot_r, -0.32, 0.28))
        canvas.drawPath(q_path, skia.Paint(Color=_parse_color(seam_hi), Style=skia.Paint.kStroke_Style, StrokeWidth=sw_fine * 0.85, StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True))

        lace_col = (58, 62, 70, int(round(88 * eff_a))) if lum < 45 else (*shade_rgb(shoe_color, 0.40), int(round(145 * eff_a)))
        lace_p = skia.Paint(Color=_parse_color(lace_col), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.58, foot_r * 0.044), StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True)
        for lf in (-0.11, -0.01, 0.09):
            canvas.drawLine(*_shoe_pt(ankle_px, u1, out_n, foot_r, lf, -0.09), *_shoe_pt(ankle_px, u1, out_n, foot_r, lf, 0.19), lace_p)

    # 3. Sleek Goodyear welt & thin stacked outsole at bottom edge
    sole_top_f = 0.86
    sole_path = skia.Path()
    sole_path.moveTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, sole_top_f, -1.6))
    sole_path.quadTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, sole_top_f + 0.025, 0.06), *_shoe_pt(ankle_px, u1, out_n, foot_r, sole_top_f, 1.8))
    sole_path.lineTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, 1.35, 1.8))
    sole_path.lineTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, 1.35, -1.6))
    sole_path.close()
    sole_col = (28, 24, 24) if lum < 45 else shade_rgb(shoe_color, 0.44)
    canvas.drawPath(sole_path, skia.Paint(Color=_parse_color(sole_col, eff_a * 0.96), AntiAlias=True))

    welt = skia.Path()
    welt.moveTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, sole_top_f, -1.2))
    welt.quadTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, sole_top_f + 0.025, 0.06), *_shoe_pt(ankle_px, u1, out_n, foot_r, sole_top_f, 1.3))
    canvas.drawPath(welt, skia.Paint(Color=_parse_color((255, 248, 236, int(round(24 * eff_a)))), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.50, foot_r * 0.048), AntiAlias=True))


def _draw_shoe_sole_and_vamp(
    canvas: skia.Canvas, shoe_path: skia.Path, ankle_px: Tuple[float, float], u1: Tuple[float, float],
    out_n: Tuple[float, float], foot_r: float, shoe_color: Tuple[int, int, int],
    side_grad: skia.Shader, eff_a: float, is_dress: bool, is_back: bool,
) -> None:
    """Draws clipped dress-shoe detailing or clean court sneaker outsole, bevels, and laces."""
    lum = rgb_luminance(shoe_color)
    if is_dress:
        _draw_dress_shoe_details(canvas, ankle_px, u1, out_n, foot_r, shoe_color, lum, eff_a, is_back)
        return

    # Sleek court sneaker midsole + beveled rubber outsole + crisp eyestay laces
    sole_top_f = 0.80
    sole_path = skia.Path()
    sole_path.moveTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, sole_top_f, -1.6))
    sole_path.quadTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, sole_top_f + 0.025, 0.08), *_shoe_pt(ankle_px, u1, out_n, foot_r, sole_top_f, 1.8))
    sole_path.lineTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, 1.35, 1.8))
    sole_path.lineTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, 1.35, -1.6))
    sole_path.close()

    mid_col = (232, 235, 240) if lum < 210 else (216, 220, 228)
    canvas.drawPath(sole_path, skia.Paint(Color=_parse_color(mid_col, eff_a * 0.98), AntiAlias=True))
    canvas.drawPath(shoe_path, skia.Paint(Shader=side_grad, AntiAlias=True))

    # Crisp midsole stitch/shadow groove so light/white sneakers separate cleanly from outsole
    groove = skia.Path()
    groove.moveTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, sole_top_f, -1.4))
    groove.quadTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, sole_top_f + 0.025, 0.08), *_shoe_pt(ankle_px, u1, out_n, foot_r, sole_top_f, 1.4))
    canvas.drawPath(groove, skia.Paint(Color=_parse_color((48, 54, 68, int(round((115 if lum > 175 else 85) * eff_a)))), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.65, foot_r * 0.060), AntiAlias=True))

    tread = skia.Path()
    tread.moveTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, 0.935, -1.6))
    tread.quadTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, 0.950, 0.08), *_shoe_pt(ankle_px, u1, out_n, foot_r, 0.935, 1.8))
    tread.lineTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, 1.35, 1.8))
    tread.lineTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, 1.35, -1.6))
    tread.close()
    canvas.drawPath(tread, skia.Paint(Color=_parse_color((42, 46, 56), eff_a * 0.88), AntiAlias=True))

    if not is_back:
        vamp = skia.Path()
        vamp.moveTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, 0.44, -0.78))
        vamp.quadTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, 0.34, 0.08), *_shoe_pt(ankle_px, u1, out_n, foot_r, 0.44, 0.90))
        vamp_col = (140, 148, 162, int(round(120 * eff_a))) if lum > 175 else (255, 255, 255, int(round(52 * eff_a)))
        canvas.drawPath(vamp, skia.Paint(Color=_parse_color(vamp_col), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.6, foot_r * 0.055), StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True))

        # Eyestay & 3 tonal court laces
        eyestay = skia.Path()
        eyestay.moveTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, -0.34, -0.22))
        eyestay.lineTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, 0.24, -0.18))
        eyestay.quadTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, 0.30, 0.08), *_shoe_pt(ankle_px, u1, out_n, foot_r, 0.24, 0.32))
        eyestay.lineTo(*_shoe_pt(ankle_px, u1, out_n, foot_r, -0.34, 0.36))
        eyestay.close()
        eye_col = (205, 210, 220, int(round(85 * eff_a))) if lum > 175 else (0, 0, 0, int(round(42 * eff_a)))
        canvas.drawPath(eyestay, skia.Paint(Color=_parse_color(eye_col), AntiAlias=True))

        lace_col = (150, 156, 168, int(round(130 * eff_a))) if lum > 175 else (238, 240, 246, int(round(125 * eff_a)))
        lace_p = skia.Paint(Color=_parse_color(lace_col), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.70, foot_r * 0.060), StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True)
        for lf in (-0.14, 0.00, 0.14):
            canvas.drawLine(*_shoe_pt(ankle_px, u1, out_n, foot_r, lf, -0.11), *_shoe_pt(ankle_px, u1, out_n, foot_r, lf, 0.24), lace_p)


def _draw_sculpted_shoe(
    canvas: skia.Canvas, ankle_px: Tuple[float, float], u1: Tuple[float, float], out_n: Tuple[float, float],
    foot_r: float, shoe_color: Tuple[int, int, int], is_dress: bool, eff_a: float, is_back: bool = False,
) -> None:
    """Draws a tailored executive vector shoe with 3D leather dome sheen, stitching seams, and beveled outsole."""
    if eff_a <= 0.0 or foot_r <= 0.5:
        return
    shoe_path = _build_shoe_path(ankle_px, u1, out_n, foot_r, is_dress=is_dress)
    lum = rgb_luminance(shoe_color)
    _draw_shoe_shadow_and_base(canvas, shoe_path, ankle_px, u1, out_n, foot_r, shoe_color, eff_a)

    canvas.save()
    canvas.clipPath(shoe_path, doAntiAlias=True)
    side_grad = skia.GradientShader.MakeLinear(
        points=[skia.Point(*_shoe_pt(ankle_px, u1, out_n, foot_r, 0.10, -0.78)), skia.Point(*_shoe_pt(ankle_px, u1, out_n, foot_r, 0.68, 0.92))],
        colors=[
            _parse_color((0, 0, 0, int(round((34 if lum < 175 else 24) * eff_a)))),
            _parse_color((255, 252, 246, int(round((20 if lum < 60 else (24 if lum < 175 else 14)) * eff_a)))),
            _parse_color((0, 0, 0, int(round((54 if lum < 175 else 38) * eff_a)))),
        ],
        positions=[0.0, 0.40, 1.0],
    )
    canvas.drawPath(shoe_path, skia.Paint(Shader=side_grad, AntiAlias=True))
    if not is_back:
        dome_center = _shoe_pt(ankle_px, u1, out_n, foot_r, 0.26, 0.06)
        dome_r = max(1.5, foot_r * 0.78)
        dome_a = int(round((26 if (is_dress and lum < 50) else (36 if is_dress else 22)) * eff_a))
        dome_grad = skia.GradientShader.MakeRadial(
            skia.Point(*dome_center), float(dome_r),
            [_parse_color((255, 252, 246, dome_a)), _parse_color((255, 252, 246, 0))],
            [0.0, 1.0], skia.TileMode.kClamp,
        )
        canvas.drawCircle(float(dome_center[0]), float(dome_center[1]), float(dome_r), skia.Paint(Shader=dome_grad, AntiAlias=True))
    _draw_shoe_sole_and_vamp(canvas, shoe_path, ankle_px, u1, out_n, foot_r, shoe_color, side_grad, eff_a, is_dress, is_back)
    canvas.restore()

    rim_col, rim_alpha = (
        ((38, 42, 52), eff_a * 0.42) if lum < 48
        else ((148, 154, 168), eff_a * 0.55) if lum > 180
        else (shade_rgb(shoe_color, 0.58), eff_a * 0.58)
    )
    canvas.drawPath(
        shoe_path,
        skia.Paint(
            Color=_parse_color(rim_col, rim_alpha), Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(0.65, foot_r * 0.072), StrokeJoin=skia.Paint.kRound_Join, StrokeCap=skia.Paint.kRound_Cap, AntiAlias=True,
        ),
    )


def _draw_cuff_cast_shadow(canvas: skia.Canvas, hem_p: Tuple[float, float], u1x: float, u1y: float, ankle_thick: float, eff_a: float) -> None:
    """Draws the soft trouser hem cast shadow onto the shoe collar."""
    nx, ny = -u1y, u1x
    cuff_r, sh_len = ankle_thick * 0.50, ankle_thick * 0.15
    sh_p = skia.Path()
    sh_p.moveTo(hem_p[0] + nx * cuff_r, hem_p[1] + ny * cuff_r)
    sh_p.lineTo(hem_p[0] - nx * cuff_r, hem_p[1] - ny * cuff_r)
    sh_p.lineTo(hem_p[0] - nx * cuff_r + u1x * sh_len, hem_p[1] - ny * cuff_r + u1y * sh_len)
    sh_p.lineTo(hem_p[0] + nx * cuff_r + u1x * sh_len, hem_p[1] + ny * cuff_r + u1y * sh_len)
    sh_p.close()
    canvas.drawPath(sh_p, skia.Paint(Color=_parse_color((6, 8, 16, int(round(50 * eff_a)))), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.7, ankle_thick * 0.065)), AntiAlias=True))


_LEG_RENDER_DEFAULTS: Dict[str, Any] = {
    "shirt_style": ShirtStyle.T_SHIRT,
    "is_left": True,
    "opacity": 255,
    "use_gl": True,
    "is_back": False,
    "shoe_angle_deg": None,
}


def render_character_leg_and_foot(
    surface: Surface, p0: Tuple[float, float], p1: Tuple[float, float], p2: Tuple[float, float],
    thickness: float, pants_color: Tuple[int, int, int], shoe_color: Tuple[int, int, int], **opts: Any,
) -> None:
    """Renders a complete character leg with tapered trouser cuff, shadow, and sculpted shoe."""
    cfg = extract_opts(opts, _LEG_RENDER_DEFAULTS, "render_character_leg_and_foot")
    opacity = int(cfg["opacity"])
    if opacity <= 0 or thickness <= 0:
        return
    canvas = surface.canvas if hasattr(surface, "canvas") else surface
    eff_a = max(0.0, min(1.0, opacity / 255.0))

    dx1, dy1 = float(p2[0] - p1[0]), float(p2[1] - p1[1])
    len1 = math.hypot(dx1, dy1)
    if len1 > 1e-4:
        u1x, u1y = dx1 / len1, dy1 / len1
    else:
        dx0, dy0 = float(p1[0] - p0[0]), float(p1[1] - p0[1])
        len0 = math.hypot(dx0, dy0)
        u1x, u1y = (dx0 / len0, dy0 / len0) if len0 > 1e-4 else (0.0, 1.0)

    shoe_ang_deg = cfg.get("shoe_angle_deg")
    if shoe_ang_deg is not None:
        s_rad = math.radians(float(shoe_ang_deg))
        usx, usy = math.cos(s_rad), math.sin(s_rad)
    else:
        usx, usy = u1x, u1y
    out_sign = _resolve_outward_sign(usy, is_left=cfg["is_left"])
    leg_thick = float(thickness)
    ankle_thick = leg_thick * 0.76
    hem_p = (p2[0] - u1x * (min(len1 * 0.18, leg_thick * 0.24) if len1 > 1e-4 else 0.0), p2[1] - u1y * (min(len1 * 0.18, leg_thick * 0.24) if len1 > 1e-4 else 0.0))

    _draw_sculpted_shoe(
        canvas, p2, (usx, usy), (out_sign * (-usy), out_sign * usx), leg_thick * 0.45,
        shoe_color, cfg["shirt_style"] in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT), eff_a, is_back=cfg["is_back"],
    )
    _draw_cuff_cast_shadow(canvas, hem_p, u1x, u1y, ankle_thick, eff_a)
    render_deformable_limb(
        surface=surface, p0=p0, p1=p1, p2=hem_p, thickness=leg_thick, elbow_thickness=leg_thick * 0.89,
        end_thickness=ankle_thick, color=pants_color, end_color=None, opacity=opacity, use_gl=cfg["use_gl"],
        shade_matte=True, top_ao=True, edge_alpha=18, flat_end=True, trouser_contour=True,
    )


expose_opts_signature(render_character_leg_and_foot, _LEG_RENDER_DEFAULTS)

__all__ = ["render_character_leg_and_foot"]
