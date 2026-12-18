"""Forensic optical magnifying loupe renderer and callout telemetry helpers."""

import math
from typing import Tuple, Optional, Union, Any
import skia

from engine.core.surface import Surface
from engine.core.font import get_font
from engine.core.rect import canvas_ui_scale
from engine.ui.cards import resolve_skia_canvas
from engine.utils.opts import extract_opts, resolve_named_preset
from ._inspector_palettes import LOUPE_BEZEL_PALETTES, LOUPE_RETICLE_PALETTES


def _resolve_loupe_source_and_matrix(canvas: skia.Canvas, source: Any) -> Tuple[Optional[skia.Image], Optional[skia.Matrix]]:
    """Internal helper to resolve loupe source and matrix."""
    if source is None:
        surf = canvas.getSurface()
        return (surf.makeImageSnapshot() if surf is not None else None), canvas.getTotalMatrix()
    if isinstance(source, skia.Image):
        base_sz = canvas.getBaseLayerSize()
        mat = canvas.getTotalMatrix() if (source.width() == base_sz.width() and source.height() == base_sz.height()) else None
        return source, mat
    if hasattr(source, "surface") and hasattr(source.surface, "makeImageSnapshot"):
        img = source.surface.makeImageSnapshot()
        base_sz = canvas.getBaseLayerSize()
        mat = canvas.getTotalMatrix() if (img is not None and img.width() == base_sz.width() and img.height() == base_sz.height()) else None
        return img, mat
    if hasattr(source, "makeImageSnapshot"):
        return source.makeImageSnapshot(), None
    return None, None


def _resolve_named_color_tuple(val: Union[str, Tuple[int, int, int]], palette: dict, kind: str = "color preset") -> Tuple[int, int, int]:
    """Internal helper to resolve named color tuple."""
    if isinstance(val, (tuple, list)):
        return (int(val[0]), int(val[1]), int(val[2]))
    return resolve_named_preset(val, palette, kind)


def _draw_loupe_callout_cone(
    canvas: skia.Canvas,
    src_pt: Tuple[float, float],
    ctr_pt: Tuple[float, float],
    radius: float,
    r_src: float,
    dist: float,
    c_col: Tuple[int, int, int],
    ui_sc: float,
    eff_a: float,
    beam_p: float = 1.0,
    target_p: float = 1.0,
    scan_phase: float = 0.0,
) -> None:
    """Renders a precision circular optical aperture reticle with clean outer-tangent light rays."""
    sx, sy = src_pt
    cx, cy = ctr_pt
    theta = math.atan2(cy - sy, cx - sx)
    dr = radius - r_src
    alpha_t = math.asin(dr / dist) if dist > abs(dr) else 0.0
    ang1, ang2 = theta + math.pi * 0.5 + alpha_t, theta - math.pi * 0.5 - alpha_t
    p_c1 = (cx + radius * math.cos(ang1), cy + radius * math.sin(ang1))
    p_c2 = (cx + radius * math.cos(ang2), cy + radius * math.sin(ang2))
    p_s1 = (sx + r_src * math.cos(ang1), sy + r_src * math.sin(ang1))
    p_s2 = (sx + r_src * math.cos(ang2), sy + r_src * math.sin(ang2))

    rf, gf, bf = c_col[0] / 255.0, c_col[1] / 255.0, c_col[2] / 255.0

    # 1. Volumetric projection beam cleanly clipped outside the source aperture ring (never slices across subject)
    if beam_p > 0.01:
        b1 = (p_s1[0] + (p_c1[0] - p_s1[0]) * beam_p, p_s1[1] + (p_c1[1] - p_s1[1]) * beam_p)
        b2 = (p_s2[0] + (p_c2[0] - p_s2[0]) * beam_p, p_s2[1] + (p_c2[1] - p_s2[1]) * beam_p)
        cone_path = skia.Path()
        for i, pt in enumerate((p_s1, b1, b2, p_s2)):
            cone_path.moveTo(*pt) if i == 0 else cone_path.lineTo(*pt)
        cone_path.close()

        u_dx, u_dy = math.cos(theta), math.sin(theta)
        cone_end = (sx + u_dx * dist * beam_p, sy + u_dy * dist * beam_p)
        p_cone = skia.Paint(AntiAlias=True, Style=skia.Paint.kFill_Style)
        p_cone.setShader(skia.GradientShader.MakeLinear(
            points=[skia.Point(sx, sy), skia.Point(*cone_end)],
            colors=[
                skia.Color4f(rf, gf, bf, 0.14 * eff_a * beam_p),
                skia.Color4f(rf, gf, bf, 0.045 * eff_a * beam_p),
                skia.Color4f(rf, gf, bf, 0.16 * eff_a * beam_p),
            ],
            positions=[0.0, 0.52, 1.0],
        ))
        src_hole = skia.Path()
        src_hole.addCircle(sx, sy, max(1.0, r_src))
        canvas.save()
        canvas.clipPath(src_hole, skia.ClipOp.kDifference, True)
        canvas.drawPath(cone_path, p_cone)
        canvas.restore()

        # Dual-layer optical beam edge rails (soft aura bloom + crisp bright laser core)
        for p_start, p_end in ((p_s1, b1), (p_s2, b2)):
            p_rail_bloom = skia.Paint(
                AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(2.5, 6.0 * ui_sc),
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 4.0 * ui_sc),
            )
            p_rail_bloom.setShader(skia.GradientShader.MakeLinear(
                points=[skia.Point(*p_start), skia.Point(*p_end)],
                colors=[
                    skia.Color4f(rf, gf, bf, 0.42 * eff_a * beam_p),
                    skia.Color4f(rf, gf, bf, 0.18 * eff_a * beam_p),
                    skia.Color4f(rf, gf, bf, 0.50 * eff_a * beam_p),
                ],
                positions=[0.0, 0.50, 1.0],
            ))
            canvas.drawLine(*p_start, *p_end, p_rail_bloom)

            p_rail_core = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, 1.8 * ui_sc))
            p_rail_core.setShader(skia.GradientShader.MakeLinear(
                points=[skia.Point(*p_start), skia.Point(*p_end)],
                colors=[
                    skia.Color4f(min(1.0, rf + 0.35), min(1.0, gf + 0.35), 1.0, 0.85 * eff_a * beam_p),
                    skia.Color4f(rf, gf, bf, 0.45 * eff_a * beam_p),
                    skia.Color4f(min(1.0, rf + 0.35), min(1.0, gf + 0.35), 1.0, 0.90 * eff_a * beam_p),
                ],
                positions=[0.0, 0.50, 1.0],
            ))
            canvas.drawLine(*p_start, *p_end, p_rail_core)

        # Tangent optical coupling nodes cleanly seated on source rim
        for pt in (p_s1, p_s2):
            canvas.drawCircle(*pt, max(2.8, 4.6 * ui_sc), skia.Paint(Color4f=skia.Color4f(0.03, 0.06, 0.12, 0.85 * eff_a * target_p), AntiAlias=True))
            canvas.drawCircle(*pt, max(2.0, 3.2 * ui_sc), skia.Paint(Color4f=skia.Color4f(rf, gf, bf, 0.95 * eff_a * target_p), AntiAlias=True))
            canvas.drawCircle(*pt, max(0.9, 1.4 * ui_sc), skia.Paint(Color4f=skia.Color4f(1.0, 1.0, 1.0, 0.95 * eff_a * target_p), AntiAlias=True))

    # 2. Circular precision optical target aperture (1:1 geometry with loupe, dark contrast backing for light backgrounds)
    if target_p > 0.01:
        r_ring = r_src * (1.16 - 0.16 * target_p)
        ta = eff_a * target_p

        # Outer precision anodized collar shadow + 4-tier luminous optical target ring
        canvas.drawCircle(sx, sy, r_ring, skia.Paint(
            Color4f=skia.Color4f(rf, gf, bf, 0.34 * ta), AntiAlias=True, Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(3.5, 8.0 * ui_sc), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 5.5 * ui_sc),
        ))
        # Matte titanium recessed contrast track behind primary ring
        canvas.drawCircle(sx, sy, r_ring, skia.Paint(
            Color4f=skia.Color4f(0.03, 0.06, 0.12, 0.84 * ta), AntiAlias=True, Style=skia.Paint.kStroke_Style,
            StrokeWidth=max(2.6, 5.0 * ui_sc),
        ))
        # Crisp dual-tone metallic aperture ring with top-left key specular highlight
        p_ring = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.2, 2.2 * ui_sc))
        p_ring.setShader(skia.GradientShader.MakeSweep(
            sx, sy,
            [
                skia.Color4f(min(1.0, rf + 0.40), min(1.0, gf + 0.40), 1.0, 0.96 * ta),
                skia.Color4f(rf, gf, bf, 0.88 * ta),
                skia.Color4f(rf * 0.65, gf * 0.65, bf * 0.78, 0.72 * ta),
                skia.Color4f(min(1.0, rf + 0.35), min(1.0, gf + 0.35), 1.0, 0.94 * ta),
                skia.Color4f(min(1.0, rf + 0.40), min(1.0, gf + 0.40), 1.0, 0.96 * ta),
            ],
            [0.0, 0.24, 0.52, 0.78, 1.0],
        ))
        canvas.drawCircle(sx, sy, r_ring, p_ring)
        # Fine hairline specular inner rim
        canvas.drawCircle(sx, sy, max(1.0, r_ring - 1.4 * ui_sc), skia.Paint(
            Color4f=skia.Color4f(0.95, 0.98, 1.0, 0.40 * ta), AntiAlias=True,
            Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.5, 0.85 * ui_sc),
        ))

        # Rotating precision bracket arcs hugging the aperture perimeter with micro index ticks
        r_arc = r_ring + 6.5 * ui_sc
        arc_rect = skia.Rect(sx - r_arc, sy - r_arc, sx + r_arc, sy + r_arc)
        rot_deg = math.degrees(scan_phase) * 0.45
        p_arc_dark = skia.Paint(Color4f=skia.Color4f(0.03, 0.06, 0.12, 0.72 * ta), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(2.2, 4.4 * ui_sc), StrokeCap=skia.Paint.kRound_Cap)
        p_arc_lit = skia.Paint(Color4f=skia.Color4f(min(1.0, rf + 0.15), min(1.0, gf + 0.15), 1.0, 0.92 * ta), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, 2.0 * ui_sc), StrokeCap=skia.Paint.kRound_Cap)
        for base_a in (-135.0, -45.0, 45.0, 135.0):
            ap = skia.Path()
            ap.addArc(arc_rect, base_a + rot_deg - 15.0, 30.0)
            canvas.drawPath(ap, p_arc_dark)
            canvas.drawPath(ap, p_arc_lit)

        # Clean minimal center focus crosshair with dark contrast halo (target lock on source)
        ch_gap, ch_ext = max(4.0, 6.0 * ui_sc), max(9.0, 14.0 * ui_sc)
        p_ch_dark = skia.Paint(Color4f=skia.Color4f(0.03, 0.06, 0.12, 0.72 * ta), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.8, 3.4 * ui_sc), StrokeCap=skia.Paint.kRound_Cap)
        p_ch_lit = skia.Paint(Color4f=skia.Color4f(min(1.0, rf + 0.3), min(1.0, gf + 0.3), 1.0, 0.90 * ta), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.9, 1.6 * ui_sc), StrokeCap=skia.Paint.kRound_Cap)
        for seg in (
            (sx - ch_ext, sy, sx - ch_gap, sy),
            (sx + ch_gap, sy, sx + ch_ext, sy),
            (sx, sy - ch_ext, sx, sy - ch_gap),
            (sx, sy + ch_gap, sx, sy + ch_ext),
        ):
            canvas.drawLine(*seg, p_ch_dark)
            canvas.drawLine(*seg, p_ch_lit)
        canvas.drawCircle(sx, sy, max(1.6, 2.6 * ui_sc), skia.Paint(Color4f=skia.Color4f(1.0, 1.0, 1.0, 0.90 * ta), AntiAlias=True))


def _draw_loupe_handle(
    canvas: skia.Canvas,
    cx: float,
    cy: float,
    radius: float,
    bezel_width: float,
    handle_angle_deg: float,
    handle_length: float,
    b_pal: dict,
    ui_sc: float,
    eff_a: float,
    shadow: bool,
) -> None:
    """Internal helper to draw loupe handle."""
    ang_rad = math.radians(handle_angle_deg)
    u_dir, v_dir = (math.cos(ang_rad), math.sin(ang_rad)), (-math.sin(ang_rad), math.cos(ang_rad))
    r_outer, h_len = radius + bezel_width, max(30.0 * ui_sc, float(handle_length) * ui_sc)
    p_base = (cx + r_outer * u_dir[0], cy + r_outer * u_dir[1])
    p_tip = (p_base[0] + u_dir[0] * h_len, p_base[1] + u_dir[1] * h_len)
    w_neck, w_grip, w_cap, h_neck, h_tail = 7.0 * ui_sc, 11.0 * ui_sc, 9.0 * ui_sc, 12.0 * ui_sc, 8.0 * ui_sc

    pts = [
        (p_base[0] + v_dir[0] * w_neck, p_base[1] + v_dir[1] * w_neck),
        (p_base[0] + u_dir[0] * h_neck + v_dir[0] * w_grip, p_base[1] + u_dir[1] * h_neck + v_dir[1] * w_grip),
        (p_base[0] + u_dir[0] * (h_len - h_tail) + v_dir[0] * w_grip, p_base[1] + u_dir[1] * (h_len - h_tail) + v_dir[1] * w_grip),
        (p_tip[0] + v_dir[0] * w_cap, p_tip[1] + v_dir[1] * w_cap),
        (p_tip[0] - v_dir[0] * w_cap, p_tip[1] - v_dir[1] * w_cap),
        (p_base[0] + u_dir[0] * (h_len - h_tail) - v_dir[0] * w_grip, p_base[1] + u_dir[1] * (h_len - h_tail) - v_dir[1] * w_grip),
        (p_base[0] + u_dir[0] * h_neck - v_dir[0] * w_grip, p_base[1] + u_dir[1] * h_neck - v_dir[1] * w_grip),
        (p_base[0] - v_dir[0] * w_neck, p_base[1] - v_dir[1] * w_neck),
    ]
    handle_path = skia.Path()
    handle_path.moveTo(*pts[0])
    for pt in pts[1:]:
        handle_path.lineTo(*pt)
    handle_path.close()

    if shadow:
        canvas.save()
        canvas.translate(4.0 * ui_sc, 8.0 * ui_sc)
        canvas.drawPath(handle_path, skia.Paint(Color4f=skia.Color4f(0.0, 0.0, 0.0, 0.42 * eff_a), AntiAlias=True, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 10.0 * ui_sc)))
        canvas.restore()

    p_h_body = skia.Paint(AntiAlias=True)
    p_h_body.setShader(skia.GradientShader.MakeLinear(
        points=[skia.Point(*pts[0]), skia.Point(*pts[-1])],
        colors=[skia.Color4f(b_pal[k][0] / 255.0, b_pal[k][1] / 255.0, b_pal[k][2] / 255.0, eff_a) for k in ("highlight", "core", "shadow")],
        positions=[0.0, 0.45, 1.0],
    ))
    canvas.drawPath(handle_path, p_h_body)

    p_flute = skia.Paint(
        Color4f=skia.Color4f(b_pal["knurl"][0] / 255.0, b_pal["knurl"][1] / 255.0, b_pal["knurl"][2] / 255.0, 0.65 * eff_a),
        AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.75, 1.5 * ui_sc),
    )
    gw = w_grip - 1.0 * ui_sc
    for f_dist in (0.35, 0.50, 0.65):
        cf = (p_base[0] + u_dir[0] * (h_len * f_dist), p_base[1] + u_dir[1] * (h_len * f_dist))
        canvas.drawLine(cf[0] - v_dir[0] * gw, cf[1] - v_dir[1] * gw, cf[0] + v_dir[0] * gw, cf[1] + v_dir[1] * gw, p_flute)


def _build_loupe_filmic_lut() -> list:
    """Builds a 256-entry tonal clarity + highlight-recovery LUT (no crushed darks, no clipped whites)."""
    table = [0] * 256
    for i in range(256):
        x = i / 255.0
        # Gentle shadow retention below 0.35 + sculptural midtone/highlight separation above 0.45
        if x < 0.35:
            y = x * 0.94 + 0.015 * math.sin(math.pi * x / 0.35)
        else:
            u = (x - 0.35) / 0.65
            y = 0.329 + 0.591 * (u * u * (3.0 - 2.0 * u) * 0.45 + (u ** 1.18) * 0.55)
        table[i] = max(0, min(255, int(round(y * 255.0))))
    return table


_LOUPE_FILMIC_LUT = _build_loupe_filmic_lut()
_LOUPE_IDENTITY_LUT = list(range(256))


def _draw_loupe_lens(
    canvas: skia.Canvas,
    lens_geom: Tuple[float, float, float, float, float, float],
    source_img: Optional[skia.Image],
    orig_total_matrix: Optional[skia.Matrix],
    glare_alpha: float,
    ui_sc: float,
    eff_a: float,
) -> None:
    """Internal helper to draw cinema-grade curved optical glass lens with filmic tonal recovery."""
    sx, sy, cx, cy, radius, zoom = lens_geom
    lens_clip = skia.Path()
    lens_clip.addCircle(cx, cy, radius)
    canvas.save()
    canvas.clipPath(lens_clip, skia.ClipOp.kIntersect, True)
    if source_img is not None:
        canvas.translate(cx, cy)
        canvas.scale(zoom, zoom)
        canvas.translate(-sx, -sy)
        if orig_total_matrix is not None and not orig_total_matrix.isIdentity():
            inv_m = skia.Matrix()
            if orig_total_matrix.invert(inv_m):
                canvas.concat(inv_m)
        p_img = skia.Paint(AntiAlias=True)
        p_img.setColorFilter(
            skia.TableColorFilter.MakeARGB(_LOUPE_IDENTITY_LUT, _LOUPE_FILMIC_LUT, _LOUPE_FILMIC_LUT, _LOUPE_FILMIC_LUT)
        )
        if eff_a < 1.0:
            p_img.setAlpha(int(255 * eff_a))
        canvas.drawImage(source_img, 0.0, 0.0, skia.SamplingOptions(skia.CubicResampler.Mitchell()), p_img)
    else:
        canvas.drawRect(skia.Rect(cx - radius, cy - radius, cx + radius, cy + radius), skia.Paint(Color4f=skia.Color4f(0.06, 0.09, 0.16, eff_a), AntiAlias=True))
    canvas.restore()

    # Recessed glass-to-barrel optical depth vignette (0.76..1.0)
    p_vig = skia.Paint(AntiAlias=True)
    p_vig.setShader(skia.GradientShader.MakeRadial(
        skia.Point(cx, cy), radius,
        [skia.Color4f(0.0, 0.0, 0.0, 0.0), skia.Color4f(0.02, 0.04, 0.10, 0.14 * eff_a), skia.Color4f(0.01, 0.02, 0.05, 0.44 * eff_a)],
        [0.76, 0.90, 1.0],
    ))
    canvas.drawCircle(cx, cy, radius, p_vig)

    if glare_alpha > 0.01:
        # Confine glass reflection strictly to outer upper-left curved rim so central tissue stays crisp
        p_glint = skia.Paint(AntiAlias=True)
        p_glint.setShader(skia.GradientShader.MakeLinear(
            points=[skia.Point(cx - radius * 0.92, cy - radius * 0.92), skia.Point(cx - radius * 0.35, cy - radius * 0.35)],
            colors=[skia.Color4f(0.92, 0.98, 1.0, 0.15 * glare_alpha * eff_a), skia.Color4f(0.92, 0.98, 1.0, 0.0)],
            positions=[0.0, 1.0],
        ))
        canvas.drawCircle(cx, cy, radius, p_glint)

        arc_inset = 2.4 * ui_sc
        arc_box = skia.Rect(cx - radius + arc_inset, cy - radius + arc_inset, cx + radius - arc_inset, cy + radius - arc_inset)
        path_arc_tl = skia.Path()
        path_arc_tl.addArc(arc_box, -156.0, 72.0)
        canvas.drawPath(path_arc_tl, skia.Paint(
            Color4f=skia.Color4f(0.94, 0.99, 1.0, 0.54 * glare_alpha * eff_a),
            AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, 1.8 * ui_sc), StrokeCap=skia.Paint.kRound_Cap,
        ))
        path_arc_br = skia.Path()
        path_arc_br.addArc(arc_box, 24.0, 48.0)
        canvas.drawPath(path_arc_br, skia.Paint(
            Color4f=skia.Color4f(0.22, 0.80, 0.96, 0.30 * glare_alpha * eff_a),
            AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.8, 1.4 * ui_sc), StrokeCap=skia.Paint.kRound_Cap,
        ))


def _draw_loupe_reticle(
    canvas: skia.Canvas, cx: float, cy: float, radius: float, zoom: float,
    r_col: Tuple[int, int, int], ui_sc: float, eff_a: float, scan_phase: float = 0.0,
    crosshair: bool = False, show_zoom_badge: bool = False,
) -> None:
    """Renders Zeiss-inspired coaxial surgical optical HUD with full 360-degree symmetry."""
    rf, gf, bf = r_col[0] / 255.0, r_col[1] / 255.0, r_col[2] / 255.0

    p_dark = skia.Paint(Color4f=skia.Color4f(0.02, 0.05, 0.11, 0.54 * eff_a), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.3, 2.0 * ui_sc), StrokeCap=skia.Paint.kRound_Cap)
    p_lit = skia.Paint(Color4f=skia.Color4f(min(1.0, rf + 0.20), min(1.0, gf + 0.20), 1.0, 0.78 * eff_a), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.55, 0.90 * ui_sc), StrokeCap=skia.Paint.kRound_Cap)
    p_minor_dark = skia.Paint(Color4f=skia.Color4f(0.02, 0.05, 0.11, 0.34 * eff_a), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.95, 1.35 * ui_sc), StrokeCap=skia.Paint.kRound_Cap)
    p_minor_lit = skia.Paint(Color4f=skia.Color4f(rf, gf, bf, 0.44 * eff_a), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.42, 0.62 * ui_sc), StrokeCap=skia.Paint.kRound_Cap)

    # 1. Precision 120-division inner-rim vernier compass scale (etched glass perimeter)
    r_rim_outer = radius * 0.962
    for idx in range(120):
        deg = idx * 3.0
        if show_zoom_badge and 66.0 <= deg <= 114.0:
            continue
        is_card = (idx % 30 == 0)
        is_major = (idx % 10 == 0)
        tick_depth = (0.068 if is_card else (0.044 if is_major else 0.022)) * radius
        r_rim_in = r_rim_outer - tick_depth
        rad = math.radians(deg)
        ca, sa = math.cos(rad), math.sin(rad)
        seg = (cx + r_rim_in * ca, cy + r_rim_in * sa, cx + r_rim_outer * ca, cy + r_rim_outer * sa)
        if is_card or is_major:
            canvas.drawLine(*seg, p_dark)
            canvas.drawLine(*seg, p_lit)
        else:
            canvas.drawLine(*seg, p_minor_dark)
            canvas.drawLine(*seg, p_minor_lit)

    # 2. Coaxial hairline optical tracking ring at radius * 0.865 (symmetrical 4-quadrant loop)
    r_track = radius * 0.865
    t_rect = skia.Rect(cx - r_track, cy - r_track, cx + r_track, cy + r_track)
    p_trk_dark = skia.Paint(Color4f=skia.Color4f(0.02, 0.05, 0.11, 0.34 * eff_a), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.1, 1.6 * ui_sc), StrokeCap=skia.Paint.kRound_Cap)
    p_trk_lit = skia.Paint(Color4f=skia.Color4f(rf, gf, bf, 0.38 * eff_a), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.5, 0.78 * ui_sc), StrokeCap=skia.Paint.kRound_Cap)
    track_arcs = ((-81.0, 72.0), (9.0, 48.0), (123.0, 48.0), (189.0, 72.0)) if show_zoom_badge else ((-81.0, 72.0), (9.0, 72.0), (99.0, 72.0), (189.0, 72.0))
    for start_a, sweep_a in track_arcs:
        ap = skia.Path()
        ap.addArc(t_rect, start_a, sweep_a)
        canvas.drawPath(ap, p_trk_dark)
        canvas.drawPath(ap, p_trk_lit)

    # 3. Sleek miniature cardinal chevron pointers (East, South, West, North)
    chev_tip = radius * 0.825
    chev_base = radius * 0.885
    chev_hw = max(3.0, 4.4 * ui_sc)
    p_chev_dark = skia.Paint(Color4f=skia.Color4f(0.02, 0.05, 0.11, 0.65 * eff_a), AntiAlias=True, Style=skia.Paint.kFill_Style)
    p_chev_lit = skia.Paint(Color4f=skia.Color4f(min(1.0, rf + 0.25), min(1.0, gf + 0.25), 1.0, 0.88 * eff_a), AntiAlias=True, Style=skia.Paint.kFill_Style)
    chev_degs = (0.0, 180.0, 270.0) if show_zoom_badge else (0.0, 90.0, 180.0, 270.0)
    for deg in chev_degs:
        rad = math.radians(deg)
        ca, sa = math.cos(rad), math.sin(rad)
        tx, ty = cx + chev_tip * ca, cy + chev_tip * sa
        bx, by = cx + chev_base * ca, cy + chev_base * sa
        px_v, py_v = -sa * chev_hw, ca * chev_hw
        for off_p, paint_c in ((p_chev_dark, True), (p_chev_lit, False)):
            tri = skia.Path()
            pad = 0.8 * ui_sc if paint_c else 0.0
            tri.moveTo(tx - ca * pad, ty - sa * pad)
            tri.lineTo(bx + ca * pad + px_v * (1.2 if paint_c else 1.0), by + sa * pad + py_v * (1.2 if paint_c else 1.0))
            tri.lineTo(bx + ca * pad - px_v * (1.2 if paint_c else 1.0), by + sa * pad - py_v * (1.2 if paint_c else 1.0))
            tri.close()
            canvas.drawPath(tri, off_p)

    # 4. Optional center crosshair only if explicitly enabled
    if crosshair:
        r_gap, r_in = max(12.0 * ui_sc, radius * 0.16), radius * 0.72
        for seg in (
            (cx - r_in, cy, cx - r_gap, cy),
            (cx + r_gap, cy, cx + r_in, cy),
            (cx, cy - r_in, cx, cy - r_gap),
            (cx, cy + r_gap, cx, cy + r_in),
        ):
            canvas.drawLine(*seg, p_dark)
            canvas.drawLine(*seg, p_lit)

    # 5. Subtle slow-gliding optical focus bracket arcs tucked at perimeter collar (radius * 0.77)
    r_focus = radius * 0.77
    f_rect = skia.Rect(cx - r_focus, cy - r_focus, cx + r_focus, cy + r_focus)
    rot_deg = -math.degrees(scan_phase) * 0.25
    p_arc_dark = skia.Paint(Color4f=skia.Color4f(0.02, 0.05, 0.11, 0.34 * eff_a), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.1, 1.7 * ui_sc), StrokeCap=skia.Paint.kRound_Cap)
    p_arc_lit = skia.Paint(Color4f=skia.Color4f(rf, gf, bf, 0.48 * eff_a), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.55, 0.85 * ui_sc), StrokeCap=skia.Paint.kRound_Cap)
    for start_a in (-60.0, -150.0, 210.0, 120.0):
        ang_mid = (start_a + rot_deg + 13.0) % 360.0
        if show_zoom_badge and 60.0 <= ang_mid <= 120.0:
            continue
        ap = skia.Path()
        ap.addArc(f_rect, start_a + rot_deg, 26.0)
        canvas.drawPath(ap, p_arc_dark)
        canvas.drawPath(ap, p_arc_lit)
        for end_a in (start_a + rot_deg, start_a + rot_deg + 26.0):
            er = math.radians(end_a)
            canvas.drawCircle(cx + r_focus * math.cos(er), cy + r_focus * math.sin(er), max(0.8, 1.3 * ui_sc), skia.Paint(Color4f=skia.Color4f(min(1.0, rf + 0.3), min(1.0, gf + 0.3), 1.0, 0.72 * eff_a), AntiAlias=True))

    # 6. Optional machined glass-capsule magnification readout at lower rim
    if show_zoom_badge:
        zoom_str = f"{zoom:.1f}X"
        f_zoom = get_font("Inter", max(9, int(round(13.0 * ui_sc))), bold=True)
        zw, zh = f_zoom.measure(zoom_str)[0], float(f_zoom.get_height())
        pw, ph = zw + 20.0 * ui_sc, zh + 8.0 * ui_sc
        pill_y_c = cy + radius * 0.81
        px, py = cx - pw * 0.5, pill_y_c - ph * 0.5
        p_rect = skia.Rect(px, py, px + pw, py + ph)
        canvas.drawRoundRect(
            skia.Rect(px, py + 1.8 * ui_sc, px + pw, py + ph + 1.8 * ui_sc), ph * 0.5, ph * 0.5,
            skia.Paint(Color4f=skia.Color4f(0.0, 0.0, 0.0, 0.52 * eff_a), AntiAlias=True, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 3.5 * ui_sc)),
        )
        p_pill = skia.Paint(AntiAlias=True)
        p_pill.setShader(skia.GradientShader.MakeLinear(
            points=[skia.Point(cx, py), skia.Point(cx, py + ph)],
            colors=[skia.Color4f(0.11, 0.17, 0.28, 0.94 * eff_a), skia.Color4f(0.04, 0.07, 0.13, 0.96 * eff_a)],
        ))
        canvas.drawRoundRect(p_rect, ph * 0.5, ph * 0.5, p_pill)
        canvas.drawRoundRect(p_rect, ph * 0.5, ph * 0.5, skia.Paint(
            Color4f=skia.Color4f(min(1.0, rf + 0.22), min(1.0, gf + 0.22), 1.0, 0.80 * eff_a),
            AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.8, 1.2 * ui_sc),
        ))
        f_zoom.draw_to_canvas(canvas, zoom_str, pos=(cx, pill_y_c), color=(244, 249, 255), anchor="center", alpha=eff_a * 0.98)


def _draw_loupe_bezel(
    canvas: skia.Canvas, cx: float, cy: float, radius: float, bezel_width: float,
    b_pal: dict, r_col: Tuple[int, int, int], ui_sc: float, eff_a: float,
) -> None:
    """Renders CNC-machined multi-tier anodized optical barrel with sweep speculars, micro-knurling, and recessed hood."""
    rf, gf, bf = r_col[0] / 255.0, r_col[1] / 255.0, r_col[2] / 255.0
    r_mid = radius + bezel_width * 0.5
    r_outer = radius + bezel_width

    # 1. Atmospheric halo bloom tying bezel into holographic beam
    canvas.drawCircle(cx, cy, r_outer, skia.Paint(
        Color4f=skia.Color4f(rf, gf, bf, 0.24 * eff_a), AntiAlias=True, Style=skia.Paint.kStroke_Style,
        StrokeWidth=max(3.0, 7.0 * ui_sc), MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 6.0 * ui_sc),
    ))

    # 2. Primary CNC brushed titanium housing via anisotropic 4-quadrant sweep shader
    hi = tuple(c / 255.0 for c in b_pal["highlight"])
    co = tuple(c / 255.0 for c in b_pal["core"])
    sh = tuple(c / 255.0 for c in b_pal["shadow"])
    p_bezel = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=bezel_width)
    p_bezel.setShader(skia.GradientShader.MakeSweep(
        cx, cy,
        [
            skia.Color4f(co[0], co[1], co[2], eff_a),
            skia.Color4f(sh[0], sh[1], sh[2], eff_a),
            skia.Color4f(hi[0] * 0.85, hi[1] * 0.85, hi[2] * 0.92, eff_a),
            skia.Color4f(sh[0], sh[1], sh[2], eff_a),
            skia.Color4f(hi[0] * 1.15, hi[1] * 1.15, min(1.0, hi[2] * 1.18), eff_a),
            skia.Color4f(co[0], co[1], co[2], eff_a),
        ],
        [0.0, 0.18, 0.36, 0.58, 0.82, 1.0],
    ))
    canvas.drawCircle(cx, cy, r_mid, p_bezel)

    # 3. 72-tooth precision micro-knurling recessed cleanly inside barrel collar
    p_knurl_dark = skia.Paint(
        Color4f=skia.Color4f(b_pal["knurl"][0] / 255.0, b_pal["knurl"][1] / 255.0, b_pal["knurl"][2] / 255.0, 0.55 * eff_a),
        AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.55, 0.95 * ui_sc),
    )
    p_knurl_hi = skia.Paint(
        Color4f=skia.Color4f(min(1.0, hi[0] * 1.1), min(1.0, hi[1] * 1.1), min(1.0, hi[2] * 1.15), 0.22 * eff_a),
        AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.4, 0.65 * ui_sc),
    )
    kr_in, kr_out = r_mid - bezel_width * 0.24, r_mid + bezel_width * 0.26
    for i in range(72):
        phi = i * (2.0 * math.pi / 72.0)
        c_p, s_p = math.cos(phi), math.sin(phi)
        canvas.drawLine(cx + kr_in * c_p, cy + kr_in * s_p, cx + kr_out * c_p, cy + kr_out * s_p, p_knurl_dark)
        phi_s = phi + 0.018
        cs, ss = math.cos(phi_s), math.sin(phi_s)
        canvas.drawLine(cx + (kr_in + 0.5 * ui_sc) * cs, cy + (kr_in + 0.5 * ui_sc) * ss, cx + (kr_out - 0.5 * ui_sc) * cs, cy + (kr_out - 0.5 * ui_sc) * ss, p_knurl_hi)

    # 4. Recessed anodized accent groove + inner chamfer lens barrel hood
    canvas.drawCircle(cx, cy, radius + bezel_width * 0.16, skia.Paint(
        Color4f=skia.Color4f(0.02, 0.03, 0.06, 0.85 * eff_a), AntiAlias=True,
        Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.8, 3.0 * ui_sc),
    ))
    canvas.drawCircle(cx, cy, radius + bezel_width * 0.16, skia.Paint(
        Color4f=skia.Color4f(rf, gf, bf, 0.62 * eff_a), AntiAlias=True,
        Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.65, 1.05 * ui_sc),
    ))
    # Deep inner glass barrel lip shadow (real physical optical recession)
    canvas.drawCircle(cx, cy, radius - 1.2 * ui_sc, skia.Paint(
        Color4f=skia.Color4f(0.0, 0.0, 0.0, 0.72 * eff_a), AntiAlias=True,
        Style=skia.Paint.kStroke_Style, StrokeWidth=max(2.0, 3.8 * ui_sc),
    ))
    # Hairline brushed inner & outer chamfer catchlights
    canvas.drawCircle(cx, cy, radius + 0.4 * ui_sc, skia.Paint(
        Color4f=skia.Color4f(0.85, 0.92, 1.0, 0.28 * eff_a), AntiAlias=True,
        Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.5, 0.9 * ui_sc),
    ))
    canvas.drawCircle(cx, cy, r_outer - 0.5 * ui_sc, skia.Paint(
        Color4f=skia.Color4f(min(1.0, rf + 0.28), min(1.0, gf + 0.28), 1.0, 0.82 * eff_a),
        AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.9, 1.45 * ui_sc),
    ))


def _draw_loupe_badge(canvas: skia.Canvas, cx: float, cy: float, radius: float, bezel_width: float, label: str, subtitle: Optional[str], r_col: Tuple[int, int, int], ui_sc: float, eff_a: float) -> None:
    """Internal helper to draw loupe badge."""
    f_lbl = get_font("Inter", max(6, int(round(11 * ui_sc))), bold=True)
    f_sub = get_font("Inter", max(5, int(round(9 * ui_sc)))) if subtitle else None
    lbl_str = str(label).upper()
    lbl_w, lbl_h = f_lbl.measure(lbl_str)[0], float(f_lbl.get_height())
    sub_w, sub_h = (f_sub.measure(str(subtitle))[0], float(f_sub.get_height())) if f_sub is not None else (0.0, 0.0)

    pad_l, pad_r, pad_y = max(13.0, 18.0 * ui_sc), max(8.0, 14.0 * ui_sc), max(4.0, 7.0 * ui_sc)
    line_gap = max(2.0, 4.0 * ui_sc) if f_sub is not None else 0.0
    card_w = max(180.0 * ui_sc, max(lbl_w, sub_w) + pad_l + pad_r)
    card_h = max((44.0 if subtitle else 32.0) * ui_sc, lbl_h + (line_gap + sub_h if f_sub is not None else 0.0) + pad_y * 2.0)
    badge_y = (cy - radius - bezel_width - card_h - 10.0 * ui_sc) if (cy - radius - bezel_width - card_h - 12.0 * ui_sc > 10.0 * ui_sc) else (cy + radius + bezel_width + 12.0 * ui_sc)
    badge_x = cx - card_w * 0.5

    c_bw, c_rad = max(0.75, 1.5 * ui_sc), max(3.5, 6.0 * ui_sc)
    c_rect = skia.Rect(badge_x, badge_y, badge_x + card_w, badge_y + card_h)
    canvas.drawRoundRect(c_rect, c_rad, c_rad, skia.Paint(Color4f=skia.Color4f(0.06, 0.09, 0.16, 0.92 * eff_a), AntiAlias=True))
    canvas.drawRoundRect(
        c_rect.makeInset(c_bw * 0.5, c_bw * 0.5), max(0.0, c_rad - c_bw * 0.5), max(0.0, c_rad - c_bw * 0.5),
        skia.Paint(Color4f=skia.Color4f(0.20, 0.25, 0.35, 0.85 * eff_a), AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=c_bw),
    )
    pip_my, pip_r = max(4.0, 7.0 * ui_sc), max(1.0, 1.5 * ui_sc)
    canvas.drawRoundRect(
        skia.Rect(badge_x + max(5.0, 8.0 * ui_sc), badge_y + pip_my, badge_x + max(5.0, 8.0 * ui_sc) + max(2.5, 3.5 * ui_sc), badge_y + card_h - pip_my),
        pip_r, pip_r, skia.Paint(Color4f=skia.Color4f(r_col[0] / 255.0, r_col[1] / 255.0, r_col[2] / 255.0, 0.95 * eff_a), AntiAlias=True),
    )
    if f_sub is None:
        f_lbl.draw_to_canvas(canvas, lbl_str, pos=(badge_x + pad_l, badge_y + card_h * 0.5), color=(241, 245, 249), alpha=eff_a, anchor="midleft")
    else:
        f_lbl.draw_to_canvas(canvas, lbl_str, pos=(badge_x + pad_l, badge_y + pad_y), color=(241, 245, 249), alpha=eff_a)
        f_sub.draw_to_canvas(canvas, str(subtitle), pos=(badge_x + pad_l, badge_y + pad_y + lbl_h + line_gap), color=(148, 163, 184), alpha=0.85 * eff_a)


_LOUPE_DEFAULTS = {
    "bezel_style": "tactical",
    "bezel_width": 13.5,
    "reticle": True,
    "reticle_crosshair": False,
    "show_zoom_badge": False,
    "reticle_color": "cyan",
    "show_callout_cone": True,
    "cone_color": None,
    "label": None,
    "subtitle": None,
    "handle": False,
    "handle_angle_deg": 45.0,
    "handle_length": 85.0,
    "glare_alpha": 1.0,
    "shadow": True,
    "progress": 1.0,
    "scan_phase": 0.0,
    "alpha": 1.0,
}


def draw_magnifying_loupe(
    canvas: skia.Canvas,
    source_pos: Tuple[float, float],
    center: Optional[Tuple[float, float]] = None,
    radius: float = 95.0,
    zoom: float = 2.5,
    source: Optional[Union[skia.Image, Surface, Any]] = None,
    **opts,
) -> None:
    """Renders a forensic optical magnifying loupe callout with metallic bezel and reticle."""
    cfg = extract_opts(opts, _LOUPE_DEFAULTS, "draw_magnifying_loupe")
    eff_a = max(0.0, min(1.0, float(cfg["alpha"])))
    prog = max(0.0, min(1.0, float(cfg["progress"])))
    if eff_a <= 0.001 or prog <= 0.001:
        return
    canvas = resolve_skia_canvas(canvas)
    sx, sy = float(source_pos[0]), float(source_pos[1])
    cx, cy = (sx, sy) if center is None else (float(center[0]), float(center[1]))
    ui_sc = canvas_ui_scale(canvas)
    radius, zoom = max(10.0 * ui_sc, float(radius)), max(1.0, float(zoom))
    bezel_width = max(2.0 * ui_sc, float(cfg["bezel_width"]) * ui_sc)
    r_src, dist = radius / zoom, math.hypot(cx - sx, cy - sy)

    target_p = min(1.0, prog / 0.45) if prog < 1.0 else 1.0
    beam_p = max(0.0, min(1.0, (prog - 0.12) / 0.58)) if prog < 1.0 else 1.0
    lens_p = max(0.0, min(1.0, (prog - 0.30) / 0.70)) if prog < 1.0 else 1.0
    lens_r = radius * (0.68 + 0.32 * lens_p)
    lens_a = eff_a * lens_p
    scan_phase = float(cfg["scan_phase"])

    source_img, orig_total_matrix = _resolve_loupe_source_and_matrix(canvas, source)
    b_style = cfg["bezel_style"]
    b_pal = resolve_named_preset(b_style, LOUPE_BEZEL_PALETTES, "loupe bezel style")
    r_col = _resolve_named_color_tuple(cfg["reticle_color"], LOUPE_RETICLE_PALETTES, "loupe reticle color")
    c_col = _resolve_named_color_tuple(cfg["cone_color"], LOUPE_RETICLE_PALETTES, "loupe cone color") if cfg["cone_color"] is not None else r_col

    if cfg["show_callout_cone"] and dist > (radius + r_src + 5.0 * ui_sc):
        _draw_loupe_callout_cone(canvas, (sx, sy), (cx, cy), lens_r + bezel_width * 0.85, r_src, dist, c_col, ui_sc, eff_a, beam_p=beam_p, target_p=target_p, scan_phase=scan_phase)
    if lens_p > 0.01:
        if cfg["shadow"]:
            canvas.drawCircle(cx + 4.0 * ui_sc, cy + 8.0 * ui_sc, lens_r + bezel_width * 0.8, skia.Paint(Color4f=skia.Color4f(0.0, 0.0, 0.0, 0.42 * lens_a), AntiAlias=True, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 10.0 * ui_sc)))
        if cfg["handle"]:
            _draw_loupe_handle(canvas, cx, cy, lens_r, bezel_width, cfg["handle_angle_deg"], cfg["handle_length"], b_pal, ui_sc, lens_a, bool(cfg["shadow"]))
        _draw_loupe_lens(canvas, (sx, sy, cx, cy, lens_r, zoom), source_img, orig_total_matrix, cfg["glare_alpha"], ui_sc, lens_a)
        if cfg["reticle"]:
            _draw_loupe_reticle(
                canvas, cx, cy, lens_r, zoom, r_col, ui_sc, lens_a,
                scan_phase=scan_phase, crosshair=bool(cfg["reticle_crosshair"]),
                show_zoom_badge=bool(cfg["show_zoom_badge"]),
            )
        _draw_loupe_bezel(canvas, cx, cy, lens_r, bezel_width, b_pal, r_col, ui_sc, lens_a)
        if cfg["label"] and lens_a > 0.05:
            _draw_loupe_badge(canvas, cx, cy, lens_r, bezel_width, cfg["label"], cfg["subtitle"], r_col, ui_sc, lens_a)


__all__ = ["draw_magnifying_loupe"]
