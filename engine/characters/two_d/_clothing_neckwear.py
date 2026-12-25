"""
Collars, neckwear, buttons, ribbons, and hoodie drawstring grommets for character apparel.
"""

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import skia

from engine.core.rect import Rect
from engine.core.surface import Surface, _parse_color
from .._opts import rgb_luminance, shade_rgba, tank_trim_palette
from ._prim_torso import _get_shoulder_specs, get_neck_specs, get_shoulder_slope_y, get_torso_path
from ..config import CharacterConfig
from ..types import BodyType, ShirtStyle


BOWTIE_KY_RATIO = 0.056


def _draw_bowtie(
    surface: Surface, cx: float, cy: float, torso_w: float, torso_h: float, sc: float,
    config: CharacterConfig, opacity: int = 255,
) -> None:
    """Draws a tailored self-tie silk bowtie with layered back loops, soft pleat shading, and compact knot."""
    eff_alpha = max(0, min(255, int(opacity)))
    if not getattr(config, "bowtie", False) or eff_alpha <= 0:
        return
    tw, th = float(torso_w * sc), float(torso_h * sc)
    if tw <= 2.0 or th <= 2.0:
        return
    ky = float(cy - th * 0.5) + th * BOWTIE_KY_RATIO
    kw, kh = max(3.2, tw * 0.048), max(3.4, th * 0.046)
    bw, bh = max(5.5, tw * 0.158), max(5.0, th * 0.068)

    r, g, b = getattr(config, "bowtie_color", (200, 180, 60))[:3]
    t_rgb = (r, g, b)
    t_deep = shade_rgba(t_rgb, 0.68, alpha=eff_alpha)
    t_dark = shade_rgba(t_rgb, 0.82, alpha=eff_alpha)
    t_hi = shade_rgba(t_rgb, 1.15, 16, alpha=eff_alpha)
    t_rim = shade_rgba(t_rgb, 0.72, alpha=min(255, int(round(eff_alpha * 0.55))))
    canvas = getattr(surface, "canvas", None)
    if canvas is None:
        for sign in (-1, 1):
            wing = [(cx + sign, ky), (cx + sign * bw, ky - bh), (cx + sign * bw, ky + bh)]
            surface.draw_polygon(wing, (*t_rgb, eff_alpha))
            surface.draw_polygon(wing, t_deep, width=1)
        k_rect = Rect(cx - kw * 0.5, ky - kh * 0.5, kw, kh)
        surface.draw_ellipse(k_rect, (*t_rgb, eff_alpha))
        surface.draw_ellipse(k_rect, t_deep, width=1)
        return

    def _build_tailored_wing(sign: float, sx: float = 1.0, sy: float = 1.0, x_off: float = 0.0, y_off: float = 0.0) -> skia.Path:
        """Constructs a crisp tailored bowtie wing with flared diagonal blades and smoothly rounded ends."""
        wp = skia.Path()
        wx, wy = bw * sx, bh * sy
        x0 = cx + x_off
        yc = ky + y_off
        in_x = x0 + sign * (kw * 0.28)
        in_y = kh * 0.34 * sy
        tip_x = x0 + sign * (wx * 0.91)
        out_x = x0 + sign * (wx * 1.02)
        wp.moveTo(float(in_x), float(yc - in_y))
        wp.quadTo(float(x0 + sign * wx * 0.62), float(yc - wy * 0.82), float(tip_x), float(yc - wy))
        wp.quadTo(float(out_x), float(yc), float(tip_x), float(yc + wy))
        wp.quadTo(float(x0 + sign * wx * 0.62), float(yc + wy * 0.82), float(in_x), float(yc + in_y))
        wp.close()
        return wp

    sw_rim = max(0.45, tw * 0.0038)

    # 1. Soft cast drop shadow beneath the entire bowtie onto collar flaps & shirt front
    sh_p = skia.Path()
    for sign in (-1.0, 1.0):
        sh_p.addPath(_build_tailored_wing(sign))
    canvas.save()
    canvas.translate(0.0, max(1.0, th * 0.010))
    canvas.drawPath(
        sh_p,
        skia.Paint(
            Color=_parse_color((8, 12, 22, int(round(58 * eff_alpha / 255.0)))),
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.8, tw * 0.009)),
            AntiAlias=True,
        ),
    )
    canvas.restore()

    # 2. Recessed rear loops peeking cleanly behind the outer angled edges
    for sign in (-1.0, 1.0):
        rear_p = _build_tailored_wing(sign, sx=0.98, sy=0.94, x_off=sign * bw * 0.055, y_off=-bh * 0.025)
        rear_grad = skia.GradientShader.MakeLinear(
            points=[skia.Point(float(cx + sign * kw * 0.4), ky), skia.Point(float(cx + sign * bw * 1.04), ky)],
            colors=[_parse_color(t_deep), _parse_color(t_dark)],
            positions=[0.0, 1.0],
        )
        canvas.drawPath(rear_p, skia.Paint(Shader=rear_grad, Style=skia.Paint.kFill_Style, AntiAlias=True))
        canvas.drawPath(rear_p, skia.Paint(Color=_parse_color(t_rim), Style=skia.Paint.kStroke_Style, StrokeWidth=sw_rim, AntiAlias=True))

    # 3. Sculpted front wings with cylindrical silk shading and soft pinched fabric fold gradients
    for sign in (-1.0, 1.0):
        wp = _build_tailored_wing(sign)
        wing_grad = skia.GradientShader.MakeLinear(
            points=[skia.Point(float(cx + sign * kw * 0.25), ky), skia.Point(float(cx + sign * bw), ky)],
            colors=[_parse_color(t_deep), _parse_color((*t_rgb, eff_alpha)), _parse_color(t_hi), _parse_color(t_dark)],
            positions=[0.0, 0.30, 0.62, 1.0],
        )
        canvas.drawPath(wp, skia.Paint(Shader=wing_grad, Style=skia.Paint.kFill_Style, AntiAlias=True))

        canvas.save()
        canvas.clipPath(wp, doAntiAlias=True)
        # Gentle vertical 3D silk volume gradient across front blade
        v_grad = skia.GradientShader.MakeLinear(
            points=[skia.Point(0.0, float(ky - bh)), skia.Point(0.0, float(ky + bh))],
            colors=[
                _parse_color((255, 255, 245, int(round(30 * eff_alpha / 255.0)))),
                _parse_color((0, 0, 0, 0)),
                _parse_color((10, 12, 20, int(round(44 * eff_alpha / 255.0)))),
            ],
            positions=[0.0, 0.46, 1.0],
        )
        canvas.drawPaint(skia.Paint(Shader=v_grad, AntiAlias=True))

        # Soft pinched silk pleat shadows fanning smoothly from the knot (zero hard ink lines)
        for py_s in (-1.0, 1.0):
            fold = skia.Path()
            fold.moveTo(float(cx + sign * kw * 0.30), float(ky + py_s * kh * 0.14))
            fold.lineTo(float(cx + sign * bw * 0.74), float(ky + py_s * bh * 0.22))
            fold.lineTo(float(cx + sign * bw * 0.72), float(ky + py_s * bh * 0.44))
            fold.close()
            fold_grad = skia.GradientShader.MakeLinear(
                points=[skia.Point(float(cx + sign * kw * 0.30), ky), skia.Point(float(cx + sign * bw * 0.74), ky)],
                colors=[_parse_color((10, 12, 20, int(round(78 * eff_alpha / 255.0)))), _parse_color((10, 12, 20, 0))],
                positions=[0.0, 1.0],
            )
            canvas.drawPath(fold, skia.Paint(Shader=fold_grad, AntiAlias=True))

        # Delicate central satin highlight wedge radiating along the gathered ridge
        crest = skia.Path()
        crest.moveTo(float(cx + sign * kw * 0.34), float(ky))
        crest.lineTo(float(cx + sign * bw * 0.72), float(ky - bh * 0.14))
        crest.lineTo(float(cx + sign * bw * 0.72), float(ky + bh * 0.14))
        crest.close()
        crest_grad = skia.GradientShader.MakeLinear(
            points=[skia.Point(float(cx + sign * kw * 0.34), ky), skia.Point(float(cx + sign * bw * 0.72), ky)],
            colors=[_parse_color((255, 255, 240, int(round(56 * eff_alpha / 255.0)))), _parse_color((255, 255, 240, 0))],
            positions=[0.0, 1.0],
        )
        canvas.drawPath(crest, skia.Paint(Shader=crest_grad, AntiAlias=True))
        canvas.restore()

        canvas.drawPath(wp, skia.Paint(Color=_parse_color(t_rim), Style=skia.Paint.kStroke_Style, StrokeWidth=sw_rim, StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True))

    # 4. Compact softly wrapped vertical silk center knot tucked snugly inside the wing pinch
    k_w_t, k_w_m = kw * 0.50, kw * 0.44
    knot_p = skia.Path()
    knot_p.moveTo(float(cx - k_w_t), float(ky - kh * 0.46))
    knot_p.quadTo(float(cx), float(ky - kh * 0.54), float(cx + k_w_t), float(ky - kh * 0.46))
    knot_p.quadTo(float(cx + k_w_m), float(ky), float(cx + k_w_t), float(ky + kh * 0.46))
    knot_p.quadTo(float(cx), float(ky + kh * 0.54), float(cx - k_w_t), float(ky + kh * 0.46))
    knot_p.quadTo(float(cx - k_w_m), float(ky), float(cx - k_w_t), float(ky - kh * 0.46))
    knot_p.close()

    canvas.save()
    canvas.drawPath(
        knot_p,
        skia.Paint(
            Color=_parse_color((8, 10, 18, int(round(62 * eff_alpha / 255.0)))),
            MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.7, tw * 0.008)),
            AntiAlias=True,
        ),
    )
    canvas.restore()

    knot_h = skia.GradientShader.MakeLinear(
        points=[skia.Point(float(cx - k_w_t), ky), skia.Point(float(cx + k_w_t), ky)],
        colors=[_parse_color(t_deep), _parse_color((*t_rgb, eff_alpha)), _parse_color(t_hi), _parse_color(t_dark)],
        positions=[0.0, 0.28, 0.52, 1.0],
    )
    canvas.drawPath(knot_p, skia.Paint(Shader=knot_h, Style=skia.Paint.kFill_Style, AntiAlias=True))
    knot_v = skia.GradientShader.MakeLinear(
        points=[skia.Point(0.0, float(ky - kh * 0.54)), skia.Point(0.0, float(ky + kh * 0.54))],
        colors=[_parse_color((10, 12, 20, int(round(46 * eff_alpha / 255.0)))), _parse_color((0, 0, 0, 0)), _parse_color((10, 12, 20, int(round(56 * eff_alpha / 255.0))))],
        positions=[0.0, 0.45, 1.0],
    )
    canvas.drawPath(knot_p, skia.Paint(Shader=knot_v, Style=skia.Paint.kFill_Style, AntiAlias=True))
    canvas.drawPath(knot_p, skia.Paint(Color=_parse_color(t_rim), Style=skia.Paint.kStroke_Style, StrokeWidth=sw_rim, StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True))


def _compute_miter_normal(i: int, n: int, seg_dx: List[float], seg_dy: List[float]) -> Tuple[float, float, float]:
    """Computes continuous normal vector and miter length scale at polyline vertex `i`."""
    if i == 0:
        return -seg_dy[0], seg_dx[0], 1.0
    if i == n - 1:
        return -seg_dy[-1], seg_dx[-1], 1.0
    nx1, ny1 = -seg_dy[i - 1], seg_dx[i - 1]
    nx2, ny2 = -seg_dy[i], seg_dx[i]
    avg_nx, avg_ny = nx1 + nx2, ny1 + ny2
    avg_len = math.hypot(avg_nx, avg_ny)
    if avg_len <= 1e-4:
        return nx1, ny1, 1.0
    nx, ny = avg_nx / avg_len, avg_ny / avg_len
    return nx, ny, 1.0 / max(0.5, nx * nx1 + ny * ny1)


def _make_ribbon_polygon(pts: List[Tuple[float, float]], width: float) -> List[Tuple[float, float]]:
    """Constructs a closed non-self-intersecting ribbon polygon around polyline `pts`."""
    if len(pts) < 2:
        return []
    clean_pts = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - clean_pts[-1][0], p[1] - clean_pts[-1][1]) > 1e-3:
            clean_pts.append(p)
    n = len(clean_pts)
    if n < 2:
        return []
    hw = width / 2.0
    seg_dx, seg_dy = [], []
    for i in range(n - 1):
        dx, dy = clean_pts[i + 1][0] - clean_pts[i][0], clean_pts[i + 1][1] - clean_pts[i][1]
        seg_len = math.hypot(dx, dy)
        seg_dx.append(dx / seg_len if seg_len > 0 else 1.0)
        seg_dy.append(dy / seg_len if seg_len > 0 else 0.0)
    left_pts, right_pts = [], []
    for i in range(n):
        nx, ny, m_scale = _compute_miter_normal(i, n, seg_dx, seg_dy)
        eff_hw = hw * m_scale
        left_pts.append((clean_pts[i][0] + nx * eff_hw, clean_pts[i][1] + ny * eff_hw))
        right_pts.append((clean_pts[i][0] - nx * eff_hw, clean_pts[i][1] - ny * eff_hw))
    return left_pts + list(reversed(right_pts))


def _draw_shirt_button(
    surface: Surface, bx: float, by: float, btn_r: float,
    b_shadow: Tuple[int, ...], b_rim: Tuple[int, ...], b_face: Tuple[int, ...],
    b_cup: Tuple[int, ...], b_eyelet: Tuple[int, ...],
) -> None:
    """Draws a tailored 4-hole dress shirt button with beveled rim, concave dish, and drop shadow."""
    r = float(btn_r)
    if r <= 1.0:
        surface.draw_rect((bx, by, 1, 1), b_rim)
        return
    canvas = getattr(surface, "canvas", None)
    if canvas is not None:
        # Soft cast drop shadow beneath the button onto the shirt placket
        canvas.drawCircle(
            float(bx), float(by + max(0.7, r * 0.22)), float(r * 1.06),
            skia.Paint(
                Color=_parse_color((12, 18, 32, 68)),
                MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, max(0.6, r * 0.28)),
                AntiAlias=True,
            ),
        )
        # Beveled outer mother-of-pearl body
        rim_grad = skia.GradientShader.MakeLinear(
            points=[skia.Point(0.0, float(by - r)), skia.Point(0.0, float(by + r))],
            colors=[_parse_color(b_face), _parse_color(b_cup)],
            positions=[0.0, 1.0],
        )
        canvas.drawCircle(float(bx), float(by), r, skia.Paint(Shader=rim_grad, AntiAlias=True))
        canvas.drawCircle(
            float(bx), float(by), r,
            skia.Paint(Color=_parse_color(b_rim), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.65, r * 0.14), AntiAlias=True),
        )
        # Concave inner dish (inverted top-shadow -> bottom-catchlight)
        dish_r = max(0.8, r * 0.64)
        dish_grad = skia.GradientShader.MakeLinear(
            points=[skia.Point(0.0, float(by - dish_r)), skia.Point(0.0, float(by + dish_r))],
            colors=[_parse_color(b_cup), _parse_color(b_face)],
            positions=[0.0, 1.0],
        )
        canvas.drawCircle(float(bx), float(by), dish_r, skia.Paint(Shader=dish_grad, AntiAlias=True))
        canvas.drawCircle(
            float(bx), float(by), dish_r,
            skia.Paint(Color=_parse_color((*b_rim[:3], 115)), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.45, r * 0.08), AntiAlias=True),
        )
        # 4 symmetrical thread eyelets
        hole_off = r * 0.27
        hole_r = max(0.45, r * 0.12)
        hole_p = skia.Paint(Color=_parse_color(b_eyelet), AntiAlias=True)
        for dx in (-hole_off, hole_off):
            for dy in (-hole_off, hole_off):
                canvas.drawCircle(float(bx + dx), float(by + dy), hole_r, hole_p)
        return

    ir = int(round(r))
    surface.draw_circle((bx, by + 1), ir, b_shadow)
    surface.draw_circle((bx, by), ir, b_rim)
    surface.draw_circle((bx, by), max(1, ir - 1), b_face)
    if ir >= 4:
        surface.draw_circle((bx, by), ir - 2, b_cup, width=1)
    if ir >= 2:
        surface.draw_circle((bx, by), max(1, int(round(ir * 0.2))), b_eyelet)


def _draw_hoodie_grommet_and_aglet(surface: Surface, ccx: float, ccy: float, geom: Dict[str, Any]) -> None:
    """Draws a metallic eyelet grommet, braided cord, and cylinder aglet at `(ccx, ccy)`."""
    r_eye, bw, in_r, sh_r = geom["R"], geom["BW"], geom["IN_R"], geom["SH_R"]
    cord_len, cord_w, aglet_h, aglet_w = geom["cord_len"], geom["cord_w"], geom["aglet_h"], geom["aglet_w"]
    aglet_rad, crimp_y_off, spec_w = geom["aglet_rad"], geom["crimp_y_off"], geom["spec_w"]

    c_sh_y = max(1, int(round(geom["eyelet_r"] * 0.18)))
    surface.draw_circle((ccx, ccy + c_sh_y), sh_r, (20, 25, 35, 110))
    surface.draw_line((ccx, ccy + c_sh_y), (ccx, ccy + cord_len + aglet_h), (20, 25, 35, 75), width=cord_w + 2)
    surface.draw_circle((ccx, ccy), r_eye, (155, 160, 172, 255))
    surface.draw_circle((ccx, ccy), max(1, r_eye - 1), (220, 225, 235, 255), width=1)
    surface.draw_circle((ccx, ccy), in_r, (22, 26, 36, 255))

    r_out, r_in = r_eye - 0.5, max(in_r + 0.5, r_eye - max(1.0, bw / 2.0))
    angles = [1.15 + (2.65 - 1.15) * i / 15.0 for i in range(16)]
    outer_pts = [(ccx + r_out * math.cos(a), ccy - r_out * math.sin(a)) for a in angles]
    inner_pts = [(ccx + r_in * math.cos(a), ccy - r_in * math.sin(a)) for a in reversed(angles)]
    surface.draw_polygon(outer_pts + inner_pts, (255, 255, 255, 220))

    surface.draw_circle((ccx, ccy), cord_w * 0.5, (246, 248, 252, 255))
    surface.draw_circle((ccx, ccy), cord_w * 0.5, (215, 220, 230, 255), width=1)

    c_ay, c_ax = ccy + cord_len, ccx - aglet_w * 0.5
    surface.draw_rect((ccx - cord_w * 0.5, ccy, cord_w, (c_ay + crimp_y_off) - ccy), (246, 248, 252, 255))
    surface.draw_rect(Rect(c_ax, c_ay, aglet_w, aglet_h), (195, 200, 210, 255), radius=aglet_rad)
    if aglet_w > spec_w * 2 and aglet_h > aglet_rad + 1:
        surface.draw_rect((c_ax + spec_w, c_ay + 1, spec_w, max(1, aglet_h - aglet_rad - 1)), (255, 255, 255, 255))
        surface.draw_rect((c_ax + aglet_w - spec_w * 2, c_ay + 1, spec_w, max(1, aglet_h - aglet_rad - 1)), (135, 140, 150, 255))
    if aglet_h > crimp_y_off:
        surface.draw_rect((c_ax, c_ay + crimp_y_off, aglet_w, spec_w), (105, 110, 120, 255))


def _draw_collar_band_and_rims(
    canvas: skia.Canvas, torso_clip: Optional[skia.Path],
    geom: Tuple[float, float, float, float, float],
    rings: Tuple[List[Tuple[float, float]], List[Tuple[float, float]]],
    rib_col: Tuple[int, ...], edge_col: Tuple[int, ...],
    top_ext: float = 0.6,
) -> None:
    """Draws the collar rib band fill, subtle knit sheen gradient, and inner/outer seam strokes."""
    _, real_top_y, _, eff_ry, eff_rib = geom
    in_pts, out_pts = rings
    y_top_ext = float(real_top_y - top_ext)
    canvas.save()
    if torso_clip is not None:
        canvas.clipPath(torso_clip, doAntiAlias=True)
    collar_path = skia.Path()
    collar_path.moveTo(float(out_pts[0][0]), y_top_ext)
    for pt in out_pts:
        collar_path.lineTo(float(pt[0]), float(pt[1]))
    collar_path.lineTo(float(out_pts[-1][0]), y_top_ext)
    collar_path.lineTo(float(in_pts[-1][0]), y_top_ext)
    for pt in reversed(in_pts):
        collar_path.lineTo(float(pt[0]), float(pt[1]))
    collar_path.lineTo(float(in_pts[0][0]), y_top_ext)
    collar_path.close()
    canvas.drawPath(collar_path, skia.Paint(Color=_parse_color(rib_col), Style=skia.Paint.kFill_Style, AntiAlias=True))

    canvas.save()
    canvas.clipPath(collar_path, doAntiAlias=True)
    mid_grad = skia.GradientShader.MakeLinear(
        points=[skia.Point(0.0, float(real_top_y)), skia.Point(0.0, float(real_top_y + eff_ry + eff_rib))],
        colors=[_parse_color((0, 0, 0, 14)), _parse_color((255, 255, 255, 22)), _parse_color((0, 0, 0, 18))],
        positions=[0.0, 0.55, 1.0],
    )
    canvas.drawPath(collar_path, skia.Paint(Shader=mid_grad, AntiAlias=True))
    canvas.restore()

    p_edge = skia.Paint(Color=_parse_color(edge_col), Style=skia.Paint.kStroke_Style, StrokeWidth=float(max(0.8, min(1.35, eff_rib * 0.24))), StrokeCap=skia.Paint.kRound_Cap, StrokeJoin=skia.Paint.kRound_Join, AntiAlias=True)
    for pts_ring in (out_pts, in_pts):
        rp = skia.Path()
        rp.moveTo(float(pts_ring[0][0]), y_top_ext)
        for pt in pts_ring:
            rp.lineTo(float(pt[0]), float(pt[1]))
        rp.lineTo(float(pts_ring[-1][0]), y_top_ext)
        canvas.drawPath(rp, p_edge)
    canvas.restore()


def _draw_collar_skia(
    canvas: skia.Canvas, torso_clip: Optional[skia.Path],
    geom: Tuple[float, float, float, float, float],
    rings: Tuple[List[Tuple[float, float]], List[Tuple[float, float]]],
    colors: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], int],
    top_ext: float = 1.4,
) -> None:
    """Renders rounded collar shadow, neck opening, cushion highlight, and rim strokes onto Skia canvas."""
    cx, real_top_y, in_rx, _, eff_rib = geom
    in_pts, out_pts = rings
    skin_a, rib_col, edge_col, shadow_alpha = colors
    y_top_ext = float(real_top_y - top_ext)
    canvas.save()
    if torso_clip is not None:
        canvas.clipPath(torso_clip, doAntiAlias=True)
    out_fill = skia.Path()
    out_fill.moveTo(float(out_pts[0][0]), y_top_ext)
    for pt in out_pts:
        out_fill.lineTo(float(pt[0]), float(pt[1]))
    out_fill.lineTo(float(out_pts[-1][0]), y_top_ext)
    out_fill.close()
    canvas.save()
    canvas.translate(0.0, max(0.8, eff_rib * 0.32))
    canvas.drawPath(out_fill, skia.Paint(Color=_parse_color((10, 14, 24, int(shadow_alpha))), Style=skia.Paint.kFill_Style, MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, float(max(0.9, eff_rib * 0.42))), AntiAlias=True))
    canvas.restore()
    canvas.restore()

    skin_path = skia.Path()
    skin_path.moveTo(float(cx - in_rx + 0.35), y_top_ext)
    skin_path.lineTo(float(in_pts[0][0]), float(real_top_y))
    for pt in in_pts[1:]:
        skin_path.lineTo(float(pt[0]), float(pt[1]))
    skin_path.lineTo(float(cx + in_rx - 0.35), y_top_ext)
    skin_path.close()
    canvas.drawPath(skin_path, skia.Paint(Color=_parse_color(skin_a), Style=skia.Paint.kFill_Style, AntiAlias=True))
    _draw_collar_band_and_rims(canvas, torso_clip, geom, rings, rib_col, edge_col, top_ext=top_ext)


def _build_collar_scoop_specs(
    cx: float, real_top_y: float, tw_f: float, th_f: float, w_col: float, rib_thick: float, in_ry: float, cfg: CharacterConfig,
) -> Tuple[float, float, float, float, List[Tuple[float, float]], List[Tuple[float, float]]]:
    """Computes inner/outer collar curve points for rounded necklines (T-shirt, tank top)."""
    _, neck_half, _, _, _, _, _, _ = _get_shoulder_specs(tw_f, th_f, 0.0, cfg)
    in_rx = max(2.0, float(w_col) * 0.5)
    eff_rib = min(float(rib_thick), max(1.6, (neck_half - in_rx) * 0.92)) if neck_half > in_rx + 1.8 else float(rib_thick)
    eff_ry = max(eff_rib * 1.15, float(in_ry))

    in_pts, out_pts = [], []
    for i in range(73):
        a = math.pi * (i / 72.0)
        ca, sa = math.cos(a), math.sin(a)
        ix, iy = float(cx) - in_rx * ca, real_top_y + eff_ry * sa
        in_pts.append((ix, iy))
        nx_raw, ny_raw = -eff_ry * ca, in_rx * sa
        n_len = max(1e-6, math.hypot(nx_raw, ny_raw))
        out_pts.append((ix + eff_rib * nx_raw / n_len, iy + eff_rib * ny_raw / n_len))
    return in_rx, eff_ry, eff_rib, neck_half, in_pts, out_pts


def get_collar_neck_clip_and_rim(
    torso_pos: Tuple[float, float], torso_w: float, torso_h: float, sc: float,
    w_col: float, rib_thick: float, in_ry: float, edge_col: Tuple[int, int, int, int],
    cfg: CharacterConfig, body_yaw: float = 0.0, is_3d: bool = False,
) -> Tuple[skia.Path, skia.Path, float]:
    """Returns `(upper_neck_scoop_clip, inner_rim_path, stroke_w)` in screen space so PuppetNeck bridges seamlessly into the collar."""
    cx, cy = float(torso_pos[0]), float(torso_pos[1])
    yaw = max(-1.0, min(1.0, float(body_yaw)))
    tw_raw, th_f = max(2.0, float(torso_w * sc)), max(2.0, float(torso_h * sc))
    if is_3d:
        by_rad = yaw * 0.52
        tw_f = max(2.0, tw_raw * math.cos(by_rad))
        cx += tw_raw * 0.097 * math.sin(by_rad)
        w_col_eff = w_col * math.cos(by_rad)
    else:
        tw_f = max(2.0, tw_raw * math.cos(yaw * 0.52))
        cx += yaw * tw_f * 0.10
        w_col_eff = w_col
    real_top_y = cy - th_f * 0.5
    in_rx, _, eff_rib, _, in_pts, _ = _build_collar_scoop_specs(
        cx, real_top_y, tw_f, th_f, w_col_eff, rib_thick, in_ry, cfg,
    )
    pad_top = th_f * 1.4
    pad_side = max(in_rx * 2.2, tw_f * 0.45)
    clip_p = skia.Path()
    clip_p.moveTo(cx - pad_side, real_top_y - pad_top)
    clip_p.lineTo(cx + pad_side, real_top_y - pad_top)
    clip_p.lineTo(cx + pad_side, real_top_y + 0.05)
    clip_p.lineTo(float(in_pts[-1][0]), float(real_top_y + 0.05))
    for pt in reversed(in_pts):
        clip_p.lineTo(float(pt[0]), float(pt[1]))
    clip_p.lineTo(float(in_pts[0][0]), float(real_top_y + 0.05))
    clip_p.lineTo(cx - pad_side, real_top_y + 0.05)
    clip_p.close()

    rim_p = skia.Path()
    rim_p.moveTo(float(in_pts[0][0]), float(real_top_y - 0.5))
    for pt in in_pts:
        rim_p.lineTo(float(pt[0]), float(pt[1]))
    rim_p.lineTo(float(in_pts[-1][0]), float(real_top_y - 0.5))
    sw = float(max(0.8, min(1.35, eff_rib * 0.24)))
    return clip_p, rim_p, sw


def should_bridge_collar_neck(config: Any, is_back: bool, surface: Surface, is_3d: bool = False) -> bool:
    """Returns True when `PuppetNeck` should bridge directly into a T-shirt/tank-top scoop collar on Skia."""
    if config is None or getattr(surface, "canvas", None) is None:
        return False
    if is_back and not is_3d:
        return False
    return getattr(config, "shirt_style", ShirtStyle.T_SHIRT) in (ShirtStyle.T_SHIRT, ShirtStyle.TANK_TOP)


def _resolve_rounded_collar_params(
    torso_w: float, eff_tw: float, torso_h: float, sc: float, config: CharacterConfig,
) -> Tuple[float, float, float, Tuple[int, int, int, int]]:
    """Computes `(neck_cur_w, rib_thick, in_ry, edge_col)` matching `_draw_tshirt_torso` / `_draw_tank_top_torso`."""
    bp = config.get_body_params() if hasattr(config, "get_body_params") else {}
    sf_est = (torso_w * sc) / (0.58 * bp.get("torso_w", 1.0))
    _, _, neck_cur_w, _, _ = get_neck_specs(sf_est, config)
    tw, th = max(2, int(round(eff_tw * sc))), max(2, int(round(torso_h * sc)))
    rgb = tuple(getattr(config, "shirt_color", (50, 100, 200))[:3])
    cid = getattr(config, "character_id", "")
    body = getattr(config, "body_type", BodyType.AVERAGE)
    style = getattr(config, "shirt_style", ShirtStyle.T_SHIRT)
    if style == ShirtStyle.TANK_TOP:
        trim_w = max(2.0, tw * 0.036)
        in_ry = max(trim_w * 1.25, neck_cur_w * 0.34, th * 0.044)
        _, edge_col = tank_trim_palette(cid, body, rgb)
        return neck_cur_w, trim_w, in_ry, edge_col
    is_child = (cid == "child" or body == BodyType.CHILD)
    rib_thick = max(2.0, tw * (0.040 if is_child else 0.038))
    in_ry = max(rib_thick * 1.25, neck_cur_w * (0.38 if is_child else 0.34), th * (0.044 if is_child else 0.046))
    return neck_cur_w, rib_thick, in_ry, shade_rgba(rgb, 0.72)


def _project_atlas_uvs_to_screen(
    pts_uv: List[Tuple[float, float]],
    ren_v: np.ndarray,
    render_uvs: np.ndarray,
    tris_base: np.ndarray,
    uv_box: Tuple[float, float, float, float],
    tx_scr: float,
    ty_scr: float,
    px_per_unit: float,
) -> List[Tuple[float, float]]:
    """Projects normalized front-torso atlas UV points `(u, v)` onto exact deformed 3D screen `(sx, sy)`."""
    u0, v0, u1, v1 = uv_box
    tri_uv = render_uvs[tris_base]  # (T, 3, 2)
    tri_v = ren_v[tris_base]
    tri_z = tri_v[:, :, 2].mean(axis=1)
    # Exclude collapsed cap/seam UV triangles and back-facing cap strips
    tri_n = np.cross(tri_v[:, 1] - tri_v[:, 0], tri_v[:, 2] - tri_v[:, 0])
    tri_n_len = np.maximum(1e-8, np.linalg.norm(tri_n, axis=1))
    tri_nz = tri_n[:, 2] / tri_n_len
    uv_dv = tri_uv[:, :, 1].max(axis=1) - tri_uv[:, :, 1].min(axis=1)
    uv_du = tri_uv[:, :, 0].max(axis=1) - tri_uv[:, :, 0].min(axis=1)
    front_mask = (
        (tri_uv[:, :, 0].min(axis=1) >= u0 - 0.01) & (tri_uv[:, :, 0].max(axis=1) <= u1 + 0.01)
        & (tri_uv[:, :, 1].min(axis=1) >= v0 - 0.01) & (tri_uv[:, :, 1].max(axis=1) <= v1 + 0.01)
        & (uv_dv > 1e-5) & (uv_du > 1e-5)
        & (tri_z > 0.0) & (np.abs(tri_nz) > 0.12)
    )
    f_tris = tris_base[front_mask]
    if len(f_tris) == 0:
        return []
    uv_a = render_uvs[f_tris[:, 0]]
    uv_b = render_uvs[f_tris[:, 1]]
    uv_c = render_uvs[f_tris[:, 2]]
    v0_uv = uv_b - uv_a
    v1_uv = uv_c - uv_a
    denom = v0_uv[:, 0] * v1_uv[:, 1] - v0_uv[:, 1] * v1_uv[:, 0]
    valid = np.abs(denom) > 1e-10
    if not np.any(valid):
        return []
    f_tris = f_tris[valid]
    uv_a, v0_uv, v1_uv, denom = uv_a[valid], v0_uv[valid], v1_uv[valid], denom[valid]

    va_3d = ren_v[f_tris[:, 0]]
    vb_3d = ren_v[f_tris[:, 1]]
    vc_3d = ren_v[f_tris[:, 2]]
    v_front_min = float(render_uvs[f_tris][:, :, 1].min())
    uv_b_arr = render_uvs[f_tris[:, 1]]
    uv_c_arr = render_uvs[f_tris[:, 2]]
    q_arr = np.asarray(pts_uv, dtype=np.float32)
    q_arr[:, 1] = np.maximum(q_arr[:, 1], v_front_min + 1e-5)
    v2 = q_arr[:, None, :] - uv_a[None, :, :]
    w1 = (v2[:, :, 0] * v1_uv[None, :, 1] - v2[:, :, 1] * v1_uv[None, :, 0]) / denom[None, :]
    w2 = (v0_uv[None, :, 0] * v2[:, :, 1] - v0_uv[None, :, 1] * v2[:, :, 0]) / denom[None, :]
    w0 = 1.0 - w1 - w2
    w_all = np.stack([w0, w1, w2], axis=-1)
    bw_pos = np.maximum(w_all, 0.0)
    bw_pos /= np.maximum(1e-6, bw_pos.sum(axis=-1, keepdims=True))
    # True UV Euclidean distance to clamped triangle point (zero triangle-area bias near thin top cap)
    proj_uv = (
        bw_pos[:, :, 0:1] * uv_a[None, :, :]
        + bw_pos[:, :, 1:2] * uv_b_arr[None, :, :]
        + bw_pos[:, :, 2:3] * uv_c_arr[None, :, :]
    )
    uv_dist2 = np.sum((proj_uv - q_arr[:, None, :]) ** 2, axis=-1)
    min_w = np.minimum(w0, np.minimum(w1, w2))
    best_exact = np.argmax(min_w, axis=1)
    best_near = np.argmin(uv_dist2, axis=1)
    idx_k = np.arange(len(q_arr))
    exact_hit = min_w[idx_k, best_exact] >= -1e-4
    best_idx = np.where(exact_hit, best_exact, best_near)
    bw = bw_pos[idx_k, best_idx]
    p3d = (
        bw[:, 0:1] * va_3d[best_idx]
        + bw[:, 1:2] * vb_3d[best_idx]
        + bw[:, 2:3] * vc_3d[best_idx]
    )
    sx = float(tx_scr) + p3d[:, 0] * float(px_per_unit)
    sy = float(ty_scr) - p3d[:, 1] * float(px_per_unit)
    return [(float(sx[k]), float(sy[k])) for k in range(len(q_arr))]


def draw_collar_neck_bridge(
    surface: Surface, camera: Any, neck_part: Any, config: Any,
    torso_pos: Tuple[float, float], torso_w: float, torso_h: float, sc: float,
    torso_rot: float = 0.0, body_yaw: float = 0.0, is_3d: bool = False, opacity: int = 255,
    mesh_proj_3d: Optional[Tuple[Any, ...]] = None, is_back: bool = False,
) -> None:
    """Renders `PuppetNeck` cleanly inside the collar U-scoop and restrokes the inner collar rim on top."""
    canvas = getattr(surface, "canvas", None)
    if canvas is None or neck_part is None or config is None:
        return
    yaw = max(-1.0, min(1.0, float(body_yaw)))
    eff_tw = torso_w if is_3d else torso_w * math.cos(yaw * 0.52)
    neck_cur_w, rib_thick, in_ry, edge_col = _resolve_rounded_collar_params(torso_w, eff_tw, torso_h, sc, config)
    eff_ry_loc = max(rib_thick * 0.90, float(torso_h * sc) * 0.022) if (is_back and is_3d) else in_ry
    in_pts_scr: List[Tuple[float, float]] = []
    if mesh_proj_3d is not None:
        ren_v, render_uvs, tris_base, uv_box, atlas_size, tx_s, ty_s, ppu = mesh_proj_3d
        u0, v0, u1, v1 = uv_box
        ox_a = 0.5 * (u0 + u1) * float(atlas_size)
        oy_a = 0.5 * (v0 + v1) * float(atlas_size)
        sc_a = ((u1 - u0) * float(atlas_size) * 0.84) / max(1e-4, float(torso_w), float(torso_h))
        nc_w_a, rib_a, ry_a, _ = _resolve_rounded_collar_params(torso_w, torso_w, torso_h, sc_a, config)
        if is_back:
            ry_a = max(rib_a * 0.90, float(torso_h * sc_a) * 0.022)
        _, _, _, _, in_pts_a, _ = _build_collar_scoop_specs(
            ox_a, oy_a - float(torso_h * sc_a) * 0.5, float(torso_w * sc_a), float(torso_h * sc_a),
            nc_w_a, rib_a, ry_a, config,
        )
        inv_as = 1.0 / float(atlas_size)
        in_pts_scr = _project_atlas_uvs_to_screen(
            [(px * inv_as, py * inv_as) for px, py in in_pts_a],
            ren_v, render_uvs, tris_base, uv_box, float(tx_s), float(ty_s), float(ppu),
        )

    if len(in_pts_scr) >= 2:
        dedup_scr: List[Tuple[float, float]] = [in_pts_scr[0]]
        for pt in in_pts_scr[1:]:
            if math.hypot(pt[0] - dedup_scr[-1][0], pt[1] - dedup_scr[-1][1]) > 0.25:
                dedup_scr.append(pt)
        if math.hypot(in_pts_scr[-1][0] - dedup_scr[-1][0], in_pts_scr[-1][1] - dedup_scr[-1][1]) > 1e-4:
            dedup_scr.append(in_pts_scr[-1])
        mid_cx = 0.5 * (dedup_scr[0][0] + dedup_scr[-1][0])
        top_y_l, top_y_r = dedup_scr[0][1], dedup_scr[-1][1]
        th_f = max(2.0, float(torso_h * sc))
        pad_top = th_f * 1.4
        pad_side = max(abs(dedup_scr[-1][0] - dedup_scr[0][0]) * 1.2, float(torso_w * sc) * 0.45)
        top_ref = min(top_y_l, top_y_r)
        clip_p = skia.Path()
        clip_p.moveTo(mid_cx - pad_side, top_ref - pad_top)
        clip_p.lineTo(mid_cx + pad_side, top_ref - pad_top)
        clip_p.lineTo(mid_cx + pad_side, top_y_r)
        rev_pts = list(reversed(dedup_scr))
        clip_p.lineTo(float(rev_pts[0][0]), float(rev_pts[0][1]))
        for i_s in range(1, len(rev_pts) - 1):
            clip_p.quadTo(
                float(rev_pts[i_s][0]), float(rev_pts[i_s][1]),
                float(0.5 * (rev_pts[i_s][0] + rev_pts[i_s + 1][0])),
                float(0.5 * (rev_pts[i_s][1] + rev_pts[i_s + 1][1])),
            )
        clip_p.lineTo(float(rev_pts[-1][0]), float(rev_pts[-1][1]))
        clip_p.lineTo(mid_cx - pad_side, top_y_l)
        clip_p.close()

        rim_p = skia.Path()
        rim_p.moveTo(float(dedup_scr[0][0]), float(dedup_scr[0][1]))
        for i_s in range(1, len(dedup_scr) - 1):
            rim_p.quadTo(
                float(dedup_scr[i_s][0]), float(dedup_scr[i_s][1]),
                float(0.5 * (dedup_scr[i_s][0] + dedup_scr[i_s + 1][0])),
                float(0.5 * (dedup_scr[i_s][1] + dedup_scr[i_s + 1][1])),
            )
        rim_p.lineTo(float(dedup_scr[-1][0]), float(dedup_scr[-1][1]))
        sw = float(max(0.8, min(1.35, rib_thick * 0.24)))
    else:
        clip_p, rim_p, sw = get_collar_neck_clip_and_rim(
            torso_pos, torso_w, torso_h, sc, neck_cur_w, rib_thick, eff_ry_loc, edge_col, config,
            body_yaw=yaw, is_3d=is_3d,
        )
        if abs(float(torso_rot)) > 1e-3:
            mat = skia.Matrix.RotateDeg(float(torso_rot), skia.Point(float(torso_pos[0]), float(torso_pos[1])))
            clip_p.transform(mat)
            rim_p.transform(mat)
    canvas.save()
    canvas.clipPath(clip_p, doAntiAlias=True)
    neck_part.draw(surface, camera)
    canvas.restore()

    alpha_f = max(0.0, min(1.0, float(opacity) / 255.0))
    rim_rgba = (*edge_col[:3], max(0, min(255, int(round(edge_col[3] * alpha_f)))))
    canvas.drawPath(
        rim_p,
        skia.Paint(
            Color=_parse_color(rim_rgba),
            Style=skia.Paint.kStroke_Style,
            StrokeWidth=sw,
            StrokeCap=skia.Paint.kRound_Cap,
            StrokeJoin=skia.Paint.kRound_Join,
            AntiAlias=True,
        ),
    )


def should_bridge_open_vneck(config: Any, is_back: bool, surface: Surface) -> bool:
    """Returns True when an open custom-torso suit V-neck needs a 3D neck-to-chest seam bridge."""
    if is_back or config is None or getattr(surface, "canvas", None) is None:
        return False
    eff_style = config.effective_shirt_style() if hasattr(config, "effective_shirt_style") else getattr(config, "shirt_style", None)
    is_open = config.is_open_blazer() if hasattr(config, "is_open_blazer") else bool(getattr(config, "open_suit_front", False))
    return (
        eff_style == ShirtStyle.SUIT
        and is_open
        and not bool(getattr(config, "tie", False))
        and not bool(getattr(config, "bowtie", False))
    )


def draw_open_vneck_bridge(
    surface: Surface,
    camera: Any,
    neck_part: Any,
    config: Any,
    torso_w: float,
    torso_h: float,
    mesh_proj_3d: Optional[Tuple[Any, ...]],
    opacity: int = 255,
) -> None:
    """Feathers `PuppetNeck` across the 3D top collar bevel between open suit lapels above the collarbones."""
    canvas = getattr(surface, "canvas", None)
    if canvas is None or neck_part is None or config is None or mesh_proj_3d is None or opacity <= 0:
        return
    ren_v, render_uvs, tris_base, uv_box, atlas_size, tx_s, ty_s, ppu = mesh_proj_3d
    u0, v0, u1, v1 = uv_box
    ox_a = 0.5 * (u0 + u1) * float(atlas_size)
    oy_a = 0.5 * (v0 + v1) * float(atlas_size)
    sc_a = ((u1 - u0) * float(atlas_size) * 0.84) / max(1e-4, float(torso_w), float(torso_h))
    tw_a, th_a = float(torso_w * sc_a), float(torso_h * sc_a)
    bp = config.get_body_params() if hasattr(config, "get_body_params") else {}
    sf_est = tw_a / (0.58 * max(1e-4, float(bp.get("torso_w", 1.0))))
    _, _, neck_cur_w_a, _, _ = get_neck_specs(sf_est, config)
    gorge_w_a = max(5.0, float(neck_cur_w_a) * 0.49)

    top_y_a = oy_a - th_a * 0.5
    v_fade_h = th_a * 0.012
    bot_y_a = top_y_a + v_fade_h
    w_top = max(gorge_w_a * 1.18, tw_a * 0.16)
    w_bot = gorge_w_a * max(0.2, 1.0 - v_fade_h / max(1e-4, th_a * 0.48)) * 0.93
    inv_as = 1.0 / float(atlas_size)
    pts_scr = _project_atlas_uvs_to_screen(
        [
            ((ox_a - w_top) * inv_as, top_y_a * inv_as),
            ((ox_a + w_top) * inv_as, top_y_a * inv_as),
            ((ox_a + w_bot) * inv_as, bot_y_a * inv_as),
            ((ox_a - w_bot) * inv_as, bot_y_a * inv_as),
        ],
        ren_v, render_uvs, tris_base, uv_box, float(tx_s), float(ty_s), float(ppu),
    )
    if len(pts_scr) != 4:
        return
    lt, rt, rb, lb = pts_scr
    v_idx = np.unique(tris_base)
    v_uv = render_uvs[v_idx]
    in_box = (
        (v_uv[:, 0] >= u0 - 0.01) & (v_uv[:, 0] <= u1 + 0.01)
        & (v_uv[:, 1] >= v0 - 0.01) & (v_uv[:, 1] <= v1 + 0.01)
    )
    cand = ren_v[v_idx[in_box]]
    sx_cand = float(tx_s) + cand[:, 0] * float(ppu)
    sy_cand = float(ty_s) - cand[:, 1] * float(ppu)
    in_gorge = (
        (sx_cand >= min(lt[0], rt[0]) - 2.0)
        & (sx_cand <= max(lt[0], rt[0]) + 2.0)
        & (cand[:, 2] >= -float(torso_w) * 0.15)
    )
    y_rim_top = float(np.min(sy_cand[in_gorge])) if np.any(in_gorge) else float(min(lt[1], rt[1]))
    y_front = 0.5 * (lt[1] + rt[1])
    dy_front = max(1.0, max(lb[1], rb[1]) - y_front)
    rim_lx = lt[0] - ((lb[0] - lt[0]) / dy_front) * max(0.0, lt[1] - y_rim_top)
    rim_rx = rt[0] - ((rb[0] - rt[0]) / dy_front) * max(0.0, rt[1] - y_rim_top)

    th_s = max(2.0, float(torso_h * ppu))
    up_pad = max(3.8, th_s * 0.008)
    y_up = y_rim_top - up_pad
    y_bot = max(y_rim_top + max(5.0, th_s * 0.010), max(lb[1], rb[1]))

    # Cover full shifted PuppetNeck thickness strictly at the top seam (PuppetNeck itself has alpha=0 outside neck)
    clip_p = skia.Path()
    clip_p.moveTo(float(rim_lx), float(y_up))
    clip_p.lineTo(float(rim_rx), float(y_up))
    clip_p.lineTo(float(rim_rx), float(y_rim_top + max(2.0, th_s * 0.005)))
    clip_p.lineTo(float(rb[0]), float(y_bot))
    clip_p.lineTo(float(lb[0]), float(y_bot))
    clip_p.lineTo(float(rim_lx), float(y_rim_top + max(2.0, th_s * 0.005)))
    clip_p.close()

    bounds = clip_p.getBounds()
    bounds.outset(4.0, 4.0)
    span_y = max(1.0, y_bot - y_up)
    t_rim0 = max(0.05, min(0.55, (y_rim_top - 1.5 - y_up) / span_y))
    t_rim1 = max(t_rim0 + 0.05, min(0.80, (y_rim_top + 2.5 - y_up) / span_y))
    alpha_top = max(0, min(255, int(round(opacity))))

    canvas.save()
    canvas.clipPath(clip_p, doAntiAlias=True)
    canvas.saveLayer(bounds, None)
    neck_part.draw(surface, camera)
    mask_grad = skia.GradientShader.MakeLinear(
        points=[skia.Point(float(0.5 * (lt[0] + rt[0])), float(y_up)), skia.Point(float(0.5 * (lb[0] + rb[0])), float(y_bot))],
        colors=[
            _parse_color((255, 255, 255, 0)),
            _parse_color((255, 255, 255, alpha_top)),
            _parse_color((255, 255, 255, alpha_top)),
            _parse_color((255, 255, 255, 0)),
        ],
        positions=[0.0, t_rim0, t_rim1, 1.0],
    )
    canvas.drawPaint(skia.Paint(Shader=mask_grad, BlendMode=skia.BlendMode.kDstIn, AntiAlias=True))
    canvas.restore()
    canvas.restore()


def _draw_rounded_neck_collar(
    surface: Surface, torso_pos: Tuple[float, float], torso_w: float, torso_h: float, sc: float,
    w_col: float, rib_thick: float, in_ry: float,
    colors: Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]], cfg: CharacterConfig,
    shadow_alpha: int = 44, is_3d_atlas: bool = False,
    torso_clip: Optional[skia.Path] = None,
) -> None:
    """Draws a uniform-thickness rounded collar band aligned to exact floating-point torso coordinates."""
    cx, cy = torso_pos
    rib_col, edge_col = colors
    tw_f, th_f = max(2.0, float(torso_w * sc)), max(2.0, float(torso_h * sc))
    t_mul = cfg.get_body_params().get("torso_w", 1.0) if hasattr(cfg, "get_body_params") else 1.0
    eff_clip = None if is_3d_atlas else (
        torso_clip if torso_clip is not None
        else get_torso_path(float(cx), float(cy), tw_f, th_f, float(5.5 * (tw_f / (0.58 * t_mul)) / 100.0), cfg)
    )
    real_top_y = float(cy) - th_f * 0.5
    in_rx, eff_ry, eff_rib, _, in_pts, out_pts = _build_collar_scoop_specs(
        float(cx), real_top_y, tw_f, th_f, w_col, rib_thick, in_ry, cfg,
    )

    neck_def = cfg.get_neck_color() if hasattr(cfg, "get_neck_color") else cfg.get_skin()
    skin_base = cfg.get_skin() if hasattr(cfg, "get_skin") else neck_def
    skin_rgb = tuple(int(round(neck_def[k] * 0.90 + skin_base[k] * 0.10)) for k in range(3))
    skin_a = (*skin_rgb, 255)
    canvas = getattr(surface, "canvas", None)
    if canvas is not None:
        top_ext = max(48.0, th_f * 0.16) if is_3d_atlas else 1.4
        _draw_collar_skia(canvas, eff_clip, (float(cx), real_top_y, in_rx, eff_ry, eff_rib), (in_pts, out_pts), (skin_a, rib_col, edge_col, shadow_alpha), top_ext=top_ext)
        return
    surface.draw_polygon(in_pts + [(float(cx) + in_rx, real_top_y), (float(cx) - in_rx, real_top_y)], skin_a)
    collar_poly = out_pts + list(reversed(in_pts))
    surface.draw_polygon([(p[0], p[1] + 2.0) for p in collar_poly], (15, 20, 30, shadow_alpha))
    surface.draw_polygon(collar_poly, rib_col)
    for ring in (out_pts, in_pts):
        for i in range(len(ring) - 1):
            surface.draw_line(ring[i], ring[i + 1], edge_col, width=1)


def resolve_dress_collar_metrics(
    tw: float,
    th: float,
    neck_cur_w: float,
    cfg: Any,
    *,
    in_suit: bool = False,
    has_tie: bool = False,
    has_bowtie: bool = False,
    is_3d: bool = False,
) -> Dict[str, float]:
    """Computes unified dress-shirt collar separation, wing point, and suit gorge geometry."""
    neck_in_w = float(max(2.0, round(neck_cur_w * 0.432)))
    neck_w = float(max(3.0, round(neck_cur_w * (0.448 if in_suit else 0.456))))
    gorge_w = float(max(5, int(round(neck_cur_w * 0.446)))) if in_suit else neck_w
    tip_w = float(max(3.0, round(neck_w * (0.86 if has_bowtie else (0.76 if in_suit else 0.88)))))
    slope_y = float(get_shoulder_slope_y(neck_w, float(tw), float(th), cfg))
    neck_y_off = max(float(th) * (0.0065 if is_3d else 0.002), slope_y)
    meet_y_off = (
        neck_y_off + float(th) * 0.005 if has_tie
        else float(th) * (0.016 if has_bowtie else 0.020)
    )
    meet_x_off = float(tw) * (0.001 if has_tie else (0.006 if has_bowtie else 0.003))
    col_h = float(max(4.0, round(th * (0.094 if has_bowtie else (0.096 if (in_suit and has_tie) else (0.102 if in_suit else (0.102 if has_tie else 0.108)))))))
    return {
        "neck_w": neck_w,
        "neck_in_w": neck_in_w,
        "gorge_w": gorge_w,
        "tip_w": tip_w,
        "col_h": col_h,
        "neck_y_off": neck_y_off,
        "meet_y_off": meet_y_off,
        "meet_x_off": meet_x_off,
    }


def should_bridge_dress_neck(config: Any, is_back: bool, surface: Surface) -> bool:
    """Returns True when `PuppetNeck` should fill the top U/V separation between dress-shirt collar wings."""
    if is_back or config is None or getattr(surface, "canvas", None) is None:
        return False
    style = config.effective_shirt_style() if hasattr(config, "effective_shirt_style") else getattr(config, "shirt_style", ShirtStyle.T_SHIRT)
    if style not in (ShirtStyle.SUIT, ShirtStyle.DRESS_SHIRT):
        return False
    open_suit_front = config.is_open_blazer() if hasattr(config, "is_open_blazer") else bool(getattr(config, "open_suit_front", False))
    has_neckwear = bool(getattr(config, "tie", False)) or bool(getattr(config, "bowtie", False))
    if style == ShirtStyle.SUIT and open_suit_front and not has_neckwear:
        return False
    return True


def draw_dress_neck_bridge(
    surface: Surface,
    camera: Any,
    neck_part: Any,
    config: Any,
    torso_pos: Tuple[float, float],
    torso_w: float,
    torso_h: float,
    sc: float,
    *,
    torso_rot: float = 0.0,
    body_yaw: float = 0.0,
    is_3d: bool = False,
    mesh_proj_3d: Optional[Tuple[Any, ...]] = None,
) -> None:
    """Renders `PuppetNeck` cleanly inside the top collar separation down to the tie knot (no extra lines)."""
    canvas = getattr(surface, "canvas", None)
    if canvas is None or neck_part is None or config is None:
        return
    style = getattr(config, "shirt_style", ShirtStyle.T_SHIRT)
    in_suit = (style == ShirtStyle.SUIT)
    has_tie = bool(getattr(config, "tie", False))
    has_bow = bool(getattr(config, "bowtie", False))

    bp = config.get_body_params() if hasattr(config, "get_body_params") else {}
    sf_est = (torso_w * sc) / (0.58 * max(1e-4, float(bp.get("torso_w", 1.0))))
    _, _, neck_cur_w_s, _, _ = get_neck_specs(sf_est, config)
    tw_s, th_s = float(torso_w * sc), float(torso_h * sc)
    m_s = resolve_dress_collar_metrics(
        tw_s, th_s, neck_cur_w_s, config,
        in_suit=in_suit, has_tie=has_tie, has_bowtie=has_bow, is_3d=is_3d,
    )

    pts_scr: List[Tuple[float, float]] = []
    if mesh_proj_3d is not None:
        ren_v, render_uvs, tris_base, uv_box, atlas_size, tx_s, ty_s, ppu = mesh_proj_3d
        u0, v0, u1, v1 = uv_box
        ox_a = 0.5 * (u0 + u1) * float(atlas_size)
        oy_a = 0.5 * (v0 + v1) * float(atlas_size)
        sc_a = ((u1 - u0) * float(atlas_size) * 0.84) / max(1e-4, float(torso_w), float(torso_h))
        tw_a, th_a = float(torso_w * sc_a), float(torso_h * sc_a)
        sf_a = tw_a / (0.58 * max(1e-4, float(bp.get("torso_w", 1.0))))
        _, _, neck_cur_w_a, _, _ = get_neck_specs(sf_a, config)
        m_a = resolve_dress_collar_metrics(
            tw_a, th_a, neck_cur_w_a, config,
            in_suit=in_suit, has_tie=has_tie, has_bowtie=has_bow, is_3d=True,
        )
        top_y_a = oy_a - th_a * 0.5
        y_top_a = top_y_a + m_a["neck_y_off"]
        y_meet_a = top_y_a + m_a["meet_y_off"]
        y_bot_a = y_meet_a
        inv_as = 1.0 / float(atlas_size)

        y_clamp_a = min(y_meet_a, y_bot_a)
        uv_samples: List[Tuple[float, float]] = []
        for idx in range(5):
            t = float(idx) / 4.0
            ux_a = (ox_a - m_a["neck_in_w"]) * (1.0 - t) + (ox_a - m_a["meet_x_off"]) * t
            uy_a = y_top_a * (1.0 - t) + y_clamp_a * t
            uv_samples.append((ux_a * inv_as, uy_a * inv_as))
        if has_tie:
            uv_samples.append((ox_a * inv_as, y_clamp_a * inv_as))
        for idx in range(5):
            t = float(idx) / 4.0
            ux_a = (ox_a + m_a["meet_x_off"]) * (1.0 - t) + (ox_a + m_a["neck_in_w"]) * t
            uy_a = y_clamp_a * (1.0 - t) + y_top_a * t
            uv_samples.append((ux_a * inv_as, uy_a * inv_as))

        pts_scr = _project_atlas_uvs_to_screen(
            uv_samples, ren_v, render_uvs, tris_base, uv_box, float(tx_s), float(ty_s), float(ppu),
        )

    if len(pts_scr) < 4:
        yaw = max(-1.0, min(1.0, float(body_yaw)))
        eff_tw_s = tw_s * math.cos(yaw * 0.52)
        placket_shift = yaw * eff_tw_s * 0.10
        tx_c, ty_c = float(torso_pos[0]), float(torso_pos[1])
        top_y_loc = -th_s * 0.5
        rad = math.radians(float(torso_rot))
        cr, sr = math.cos(rad), math.sin(rad)

        def _xf(lx: float, ly: float) -> Tuple[float, float]:
            return (tx_c + lx * cr - ly * sr, ty_c + lx * sr + ly * cr)

        y_top_l = top_y_loc + m_s["neck_y_off"]
        y_meet_l = top_y_loc + m_s["meet_y_off"]
        y_bot_l = y_meet_l
        pts_scr = [
            _xf(placket_shift - m_s["neck_in_w"], y_top_l),
            _xf(placket_shift - m_s["meet_x_off"], min(y_meet_l, y_bot_l)),
        ]
        if has_tie:
            pts_scr.append(_xf(placket_shift, min(y_meet_l, y_bot_l)))
        pts_scr.extend([
            _xf(placket_shift + m_s["meet_x_off"], min(y_meet_l, y_bot_l)),
            _xf(placket_shift + m_s["neck_in_w"], y_top_l),
        ])

    p_lt, p_rt = pts_scr[0], pts_scr[-1]
    dx = p_rt[0] - p_lt[0]
    dy = p_rt[1] - p_lt[1]
    span = math.hypot(dx, dy)
    if span <= 2.0:
        return
    ux, uy = dy / span, -dx / span
    up_pad = max(8.0, th_s * 0.30)

    clip_p = skia.Path()
    clip_p.moveTo(float(p_lt[0] + ux * up_pad), float(p_lt[1] + uy * up_pad))
    clip_p.lineTo(float(p_rt[0] + ux * up_pad), float(p_rt[1] + uy * up_pad))
    for pt in reversed(pts_scr):
        clip_p.lineTo(float(pt[0]), float(pt[1]))
    clip_p.close()

    canvas.save()
    canvas.clipPath(clip_p, doAntiAlias=True)
    neck_part.draw(surface, camera)
    canvas.restore()


def draw_bowtie_overlay_3d(
    surface: Surface,
    config: Any,
    torso_w: float,
    torso_h: float,
    mesh_proj_3d: Tuple[Any, ...],
    opacity: int = 255,
) -> None:
    """Projects and renders the 3D bowtie unclipped on top of the front collar so top wing tips never clip."""
    canvas = getattr(surface, "canvas", None)
    if canvas is None or config is None or not getattr(config, "bowtie", False):
        return
    ren_v, render_uvs, tris_base, uv_box, atlas_size, tx_s, ty_s, ppu = mesh_proj_3d
    u0, v0, u1, v1 = uv_box
    ox_a = 0.5 * (u0 + u1) * float(atlas_size)
    oy_a = 0.5 * (v0 + v1) * float(atlas_size)
    sc_a = ((u1 - u0) * float(atlas_size) * 0.84) / max(1e-4, float(torso_w), float(torso_h))
    tw_a, th_a = float(torso_w * sc_a), float(torso_h * sc_a)
    ky_a = (oy_a - th_a * 0.5) + th_a * BOWTIE_KY_RATIO
    dx_a = tw_a * 0.09
    dy_a = th_a * 0.055
    inv_as = 1.0 / float(atlas_size)

    pts_scr = _project_atlas_uvs_to_screen(
        [
            (ox_a * inv_as, ky_a * inv_as),
            ((ox_a - dx_a) * inv_as, ky_a * inv_as),
            ((ox_a + dx_a) * inv_as, ky_a * inv_as),
            (ox_a * inv_as, (ky_a + dy_a) * inv_as),
        ],
        ren_v, render_uvs, tris_base, uv_box, float(tx_s), float(ty_s), float(ppu),
    )
    if len(pts_scr) < 4:
        return
    p_c, p_l, p_r, p_dn = pts_scr[0], pts_scr[1], pts_scr[2], pts_scr[3]
    tw_s, th_s = float(torso_w * ppu), float(torso_h * ppu)
    if tw_s <= 2.0 or th_s <= 2.0:
        return

    hx = p_r[0] - p_l[0]
    hy = p_r[1] - p_l[1]
    sx = max(0.05, math.hypot(hx, hy) / max(1e-4, 2.0 * (tw_s * 0.09)))
    sy = max(0.05, math.hypot(p_dn[0] - p_c[0], p_dn[1] - p_c[1]) / max(1e-4, th_s * 0.055))
    rot_deg = math.degrees(math.atan2(hy, hx)) if math.hypot(hx, hy) > 1e-4 else 0.0

    canvas.save()
    canvas.translate(float(p_c[0]), float(p_c[1]))
    if abs(rot_deg) > 1e-3:
        canvas.rotate(float(rot_deg))
    canvas.scale(float(sx), float(sy))
    _draw_bowtie(surface, 0.0, th_s * (0.5 - BOWTIE_KY_RATIO), torso_w, torso_h, ppu, config, opacity=opacity)
    canvas.restore()


def draw_back_rounded_collar(
    canvas: skia.Canvas, ox: float, oy: float, tw_px: float, th_px: float,
    cfg: CharacterConfig, colors: Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]],
    skin_col: Tuple[int, ...],
) -> None:
    """Draws the matching back-of-neck collar strip onto the 3D back torso quad for unbroken 360-deg wrap."""
    rib_col, edge_col = colors
    neck_cur_w, rib_thick, _, _ = _resolve_rounded_collar_params(tw_px, tw_px, th_px, 1.0, cfg)
    real_top_y = float(oy) - th_px * 0.5
    back_ry = max(rib_thick * 0.90, th_px * 0.022)
    in_rx, eff_ry, eff_rib, _, in_pts, out_pts = _build_collar_scoop_specs(
        float(ox), real_top_y, tw_px, th_px, neck_cur_w, rib_thick, back_ry, cfg,
    )
    neck_def = cfg.get_neck_color() if hasattr(cfg, "get_neck_color") else skin_col
    skin_base = cfg.get_skin() if hasattr(cfg, "get_skin") else skin_col
    skin_rgb = tuple(int(round(skin_base[k] * 0.92 + neck_def[k] * 0.08)) for k in range(3))
    skin_a = (*skin_rgb, 255)
    top_ext = max(48.0, th_px * 0.16)
    _draw_collar_skia(canvas, None, (float(ox), real_top_y, in_rx, eff_ry, eff_rib), (in_pts, out_pts), (skin_a, rib_col, edge_col, 38), top_ext=top_ext)


__all__ = [
    "_draw_bowtie",
    "_draw_hoodie_grommet_and_aglet",
    "_draw_rounded_neck_collar",
    "_draw_shirt_button",
    "_make_ribbon_polygon",
    "draw_back_rounded_collar",
    "draw_bowtie_overlay_3d",
    "draw_collar_neck_bridge",
    "draw_dress_neck_bridge",
    "draw_open_vneck_bridge",
    "get_collar_neck_clip_and_rim",
    "resolve_dress_collar_metrics",
    "should_bridge_collar_neck",
    "should_bridge_dress_neck",
    "should_bridge_open_vneck",
]
