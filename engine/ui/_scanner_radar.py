"""
engine/ui/_scanner_radar.py
Plan Position Indicator (PPI) rotating radar scope renderer and telemetry helpers.
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import skia

from engine.core.font import get_font
from engine.core.rect import canvas_ui_scale
from engine.ui.cards import resolve_skia_canvas
from engine.utils.opts import extract_opts
from engine.ui._scanner_palettes import resolve_scanner_palette


_CARDINAL_LABELS: Dict[int, str] = {0: "E", 90: "S", 180: "W", 270: "N"}


def _draw_radar_background(
    canvas: skia.Canvas, cx: float, cy: float, radius: float, bg_rgb: Tuple[int, int, int], eff_a: float,
) -> None:
    """Draws the radial CRT vignette void and horizontal scanlines inside the clipped scope."""
    bg_r, bg_g, bg_b = bg_rgb
    shader_scope_bg = skia.GradientShader.MakeRadial(
        center=skia.Point(cx, cy), radius=radius,
        colors=[
            skia.ColorSetARGB(int(235 * eff_a), bg_r, bg_g, bg_b),
            skia.ColorSetARGB(int(255 * eff_a), max(0, int(bg_r / 3.0)), max(0, int(bg_g / 3.0)), max(0, int(bg_b / 3.0))),
            skia.ColorSetARGB(int(255 * eff_a), 2, 4, 8),
        ],
        positions=[0.0, 0.75, 1.0],
    )
    canvas.drawCircle(cx, cy, radius, skia.Paint(Shader=shader_scope_bg, AntiAlias=True))

    p_scanline = skia.Paint(Color=skia.ColorSetARGB(int(14 * eff_a), 0, 0, 0), StrokeWidth=1.0, Style=skia.Paint.kStroke_Style, AntiAlias=False)
    for ly in range(int(cy - radius), int(cy + radius), 4):
        canvas.drawLine(cx - radius, float(ly), cx + radius, float(ly), p_scanline)


def _draw_radar_rings(
    canvas: skia.Canvas, cx: float, cy: float, radius: float, gl_rgb: Tuple[int, int, int],
    n_rings: int, ui_sc: float, eff_a: float,
) -> None:
    """Draws concentric kilometer distance rings and range labels."""
    gl_r, gl_g, gl_b = gl_rgb
    p_ring = skia.Paint(
        Color=skia.ColorSetARGB(int(55 * eff_a), gl_r, gl_g, gl_b),
        StrokeWidth=max(1.0, 1.2 * ui_sc), Style=skia.Paint.kStroke_Style, AntiAlias=True,
    )
    f_ring = get_font("Inter", max(6, int(round(8 * ui_sc))), bold=True)
    for k in range(1, n_rings + 1):
        rk = radius * (k / float(n_rings))
        canvas.drawCircle(cx, cy, rk, p_ring)
        f_ring.draw_to_canvas(
            canvas, f"{k * 25}KM", pos=(cx + rk - 24.0 * ui_sc, cy - 4.0 * ui_sc),
            color=(gl_r, gl_g, gl_b), alpha=0.65 * eff_a,
        )


def _draw_radar_grid(
    canvas: skia.Canvas, cx: float, cy: float, radius: float, gl_rgb: Tuple[int, int, int],
    n_rings: int, eff_a: float,
) -> None:
    """Draws quadrant crosshairs, 45-degree diagonals, and millimeter crosshair ticks."""
    gl_r, gl_g, gl_b = gl_rgb
    p_cross = skia.Paint(Color=skia.ColorSetARGB(int(65 * eff_a), gl_r, gl_g, gl_b), StrokeWidth=1.2, Style=skia.Paint.kStroke_Style, AntiAlias=True)
    canvas.drawLine(cx - radius, cy, cx + radius, cy, p_cross)
    canvas.drawLine(cx, cy - radius, cx, cy + radius, p_cross)

    p_diag = skia.Paint(Color=skia.ColorSetARGB(int(28 * eff_a), gl_r, gl_g, gl_b), StrokeWidth=1.0, Style=skia.Paint.kStroke_Style, AntiAlias=True)
    diag_len = radius * 0.7071
    canvas.drawLine(cx - diag_len, cy - diag_len, cx + diag_len, cy + diag_len, p_diag)
    canvas.drawLine(cx - diag_len, cy + diag_len, cx + diag_len, cy - diag_len, p_diag)

    p_tick = skia.Paint(Color=skia.ColorSetARGB(int(80 * eff_a), gl_r, gl_g, gl_b), StrokeWidth=1.0, Style=skia.Paint.kStroke_Style, AntiAlias=True)
    tick_step = radius / (n_rings * 4.0)
    for i in range(1, int(n_rings * 4)):
        d = i * tick_step
        canvas.drawLine(cx - 3.0, cy - d, cx + 3.0, cy - d, p_tick)
        canvas.drawLine(cx - 3.0, cy + d, cx + 3.0, cy + d, p_tick)
        canvas.drawLine(cx - d, cy - 3.0, cx - d, cy + 3.0, p_tick)
        canvas.drawLine(cx + d, cy - 3.0, cx + d, cy + 3.0, p_tick)


def _draw_radar_sweep_arm(
    canvas: skia.Canvas, cx: float, cy: float, radius: float, cur_ang: float,
    sweep_arc: float, pal: Dict[str, Tuple[int, int, int]], eff_a: float,
) -> None:
    """Draws the trailing CRT phosphor persistence wedge and luminous rotating sweep beam."""
    cr_r, cr_g, cr_b = pal["core"]
    gl_r, gl_g, gl_b = pal["glow"]
    tr_r, tr_g, tr_b = pal["trail"]
    ac_r, ac_g, ac_b = pal["accent"]

    canvas.save()
    canvas.translate(cx, cy)
    canvas.rotate(cur_ang - sweep_arc)
    shader_sweep = skia.GradientShader.MakeSweep(
        cx=0.0, cy=0.0,
        colors=[
            skia.ColorSetARGB(0, tr_r, tr_g, tr_b), skia.ColorSetARGB(int(25 * eff_a), tr_r, tr_g, tr_b),
            skia.ColorSetARGB(int(90 * eff_a), gl_r, gl_g, gl_b), skia.ColorSetARGB(int(175 * eff_a), cr_r, cr_g, cr_b),
        ],
        positions=[0.0, 0.35, 0.75, 1.0], startAngle=0.0, endAngle=sweep_arc,
    )
    p_sweep = skia.Paint(Shader=shader_sweep, AntiAlias=True)
    p_sweep.setBlendMode(skia.BlendMode.kScreen)
    if sweep_arc >= 359.9:
        canvas.drawCircle(0.0, 0.0, radius, p_sweep)
    elif sweep_arc > 1e-3:
        wedge = skia.Path()
        wedge.moveTo(0.0, 0.0)
        wedge.arcTo(skia.Rect.MakeLTRB(-radius, -radius, radius, radius), 0.0, sweep_arc, False)
        wedge.close()
        canvas.drawPath(wedge, p_sweep)
    canvas.restore()

    rad = math.radians(cur_ang)
    beam_x, beam_y = cx + radius * math.cos(rad), cy + radius * math.sin(rad)
    p_beam_glow = skia.Paint(Color=skia.ColorSetARGB(int(85 * eff_a), gl_r, gl_g, gl_b), StrokeWidth=6.0, Style=skia.Paint.kStroke_Style, AntiAlias=True)
    p_beam_glow.setImageFilter(skia.ImageFilters.Blur(4.0, 4.0))
    canvas.drawLine(cx, cy, beam_x, beam_y, p_beam_glow)
    canvas.drawLine(cx, cy, beam_x, beam_y, skia.Paint(Color=skia.ColorSetARGB(int(255 * eff_a), ac_r, ac_g, ac_b), StrokeWidth=1.8, Style=skia.Paint.kStroke_Style, AntiAlias=True))
    canvas.drawCircle(beam_x, beam_y, 3.5, skia.Paint(Color=skia.ColorSetARGB(int(255 * eff_a), ac_r, ac_g, ac_b), AntiAlias=True))


def _resolve_radar_target_pos(tgt: Dict[str, Any], cx: float, cy: float) -> Optional[Tuple[float, float]]:
    """Parses target Cartesian `(pos)` or Polar `(range, bearing)` into canvas `(x, y)`."""
    if "pos" in tgt:
        return float(tgt["pos"][0]), float(tgt["pos"][1])
    if "range" in tgt and "bearing" in tgt:
        tgt_r, tgt_b = float(tgt["range"]), math.radians(float(tgt["bearing"]))
        return cx + tgt_r * math.cos(tgt_b), cy + tgt_r * math.sin(tgt_b)
    return None


def _draw_radar_target_vectors(
    canvas: skia.Canvas, tx: float, ty: float, tgt: Dict[str, Any], tgt_ang_deg: float,
    tgt_alpha: int, intensity: float, pal: Dict[str, Tuple[int, int, int]], ui_sc: float, eff_a: float,
) -> None:
    """Draws target velocity heading vector, breadcrumb trail, and tactical dogleg label."""
    gl_r, gl_g, gl_b = pal["glow"]
    ac_r, ac_g, ac_b = pal["accent"]
    vec_len = min(40.0, max(8.0, float(tgt.get("speed", 30.0)) * 0.4))
    hrad = math.radians(float(tgt.get("heading", tgt_ang_deg + 90.0)))

    p_lead = skia.Paint(Color=skia.ColorSetARGB(int(tgt_alpha * 0.75), gl_r, gl_g, gl_b), StrokeWidth=1.2, Style=skia.Paint.kStroke_Style, AntiAlias=True)
    canvas.drawLine(tx, ty, tx + vec_len * math.cos(hrad), ty + vec_len * math.sin(hrad), p_lead)

    p_crumb = skia.Paint(AntiAlias=True)
    for c_i in range(1, 4):
        cb_a = int(tgt_alpha * (1.0 - c_i * 0.28))
        if cb_a > 10:
            p_crumb.setColor(skia.ColorSetARGB(cb_a, gl_r, gl_g, gl_b))
            canvas.drawCircle(tx - (c_i * 6.0) * math.cos(hrad), ty - (c_i * 6.0) * math.sin(hrad), 1.5, p_crumb)

    t_lbl = tgt.get("label", None)
    if t_lbl and intensity > 0.35:
        tag_x, tag_y = tx + 10.0 * ui_sc, ty - 8.0 * ui_sc
        p_dogleg = skia.Paint(Color=skia.ColorSetARGB(int(tgt_alpha * 0.7), gl_r, gl_g, gl_b), StrokeWidth=max(1.0, ui_sc), Style=skia.Paint.kStroke_Style, AntiAlias=True)
        canvas.drawLine(tx, ty, tag_x - 3.0 * ui_sc, tag_y + 4.0 * ui_sc, p_dogleg)
        get_font("Inter", max(6, int(round(8 * ui_sc))), bold=True).draw_to_canvas(
            canvas, str(t_lbl).upper(), pos=(tag_x, tag_y), color=(ac_r, ac_g, ac_b), alpha=intensity * eff_a,
        )


def _draw_radar_targets(
    canvas: skia.Canvas, targets: Optional[List[Dict[str, Any]]], cx: float, cy: float,
    cur_ang: float, sweep_arc: float, pal: Dict[str, Tuple[int, int, int]], ui_sc: float, eff_a: float,
) -> None:
    """Renders radar contact blips with CRT phosphor decay, ping ripples, and vectors."""
    if not targets:
        return
    cr_r, cr_g, cr_b = pal["core"]
    ac_r, ac_g, ac_b = pal["accent"]

    for tgt in targets:
        coords = _resolve_radar_target_pos(tgt, cx, cy)
        if coords is None:
            continue
        tx, ty = coords
        tgt_ang_deg = math.degrees(math.atan2(ty - cy, tx - cx)) % 360.0
        ang_diff = (cur_ang - tgt_ang_deg) % 360.0

        ping_active = ang_diff < 8.0
        intensity = 1.0 if ping_active else (math.exp(-ang_diff / 20.0) if ang_diff < sweep_arc else 0.16)
        tgt_alpha = int(255 * intensity * eff_a)
        if tgt_alpha < 10:
            continue

        canvas.drawCircle(tx, ty, 3.5, skia.Paint(Color=skia.ColorSetARGB(tgt_alpha, cr_r, cr_g, cr_b), AntiAlias=True))
        if intensity > 0.6:
            canvas.drawCircle(tx, ty, 1.8, skia.Paint(Color=skia.ColorSetARGB(int(255 * intensity * eff_a), ac_r, ac_g, ac_b), AntiAlias=True))
        if ping_active:
            p_ripple = skia.Paint(Color=skia.ColorSetARGB(int(190 * (1.0 - ang_diff / 8.0) * eff_a), ac_r, ac_g, ac_b), StrokeWidth=1.5, Style=skia.Paint.kStroke_Style, AntiAlias=True)
            canvas.drawCircle(tx, ty, 6.0 + ang_diff * 3.0, p_ripple)

        _draw_radar_target_vectors(canvas, tx, ty, tgt, tgt_ang_deg, tgt_alpha, intensity, pal, ui_sc, eff_a)


def _draw_radar_azimuth(
    canvas: skia.Canvas, cx: float, cy: float, radius: float, pal: Dict[str, Tuple[int, int, int]],
    ui_sc: float, eff_a: float,
) -> None:
    """Draws the 360-degree compass bearing ticks and cardinal labels."""
    cr_r, cr_g, cr_b = pal["core"]
    gl_r, gl_g, gl_b = pal["glow"]
    ac_r, ac_g, ac_b = pal["accent"]
    p_az_minor = skia.Paint(Color=skia.ColorSetARGB(int(70 * eff_a), gl_r, gl_g, gl_b), StrokeWidth=max(1.0, ui_sc), Style=skia.Paint.kStroke_Style, AntiAlias=True)
    p_az_major = skia.Paint(Color=skia.ColorSetARGB(int(140 * eff_a), cr_r, cr_g, cr_b), StrokeWidth=max(1.0, 1.5 * ui_sc), Style=skia.Paint.kStroke_Style, AntiAlias=True)
    f_az = get_font("Inter", max(5, int(round(7 * ui_sc))), bold=True)
    f_card = get_font("Inter", max(7, int(round(10 * ui_sc))), bold=True)

    for deg in range(0, 360, 5):
        d_rad = math.radians(deg)
        cos_d, sin_d = math.cos(d_rad), math.sin(d_rad)
        is_major30 = (deg % 30 == 0)
        tick_len = 10.0 if is_major30 else (6.0 if deg % 10 == 0 else 3.5)
        canvas.drawLine(
            cx + (radius - tick_len * ui_sc) * cos_d, cy + (radius - tick_len * ui_sc) * sin_d,
            cx + radius * cos_d, cy + radius * sin_d, p_az_major if (deg % 10 == 0) else p_az_minor,
        )
        if is_major30:
            is_card = deg in _CARDINAL_LABELS
            (f_card if is_card else f_az).draw_to_canvas(
                canvas, _CARDINAL_LABELS.get(deg, f"{deg:03d}"),
                pos=(cx + (radius - 22.0 * ui_sc) * cos_d - 6.0 * ui_sc, cy + (radius - 22.0 * ui_sc) * sin_d - 4.0 * ui_sc),
                color=(ac_r, ac_g, ac_b) if is_card else (gl_r, gl_g, gl_b), alpha=0.9 * eff_a,
            )


def _draw_radar_bezel(canvas: skia.Canvas, cx: float, cy: float, radius: float, eff_a: float) -> None:
    """Draws the tactical machined metallic bezel ring around the radar perimeter."""
    bezel_w = 12.0
    shader_bezel = skia.GradientShader.MakeSweep(
        cx=cx, cy=cy,
        colors=[
            skia.ColorSetARGB(int(240 * eff_a), 30, 41, 59), skia.ColorSetARGB(int(240 * eff_a), 15, 23, 42),
            skia.ColorSetARGB(int(240 * eff_a), 51, 65, 85), skia.ColorSetARGB(int(240 * eff_a), 15, 23, 42),
            skia.ColorSetARGB(int(240 * eff_a), 30, 41, 59),
        ],
        positions=[0.0, 0.25, 0.5, 0.75, 1.0],
    )
    canvas.drawCircle(cx, cy, radius + bezel_w * 0.5, skia.Paint(Shader=shader_bezel, StrokeWidth=bezel_w, Style=skia.Paint.kStroke_Style, AntiAlias=True))
    canvas.drawCircle(cx, cy, radius + bezel_w, skia.Paint(Color=skia.ColorSetARGB(int(160 * eff_a), 148, 163, 184), StrokeWidth=1.2, Style=skia.Paint.kStroke_Style, AntiAlias=True))
    canvas.drawCircle(cx, cy, radius, skia.Paint(Color=skia.ColorSetARGB(int(180 * eff_a), 10, 15, 26), StrokeWidth=1.5, Style=skia.Paint.kStroke_Style, AntiAlias=True))


def _draw_radar_badge(canvas: skia.Canvas, rect: skia.Rect, rad: float, p_bg: skia.Paint, p_bdr: skia.Paint, bw: float) -> None:
    """Draws a radar HUD badge plate with inset border."""
    canvas.drawRoundRect(rect, rad, rad, p_bg)
    inner_rad = max(0.0, rad - bw * 0.5)
    canvas.drawRoundRect(rect.makeInset(bw * 0.5, bw * 0.5), inner_rad, inner_rad, p_bdr)


def _draw_radar_hud(
    canvas: skia.Canvas, cx: float, cy: float, radius: float, cur_ang: float,
    targets: Optional[List[Dict[str, Any]]], pal: Dict[str, Tuple[int, int, int]],
    ui_sc: float, time_sec: float, eff_a: float,
) -> None:
    """Draws the three perimeter HUD telemetry plates around the radar scope."""
    cr_r, cr_g, cr_b = pal["core"]
    gl_r, gl_g, gl_b = pal["glow"]
    ac_r, ac_g, ac_b = pal["accent"]
    f_hud = get_font("Inter", max(6, int(round(9 * ui_sc))), bold=True)

    p_tag_bg = skia.Paint(Color=skia.ColorSetARGB(int(210 * eff_a), 10, 15, 26), AntiAlias=True)
    tag_bw = max(1.0, 1.5 * ui_sc)
    p_tag_bdr = skia.Paint(Color=skia.ColorSetARGB(int(90 * eff_a), cr_r, cr_g, cr_b), StrokeWidth=tag_bw, Style=skia.Paint.kStroke_Style, AntiAlias=True)

    tl_h, tl_top, tl_rad = 22.0 * ui_sc, cy - radius - 28.0 * ui_sc, 3.0 * ui_sc
    _draw_radar_badge(canvas, skia.Rect(cx - radius, tl_top, cx - radius + 130.0 * ui_sc, tl_top + tl_h), tl_rad, p_tag_bg, p_tag_bdr, tag_bw)
    dot_a = int((180 + math.sin(time_sec * 8.0) * 75) * eff_a)
    canvas.drawCircle(cx - radius + 9.0 * ui_sc, tl_top + tl_h * 0.5, 3.0 * ui_sc, skia.Paint(Color=skia.ColorSetARGB(dot_a, ac_r, ac_g, ac_b), AntiAlias=True))
    f_hud.draw_to_canvas(canvas, "PPI RADAR // ACT", pos=(cx - radius + 18.0 * ui_sc, tl_top + 5.0 * ui_sc), color=(ac_r, ac_g, ac_b), alpha=eff_a)

    tr_w = 120.0 * ui_sc
    _draw_radar_badge(canvas, skia.Rect(cx + radius - tr_w, tl_top, cx + radius, tl_top + tl_h), tl_rad, p_tag_bg, p_tag_bdr, tag_bw)
    f_hud.draw_to_canvas(canvas, f"BRG: {cur_ang:05.1f}°", pos=(cx + radius - tr_w + 10.0 * ui_sc, tl_top + 5.0 * ui_sc), color=(ac_r, ac_g, ac_b), alpha=eff_a)

    n_tgt, bl_top = len(targets) if targets else 0, cy + radius + 8.0 * ui_sc
    _draw_radar_badge(canvas, skia.Rect(cx - radius, bl_top, cx - radius + 135.0 * ui_sc, bl_top + tl_h), tl_rad, p_tag_bg, p_tag_bdr, tag_bw)
    f_hud.draw_to_canvas(canvas, f"TRACKS: {n_tgt:02d} ACTIVE", pos=(cx - radius + 10.0 * ui_sc, bl_top + 5.0 * ui_sc), color=(gl_r, gl_g, gl_b), alpha=eff_a)


_RADAR_DEFAULTS = {
    "sweep_arc_deg": 65.0,
    "range_rings": 4,
    "azimuth_ticks": True,
    "bezel": True,
    "targets": None,
    "grid_lines": True,
    "hud_telemetry": True,
    "alpha": 1.0,
    "time_sec": 0.0,
}


def draw_radar_sweeper(
    canvas: skia.Canvas, center: Tuple[float, float], radius: float = 240.0,
    angle_deg: float = 0.0, palette: str = "emerald", **opts,
) -> None:
    """Renders an authentic Plan Position Indicator (PPI) rotating radar scope."""
    cfg = extract_opts(opts, _RADAR_DEFAULTS, "draw_radar_sweeper")
    eff_a = max(0.0, min(1.0, float(cfg["alpha"])))
    if eff_a < 0.005:
        return

    canvas = resolve_skia_canvas(canvas)
    cx, cy, scope_r = float(center[0]), float(center[1]), max(10.0, float(radius))
    ui_sc, cur_ang = canvas_ui_scale(canvas), float(angle_deg) % 360.0
    sweep_arc = max(10.0, min(180.0, float(cfg["sweep_arc_deg"])))
    pal = resolve_scanner_palette(palette)
    n_rings = max(1, int(cfg["range_rings"]))

    canvas.save()
    scope_clip = skia.Path()
    scope_clip.addCircle(cx, cy, scope_r)
    canvas.clipPath(scope_clip, skia.ClipOp.kIntersect, True)
    _draw_radar_background(canvas, cx, cy, scope_r, pal["bg"], eff_a)
    _draw_radar_rings(canvas, cx, cy, scope_r, pal["glow"], n_rings, ui_sc, eff_a)
    if cfg["grid_lines"]:
        _draw_radar_grid(canvas, cx, cy, scope_r, pal["glow"], n_rings, eff_a)
    _draw_radar_sweep_arm(canvas, cx, cy, scope_r, cur_ang, sweep_arc, pal, eff_a)
    _draw_radar_targets(canvas, cfg["targets"], cx, cy, cur_ang, sweep_arc, pal, ui_sc, eff_a)
    canvas.restore()

    if cfg["azimuth_ticks"]:
        _draw_radar_azimuth(canvas, cx, cy, scope_r, pal, ui_sc, eff_a)
    if cfg["bezel"]:
        _draw_radar_bezel(canvas, cx, cy, scope_r, eff_a)
    if cfg["hud_telemetry"]:
        _draw_radar_hud(canvas, cx, cy, scope_r, cur_ang, cfg["targets"], pal, ui_sc, float(cfg["time_sec"]), eff_a)


__all__ = ["draw_radar_sweeper"]
