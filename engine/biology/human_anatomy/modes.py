"""
Google Skia Medical Imaging Modes & Biometrics HUD Engine.

Provides clinical radiography (X-Ray) viewer frames, radiologist measurement calipers,
and multi-parameter ICU patient vital signs biometrics monitor HUDs.
"""

import math
from typing import Any, Optional, Tuple
import skia

from engine.core.font import get_font
from engine.core.rect import canvas_ui_scale

__all__ = ["draw_biometrics_hud", "draw_xray_viewer"]


def _skia_font(size_px: float, bold: bool = False) -> Any:
    """Resolves the underlying ``skia.Font`` wrapper for a pixel size."""
    f = get_font("Inter", max(6, int(round(size_px))), bold=bold)
    return getattr(f, "skia_font", f)


def _draw_vital_tile(
    canvas: skia.Canvas,
    rx: float,
    rw: float,
    tile_y: float,
    tile_h: float,
    ui_sc: float,
    eff_a: float,
    time_sec: float,
    bpm: float,
    tile: Tuple[str, str, str, Tuple[int, int, int], str],
) -> None:
    """Draws one vital-sign telemetry card (label, large metric, normal range, pulse indicator)."""
    label, val_str, unit_str, color_rgb, normal_str = tile
    p_hdr = skia.Paint(Color=skia.ColorSetARGB(int(255 * eff_a), 160, 185, 215), AntiAlias=True)
    p_sub = skia.Paint(Color=skia.ColorSetARGB(int(220 * eff_a), 100, 125, 155), AntiAlias=True)
    f_val, f_lbl, f_sub = _skia_font(max(14, 32 * ui_sc), True), _skia_font(10 * ui_sc, True), _skia_font(10 * ui_sc)

    t_rect = skia.Rect.MakeXYWH(rx + 16.0 * ui_sc, tile_y, rw - 32.0 * ui_sc, tile_h)
    canvas.drawRoundRect(t_rect, 6.0 * ui_sc, 6.0 * ui_sc, skia.Paint(Color=skia.ColorSetARGB(int(220 * eff_a), 15, 24, 38), AntiAlias=True))
    p_acc = skia.Paint(Color=skia.ColorSetARGB(int(255 * eff_a), *color_rgb), AntiAlias=True)
    canvas.drawRoundRect(skia.Rect.MakeXYWH(rx + 16.0 * ui_sc, tile_y, 6.0 * ui_sc, tile_h), 3.0 * ui_sc, 3.0 * ui_sc, p_acc)

    canvas.drawString(label, rx + 32.0 * ui_sc, tile_y + 22.0 * ui_sc, f_lbl, p_hdr)
    canvas.drawString(f"NORM: {normal_str}", rx + rw - 110.0 * ui_sc, tile_y + 22.0 * ui_sc, f_sub, p_sub)
    canvas.drawString(val_str, rx + 32.0 * ui_sc, tile_y + 68.0 * ui_sc, f_val, p_acc)
    vw = f_val.measureText(val_str)
    canvas.drawString(unit_str, rx + 38.0 * ui_sc + vw, tile_y + 62.0 * ui_sc, f_sub, p_sub)

    if label == "HEART RATE":
        pulse_r = (4.0 + 2.5 * abs(math.sin(time_sec * (bpm / 60.0) * math.pi))) * ui_sc
        canvas.drawCircle(rx + rw - 35.0 * ui_sc, tile_y + 55.0 * ui_sc, pulse_r, p_acc)


def draw_biometrics_hud(
    canvas: skia.Canvas,
    rect: Tuple[float, float, float, float] = (1420.0, 80.0, 440.0, 720.0),
    time_sec: float = 0.0,
    bpm: float = 72.0,
    spo2: float = 98.0,
    blood_pressure: Tuple[int, int] = (120, 80),
    resp_rate: float = 16.0,
    temperature_c: float = 37.0,
    patient_id: str = "PT-80492-X",
    alpha: float = 1.0,
) -> None:
    """Renders a multi-parameter clinical ICU patient monitor HUD card with live vital tiles."""
    eff_a = max(0.0, min(1.0, float(alpha)))
    if eff_a < 0.01:
        return
    rx, ry, rw, rh = rect
    ui_sc = canvas_ui_scale(canvas)
    box_rect, box_rad = skia.Rect.MakeXYWH(rx, ry, rw, rh), 8.0 * ui_sc
    canvas.drawRoundRect(box_rect, box_rad, box_rad, skia.Paint(Color=skia.ColorSetARGB(int(235 * eff_a), 10, 16, 26), AntiAlias=True))

    b_bw = max(1.0, 1.8 * ui_sc)
    p_border = skia.Paint(Color=skia.ColorSetARGB(int(210 * eff_a), 30, 48, 72), Style=skia.Paint.kStroke_Style, StrokeWidth=b_bw, AntiAlias=True)
    canvas.drawRoundRect(box_rect.makeInset(b_bw * 0.5, b_bw * 0.5), max(0.0, box_rad - b_bw * 0.5), max(0.0, box_rad - b_bw * 0.5), p_border)
    canvas.drawString("ICU BIOMETRICS TELEMETRY", rx + 16.0 * ui_sc, ry + 26.0 * ui_sc, _skia_font(max(7, 12 * ui_sc), True), skia.Paint(Color=skia.ColorSetARGB(int(255 * eff_a), 160, 185, 215), AntiAlias=True))
    canvas.drawString(f"PATIENT ID: {patient_id} • ADULT ICU BED 04", rx + 16.0 * ui_sc, ry + 42.0 * ui_sc, _skia_font(10 * ui_sc), skia.Paint(Color=skia.ColorSetARGB(int(220 * eff_a), 100, 125, 155), AntiAlias=True))
    canvas.drawLine(rx + 16.0 * ui_sc, ry + 52.0 * ui_sc, rx + rw - 16.0 * ui_sc, ry + 52.0 * ui_sc, p_border)

    tiles = (
        ("HEART RATE", f"{int(bpm)}", "BPM", (34, 197, 94), "60 - 100"),
        ("OXYGEN SATURATION", f"{int(spo2)}%", "SpO2", (56, 189, 248), "95 - 100%"),
        ("BLOOD PRESSURE", f"{blood_pressure[0]}/{blood_pressure[1]}", "mmHg", (250, 204, 21), "120/80"),
        ("RESPIRATORY RATE", f"{int(resp_rate)}", "RPM", (168, 85, 247), "12 - 20"),
        ("BODY TEMPERATURE", f"{temperature_c:.1f}°", "CELSIUS", (244, 63, 94), "36.5 - 37.5"),
    )
    tile_y, tile_h = ry + 62.0 * ui_sc, 105.0 * ui_sc
    for tile in tiles:
        _draw_vital_tile(canvas, rx, rw, tile_y, tile_h, ui_sc, eff_a, time_sec, bpm, tile)
        tile_y += tile_h + 12.0 * ui_sc


def _draw_xray_calipers(
    canvas: skia.Canvas,
    calipers: Tuple[Tuple[float, float], Tuple[float, float]],
    ui_sc: float,
    eff_a: float,
    mm_per_px: float = 0.5,
) -> None:
    """Draws radiologist linear caliper line, tick endpoints, and calibrated millimeter readout."""
    p1, p2 = calipers
    p_cal = skia.Paint(Color=skia.ColorSetARGB(int(240 * eff_a), 56, 189, 248), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, 1.5 * ui_sc), AntiAlias=True)
    canvas.drawLine(p1[0], p1[1], p2[0], p2[1], p_cal)
    p_dot = skia.Paint(Color=skia.ColorSetARGB(int(255 * eff_a), 56, 189, 248), AntiAlias=True)
    canvas.drawCircle(p1[0], p1[1], 3.0 * ui_sc, p_dot)
    canvas.drawCircle(p2[0], p2[1], 3.0 * ui_sc, p_dot)
    dist_mm = math.hypot(p2[0] - p1[0], p2[1] - p1[1]) * max(1e-6, float(mm_per_px))
    canvas.drawString(f"{dist_mm:.1f} mm", (p1[0] + p2[0]) * 0.5 + 8.0 * ui_sc, (p1[1] + p2[1]) * 0.5 - 8.0 * ui_sc, _skia_font(9 * ui_sc), p_cal)


def _draw_xray_anomaly_bracket(
    canvas: skia.Canvas,
    bracket: Tuple[float, float, float, str],
    ui_sc: float,
    eff_a: float,
) -> None:
    """Draws four corner pathology target brackets and diagnostic tag label."""
    bx, by, b_size, b_label = bracket
    p_brk = skia.Paint(Color=skia.ColorSetARGB(int(255 * eff_a), 244, 63, 94), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.0, 1.8 * ui_sc), AntiAlias=True)
    hs, c_len = b_size * 0.5, b_size * 0.3
    for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        cx, cy = bx + sx * hs, by + sy * hs
        canvas.drawLine(cx, cy, cx - sx * c_len, cy, p_brk)
        canvas.drawLine(cx, cy, cx, cy - sy * c_len, p_brk)
    f_meta = _skia_font(9 * ui_sc)
    tag_w, tag_h = f_meta.measureText(b_label.upper()) + 12.0 * ui_sc, 16.0 * ui_sc
    canvas.drawRoundRect(skia.Rect.MakeXYWH(bx - tag_w * 0.5, by + hs + 6.0 * ui_sc, tag_w, tag_h), 3.0 * ui_sc, 3.0 * ui_sc, skia.Paint(Color=skia.ColorSetARGB(int(220 * eff_a), 244, 63, 94), AntiAlias=True))
    canvas.drawString(b_label.upper(), bx - tag_w * 0.5 + 6.0 * ui_sc, by + hs + 18.0 * ui_sc, f_meta, skia.Paint(Color=skia.ColorSetARGB(int(255 * eff_a), 255, 255, 255), AntiAlias=True))


def draw_xray_viewer(
    canvas: skia.Canvas,
    rect: Tuple[float, float, float, float] = (80.0, 80.0, 800.0, 920.0),
    title: str = "DIGITAL RADIOGRAPHY // CHEST AP",
    kvp: float = 120.0,
    mas: float = 3.2,
    patient_id: str = "ANON-0941",
    inverted: bool = False,
    calipers: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
    anomaly_bracket: Optional[Tuple[float, float, float, str]] = None,
    alpha: float = 1.0,
    fov_cm: Tuple[float, float] = (43.0, 43.0),
    mm_per_px: Optional[float] = None,
) -> None:
    """Renders an X-Ray illuminator frame with film clips, exposure metadata, calipers, and brackets."""
    eff_a = max(0.0, min(1.0, float(alpha)))
    if eff_a < 0.01:
        return
    rx, ry, rw, rh = rect
    ui_sc = canvas_ui_scale(canvas)
    bezel_pad, b_bw = 8.0 * ui_sc, max(1.0, 2.0 * ui_sc)
    bezel_rect = skia.Rect.MakeXYWH(rx - bezel_pad, ry - bezel_pad, rw + bezel_pad * 2.0, rh + bezel_pad * 2.0)
    canvas.drawRoundRect(bezel_rect, bezel_pad, bezel_pad, skia.Paint(Color=skia.ColorSetARGB(int(255 * eff_a), 20, 24, 32), AntiAlias=True))
    canvas.drawRoundRect(
        bezel_rect.makeInset(b_bw * 0.5, b_bw * 0.5),
        max(0.0, bezel_pad - b_bw * 0.5),
        max(0.0, bezel_pad - b_bw * 0.5),
        skia.Paint(Color=skia.ColorSetARGB(int(200 * eff_a), 55, 65, 80), Style=skia.Paint.kStroke_Style, StrokeWidth=b_bw, AntiAlias=True),
    )
    film_bg = (245, 248, 252) if inverted else (4, 8, 16)
    canvas.drawRect(skia.Rect.MakeXYWH(rx, ry, rw, rh), skia.Paint(Color=skia.ColorSetARGB(int(245 * eff_a), *film_bg), AntiAlias=True))

    clip_p = skia.Paint(Color=skia.ColorSetARGB(int(255 * eff_a), 160, 175, 195), AntiAlias=True)
    hole_p = skia.Paint(Color=skia.ColorSetARGB(int(255 * eff_a), 40, 50, 65), AntiAlias=True)
    for c_x in (rx + rw * 0.25, rx + rw * 0.75):
        canvas.drawRoundRect(skia.Rect.MakeXYWH(c_x - 18.0 * ui_sc, ry - 12.0 * ui_sc, 36.0 * ui_sc, 22.0 * ui_sc), 3.0 * ui_sc, 3.0 * ui_sc, clip_p)
        canvas.drawCircle(c_x, ry - 3.0 * ui_sc, 3.0 * ui_sc, hole_p)

    txt_col = (30, 41, 59) if inverted else (180, 210, 240)
    p_txt = skia.Paint(Color=skia.ColorSetARGB(int(230 * eff_a), *txt_col), AntiAlias=True)
    canvas.drawString(title.upper(), rx + 20.0 * ui_sc, ry + 32.0 * ui_sc, _skia_font(max(7, 11 * ui_sc), True), p_txt)
    canvas.drawString(f"ID: {patient_id} • EXPOSURE: {kvp:.0f} kVp, {mas:.1f} mAs • FOV: {fov_cm[0]:.0f}x{fov_cm[1]:.0f}cm", rx + 20.0 * ui_sc, ry + 48.0 * ui_sc, _skia_font(9 * ui_sc), p_txt)

    f_lr = _skia_font(max(10, 18 * ui_sc), True)
    p_amber = skia.Paint(Color=skia.ColorSetARGB(int(240 * eff_a), 250, 204, 21), AntiAlias=True)
    canvas.drawString("R", rx + 22.0 * ui_sc, ry + rh - 25.0 * ui_sc, f_lr, p_amber)
    canvas.drawString("L", rx + rw - 38.0 * ui_sc, ry + rh - 25.0 * ui_sc, f_lr, p_amber)

    if calipers is not None:
        eff_mm_per_px = float(mm_per_px) if mm_per_px is not None else (float(fov_cm[0]) * 10.0) / max(1.0, rw)
        _draw_xray_calipers(canvas, calipers, ui_sc, eff_a, mm_per_px=eff_mm_per_px)
    if anomaly_bracket is not None:
        _draw_xray_anomaly_bracket(canvas, anomaly_bracket, ui_sc, eff_a)
