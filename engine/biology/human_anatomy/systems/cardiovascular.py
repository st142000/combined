"""
Cardiovascular Electrophysiology & Hemodynamic Signal Subsystem.
Canonical location: engine.biology.human_anatomy.systems.cardiovascular

Provides the single authoritative Wiggers cardiac cycle timing model used across
ECGs, ICU telemetry, pathology tracings, and 3D myocardial contraction:
  - P-wave:                 0.08 <= phase < 0.18 (peak 0.130)
  - Q-wave:                 0.24 <= phase < 0.27
  - R-peak:                 0.27 <= phase < 0.32 (peak 0.295)
  - S-wave:                 0.32 <= phase < 0.36
  - Ventricular systole:    0.28 <= phase < 0.62 (mechanical squeeze triggered at QRS)
  - T-wave:                 0.48 <= phase < 0.65 (peak 0.565)
"""

import math
from typing import Dict, Optional, Tuple
import skia

from engine.core.font import get_font
from engine.core.rect import canvas_ui_scale
from engine.core.surface import _extract_rgb_float

__all__ = ["classify_sinus_rhythm", "compute_cardiac_phase", "compute_ecg_voltage", "draw_ecg_strip"]


def classify_sinus_rhythm(bpm: float) -> str:
    """Returns clinical rhythm classification label derived from heart rate in BPM."""
    hr = float(bpm)
    if hr < 60.0:
        return "SINUS BRADYCARDIA"
    if hr > 100.0:
        return "SINUS TACHYCARDIA"
    return "NORMAL SINUS RHYTHM"


def compute_ecg_voltage(phase: float) -> float:
    """Computes canonical normalized P-Q-R-S-T Lead II ECG voltage at cycle ``phase`` in [0, 1)."""
    p = phase % 1.0
    if 0.08 <= p < 0.18:
        return 0.16 * math.sin(((p - 0.08) / 0.10) * math.pi)
    if 0.24 <= p < 0.27:
        return -0.15 * math.sin(((p - 0.24) / 0.03) * math.pi)
    if 0.27 <= p < 0.32:
        return 1.00 * math.sin(((p - 0.27) / 0.05) * math.pi)
    if 0.32 <= p < 0.36:
        return -0.26 * math.sin(((p - 0.32) / 0.04) * math.pi)
    if 0.48 <= p < 0.65:
        return 0.30 * math.sin(((p - 0.48) / 0.17) * math.pi)
    return 0.0


def compute_cardiac_phase(time_sec: float, bpm: float = 72.0) -> Dict[str, float]:
    """
    Computes synchronized physiological Wiggers cardiac cycle metrics.
    Ventricular mechanical systole (``0.28..0.62``) begins immediately upon the QRS R-wave (``0.27..0.32``).
    """
    cycle_duration = 60.0 / max(30.0, float(bpm))
    phase = (time_sec % cycle_duration) / cycle_duration
    if 0.28 <= phase < 0.50:
        prog = (phase - 0.28) / 0.22
        v_contract = math.sin(prog * math.pi * 0.5) ** 1.6
    elif 0.50 <= phase < 0.62:
        prog = (phase - 0.50) / 0.12
        v_contract = max(0.0, 1.0 - prog)
    else:
        v_contract = 0.0
    a_contract = math.sin(((phase - 0.10) / 0.12) * math.pi) ** 1.5 if 0.10 <= phase < 0.22 else 0.0
    ejection_flow = math.sin(((phase - 0.32) / 0.20) * math.pi) ** 1.2 if 0.32 <= phase < 0.52 else 0.0
    return {
        "phase": float(phase),
        "ventricular_contraction": float(v_contract),
        "atrial_contraction": float(a_contract),
        "aortic_ejection_flow": float(ejection_flow),
        "ecg_val": float(compute_ecg_voltage(phase)),
    }


def _draw_ecg_grid(canvas: skia.Canvas, rx: float, ry: float, rw: float, rh: float, ui_sc: float, eff_a: float) -> None:
    """Draws millimeter ECG calibration grid lines across ``canvas``."""
    grid_paint = skia.Paint(Color=skia.ColorSetARGB(int(140 * eff_a), 20, 45, 60), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.6, 0.8 * ui_sc), AntiAlias=True)
    major_paint = skia.Paint(Color=skia.ColorSetARGB(int(180 * eff_a), 25, 60, 80), Style=skia.Paint.kStroke_Style, StrokeWidth=max(0.9, 1.2 * ui_sc), AntiAlias=True)
    step = 20.0 * ui_sc
    x_cur, idx_x = rx, 0
    while x_cur <= rx + rw:
        canvas.drawLine(x_cur, ry, x_cur, ry + rh, major_paint if idx_x % 5 == 0 else grid_paint)
        x_cur += step
        idx_x += 1
    y_cur, idx_y = ry, 0
    while y_cur <= ry + rh:
        canvas.drawLine(rx, y_cur, rx + rw, y_cur, major_paint if idx_y % 5 == 0 else grid_paint)
        y_cur += step
        idx_y += 1


def _build_ecg_wave_path(rx: float, ry: float, rw: float, rh: float, time_sec: float, bpm: float) -> Tuple[skia.Path, float]:
    """Builds a 3-second rolling ECG vector path and returns ``(path, current_y)``."""
    cy_mid, v_amp = ry + rh * 0.55, rh * 0.38
    window_sec = 3.0
    num_samples = max(2, int(rw * 0.75))
    t_start = time_sec - window_sec
    ecg_path = skia.Path()
    for i in range(num_samples):
        fraction = i / float(num_samples - 1)
        x_pt = rx + fraction * rw
        y_val = cy_mid - (compute_cardiac_phase(t_start + fraction * window_sec, bpm)["ecg_val"] * v_amp)
        if i == 0:
            ecg_path.moveTo(x_pt, y_val)
        else:
            ecg_path.lineTo(x_pt, y_val)
    y_now = cy_mid - (compute_cardiac_phase(time_sec, bpm)["ecg_val"] * v_amp)
    return ecg_path, y_now


def _draw_ecg_telemetry_text(canvas: skia.Canvas, rx: float, ry: float, rh: float, ui_sc: float, eff_a: float, lead: str, bpm: float) -> None:
    """Draws header lead label and rate-adjusted Bazett QTc footer string on the ECG strip."""
    f_hud = getattr(get_font("Inter", max(7, int(round(12 * ui_sc))), bold=True), "skia_font", None) or get_font("Inter", max(7, int(round(12 * ui_sc))), bold=True)
    p_hud = skia.Paint(Color4f=skia.Color4f(0.85, 0.92, 1.0, eff_a), AntiAlias=True)
    canvas.drawString(f"{lead.upper()} // {int(round(bpm))} BPM", rx + 14.0 * ui_sc, ry + 22.0 * ui_sc, f_hud, p_hud)
    f_sub = getattr(get_font("Inter", max(6, int(round(10 * ui_sc))), bold=False), "skia_font", None) or get_font("Inter", max(6, int(round(10 * ui_sc))), bold=False)
    p_sub = skia.Paint(Color4f=skia.Color4f(0.55, 0.65, 0.78, eff_a), AntiAlias=True)
    rr_sec = 60.0 / max(30.0, float(bpm))
    # Physiological QT scales with sqrt(RR) (Bazett QTc = QT / sqrt(RR) ≈ 410 ms normal baseline)
    qt_ms = 410.0 * math.sqrt(rr_sec)
    qtc_ms = int(round(qt_ms / math.sqrt(rr_sec)))
    rhythm = classify_sinus_rhythm(bpm)
    canvas.drawString(f"{rhythm} • QT {int(round(qt_ms))}ms • QTc {qtc_ms}ms", rx + 14.0 * ui_sc, ry + rh - 12.0 * ui_sc, f_sub, p_sub)


def draw_ecg_strip(
    canvas: skia.Canvas,
    rect: Tuple[float, float, float, float] = (100.0, 800.0, 600.0, 160.0),
    time_sec: float = 0.0,
    bpm: float = 72.0,
    lead: str = "LEAD II",
    color: Optional[Tuple[int, int, int]] = None,
    grid: bool = True,
    telemetry: bool = True,
    sweep: bool = True,
    alpha: float = 1.0,
) -> None:
    """Renders a clinical ECG strip synchronized with the cardiac cycle."""
    eff_a = max(0.0, min(1.0, float(alpha)))
    if eff_a < 0.01:
        return
    rx, ry, rw, rh = rect
    ui_sc = canvas_ui_scale(canvas)
    trace_rgb = color if color is not None else (34, 197, 94)

    box_rect, box_rad = skia.Rect.MakeXYWH(rx, ry, rw, rh), 6.0 * ui_sc
    canvas.drawRoundRect(box_rect, box_rad, box_rad, skia.Paint(Color=skia.ColorSetARGB(int(235 * eff_a), 8, 14, 22), AntiAlias=True))
    b_bw = max(1.0, 1.8 * ui_sc)
    canvas.drawRoundRect(
        box_rect.makeInset(b_bw * 0.5, b_bw * 0.5),
        max(0.0, box_rad - b_bw * 0.5),
        max(0.0, box_rad - b_bw * 0.5),
        skia.Paint(Color=skia.ColorSetARGB(int(200 * eff_a), 30, 48, 70), Style=skia.Paint.kStroke_Style, StrokeWidth=b_bw, AntiAlias=True),
    )
    if grid:
        _draw_ecg_grid(canvas, rx, ry, rw, rh, ui_sc, eff_a)

    ecg_path, y_now = _build_ecg_wave_path(rx, ry, rw, rh, time_sec, bpm)
    r_tr, g_tr, b_tr = _extract_rgb_float(trace_rgb)
    p_glow = skia.Paint(
        Color4f=skia.Color4f(r_tr, g_tr, b_tr, 0.40 * eff_a),
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=max(2.0, 4.5 * ui_sc),
        MaskFilter=skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, 3.5 * ui_sc),
        AntiAlias=True,
    )
    canvas.drawPath(ecg_path, p_glow)
    canvas.drawPath(ecg_path, skia.Paint(Color4f=skia.Color4f(r_tr, g_tr, b_tr, 0.95 * eff_a), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.2, 2.0 * ui_sc), AntiAlias=True))
    if sweep:
        canvas.drawCircle(rx + rw, y_now, 3.5 * ui_sc, skia.Paint(Color4f=skia.Color4f(1.0, 1.0, 1.0, eff_a), AntiAlias=True))
    if telemetry:
        _draw_ecg_telemetry_text(canvas, rx, ry, rh, ui_sc, eff_a, lead, bpm)
