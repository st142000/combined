"""
ICU Telemetry HUD Overlay & Real-Time Cardiac Vitals Monitor.
Part of the Medical Visualization Subsystem in engine.biology.human_anatomy.tools
"""

import math
from typing import Optional, Tuple

from engine.core.surface import Surface
from engine.core.rect import canvas_ui_scale
from engine.biology.human_anatomy.systems.cardiovascular import classify_sinus_rhythm, compute_ecg_voltage

__all__ = ["draw_icu_telemetry_hud"]


def _scaled_pt(pt: float, ui_sc: float) -> int:
    """Clamps UI-scaled font size in logical pixels."""
    return max(6, int(round(pt * ui_sc)))


def _derive_vitals(
    bpm: float,
    blood_pressure: Optional[Tuple[int, int]],
    spo2: Optional[float],
) -> Tuple[str, Tuple[int, int], int, float, str]:
    """Derives rhythm label, BP, MAP, SpO2, and pleth status from heart rate and explicit overrides."""
    rhythm = classify_sinus_rhythm(bpm)
    if blood_pressure is not None:
        sbp, dbp = int(blood_pressure[0]), int(blood_pressure[1])
    else:
        delta = (float(bpm) - 72.0) * 0.25
        sbp = int(round(max(75, min(185, 120.0 + delta))))
        dbp = int(round(max(45, min(115, 80.0 + delta * 0.5))))
    map_mmhg = int(round((sbp + 2 * dbp) / 3.0))
    eff_spo2 = float(spo2) if spo2 is not None else (98.0 if 50.0 <= bpm <= 130.0 else 95.0)
    pleth_status = "PLETH WAVE STABLE" if eff_spo2 >= 94.0 else "HYPOXEMIA ALERT"
    return rhythm, (sbp, dbp), map_mmhg, eff_spo2, pleth_status


def _draw_icu_vitals_sidebar(
    surface: Surface,
    vitals_x: float,
    ry: float,
    rh: float,
    bpm: float,
    blood_pressure: Optional[Tuple[int, int]],
    spo2: Optional[float],
    ui_sc: float,
    alpha: float,
) -> None:
    """Renders right-hand HR, ABP, and SpO2 numeric vital readouts without overlap."""
    rhythm, (sbp, dbp), map_mmhg, eff_spo2, pleth_status = _derive_vitals(bpm, blood_pressure, spo2)
    top_y = ry + 34.0 * ui_sc
    row_h = max(56.0 * ui_sc, (rh - 42.0 * ui_sc) / 3.0)
    lbl_sz = _scaled_pt(9, ui_sc)
    val_sz = _scaled_pt(24, ui_sc)
    sub_sz = _scaled_pt(8, ui_sc)

    rows = (
        ("HEART RATE (BPM)", f"{int(round(bpm))}", rhythm, (0, 230, 118), (0, 255, 136), (0, 200, 100)),
        ("ABP (mmHg)", f"{sbp} / {dbp}", f"MAP: {map_mmhg} mmHg", (255, 82, 82), (255, 100, 100), (255, 120, 120)),
        ("SpO2 (%)", f"{int(round(eff_spo2))} %", pleth_status, (0, 229, 255), (0, 240, 255), (0, 200, 220)),
    )
    for idx, (hdr, val, sub, c_hdr, c_val, c_sub) in enumerate(rows):
        y0 = top_y + idx * row_h
        surface.draw_text(hdr, (vitals_x, y0 + 2.0 * ui_sc), size=lbl_sz, bold=True, color=c_hdr, alpha=alpha)
        surface.draw_text(val, (vitals_x, y0 + 15.0 * ui_sc), size=val_sz, bold=True, color=c_val, alpha=alpha)
        surface.draw_text(sub, (vitals_x, y0 + 44.0 * ui_sc), size=sub_sz, color=c_sub, alpha=0.80 * alpha)


def _draw_ecg_sweep_panel(
    surface: Surface,
    rect: Tuple[float, float, float, float],
    time_sec: float,
    bpm: float,
    ui_sc: float,
    alpha: float,
) -> None:
    """Renders calibrated Lead II ECG grid and phosphor sweep trace synchronized with canonical cardiac phase."""
    rx, ry, rw, rh = rect
    ecg_x, ecg_y = rx + 16.0 * ui_sc, ry + 42.0 * ui_sc
    ecg_w, ecg_h = max(20.0 * ui_sc, rw - 210.0 * ui_sc), max(20.0 * ui_sc, rh - 56.0 * ui_sc)
    grid_sw = max(0.5, 0.75 * ui_sc)
    for i in range(17):
        gx = ecg_x + (ecg_w / 16) * i
        surface.draw_line((20, 36, 50), (gx, ecg_y), (gx, ecg_y + ecg_h), width=grid_sw, alpha=0.4 * alpha)
    for j in range(9):
        gy = ecg_y + (ecg_h / 8) * j
        surface.draw_line((20, 36, 50), (ecg_x, gy), (ecg_x + ecg_w, gy), width=grid_sw, alpha=0.4 * alpha)

    mid_y = ecg_y + ecg_h * 0.52
    period = 60.0 / max(30.0, bpm)
    sweep_px = ecg_x + ((time_sec % (period * 3.0)) / (period * 3.0)) * ecg_w
    points = []
    for idx in range(240):
        px = ecg_x + (ecg_w / 239) * idx
        t_sample = time_sec - ((sweep_px - px) / ecg_w) * (period * 3.0)
        amp = compute_ecg_voltage((t_sample / period) % 1.0)
        noise = math.sin((px / max(0.1, ui_sc)) * 0.4 + time_sec * 10.0) * 0.015
        py = mid_y - (amp + noise) * (ecg_h * 0.42)
        dist = (sweep_px - px) if px <= sweep_px else (sweep_px - px + ecg_w)
        points.append(((px, py), max(0.1, 1.0 - (dist / ecg_w))))

    jump_limit, glow_sw, core_sw = 20.0 * ui_sc, max(1.5, 3.5 * ui_sc), max(0.75, 1.5 * ui_sc)
    for k in range(len(points) - 1):
        pt0, _ = points[k]
        pt1, f1 = points[k + 1]
        if abs(pt0[0] - pt1[0]) < jump_limit:
            seg_alpha = f1 * alpha
            surface.draw_line((0, 255, 136), pt0, pt1, width=glow_sw, alpha=seg_alpha * 0.30)
            surface.draw_line((180, 255, 210), pt0, pt1, width=core_sw, alpha=seg_alpha)
    surface.draw_text("II  1.0 mV/cm  25 mm/s", (ecg_x + 8.0 * ui_sc, ecg_y + 16.0 * ui_sc), size=_scaled_pt(10, ui_sc), color=(0, 230, 118), alpha=0.85 * alpha)


def draw_icu_telemetry_hud(
    surface: Surface,
    rect: Tuple[float, float, float, float],
    time_sec: float,
    bpm: float = 72.0,
    alpha: float = 1.0,
    blood_pressure: Optional[Tuple[int, int]] = None,
    spo2: Optional[float] = None,
) -> None:
    """Renders hospital ICU cardiac telemetry: Real-time Lead II ECG, HR, ABP, SpO2."""
    if alpha <= 0.01:
        return
    rx, ry, rw, rh = rect
    ui_sc = canvas_ui_scale(surface.canvas)
    surface.draw_rect(rect, fill=(8, 12, 18), stroke=(28, 44, 65), stroke_width=max(0.75, 1.5 * ui_sc), radius=10.0 * ui_sc, alpha=0.92 * alpha)
    surface.draw_rect((rx, ry, rw, 28.0 * ui_sc), fill=(14, 22, 34), radius=10.0 * ui_sc, alpha=alpha)
    surface.draw_circle((rx + 16.0 * ui_sc, ry + 14.0 * ui_sc), 4.0 * ui_sc, fill=(0, 230, 118), alpha=alpha)
    surface.draw_text("ICU SURGICAL MONITOR  |  BED 04  |  SYNC LOCKED", (rx + 28.0 * ui_sc, ry + 8.0 * ui_sc), size=_scaled_pt(10, ui_sc), bold=True, color=(160, 190, 220), alpha=alpha)
    _draw_icu_vitals_sidebar(surface, rx + rw - 180.0 * ui_sc, ry, rh, bpm, blood_pressure, spo2, ui_sc, alpha)
    _draw_ecg_sweep_panel(surface, rect, time_sec, bpm, ui_sc, alpha)
