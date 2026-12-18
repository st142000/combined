"""Stage histology cross-section renderers and CAD ECG synthesis helpers."""

import math
from typing import Any, Dict
import skia

from engine.core.surface import Surface

__all__ = [
    "CAD_STAGES",
    "compute_cad_ecg_amplitude",
    "draw_cad_histology_annotations",
    "draw_cad_stage_lumen",
]

CAD_STAGES: Dict[int, Dict[str, Any]] = {
    1: {
        "title": "STAGE 1: HEALTHY CORONARY ENDOTHELIUM",
        "subtitle": "Unrestricted Laminar Hemodynamics • Intact Endothelial Monolayer",
        "stenosis_pct": 0.0,
        "timi_flow": "TIMI Grade 3 (Normal Perfusion)",
        "troponin_i": "< 0.01 ng/mL (Normal)",
        "ck_mb": "1.2 ng/mL (Normal)",
        "lvef": "62% (Preserved Systolic Function)",
        "ecg_mode": "normal",
        "bpm": 72.0,
        "vessel_status": "Patent Arterial Lumen (No Atheroma)",
        "accent_color": (40, 220, 160),
    },
    2: {
        "title": "STAGE 2: CHRONIC ATHEROSCLEROTIC PLAQUE",
        "subtitle": "Subendothelial Foam Cells • Lipid-Rich Necrotic Core • Fibrous Cap",
        "stenosis_pct": 72.0,
        "timi_flow": "TIMI Grade 2 (Sluggish Flow / Stable Angina)",
        "troponin_i": "0.03 ng/mL (Borderline)",
        "ck_mb": "3.8 ng/mL (Borderline)",
        "lvef": "54% (Mild Exertional Hypokinesis)",
        "ecg_mode": "ischemia",
        "bpm": 86.0,
        "vessel_status": "Stable Atheroma (72% Area Stenosis)",
        "accent_color": (255, 200, 60),
    },
    3: {
        "title": "STAGE 3: ACUTE PLAQUE RUPTURE & THROMBOSIS",
        "subtitle": "Fibrous Cap Fissure • Fibrin/Platelet Thrombus • Acute STEMI Infarction",
        "stenosis_pct": 96.0,
        "timi_flow": "TIMI Grade 0 (Complete Occlusion / No Perfusion)",
        "troponin_i": "18.40 ng/mL (CRITICAL ELEVATION)",
        "ck_mb": "84.5 ng/mL (CRITICAL ELEVATION)",
        "lvef": "34% (Severe Anterior Wall Akinesis)",
        "ecg_mode": "stemi",
        "bpm": 114.0,
        "vessel_status": "Occlusive Red/White Thrombus (96% Occlusion)",
        "accent_color": (255, 60, 75),
    },
    4: {
        "title": "STAGE 4: INTERVENTIONAL REVASCULARIZATION (PCI)",
        "subtitle": "Balloon Angioplasty • Drug-Eluting Metallic Stent • Restored Lumen",
        "stenosis_pct": 8.0,
        "timi_flow": "TIMI Grade 3 (Full Microvascular Reperfusion)",
        "troponin_i": "Declining Post-Intervention",
        "ck_mb": "Rapid Washout Kinetic",
        "lvef": "52% (Recovering Viable Myocardium)",
        "ecg_mode": "recovery",
        "bpm": 74.0,
        "vessel_status": "Patent Stented Lumen (Scaffold Deployed)",
        "accent_color": (70, 200, 255),
    },
}


def _draw_lumen_stage_1(surface: Surface, cx: float, cy: float, lumen_r: float, time_sec: float, ui_sc: float, alpha: float) -> None:
    """Renders Stage 1 patent lumen with laminar red blood cells."""
    surface.draw_circle((cx, cy), lumen_r, fill=(12, 16, 24), stroke=(255, 140, 155), stroke_width=max(0.75, 1.5 * ui_sc), alpha=alpha)
    for i in range(42):
        ang = (i / 42.0) * 2.0 * math.pi + time_sec * (0.8 + 0.4 * (i % 3))
        dist = (0.15 + 0.75 * ((i * 17) % 100) / 100.0) * lumen_r
        rbc_col = (235, 50, 65) if (i % 4 != 0) else (255, 110, 120)
        surface.draw_circle((cx + math.cos(ang) * dist, cy + math.sin(ang) * dist), 3.2 * ui_sc, fill=rbc_col, alpha=0.85 * alpha)


def _draw_lumen_stage_2(surface: Surface, cx: float, cy: float, lumen_r: float, time_sec: float, ui_sc: float, alpha: float) -> None:
    """Renders Stage 2 asymmetric lipid-core atheroma with fibrous cap and narrowed lumen."""
    plaque = skia.Path()
    plaque.moveTo(cx - lumen_r * 0.95, cy + lumen_r * 0.20)
    plaque.cubicTo(cx - lumen_r * 0.60, cy - lumen_r * 0.90, cx + lumen_r * 0.60, cy - lumen_r * 0.90, cx + lumen_r * 0.95, cy + lumen_r * 0.20)
    plaque.cubicTo(cx + lumen_r * 0.40, cy - lumen_r * 0.15, cx - lumen_r * 0.40, cy - lumen_r * 0.15, cx - lumen_r * 0.95, cy + lumen_r * 0.20)
    plaque.close()

    a_255 = max(0, min(255, int(round(255 * alpha))))
    lumen = skia.Path()
    lumen.addCircle(cx, cy + lumen_r * 0.28, lumen_r * 0.48)
    surface.canvas.drawPath(lumen, skia.Paint(Color=skia.ColorSetARGB(a_255, 12, 16, 24), AntiAlias=True))
    surface.canvas.drawPath(plaque, skia.Paint(Color=skia.ColorSetARGB(a_255, 230, 185, 55), AntiAlias=True))
    surface.canvas.drawPath(plaque, skia.Paint(Color=skia.ColorSetARGB(a_255, 245, 215, 120), Style=skia.Paint.kStroke_Style, StrokeWidth=max(1.5, 3.0 * ui_sc), AntiAlias=True))
    for k in range(16):
        ox = cx - lumen_r * 0.45 + (k * 13 % 60) * (lumen_r * 0.015)
        oy = cy - lumen_r * 0.55 + (k * 7 % 30) * (lumen_r * 0.012)
        surface.draw_circle((ox, oy), 1.8 * ui_sc, fill=(255, 255, 240), alpha=0.9 * alpha)
    for i in range(15):
        ang = (i / 15.0) * 2.0 * math.pi + time_sec * 1.4
        dist = (0.10 + 0.70 * ((i * 11) % 100) / 100.0) * (lumen_r * 0.45)
        surface.draw_circle((cx + math.cos(ang) * dist, cy + lumen_r * 0.28 + math.sin(ang) * dist), 2.8 * ui_sc, fill=(210, 45, 55), alpha=0.85 * alpha)


def _draw_lumen_stage_3(surface: Surface, cx: float, cy: float, lumen_r: float, _time_sec: float, ui_sc: float, alpha: float) -> None:
    """Renders Stage 3 acute fibrous-cap rupture, fibrin/platelet thrombus, and residual pin-hole."""
    plaque = skia.Path()
    plaque.moveTo(cx - lumen_r * 0.95, cy + lumen_r * 0.15)
    plaque.cubicTo(cx - lumen_r * 0.60, cy - lumen_r * 0.90, cx + lumen_r * 0.60, cy - lumen_r * 0.90, cx + lumen_r * 0.95, cy + lumen_r * 0.15)
    plaque.cubicTo(cx + lumen_r * 0.35, cy - lumen_r * 0.10, cx - lumen_r * 0.35, cy - lumen_r * 0.10, cx - lumen_r * 0.95, cy + lumen_r * 0.15)
    plaque.close()
    a_255 = max(0, min(255, int(round(255 * alpha))))
    surface.canvas.drawPath(plaque, skia.Paint(Color=skia.ColorSetARGB(a_255, 200, 150, 40), AntiAlias=True))

    thrombus = skia.Path()
    thrombus.addCircle(cx, cy + lumen_r * 0.18, lumen_r * 0.54)
    surface.canvas.drawPath(thrombus, skia.Paint(Color=skia.ColorSetARGB(a_255, 135, 18, 28), AntiAlias=True))
    sw_1, sw_2 = max(0.5, 1.0 * ui_sc), max(1.0, 2.0 * ui_sc)
    strand_len = lumen_r * 0.25
    for f_idx in range(12):
        fx1 = cx + (-0.40 + ((f_idx * 17) % 70) / 87.5) * lumen_r
        fy1 = cy + (-0.12 + ((f_idx * 13) % 65) / 87.5) * lumen_r
        surface.draw_line(
            (220, 70, 80),
            (fx1, fy1),
            (fx1 + strand_len * math.cos(f_idx * 0.7), fy1 + strand_len * math.sin(f_idx * 0.7)),
            width=sw_1,
            alpha=0.85 * alpha,
        )
    pinhole_pos = (cx + lumen_r * 0.32, cy + lumen_r * 0.28)
    surface.draw_circle(pinhole_pos, max(2.0, lumen_r * 0.058), fill=(12, 16, 24), alpha=alpha)
    surface.draw_circle(pinhole_pos, max(1.0, lumen_r * 0.025), fill=(255, 60, 60), alpha=alpha)
    fissure = (cx, cy - lumen_r * 0.30)
    surface.draw_circle(fissure, 6.0 * ui_sc, stroke=(255, 40, 50), stroke_width=sw_2, alpha=alpha)
    surface.draw_circle(fissure, 3.0 * ui_sc, fill=(255, 230, 80), alpha=alpha)


def _draw_lumen_stage_4(surface: Surface, cx: float, cy: float, lumen_r: float, time_sec: float, ui_sc: float, alpha: float) -> None:
    """Renders Stage 4 revascularized vessel with metallic stent struts and restored RBC flow."""
    sw_12, sw_15 = max(0.6, 1.2 * ui_sc), max(0.75, 1.5 * ui_sc)
    surface.draw_circle((cx, cy), lumen_r * 0.92, fill=(12, 16, 24), stroke=(180, 205, 235), stroke_width=sw_15, alpha=alpha)
    surface.canvas.drawCircle(cx, cy, lumen_r * 0.88, skia.Paint(Color=skia.ColorSetARGB(max(0, min(255, int(round(180 * alpha)))), 185, 145, 45), Style=skia.Paint.kStroke_Style, StrokeWidth=max(2.0, 8.0 * ui_sc), AntiAlias=True))
    stent_r = lumen_r * 0.90
    for s in range(16):
        ang = (s / 16.0) * 2.0 * math.pi
        sx, sy = cx + math.cos(ang) * stent_r, cy + math.sin(ang) * stent_r
        surface.draw_circle((sx, sy), 3.8 * ui_sc, fill=(230, 240, 255), stroke=(100, 140, 190), stroke_width=sw_12, alpha=alpha)
        surface.draw_circle((sx, sy), 1.5 * ui_sc, fill=(255, 255, 255), alpha=alpha)
    for i in range(46):
        ang = (i / 46.0) * 2.0 * math.pi + time_sec * 2.2
        dist = (0.12 + 0.72 * ((i * 19) % 100) / 100.0) * stent_r
        surface.draw_circle((cx + math.cos(ang) * dist, cy + math.sin(ang) * dist), 3.2 * ui_sc, fill=(245, 55, 70), alpha=0.90 * alpha)


_STAGE_RENDERERS = {
    1: _draw_lumen_stage_1,
    2: _draw_lumen_stage_2,
    3: _draw_lumen_stage_3,
    4: _draw_lumen_stage_4,
}


def draw_cad_stage_lumen(surface: Surface, cx: float, cy: float, lumen_r: float, stage: int, time_sec: float, ui_sc: float, alpha: float) -> None:
    """Dispatches luminal plaque/thrombus/stent cross-section rendering for CAD stage 1-4."""
    renderer = _STAGE_RENDERERS.get(stage)
    if renderer is not None:
        renderer(surface, cx, cy, lumen_r, time_sec, ui_sc, alpha)


def draw_cad_histology_annotations(surface: Surface, cx: float, cy: float, radius: float, cfg: Dict[str, Any], ui_sc: float, alpha: float) -> None:
    """Draws stenosis badge and Tunica Adventitia / Media leader pins."""
    sw_1, sw_12 = max(0.5, 1.0 * ui_sc), max(0.6, 1.2 * ui_sc)
    badge_w, badge_h = 160.0 * ui_sc, 38.0 * ui_sc
    by = cy + radius + 32.0 * ui_sc
    surface.draw_rect((cx - badge_w * 0.5, by, badge_w, badge_h), fill=(14, 20, 30), stroke=cfg["accent_color"], stroke_width=sw_12, radius=6.0 * ui_sc, alpha=0.92 * alpha)
    surface.draw_text(f"STENOSIS: {cfg['stenosis_pct']:.0f}%", (cx, by + 13.0 * ui_sc), size=max(6, int(round(11 * ui_sc))), bold=True, color=cfg["accent_color"], anchor="center", alpha=alpha)
    surface.draw_text("LUMINAL CROSS-SECTION", (cx, by + 28.0 * ui_sc), size=max(5, int(round(8 * ui_sc))), color=(140, 170, 205), anchor="center", alpha=0.85 * alpha)
    surface.draw_line((80, 120, 170), (cx + radius * 0.75, cy - radius * 0.75), (cx + radius + 35.0 * ui_sc, cy - radius * 0.90), width=sw_1, alpha=0.75 * alpha)
    surface.draw_text("ADVENTITIA", (cx + radius + 40.0 * ui_sc, cy - radius * 0.88), size=max(6, int(round(9 * ui_sc))), bold=True, color=(160, 195, 235), alpha=alpha)
    surface.draw_line((180, 70, 85), (cx - radius * 0.85, cy), (cx - radius - 45.0 * ui_sc, cy), width=sw_1, alpha=0.75 * alpha)
    surface.draw_text("TUNICA MEDIA", (cx - radius - 120.0 * ui_sc, cy + 3.0 * ui_sc), size=max(6, int(round(9 * ui_sc))), bold=True, color=(240, 140, 155), alpha=alpha)


def _st_segment_amplitude(st_prog: float, stage: int) -> float:
    """Computes pathological ST-segment and T-wave morphology for CAD stage 1-4."""
    if stage == 1:
        return 0.30 * math.sin(max(0.0, (st_prog - 0.25) / 0.75) * math.pi)
    if stage == 2:
        return -0.28 * math.sin(max(0.0, (st_prog - 0.20) / 0.80) * math.pi)
    if stage == 3:
        return 0.55 * math.sin(st_prog * math.pi * 0.95) + 0.35 * math.sin(max(0.0, (st_prog - 0.10) / 0.90) * math.pi)
    if stage == 4:
        return 0.12 * math.sin(st_prog * math.pi) + 0.22 * math.sin(max(0.0, (st_prog - 0.20) / 0.80) * math.pi)
    return 0.0


def compute_cad_ecg_amplitude(phase: float, stage: int) -> float:
    """Computes canonical P-Q-R-S-T (R-peak at 0.295) and stage-specific ST/T amplitude for ``phase`` in [0, 1)."""
    p = phase % 1.0
    if 0.08 <= p < 0.18:
        return 0.16 * math.sin(((p - 0.08) / 0.10) * math.pi)
    if 0.24 <= p < 0.27:
        return -0.15 * math.sin(((p - 0.24) / 0.03) * math.pi)
    if 0.27 <= p < 0.32:
        return 0.95 * math.sin(((p - 0.27) / 0.05) * math.pi)
    if 0.32 <= p < 0.36:
        return -0.25 * math.sin(((p - 0.32) / 0.04) * math.pi)
    if 0.36 <= p < 0.68:
        return _st_segment_amplitude((p - 0.36) / 0.32, stage)
    return 0.0
