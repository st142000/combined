"""
Hospital-Grade Coronary Artery Disease (CAD) & Myocardial Infarction Pathology Engine.
Canonical location: engine.biology.pathology.coronary_artery_disease

Simulates and visualizes the complete clinical pathophysiological progression of CAD
from healthy endothelium through atherosclerotic plaque, acute STEMI thrombosis, and PCI stenting.
"""

from typing import Tuple

from engine.core.surface import Surface
from engine.core.rect import canvas_ui_scale
from ._cad_histology import (
    CAD_STAGES,
    compute_cad_ecg_amplitude,
    draw_cad_histology_annotations,
    draw_cad_stage_lumen,
)

__all__ = [
    "CAD_STAGES",
    "draw_clinical_biomarkers_card",
    "draw_coronary_artery_cross_section",
    "draw_pathological_ecg",
]


def draw_coronary_artery_cross_section(
    surface: Surface,
    center: Tuple[float, float],
    radius: float = 140.0,
    stage: int = 1,
    time_sec: float = 0.0,
    show_labels: bool = True,
    alpha: float = 1.0,
) -> None:
    """Renders a histological cross-section of a human coronary artery for CAD stage 1-4."""
    if alpha <= 0.01:
        return
    cx, cy = center
    ui_sc = canvas_ui_scale(surface.canvas)
    cfg = CAD_STAGES.get(stage, CAD_STAGES[1])
    sw_2, sw_15, sw_12 = max(1.0, 2.0 * ui_sc), max(0.75, 1.5 * ui_sc), max(0.6, 1.2 * ui_sc)

    surface.draw_circle((cx, cy), radius + 22.0 * ui_sc, fill=(14, 20, 32), alpha=0.92 * alpha)
    surface.draw_circle((cx, cy), radius + 14.0 * ui_sc, fill=(28, 42, 60), alpha=0.60 * alpha)
    surface.draw_circle((cx, cy), radius, fill=(45, 68, 96), stroke=(70, 105, 145), stroke_width=sw_2, alpha=alpha)
    surface.draw_circle((cx, cy), radius * 0.90, stroke=(95, 140, 190), stroke_width=sw_12, alpha=0.85 * alpha)
    surface.draw_circle((cx, cy), radius * 0.88, fill=(155, 52, 65), alpha=alpha)
    surface.draw_circle((cx, cy), radius * 0.72, fill=(130, 42, 54), alpha=alpha)
    surface.draw_circle((cx, cy), radius * 0.68, stroke=(255, 180, 190), stroke_width=sw_15, alpha=0.90 * alpha)
    surface.draw_circle((cx, cy), radius * 0.66, fill=(210, 115, 130), alpha=alpha)

    draw_cad_stage_lumen(surface, cx, cy, radius * 0.62, stage, time_sec, ui_sc, alpha)
    if show_labels:
        draw_cad_histology_annotations(surface, cx, cy, radius, cfg, ui_sc, alpha)


def _draw_ecg_sweep_grid(surface: Surface, rx: float, ry: float, rw: float, rh: float, ui_sc: float, cfg: dict, alpha: float) -> Tuple[float, float, float, float]:
    """Draws monitor housing, header banner, and ECG grid; returns ``(ecg_x, ecg_y, ecg_w, ecg_h)``."""
    surface.draw_rect((rx, ry, rw, rh), fill=(8, 12, 18), stroke=(28, 44, 65), stroke_width=max(0.75, 1.5 * ui_sc), radius=8.0 * ui_sc, alpha=0.92 * alpha)
    surface.draw_rect((rx, ry, rw, 26.0 * ui_sc), fill=(14, 22, 34), radius=8.0 * ui_sc, alpha=alpha)
    surface.draw_circle((rx + 14.0 * ui_sc, ry + 13.0 * ui_sc), 3.5 * ui_sc, fill=cfg["accent_color"], alpha=alpha)
    surface.draw_text(
        f"ELECTROPHYSIOLOGY // LEAD II  |  {cfg['ecg_mode'].upper()}  |  HR: {int(cfg['bpm'])} BPM",
        (rx + 24.0 * ui_sc, ry + 13.0 * ui_sc),
        size=max(6, int(round(10 * ui_sc))),
        bold=True,
        color=(180, 210, 240),
        anchor="midleft",
        alpha=alpha,
    )
    ecg_x, ecg_y = rx + 14.0 * ui_sc, ry + 36.0 * ui_sc
    ecg_w, ecg_h = max(20.0 * ui_sc, rw - 28.0 * ui_sc), max(20.0 * ui_sc, rh - 48.0 * ui_sc)
    grid_sw = max(0.5, 0.75 * ui_sc)
    for c in range(17):
        gx = ecg_x + (ecg_w / 16) * c
        surface.draw_line((22, 35, 50), (gx, ecg_y), (gx, ecg_y + ecg_h), width=grid_sw, alpha=0.4 * alpha)
    for r in range(7):
        gy = ecg_y + (ecg_h / 6) * r
        surface.draw_line((22, 35, 50), (ecg_x, gy), (ecg_x + ecg_w, gy), width=grid_sw, alpha=0.4 * alpha)
    return ecg_x, ecg_y, ecg_w, ecg_h


def draw_pathological_ecg(
    surface: Surface,
    rect: Tuple[float, float, float, float],
    time_sec: float,
    stage: int = 1,
    alpha: float = 1.0,
) -> None:
    """Renders a synchronized clinical Lead II ECG tracing displaying ischemic/STEMI morphology."""
    if alpha <= 0.01:
        return
    rx, ry, rw, rh = rect
    ui_sc = canvas_ui_scale(surface.canvas)
    cfg = CAD_STAGES.get(stage, CAD_STAGES[1])
    ecg_x, ecg_y, ecg_w, ecg_h = _draw_ecg_sweep_grid(surface, rx, ry, rw, rh, ui_sc, cfg, alpha)

    mid_y = ecg_y + ecg_h * 0.55
    period = 60.0 / max(30.0, cfg["bpm"])
    sweep_px = ecg_x + ((time_sec % (period * 3.0)) / (period * 3.0)) * ecg_w
    points = []
    for idx in range(220):
        px = ecg_x + (ecg_w / 219) * idx
        t_sample = time_sec - ((sweep_px - px) / ecg_w) * (period * 3.0)
        py = mid_y - compute_cad_ecg_amplitude((t_sample / period) % 1.0, stage) * (ecg_h * 0.42)
        dist = (sweep_px - px) if px <= sweep_px else (sweep_px - px + ecg_w)
        points.append(((px, py), max(0.12, 1.0 - (dist / ecg_w))))

    jump_limit, glow_sw, core_sw = 20.0 * ui_sc, max(1.2, 3.0 * ui_sc), max(0.75, 1.4 * ui_sc)
    for k in range(len(points) - 1):
        pt0, _ = points[k]
        pt1, f1 = points[k + 1]
        if abs(pt0[0] - pt1[0]) < jump_limit:
            surface.draw_line(cfg["accent_color"], pt0, pt1, width=glow_sw, alpha=f1 * alpha * 0.35)
            surface.draw_line((255, 255, 255), pt0, pt1, width=core_sw, alpha=f1 * alpha)

    anno_sw, anno_sz = max(0.5, 1.0 * ui_sc), max(6, int(round(9 * ui_sc)))
    if stage == 3:
        surface.draw_rect((ecg_x + ecg_w - 170.0 * ui_sc, ecg_y + 8.0 * ui_sc, 160.0 * ui_sc, 22.0 * ui_sc), fill=(40, 12, 16), stroke=(255, 60, 75), stroke_width=anno_sw, radius=4.0 * ui_sc, alpha=alpha)
        surface.draw_text("CRITICAL: ST-ELEVATION +3.8mm", (ecg_x + ecg_w - 162.0 * ui_sc, ecg_y + 19.0 * ui_sc), size=anno_sz, bold=True, color=(255, 80, 95), anchor="midleft", alpha=alpha)
    elif stage == 4:
        surface.draw_rect((ecg_x + ecg_w - 160.0 * ui_sc, ecg_y + 8.0 * ui_sc, 150.0 * ui_sc, 22.0 * ui_sc), fill=(12, 28, 36), stroke=(70, 200, 255), stroke_width=anno_sw, radius=4.0 * ui_sc, alpha=alpha)
        surface.draw_text("POST-PCI: ST-RESOLUTION", (ecg_x + ecg_w - 152.0 * ui_sc, ecg_y + 19.0 * ui_sc), size=anno_sz, bold=True, color=(100, 215, 255), anchor="midleft", alpha=alpha)


def draw_clinical_biomarkers_card(
    surface: Surface,
    rect: Tuple[float, float, float, float],
    stage: int = 1,
    alpha: float = 1.0,
) -> None:
    """Renders the cath-lab telemetry card displaying Troponin I, CK-MB, TIMI flow, and LVEF."""
    if alpha <= 0.01:
        return
    rx, ry, rw, rh = rect
    ui_sc = canvas_ui_scale(surface.canvas)
    cfg = CAD_STAGES.get(stage, CAD_STAGES[1])
    surface.draw_rect(rect, fill=(12, 18, 28), stroke=(35, 55, 82), stroke_width=max(0.6, 1.2 * ui_sc), radius=8.0 * ui_sc, alpha=0.92 * alpha)
    surface.draw_rect((rx, ry, rw, 34.0 * ui_sc), fill=(16, 25, 38), radius=8.0 * ui_sc, alpha=alpha)
    surface.draw_circle((rx + 16.0 * ui_sc, ry + 17.0 * ui_sc), 4.5 * ui_sc, fill=cfg["accent_color"], alpha=alpha)
    surface.draw_text("CATH LAB // CLINICAL PATHOLOGY BIOMARKERS", (rx + 28.0 * ui_sc, ry + 17.0 * ui_sc), size=max(6, int(round(11 * ui_sc))), bold=True, color=(240, 245, 255), anchor="midleft", alpha=alpha)

    crit_col = (255, 80, 95) if stage == 3 else (240, 245, 255)
    items = (
        ("CORONARY ARTERY STATUS", cfg["vessel_status"], cfg["accent_color"]),
        ("LUMINAL AREA STENOSIS", f"{cfg['stenosis_pct']:.0f}% Area Occlusion", cfg["accent_color"]),
        ("MYOCARDIAL PERFUSION", cfg["timi_flow"], (70, 200, 255)),
        ("CARDIAC TROPONIN I (cTnI)", cfg["troponin_i"], crit_col),
        ("CK-MB ISOENZYME", cfg["ck_mb"], crit_col),
        ("LV EJECTION FRACTION (EF)", cfg["lvef"], (255, 215, 60)),
    )
    iy, item_h, item_sw = ry + 48.0 * ui_sc, (rh - 56.0 * ui_sc) / len(items), max(0.5, 1.0 * ui_sc)
    tit_sz, val_sz = max(6, int(round(9 * ui_sc))), max(6, int(round(10 * ui_sc)))
    for tit, val, col in items:
        row_h = item_h - 6.0 * ui_sc
        surface.draw_rect((rx + 12.0 * ui_sc, iy, rw - 24.0 * ui_sc, row_h), fill=(16, 24, 36), stroke=(28, 44, 65), stroke_width=item_sw, radius=4.0 * ui_sc, alpha=alpha)
        surface.draw_circle((rx + 26.0 * ui_sc, iy + row_h * 0.34), 3.5 * ui_sc, fill=col, alpha=alpha)
        surface.draw_text(tit, (rx + 36.0 * ui_sc, iy + row_h * 0.34), size=tit_sz, bold=True, color=(140, 170, 205), anchor="midleft", alpha=alpha)
        surface.draw_text(val, (rx + 36.0 * ui_sc, iy + row_h * 0.72), size=val_sz, bold=True, color=col, anchor="midleft", alpha=alpha)
        iy += item_h
