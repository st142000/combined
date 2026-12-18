"""
DICOM Physical Calibration Graticule (Millimeter Reference Ruler).
Part of the Medical Visualization Subsystem in engine.biology.human_anatomy.tools
"""

from typing import Tuple

from engine.core.surface import Surface
from engine.core.rect import canvas_ui_scale

__all__ = ["draw_dicom_graticule"]


def draw_dicom_graticule(
    surface: Surface,
    origin: Tuple[float, float],
    length_px: float = 160.0,
    calibrated_mm: float = 100.0,
    orientation: str = "vertical",
    alpha: float = 1.0,
) -> None:
    """
    Renders a true DICOM physical calibration scale ruler with 10mm major/minor subdivisions.
    
    Args:
        surface: Surface canvas.
        origin: (x, y) starting point of ruler.
        length_px: Screen pixel length.
        calibrated_mm: Corresponding physical millimeter distance.
        orientation: 'vertical' or 'horizontal'.
        alpha: Master opacity multiplier.
    """
    if alpha <= 0.01:
        return

    ox, oy = origin
    ui_sc = canvas_ui_scale(surface.canvas)
    spine_sw = max(0.75, 1.5 * ui_sc)
    tick_sw = max(0.6, 1.2 * ui_sc)
    mm_size = max(6, int(round(9 * ui_sc)))
    lbl_size = max(5, int(round(8 * ui_sc)))
    scale_lbl = (
        f"{int(round(calibrated_mm * 1000.0))} µm"
        if calibrated_mm < 1.0
        else (f"{calibrated_mm:g} mm" if calibrated_mm < 10.0 else f"{int(round(calibrated_mm))} mm")
    )

    if orientation.lower().startswith("h"):
        # Horizontal scale bar
        surface.draw_line((70, 100, 140), (ox, oy), (ox + length_px, oy), width=spine_sw, alpha=0.8 * alpha)
        n_ticks = 10
        step = length_px / float(n_ticks)
        for i in range(n_ticks + 1):
            cx = ox + i * step
            h = (12.0 if (i == 0 or i == n_ticks or i == 5) else 6.0) * ui_sc
            col = (180, 210, 240) if (i == 0 or i == n_ticks) else (100, 130, 170)
            surface.draw_line(col, (cx, oy), (cx, oy - h), width=tick_sw, alpha=0.85 * alpha)
        surface.draw_text(scale_lbl, (ox + length_px * 0.5 - 16.0 * ui_sc, oy + 16.0 * ui_sc), size=mm_size, color=(160, 190, 220), alpha=alpha)
        surface.draw_text("DICOM SCALE", (ox + length_px * 0.5 - 24.0 * ui_sc, oy + 28.0 * ui_sc), size=lbl_size, color=(100, 130, 160), alpha=0.75 * alpha)
    else:
        # Vertical scale bar (standard radiological spine)
        surface.draw_line((70, 100, 140), (ox, oy), (ox, oy + length_px), width=spine_sw, alpha=0.8 * alpha)
        n_ticks = 10
        step = length_px / float(n_ticks)
        for i in range(n_ticks + 1):
            cy = oy + i * step
            w = (12.0 if (i == 0 or i == n_ticks or i == 5) else 6.0) * ui_sc
            col = (180, 210, 240) if (i == 0 or i == n_ticks) else (100, 130, 170)
            surface.draw_line(col, (ox, cy), (ox + w, cy), width=tick_sw, alpha=0.85 * alpha)
        surface.draw_text(scale_lbl, (ox + 16.0 * ui_sc, oy + length_px * 0.5 + 4.0 * ui_sc), size=mm_size, color=(160, 190, 220), alpha=alpha)
        surface.draw_text("DICOM SCALE", (ox + 16.0 * ui_sc, oy + length_px * 0.5 + 16.0 * ui_sc), size=lbl_size, color=(100, 130, 160), alpha=0.75 * alpha)
