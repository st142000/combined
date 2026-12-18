"""
Hospital & Doctor Grade 3D Euclidean Calipers & Biometric Dimension Measurement.
Part of the Medical Visualization Subsystem in engine.biology.human_anatomy.tools
"""

from typing import Optional, Tuple
import numpy as np

from engine.core.surface import Surface
from engine.core.rect import canvas_ui_scale

__all__ = ["draw_calipers_3d", "project_point_3d"]


def project_point_3d(
    p3d: Tuple[float, float, float],
    model_mat: np.ndarray,
    view_mat: np.ndarray,
    proj_mat: np.ndarray,
    viewport_w: float,
    viewport_h: float,
    center: Tuple[float, float],
) -> Optional[Tuple[float, float, float]]:
    """Projects a 3D world coordinate to 2D screen pixels."""
    v = np.array([p3d[0], p3d[1], p3d[2], 1.0], dtype=np.float32)
    world_p = model_mat @ v
    mvp = proj_mat @ view_mat @ world_p
    w = mvp[3]
    if w <= 1e-4:
        return None
    ndc_x, ndc_y, ndc_z = mvp[0] / w, mvp[1] / w, mvp[2] / w
    if abs(ndc_x) > 1.8 or abs(ndc_y) > 1.8:
        return None
    sx = center[0] + ndc_x * (viewport_w * 0.5)
    # GL3DCamera.get_projection_matrix() sets proj_mat[1, 1] < 0, so +ndc_y already maps downward on screen.
    sy = center[1] + ndc_y * (viewport_h * 0.5)
    return (float(sx), float(sy), float(ndc_z))


def _draw_caliper_badge(
    surface: Surface,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    dist_mm: float,
    label: Optional[str],
    color: Tuple[int, int, int],
    ui_sc: float,
    alpha: float,
) -> None:
    """Draws the midpoint physical millimeter distance readout badge."""
    mid_x = (p1[0] + p2[0]) * 0.5
    mid_y = (p1[1] + p2[1]) * 0.5 - 14.0 * ui_sc
    dist_str = f"{dist_mm * 1000.0:.1f} µm" if dist_mm < 1.0 else f"{dist_mm:.1f} mm"
    readout_text = f"{label}: {dist_str}" if label else dist_str
    badge_w = max(76.0, len(readout_text) * 7.5 + 16.0) * ui_sc
    badge_h = 22.0 * ui_sc
    surface.draw_rect(
        (mid_x - badge_w * 0.5, mid_y - badge_h * 0.5, badge_w, badge_h),
        fill=(14, 18, 26),
        stroke=color,
        stroke_width=max(0.6, 1.0 * ui_sc),
        radius=4.0 * ui_sc,
        alpha=0.94 * alpha,
    )
    surface.draw_text(
        readout_text,
        (mid_x - badge_w * 0.5 + 8.0 * ui_sc, mid_y),
        size=max(6, int(round(10 * ui_sc))),
        bold=True,
        color=color,
        anchor="midleft",
        alpha=alpha,
    )


def draw_calipers_3d(
    surface: Surface,
    pt_a: Tuple[float, float, float],
    pt_b: Tuple[float, float, float],
    model_mat: np.ndarray,
    view_mat: np.ndarray,
    proj_mat: np.ndarray,
    viewport_dim: float,
    center: Tuple[float, float],
    label: Optional[str] = None,
    color: Tuple[int, int, int] = (255, 215, 60),
    alpha: float = 1.0,
    mm_per_unit: float = 1.0,
) -> Optional[float]:
    """Renders Euclidean millimeter calipers between two 3D anatomical points and returns physical distance in mm."""
    if alpha <= 0.01:
        return None
    proj_a = project_point_3d(pt_a, model_mat, view_mat, proj_mat, viewport_dim, viewport_dim, center)
    proj_b = project_point_3d(pt_b, model_mat, view_mat, proj_mat, viewport_dim, viewport_dim, center)
    if proj_a is None or proj_b is None:
        return None

    p1, p2 = (proj_a[0], proj_a[1]), (proj_b[0], proj_b[1])
    dist_units = float(np.linalg.norm(np.array(pt_a, dtype=np.float64) - np.array(pt_b, dtype=np.float64)))
    dist_mm = dist_units * max(1e-6, float(mm_per_unit))
    ui_sc = canvas_ui_scale(surface.canvas)

    surface.draw_line(color, p1, p2, width=max(0.75, 1.5 * ui_sc), alpha=0.9 * alpha)
    for pt in (p1, p2):
        surface.draw_circle(pt, 3.5 * ui_sc, fill=color, alpha=alpha)
        surface.draw_circle(pt, 6.0 * ui_sc, stroke=color, stroke_width=max(0.6, 1.0 * ui_sc), alpha=0.6 * alpha)
    _draw_caliper_badge(surface, p1, p2, dist_mm, label, color, ui_sc, alpha)
    return dist_mm
