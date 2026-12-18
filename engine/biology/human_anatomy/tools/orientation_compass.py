"""
Radiological 3D Patient Orientation Compass (S, I, A, P, L, R).
Part of the Medical Visualization Subsystem in engine.biology.human_anatomy.tools
"""

from typing import Optional, Tuple
import numpy as np

from engine.core.surface import Surface
from engine.core.rect import canvas_ui_scale

__all__ = ["PATIENT_SPACE_AXES", "draw_orientation_compass"]

# Canonical patient-space axes matching BodyParts3D R_CANONICAL:
#   +X = Patient Left (L), -X = Patient Right (R)
#   +Y = Superior (S),     -Y = Inferior (I)
#   +Z = Anterior (A),     -Z = Posterior (P)
PATIENT_SPACE_AXES = (
    (np.array([0.0, 1.0, 0.0], dtype=np.float32), "S", (80, 220, 120)),
    (np.array([0.0, -1.0, 0.0], dtype=np.float32), "I", (60, 160, 90)),
    (np.array([0.0, 0.0, 1.0], dtype=np.float32), "A", (80, 180, 255)),
    (np.array([0.0, 0.0, -1.0], dtype=np.float32), "P", (60, 120, 200)),
    (np.array([1.0, 0.0, 0.0], dtype=np.float32), "L", (255, 120, 80)),
    (np.array([-1.0, 0.0, 0.0], dtype=np.float32), "R", (200, 90, 60)),
)


def draw_orientation_compass(
    surface: Surface,
    origin: Tuple[float, float],
    rot_matrix: np.ndarray,
    size: float = 38.0,
    alpha: float = 1.0,
    view_matrix: Optional[np.ndarray] = None,
) -> None:
    """
    Renders a medical radiological 3D orientation indicator with S, I, A, P, L, R axes.

    Patient-space convention: S (+Y), I (-Y), A (+Z), P (-Z), L (+X), R (-X).
    When ``view_matrix`` is provided, axes are transformed through ``view_matrix[:3, :3] @ rot_matrix[:3, :3]``
    so screen X/Y/depth always match the active 3D camera.
    """
    if alpha <= 0.01:
        return
    rot3 = rot_matrix[:3, :3]
    cam_rot = (view_matrix[:3, :3] @ rot3) if view_matrix is not None else rot3
    projected = []
    for vec, label, col in PATIENT_SPACE_AXES:
        rotated = cam_rot @ vec
        # In OpenGL camera view space: +X is screen right, +Y is screen up, +Z points toward viewer.
        projected.append((float(rotated[2]), origin[0] + float(rotated[0]) * size, origin[1] - float(rotated[1]) * size, label, col))
    projected.sort(key=lambda item: item[0])

    ui_sc = canvas_ui_scale(surface.canvas)
    bg_pad = size * 1.72
    surface.draw_rect(
        (origin[0] - bg_pad, origin[1] - bg_pad, bg_pad * 2, bg_pad * 2),
        fill=(10, 14, 22),
        stroke=(40, 60, 90),
        stroke_width=max(0.6, 1.0 * ui_sc),
        radius=8.0 * ui_sc,
        alpha=0.85 * alpha,
    )
    lbl_size = max(6, int(round(9 * ui_sc)))
    surface.draw_text("ORIENTATION", (origin[0], origin[1] - bg_pad + 6.0 * ui_sc), size=lbl_size, color=(140, 170, 210), anchor="center", alpha=alpha)
    surface.draw_circle(origin, 3.0 * ui_sc, fill=(100, 140, 180), alpha=0.9 * alpha)

    for sz, sx, sy, label, col in projected:
        is_front = sz >= 0.0
        line_alpha = (0.95 if is_front else 0.45) * alpha
        surface.draw_line(col, origin, (sx, sy), width=max(0.75, (2.0 if is_front else 1.2) * ui_sc), alpha=line_alpha)
        surface.draw_circle((sx, sy), (6.5 if is_front else 5.0) * ui_sc, fill=col, alpha=line_alpha)
        surface.draw_text(label, (sx, sy), size=max(6, int(round(8 * ui_sc))), bold=True, color=(255, 255, 255) if is_front else (210, 210, 210), anchor="center", alpha=line_alpha)
