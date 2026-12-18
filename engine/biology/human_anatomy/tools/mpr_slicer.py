"""
Hospital & Doctor Grade Multi-Planar Reconstruction (MPR) Slicing Engine.
Part of the Medical Visualization Subsystem in engine.biology.human_anatomy.tools
"""

from typing import Optional, Tuple, Dict, Any
import numpy as np

from engine.core.surface import Surface
from engine.core.rect import canvas_ui_scale

__all__ = [
    "apply_mpr_clipping",
    "draw_mpr_slice_plane_indicator",
    "mpr_slice_clip_color",
    "mpr_slice_to_clip_plane",
]


def mpr_slice_to_clip_plane(mpr_slice: Optional[Dict[str, Any]]) -> Optional[Tuple[float, float, float, float]]:
    """Converts an MPR slice dict into a local-space clip plane ``(nx, ny, nz, offset)``."""
    if not mpr_slice:
        return None
    plane = str(mpr_slice.get("plane", "axial")).lower()
    offset = float(mpr_slice.get("offset", 0.0))
    sign = -1.0 if bool(mpr_slice.get("invert", False)) else 1.0
    if plane in ("axial", "transverse", "y"):
        return (0.0, sign, 0.0, sign * offset)
    if plane in ("sagittal", "lateral", "x"):
        return (sign, 0.0, 0.0, sign * offset)
    if plane in ("coronal", "frontal", "z"):
        return (0.0, 0.0, sign, sign * offset)
    return None


def mpr_slice_clip_color(mpr_slice: Optional[Dict[str, Any]]) -> Tuple[float, float, float]:
    """Returns normalized RGB surgical cutline tint matching the active MPR plane."""
    if not mpr_slice:
        return (0.28, 0.78, 1.0)
    plane = str(mpr_slice.get("plane", "axial")).lower()
    if plane in ("sagittal", "lateral", "x"):
        return (1.0, 0.55, 0.35)
    if plane in ("coronal", "frontal", "z"):
        return (0.55, 0.86, 0.39)
    return (0.28, 0.78, 1.0)


def apply_mpr_clipping(
    verts: np.ndarray,
    faces: np.ndarray,
    mpr_slice: Dict[str, Any],
) -> Optional[np.ndarray]:
    """
    Clips triangle mesh faces against a Multi-Planar Reconstruction (MPR) plane.
    
    Args:
        verts: (N, 3) float32 mesh vertices in patient coordinate space.
        faces: (M, 3) uint32 triangle indices.
        mpr_slice: Dictionary specifying:
            - 'plane': 'axial' (XZ / Y-normal), 'sagittal' (YZ / X-normal), or 'coronal' (XY / Z-normal).
            - 'offset': float offset along the slice axis in engine units (default: 0.0).
            - 'invert': bool, whether to invert cut direction (default: False).
            
    Returns:
        Filtered faces array of triangles that lie entirely on the visible side of the cut plane.
    """
    if not mpr_slice or faces is None:
        return None

    plane = str(mpr_slice.get("plane", "axial")).lower()
    offset = float(mpr_slice.get("offset", 0.0))
    invert = bool(mpr_slice.get("invert", False))

    if plane in ("axial", "transverse", "y"):
        # Axial plane cuts along vertical Y axis in model space
        axis_coord = verts[:, 1]
    elif plane in ("sagittal", "lateral", "x"):
        # Sagittal plane cuts along medial-lateral X axis
        axis_coord = verts[:, 0]
    elif plane in ("coronal", "frontal", "z"):
        # Coronal plane cuts along anterior-posterior Z axis
        axis_coord = verts[:, 2]
    else:
        return None

    if not invert:
        visible_mask = axis_coord <= offset
    else:
        visible_mask = axis_coord >= offset

    f_vis = visible_mask[faces[:, 0]] & visible_mask[faces[:, 1]] & visible_mask[faces[:, 2]]
    clipped_faces = faces[f_vis]
    return clipped_faces


def draw_mpr_slice_plane_indicator(
    surface: Surface,
    plane: str,
    offset_mm: float,
    center: Tuple[float, float],
    size: float = 300.0,
    alpha: float = 1.0,
    mm_per_unit: float = 1.0,
) -> None:
    """
    Renders an illuminated diagnostic 2D indicator overlay representing the active MPR cut plane.
    
    Args:
        surface: Surface canvas.
        plane: 'axial', 'sagittal', or 'coronal'.
        offset_mm: Slice offset in engine units (multiplied by ``mm_per_unit`` for physical mm readout).
        center: (x, y) center of the viewport.
        size: Viewport dimension.
        alpha: Master opacity multiplier.
        mm_per_unit: Physical millimeters per engine coordinate unit.
    """
    if alpha <= 0.01:
        return

    cx, cy = center
    plane_lower = plane.lower()
    phys_mm = float(offset_mm) * max(1e-6, float(mm_per_unit))

    if plane_lower in ("axial", "transverse", "y"):
        plane_title = "AXIAL (TRANSVERSE) CUT"
        axis_desc = "Superior-Inferior Axis (Y)"
        accent_col = (70, 200, 255)
    elif plane_lower in ("sagittal", "lateral", "x"):
        plane_title = "SAGITTAL CUT"
        axis_desc = "Medial-Lateral Axis (X)"
        accent_col = (255, 140, 90)
    else:
        plane_title = "CORONAL (FRONTAL) CUT"
        axis_desc = "Anterior-Posterior Axis (Z)"
        accent_col = (140, 220, 100)

    ui_sc = canvas_ui_scale(surface.canvas)
    use_um = (0.0 < abs(phys_mm) < 1.0) or (mm_per_unit < 0.05 and abs(phys_mm) < 1.0)
    phys_lbl = f"{phys_mm * 1000.0:+.1f} µm" if use_um else f"{phys_mm:+.1f} mm"
    sub_text = f"{axis_desc}  |  {phys_lbl}"

    # Indicator badge in lower-left of viewport
    bx = cx - size * 0.46
    by = cy + size * 0.38
    bw = max(190.0, len(sub_text) * 5.6 + 32.0) * ui_sc
    bh = 40.0 * ui_sc

    surface.draw_rect(
        (bx, by, bw, bh),
        fill=(14, 20, 30),
        stroke=(35, 55, 82),
        stroke_width=max(0.6, 1.0 * ui_sc),
        radius=5.0 * ui_sc,
        alpha=0.90 * alpha,
    )
    surface.draw_circle((bx + 14.0 * ui_sc, by + 12.0 * ui_sc), 3.5 * ui_sc, fill=accent_col, alpha=alpha)
    surface.draw_text(plane_title, (bx + 24.0 * ui_sc, by + 6.0 * ui_sc), size=max(6, int(round(9 * ui_sc))), bold=True, color=(240, 245, 255), alpha=alpha)
    surface.draw_text(sub_text, (bx + 24.0 * ui_sc, by + 21.0 * ui_sc), size=max(6, int(round(8 * ui_sc))), color=(140, 170, 205), alpha=0.85 * alpha)
