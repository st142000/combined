"""
Hospital & Doctor Grade Medical Visualization Tools Subsystem.
Canonical location: engine.biology.human_anatomy.tools
"""

from .mpr_slicer import (
    apply_mpr_clipping,
    draw_mpr_slice_plane_indicator,
    mpr_slice_clip_color,
    mpr_slice_to_clip_plane,
)

from .calipers_3d import (
    project_point_3d,
    draw_calipers_3d,
)

from .dicom_graticule import (
    draw_dicom_graticule,
)

from .orientation_compass import (
    draw_orientation_compass,
)

from .clinical_landmarks import (
    CLINICAL_LANDMARKS,
    draw_clinical_landmarks,
)

from .icu_telemetry import (
    draw_icu_telemetry_hud,
)

from .attribution import (
    draw_anatomy_attribution,
)

__all__ = [
    # Multi-Planar Reconstruction Slicing
    "apply_mpr_clipping",
    "draw_mpr_slice_plane_indicator",
    "mpr_slice_clip_color",
    "mpr_slice_to_clip_plane",
    # 3D Euclidean Calipers
    "project_point_3d",
    "draw_calipers_3d",
    # Physical Calibration Graticule
    "draw_dicom_graticule",
    # Radiological Orientation Compass
    "draw_orientation_compass",
    # Clinical Landmarks & Leader Pins
    "CLINICAL_LANDMARKS",
    "draw_clinical_landmarks",
    # ICU Telemetry & ECG Monitor
    "draw_icu_telemetry_hud",
    # CC BY 4.0 Attribution
    "draw_anatomy_attribution",
]
