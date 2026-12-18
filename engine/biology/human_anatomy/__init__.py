"""
Human Anatomy & Clinical Medical Subsystem (100% 3D Medical Grade).
Canonical location: engine.biology.human_anatomy

Provides hospital-grade ModernGL 3D patient CT/MRI medical scan rendering,
specialized surgical & diagnostic tools (MPR slicing, 3D calipers, DICOM graticules,
radiological orientation compass, ICU vitals HUD), and clinical 3D full body atlas.
"""

from .loader import (
    load_clinical_asset,
    get_available_clinical_organs,
    get_organ_metadata,
    get_anatomy_attribution,
)

from .builder import (
    get_full_anatomy_structure_specs,
    get_standalone_organ_specs,
    compile_anatomical_mesh,
    build_connected_skeleton,
    build_connected_full_body,
    build_standalone_organ,
    build_all_clinical_assets,
)

from .hra_builder import (
    HRA_ORGAN_PACKS,
    build_all_hra_assets,
    build_hra_organ,
    get_hra_pack_specs,
    load_hra_crosswalk,
    parse_hra_manifest,
)

from ._three_d_helpers import (
    draw_3d_anatomical_organ,
    draw_3d_anatomical_heart,
    draw_3d_anatomical_brain,
    draw_3d_anatomical_skull,
    draw_3d_anatomical_skeleton,
    draw_3d_anatomical_lungs,
    draw_3d_anatomical_abdomen,
    draw_3d_anatomical_kidneys,
    draw_3d_anatomical_full_body,
)
from ._three_d_organ import AnatomicalOrgan3D

from .tools import (
    apply_mpr_clipping,
    draw_mpr_slice_plane_indicator,
    draw_calipers_3d,
    draw_dicom_graticule,
    draw_orientation_compass,
    draw_clinical_landmarks,
    CLINICAL_LANDMARKS,
    draw_icu_telemetry_hud,
    draw_anatomy_attribution,
    project_point_3d,
)

from .systems import (
    compute_cardiac_phase,
    draw_ecg_strip,
    draw_action_potential_curve,
)

from .modes import (
    draw_biometrics_hud,
    draw_xray_viewer,
)

from .body import (
    AnatomicalPart,
    AnatomicalSystem,
    HumanBodyAtlas,
)

__all__ = [
    # Articulated Scene Graph & Callable Body Parts
    "AnatomicalPart",
    "AnatomicalSystem",
    "HumanBodyAtlas",
    # 3D Clinical Anatomy (ModernGL Hardware Depth-Buffered)
    "AnatomicalOrgan3D",
    "draw_3d_anatomical_organ",
    "draw_3d_anatomical_heart",
    "draw_3d_anatomical_brain",
    "draw_3d_anatomical_skull",
    "draw_3d_anatomical_skeleton",
    "draw_3d_anatomical_lungs",
    "draw_3d_anatomical_abdomen",
    "draw_3d_anatomical_kidneys",
    "draw_3d_anatomical_full_body",
    # Clinical Anatomy Mesh Loading & Assembly
    "load_clinical_asset",
    "get_available_clinical_organs",
    "get_organ_metadata",
    "get_anatomy_attribution",
    "get_full_anatomy_structure_specs",
    "get_standalone_organ_specs",
    "compile_anatomical_mesh",
    "build_connected_skeleton",
    "build_connected_full_body",
    "build_standalone_organ",
    "build_all_clinical_assets",
    "HRA_ORGAN_PACKS",
    "build_all_hra_assets",
    "build_hra_organ",
    "get_hra_pack_specs",
    "load_hra_crosswalk",
    "parse_hra_manifest",
    # Hospital & Diagnostic Tools
    "apply_mpr_clipping",
    "draw_mpr_slice_plane_indicator",
    "draw_calipers_3d",
    "draw_dicom_graticule",
    "draw_orientation_compass",
    "draw_clinical_landmarks",
    "CLINICAL_LANDMARKS",
    "draw_icu_telemetry_hud",
    "draw_anatomy_attribution",
    "project_point_3d",
    # Electrophysiology & Physiological Signals
    "compute_cardiac_phase",
    "draw_ecg_strip",
    "draw_action_potential_curve",
    # Clinical Imaging Modes
    "draw_biometrics_hud",
    "draw_xray_viewer",
]
