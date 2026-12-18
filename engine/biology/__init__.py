"""
Biology & Medical Visualization Subsystem (100% 3D Medical Grade).
Canonical location: engine.biology

Comprehensive engine suite for biological science, clinical human anatomy,
and hospital-grade surgical planning visualizations:
  • human_anatomy: 3D patient CT/MRI organs, continuous full body skeleton & organs,
    hands/10 fingers, feet/10 toes, and multi-system medical atlas.
  • human_anatomy.tools: Diagnostic & surgical tools for doctors and hospitals
    (Multi-Planar Reconstruction [MPR], 3D Euclidean calipers, DICOM physical
    graticules, radiological orientation compass, ICU vitals HUD, clinical landmarks).
  • human_anatomy.systems: Modular cardiovascular, neurology, and electrophysiology engines.
  • pathology: Clinical disease modeling (coronary artery disease, acute myocardial infarction).
"""

from . import human_anatomy
from . import pathology

# Re-export core human anatomy, pathology, and clinical tools directly at engine.biology
from .pathology import (
    CAD_STAGES,
    draw_coronary_artery_cross_section,
    draw_pathological_ecg,
    draw_clinical_biomarkers_card,
)
from .human_anatomy import (
    # Articulated Scene Graph & Callable Body Parts
    AnatomicalPart,
    AnatomicalSystem,
    HumanBodyAtlas,
    # 3D Medical Scan Rendering (32-bit hardware depth buffer)
    AnatomicalOrgan3D,
    draw_3d_anatomical_organ,
    draw_3d_anatomical_heart,
    draw_3d_anatomical_brain,
    draw_3d_anatomical_skull,
    draw_3d_anatomical_skeleton,
    draw_3d_anatomical_lungs,
    draw_3d_anatomical_abdomen,
    draw_3d_anatomical_kidneys,
    draw_3d_anatomical_full_body,
    # Mesh Loading & Assembly
    load_clinical_asset,
    get_available_clinical_organs,
    get_organ_metadata,
    get_anatomy_attribution,
    get_full_anatomy_structure_specs,
    get_standalone_organ_specs,
    compile_anatomical_mesh,
    build_connected_skeleton,
    build_connected_full_body,
    build_standalone_organ,
    build_all_clinical_assets,
    HRA_ORGAN_PACKS,
    build_all_hra_assets,
    build_hra_organ,
    get_hra_pack_specs,
    load_hra_crosswalk,
    parse_hra_manifest,
    # Hospital & Doctor Diagnostic Tools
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
    # Physiological Signals & Electrophysiology
    compute_cardiac_phase,
    draw_ecg_strip,
    draw_action_potential_curve,
    # Imaging Modes
    draw_biometrics_hud,
    draw_xray_viewer,
)

__all__ = [
    "human_anatomy",
    "pathology",
    # Clinical Pathology & Disease
    "CAD_STAGES",
    "draw_coronary_artery_cross_section",
    "draw_pathological_ecg",
    "draw_clinical_biomarkers_card",
    # Articulated Scene Graph & Callable Body Parts
    "AnatomicalPart",
    "AnatomicalSystem",
    "HumanBodyAtlas",
    # 3D Clinical Anatomy (100% 3D Hardware Rendered)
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
    # Assets & Compilation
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
    # Hospital Tools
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
    # Physiological Signals
    "compute_cardiac_phase",
    "draw_ecg_strip",
    "draw_action_potential_curve",
    # Imaging
    "draw_biometrics_hud",
    "draw_xray_viewer",
]
