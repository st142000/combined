"""
3D Procedural Humanoid Character Subpackage (`engine.characters.three_d`).

Contains the watertight Catmull-Clark humanoid manifold builder, canonical bare
3D body, studio 3D head/eyes/ears/brows, unified 3D hair, layered XPBD garments,
connected 3D legs/shoes, Dual-Quaternion Skinning (DQS) kernels, and ModernGL
studio renderer — cleanly separated from `engine.characters.two_d`.
"""

from .character import (
    Character3D,
    DeformedCharacter3D,
)
from .body import (
    BareBodyData,
    build_bare_anatomical_body,
    deform_bare_body_3d,
)
from .cloth_solver import deform_layered_garment_3d
from .garment import (
    GarmentShellData,
    build_garment_shell,
)
from .hair import (
    Hair3DData,
    build_anatomical_hair_3d,
    build_hair_3d_normal_map,
    build_hair_3d_strand_data_map,
    deform_hair_3d,
    draw_hair_3d_atlas,
)
from .head import (
    Head3DData,
    HeadLandmarkSpecs,
    build_anatomical_head_3d,
    build_head_3d_normal_map,
    build_head_3d_roughness_map,
    compute_head_landmark_specs,
    deform_head_3d,
    deform_head_3d_ears,
    deform_head_3d_eye_accessories,
    draw_eyeball_3d_atlas,
    draw_eyebrow_3d_atlas,
    draw_head_3d_atlas,
)
from .head_asset import (
    CANONICAL_MORPH_KEYS,
    load_studio_head_skin_npz,
    resolve_head_asset_path,
    resolve_head_morph_weights,
    save_studio_head_npz,
)
from .legs import (
    ConnectedLegsData,
    build_connected_legs,
    deform_connected_legs,
    draw_legs_3d_atlas,
)
from .manifold import (
    BONE_INDEX,
    BONE_NAMES,
    BONE_PARENT_IDS,
    BONE_PARENTS,
    BONE_TOPO_ORDER,
    NUM_BONES,
    ConnectedTorsoArmsData,
    SkeletonRestPose,
    WatertightHumanoidData,
    build_connected_torso_arms,
    build_watertight_humanoid,
)
from .pose import (
    SkeletonPose3D,
    axis_angle_to_quat,
    euler_xyz_to_quat,
    evaluate_skeleton_pose_3d,
    evaluate_skeleton_pose_3d_world,
    extract_pose_3d_from_rig,
    normalize_quat,
    quat_conj,
    quat_mul,
    quat_rotate_vec,
    slerp_quat,
    swing_twist_decompose,
)
from .renderer import draw_character_3d
from .skinning import (
    compute_normals_numba,
    evaluate_pose_dq_3d,
    evaluate_pose_dq_3d_ex,
    skin_dqs_numba,
)

__all__ = [
    # Skeleton & Manifold
    "BONE_INDEX",
    "BONE_NAMES",
    "BONE_PARENTS",
    "BONE_PARENT_IDS",
    "BONE_TOPO_ORDER",
    "NUM_BONES",
    "ConnectedTorsoArmsData",
    "SkeletonRestPose",
    "WatertightHumanoidData",
    "build_connected_torso_arms",
    "build_watertight_humanoid",
    # Bare Body & Skinning
    "BareBodyData",
    "build_bare_anatomical_body",
    "deform_bare_body_3d",
    "compute_normals_numba",
    "evaluate_pose_dq_3d",
    "evaluate_pose_dq_3d_ex",
    "skin_dqs_numba",
    # 3D Head, Eyes, Ears & Assets
    "Head3DData",
    "HeadLandmarkSpecs",
    "compute_head_landmark_specs",
    "build_anatomical_head_3d",
    "deform_head_3d",
    "deform_head_3d_ears",
    "deform_head_3d_eye_accessories",
    "draw_head_3d_atlas",
    "draw_eyeball_3d_atlas",
    "draw_eyebrow_3d_atlas",
    "build_head_3d_normal_map",
    "build_head_3d_roughness_map",
    "CANONICAL_MORPH_KEYS",
    "resolve_head_asset_path",
    "resolve_head_morph_weights",
    "save_studio_head_npz",
    "load_studio_head_skin_npz",
    # 3D Hair
    "Hair3DData",
    "build_anatomical_hair_3d",
    "deform_hair_3d",
    "draw_hair_3d_atlas",
    "build_hair_3d_normal_map",
    "build_hair_3d_strand_data_map",
    # 3D Layered Garments & Cloth
    "GarmentShellData",
    "build_garment_shell",
    "deform_layered_garment_3d",
    # 3D Legs & Shoes
    "ConnectedLegsData",
    "build_connected_legs",
    "deform_connected_legs",
    "draw_legs_3d_atlas",
    # Standalone 3D Character & 60-Bone Locomotion Pose
    "Character3D",
    "DeformedCharacter3D",
    "SkeletonPose3D",
    "evaluate_skeleton_pose_3d",
    "evaluate_skeleton_pose_3d_world",
    "extract_pose_3d_from_rig",
    "normalize_quat",
    "quat_mul",
    "quat_conj",
    "quat_rotate_vec",
    "axis_angle_to_quat",
    "euler_xyz_to_quat",
    "slerp_quat",
    "swing_twist_decompose",
    # 3D Renderer
    "draw_character_3d",
]
