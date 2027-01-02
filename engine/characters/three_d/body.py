"""
Canonical Bare Anatomical 3D Human Body (`_body_3d.py`) — Phase 1 v2 (Flawless Studio Anatomy).

Mathematically decoupled bare human body built from first principles:
- Watertight 16-gon anatomically sculpted torso (natural chest-to-waist V-taper, subtle sagittal
  thoracic/lumbar S-curve, clean pelvic tuck inside trousers with zero waistline z-fighting).
- True integrated 3D neck & concave sternocleidomastoid/trapezius transition locked 1:1 to
  `get_neck_specs()` and the 2.5D head jawline (zero 2D/3D neck seam across all yaws).
- Balanced 22-degree high A-pose with a true spherical deltoid cap around the glenohumeral pivot,
  tightly localized discrete harmonic weights (`L W = 0`), and a dedicated pivot-centered spherical
  SLERP shoulder + Bishop-frame circular-arc elbow kernel (`deform_bare_body_numba`).
- Symmetric 14-quad strictly convex `12 -> 8` distal forearm reduction plugging seamlessly into
  `_append_sculpted_3d_hand` with calibrated `1.0` base hand AO (zero dark-hand wrist seam).
- Analytical Body SDF Proxy (torso ellipsoid + tapered limb capsules) ready for Phase-2 cloth shells.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from engine.utils.jit import jit_fast

from .manifold import (
    BONE_INDEX,
    UV_HYB_ARM_L,
    UV_HYB_ARM_R,
    UV_HYB_TORSO_B,
    UV_HYB_TORSO_F,
    SkeletonRestPose,
    WatertightHumanoidData,
    _QuadCageBuilder,
    _append_sculpted_3d_hand,
    _arm_ring_frame,
    _forearm_pronation_frame,
    _hand_ring_frame,
    _compile_quad_manifold_data,
    _compute_hand_ref_radius,
    _compute_rest_skeleton,
    _compute_torso_profile_envelope,
    _resolve_3d_arm_muscle,
    _subdivide_catmull_clark,
    _torso_weights_at_y,
    compute_neck_z_center,
    compute_torso_depth_base,
    sync_auxiliary_rest_bones,
)
from .._anatomy_specs import _get_shoulder_specs, get_neck_specs
from .anatomy_tissue import (
    BodyTissueData,
    TissueDynamicsState,
    apply_fascia_skin_slide_numba,
    apply_ribcage_breathing_numba,
    apply_scapula_and_torso_muscle_psd_numba,
    precompute_body_tissue_data,
    step_soft_tissue_dynamics_numba,
)
from .cor_skinning import (
    apply_csr_stencil_numba,
    apply_elbow_bisector_contact_numba,
    apply_fine_detail_residual_numba,
    apply_hip_upocket_cushion_numba,
    apply_leg_anatomy_numba,
    apply_shoulder_ball_socket_numba,
    build_catmull_clark_limit_stencil_csr,
    build_manifold_cc_stencil_csr,
    compose_csr_stencils,
    precompute_cor_pivots,
    skin_cor_numba,
)
from .delta_mush import (
    DeltaMushData,
    _laplacian_smooth_sparse_numba,
    apply_delta_mush_numba,
    build_body_delta_mush_weights,
    precompute_delta_mush,
    relax_concave_joint_creases_numba,
    relax_sharp_joint_creases_numba,
)
from .anatomy_profile import (
    AnatomicalProfileSpline,
    build_anatomical_profile_spline,
    eval_posterior_glute_relief,
)
from .bone_colliders import (
    BoneColliderData,
    apply_bone_collider_sliding_and_xpbd_skin_numba,
    apply_masked_geodesic_strain_limit_numba,
    build_body_bone_colliders,
    evaluate_live_bone_colliders,
)
from .rbf_psd import (
    RBFPoseSpaceData,
    apply_rbf_psd_rest_numba,
    build_body_rbf_psd_data,
)
from .volumetric_flesh import (
    VolumetricFleshData,
    apply_volumetric_flesh_and_self_collision_numba,
    build_body_volumetric_flesh,
    evaluate_live_volumetric_flesh_anchors,
)
from .nails import Nails3DData, build_nails_3d
from .skinning import (
    compute_normals_numba,
    compute_rest_edge_avg_numba,
    regularize_stressed_normals_numba,
    smooth_compressed_skin_numba,
    _get_cached_arm_vert_lists,
    _q_rot_s,
    _q_slerp_s,
    _quat_from_axis_angle,
    _quat_from_two_vecs,
    _quat_mul,
    _quat_rotate_vec,
    _rigid_delta_to_dq,
    apply_hand_psd_numba,
    enforce_armpit_smooth_numba,
    enforce_axilla_arch_numba,
    enforce_shoulder_arch_numba,
    evaluate_pose_dq_3d_ex,
    skin_dqs_numba,
    taubin_smooth_numba,
)
from ..config import resolve_body_sex, resolve_bust_params
from ..types import BodyType


@dataclass
class BareBodyData:
    """Watertight bare anatomical upper-body manifold, harmonic weights, and analytic SDF proxy."""

    mesh: WatertightHumanoidData
    torso_w_2d: float
    torso_h_2d: float
    arm_end_dist: float
    arm_uv_span_frac: float
    arm_uv_sh_frac: float
    wrist_idx_L: np.ndarray
    forearm_idx_L: np.ndarray
    wrist_idx_R: np.ndarray
    forearm_idx_R: np.ndarray
    tri_mask_base: np.ndarray
    tri_mask_larm_low: np.ndarray
    tri_mask_rarm_low: np.ndarray
    tri_mask_skin: np.ndarray
    nbr_offsets: np.ndarray
    nbr_indices: np.ndarray
    smooth_weights: np.ndarray
    arm_vol_idx: np.ndarray
    arm_vol_side: np.ndarray
    arm_vol_r: np.ndarray
    n_uarm_vol: int
    sh_arch_idx: np.ndarray
    sh_arch_side: np.ndarray
    sh_arch_t: np.ndarray
    sh_arch_w: np.ndarray
    ax_arch_idx: np.ndarray
    ax_arch_side: np.ndarray
    ax_arch_t: np.ndarray
    ax_arch_w: np.ndarray
    armpit_fair_idx: np.ndarray
    armpit_fair_side: np.ndarray
    armpit_fair_pit_w: np.ndarray
    armpit_fair_top_w: np.ndarray
    psd_knuckle_idx: np.ndarray
    psd_knuckle_parent: np.ndarray
    psd_knuckle_bone: np.ndarray
    psd_knuckle_dir: np.ndarray
    psd_knuckle_w: np.ndarray
    psd_crease_idx: np.ndarray
    psd_crease_parent: np.ndarray
    psd_crease_bone: np.ndarray
    psd_crease_dir: np.ndarray
    psd_crease_w: np.ndarray
    psd_thenar_idx: np.ndarray
    psd_thenar_side: np.ndarray
    psd_thenar_dir: np.ndarray
    psd_thenar_w: np.ndarray
    elb_idx: np.ndarray
    elb_side: np.ndarray
    elb_s_rel: np.ndarray
    elb_r: np.ndarray
    arm_mus_idx: np.ndarray
    arm_mus_side: np.ndarray
    arm_mus_part: np.ndarray
    arm_mus_t: np.ndarray
    arm_mus_r: np.ndarray
    arm_muscle_scale: float
    arm_fair_weights: np.ndarray
    arm_elbow_scale: float
    hand_fair_weights: np.ndarray
    hand_ao_vert_idx: np.ndarray
    hand_ao_side: np.ndarray
    hand_ao_digit: np.ndarray
    hand_ao_base: np.ndarray
    hand_ao_flex_bone: np.ndarray
    hand_ao_flex_w: np.ndarray
    # Phase 1/2 Body-First SDF Proxy & Semantic Regions (0=torso/neck, 1=arm_L, 2=arm_R, 3=hand_L, 4=hand_R)
    sdf_torso_radii: np.ndarray
    sdf_torso_center_y: float
    sdf_arm_r: float
    sdf_wrist_r: float
    body_region_id: np.ndarray
    neck_base_y: float = 0.0
    neck_top_y: float = 0.0
    is_bare_body: bool = True
    has_welded_head: bool = False
    tri_mask_head: Optional[np.ndarray] = None
    welded_head_specs: Optional[Any] = None
    mouth_vert_role: Optional[np.ndarray] = None
    facial_harmonic_weights: Optional[np.ndarray] = None
    mouth_seam_vert_idx: Optional[np.ndarray] = None
    mouth_seam_ext_tris: Optional[np.ndarray] = None
    rest_edge_avg: Optional[np.ndarray] = None
    normal_protect_mask: Optional[np.ndarray] = None
    cor_pivots: Optional[np.ndarray] = None
    has_cor: Optional[np.ndarray] = None
    delta_mush: Optional[DeltaMushData] = None
    tissue_data: Optional[BodyTissueData] = None
    elbow_crease_edges: Optional[np.ndarray] = None
    has_welded_legs: bool = False
    hip_smooth_weights: Optional[np.ndarray] = None
    osd_cage: Optional["BareBodyData"] = None
    osd_cage_rest: Optional[np.ndarray] = None
    osd_indptr: Optional[np.ndarray] = None
    osd_indices: Optional[np.ndarray] = None
    osd_data: Optional[np.ndarray] = None
    osd_detail_idx: Optional[np.ndarray] = None
    osd_detail_rest_offsets: Optional[np.ndarray] = None
    rbf_psd: Optional[RBFPoseSpaceData] = None
    bone_colliders: Optional[BoneColliderData] = None
    volumetric_flesh: Optional[VolumetricFleshData] = None
    nails_data: Optional[Nails3DData] = None
    bust_sdf_params: Optional[np.ndarray] = None


def _torso_ring_16_coords(
    y: float,
    hw_x: float,
    td_front: float,
    td_back: float,
    pec: float = 0.0,
    exp_p: float = 2.14,
    z_shift: float = 0.0,
    glute_amp: float = 0.0,
    cleft_amp: float = 0.0,
) -> List[Tuple[float, float, float]]:
    """
    Returns 16-vertex CCW ring (0..15 around +Y) on a smooth anatomical superellipsoid.

    Index layout (100% L/R symmetric):
      0 = front center (0, +z_f), 8 = back center (0, -z_b)
      2..6 = Right (+X) portal span, 10..14 = Left (-X) portal span.
    """
    pts: List[Tuple[float, float, float]] = []
    inv_p = 2.0 / max(1.6, float(exp_p))
    for k in range(16):
        phi = k * (2.0 * math.pi / 16.0)
        s = math.sin(phi)
        c = math.cos(phi)
        rx = math.copysign(abs(s) ** inv_p, s) * hw_x
        td = td_front if c >= 0.0 else td_back
        rz = math.copysign(abs(c) ** inv_p, c) * td
        # Phase 151 Pass A: Guard exact +/-pi/2 lateral stations (`cos(pi/2) ~ +6e-17`) so L/R torso mirrors to 0.0000u!
        if c > 1e-6 and pec > 0.0:
            ang_f = phi if phi <= math.pi else 2.0 * math.pi - phi
            pec_w = math.sin(min(math.pi, ang_f * 2.0))
            rz += td_front * pec * (0.03 + 0.07 * pec_w)
        elif c < -1e-6 and (glute_amp > 1e-5 or cleft_amp > 1e-5):
            rz += eval_posterior_glute_relief(c, abs(s), td_back, glute_amp, cleft_amp)
        pts.append((float(rx), float(y), float(rz + z_shift)))
    return pts


def _apply_studio_upper_torso_sculpt(
    sim_verts: np.ndarray,
    body_region_id: np.ndarray,
    rest: SkeletonRestPose,
    config: Optional[Any],
    sh_x_hyb: float,
    y_sh_top: float,
    y_nk_base: float,
    td_base: float,
) -> np.ndarray:
    """
    Phase 113 Studio-Grade Upper-Torso, Clavicle, Chest & Shoulder Anatomical Micro-Sculpt.

    Adds subtle, Pixar/Disney-grade skeletal & muscular surface landmarks on L1/L2 bare torsos
    while guaranteeing:
      - Exact 0.000000u displacement on the welded 3D head/neck seam (`r == 5` or `y >= y_nk_base - 0.012*th`).
      - Exact 0.000000u displacement below the ribcage (`y <= 0.0`) so waist, pelvis, & glutes stay untouched.
      - Archetype-calibrated subtlety (crisp on `athlete`, balanced on `businessman`, delicate on `woman_leader`/`child`).
    """
    th = max(20.0, float(rest.torso_h))
    tw = max(20.0, float(rest.torso_w))
    ar = max(2.5, float(rest.arm_r))
    ul = max(10.0, float(rest.uarm_len))

    cid = str(getattr(config, "character_id", "") or "").lower() if config is not None else ""
    bt_val = str(getattr(getattr(config, "body_type", None), "value", "")).lower() if config is not None else ""
    body_sex = resolve_body_sex(config)
    bust_size, bust_fullness, bust_spacing = resolve_bust_params(config)
    is_child = (cid == "child") or (bt_val == "child") or (body_sex == "neutral" and bt_val == "child")
    is_fem = (body_sex == "female") and (not is_child)
    is_ath = (cid == "athlete") or (bt_val in ("stocky", "athletic", "muscular"))
    musc_def = max(0.0, min(1.0, float(getattr(config, "muscle_definition", 0.0)))) if config is not None else 0.0

    sc_a = 0.36 if is_child else (0.58 if is_fem else (1.22 if is_ath else 1.00))
    sc_pec = (0.32 if is_child else (1.26 if is_ath else 1.00)) * (1.0 + 0.32 * musc_def)

    v = sim_verts.astype(np.float64).copy()
    x = v[:, 0]
    y = v[:, 1]
    z = v[:, 2]
    ax_abs = np.abs(x)

    is_male_adult = (not is_fem) and (not is_child)
    y_cut_hi = y_nk_base - th * 0.012
    u_hi = np.clip((y_cut_hi - y) / max(1e-4, th * 0.036), 0.0, 1.0)
    w_hi = u_hi * u_hi * (3.0 - 2.0 * u_hi)
    u_lo = np.clip(y / max(1e-4, th * 0.08), 0.0, 1.0)
    w_lo = u_lo * u_lo * (3.0 - 2.0 * u_lo)
    w_tor = np.where((body_region_id == 0) & (y > 0.0) & (y < y_cut_hi), w_hi * w_lo, 0.0)
    # Phase 152 (Pass B): Extended full-torso sculpt mask (`y > -0.34*th`) for male abdomen, obliques, lats & spinal furrow
    u_lo_m = np.clip((y - (-th * 0.34)) / max(1e-4, th * 0.09), 0.0, 1.0)
    w_lo_m = u_lo_m * u_lo_m * (3.0 - 2.0 * u_lo_m)
    w_tor_full = np.where((body_region_id == 0) & (y > -th * 0.34) & (y < y_cut_hi), w_hi * w_lo_m, 0.0)

    dz = np.zeros(len(v), dtype=np.float64)
    dy = np.zeros(len(v), dtype=np.float64)
    dx = np.zeros(len(v), dtype=np.float64)

    u_ant = np.clip((z - td_base * 0.04) / max(1e-4, td_base * 0.14), 0.0, 1.0)
    w_ant = u_ant * u_ant * (3.0 - 2.0 * u_ant)
    u_post = np.clip((-z - td_base * 0.04) / max(1e-4, td_base * 0.14), 0.0, 1.0)
    w_post = u_post * u_post * (3.0 - 2.0 * u_post)

    m_cl_gain = 1.24 if is_male_adult else 1.00
    # 1. Suprasternal (Jugular) Notch Pit (`x = 0, y = 0.434*th, z > 0`)
    g_notch = np.exp(-0.5 * ((x / max(1e-4, tw * 0.072)) ** 2 + ((y - th * 0.434) / max(1e-4, th * 0.032)) ** 2))
    dz -= (td_base * 0.036 * sc_a * (1.20 if is_male_adult else 1.0)) * g_notch * w_ant * w_tor

    # 2. Sternocleidomastoid (SCM) V-Columns rising from suprasternal notch to lateral neck
    t_scm = np.clip((y - th * 0.432) / max(1e-4, th * 0.072), 0.0, 1.0)
    x_scm = tw * (0.028 + 0.098 * t_scm)
    w_scm_y = np.sin(math.pi * t_scm) * np.where((y > th * 0.432) & (y < th * 0.504), 1.0, 0.0)
    g_scm = np.exp(-0.5 * (((ax_abs - x_scm) / max(1e-4, tw * 0.036)) ** 2)) * w_scm_y
    dz += (td_base * 0.022 * sc_a * m_cl_gain) * g_scm * w_ant * w_tor

    # 3. S-Curved Clavicles + Supraclavicular Fossa + Subclavicular / Deltopectoral Groove
    u_cl = np.clip((ax_abs - tw * 0.045) / max(1e-4, sh_x_hyb * 0.90 - tw * 0.045), 0.0, 1.0)
    w_cl_x = np.sin(math.pi * u_cl) * np.where((ax_abs > tw * 0.045) & (ax_abs < sh_x_hyb * 0.94), 1.0, 0.0)
    y_cl = th * 0.434 + (y_sh_top - th * 0.434) * (0.72 * (u_cl ** 1.12))
    s_curve_m = 1.0 - 0.30 * (u_cl ** 1.5)
    g_cl_ridge = np.exp(-0.5 * (((y - y_cl) / max(1e-4, th * 0.027)) ** 2)) * w_cl_x
    dz += (td_base * 0.034 * sc_a * m_cl_gain) * s_curve_m * g_cl_ridge * w_ant * w_tor
    dy += (th * 0.0045 * sc_a * m_cl_gain) * g_cl_ridge * w_ant * w_tor
    g_suprac = np.exp(-0.5 * (((y - (y_cl + th * 0.032)) / max(1e-4, th * 0.024)) ** 2)) * w_cl_x
    dz -= (td_base * 0.020 * sc_a * m_cl_gain) * g_suprac * w_ant * w_tor
    t_dp = np.clip((y - th * 0.23) / max(1e-4, th * 0.21), 0.0, 1.0)
    x_dp = sh_x_hyb * (0.94 - 0.28 * t_dp)
    w_dp_y = np.sin(math.pi * t_dp) * np.where((y > th * 0.23) & (y < th * 0.44), 1.0, 0.0)
    g_dp = np.exp(-0.5 * (((ax_abs - x_dp) / max(1e-4, tw * 0.055)) ** 2)) * w_dp_y
    dz -= (td_base * 0.025 * sc_a * m_cl_gain) * g_dp * w_ant * w_tor

    # 4. Dimorphic Anterior Chest Sculpt: Female Anatomical Teardrop Breasts vs. Male Pectoralis Major Plates
    if is_fem and bust_size > 1e-4:
        # Phase 134: Studio-grade female teardrop bust sculpt (NOT spheres!)
        # Phase 135: Pixar female teardrop bust — lowered anatomical apex, closer front-readable medial contour,
        # smooth rounded dome plateau, fuller curved lower pole & soft C2 inframammary crease!
        x_c = tw * (0.160 + 0.036 * bust_spacing)
        y_apex = th * (0.178 - 0.020 * bust_size + 0.014 * (bust_fullness - 0.50))
        sig_up = th * (0.106 + 0.022 * bust_fullness)
        sig_lo = th * (0.082 + 0.014 * bust_size)
        sig_med = tw * (0.098 + 0.014 * bust_size)
        sig_lat = tw * (0.136 + 0.018 * bust_size)

        u_b_hi = np.clip((th * 0.395 - y) / max(1e-4, th * 0.085), 0.0, 1.0)
        w_b_hi = u_b_hi * u_b_hi * (3.0 - 2.0 * u_b_hi)
        u_b_lo = np.clip((y - (-th * 0.015)) / max(1e-4, th * 0.055), 0.0, 1.0)
        w_b_lo = u_b_lo * u_b_lo * (3.0 - 2.0 * u_b_lo)
        w_bust_band = w_ant * w_tor * w_b_hi * w_b_lo

        dy_ap = y - y_apex
        sig_y = np.where(dy_ap >= 0.0, sig_up, sig_lo)
        dx_ap = ax_abs - x_c
        sig_x = np.where(dx_ap < 0.0, sig_med, sig_lat)

        r2_b = (dx_ap / np.maximum(1e-4, sig_x)) ** 2 + (dy_ap / np.maximum(1e-4, sig_y)) ** 2
        g_bust = np.exp(-0.5 * (r2_b ** 1.18))

        u_med_sep = np.clip(ax_abs / max(1e-4, tw * (0.058 + 0.016 * bust_spacing)), 0.0, 1.0)
        w_med_sep = u_med_sep * u_med_sep * (3.0 - 2.0 * u_med_sep)
        g_bust_sep = g_bust * (0.15 + 0.85 * w_med_sep)

        proj_z = td_base * (0.118 + 0.222 * bust_size)
        dz += proj_z * g_bust_sep * w_bust_band

        # Soft natural lower-pole gravity fullness (teardrop curvature)
        g_lo_pole = np.exp(-0.5 * ((dx_ap / np.maximum(1e-4, sig_x * 0.98)) ** 2 + ((y - (y_apex - sig_lo * 0.42)) / max(1e-4, sig_lo * 0.84)) ** 2))
        dy -= (proj_z * (0.15 + 0.08 * (1.0 - bust_fullness))) * g_lo_pole * w_med_sep * w_bust_band

        # Gentle lateral fullness so bust silhouette is subtly readable from 0-deg Front view too
        sgn_x = np.where(x >= 0.0, 1.0, -1.0)
        dx += sgn_x * (proj_z * (0.14 + 0.07 * bust_spacing)) * g_bust_sep * w_med_sep * w_bust_band

        # Soft upper-outer Tail of Spence feathering smoothly into anterior axillary fold
        g_tail = np.exp(-0.5 * (
            ((ax_abs - (x_c + tw * 0.10)) / max(1e-4, tw * 0.095)) ** 2
            + ((y - (y_apex + th * 0.092)) / max(1e-4, th * 0.062)) ** 2
        ))
        dz += (proj_z * 0.19) * g_tail * w_bust_band

        # Soft curved Inframammary Fold (IMF) tuck beneath the lower pole (silky L1/L2 transition)
        y_imf_c = (y_apex - sig_lo * 1.42) + th * 0.025 * np.minimum(1.8, ((ax_abs - x_c) / max(1e-4, tw * 0.135)) ** 2)
        g_imf = (
            np.exp(-0.5 * (((ax_abs - x_c) / max(1e-4, tw * 0.150)) ** 2))
            * np.exp(-0.5 * (((y - y_imf_c) / max(1e-4, th * 0.054)) ** 2))
        )
        dz -= (td_base * (0.011 + 0.015 * bust_size)) * g_imf * w_med_sep * w_bust_band

        # Gentle concave sternal valley separating left & right breasts cleanly
        g_stern_f = np.exp(-0.5 * (
            (x / max(1e-4, tw * (0.054 + 0.012 * bust_spacing))) ** 2
            + ((y - y_apex) / max(1e-4, th * 0.112)) ** 2
        ))
        dz -= (td_base * (0.020 + 0.032 * bust_size)) * g_stern_f * w_bust_band
    elif is_male_adult:
        # Phase 152 (Pass B): Architectural Studio Male Pectorals, Costal Arch, Rectus Abdominis & Obliques!
        g_stern = np.exp(-0.5 * ((x / max(1e-4, tw * 0.056)) ** 2 + ((y - th * 0.255) / max(1e-4, th * 0.108)) ** 2))
        dz -= (td_base * 0.036 * sc_pec) * g_stern * w_ant * w_tor
        y_pec_c = th * 0.248 + th * 0.032 * np.clip((ax_abs - tw * 0.18) / max(1e-4, tw * 0.20), 0.0, 1.0)
        r2_pec = (((ax_abs - tw * 0.205) / max(1e-4, tw * 0.132)) ** 2) + (((y - y_pec_c) / max(1e-4, th * 0.088)) ** 2)
        g_pec_lobe = np.exp(-0.5 * (r2_pec ** 1.15))
        u_pec_mid = np.clip(ax_abs / max(1e-4, tw * 0.068), 0.0, 1.0)
        w_pec_mid = u_pec_mid * u_pec_mid * (3.0 - 2.0 * u_pec_mid)
        dz += (td_base * 0.060 * sc_pec) * g_pec_lobe * w_pec_mid * w_ant * w_tor
        y_sub_c = th * 0.128 + th * 0.036 * np.clip((ax_abs - tw * 0.19) / max(1e-4, tw * 0.18), 0.0, 1.0)
        g_subpec = (
            np.exp(-0.5 * (((ax_abs - tw * 0.195) / max(1e-4, tw * 0.145)) ** 2))
            * np.exp(-0.5 * (((y - y_sub_c) / max(1e-4, th * 0.044)) ** 2))
        )
        dz -= (td_base * 0.030 * sc_pec) * g_subpec * w_pec_mid * w_ant * w_tor
        g_ant_ax = np.exp(-0.5 * (
            ((ax_abs - sh_x_hyb * 0.78) / max(1e-4, tw * 0.080)) ** 2
            + ((y - th * 0.285) / max(1e-4, th * 0.065)) ** 2
        ))
        dz += (td_base * 0.024 * sc_pec) * g_ant_ax * w_ant * w_tor

        # 4b. Tasteful Pixar Abdomen & External Obliques (`y in [-0.30..+0.08]*th`) — clean, athletic, never overly ripped
        w_ab_y = np.exp(-0.5 * (((y - (-th * 0.08)) / max(1e-4, th * 0.145)) ** 2))
        g_linea_alba = np.exp(-0.5 * ((x / max(1e-4, tw * 0.042)) ** 2)) * w_ab_y
        dz -= (td_base * 0.018 * sc_pec) * g_linea_alba * w_ant * w_tor_full
        g_rectus = np.exp(-0.5 * (((ax_abs - tw * 0.095) / max(1e-4, tw * 0.062)) ** 2)) * w_ab_y
        dz += (td_base * 0.019 * sc_pec) * g_rectus * w_ant * w_tor_full
        g_semilun = np.exp(-0.5 * (((ax_abs - tw * 0.195) / max(1e-4, tw * 0.052)) ** 2)) * w_ab_y
        dz -= (td_base * 0.016 * sc_pec) * g_semilun * w_ant * w_tor_full
        sgn_x_m = np.where(ax_abs > 1e-5, np.sign(x), 0.0)
        g_oblique = (
            np.exp(-0.5 * (((ax_abs - tw * 0.29) / max(1e-4, tw * 0.085)) ** 2))
            * np.exp(-0.5 * (((y - (-th * 0.17)) / max(1e-4, th * 0.095)) ** 2))
        )
        dx += sgn_x_m * (tw * 0.012 * sc_pec) * g_oblique * w_tor_full
        dz += (td_base * 0.014 * sc_pec) * g_oblique * w_ant * w_tor_full
    else:
        g_stern = np.exp(-0.5 * ((x / max(1e-4, tw * 0.052)) ** 2 + ((y - th * 0.27) / max(1e-4, th * 0.115)) ** 2))
        dz -= (td_base * 0.022 * sc_pec) * g_stern * w_ant * w_tor
        g_pec_lobe = (
            np.exp(-0.5 * (((ax_abs - tw * 0.205) / max(1e-4, tw * 0.125)) ** 2))
            * np.exp(-0.5 * (((y - th * 0.275) / max(1e-4, th * 0.088)) ** 2))
        )
        dz += (td_base * 0.034 * sc_pec) * g_pec_lobe * w_ant * w_tor
        g_subpec = (
            np.exp(-0.5 * (((ax_abs - tw * 0.19) / max(1e-4, tw * 0.135)) ** 2))
            * np.exp(-0.5 * (((y - th * 0.145) / max(1e-4, th * 0.036)) ** 2))
        )
        dz -= (td_base * 0.020 * sc_pec) * g_subpec * w_ant * w_tor

    # 5. Back: Spinal Furrow, Erector Spinae, Scapular Wing Planes, Trapezius Hood, Lat V-Wings & C7 Prominence
    if is_male_adult:
        g_sp_fur = np.exp(-0.5 * ((x / max(1e-4, tw * 0.060)) ** 2 + ((y - th * 0.08) / max(1e-4, th * 0.245)) ** 2))
        dz += (td_base * 0.036 * sc_a) * g_sp_fur * w_post * w_tor_full
        g_erect = (
            np.exp(-0.5 * (((ax_abs - tw * 0.108) / max(1e-4, tw * 0.072)) ** 2))
            * np.exp(-0.5 * (((y - (-th * 0.06)) / max(1e-4, th * 0.155)) ** 2))
        )
        dz -= (td_base * 0.024 * sc_a) * g_erect * w_post * w_tor_full
        g_scap = (
            np.exp(-0.5 * (((ax_abs - tw * 0.21) / max(1e-4, tw * 0.115)) ** 2))
            * np.exp(-0.5 * (((y - th * 0.275) / max(1e-4, th * 0.112)) ** 2))
        )
        dz -= (td_base * 0.038 * sc_a) * g_scap * w_post * w_tor
        t_trp = np.clip((ax_abs - tw * 0.05) / max(1e-4, sh_x_hyb * 0.85 - tw * 0.05), 0.0, 1.0)
        y_trp = th * 0.465 - (th * 0.465 - y_sh_top) * (0.45 * t_trp) - th * 0.045 * t_trp
        g_trap = (
            np.exp(-0.5 * (((y - y_trp) / max(1e-4, th * 0.055)) ** 2))
            * np.sin(math.pi * t_trp)
            * np.where((ax_abs > tw * 0.05) & (ax_abs < sh_x_hyb * 0.88), 1.0, 0.0)
        )
        dz -= (td_base * 0.028 * sc_a) * g_trap * w_post * w_tor
        dy += (th * 0.011 * sc_a) * g_trap * w_post * w_tor
        # Sweeping V-taper Latissimus Dorsi wings flaring cleanly below the axillary fold (`y in [-0.06..+0.21]*th`)!
        t_lat = np.clip((y - (-th * 0.06)) / max(1e-4, th * 0.27), 0.0, 1.0)
        x_lat = tw * (0.23 + 0.11 * t_lat)
        w_lat_y = np.sin(math.pi * t_lat) * np.where((y > -th * 0.06) & (y < th * 0.21), 1.0, 0.0)
        g_lat = np.exp(-0.5 * (((ax_abs - x_lat) / max(1e-4, tw * 0.095)) ** 2)) * w_lat_y
        sgn_x_b = np.where(ax_abs > 1e-5, np.sign(x), 0.0)
        dx += sgn_x_b * (tw * 0.014 * sc_a) * g_lat * (0.30 + 0.70 * w_post) * w_tor_full
        dz -= (td_base * 0.028 * sc_a) * g_lat * w_post * w_tor_full
        g_c7 = np.exp(-0.5 * ((x / max(1e-4, tw * 0.058)) ** 2 + ((y - th * 0.476) / max(1e-4, th * 0.024)) ** 2))
        dz -= (td_base * 0.020 * sc_a) * g_c7 * w_post * w_tor
    else:
        g_sp_fur = np.exp(-0.5 * ((x / max(1e-4, tw * 0.052)) ** 2 + ((y - th * 0.23) / max(1e-4, th * 0.165)) ** 2))
        dz += (td_base * 0.022 * sc_a) * g_sp_fur * w_post * w_tor
        g_scap = (
            np.exp(-0.5 * (((ax_abs - tw * 0.20) / max(1e-4, tw * 0.105)) ** 2))
            * np.exp(-0.5 * (((y - th * 0.275) / max(1e-4, th * 0.105)) ** 2))
        )
        dz -= (td_base * 0.024 * sc_a) * g_scap * w_post * w_tor
        g_c7 = np.exp(-0.5 * ((x / max(1e-4, tw * 0.058)) ** 2 + ((y - th * 0.476) / max(1e-4, th * 0.024)) ** 2))
        dz -= (td_base * 0.013 * sc_a) * g_c7 * w_post * w_tor

    v[:, 0] += dx
    v[:, 1] += dy
    v[:, 2] += dz

    # 6. Rounded 3-Head Deltoid Cap Fullness on Proximal Upper Arms (`region 1/2`)
    for is_l_d, reg_d, uk_d in ((True, 1, "upper_arm_L"), (False, 2, "upper_arm_R")):
        m_arm_v = (body_region_id == reg_d)
        if not np.any(m_arm_v):
            continue
        sh_p = rest.bone_heads[BONE_INDEX[uk_d]].astype(np.float64)
        ax_u, up_u, _ = _arm_ring_frame(rest.bone_dirs[BONE_INDEX[uk_d]], is_left=is_l_d)
        idx_a = np.nonzero(m_arm_v)[0]
        rel = v[idx_a] - sh_p[None, :]
        s_u = rel @ ax_u
        u_u = rel @ up_u
        if is_male_adult:
            g_ds = np.exp(-0.5 * (((s_u - ul * 0.21) / max(1e-4, ul * 0.145)) ** 2))
            u_du = np.clip((u_u + ar * 0.28) / max(1e-4, ar * 1.05), 0.0, 1.0)
            w_du = u_du * u_du * (3.0 - 2.0 * u_du)
            u_p0 = np.clip((s_u - ul * 0.02) / max(1e-4, ul * 0.10), 0.0, 1.0)
            w_p0 = u_p0 * u_p0 * (3.0 - 2.0 * u_p0)
            w_delt = g_ds * w_du * w_p0 * sc_a
            rad_dir = rel - s_u[:, None] * ax_u[None, :]
            rad_n = np.linalg.norm(rad_dir, axis=1, keepdims=True)
            rad_dir = rad_dir / np.maximum(1e-6, rad_n)
            v[idx_a] += rad_dir * ((ar * 0.072) * w_delt)[:, None]
        else:
            g_ds = np.exp(-0.5 * (((s_u - ul * 0.19) / max(1e-4, ul * 0.12)) ** 2))
            u_du = np.clip((u_u + ar * 0.15) / max(1e-4, ar * 0.90), 0.0, 1.0)
            w_du = u_du * u_du * (3.0 - 2.0 * u_du)
            u_p0 = np.clip((s_u - ul * 0.02) / max(1e-4, ul * 0.09), 0.0, 1.0)
            w_p0 = u_p0 * u_p0 * (3.0 - 2.0 * u_p0)
            w_delt = g_ds * w_du * w_p0 * sc_a
            rad_dir = rel - s_u[:, None] * ax_u[None, :]
            rad_n = np.linalg.norm(rad_dir, axis=1, keepdims=True)
            rad_dir = rad_dir / np.maximum(1e-6, rad_n)
            v[idx_a] += rad_dir * ((ar * 0.048) * w_delt)[:, None]

    return v.astype(np.float32)




def _apply_studio_lower_limb_sculpt(
    sim_verts: np.ndarray,
    rest: SkeletonRestPose,
    config: Optional[Any],
    sole_y: float,
) -> np.ndarray:
    """
    Phase 114 Studio-Grade Bare Leg, Knee, Calf, Achilles & Instep Anatomical Micro-Sculpt.

    Applied cleanly to the bare L1 cage (automatically inherited by OpenSubdiv L2 with exact
    0.000000u Rest drift) while keeping:
      - Exact 0.000000u displacement on the plantar sole (`y <= sole_y + 0.18*lr`), toes, & pelvis/glutes.
      - Archetype-calibrated subtlety (`athlete` crisp, `businessman` balanced, `woman_leader`/`child` soft).
    """
    lr = max(2.5, float(rest.leg_r))
    ul = max(12.0, float(rest.uleg_len))
    ll = max(12.0, float(rest.lleg_len))
    cid = str(getattr(config, "character_id", "") or "").lower() if config is not None else ""
    bt_val = str(getattr(getattr(config, "body_type", None), "value", "")).lower() if config is not None else ""
    body_sex = resolve_body_sex(config)
    is_child = (cid == "child") or (bt_val == "child")
    is_fem = (body_sex == "female") and (not is_child)
    is_ath = (cid == "athlete") or (bt_val in ("stocky", "athletic", "muscular"))
    sc = 0.36 if is_child else (0.64 if is_fem else (1.22 if is_ath else 1.00))

    v = sim_verts.astype(np.float64).copy()
    x = v[:, 0]
    y = v[:, 1]
    z = v[:, 2]

    for is_l, tk, sk, fk in (
        (True, "thigh_L", "shin_L", "foot_L"),
        (False, "thigh_R", "shin_R", "foot_R"),
    ):
        m_lat = -1.0 if is_l else 1.0
        hp = rest.bone_heads[BONE_INDEX[tk]].astype(np.float64)
        kp_y = float(rest.bone_heads[BONE_INDEX[sk], 1])
        ap_y = float(rest.bone_heads[BONE_INDEX[fk], 1])
        hx = float(hp[0])

        # Strictly select vertices belonging to this leg strictly below upper thigh & above plantar sole
        y_hi_cut = float(hp[1]) - ul * 0.28
        y_lo_cut = sole_y + lr * 0.22
        m_leg = ((x < -0.5) if is_l else (x > 0.5)) & (y < y_hi_cut) & (y > y_lo_cut) & (z < lr * 1.65)
        if not np.any(m_leg):
            continue
        idx = np.nonzero(m_leg)[0]
        vx = x[idx]
        vy = y[idx]
        vz = z[idx]
        # Signed lateral coordinate (`+` = outer lateral, `-` = inner medial)
        u_lat = (vx - hx) * m_lat
        rad_xz = np.maximum(1e-4, np.hypot(u_lat, vz))
        ux = u_lat / rad_xz
        uz = vz / rad_xz

        # Smooth fade at top (`y_hi_cut`) & near floor (`y_lo_cut`)
        u_top = np.clip((y_hi_cut - vy) / max(1e-4, ul * 0.14), 0.0, 1.0)
        w_env = (u_top * u_top * (3.0 - 2.0 * u_top)) * np.clip((vy - y_lo_cut) / max(1e-4, lr * 0.22), 0.0, 1.0)

        dx_l = np.zeros(len(idx), dtype=np.float64)
        dz_l = np.zeros(len(idx), dtype=np.float64)

        # 1. Patella Shield + Flanking Parapatellar Tendon Hollows + Popliteal Hollow (`y ~ kp_y`)
        g_pat = np.exp(-0.5 * (((vy - (kp_y + lr * 0.04)) / max(1e-4, lr * 0.34)) ** 2 + (ux / 0.36) ** 2)) * np.clip((uz - 0.55) / 0.45, 0.0, 1.0)
        dz_l += (lr * 0.042 * sc) * g_pat * w_env
        g_para = np.exp(-0.5 * (((vy - (kp_y - lr * 0.18)) / max(1e-4, lr * 0.36)) ** 2 + ((np.abs(ux) - 0.56) / 0.22) ** 2)) * np.clip((uz - 0.25) / 0.65, 0.0, 1.0)
        dz_l -= (lr * 0.028 * sc) * g_para * w_env
        g_pop = np.exp(-0.5 * (((vy - kp_y) / max(1e-4, lr * 0.42)) ** 2 + (ux / 0.42) ** 2)) * np.clip((-uz - 0.45) / 0.55, 0.0, 1.0)
        dz_l += (lr * 0.032 * sc) * g_pop * w_env

        # 2. Vastus Medialis Teardrop (inner distal thigh), Anterior Rectus Femoris Curve & Outer Sweep
        g_vm = np.exp(-0.5 * (((vy - (kp_y + ul * 0.19)) / max(1e-4, ul * 0.11)) ** 2 + ((ux + 0.62) / 0.30) ** 2)) * np.clip((uz + 0.15) / 0.85, 0.0, 1.0)
        dx_l -= (lr * 0.028 * sc) * g_vm * w_env  # medial (`-u_lat`)
        dz_l += (lr * 0.026 * sc) * g_vm * w_env
        if is_fem:
            # Phase 135: Gentle female anterior quadriceps arch & soft outer-thigh sweep (breaks straight vertical profile!)
            g_rf = np.exp(-0.5 * (((vy - (kp_y + ul * 0.50)) / max(1e-4, ul * 0.22)) ** 2 + (ux / 0.58) ** 2)) * np.clip((uz - 0.15) / 0.85, 0.0, 1.0)
            dz_l += (lr * 0.058) * g_rf * w_env
            g_vl_f = np.exp(-0.5 * (((vy - (kp_y + ul * 0.58)) / max(1e-4, ul * 0.22)) ** 2 + ((ux - 0.78) / 0.34) ** 2))
            dx_l += (lr * 0.042) * g_vl_f * w_env

        # 3. Crisp Anterior Tibial Shin Crest (`y in [kp_y - 0.18*ll .. ap_y + 0.35*lr]`, slightly medial)
        t_sh = np.clip((kp_y - ll * 0.16 - vy) / max(1e-4, (kp_y - ll * 0.16) - (ap_y + lr * 0.25)), 0.0, 1.0)
        w_sh_y = np.sin(math.pi * t_sh) * np.where((vy < kp_y - ll * 0.16) & (vy > ap_y + lr * 0.25), 1.0, 0.0)
        ux_tib = -0.14 * (1.0 - 0.35 * t_sh)
        g_tib = np.exp(-0.5 * (((ux - ux_tib) / 0.24) ** 2)) * np.clip((uz - 0.65) / 0.35, 0.0, 1.0) * w_sh_y
        dz_l += (lr * 0.032 * sc) * g_tib * w_env

        # 4. Twin-Head Gastrocnemius Calf Contour (higher outer lateral head, lower inner medial head)
        g_gast_l = np.exp(-0.5 * (((vy - (kp_y - ll * 0.27)) / max(1e-4, ll * 0.12)) ** 2 + ((ux - 0.42) / 0.32) ** 2)) * np.clip((-uz - 0.30) / 0.70, 0.0, 1.0)
        g_gast_m = np.exp(-0.5 * (((vy - (kp_y - ll * 0.38)) / max(1e-4, ll * 0.13)) ** 2 + ((ux + 0.44) / 0.32) ** 2)) * np.clip((-uz - 0.30) / 0.70, 0.0, 1.0)
        dz_l -= (lr * 0.034 * sc) * (g_gast_l + g_gast_m) * w_env
        dx_l += (lr * 0.022 * sc) * (g_gast_l - g_gast_m) * w_env

        # 5. Posterior Achilles Tendon Cord + Deep Retromalleolar Hollows (`y in [kp_y - 0.65*ll .. sole_y + 0.55*lr]`)
        t_ach = np.clip(((kp_y - ll * 0.62) - vy) / max(1e-4, (kp_y - ll * 0.62) - (sole_y + lr * 0.50)), 0.0, 1.0)
        w_ach_y = np.sin(math.pi * t_ach) * np.where((vy < kp_y - ll * 0.62) & (vy > sole_y + lr * 0.50), 1.0, 0.0)
        g_ach_cord = np.exp(-0.5 * ((ux / 0.26) ** 2)) * np.clip((-uz - 0.62) / 0.38, 0.0, 1.0) * w_ach_y
        dz_l -= (lr * 0.045 * sc) * g_ach_cord * w_env
        g_ach_hol = np.exp(-0.5 * (((np.abs(ux) - 0.58) / 0.22) ** 2)) * np.clip((-uz - 0.15) / 0.65, 0.0, 1.0) * w_ach_y
        dx_l -= np.sign(ux) * (lr * 0.036 * sc) * g_ach_hol * w_env
        dz_l += (lr * 0.026 * sc) * g_ach_hol * w_env

        v[idx, 0] += dx_l * m_lat
        v[idx, 2] += dz_l

    return v.astype(np.float32)


def _arm_ring_12_angles(is_plus_x: bool) -> List[Tuple[float, float]]:
    """
    Returns 12 `(ku, kz)` unit-circle coordinates aligned with the 12-gon torso portal winding:
      idx 2 = pure bottom (-1, 0), idx 8 = pure top (+1, 0)
      idx 5 = pure back (0, -1) on +X / front on -X; idx 11 = pure front (0, +1) on +X / back on -X.
    """
    out: List[Tuple[float, float]] = []
    sgn_z = 1.0 if is_plus_x else -1.0
    for k in range(12):
        th = (k - 2) * (math.pi / 6.0)
        out.append((float(-math.cos(th)), float(-math.sin(th) * sgn_z)))
    return out


def _bridge_ring_12_to_8(
    builder: _QuadCageBuilder,
    r12: Sequence[int],
    r8: Sequence[int],
    w_mid: Dict[int, float],
    zone: str,
    uv_fn: Any,
    is_skin: bool = True,
    is_plus_x: bool = True,
) -> None:
    """
    Watertight, 100% convex, symmetric all-quad `12 -> 8` ring reduction on the distal forearm.
    Uses two mirrored 3-to-1 quad reductions (14 strictly convex quads, 0 bowties, 0 boundary edges).
    """
    def _q(v0: int, v1: int, v2: int, v3: int) -> None:
        ep0 = np.asarray(builder.verts[v0], dtype=np.float64)
        ep1 = np.asarray(builder.verts[v1], dtype=np.float64)
        ep2 = np.asarray(builder.verts[v2], dtype=np.float64)
        ep3 = np.asarray(builder.verts[v3], dtype=np.float64)
        ed_ac = float(np.dot(np.cross(ep1 - ep0, ep2 - ep0), np.cross(ep2 - ep0, ep3 - ep0)))
        if ed_ac < 0.0:
            ed_bd = float(np.dot(np.cross(ep2 - ep1, ep3 - ep1), np.cross(ep3 - ep1, ep0 - ep1)))
            if ed_bd > ed_ac:
                v0, v1, v2, v3 = v1, v2, v3, v0
        builder.add_quad(
            v0, v1, v2, v3,
            zone=zone,
            uvs=[uv_fn(v0), uv_fn(v1), uv_fn(v2), uv_fn(v3)],
            is_skin=is_skin,
        )

    c12 = np.mean([np.asarray(builder.verts[v], dtype=np.float64) for v in r12], axis=0)
    c8 = np.mean([np.asarray(builder.verts[v], dtype=np.float64) for v in r8], axis=0)
    ax_v = c8 - c12
    ax_u = ax_v / max(1e-5, float(np.linalg.norm(ax_v)))

    def _rad(pt: np.ndarray, ctr: np.ndarray) -> float:
        d = pt - ctr
        d -= ax_u * float(np.dot(d, ax_u))
        return float(np.linalg.norm(d))

    def _project_mid(p_raw: np.ndarray, t_ax: float, r_ref: float) -> np.ndarray:
        c_t = c12 + ax_v * t_ax
        rel = p_raw - c_t
        rel -= ax_u * float(np.dot(rel, ax_u))
        return c_t + rel * (r_ref / max(1e-5, float(np.linalg.norm(rel))))

    def _reduce_3_to_1(a0: int, a1: int, a2: int, a3: int, c0: int, c1: int) -> None:
        va = [np.asarray(builder.verts[v], dtype=np.float64) for v in (a0, a1, a2, a3)]
        vc = [np.asarray(builder.verts[v], dtype=np.float64) for v in (c0, c1)]
        r1 = 0.50 * (_rad(va[1], c12) + _rad(vc[0], c8))
        r2 = 0.50 * (_rad(va[2], c12) + _rad(vc[1], c8))
        p_m1 = _project_mid(0.54 * va[1] + 0.46 * vc[0], 0.48, r1)
        p_m2 = _project_mid(0.54 * va[2] + 0.46 * vc[1], 0.48, r2)
        m1 = builder.add_vert(p_m1, w_mid, tether=1.0, ao=1.0)
        m2 = builder.add_vert(p_m2, w_mid, tether=1.0, ao=1.0)
        _q(a0, a1, m1, c0)
        _q(a1, a2, m2, m1)
        _q(a2, a3, c1, m2)
        _q(c0, m1, m2, c1)

    # Phase 151 Pass A: Mirror `12 -> 8` reduction stations on the left arm (`k_L = (4-k)%12`, `j_L = (2-j)%8`)
    # so both distal forearms are exact 0.0000u L/R mirrors (eliminating the 3.26u L0 forearm twist asymmetry!).
    if is_plus_x:
        _reduce_3_to_1(r12[10], r12[11], r12[0], r12[1], r8[7], r8[0])
        _q(r12[1], r12[2], r8[1], r8[0])
        _q(r12[2], r12[3], r8[2], r8[1])
        _q(r12[3], r12[4], r8[3], r8[2])
        _reduce_3_to_1(r12[4], r12[5], r12[6], r12[7], r8[3], r8[4])
        _q(r12[7], r12[8], r8[5], r8[4])
        _q(r12[8], r12[9], r8[6], r8[5])
        _q(r12[9], r12[10], r8[7], r8[6])
    else:
        _q(r12[0], r12[1], r8[0], r8[7])
        _q(r12[1], r12[2], r8[1], r8[0])
        _q(r12[2], r12[3], r8[2], r8[1])
        _reduce_3_to_1(r12[3], r12[4], r12[5], r12[6], r8[2], r8[3])
        _q(r12[6], r12[7], r8[4], r8[3])
        _q(r12[7], r12[8], r8[5], r8[4])
        _q(r12[8], r12[9], r8[6], r8[5])
        _reduce_3_to_1(r12[9], r12[10], r12[11], r12[0], r8[6], r8[7])


def _solve_harmonic_shoulder_weights(
    sim_verts: np.ndarray,
    nbr_offsets: np.ndarray,
    nbr_indices: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    rest: SkeletonRestPose,
    sh_x_hyb: float,
    sh_y_hyb: float,
    axilla_y: float,
    n_iters: int = 240,
    bust_size: float = 0.0,
    td_base: float = 20.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Phase 96 Broad-Muscle Discrete Harmonic Laplace Solve (`L W = 0`) across the entire
    shoulder girdle (trapezius, pectoralis major, deltoid belly, & latissimus dorsi):
      - Merges co-axial `upper_arm_twist_L/R` into `upper_arm_L/R` during the harmonic solve
        so proximal shoulder rings are NEVER falsely flagged as distal/pinned (eliminating the
        0.83 -> 0.17 weight cliff at the armhole seam!).
      - Spreads deformation smoothly over the wide muscular blanket (`abs_x > 0.38 * sh_x`,
        `y > axilla_y - 1.50 * ar`, humerus `s < 0.38 * ul`) with post-harmonic C2 relaxation.
      - Re-splits solved `upper_arm` weight monotonically into `(upper_arm_twist, upper_arm)`
        along the proximal humerus (`0..66%` length) for zero candy-wrapper twist!
    """
    n_v = sim_verts.shape[0]
    ar = float(rest.arm_r)
    ul = float(rest.uarm_len)
    th = float(rest.torso_h)

    u_l = BONE_INDEX["upper_arm_L"]
    u_r = BONE_INDEX["upper_arm_R"]
    ut_l = BONE_INDEX["upper_arm_twist_L"]
    ut_r = BONE_INDEX["upper_arm_twist_R"]
    utp_l = BONE_INDEX["upper_arm_twist_prox_L"]
    utd_l = BONE_INDEX["upper_arm_twist_dist_L"]
    utp_r = BONE_INDEX["upper_arm_twist_prox_R"]
    utd_r = BONE_INDEX["upper_arm_twist_dist_R"]
    sc_b = BONE_INDEX["spine_chest"]
    cl_l = BONE_INDEX["clavicle_L"]
    cl_r = BONE_INDEX["clavicle_R"]

    solve_bones = (
        BONE_INDEX["pelvis"],
        BONE_INDEX["spine_lumbar_low"],
        BONE_INDEX["spine_lower"],
        BONE_INDEX["spine_thoracic_mid"],
        sc_b,
        BONE_INDEX["neck_lower"],
        BONE_INDEX["neck"],
        cl_l,
        u_l,
        cl_r,
        u_r,
    )
    n_b = len(solve_bones)
    b_to_col = {b: ci for ci, b in enumerate(solve_bones)}

    # Merge co-axial 3-segment `upper_arm_twist_{prox,mid,dist}_L/R` into `upper_arm_L/R` strictly for harmonic solving
    W = np.zeros((n_v, n_b), dtype=np.float64)
    has_distal = np.zeros(n_v, dtype=bool)
    for k in range(4):
        bk = bone_ids[:, k].copy()
        wk = bone_weights[:, k]
        bk[(bk == ut_l) | (bk == utp_l) | (bk == utd_l)] = u_l
        bk[(bk == ut_r) | (bk == utp_r) | (bk == utd_r)] = u_r
        for b_id, col in b_to_col.items():
            m_b = (bk == b_id) & (wk > 1e-6)
            if np.any(m_b):
                W[m_b, col] += wk[m_b]
        is_dist = (wk > 1e-4) & ~np.isin(bk, solve_bones)
        has_distal |= is_dist

    pinned = has_distal.copy()

    abs_x = np.abs(sim_verts[:, 0])
    vy = sim_verts[:, 1]
    # Broad muscular torso diffusion domain:
    # Keep sternum/spine core (`abs_x <= 0.38 * sh_x`), lower waist (`vy <= axilla_y - 1.50 * ar`),
    # and neck column (`vy >= th * 0.488`) pinned while letting trapezius, pec & latissimus flex smoothly!
    torso_core = (abs_x <= sh_x_hyb * 0.38) | (vy <= axilla_y - ar * 1.50) | (vy >= th * 0.488)
    if bust_size > 1e-4:
        bust_pin = (~has_distal) & (sim_verts[:, 2] > td_base * 0.14) & (vy >= th * 0.04) & (vy <= th * 0.275) & (abs_x <= sh_x_hyb * 0.72)
        torso_core = torso_core | bust_pin
    pinned |= torso_core

    # Pin upper-arm shaft past the deltoid insertion (`s >= 0.38 * ul`) to 100% arm
    # (spreads shoulder bend over the full deltoid belly instead of kinking at the armhole!)
    s_pin_arm = ul * 0.38
    for u_b in (u_l, u_r):
        sh_p = rest.bone_heads[u_b]
        ax_v = rest.bone_dirs[u_b]
        rel = sim_verts - sh_p[None, :]
        s_p = rel @ ax_v
        dist_ax = np.linalg.norm(rel - np.outer(s_p, ax_v), axis=1)
        shaft_pin = (~has_distal) & (s_p >= s_pin_arm) & (dist_ax <= ar * 1.45)
        if np.any(shaft_pin):
            W[shaft_pin, :] = 0.0
            W[shaft_pin, b_to_col[u_b]] = 1.0
            pinned |= shaft_pin

    # Smooth superior trapezius-clavicle boundary pin (`0.44 .. 0.78 * sh_x`, stopping cleanly medial
    # to the armhole so harmonic Laplace bridges monotonically from clavicle -> arm with ZERO seam dip!)
    for sx, c_b in ((-1.0, cl_l), (1.0, cl_r)):
        x_s = sim_verts[:, 0] * sx
        clav_crest = (
            (~pinned)
            & (x_s >= sh_x_hyb * 0.44)
            & (x_s <= sh_x_hyb * 0.78)
            & (vy >= sh_y_hyb + ar * 0.66)
            & (np.abs(sim_verts[:, 2]) <= ar * 0.76)
        )
        if np.any(clav_crest):
            frac = np.clip((x_s[clav_crest] - sh_x_hyb * 0.42) / max(1e-4, sh_x_hyb * 0.40), 0.0, 1.0)
            c_w = 0.24 + 0.54 * (frac * frac * (3.0 - 2.0 * frac))
            W[clav_crest, :] = 0.0
            W[clav_crest, b_to_col[sc_b]] = 1.0 - c_w
            W[clav_crest, b_to_col[c_b]] = c_w
            pinned |= clav_crest

    p_sum = np.sum(W[pinned], axis=1, keepdims=True)
    valid_p = p_sum[:, 0] > 1e-6
    if np.any(valid_p):
        p_idx = np.nonzero(pinned)[0][valid_p]
        W[p_idx] /= p_sum[valid_p]

    free_idx = np.nonzero(~pinned)[0]
    if free_idx.size == 0:
        return bone_ids, bone_weights

    deg = nbr_offsets[1:] - nbr_offsets[:-1]
    rows_all = np.repeat(np.arange(n_v, dtype=np.int32), deg)
    free_mask_e = ~pinned[rows_all]
    f_rows = rows_all[free_mask_e]
    f_cols = nbr_indices[free_mask_e]
    elen = np.linalg.norm(sim_verts[f_cols] - sim_verts[f_rows], axis=1).astype(np.float64)
    ew = 1.0 / np.maximum(1e-3, elen)

    g2f = np.full(n_v, -1, dtype=np.int32)
    g2f[free_idx] = np.arange(free_idx.size, dtype=np.int32)
    f_rows_c = g2f[f_rows]
    w_sum_f = np.zeros(free_idx.size, dtype=np.float64)
    np.add.at(w_sum_f, f_rows_c, ew)
    inv_w_sum = 1.0 / np.maximum(1e-8, w_sum_f)

    omega = 0.85
    acc = np.empty((free_idx.size, n_b), dtype=np.float64)
    for _ in range(n_iters):
        acc.fill(0.0)
        np.add.at(acc, f_rows_c, W[f_cols] * ew[:, None])
        w_new = acc * inv_w_sum[:, None]
        W[free_idx] = (1.0 - omega) * W[free_idx] + omega * w_new

    # Post-harmonic C2 diffusion across the deltoid-to-bicep & clavicle-crest boundaries so there is
    # zero C0 derivative kink anywhere along the shoulder girdle!
    relax_m = np.zeros(n_v, dtype=bool)
    for sx, u_b in ((-1.0, u_l), (1.0, u_r)):
        sh_p = rest.bone_heads[u_b]
        ax_v = rest.bone_dirs[u_b]
        s_p = (sim_verts - sh_p[None, :]) @ ax_v
        dist_ax = np.linalg.norm((sim_verts - sh_p[None, :]) - np.outer(s_p, ax_v), axis=1)
        relax_m |= (~has_distal) & (s_p >= s_pin_arm - ar * 0.50) & (s_p <= ul * 0.56) & (dist_ax <= ar * 1.45)
        # Preserve pinned superior clavicle lift (`clav_crest`), only C2-smooth the humerus shaft pin boundary!
    r_idx = np.nonzero(relax_m)[0]
    if r_idx.size > 0:
        r_e = relax_m[rows_all]
        r_rows = rows_all[r_e]
        r_cols = nbr_indices[r_e]
        r_ew = 1.0 / np.maximum(1e-3, np.linalg.norm(sim_verts[r_cols] - sim_verts[r_rows], axis=1).astype(np.float64))
        g2r = np.full(n_v, -1, dtype=np.int32)
        g2r[r_idx] = np.arange(r_idx.size, dtype=np.int32)
        rr_c = g2r[r_rows]
        rw_sum = np.zeros(r_idx.size, dtype=np.float64)
        np.add.at(rw_sum, rr_c, r_ew)
        inv_rw = 1.0 / np.maximum(1e-8, rw_sum)
        r_acc = np.empty((r_idx.size, n_b), dtype=np.float64)
        n_diff = 10 if n_v >= 3000 else 5
        for _ in range(n_diff):
            r_acc.fill(0.0)
            np.add.at(r_acc, rr_c, W[r_cols] * r_ew[:, None])
            W[r_idx] = 0.50 * W[r_idx] + 0.50 * (r_acc * inv_rw[:, None])

    # Precompute axial distance `s_arm` along both humeri for smooth `upper_arm_twist` re-splitting
    sh_l_p = rest.bone_heads[u_l].astype(np.float64)
    ax_l_v = rest.bone_dirs[u_l].astype(np.float64)
    s_l_all = (sim_verts.astype(np.float64) - sh_l_p[None, :]) @ ax_l_v
    sh_r_p = rest.bone_heads[u_r].astype(np.float64)
    ax_r_v = rest.bone_dirs[u_r].astype(np.float64)
    s_r_all = (sim_verts.astype(np.float64) - sh_r_p[None, :]) @ ax_r_v

    col_ul = b_to_col[u_l]
    col_ur = b_to_col[u_r]

    new_ids = bone_ids.copy()
    new_wts = bone_weights.copy()
    upd_idx = np.nonzero(~has_distal & (~torso_core))[0]
    for vi in upd_idx:
        row = W[vi]
        pairs: List[Tuple[float, int]] = []
        for ci_b in range(n_b):
            wv = float(row[ci_b])
            if wv <= 1e-5:
                continue
            bid = solve_bones[ci_b]
            if ci_b == col_ul or ci_b == col_ur:
                # Phase 101: Smooth 3-segment humerus twist ramp (`prox 20% -> mid 50% -> dist 80% -> upper_arm 100%`)
                s_val = float(s_l_all[vi] if ci_b == col_ul else s_r_all[vi])
                u_tw = max(0.0, min(1.0, (s_val - ar * 0.15) / max(1e-4, ul * 0.78)))
                b_px = utp_l if ci_b == col_ul else utp_r
                b_md = ut_l if ci_b == col_ul else ut_r
                b_ds = utd_l if ci_b == col_ul else utd_r
                if u_tw <= 0.30:
                    s_t = u_tw / 0.30
                    if wv * (1.0 - s_t) > 1e-5:
                        pairs.append((wv * (1.0 - s_t), b_px))
                    if wv * s_t > 1e-5:
                        pairs.append((wv * s_t, b_md))
                elif u_tw <= 0.64:
                    s_t = (u_tw - 0.30) / 0.34
                    if wv * (1.0 - s_t) > 1e-5:
                        pairs.append((wv * (1.0 - s_t), b_md))
                    if wv * s_t > 1e-5:
                        pairs.append((wv * s_t, b_ds))
                else:
                    s_t = (u_tw - 0.64) / 0.36
                    if wv * (1.0 - s_t) > 1e-5:
                        pairs.append((wv * (1.0 - s_t), b_ds))
                    if wv * s_t > 1e-5:
                        pairs.append((wv * s_t, bid))
            else:
                pairs.append((wv, bid))
        if not pairs:
            continue
        pairs.sort(key=lambda x: -x[0])
        top4 = pairs[:4]
        s_v = sum(p[0] for p in top4)
        if s_v <= 1e-6:
            continue
        for slot in range(4):
            if slot < len(top4):
                new_ids[vi, slot] = top4[slot][1]
                new_wts[vi, slot] = float(top4[slot][0] / s_v)
            else:
                new_ids[vi, slot] = top4[0][1]
                new_wts[vi, slot] = 0.0

    return new_ids, new_wts


def _apply_upper_body_helper_weights(
    sim_verts: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    rest: SkeletonRestPose,
    bust_size: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Phase 101: Smoothly blends half-angle volume helper joints (`deltoid_helper_L/R`,
    `pec_helper_L/R`, `elbow_helper_L/R`) into upper-body skinning weights with exact
    top-4 partition-of-unity normalization (0.000000u drift at Rest!).
    """
    out_ids = bone_ids.copy()
    out_wts = bone_weights.copy()
    ar = max(1.0, float(rest.arm_r))
    ul = max(1.0, float(rest.uarm_len))
    b_sc = BONE_INDEX["spine_chest"]

    def _blend_in(vi: int, helper_b: int, w_add: float) -> None:
        if w_add <= 1e-4:
            return
        w_add = min(0.38, w_add)
        scale_rem = 1.0 - w_add
        entries: Dict[int, float] = {helper_b: w_add}
        for slot in range(4):
            bw = float(out_wts[vi, slot])
            if bw > 1e-6:
                bid = int(out_ids[vi, slot])
                entries[bid] = entries.get(bid, 0.0) + bw * scale_rem
        top = sorted(entries.items(), key=lambda kv: kv[1], reverse=True)[:4]
        s_t = sum(w for _, w in top) or 1.0
        out_ids[vi, :] = 0
        out_wts[vi, :] = 0.0
        for slot, (bid, bw) in enumerate(top):
            out_ids[vi, slot] = bid
            out_wts[vi, slot] = np.float32(bw / s_t)

    for is_l, sfx in ((True, "L"), (False, "R")):
        sx = -1.0 if is_l else 1.0
        b_cl = BONE_INDEX[f"clavicle_{sfx}"]
        b_ua = BONE_INDEX[f"upper_arm_{sfx}"]
        b_utp = BONE_INDEX[f"upper_arm_twist_prox_{sfx}"]
        b_ut = BONE_INDEX[f"upper_arm_twist_{sfx}"]
        b_la = BONE_INDEX[f"lower_arm_{sfx}"]
        b_dh = BONE_INDEX[f"deltoid_helper_{sfx}"]
        b_ph = BONE_INDEX[f"pec_helper_{sfx}"]
        b_eh = BONE_INDEX[f"elbow_helper_{sfx}"]

        sh_p = rest.bone_heads[b_ua].astype(np.float64)
        el_p = rest.bone_heads[b_la].astype(np.float64)
        ax_u, up_u, fwd_u = _arm_ring_frame(rest.bone_dirs[b_ua], is_l)

        w_sh_grp = np.sum(
            np.where((out_ids == b_sc) | (out_ids == b_cl) | (out_ids == b_ua) | (out_ids == b_utp) | (out_ids == b_ut), out_wts, 0.0),
            axis=1,
        )
        w_el_grp = np.sum(
            np.where((out_ids == b_ua) | (out_ids == b_la), out_wts, 0.0),
            axis=1,
        )

        # 1. Deltoid cap helper (`deltoid_helper`): supero-lateral shoulder dome
        rel_s = sim_verts.astype(np.float64) - sh_p[None, :]
        s_u = rel_s @ ax_u
        u_u = rel_s @ up_u
        z_u = rel_s @ fwd_u
        cand_dh = np.nonzero(
            (w_sh_grp > 0.85)
            & (s_u > -ar * 0.85) & (s_u < ul * 0.26)
            & (u_u > ar * 0.15)
            & (np.abs(z_u) < ar * 1.15)
        )[0]
        for vi in cand_dh:
            ds = (float(s_u[vi]) - 0.04 * ul) / max(1e-4, 0.18 * ul)
            du = max(0.0, min(1.0, (float(u_u[vi]) - 0.15 * ar) / max(1e-4, 0.55 * ar)))
            dz = float(z_u[vi]) / max(1e-4, 0.85 * ar)
            w_d = 0.26 * math.exp(-0.5 * (ds * ds + dz * dz)) * (du * du * (3.0 - 2.0 * du))
            _blend_in(int(vi), b_dh, w_d)

        # 2. Pectoral fold helper (`pec_helper`): anterior chest-to-deltoid sweep
        p_ph = rest.bone_heads[b_ph].astype(np.float64)
        cand_ph = np.nonzero(
            (w_sh_grp > 0.85)
            & (sx * sim_verts[:, 0] > abs(float(p_ph[0])) * 0.45)
            & (sim_verts[:, 2] > ar * 0.35)
            & (np.abs(sim_verts[:, 1] - p_ph[1]) < ar * 1.35)
        )[0]
        th_h = max(15.0, float(rest.torso_h))
        for vi in cand_ph:
            dx_p = (float(sim_verts[vi, 0]) - p_ph[0]) / max(1e-4, 0.95 * ar)
            dy_p = (float(sim_verts[vi, 1]) - p_ph[1]) / max(1e-4, 0.85 * ar)
            u_zp = max(0.0, min(1.0, (float(sim_verts[vi, 2]) - 0.35 * ar) / max(1e-4, 0.65 * ar)))
            w_p = 0.28 * math.exp(-0.5 * (dx_p * dx_p + dy_p * dy_p)) * (u_zp * u_zp * (3.0 - 2.0 * u_zp))
            if bust_size > 1e-4:
                u_up_b = max(0.0, min(1.0, (float(sim_verts[vi, 1]) - th_h * 0.23) / max(1e-4, th_h * 0.09)))
                w_p *= (0.15 + 0.85 * (u_up_b * u_up_b * (3.0 - 2.0 * u_up_b)))
            _blend_in(int(vi), b_ph, w_p)

        # 3. Elbow olecranon helper (`elbow_helper`): posterior elbow cap strictly around `elb_pos`
        rel_e = sim_verts.astype(np.float64) - el_p[None, :]
        s_e = rel_e @ ax_u
        u_e = rel_e @ up_u
        z_e = rel_e @ fwd_u
        cand_eh = np.nonzero(
            (w_el_grp > 0.88)
            & (np.abs(s_e) < ar * 0.95)
            & (z_e < -ar * 0.20)
        )[0]
        for vi in cand_eh:
            ds_e = float(s_e[vi]) / max(1e-4, 0.46 * ar)
            du_e = float(u_e[vi]) / max(1e-4, 0.72 * ar)
            u_ze = max(0.0, min(1.0, (-float(z_e[vi]) - 0.20 * ar) / max(1e-4, 0.46 * ar)))
            w_e = 0.36 * math.exp(-0.5 * (ds_e * ds_e + du_e * du_e)) * (u_ze * u_ze * (3.0 - 2.0 * u_ze))
            _blend_in(int(vi), b_eh, w_e)

    return out_ids, out_wts


@jit_fast(cache=True)
def eval_body_sdf_and_normal_numba(
    px: float,
    py: float,
    pz: float,
    t_pos: np.ndarray,
    chest_right: np.ndarray,
    chest_up: np.ndarray,
    chest_fwd: np.ndarray,
    torso_cy: float,
    torso_radii: np.ndarray,
    sh_l: np.ndarray,
    elb_l: np.ndarray,
    wri_l: np.ndarray,
    sh_r: np.ndarray,
    elb_r: np.ndarray,
    wri_r: np.ndarray,
    arm_r: float,
    wrist_r: float,
) -> Tuple[float, float, float, float]:
    """Evaluates analytical signed distance `phi` and outward normal to the posed bare body proxy."""
    dx = px - (t_pos[0] + chest_up[0] * torso_cy)
    dy = py - (t_pos[1] + chest_up[1] * torso_cy)
    dz = pz - (t_pos[2] + chest_up[2] * torso_cy)
    lx = dx * chest_right[0] + dy * chest_right[1] + dz * chest_right[2]
    ly = dx * chest_up[0] + dy * chest_up[1] + dz * chest_up[2]
    lz = dx * chest_fwd[0] + dy * chest_fwd[1] + dz * chest_fwd[2]

    rx = max(1e-3, torso_radii[0])
    ry = max(1e-3, torso_radii[1])
    rz = max(1e-3, torso_radii[2])
    qx, qy, qz = lx / rx, ly / ry, lz / rz
    k0 = math.sqrt(qx * qx + qy * qy + qz * qz)
    gx, gy, gz = lx / (rx * rx), ly / (ry * ry), lz / (rz * rz)
    k1 = max(1e-6, math.sqrt(gx * gx + gy * gy + gz * gz))
    phi_t = k0 * (k0 - 1.0) / k1 if k0 > 1e-6 else -min(rx, min(ry, rz))
    ntx = (gx * chest_right[0] + gy * chest_up[0] + gz * chest_fwd[0]) / k1
    nty = (gx * chest_right[1] + gy * chest_up[1] + gz * chest_fwd[1]) / k1
    ntz = (gx * chest_right[2] + gy * chest_up[2] + gz * chest_fwd[2]) / k1

    best_phi = phi_t
    bnx, bny, bnz = ntx, nty, ntz

    for seg_i in range(4):
        if seg_i == 0:
            ax0, ay0, az0 = sh_l[0], sh_l[1], sh_l[2]
            bx0, by0, bz0 = elb_l[0], elb_l[1], elb_l[2]
            ra, rb = arm_r * 0.92, arm_r * 0.80
        elif seg_i == 1:
            ax0, ay0, az0 = elb_l[0], elb_l[1], elb_l[2]
            bx0, by0, bz0 = wri_l[0], wri_l[1], wri_l[2]
            ra, rb = arm_r * 0.80, wrist_r
        elif seg_i == 2:
            ax0, ay0, az0 = sh_r[0], sh_r[1], sh_r[2]
            bx0, by0, bz0 = elb_r[0], elb_r[1], elb_r[2]
            ra, rb = arm_r * 0.92, arm_r * 0.80
        else:
            ax0, ay0, az0 = elb_r[0], elb_r[1], elb_r[2]
            bx0, by0, bz0 = wri_r[0], wri_r[1], wri_r[2]
            ra, rb = arm_r * 0.80, wrist_r

        sx, sy, sz = bx0 - ax0, by0 - ay0, bz0 - az0
        sl2 = max(1e-5, sx * sx + sy * sy + sz * sz)
        t = ((px - ax0) * sx + (py - ay0) * sy + (pz - az0) * sz) / sl2
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
        cx, cy, cz = ax0 + sx * t, ay0 + sy * t, az0 + sz * t
        vx, vy, vz = px - cx, py - cy, pz - cz
        d = math.sqrt(vx * vx + vy * vy + vz * vz)
        r_t = ra + (rb - ra) * t
        phi_c = d - r_t
        if phi_c < best_phi:
            best_phi = phi_c
            if d > 1e-5:
                bnx, bny, bnz = vx / d, vy / d, vz / d

    return best_phi, bnx, bny, bnz


@jit_fast(cache=True)
def _eval_single_side_arm_arc_scalar(
    rx0: float,
    ry0: float,
    rz0: float,
    arm_params: np.ndarray,
    base_r: int,
    qbc_w: float,
    qbc_x: float,
    qbc_y: float,
    qbc_z: float,
    arm_r: float,
    is_cloth: int,
    is_long_sleeve: int,
) -> Tuple[float, float, float]:
    """
    Unified C1-tangent studio arm diffeomorphism (exact parity with Phase 76/78 leg arc!):
      - `s <= -d_sh`: exact rigid clavicle/chest frame (`S + rot(q_bc, r0)`)
      - `-d_sh < s < +d_sh`: inscribed circular-arc glenohumeral shoulder bend (`C_sh`, `R_sh`)
        with strictly C2 monotonic inner-fold soft-tissue compression + smooth axial roll handoff.
      - `s >= +d_sh`: orthonormal Bishop humerus shaft (monotonic `prox_tw` roll unwinding) ->
        strictly C2 monotonic circular-arc deep elbow (`0..145 deg`, ZERO hard-clamp fold!) ->
        orthonormal Bishop forearm shaft with full smooth `fore_tw` pronation/supination.
    """
    t0x, t0y, t0z = arm_params[base_r + 1, 0], arm_params[base_r + 1, 1], arm_params[base_r + 1, 2]
    o0x, o0y, o0z = arm_params[base_r + 2, 0], arm_params[base_r + 2, 1], arm_params[base_r + 2, 2]
    h0x, h0y, h0z = arm_params[base_r + 3, 0], arm_params[base_r + 3, 1], arm_params[base_r + 3, 2]

    Sx, Sy, Sz = arm_params[base_r + 4, 0], arm_params[base_r + 4, 1], arm_params[base_r + 4, 2]
    Ex, Ey, Ez = arm_params[base_r + 5, 0], arm_params[base_r + 5, 1], arm_params[base_r + 5, 2]
    t1x, t1y, t1z = arm_params[base_r + 6, 0], arm_params[base_r + 6, 1], arm_params[base_r + 6, 2]
    t2x, t2y, t2z = arm_params[base_r + 7, 0], arm_params[base_r + 7, 1], arm_params[base_r + 7, 2]
    o1x, o1y, o1z = arm_params[base_r + 8, 0], arm_params[base_r + 8, 1], arm_params[base_r + 8, 2]
    o2x, o2y, o2z = arm_params[base_r + 9, 0], arm_params[base_r + 9, 1], arm_params[base_r + 9, 2]
    hax, hay, haz = arm_params[base_r + 10, 0], arm_params[base_r + 10, 1], arm_params[base_r + 10, 2]
    eb2x, eb2y, eb2z = arm_params[base_r + 11, 0], arm_params[base_r + 11, 1], arm_params[base_r + 11, 2]
    mbx, mby, mbz = arm_params[base_r + 12, 0], arm_params[base_r + 12, 1], arm_params[base_r + 12, 2]
    box, boy, boz = arm_params[base_r + 13, 0], arm_params[base_r + 13, 1], arm_params[base_r + 13, 2]

    L1 = arm_params[base_r + 14, 0]
    L2 = arm_params[base_r + 14, 1]
    L1p = arm_params[base_r + 14, 2]
    L2p = arm_params[base_r + 15, 0]
    theta = arm_params[base_r + 15, 1]
    fore_tw = arm_params[base_r + 15, 2]
    prox_tw = arm_params[base_r + 16, 0]
    theta_sh = arm_params[base_r + 16, 1]
    sh_tw_exit = arm_params[base_r + 16, 2]

    o_shux, o_shuy, o_shuz = arm_params[base_r + 19, 0], arm_params[base_r + 19, 1], arm_params[base_r + 19, 2]
    h_shx, h_shy, h_shz = arm_params[base_r + 20, 0], arm_params[base_r + 20, 1], arm_params[base_r + 20, 2]
    o_sh0x, o_sh0y, o_sh0z = arm_params[base_r + 21, 0], arm_params[base_r + 21, 1], arm_params[base_r + 21, 2]
    h_sh0x, h_sh0y, h_sh0z = arm_params[base_r + 22, 0], arm_params[base_r + 22, 1], arm_params[base_r + 22, 2]
    mbshx, mbshy, mbshz = arm_params[base_r + 23, 0], arm_params[base_r + 23, 1], arm_params[base_r + 23, 2]
    boshx, boshy, boshz = arm_params[base_r + 24, 0], arm_params[base_r + 24, 1], arm_params[base_r + 24, 2]
    d_sh = arm_params[base_r + 25, 0]
    R_sh = arm_params[base_r + 25, 1]
    Cshx, Cshy, Cshz = arm_params[base_r + 26, 0], arm_params[base_r + 26, 1], arm_params[base_r + 26, 2]

    s = rx0 * t0x + ry0 * t0y + rz0 * t0z
    rpx = rx0 - s * t0x
    rpy = ry0 - s * t0y
    rpz = rz0 - s * t0z

    if s <= -d_sh:
        drx, dry, drz = _q_rot_s(qbc_w, qbc_x, qbc_y, qbc_z, rx0, ry0, rz0)
        return Sx + drx, Sy + dry, Sz + drz

    if s < d_sh:
        u_sh = s / max(1e-5, d_sh)
        t_u = 0.5 * (u_sh + 1.0)
        w_tw_sh = t_u * t_u * (3.0 - 2.0 * t_u)
        ang_tw_sh = sh_tw_exit * w_tw_sh
        ct_s = math.cos(ang_tw_sh)
        st_s = math.sin(ang_tw_sh)

        p_out_sh = rpx * o_sh0x + rpy * o_sh0y + rpz * o_sh0z
        p_lat_sh = rpx * h_sh0x + rpy * h_sh0y + rpz * h_sh0z
        p_out_tw = p_out_sh * ct_s - p_lat_sh * st_s
        p_lat_tw = p_out_sh * st_s + p_lat_sh * ct_s

        if theta_sh < 0.03:
            s_sc = s * (L1p / max(1e-5, L1)) if s > 0.0 else s
            pax = Sx + s_sc * t1x + p_out_tw * o_shux + p_lat_tw * h_shx
            pay = Sy + s_sc * t1y + p_out_tw * o_shuy + p_lat_tw * h_shy
            paz = Sz + s_sc * t1z + p_out_tw * o_shuz + p_lat_tw * h_shz
            return pax, pay, paz

        phi_sh = u_sh * (0.5 * theta_sh)
        cph = math.cos(phi_sh)
        sph = math.sin(phi_sh)
        nshx = cph * boshx + sph * mbshx
        nshy = cph * boshy + sph * mbshy
        nshz = cph * boshz + sph * mbshz
        bell_sh = 0.5 * (1.0 + math.cos(math.pi * u_sh))
        bell_sq = bell_sh * bell_sh

        r_in_sh = (0.28 if is_cloth == 1 else 0.42) * arm_r
        if p_out_tw >= 0.0:
            r_eff_sh = R_sh + p_out_tw
        else:
            p_max_sh = max(0.24 * arm_r, R_sh - r_in_sh)
            p_knee_sh = 0.65 * p_max_sh
            if (-p_out_tw) > p_knee_sh:
                k_sh = max(1e-4, 0.35 * p_max_sh)
                ex_sh = (-p_out_tw) - p_knee_sh
                p_sat_sh = -(p_knee_sh + k_sh * (ex_sh / (ex_sh + k_sh)))
                p_eff_sh = p_out_tw * (1.0 - bell_sq) + p_sat_sh * bell_sq
                r_eff_sh = R_sh + p_eff_sh
            else:
                r_eff_sh = R_sh + p_out_tw

        pax = Cshx + r_eff_sh * nshx + p_lat_tw * h_shx
        pay = Cshy + r_eff_sh * nshy + p_lat_tw * h_shy
        paz = Cshz + r_eff_sh * nshz + p_lat_tw * h_shz
        return pax, pay, paz

    sin_h = max(1e-4, math.sin(0.5 * theta))
    tan_h = math.tan(min(1.24, 0.5 * theta))
    d_bend = max(arm_r * (0.98 if is_cloth == 1 else 0.94), arm_r * (1.16 if is_cloth == 1 else 1.12) * tan_h)
    if d_bend > L1 * 0.52:
        d_bend = L1 * 0.52
    if d_bend > L2 * 0.46:
        d_bend = L2 * 0.46
    R_c = d_bend / max(1e-4, tan_h)
    Cax = Ex - (d_bend / sin_h) * box
    Cay = Ey - (d_bend / sin_h) * boy
    Caz = Ez - (d_bend / sin_h) * boz

    d_comp = d_bend * 1.46
    d_comp_span = max(1e-4, d_comp - d_bend)
    r_in_floor = (0.30 if is_cloth == 1 else 0.42) * arm_r
    p_max_in = max((0.28 if is_cloth == 1 else 0.22) * arm_r, R_c - r_in_floor)
    p_knee_in = 0.72 * p_max_in
    k_in_sat = max(1e-4, 0.28 * p_max_in)

    h_dot_eb2 = hax * eb2x + hay * eb2y + haz * eb2z
    d = s - L1
    p_out = rpx * o0x + rpy * o0y + rpz * o0z
    p_lat = rpx * h0x + rpy * h0y + rpz * h0z
    r_loc = math.sqrt(p_out * p_out + p_lat * p_lat)

    use_elbow_arc = (is_cloth == 0) or (is_long_sleeve == 1)
    p_out_c = p_out
    if use_elbow_arc and theta > 0.03 and p_out < -p_knee_in and abs(d) < d_comp:
        if abs(d) <= d_bend:
            w_comp = 1.0
        else:
            uc = (d_comp - abs(d)) / d_comp_span
            w_comp = uc * uc * uc * (10.0 + uc * (-15.0 + 6.0 * uc))
        ex_in = (-p_out) - p_knee_in
        p_sat = -(p_knee_in + k_in_sat * (ex_in / (ex_in + k_in_sat)))
        p_out_c = p_out * (1.0 - w_comp) + p_sat * w_comp

    if (not use_elbow_arc) or theta < 0.03 or abs(d) >= d_bend:
        if d <= 0.0 or (not use_elbow_arc):
            tw_span = max(1e-4, 0.68 * L1 + d_sh)
            tw_u = (0.68 * L1 - s) / tw_span
            if tw_u < 0.0:
                tw_u = 0.0
            elif tw_u > 1.0:
                tw_u = 1.0
            tw_w = tw_u * tw_u * (3.0 - 2.0 * tw_u)
            ang_ptw = prox_tw * tw_w
            ct_p = math.cos(ang_ptw)
            st_p = math.sin(ang_ptw)
            c_o1 = p_out_c * ct_p - p_lat * st_p
            c_h1 = p_out_c * st_p + p_lat * ct_p
            s_sc = s * (L1p / max(1e-5, L1))
            pax = Sx + s_sc * t1x + c_o1 * o1x + c_h1 * hax
            pay = Sy + s_sc * t1y + c_o1 * o1y + c_h1 * hay
            paz = Sz + s_sc * t1z + c_o1 * o1z + c_h1 * haz
        else:
            f_frac = d / max(1e-5, L2)
            if f_frac < 0.0:
                f_frac = 0.0
            elif f_frac > 1.0:
                f_frac = 1.0
            tw_u = (f_frac - 0.10) / 0.68
            if tw_u < 0.0:
                tw_u = 0.0
            elif tw_u > 1.0:
                tw_u = 1.0
            tw_w = tw_u * tw_u * (3.0 - 2.0 * tw_u)
            ang_tw = fore_tw * tw_w
            ct = math.cos(ang_tw)
            st = math.sin(ang_tw)
            cb_lat = h_dot_eb2 * p_lat
            c_o2 = p_out_c * ct - cb_lat * st
            c_eb = p_out_c * st + cb_lat * ct
            d_sc = d * (L2p / max(1e-5, L2))
            pax = Ex + d_sc * t2x + c_o2 * o2x + c_eb * eb2x
            pay = Ey + d_sc * t2y + c_o2 * o2y + c_eb * eb2y
            paz = Ez + d_sc * t2z + c_o2 * o2z + c_eb * eb2z
    else:
        u_e = d / d_bend
        phi_arc = u_e * (0.5 * theta)
        cp = math.cos(phi_arc)
        sp = math.sin(phi_arc)
        nox = cp * box + sp * mbx
        noy = cp * boy + sp * mby
        noz = cp * boz + sp * mbz
        bell_o = 0.5 * (1.0 + math.cos(math.pi * u_e))
        olec_gain = 0.14 if is_cloth == 1 else 0.13
        if p_out >= 0.0:
            w_out_ang = math.pow(p_out / max(1e-5, r_loc), 1.5)
            olec_bump = olec_gain * r_loc * sin_h * math.pow(bell_o, 1.5) * w_out_ang
            r_eff_arc = R_c + p_out + olec_bump
        else:
            r_eff_arc = R_c + p_out_c
        pax = Cax + r_eff_arc * nox + p_lat * hax
        pay = Cay + r_eff_arc * noy + p_lat * hay
        paz = Caz + r_eff_arc * noz + p_lat * haz

    return pax, pay, paz


@jit_fast(cache=True)
def deform_bare_body_numba(
    dqs_verts: np.ndarray,
    rest_verts: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    side_vidx_l: np.ndarray,
    side_vidx_r: np.ndarray,
    arm_params: np.ndarray,
    arm_quats: np.ndarray,
    chest_axes: np.ndarray,
    bone_cfg: np.ndarray,
    arm_r: float,
) -> np.ndarray:
    """Unified studio bare-body shoulder + arm + deep-elbow + wrist diffeomorphism (Numba-jitted)."""
    out = dqs_verts.copy()
    sc_b = bone_cfg[0]
    qsc_w, qsc_x, qsc_y, qsc_z = arm_quats[0, 0], arm_quats[0, 1], arm_quats[0, 2], arm_quats[0, 3]
    has_ext_q = arm_quats.shape[0] >= 9
    has_sl_q = (arm_quats.shape[0] >= 10) and (bone_cfg.shape[0] >= 12)
    sl_b = bone_cfg[11] if has_sl_q else -1
    qsl_w = arm_quats[9, 0] if has_sl_q else qsc_w
    qsl_x = arm_quats[9, 1] if has_sl_q else qsc_x
    qsl_y = arm_quats[9, 2] if has_sl_q else qsc_y
    qsl_z = arm_quats[9, 3] if has_sl_q else qsc_z

    for sd in range(2):
        v_list = side_vidx_l if sd == 0 else side_vidx_r
        m_v = v_list.shape[0]
        c_b = bone_cfg[1 + sd * 5]
        u_b = bone_cfg[2 + sd * 5]
        l_b = bone_cfg[3 + sd * 5]
        tw_b = bone_cfg[4 + sd * 5]
        h_b = bone_cfg[5 + sd * 5]

        base_r = sd * 28
        S0x, S0y, S0z = arm_params[base_r + 0, 0], arm_params[base_r + 0, 1], arm_params[base_r + 0, 2]
        t0x, t0y, t0z = arm_params[base_r + 1, 0], arm_params[base_r + 1, 1], arm_params[base_r + 1, 2]
        L1 = arm_params[base_r + 14, 0]
        L2 = arm_params[base_r + 14, 1]
        d_sh = arm_params[base_r + 25, 0]
        Wx, Wy, Wz = arm_params[base_r + 17, 0], arm_params[base_r + 17, 1], arm_params[base_r + 17, 2]
        W0x = S0x + (L1 + L2) * t0x
        W0y = S0y + (L1 + L2) * t0y
        W0z = S0z + (L1 + L2) * t0z

        qcl_w, qcl_x, qcl_y, qcl_z = arm_quats[1 + sd * 2, 0], arm_quats[1 + sd * 2, 1], arm_quats[1 + sd * 2, 2], arm_quats[1 + sd * 2, 3]
        if has_ext_q:
            qtw_w, qtw_x, qtw_y, qtw_z = arm_quats[5 + sd * 2, 0], arm_quats[5 + sd * 2, 1], arm_quats[5 + sd * 2, 2], arm_quats[5 + sd * 2, 3]
            qh_w, qh_x, qh_y, qh_z = arm_quats[6 + sd * 2, 0], arm_quats[6 + sd * 2, 1], arm_quats[6 + sd * 2, 2], arm_quats[6 + sd * 2, 3]
        else:
            qtw_w, qtw_x, qtw_y, qtw_z = 1.0, 0.0, 0.0, 0.0
            qh_w, qh_x, qh_y, qh_z = 1.0, 0.0, 0.0, 0.0

        arm_end_s = L1 + L2 * 0.86
        wri_fade_s0 = L1 + L2 * 0.72
        wri_fade_span = max(1e-4, L2 * 0.14)

        for ii in range(m_v):
            vi = v_list[ii]
            w_sc = 0.0
            w_sl = 0.0
            w_cl = 0.0
            w_ua = 0.0
            w_la = 0.0
            w_tw = 0.0
            w_hd = 0.0
            w_other = 0.0
            for k in range(4):
                wk = bone_weights[vi, k]
                if wk <= 1e-6:
                    continue
                bk = bone_ids[vi, k]
                if bk == sc_b:
                    w_sc += wk
                elif bk == sl_b:
                    w_sl += wk
                elif bk == c_b:
                    w_cl += wk
                elif bk == u_b:
                    w_ua += wk
                elif bk == l_b:
                    w_la += wk
                elif bk == tw_b:
                    w_tw += wk
                elif bk == h_b:
                    w_hd += wk
                else:
                    w_other += wk

            rx0 = rest_verts[vi, 0] - S0x
            ry0 = rest_verts[vi, 1] - S0y
            rz0 = rest_verts[vi, 2] - S0z
            s = rx0 * t0x + ry0 * t0y + rz0 * t0z

            w_fore = w_tw + w_la
            w_palm = w_hd + w_other
            if has_ext_q and s > L1 + L2 * 0.78 and s < L1 + L2 + arm_r * 0.45 and w_fore > 0.02 and w_palm > 0.02:
                t_hd = w_palm / max(1e-5, w_palm + w_fore)
                qw_w, qw_x, qw_y, qw_z = _q_slerp_s(qtw_w, qtw_x, qtw_y, qtw_z, qh_w, qh_x, qh_y, qh_z, t_hd)
                wx0 = rest_verts[vi, 0] - W0x
                wy0 = rest_verts[vi, 1] - W0y
                wz0 = rest_verts[vi, 2] - W0z
                dwx, dwy, dwz = _q_rot_s(qw_w, qw_x, qw_y, qw_z, wx0, wy0, wz0)
                w_mix = 4.0 * t_hd * (1.0 - t_hd)
                out[vi, 0] = out[vi, 0] * (1.0 - w_mix) + (Wx + dwx) * w_mix
                out[vi, 1] = out[vi, 1] * (1.0 - w_mix) + (Wy + dwy) * w_mix
                out[vi, 2] = out[vi, 2] * (1.0 - w_mix) + (Wz + dwz) * w_mix
                continue

            if w_hd > 0.01 or s <= -d_sh or s > arm_end_s:
                continue

            w_arm_tot = w_ua + w_la + w_tw
            if w_arm_tot <= 0.015:
                continue

            # Smooth C2 fade for any residual non-arm/non-spine weight (NEVER a binary cutoff cliff!)
            w_clean = 1.0
            if w_other > 0.0:
                uo = w_other / 0.30
                if uo >= 1.0:
                    continue
                w_clean = 1.0 - uo * uo * (3.0 - 2.0 * uo)

            u_top = (w_arm_tot - 0.015) / 0.365
            if u_top > 1.0:
                u_top = 1.0
            w_top = u_top * u_top * u_top * (10.0 + u_top * (-15.0 + 6.0 * u_top))

            w_wri_fade = 1.0
            if s > wri_fade_s0:
                uf = (s - wri_fade_s0) / wri_fade_span
                if uf < 0.0:
                    uf = 0.0
                elif uf > 1.0:
                    uf = 1.0
                w_wri_fade = 1.0 - uf * uf * (3.0 - 2.0 * uf)

            # Smoothly blend spine_chest + spine_lower + clavicle into the shoulder base quaternion
            w_sp = max(1e-5, w_sc + w_sl)
            t_sl = w_sl / w_sp
            qsp_w, qsp_x, qsp_y, qsp_z = _q_slerp_s(qsc_w, qsc_x, qsc_y, qsc_z, qsl_w, qsl_x, qsl_y, qsl_z, t_sl)
            w_tor_c = max(1e-5, w_sc + w_sl + w_cl)
            t_cl = w_cl / w_tor_c
            qbc_w, qbc_x, qbc_y, qbc_z = _q_slerp_s(qsp_w, qsp_x, qsp_y, qsp_z, qcl_w, qcl_x, qcl_y, qcl_z, t_cl)
            pax, pay, paz = _eval_single_side_arm_arc_scalar(
                rx0, ry0, rz0, arm_params, base_r,
                qbc_w, qbc_x, qbc_y, qbc_z, arm_r, 0, 1,
            )

            w_eff = w_top * w_wri_fade * w_clean
            out[vi, 0] = out[vi, 0] * (1.0 - w_eff) + pax * w_eff
            out[vi, 1] = out[vi, 1] * (1.0 - w_eff) + pay * w_eff
            out[vi, 2] = out[vi, 2] * (1.0 - w_eff) + paz * w_eff

    return out

@jit_fast(cache=True)
def project_bare_arms_outside_ribcage_numba(
    verts: np.ndarray,
    region_id: np.ndarray,
    t_pos: np.ndarray,
    chest_right: np.ndarray,
    chest_up: np.ndarray,
    chest_fwd: np.ndarray,
    torso_cy: float,
    torso_radii: np.ndarray,
    arm_r: float,
) -> np.ndarray:
    """Softly keeps bare arm & hand vertices from clipping inside the ribcage ellipsoid."""
    out = verts.copy()
    n = verts.shape[0]
    rx = max(1e-3, torso_radii[0] * 0.96)
    ry = max(1e-3, torso_radii[1] * 0.96)
    rz = max(1e-3, torso_radii[2] * 0.96)
    cx = t_pos[0] + chest_up[0] * torso_cy
    cy = t_pos[1] + chest_up[1] * torso_cy
    cz = t_pos[2] + chest_up[2] * torso_cy
    margin = arm_r * 0.05

    for i in range(n):
        if region_id[i] == 0:
            continue
        dx = out[i, 0] - cx
        dy = out[i, 1] - cy
        dz = out[i, 2] - cz
        lx = dx * chest_right[0] + dy * chest_right[1] + dz * chest_right[2]
        ly = dx * chest_up[0] + dy * chest_up[1] + dz * chest_up[2]
        lz = dx * chest_fwd[0] + dy * chest_fwd[1] + dz * chest_fwd[2]
        # Phase 65 C2-smooth vertical fade (`0.42*ry .. 0.62*ry`) + smooth penetration barrier (ZERO C0 ridge!)
        if ly >= ry * 0.62:
            continue
        w_ly = 1.0
        if ly > ry * 0.42:
            ty = (ry * 0.62 - ly) / max(1e-5, ry * 0.20)
            w_ly = ty * ty * ty * (10.0 + ty * (-15.0 + 6.0 * ty))
        qx, qy, qz = lx / rx, ly / ry, lz / rz
        k0 = math.sqrt(qx * qx + qy * qy + qz * qz)
        if k0 >= 1.12 or k0 < 1e-5:
            continue
        gx, gy, gz = lx / (rx * rx), ly / (ry * ry), lz / (rz * rz)
        k1 = max(1e-6, math.sqrt(gx * gx + gy * gy + gz * gz))
        phi = k0 * (k0 - 1.0) / k1
        band = max(margin * 2.4, arm_r * 0.14)
        if phi < band:
            d_pen = margin - phi
            if d_pen > 0.0:
                s_c = (band - phi) / max(1e-5, band - margin)
                if s_c > 1.0:
                    s_c = 1.0
                w_c = s_c * s_c * s_c * (10.0 + s_c * (-15.0 + 6.0 * s_c))
                push = d_pen * 0.85 * w_ly * (0.35 + 0.65 * w_c)
            else:
                t_b = (band - phi) / max(1e-5, band - margin)
                push = (t_b * t_b * t_b) * (margin * 0.22) * w_ly
            if push > 1e-6:
                nx = (gx * chest_right[0] + gy * chest_up[0] + gz * chest_fwd[0]) / k1
                ny = (gx * chest_right[1] + gy * chest_up[1] + gz * chest_fwd[1]) / k1
                nz = (gx * chest_right[2] + gy * chest_up[2] + gz * chest_fwd[2]) / k1
                out[i, 0] += nx * push
                out[i, 1] += ny * push
                out[i, 2] += nz * push
    return out


@jit_fast(cache=True)
def project_bare_arms_outside_bust_numba(
    verts: np.ndarray,
    region_id: np.ndarray,
    t_pos: np.ndarray,
    chest_right: np.ndarray,
    chest_up: np.ndarray,
    chest_fwd: np.ndarray,
    bust_params: np.ndarray,
    arm_r: float,
) -> np.ndarray:
    """
    Phase 134: Smoothly keeps bare arm & hand vertices (`region_id in (1, 2, 3, 4)`) outside
    bilateral anterior female bust ellipsoids in posed chest-local coordinates (`0.0000u` at Rest).
    """
    out = verts.copy()
    if bust_params.shape[0] < 6 or bust_params[5] <= 1e-3:
        return out
    n = verts.shape[0]
    xc, yc, zc = bust_params[0], bust_params[1], bust_params[2]
    rx, ry, rz = max(1e-3, bust_params[3]), max(1e-3, bust_params[4]), max(1e-3, bust_params[5])
    margin = arm_r * 0.08
    band = max(margin * 2.4, arm_r * 0.20)
    for i in range(n):
        r_i = region_id[i]
        if r_i != 1 and r_i != 2 and r_i != 3 and r_i != 4:
            continue
        dx = out[i, 0] - t_pos[0]
        dy = out[i, 1] - t_pos[1]
        dz = out[i, 2] - t_pos[2]
        lx = dx * chest_right[0] + dy * chest_right[1] + dz * chest_right[2]
        ly = dx * chest_up[0] + dy * chest_up[1] + dz * chest_up[2]
        lz = dx * chest_fwd[0] + dy * chest_fwd[1] + dz * chest_fwd[2]
        if lz < zc - rz * 0.65:
            continue
        sx = -1.0 if lx < 0.0 else 1.0
        ex, ey, ez = lx - sx * xc, ly - yc, lz - zc
        qx, qy, qz = ex / rx, ey / ry, ez / rz
        k0 = math.sqrt(qx * qx + qy * qy + qz * qz)
        if k0 >= 1.18 or k0 < 1e-5:
            continue
        gx, gy, gz = ex / (rx * rx), ey / (ry * ry), ez / (rz * rz)
        k1 = max(1e-6, math.sqrt(gx * gx + gy * gy + gz * gz))
        phi = k0 * (k0 - 1.0) / k1
        if phi < band:
            d_pen = margin - phi
            if d_pen > 0.0:
                s_c = (band - phi) / max(1e-5, band - margin)
                if s_c > 1.0:
                    s_c = 1.0
                w_c = s_c * s_c * s_c * (10.0 + s_c * (-15.0 + 6.0 * s_c))
                push = d_pen * 0.88 * (0.35 + 0.65 * w_c)
            else:
                t_b = (band - phi) / max(1e-5, band - margin)
                push = (t_b * t_b * t_b) * (margin * 0.24)
            if push > 1e-6:
                nx = (gx * chest_right[0] + gy * chest_up[0] + gz * chest_fwd[0]) / k1
                ny = (gx * chest_right[1] + gy * chest_up[1] + gz * chest_fwd[1]) / k1
                nz = (gx * chest_right[2] + gy * chest_up[2] + gz * chest_fwd[2]) / k1
                out[i, 0] += nx * push
                out[i, 1] += ny * push
                out[i, 2] += nz * push
    return out


def _precompute_body_cor_pivots(
    rest_verts: np.ndarray,
    sim_tris: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    rest_pose: SkeletonRestPose,
    include_legs: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Phase 94/99: Precomputes Disney CoR pivots for `BareBodyData`, merging co-axial
    `upper_arm_twist_L/R` (and `thigh_twist_L/R` when `include_legs=True`) and anchoring
    ball-socket pivots toward the humeral / femoral heads.
    """
    bids_m = bone_ids.copy()
    u_l, u_r = BONE_INDEX["upper_arm_L"], BONE_INDEX["upper_arm_R"]
    la_l, la_r = BONE_INDEX["lower_arm_L"], BONE_INDEX["lower_arm_R"]
    sc_b = BONE_INDEX["spine_chest"]
    for _bk in ("upper_arm_twist_L", "upper_arm_twist_prox_L", "upper_arm_twist_dist_L", "elbow_helper_L"):
        bids_m[bids_m == BONE_INDEX[_bk]] = u_l
    for _bk in ("upper_arm_twist_R", "upper_arm_twist_prox_R", "upper_arm_twist_dist_R", "elbow_helper_R"):
        bids_m[bids_m == BONE_INDEX[_bk]] = u_r
    h_l, h_r = BONE_INDEX["hand_L"], BONE_INDEX["hand_R"]
    for _bk in ("forearm_twist_L", "forearm_twist_prox_L", "forearm_twist_dist_L"):
        bids_m[bids_m == BONE_INDEX[_bk]] = la_l
    for _bk in ("forearm_twist_R", "forearm_twist_prox_R", "forearm_twist_dist_R"):
        bids_m[bids_m == BONE_INDEX[_bk]] = la_r
    # Phase 107A: Merge wrist-adjacent carpal/thumb-CMC bones into `hand_L/R` for CoR pivot grouping ONLY
    # when the vertex also carries forearm weight, eliminating the 2.35u CoR pivot jump across a 0.14u wrist edge!
    for h_b, la_b, cmc_k in ((h_l, la_l, "thumb_cmc_L"), (h_r, la_r, "thumb_cmc_R")):
        cmc_b = BONE_INDEX[cmc_k]
        has_la = np.sum(np.where(bids_m == la_b, bone_weights, 0.0), axis=1) > 0.05
        m_w_cmc = has_la[:, None] & (bids_m == cmc_b)
        bids_m[m_w_cmc] = h_b
    bids_m[bids_m == BONE_INDEX["deltoid_helper_L"]] = BONE_INDEX["clavicle_L"]
    bids_m[bids_m == BONE_INDEX["deltoid_helper_R"]] = BONE_INDEX["clavicle_R"]
    bids_m[bids_m == BONE_INDEX["pec_helper_L"]] = sc_b
    bids_m[bids_m == BONE_INDEX["pec_helper_R"]] = sc_b
    stm_b = BONE_INDEX["spine_thoracic_mid"]
    sl_b = BONE_INDEX["spine_lower"]
    nk_lo_b, nk_b, nk_hi_b, hd_b = (
        BONE_INDEX["neck_lower"], BONE_INDEX["neck"], BONE_INDEX["neck_upper"], BONE_INDEX["head"],
    )
    socket_anchors: List[Tuple[int, Tuple[int, ...], np.ndarray, float]] = [
        (u_l, (sc_b, stm_b, sl_b, BONE_INDEX["clavicle_L"]), rest_pose.bone_heads[u_l], 0.78),
        (u_r, (sc_b, stm_b, sl_b, BONE_INDEX["clavicle_R"]), rest_pose.bone_heads[u_r], 0.78),
        # Phase 107A: Radiocarpal wrist & cervical spine CoR anchors (eliminates 5.13x wrist tear & neck shear!)
        (h_l, (la_l,), rest_pose.bone_heads[h_l], 0.92),
        (h_r, (la_r,), rest_pose.bone_heads[h_r], 0.92),
        (nk_b, (sc_b, nk_lo_b), rest_pose.bone_heads[nk_b], 0.75),
        (hd_b, (nk_b, nk_hi_b), rest_pose.bone_heads[hd_b], 0.75),
    ]
    # Phase 108: Anchor thumb-CMC, thumb MCP, and all 4 finger MCP + PIP joints cleanly to their true bone pivots
    # (eliminates the 4.52x / 18.07x thumb-web CoR jump & stiff knuckle creases on fist curls!)
    for _sfx_h, _hb_h in (("L", h_l), ("R", h_r)):
        _tcmc = BONE_INDEX[f"thumb_cmc_{_sfx_h}"]
        _tmcp = BONE_INDEX[f"thumb_{_sfx_h}"]
        socket_anchors.append((_tcmc, (_hb_h,), rest_pose.bone_heads[_tcmc], 0.94))
        socket_anchors.append((_tmcp, (_tcmc, _hb_h), rest_pose.bone_heads[_tmcp], 0.90))
        if f"thumb_tip_{_sfx_h}" in BONE_INDEX:
            _ttip = BONE_INDEX[f"thumb_tip_{_sfx_h}"]
            socket_anchors.append((_ttip, (_tmcp,), rest_pose.bone_heads[_ttip], 0.88))
        for _dg in ("index", "middle", "ring", "pinky"):
            _bmcp = BONE_INDEX[f"{_dg}_{_sfx_h}"]
            socket_anchors.append((_bmcp, (_hb_h,), rest_pose.bone_heads[_bmcp], 0.90))
            if f"{_dg}_pip_{_sfx_h}" in BONE_INDEX:
                _bpip = BONE_INDEX[f"{_dg}_pip_{_sfx_h}"]
                socket_anchors.append((_bpip, (_bmcp,), rest_pose.bone_heads[_bpip], 0.90))
    if include_legs:
        t_l, t_r = BONE_INDEX["thigh_L"], BONE_INDEX["thigh_R"]
        s_l, s_r = BONE_INDEX["shin_L"], BONE_INDEX["shin_R"]
        f_l, f_r = BONE_INDEX["foot_L"], BONE_INDEX["foot_R"]
        pel_b = BONE_INDEX["pelvis"]
        sll_b = BONE_INDEX["spine_lumbar_low"]
        for _bk in ("thigh_twist_L", "thigh_twist_prox_L", "thigh_twist_dist_L", "knee_helper_L"):
            bids_m[bids_m == BONE_INDEX[_bk]] = t_l
        for _bk in ("thigh_twist_R", "thigh_twist_prox_R", "thigh_twist_dist_R", "knee_helper_R"):
            bids_m[bids_m == BONE_INDEX[_bk]] = t_r
        for _bk in ("glute_helper_L", "glute_helper_R", "hip_flesh_helper_L", "hip_flesh_helper_R"):
            bids_m[bids_m == BONE_INDEX[_bk]] = pel_b
        socket_anchors.append((t_l, (pel_b, sll_b, sl_b), rest_pose.bone_heads[t_l], 0.88))
        socket_anchors.append((t_r, (pel_b, sll_b, sl_b), rest_pose.bone_heads[t_r], 0.88))
        socket_anchors.append((f_l, (s_l,), rest_pose.bone_heads[f_l], 0.85))
        socket_anchors.append((f_r, (s_r,), rest_pose.bone_heads[f_r], 0.85))
    return precompute_cor_pivots(
        rest_verts, sim_tris, bids_m, bone_weights,
        n_bones=len(rest_pose.bone_heads), sigma=0.10,
        socket_anchors=tuple(socket_anchors),
    )


def build_bare_anatomical_body(
    config: Any,
    scale_factor: float = 100.0,
    subdiv_levels: int = 2,
    *,
    include_legs: bool = False,
) -> BareBodyData:
    """
    Builds a garment-independent, watertight 16-gon/12-gon bare anatomical human upper body
    with integrated 3D neck, broad spherical deltoid shoulders, natural V-tapered torso,
    waist tuck inside trousers, and calibrated hand AO (`1.0` base).
    """
    # Balanced 28-degree A-pose (equal excursion between Idle 80° and Waving -18° / Pointing 0°!)
    rest = _compute_rest_skeleton(scale_factor, config, a_pose_deg=28.0)
    bp = config.get_body_params() if hasattr(config, "get_body_params") else {
        "torso_w": 1.0, "torso_h": 1.0, "head_scale": 1.0, "arm_len": 1.0, "leg_len": 1.0, "limb_thick": 1.0,
    }
    tw_2d = 0.58 * float(scale_factor) * float(bp.get("torso_w", 1.0))
    th = float(rest.torso_h)
    _, _, sh_x_2d, _, _, _, _, _ = _get_shoulder_specs(tw_2d, th, 0.0, config)
    w_nk_mid, _, _, _, vis_neck = get_neck_specs(float(scale_factor), config)

    td_base_ref = max(min(tw_2d * 0.34, sh_x_2d * 0.85, th * 0.365), th * 0.23)
    td_base = compute_torso_depth_base(tw_2d, sh_x_2d, th, config)
    ar_raw = float(rest.arm_r) * 0.90
    ar_lo = td_base_ref / 4.26
    ar_hi = float(rest.uarm_len) * 0.435
    rest.arm_r = max(min(ar_lo, ar_hi), min(ar_hi, ar_raw))
    ar = float(rest.arm_r)

    body_sex = resolve_body_sex(config)
    bust_size, bust_fullness, bust_spacing = resolve_bust_params(config)
    is_child = (getattr(config, "body_type", None) == BodyType.CHILD) or (getattr(config, "character_id", "") == "child")
    is_fem = (body_sex == "female") and (not is_child)

    # Anatomical glenohumeral ball center tucked cleanly inside the rounded shoulder dome
    # Phase 134/135/137: Graceful narrower biacromial shoulder span on female builds (~1.12x Idle shoulder/hip!)
    sh_x_hyb = float(sh_x_2d) * (0.825 if is_fem else (0.955 if is_child else 0.985))
    sh_y_hyb = float(th) * (0.342 if is_fem else 0.348)
    for is_l_s, ck, uk, lk, hk, d_keys in (
        (
            True, "clavicle_L", "upper_arm_L", "lower_arm_L", "hand_L",
            (
                "forearm_twist_L", "metacarpal_ulnar_L", "thumb_cmc_L",
                "thumb_L", "index_L", "middle_L", "ring_L", "pinky_L",
                "index_pip_L", "middle_pip_L", "ring_pip_L", "pinky_pip_L",
                "thumb_tip_L", "index_tip_L", "middle_tip_L", "ring_tip_L", "pinky_tip_L",
            ),
        ),
        (
            False, "clavicle_R", "upper_arm_R", "lower_arm_R", "hand_R",
            (
                "forearm_twist_R", "metacarpal_ulnar_R", "thumb_cmc_R",
                "thumb_R", "index_R", "middle_R", "ring_R", "pinky_R",
                "index_pip_R", "middle_pip_R", "ring_pip_R", "pinky_pip_R",
                "thumb_tip_R", "index_tip_R", "middle_tip_R", "ring_tip_R", "pinky_tip_R",
            ),
        ),
    ):
        sx_s = -1.0 if is_l_s else 1.0
        old_sh = rest.bone_heads[BONE_INDEX[uk]].copy()
        new_sh = np.array([sx_s * sh_x_hyb, sh_y_hyb, 0.0], dtype=np.float32)
        d_shift = new_sh - old_sh
        for bk in (uk, lk, hk) + d_keys:
            rest.bone_heads[BONE_INDEX[bk]] = rest.bone_heads[BONE_INDEX[bk]] + d_shift
        cd = new_sh - rest.bone_heads[BONE_INDEX[ck]]
        rest.bone_dirs[BONE_INDEX[ck]] = cd / max(1e-5, float(np.linalg.norm(cd)))

    cc_t = 1.028
    m_arm = _resolve_3d_arm_muscle(config)
    (
        hw_chest, hw_waist, hw_hip, hw_hem, hem_turn,
        waist_td_f, waist_td_b,
        hip_td_f, hip_td_b,
        hem_td_f, hem_td_b,
        chest_td_f,
    ) = _compute_torso_profile_envelope(config, sh_x_2d, td_base, cc_t=cc_t)

    # Match jeans pelvis envelope (`hw_hem * hem_turn * 0.945`) and tuck bare abdomen cleanly INSIDE jeans!
    hw_jeans = hw_hem * hem_turn * 0.945
    z_jeans_f = min(float(rest.leg_r) * 1.48 * 1.016, hem_td_f * hem_turn * 0.915)
    z_jeans_b = min(float(rest.leg_r) * 1.56 * 1.016, hem_td_b * hem_turn * 0.925)

    # Phase 135 / 138: True Pixar female high-waist hourglass (natural ribcage -> crisp high waist -> early smooth iliac curve)
    waist_taper = 0.93 if is_child else (0.770 if is_fem else 0.855)
    hw_chest_b = max(hw_chest * (0.935 if is_fem else 0.95), sh_x_hyb * (0.905 if is_fem else 0.88) * cc_t)
    hw_rib_b = hw_chest_b * (0.905 if is_fem else 0.925)
    hw_waist_b = min(hw_jeans * (0.80 if is_fem else 0.95), hw_chest_b * waist_taper)
    hw_iliac_b = min(hw_jeans * (0.99 if is_fem else 0.93), hw_waist_b * (1.18 if is_fem else 1.03))
    hw_tuck_b = hw_jeans * 0.84
    hw_bot_b = hw_jeans * 0.78

    y_hem = -th * 0.50
    axilla_y = max(th * 0.14, sh_y_hyb - ar * 0.88)
    y_rib_low = th * 0.025
    y_imf = y_rib_low + (axilla_y - y_rib_low) * 0.34
    y_bust = y_rib_low + (axilla_y - y_rib_low) * 0.64
    # Gentler feminine shoulder/acromion slope vs broader level male acromion shelf
    y_sh_top = min(th * (0.462 if is_fem else 0.474), max(th * 0.415, sh_y_hyb + ar * (0.82 if is_fem else 0.92)))

    anat_profile: Optional[AnatomicalProfileSpline] = None
    torso_glute_amps: List[Tuple[float, float]] = [(0.0, 0.0)] * 10
    pec_r4 = 0.14 if (is_fem and bust_size > 1e-4) else 0.24
    pec_r5 = 0.20 if (is_fem and bust_size > 1e-4) else 0.34
    pec_r6 = 0.26 if (is_fem and bust_size > 1e-4) else 0.42
    pec_r7 = 0.24 if (is_fem and bust_size > 1e-4) else 0.44
    pec_r8 = 0.14 if (is_fem and bust_size > 1e-4) else 0.20
    if include_legs:
        anat_profile = build_anatomical_profile_spline(
            config, th, axilla_y, sh_x_hyb, td_base, cc_t,
            hw_rib_b, hw_waist_b, hw_jeans,
            chest_td_f, waist_td_f, waist_td_b, z_jeans_f, z_jeans_b,
        )
        _sp_specs = (
            (-th * 0.440,                        0.00,   0.00),
            (-th * (0.345 if is_fem else 0.365), 0.00,   0.12 if is_fem else 0.10),
            (-th * (0.225 if is_fem else 0.265), 0.00,   0.28 if is_fem else 0.25),
            (-th * (0.085 if is_fem else 0.140), 0.00,   0.48 if is_fem else 0.44),
            (y_rib_low,                          pec_r4, 0.64),
            (y_imf,                              pec_r5, 0.70),
            (y_bust,                             pec_r6, 0.75),
            (axilla_y,                           pec_r7, 0.80),
        )
        torso_levels = []
        torso_glute_amps = []
        for y_s, pec_s, yn_s in _sp_specs:
            smp = anat_profile.eval_at_y(y_s)
            torso_levels.append((smp.y, smp.rx, smp.z_front, smp.z_back, pec_s, yn_s, smp.z_shift))
            torso_glute_amps.append((smp.glute_amp, smp.cleft_amp))
        torso_levels.append((sh_y_hyb, sh_x_hyb * 0.930 * cc_t, td_base * 0.440, td_base * 0.462, pec_r8, 0.90, -td_base * 0.022))
        torso_levels.append((y_sh_top, sh_x_hyb * 0.915 * cc_t, td_base * 0.320, td_base * 0.382, 0.00, 1.00, -td_base * 0.016))
        torso_glute_amps.extend([(0.0, 0.0), (0.0, 0.0)])
    else:
        hw_ax_b = sh_x_hyb * (0.895 if is_fem else 0.915) * cc_t
        torso_levels = [
            (y_hem,       hw_bot_b,                z_jeans_f * 0.78,      z_jeans_b * 0.78,     0.00,   0.00, -td_base * 0.024),
            (-th * 0.445, hw_tuck_b,               z_jeans_f * 0.84,      z_jeans_b * 0.84,     0.00,   0.05, -td_base * 0.020),
            (-th * 0.34,  hw_iliac_b,              hip_td_f * 0.86,       hip_td_b * 0.90,      0.00,   0.22, -td_base * 0.010),
            (-th * 0.14,  hw_waist_b,              waist_td_f * 0.85,     waist_td_b * 0.82,    0.00,   0.44,  td_base * 0.068),
            (y_rib_low,   hw_rib_b,                chest_td_f * 0.93,     td_base * 0.46,       pec_r4, 0.64,  td_base * 0.024),
            (y_imf,       hw_rib_b * 0.66 + hw_ax_b * 0.34, chest_td_f * 0.93 * 0.66 + td_base * 0.495 * 0.34, td_base * 0.467, pec_r5, 0.70, td_base * 0.010),
            (y_bust,      hw_rib_b * 0.36 + hw_ax_b * 0.64, chest_td_f * 0.93 * 0.36 + td_base * 0.495 * 0.64, td_base * 0.474, pec_r6, 0.75, -td_base * 0.002),
            (axilla_y,    hw_ax_b,                 td_base * 0.495,       td_base * 0.480,      pec_r7, 0.80, -td_base * 0.014),
            (sh_y_hyb,    sh_x_hyb * 0.930 * cc_t, td_base * 0.440,       td_base * 0.462,      pec_r8, 0.90, -td_base * 0.022),
            (y_sh_top,    sh_x_hyb * 0.915 * cc_t, td_base * 0.320,       td_base * 0.382,      0.00,   1.00, -td_base * 0.016),
        ]

    builder = _QuadCageBuilder()
    rings: List[List[int]] = []
    skip_set = {(8, 3), (8, 4), (8, 5), (8, 11), (8, 12), (8, 13)}

    top_c_y = th * 0.468
    col_side_y = th * 0.472
    dz_bust_l0 = (td_base * (0.052 + 0.102 * bust_size)) if (is_fem and bust_size > 1e-4) else 0.0
    for r_i, (y_v, hw_x, tdf, tdb, pec, yn, z_sh) in enumerate(torso_levels):
        gl_a, cl_a = torso_glute_amps[r_i]
        coords = _torso_ring_16_coords(y_v, hw_x, tdf, tdb, pec=pec, z_shift=z_sh, glute_amp=gl_a, cleft_amp=cl_a)
        if dz_bust_l0 > 1e-4 and r_i in (5, 6, 7):
            ring_scale = 0.56 if r_i == 5 else (0.94 if r_i == 6 else 0.44)
            dz_r = dz_bust_l0 * ring_scale
            dy_r = (-dz_r * (0.12 + 0.06 * (1.0 - bust_fullness))) if r_i in (5, 6) else 0.0
            dx_splay = dz_r * (0.12 + 0.08 * bust_spacing)
            new_b = []
            for ci, (px, py, pz) in enumerate(coords):
                if ci in (1, 15):
                    sx_b = 1.0 if ci == 1 else -1.0
                    new_b.append((px + sx_b * dx_splay, py + dy_r, pz + dz_r))
                elif ci in (2, 14):
                    sx_b = 1.0 if ci == 2 else -1.0
                    new_b.append((px + sx_b * dx_splay * 0.50, py + dy_r * 0.55, pz + dz_r * 0.50))
                elif ci == 0:
                    new_b.append((px, py, pz - dz_r * 0.10))
                else:
                    new_b.append((px, py, pz))
            coords = new_b
        if r_i == 6:
            # Sweep lateral flank downward below the axillary pole (rings 6 -> 7) so overhead arm raises stay < 2.25x
            coords = [
                (px * 0.978, py - ar * 0.58, pz) if ci in (4, 12) else (
                    (px * 0.986, py - ar * 0.40, pz) if ci in (3, 5, 11, 13) else (px, py, pz)
                )
                for ci, (px, py, pz) in enumerate(coords)
            ]
        elif r_i == 7:
            # Phase 104: Rounded anatomical axillary radius fillet (eliminates sharp 64 deg right-angle armpit notch!)
            z_diag = ar * 0.72
            z_side = ar * 0.46
            new_c = []
            for ci, (px, py, pz) in enumerate(coords):
                if ci in (2, 6, 10, 14):
                    pz_n = math.copysign(max(abs(pz), z_diag), pz) if abs(pz) > 1e-4 else pz
                    new_c.append((px, py + ar * 0.02, pz_n))
                elif ci in (3, 5, 11, 13):
                    pz_n = math.copysign(min(abs(pz), z_side), pz) if abs(pz) > 1e-4 else pz
                    new_c.append((px * 0.968, py - ar * 0.14, pz_n))
                elif ci in (4, 12):
                    new_c.append((px * 0.945, py - ar * 0.22, pz))
                else:
                    new_c.append((px, py, pz))
            coords = new_c
        elif r_i == 8:
            z_mid = ar * 0.84
            new_c = []
            for ci, (px, py, pz) in enumerate(coords):
                if ci in (2, 6, 10, 14):
                    pz_n = math.copysign(max(abs(pz), z_mid), pz) if abs(pz) > 1e-4 else pz
                    new_c.append((px, py, pz_n))
                else:
                    new_c.append((px, py, pz))
            coords = new_c
        elif r_i == 9:
            # Phase 113: True ~20-deg forward-tilted thoracic inlet (suprasternal notch lower than C7!)
            # Eliminates the convex balloon dome between chest & throat while anchoring the S-curved clavicles!
            z_top_d = ar * 0.66
            z_top_s = ar * 0.42
            y_notch_f = th * 0.436
            y_clav_f = th * 0.448
            y_c7_b = th * 0.476
            y_trap_b = th * 0.468
            y_sh_mid = 0.50 * (col_side_y + y_sh_top)
            new_c = []
            for ci, (px, py, pz) in enumerate(coords):
                if ci == 0:
                    new_c.append((px, y_notch_f, td_base * 0.312))
                elif ci == 8:
                    new_c.append((px, y_c7_b, -td_base * 0.382))
                elif ci in (1, 15):
                    new_c.append((px, y_clav_f, td_base * 0.318))
                elif ci in (7, 9):
                    new_c.append((px, y_trap_b, -td_base * 0.354))
                elif ci in (2, 14):
                    pz_n = min(max(abs(pz), z_top_d), td_base * 0.335)
                    new_c.append((px, 0.62 * py + 0.38 * y_clav_f, pz_n))
                elif ci in (6, 10):
                    pz_n = -min(max(abs(pz), z_top_d), td_base * 0.345)
                    new_c.append((px, 0.66 * py + 0.34 * y_sh_mid, pz_n))
                elif ci in (3, 5, 11, 13):
                    pz_n = math.copysign(min(abs(pz), z_top_s), pz)
                    new_c.append((px, py, pz_n))
                else:
                    new_c.append((px, py, 0.0))
            coords = new_c

        w_base = _torso_weights_at_y(yn)
        ring: List[int] = []
        for ci, pt in enumerate(coords):
            if (r_i, ci) in skip_set:
                ring.append(-1)
                continue
            teth = 1.00 if r_i in (0, 1) else 0.72
            ring.append(builder.add_vert(pt, dict(w_base), tether=teth, ao=1.0))
        rings.append(ring)

    uf0, vf0, uf1, vf1 = UV_HYB_TORSO_F
    ub0, vb0, ub1, vb1 = UV_HYB_TORSO_B
    u_fc, v_fc = 0.5 * (uf0 + uf1), 0.5 * (vf0 + vf1)
    u_bc, v_bc = 0.5 * (ub0 + ub1), 0.5 * (vb0 + vb1)
    tor_uv_span = 0.84
    tor_uv_ref = max(1e-4, max(tw_2d, th))

    def _tor_uv(vid: int, is_front: bool) -> Tuple[float, float]:
        vx, vy, _ = builder.verts[vid]
        if is_front:
            u_p = u_fc + (vx / tor_uv_ref) * (uf1 - uf0) * tor_uv_span
            v_p = v_fc - (vy / tor_uv_ref) * (vf1 - vf0) * tor_uv_span
            return (max(uf0 - 0.02, min(uf1 + 0.02, u_p)), max(vf0 - 0.02, min(vf1 + 0.02, v_p)))
        u_p = u_bc - (vx / tor_uv_ref) * (ub1 - ub0) * tor_uv_span
        v_p = v_bc - (vy / tor_uv_ref) * (vb1 - vb0) * tor_uv_span
        return (max(ub0 - 0.02, min(ub1 + 0.02, u_p)), max(vb0 - 0.02, min(vb1 + 0.02, v_p)))

    for r_i in range(len(rings) - 1):
        ra, rb = rings[r_i], rings[r_i + 1]
        for i in range(16):
            j = (i + 1) % 16
            if r_i in (7, 8) and i in (2, 3, 4, 5, 10, 11, 12, 13):
                continue
            is_f = i in (14, 15, 0, 1, 2, 3, 12, 13)
            zn = "hyb_torso_front" if is_f else "hyb_torso_back"
            builder.add_quad(
                ra[i], ra[j], rb[j], rb[i],
                zone=zn,
                uvs=[_tor_uv(v, is_f) for v in (ra[i], ra[j], rb[j], rb[i])],
                is_skin=True,
            )

    # ── Integrated Anatomical 3D Trapezius + Seamless Cylindrical Neck (ZERO horizontal neck-to-torso ledge!) ──
    r_top = rings[-1]
    nk_r_x = min(sh_x_hyb * 0.46, max(tw_2d * 0.135, 0.50 * w_nk_mid * 1.02))
    nk_r_z = min(td_base_ref * 0.32, nk_r_x * 0.88)
    if config is not None and bool(getattr(config, "head_3d", False)):
        _cid_nk = str(getattr(config, "character_id", "") or "").lower()
        _bt_nk = str(getattr(getattr(config, "body_type", None), "value", "")).lower()
        _is_ch_nk = (_cid_nk == "child") or (_bt_nk == "child")
        _is_fem_nk = (resolve_body_sex(config) == "female") and (not _is_ch_nk)
        _is_ath_nk = (_cid_nk == "athlete") or (_bt_nk in ("stocky", "athletic", "muscular"))
        _rx_mul = 0.92 if _is_ch_nk else (1.02 if _is_ath_nk else (0.94 if _is_fem_nk else 0.97))
        _rz_mul = 1.08 if _is_ch_nk else (1.14 if _is_ath_nk else (1.08 if _is_fem_nk else 1.13))
        nk_r_x = min(sh_x_hyb * 0.470, nk_r_x * _rx_mul)
        nk_r_z = min(td_base_ref * 0.355, nk_r_x * 0.94, nk_r_z * _rz_mul)
    # Plumb-aligned anatomical cervical sweep (`r_top -> ring_trap -> ring_nk_base -> ring_nk_mid -> ring_nk_top`):
    # neck base sits slightly posterior over C7/upper thoracic spine and rises cleanly under the mandible!
    nk_zc_top = compute_neck_z_center(tw_2d, config)
    trap_rx = min(sh_x_hyb * (0.58 if is_fem else 0.63), nk_r_x * (1.28 if is_fem else 1.38))
    z_f_top = td_base * 0.312
    z_b_top = td_base * 0.382
    if config is not None and bool(getattr(config, "head_3d", False)):
        # Seat lower cervical C7 column posteriorly over the thoracic spine so anterior throat stays cleanly behind
        # the mandible/chin across all builds (including stocky athlete) with a crisp submental shelf!
        nk_zc_trap = nk_zc_top - nk_r_z * 0.48
        nk_zc_base = nk_zc_top - nk_r_z * 0.42
        nk_zc_mid = nk_zc_top - nk_r_z * 0.18
        z_f_base_3d = min(td_base * 0.262, nk_zc_top + nk_r_z * 0.52)
        z_f_trap_3d = 0.36 * z_f_top + 0.64 * z_f_base_3d
        trap_rz_f = max(nk_r_z * 0.94, z_f_trap_3d - nk_zc_trap)
        nb_zc_eff = min(nk_zc_base, z_f_base_3d - nk_r_z * 0.94)
        nb_rz_f = max(nk_r_z * 0.94, z_f_base_3d - nb_zc_eff)
        nb_rz_b = nk_r_z * 1.02
        trap_rz_b = max(
            nk_r_z * 1.06,
            0.50 * (z_b_top + (nk_r_z * 1.04 - nk_zc_base)) + nk_zc_trap,
            nb_rz_b * 1.08,
        )
    else:
        # Smooth monotonic front-throat sweep for non-welded (`head_3d=False`) bare necks (zero inward V-notch!)
        nk_zc_trap = nk_zc_top * 0.36
        nk_zc_base = nk_zc_top * 0.56
        nk_zc_mid = nk_zc_top * 0.78
        z_f_base = min(z_f_top * 0.88, max(z_f_top * 0.78, nk_zc_base + nk_r_z * 1.04))
        z_f_trap = 0.54 * z_f_top + 0.46 * z_f_base
        trap_rz_f = min(z_f_top - nk_zc_trap, max(nk_r_z * 1.04, z_f_trap - nk_zc_trap))
        trap_rz_b = max(nk_r_z * 1.06, 0.50 * (z_b_top + (nk_r_z * 1.04 - nk_zc_base)) + nk_zc_trap)
        nb_rz_f = max(nk_r_z * 1.02, z_f_base - nk_zc_base)
        nb_rz_b = nk_r_z * 1.04
        nb_zc_eff = nk_zc_base
    y_trap = th * 0.490
    y_nk_base = th * 0.514
    y_nk_top = th * 0.500 + vis_neck + (0.095 if is_fem else 0.075) * float(scale_factor)
    y_nk_mid = 0.50 * (y_nk_base + y_nk_top)
    # Align cervical bone chain (`neck` + `head`) onto the exact lower cervical column center (`nb_zc_eff`)
    # so `neck` and `head` never shear in opposite directions during yaw (refined to exact C1 `portal_zc` when welded)!
    rest.bone_heads[BONE_INDEX["neck"]] = np.array([0.0, y_nk_base, nb_zc_eff], dtype=np.float32)
    rest.bone_heads[BONE_INDEX["head"]] = np.array(
        [0.0, float(rest.bone_heads[BONE_INDEX["head"]][1]), nb_zc_eff],
        dtype=np.float32,
    )

    # Phase 113: Tilt `ring_trap` along the anterior-posterior thoracic inlet (`front=0.474*th, side=0.486*th, back=0.495*th`)
    # and bridge lateral trapezius vertices smoothly to `clavicle_L/R` (14-24%) for crease-free overhead raises!
    _trap_coords_raw = _torso_ring_16_coords(
        y_trap, trap_rx, trap_rz_f, trap_rz_b, pec=0.0, exp_p=2.0, z_shift=nk_zc_trap,
    )
    ring_trap = []
    for _ci_t, (_tx, _ty, _tz) in enumerate(_trap_coords_raw):
        _c_t = math.cos(_ci_t * (2.0 * math.pi / 16.0))
        _ty_tilt = th * (0.486 - 0.012 * _c_t)
        if _ci_t in (3, 4, 5):
            _w_tr_v = {BONE_INDEX["spine_chest"]: 0.64, BONE_INDEX["neck"]: 0.12, BONE_INDEX["clavicle_R"]: 0.24}
        elif _ci_t in (2, 6):
            _w_tr_v = {BONE_INDEX["spine_chest"]: 0.72, BONE_INDEX["neck"]: 0.14, BONE_INDEX["clavicle_R"]: 0.14}
        elif _ci_t in (11, 12, 13):
            _w_tr_v = {BONE_INDEX["spine_chest"]: 0.64, BONE_INDEX["neck"]: 0.12, BONE_INDEX["clavicle_L"]: 0.24}
        elif _ci_t in (10, 14):
            _w_tr_v = {BONE_INDEX["spine_chest"]: 0.72, BONE_INDEX["neck"]: 0.14, BONE_INDEX["clavicle_L"]: 0.14}
        else:
            _w_tr_v = {BONE_INDEX["spine_chest"]: 0.86, BONE_INDEX["neck"]: 0.14}
        ring_trap.append(
            builder.add_vert((_tx, _ty_tilt, _tz), _w_tr_v, tether=1.00, ao=1.00)
        )
    ring_nk_base = [
        builder.add_vert(pt, {BONE_INDEX["spine_chest"]: 0.45, BONE_INDEX["neck"]: 0.55}, tether=1.00, ao=1.00)
        for pt in _torso_ring_16_coords(
            y_nk_base, nk_r_x * 1.08, nb_rz_f, nb_rz_b, pec=0.0, exp_p=2.0, z_shift=nb_zc_eff,
        )
    ]

    # Check whether Phase-3 single-manifold welded Head + Neck + Body is active (`head_3d=True` & no external `.npz` override)
    use_welded_head = False
    welded_head_specs: Optional[Any] = None
    if config is not None and bool(getattr(config, "head_3d", False)):
        from .head_asset import resolve_head_asset_path
        if resolve_head_asset_path(config) is None:
            use_welded_head = True

    if use_welded_head:
        nk_ring_pairs: Tuple[Tuple[List[int], List[int]], ...] = ((r_top, ring_trap), (ring_trap, ring_nk_base))
    else:
        ring_nk_mid = [
            builder.add_vert(pt, {BONE_INDEX["spine_chest"]: 0.12, BONE_INDEX["neck"]: 0.88}, tether=1.00, ao=0.98)
            for pt in _torso_ring_16_coords(
                y_nk_mid, nk_r_x * 1.00, nk_r_z * 0.99, nk_r_z * 0.99, pec=0.0, exp_p=2.0, z_shift=nk_zc_mid,
            )
        ]
        ring_nk_top = [
            builder.add_vert(pt, {BONE_INDEX["neck"]: 1.0}, tether=1.00, ao=0.92)
            for pt in _torso_ring_16_coords(
                y_nk_top, nk_r_x * 1.01, nk_r_z * 1.00, nk_r_z * 1.00, pec=0.0, exp_p=2.0, z_shift=nk_zc_top,
            )
        ]
        nk_ring_pairs = ((r_top, ring_trap), (ring_trap, ring_nk_base), (ring_nk_base, ring_nk_mid), (ring_nk_mid, ring_nk_top))

    for ra, rb in nk_ring_pairs:
        for i in range(16):
            j = (i + 1) % 16
            is_f = i in (12, 13, 14, 15, 0, 1, 2, 3)
            zn = "hyb_torso_front" if is_f else "hyb_torso_back"
            builder.add_quad(
                ra[i], ra[j], rb[j], rb[i],
                zone=zn,
                uvs=[_tor_uv(v, is_f) for v in (ra[i], ra[j], rb[j], rb[i])],
                is_skin=True,
            )

    def _cap_16gon(ring16: Sequence[int], y_c: float, rx_c: float, rz_c: float, zc_c: float, w_c: Dict[int, float], upward: bool, ao_c: float) -> None:
        grid = [[-1] * 5 for _ in range(5)]
        for idx_s, g_ij in enumerate(((0, 0), (1, 0), (2, 0), (3, 0), (4, 0))):
            grid[g_ij[0]][g_ij[1]] = ring16[(14 + idx_s) % 16]
        for idx_s, g_ij in enumerate(((4, 0), (4, 1), (4, 2), (4, 3), (4, 4))):
            grid[g_ij[0]][g_ij[1]] = ring16[(2 + idx_s) % 16]
        for idx_s, g_ij in enumerate(((4, 4), (3, 4), (2, 4), (1, 4), (0, 4))):
            grid[g_ij[0]][g_ij[1]] = ring16[(6 + idx_s) % 16]
        for idx_s, g_ij in enumerate(((0, 4), (0, 3), (0, 2), (0, 1), (0, 0))):
            grid[g_ij[0]][g_ij[1]] = ring16[(10 + idx_s) % 16]
        for gi in (1, 2, 3):
            for gj in (1, 2, 3):
                ux = (gi - 2) * 0.42
                uz = (2 - gj) * 0.42
                grid[gi][gj] = builder.add_vert((ux * rx_c, y_c, uz * rz_c + zc_c), w_c, tether=1.00, ao=ao_c)
        for gi in range(4):
            for gj in range(4):
                v00, v10, v11, v01 = grid[gi][gj], grid[gi + 1][gj], grid[gi + 1][gj + 1], grid[gi][gj + 1]
                q = (v00, v10, v11, v01) if upward else (v00, v01, v11, v10)
                is_f = (gj < 2)
                builder.add_quad(
                    *q,
                    zone="hyb_torso_front" if is_f else "hyb_torso_back",
                    uvs=[_tor_uv(v, is_f) for v in q],
                    is_skin=True,
                )

    if use_welded_head:
        from .head import append_welded_head_and_neck_l0, compute_head_landmark_specs
        welded_head_specs = compute_head_landmark_specs(rest, config, tw_2d, th, y_nk_base, y_nk_top)
        append_welded_head_and_neck_l0(builder, ring_nk_base, rest, welded_head_specs, config)
    else:
        _cap_16gon(ring_nk_top, y_nk_top, nk_r_x * 1.02, nk_r_z * 1.00, nk_zc_top, {BONE_INDEX["neck"]: 1.0}, upward=True, ao_c=0.88)
    sole_y_welded: Optional[float] = None
    if include_legs:
        from .legs import append_welded_bare_legs_and_feet_l0

        def _bare_leg_uv(_vid: int) -> Tuple[float, float]:
            return (float(uf0 + 0.04 * (uf1 - uf0)), float(vf0 + 0.04 * (vf1 - vf0)))

        sole_y_welded = append_welded_bare_legs_and_feet_l0(
            builder, rings[0], rest, config,
            hw_jeans=hw_jeans, z_jeans_f=z_jeans_f, z_jeans_b=z_jeans_b,
            td_base=td_base, uv_fn=_bare_leg_uv,
            profile_spline=anat_profile,
        )
    else:
        _cap_16gon(rings[0], y_hem, hw_bot_b, z_jeans_f * 0.78, 0.0, _torso_weights_at_y(0.0), upward=False, ao_c=0.82)

    # ── Welded 12-gon Bare Arms (Spherical Deltoid -> Muscular Upper Arm -> Circular Elbow -> 12->8 -> Sculpted Hands) ──
    ul = float(rest.uarm_len)
    ll_eff = float(rest.larm_len)
    arm_end_dist = ul + ll_eff
    arm_uv_span_frac = 0.54
    arm_uv_sh_frac = 0.10

    portal_r = [
        rings[7][2], rings[7][3], rings[7][4], rings[7][5], rings[7][6],
        rings[8][6], rings[9][6], rings[9][5], rings[9][4], rings[9][3], rings[9][2], rings[8][2],
    ]
    portal_l = [
        rings[7][10], rings[7][11], rings[7][12], rings[7][13], rings[7][14],
        rings[8][14], rings[9][14], rings[9][13], rings[9][12], rings[9][11], rings[9][10], rings[8][10],
    ]

    # Phase 117: Slender oval anatomical wrist & seamless carpal heel (eliminates thick pipe wrist & dorsal step!)
    hand_ar_ref = _compute_hand_ref_radius(rest, ar * 1.04)
    heel_ru = min(ar * 0.562, max(ar * 0.522, (0.532 * hand_ar_ref) * 0.775))
    wri_ru = min(heel_ru * 0.960, max(ar * 0.495, (0.532 * hand_ar_ref) * 0.730))
    wri_rz = ar * 0.370
    heel_rz = max(ar * 0.345, min(ar * 0.368, (wri_rz + (0.212 * hand_ar_ref) * 1.10) * 0.51))

    for is_l, portal_ring in ((True, portal_l), (False, portal_r)):
        clav_b = BONE_INDEX["clavicle_L" if is_l else "clavicle_R"]
        uarm_b = BONE_INDEX["upper_arm_L" if is_l else "upper_arm_R"]
        uarm_tw_b = BONE_INDEX["upper_arm_twist_L" if is_l else "upper_arm_twist_R"]
        larm_b = BONE_INDEX["lower_arm_L" if is_l else "lower_arm_R"]
        twist_b = BONE_INDEX["forearm_twist_L" if is_l else "forearm_twist_R"]
        hand_b = BONE_INDEX["hand_L" if is_l else "hand_R"]
        arm_low_zone = "arm_L_lower" if is_l else "arm_R_lower"

        ftw_px_b = BONE_INDEX["forearm_twist_prox_L" if is_l else "forearm_twist_prox_R"]
        ftw_ds_b = BONE_INDEX["forearm_twist_dist_L" if is_l else "forearm_twist_dist_R"]

        def _fore_mix(s_f: float) -> Dict[int, float]:
            # Phase 101: Smooth 3-segment forearm pronation/supination ramp (0% -> 20% -> 50% -> 80%)
            sc = max(0.0, min(1.0, float(s_f)))
            if sc <= 0.30:
                u = sc / 0.30
                return {larm_b: 1.0 - u, ftw_px_b: u}
            if sc <= 0.62:
                u = (sc - 0.30) / 0.32
                return {ftw_px_b: 1.0 - u, twist_b: u}
            u = (sc - 0.62) / 0.38
            return {twist_b: 1.0 - u, ftw_ds_b: u}

        sh_pos = rest.bone_heads[uarm_b].astype(np.float64)
        ax, up_v, fwd_z = _arm_ring_frame(rest.bone_dirs[uarm_b], is_l)
        _, up_h, fwd_h = _hand_ring_frame(rest.bone_dirs[uarm_b], is_l)
        elb_pos = sh_pos + ax * ul
        end_pos = sh_pos + ax * arm_end_dist
        rest.bone_heads[larm_b] = elb_pos.astype(np.float32)
        rest.bone_dirs[larm_b] = ax.astype(np.float32)
        rest.bone_heads[twist_b] = elb_pos.astype(np.float32)
        rest.bone_dirs[twist_b] = ax.astype(np.float32)

        is_plus_x = (not is_l)
        ang12 = _arm_ring_12_angles(is_plus_x)
        oct_angles = [
            (-0.78, +0.72), (-1.00, 0.00), (-0.78, -0.72), (0.00, -1.00),
            (+0.78, -0.72), (+1.00, 0.00), (+0.78, +0.72), (0.00, +1.00),
        ]
        if not is_plus_x:
            oct_angles = [
                (-0.78, -0.72), (-1.00, 0.00), (-0.78, +0.72), (0.00, +1.00),
                (+0.78, +0.72), (+1.00, 0.00), (+0.78, -0.72), (0.00, -1.00),
            ]

        au0, av0, au1, av1 = UV_HYB_ARM_L if is_l else UV_HYB_ARM_R
        u_sh = (au1 - (au1 - au0) * arm_uv_sh_frac) if is_l else (au0 + (au1 - au0) * arm_uv_sh_frac)
        u_len_uv = (au1 - au0) * arm_uv_span_frac
        v_c_arm = 0.5 * (av0 + av1)
        iso_arm_uv = u_len_uv / max(1e-4, arm_end_dist)
        u_cuff = (u_sh - u_len_uv) if is_l else (u_sh + u_len_uv)
        u_hand_start = (u_cuff - 0.015) if is_l else (u_cuff + 0.015)

        def _arm_uv(vid: int) -> Tuple[float, float]:
            pt = np.asarray(builder.verts[vid], dtype=np.float64) - sh_pos
            d_al = max(-ar * 0.40, min(arm_end_dist, float(np.dot(pt, ax))))
            v_up = float(np.dot(pt, up_v))
            du = (d_al / max(1e-4, arm_end_dist)) * u_len_uv
            u_pt = (u_sh - du) if is_l else (u_sh + du)
            if is_l:
                u_pt = max(u_cuff + 0.0025, min(au1 - 0.004, u_pt))
            else:
                u_pt = min(u_cuff - 0.0025, max(au0 + 0.004, u_pt))
            v_pt = v_c_arm - v_up * iso_arm_uv
            return (float(u_pt), max(av0 + 0.004, min(av1 - 0.004, v_pt)))

        def _arm_uv_hand(vid: int, is_palmar: Optional[bool] = None) -> Tuple[float, float]:
            v_xyz = np.asarray(builder.verts[vid], dtype=np.float64)
            pt = v_xyz - sh_pos
            if is_palmar is None:
                d_cuff = max(0.0, float(np.dot(pt, ax)) - arm_end_dist)
                t_c = max(0.0, min(1.0, d_cuff / max(1e-5, ar * 0.14)))
                u_pt = (u_cuff - 0.002 - t_c * 0.013) if is_l else (u_cuff + 0.002 + t_c * 0.013)
                v_up = float(np.dot(pt, up_h))
                v_pt = v_c_arm - v_up * iso_arm_uv
                return (float(u_pt), max(av0 + 0.004, min(av1 - 0.004, v_pt)))
            d_hand = max(0.0, float(np.dot(v_xyz - end_pos, ax)))
            hand_len_max = max(1e-4, 2.08 * hand_ar_ref)
            frac_u = max(0.0, min(1.0, d_hand / hand_len_max))
            u_span_h = (u_hand_start - (au0 + 0.010)) if is_l else ((au1 - 0.010) - u_hand_start)
            u_pt = (u_hand_start - frac_u * max(0.01, u_span_h)) if is_l else (u_hand_start + frac_u * max(0.01, u_span_h))
            v_h = av1 - av0
            v_mid_h = (av0 + 0.25 * v_h) if is_palmar else (av0 + 0.75 * v_h)
            v_up = float(np.dot(v_xyz - end_pos, up_h))
            v_pt = v_mid_h - (v_up / max(1e-4, hand_ar_ref * 0.90)) * (0.175 * v_h)
            if is_palmar:
                v_pt = max(av0 + 0.012, min(v_c_arm - 0.012, v_pt))
            else:
                v_pt = max(v_c_arm + 0.012, min(av1 - 0.012, v_pt))
            return (float(u_pt), float(v_pt))

        # Sculpted convex deltoid hemisphere right over the glenohumeral pivot (`d_delt ~ 0.23 * ul`)
        portal_pts = np.asarray([builder.verts[v] for v in portal_ring], dtype=np.float64)
        max_p_proj = max(float(np.dot(pt - sh_pos, ax)) for pt in portal_pts)
        d_delt = max(ul * 0.22, min(ul * 0.34, max_p_proj + ar * 0.28))
        delt_c = sh_pos + ax * d_delt
        _fem_delt = 0.93 if is_fem else 1.00
        rt_d = ar * (1.01 + 0.04 * m_arm) * _fem_delt
        rb_d = ar * (0.88 + 0.018 * m_arm) * _fem_delt
        rz_d = ar * (0.94 + 0.025 * m_arm) * (0.95 if is_fem else 1.00)
        delt_pts = [
            delt_c + up_v * (ku * (rt_d if ku >= 0.0 else rb_d)) + fwd_z * (kz * rz_d)
            for (ku, kz) in ang12
        ]

        # Phase 103B: Raglan Shoulder & Axillary Pillar Flow Loops:
        # Curves `ring_sh1`/`ring_sh2` along the diagonal clavicle-to-axilla raglan line (wider stretch arch
        # over the superior deltoid/acromion dome, tighter fold alignment along the inferior axillary crease!).
        ring_sh1: List[int] = []
        ring_sh2: List[int] = []
        for idx_p, (p_xyz, t_xyz) in enumerate(zip(portal_pts, delt_pts)):
            ku_p, kz_p = ang12[idx_p]
            chord = t_xyz - p_xyz
            ch_len = max(1e-4, float(np.linalg.norm(chord)))
            # Phase 104: Smooth downward-curving tangent out of the rounded axilla fillet (zero L-bracket kink!)
            ty_m0 = -0.32 if idx_p == 2 else (-0.22 if idx_p in (1, 3) else (-0.17 if idx_p in (7, 8, 9) else (-0.09 if idx_p in (6, 10) else 0.0)))
            m0 = np.array([math.copysign(0.65, float(ax[0])), ty_m0, 0.0], dtype=np.float64)
            m0 /= max(1e-5, float(np.linalg.norm(m0)))
            m0 *= ch_len * 0.88
            m1 = ax * (ch_len * 0.92)

            def _herm(u_h: float) -> np.ndarray:
                u2 = u_h * u_h
                u3 = u2 * u_h
                return (2 * u3 - 3 * u2 + 1) * p_xyz + (u3 - 2 * u2 + u_h) * m0 + (-2 * u3 + 3 * u2) * t_xyz + (u3 - u2) * m1

            # Raglan flow shift: superior deltoid (`ku > 0`) sweeps wider, inferior axilla (`ku < 0`) tracks crease
            u1_rag = 0.36 + (0.048 * ku_p if ku_p >= 0.0 else 0.056 * ku_p)
            u2_rag = 0.70 + (0.038 * ku_p if ku_p >= 0.0 else 0.042 * ku_p)
            p1 = _herm(u1_rag) + up_v * (0.022 * ar * max(0.0, ku_p))
            p2 = _herm(u2_rag) + up_v * (0.016 * ar * max(0.0, ku_p))
            w_init1 = {BONE_INDEX["spine_chest"]: 0.42, clav_b: 0.34, uarm_tw_b: 0.24}
            w_init2 = {BONE_INDEX["spine_chest"]: 0.14, clav_b: 0.24, uarm_tw_b: 0.46, uarm_b: 0.16}
            ring_sh1.append(builder.add_vert(p1, w_init1, tether=0.82, ao=1.0))
            ring_sh2.append(builder.add_vert(p2, w_init2, tether=0.90, ao=1.0))

        for ra, rb in ((portal_ring, ring_sh1), (ring_sh1, ring_sh2)):
            for i in range(12):
                j = (i + 1) % 12
                builder.add_quad(
                    ra[i], ra[j], rb[j], rb[i],
                    zone="hyb_arm",
                    uvs=[_arm_uv(v) for v in (ra[i], ra[j], rb[j], rb[i])],
                    is_skin=True,
                )

        # Phase 117: Rhythmic studio arm silhouette (deltoid -> tasteful bicep/tricep -> slim bony elbow waist ->
        # proximal radial brachioradialis flare -> graceful forearm taper into slender oval wrist!)
        d_b1 = min(ul * 0.52, max(d_delt + ul * 0.14, ul * 0.45))
        d_b2 = min(ul * 0.72, max(d_b1 + ul * 0.14, ul * 0.65))
        stations_12 = [
            (delt_c,                         rt_d,                         rb_d,                         rz_d,                         {uarm_tw_b: 0.62, uarm_b: 0.30, clav_b: 0.08}, 0.96, False),
            (sh_pos + ax * d_b1,             ar * (0.91 + 0.03 * m_arm),   ar * (0.85 + 0.018 * m_arm),  ar * (0.91 + 0.032 * m_arm),  {uarm_tw_b: 0.36, uarm_b: 0.64},               1.00, False),
            (sh_pos + ax * d_b2,             ar * (0.85 + 0.02 * m_arm),   ar * (0.80 + 0.012 * m_arm),  ar * (0.83 + 0.018 * m_arm),  {uarm_tw_b: 0.12, uarm_b: 0.88},               1.00, False),
            (sh_pos + ax * (ul * 0.83),      ar * (0.795 + 0.015 * m_arm), ar * (0.760 + 0.010 * m_arm), ar * 0.740,                   {uarm_b: 0.94, larm_b: 0.06}, 1.00, False),
            (sh_pos + ax * (ul * 0.92),      ar * (0.775 + 0.012 * m_arm), ar * (0.748 + 0.008 * m_arm), ar * 0.715,                   {uarm_b: 0.76, larm_b: 0.24}, 1.00, False),
            (elb_pos,                        ar * (0.772 + 0.012 * m_arm), ar * (0.745 + 0.008 * m_arm), ar * 0.708,                   {uarm_b: 0.50, larm_b: 0.50}, 1.00, True),
            (elb_pos + ax * (ll_eff * 0.06), ar * (0.805 + 0.020 * m_arm), ar * (0.760 + 0.010 * m_arm), ar * (0.720 + 0.010 * m_arm), {uarm_b: 0.34, larm_b: 0.66}, 1.00, True),
            (elb_pos + ax * (ll_eff * 0.15), ar * (0.835 + 0.028 * m_arm), ar * (0.772 + 0.012 * m_arm), ar * (0.735 + 0.016 * m_arm), {uarm_b: 0.16, larm_b: 0.84}, 1.00, True),
            (elb_pos + ax * (ll_eff * 0.27), ar * (0.815 + 0.024 * m_arm), ar * (0.752 + 0.012 * m_arm), ar * (0.705 + 0.016 * m_arm), {uarm_b: 0.04, larm_b: 0.86, twist_b: 0.10}, 1.00, True),
            (elb_pos + ax * (ll_eff * 0.46), ar * (0.690 + 0.016 * m_arm), ar * (0.648 + 0.010 * m_arm), ar * (0.585 + 0.012 * m_arm), _fore_mix(0.46),             1.00, True),
        ]

        prev_12 = ring_sh2
        def _asym_elbow_weights(w_base: Dict[int, float], kz_val: float) -> Dict[int, float]:
            if (uarm_b not in w_base) or (larm_b not in w_base):
                return w_base
            w_u0 = float(w_base[uarm_b])
            w_l0 = float(w_base[larm_b])
            w_pair = w_u0 + w_l0
            if w_pair <= 1e-5:
                return w_base
            frac_l = w_l0 / w_pair
            u_in_e = max(0.0, min(1.0, (kz_val + 0.20) / 0.75))
            t_in_e = u_in_e * u_in_e * (3.0 - 2.0 * u_in_e)
            if frac_l < 0.499:
                u_k = (0.50 - frac_l) / 0.50
                frac_in = 0.50 * (max(0.0, 1.0 - min(1.0, u_k * 1.18)) ** 1.12)
            elif frac_l > 0.501:
                u_k = (frac_l - 0.50) / 0.50
                frac_in = 1.0 - 0.50 * (max(0.0, 1.0 - min(1.0, u_k * 1.18)) ** 1.12)
            else:
                frac_in = 0.50
            frac_eff = (1.0 - t_in_e) * frac_l + t_in_e * frac_in
            out_w = {k: v for k, v in w_base.items() if k != uarm_b and k != larm_b}
            if w_pair * (1.0 - frac_eff) > 1e-4:
                out_w[uarm_b] = w_pair * (1.0 - frac_eff)
            if w_pair * frac_eff > 1e-4:
                out_w[larm_b] = w_pair * frac_eff
            return out_w

        # Phase 103B: Asymmetric Elbow Fan Loops (stations 3, 4 proximal & 6, 7 distal around `elb_pos` at idx 5):
        # Fans posterior olecranon quads wider for stretch while tightening anterior antecubital crease loops!
        # Strictly bounded by `<= 0.32 * adjacent_gap` so axial ordering is guaranteed monotonic for all body builds.
        _elb_gap_up = min(ul * 0.08, ul * 0.09)
        _elb_gap_dn = min(ll_eff * 0.05, ll_eff * 0.07)
        _elb_fan_map = {
            3: +min(ar * 0.13, _elb_gap_up * 0.28),
            4: +min(ar * 0.20, _elb_gap_up * 0.34),
            6: -min(ar * 0.20, _elb_gap_dn * 0.34),
            7: -min(ar * 0.13, _elb_gap_dn * 0.28),
        }
        for st_idx_12, (c_pt, r_top, r_bot, r_z, w_st, teth, is_low) in enumerate(stations_12):
            fan_e = _elb_fan_map.get(st_idx_12, 0.0)
            s_fa_12 = float(np.dot(c_pt - elb_pos, ax))
            u_pr_12 = max(0.0, min(1.0, s_fa_12 / max(1e-4, 0.88 * ll_eff)))
            p_pr_12 = u_pr_12 * u_pr_12 * (3.0 - 2.0 * u_pr_12)
            _, up_12, fwd_12 = _forearm_pronation_frame(ax, is_l, p_pr_12)
            ring_12 = [
                builder.add_vert(
                    c_pt + ax * (fan_e * kz) + up_12 * (ku * (r_top if ku >= 0.0 else r_bot)) + fwd_12 * (kz * r_z),
                    _asym_elbow_weights(w_st, kz), tether=teth, ao=1.0,
                )
                for (ku, kz) in ang12
            ]
            zn = arm_low_zone if is_low else "hyb_arm"
            for i in range(12):
                j = (i + 1) % 12
                builder.add_quad(
                    prev_12[i], prev_12[j], ring_12[j], ring_12[i],
                    zone=zn,
                    uvs=[_arm_uv(v) for v in (prev_12[i], prev_12[j], ring_12[j], ring_12[i])],
                    is_skin=True,
                )
            prev_12 = ring_12

        c_f8 = elb_pos + ax * (ll_eff * 0.65)
        r_f8_u = max(ar * (0.575 + 0.01 * m_arm), wri_ru * 1.08)
        r_f8_z = ar * 0.460
        # Keep the 12->8 reduction bridge untwisted (`p_pr` matched to last 12-gon ring at 0.46*ll) -> 0 bridge bowties!
        u_pr_f8 = min(1.0, 0.46 / 0.88)
        _, up_f8, fwd_f8 = _forearm_pronation_frame(ax, is_l, u_pr_f8 * u_pr_f8 * (3.0 - 2.0 * u_pr_f8))
        ring_8_0 = [
            builder.add_vert(c_f8 + up_f8 * (ku * r_f8_u) + fwd_f8 * (kz * r_f8_z), _fore_mix(0.65), tether=1.0, ao=1.0)
            for (ku, kz) in oct_angles
        ]
        _bridge_ring_12_to_8(builder, prev_12, ring_8_0, _fore_mix(0.55), arm_low_zone, _arm_uv, is_skin=True, is_plus_x=is_plus_x)

        stations_8 = [
            (elb_pos + ax * (ll_eff * 0.790), max(ar * 0.530, wri_ru * 1.035), max(ar * 0.525, wri_ru * 1.030), ar * 0.400, _fore_mix(0.84)),
            (elb_pos + ax * (ll_eff * 0.900), wri_ru, wri_ru, wri_rz, {ftw_ds_b: 0.80, hand_b: 0.20}),
            (end_pos,                         heel_ru, heel_ru, heel_rz, {ftw_ds_b: 0.50, hand_b: 0.50}),
        ]
        prev_8 = ring_8_0
        for c_pt, r_top, r_bot, r_z, w_st in stations_8:
            s_fa_8 = float(np.dot(c_pt - elb_pos, ax))
            u_pr_8 = max(0.0, min(1.0, s_fa_8 / max(1e-4, 0.88 * ll_eff)))
            p_pr_8 = u_pr_8 * u_pr_8 * (3.0 - 2.0 * u_pr_8)
            _, up_8, fwd_8 = _forearm_pronation_frame(ax, is_l, p_pr_8)
            ring_8 = [
                builder.add_vert(
                    c_pt + up_8 * (ku * (r_top if ku >= 0.0 else r_bot)) + fwd_8 * (kz * r_z),
                    w_st, tether=1.0, ao=1.0,
                )
                for (ku, kz) in oct_angles
            ]
            for i in range(8):
                j = (i + 1) % 8
                builder.add_quad(
                    prev_8[i], prev_8[j], ring_8[j], ring_8[i],
                    zone=arm_low_zone,
                    uvs=[_arm_uv(v) for v in (prev_8[i], prev_8[j], ring_8[j], ring_8[i])],
                    is_skin=True,
                )
            prev_8 = ring_8

        _append_sculpted_3d_hand(
            builder,
            prev_8,
            end_pos,
            ax,
            up_h,
            fwd_h,
            ar,
            is_l,
            oct_angles,
            arm_low_zone,
            _arm_uv_hand,
            rest,
            hand_ar=hand_ar_ref,
            hand_entry_pos=end_pos,
            is_skin=True,
        )

    sync_auxiliary_rest_bones(rest)

    def _finalize_body_level(
        sub: _QuadCageBuilder,
        lvl_i: int,
        *,
        compute_deform_state: bool = True,
        apply_limit_proj: bool = False,
        skip_head_snap: bool = False,
    ) -> BareBodyData:
        mesh = _compile_quad_manifold_data(sub, rest, subdiv_levels=0)

        n_q = len(sub.quad_zones)
        is_l_low = np.zeros(n_q * 2, dtype=bool)
        is_r_low = np.zeros(n_q * 2, dtype=bool)
        is_head_skin_tri = np.zeros(n_q * 2, dtype=bool)
        is_head_neck_tri = np.zeros(n_q * 2, dtype=bool)
        is_eyelid_outer_tri = np.zeros(n_q * 2, dtype=bool)
        is_eyelid_inner_tri = np.zeros(n_q * 2, dtype=bool)
        is_eyelid_rim_tri = np.zeros(n_q * 2, dtype=bool)
        is_eyelid_socket_tri = np.zeros(n_q * 2, dtype=bool)
        is_ear_tri = np.zeros(n_q * 2, dtype=bool)
        is_ear_front_tri = np.zeros(n_q * 2, dtype=bool)
        is_mouth_outer_tri = np.zeros(n_q * 2, dtype=bool)
        is_mouth_lip_up_tri = np.zeros(n_q * 2, dtype=bool)
        is_mouth_lip_lo_tri = np.zeros(n_q * 2, dtype=bool)
        is_mouth_cav_up_tri = np.zeros(n_q * 2, dtype=bool)
        is_mouth_cav_lo_tri = np.zeros(n_q * 2, dtype=bool)
        is_mouth_cav_bk_tri = np.zeros(n_q * 2, dtype=bool)
        is_nostril_rim_tri = np.zeros(n_q * 2, dtype=bool)
        is_nostril_cav_tri = np.zeros(n_q * 2, dtype=bool)
        for fi, zn in enumerate(sub.quad_zones):
            if zn == "arm_L_lower":
                is_l_low[fi * 2] = True
                is_l_low[fi * 2 + 1] = True
            elif zn == "arm_R_lower":
                is_r_low[fi * 2] = True
                is_r_low[fi * 2 + 1] = True
            elif zn in (
                "head_skin",
                "head_eyelid_outer", "head_eyelid_fold", "head_eyelid_rim", "head_eyelid_socket",
                "head_ear_back", "head_ear_rim", "head_ear_front",
                "head_mouth_outer", "head_mouth_lip_up", "head_mouth_lip_lo",
                "head_mouth_cavity_up", "head_mouth_cavity_lo", "head_mouth_cavity_back",
                "head_nostril_outer", "head_nostril_rim", "head_nostril_cavity",
            ):
                is_head_skin_tri[fi * 2] = True
                is_head_skin_tri[fi * 2 + 1] = True
                if zn in ("head_ear_back", "head_ear_rim", "head_ear_front"):
                    is_ear_tri[fi * 2] = True
                    is_ear_tri[fi * 2 + 1] = True
                    if zn == "head_ear_front":
                        is_ear_front_tri[fi * 2] = True
                        is_ear_front_tri[fi * 2 + 1] = True
                if zn == "head_eyelid_outer":
                    is_eyelid_outer_tri[fi * 2] = True
                    is_eyelid_outer_tri[fi * 2 + 1] = True
                if zn in ("head_eyelid_fold", "head_eyelid_rim", "head_eyelid_socket"):
                    is_eyelid_inner_tri[fi * 2] = True
                    is_eyelid_inner_tri[fi * 2 + 1] = True
                if zn == "head_eyelid_rim":
                    is_eyelid_rim_tri[fi * 2] = True
                    is_eyelid_rim_tri[fi * 2 + 1] = True
                elif zn == "head_eyelid_socket":
                    is_eyelid_socket_tri[fi * 2] = True
                    is_eyelid_socket_tri[fi * 2 + 1] = True
                elif zn == "head_mouth_outer":
                    is_mouth_outer_tri[fi * 2] = True
                    is_mouth_outer_tri[fi * 2 + 1] = True
                elif zn == "head_mouth_lip_up":
                    is_mouth_lip_up_tri[fi * 2] = True
                    is_mouth_lip_up_tri[fi * 2 + 1] = True
                elif zn == "head_mouth_lip_lo":
                    is_mouth_lip_lo_tri[fi * 2] = True
                    is_mouth_lip_lo_tri[fi * 2 + 1] = True
                elif zn == "head_mouth_cavity_up":
                    is_mouth_cav_up_tri[fi * 2] = True
                    is_mouth_cav_up_tri[fi * 2 + 1] = True
                elif zn == "head_mouth_cavity_lo":
                    is_mouth_cav_lo_tri[fi * 2] = True
                    is_mouth_cav_lo_tri[fi * 2 + 1] = True
                elif zn == "head_mouth_cavity_back":
                    is_mouth_cav_bk_tri[fi * 2] = True
                    is_mouth_cav_bk_tri[fi * 2 + 1] = True
                elif zn == "head_nostril_rim":
                    is_nostril_rim_tri[fi * 2] = True
                    is_nostril_rim_tri[fi * 2 + 1] = True
                elif zn == "head_nostril_cavity":
                    is_nostril_cav_tri[fi * 2] = True
                    is_nostril_cav_tri[fi * 2 + 1] = True
            elif zn == "head_neck":
                is_head_neck_tri[fi * 2] = True
                is_head_neck_tri[fi * 2 + 1] = True
        is_head_tri = is_head_skin_tri | is_head_neck_tri
        is_base = ~(is_l_low | is_r_low | is_head_tri)
        is_skin_tri = np.ones(n_q * 2, dtype=bool)

        n_sv = len(mesh.sim_verts)
        adj_sets: List[set] = [set() for _ in range(n_sv)]
        for a, b, c, d in mesh.sim_quads:
            ai, bi, ci, di = int(a), int(b), int(c), int(d)
            adj_sets[ai].add(bi); adj_sets[ai].add(di)
            adj_sets[bi].add(ai); adj_sets[bi].add(ci)
            adj_sets[ci].add(bi); adj_sets[ci].add(di)
            adj_sets[di].add(ci); adj_sets[di].add(ai)
        nbr_offsets = np.zeros(n_sv + 1, dtype=np.int32)
        nbr_flat: List[int] = []
        for vi, s_nb in enumerate(adj_sets):
            nbr_offsets[vi] = len(nbr_flat)
            nbr_flat.extend(sorted(s_nb))
        nbr_offsets[n_sv] = len(nbr_flat)
        nbr_indices = np.asarray(nbr_flat, dtype=np.int32)

        # Phase 113: Studio upper-torso, clavicle, chest, SCM, & deltoid micro-sculpt on bare L1 cage
        # (automatically inherited by OpenSubdiv L2 limit surface with exact 0.000000u Rest drift & untouched head seam!)
        if compute_deform_state and lvl_i >= 1:
            _v_reg_pre = np.zeros(n_sv, dtype=np.int32)
            _sv_pre = mesh.sim_verts
            _b0_pre = mesh.bone_ids[:, 0]
            _l_arm_b = {BONE_INDEX[k] for k in ("upper_arm_L", "upper_arm_twist_L", "lower_arm_L", "forearm_twist_L", "forearm_twist_dist_L", "elbow_helper_L", "deltoid_helper_L")}
            _r_arm_b = {BONE_INDEX[k] for k in ("upper_arm_R", "upper_arm_twist_R", "lower_arm_R", "forearm_twist_R", "forearm_twist_dist_R", "elbow_helper_R", "deltoid_helper_R")}
            for _vi_s in range(n_sv):
                _bi_s = int(_b0_pre[_vi_s])
                if _bi_s in _l_arm_b and float(_sv_pre[_vi_s, 0]) < -sh_x_hyb * 0.88:
                    _v_reg_pre[_vi_s] = 1
                elif _bi_s in _r_arm_b and float(_sv_pre[_vi_s, 0]) > sh_x_hyb * 0.88:
                    _v_reg_pre[_vi_s] = 2
            if use_welded_head and np.any(is_head_tri):
                _hd_vidx = np.unique(mesh.sim_tris[is_head_tri].reshape(-1))
                _v_reg_pre[_hd_vidx] = 5
            mesh.sim_verts = _apply_studio_upper_torso_sculpt(
                mesh.sim_verts, _v_reg_pre, rest, config,
                sh_x_hyb=sh_x_hyb, y_sh_top=y_sh_top, y_nk_base=y_nk_base, td_base=td_base,
            )
            mesh.sim_normals = compute_normals_numba(mesh.sim_verts, mesh.sim_tris)

        if compute_deform_state:
            h_ids, h_wts = _solve_harmonic_shoulder_weights(
                mesh.sim_verts, nbr_offsets, nbr_indices,
                mesh.bone_ids, mesh.bone_weights,
                rest, sh_x_hyb, sh_y_hyb, axilla_y,
                n_iters=220,
                bust_size=float(bust_size if is_fem else 0.0),
                td_base=float(td_base),
            )
            h_ids, h_wts = _apply_upper_body_helper_weights(
                mesh.sim_verts, h_ids, h_wts, rest,
                bust_size=float(bust_size if is_fem else 0.0),
            )
            # Phase 107A: Smooth harmonic carpal wrist-collar weight diffusion (`s_wr in [-1.45*ar .. +0.72*ar]`)
            # Eliminates steep radial thumb-base/wrist weight cliffs without touching distal fingers!
            for _sfx_w in ("L", "R"):
                _b_hd_w = BONE_INDEX[f"hand_{_sfx_w}"]
                _b_la_w = BONE_INDEX[f"lower_arm_{_sfx_w}"]
                _b_ftm_w = BONE_INDEX[f"forearm_twist_{_sfx_w}"]
                _b_ftd_w = BONE_INDEX[f"forearm_twist_dist_{_sfx_w}"]
                _b_cmc_w = BONE_INDEX[f"thumb_cmc_{_sfx_w}"]
                _p_el_w = rest.bone_heads[_b_la_w].astype(np.float64)
                _p_wr_w = rest.bone_heads[_b_hd_w].astype(np.float64)
                _ax_fw = _p_wr_w - _p_el_w
                _ax_fw /= max(1e-5, float(np.linalg.norm(_ax_fw)))
                _s_wr = (mesh.sim_verts.astype(np.float64) - _p_wr_w[None, :]) @ _ax_fw
                _w_fa = np.sum(
                    np.where((h_ids == _b_la_w) | (h_ids == _b_ftm_w) | (h_ids == _b_ftd_w), h_wts, 0.0),
                    axis=1,
                ).astype(np.float64)
                _w_hd = np.sum(np.where(h_ids == _b_hd_w, h_wts, 0.0), axis=1).astype(np.float64)
                _w_cmc = np.sum(np.where(h_ids == _b_cmc_w, h_wts, 0.0), axis=1).astype(np.float64)
                _w_wr_tot = _w_fa + _w_hd + _w_cmc
                _m_wr_free = (_w_wr_tot > 0.995) & (_s_wr > -ar * 1.45) & (_s_wr < ar * 0.72)
                _wr_idx = np.nonzero(_m_wr_free)[0]
                if _wr_idx.size > 0:
                    _W_wr = np.column_stack([_w_fa, _w_hd, _w_cmc])
                    for _ in range(36):
                        _W_nx = _W_wr.copy()
                        for _vi in _wr_idx:
                            _s0, _s1 = int(nbr_offsets[_vi]), int(nbr_offsets[_vi + 1])
                            if _s1 > _s0:
                                _W_nx[_vi] = _W_wr[nbr_indices[_s0:_s1]].mean(axis=0)
                        _W_wr = _W_nx
                    for _vi in _wr_idx:
                        _wf, _wh, _wc = float(_W_wr[_vi, 0]), float(_W_wr[_vi, 1]), float(_W_wr[_vi, 2])
                        _wt = max(1e-8, _wf + _wh + _wc)
                        _wf, _wh, _wc = _wf / _wt, _wh / _wt, _wc / _wt
                        _ent = []
                        if _wf > 1e-4:
                            _ent.append((_b_ftd_w, _wf))
                        if _wh > 1e-4:
                            _ent.append((_b_hd_w, _wh))
                        if _wc > 1e-4:
                            _ent.append((_b_cmc_w, _wc))
                        _ent.sort(key=lambda kv: kv[1], reverse=True)
                        h_ids[_vi, :] = 0
                        h_wts[_vi, :] = 0.0
                        _es = sum(v for _, v in _ent) or 1.0
                        for _sl, (_bi_e, _bw_e) in enumerate(_ent[:4]):
                            h_ids[_vi, _sl] = _bi_e
                            h_wts[_vi, _sl] = np.float32(_bw_e / _es)
                # Phase 108/120: Broad harmonic thumb-CMC / thenar dome & purlicue web weight diffusion
                # Rolls the entire teardrop thenar eminence cohesively with zero step boundary!
                _b_th_w = BONE_INDEX[f"thumb_{_sfx_w}"]
                _w_hd2 = np.sum(np.where(h_ids == _b_hd_w, h_wts, 0.0), axis=1).astype(np.float64)
                _w_cmc2 = np.sum(np.where(h_ids == _b_cmc_w, h_wts, 0.0), axis=1).astype(np.float64)
                _w_th2 = np.sum(np.where(h_ids == _b_th_w, h_wts, 0.0), axis=1).astype(np.float64)
                _w_tw_tot = _w_hd2 + _w_cmc2 + _w_th2
                _m_tw_free = (_w_tw_tot > 0.995) & (_w_cmc2 > 0.02) & (_w_cmc2 < 0.96)
                _tw_idx = np.nonzero(_m_tw_free)[0]
                if _tw_idx.size > 0:
                    _W_tw = np.column_stack([_w_hd2, _w_cmc2, _w_th2])
                    for _ in range(32):
                        _W_tn = _W_tw.copy()
                        for _vi in _tw_idx:
                            _s0, _s1 = int(nbr_offsets[_vi]), int(nbr_offsets[_vi + 1])
                            if _s1 > _s0:
                                _W_tn[_vi] = _W_tw[nbr_indices[_s0:_s1]].mean(axis=0)
                        _W_tw = _W_tn
                    for _vi in _tw_idx:
                        _wh2, _wc2, _wt2 = float(_W_tw[_vi, 0]), float(_W_tw[_vi, 1]), float(_W_tw[_vi, 2])
                        _ws2 = max(1e-8, _wh2 + _wc2 + _wt2)
                        _wh2, _wc2, _wt2 = _wh2 / _ws2, _wc2 / _ws2, _wt2 / _ws2
                        _ent2 = []
                        if _wh2 > 1e-4:
                            _ent2.append((_b_hd_w, _wh2))
                        if _wc2 > 1e-4:
                            _ent2.append((_b_cmc_w, _wc2))
                        if _wt2 > 1e-4:
                            _ent2.append((_b_th_w, _wt2))
                        _ent2.sort(key=lambda kv: kv[1], reverse=True)
                        h_ids[_vi, :] = 0
                        h_wts[_vi, :] = 0.0
                        _es2 = sum(v for _, v in _ent2) or 1.0
                        for _sl, (_bi_e, _bw_e) in enumerate(_ent2[:4]):
                            h_ids[_vi, _sl] = _bi_e
                            h_wts[_vi, _sl] = np.float32(_bw_e / _es2)
            mesh.bone_ids = h_ids
            mesh.bone_weights = h_wts
        hip_smooth_weights: Optional[np.ndarray] = None
        if include_legs:
            from .legs import _solve_harmonic_hip_weights
            from .manifold import compute_foot_dimensions

            # Phase 114: Bare lower-limb anatomical micro-sculpt (patella, shin crest, gastrocnemius, Achilles)
            if compute_deform_state and lvl_i >= 1 and sole_y_welded is not None:
                mesh.sim_verts = _apply_studio_lower_limb_sculpt(
                    mesh.sim_verts, rest, config, sole_y=float(sole_y_welded),
                )
                mesh.sim_normals = compute_normals_numba(mesh.sim_verts, mesh.sim_tris)

            # Post-subdivision ball-of-foot crease weights for welded bare feet
            _lr_f = float(rest.leg_r)
            _lh_f = max(_lr_f * 4.0, float(rest.uleg_len) + float(rest.lleg_len))
            _, _, _ball_z_f, _ = compute_foot_dimensions(_lr_f, _lh_f, is_dress=False, is_female=is_fem)
            for _is_lf, _fk, _tk in ((True, "foot_L", "toe_L"), (False, "foot_R", "toe_R")):
                _fbi, _tbi = BONE_INDEX[_fk], BONE_INDEX[_tk]
                _wft = np.sum(np.where((mesh.bone_ids == _fbi) | (mesh.bone_ids == _tbi), mesh.bone_weights, 0.0), axis=1)
                _pidx = np.nonzero(_wft > 0.98)[0]
                if _pidx.size > 0:
                    # Phase 110: Oblique anatomical MTP ball-of-foot crease (slightly farther forward medially at Hallux than laterally at 5th toe!)
                    _hx_f = float(rest.bone_heads[_fbi, 0])
                    _mlat_f = -1.0 if _is_lf else 1.0
                    _ulat_f = np.clip(((mesh.sim_verts[_pidx, 0] - _hx_f) * _mlat_f) / max(1e-4, _lr_f * 0.58), -1.0, 1.0)
                    _bz_loc = _ball_z_f * (1.06 - 0.14 * _ulat_f)
                    _tb = np.clip((mesh.sim_verts[_pidx, 2] - _bz_loc * 0.88) / np.maximum(1e-4, _bz_loc * 0.24), 0.0, 1.0)
                    _wt = (_tb * _tb * (3.0 - 2.0 * _tb)).astype(np.float32)
                    _wf = (1.0 - _wt).astype(np.float32)
                    mesh.bone_ids[_pidx, :] = 0
                    mesh.bone_weights[_pidx, :] = 0.0
                    _dt = _wt > _wf
                    if np.any(_dt):
                        mesh.bone_ids[_pidx[_dt], 0] = _tbi
                        mesh.bone_weights[_pidx[_dt], 0] = _wt[_dt]
                        mesh.bone_ids[_pidx[_dt], 1] = _fbi
                        mesh.bone_weights[_pidx[_dt], 1] = _wf[_dt]
                    if np.any(~_dt):
                        mesh.bone_ids[_pidx[~_dt], 0] = _fbi
                        mesh.bone_weights[_pidx[~_dt], 0] = _wf[~_dt]
                        mesh.bone_ids[_pidx[~_dt], 1] = _tbi
                        mesh.bone_weights[_pidx[~_dt], 1] = _wt[~_dt]

            if compute_deform_state and lvl_i >= 1:
                from .legs import apply_lower_body_helper_weights

                _hi, _hw = _solve_harmonic_hip_weights(
                    mesh.sim_verts, nbr_offsets, nbr_indices,
                    mesh.bone_ids, mesh.bone_weights, rest, n_iters=140,
                )
                _hi, _hw = apply_lower_body_helper_weights(mesh.sim_verts, _hi, _hw, rest)
                mesh.bone_ids = _hi
                mesh.bone_weights = _hw

            # Phase 130: Smooth hip & lower-oblique fairing mask covering iliac-to-thigh bend zone
            _hy_s = float(rest.bone_heads[BONE_INDEX["thigh_L"], 1])
            _ul_s = float(rest.uleg_len)
            _vy_s = mesh.sim_verts[:, 1]
            _u_up = np.clip(((-th * 0.22) - _vy_s) / max(1e-4, th * 0.12), 0.0, 1.0)
            _u_dn = np.clip((_vy_s - (_hy_s - _ul_s * 0.48)) / max(1e-4, _ul_s * 0.16), 0.0, 1.0)
            _w_mid = np.where((_vy_s < -th * 0.22) & (_vy_s > _hy_s - _ul_s * 0.48), 1.0, 0.0)
            _hsw = np.minimum(_u_up, _u_dn) * _w_mid
            _hsw = (_hsw * _hsw * (3.0 - 2.0 * _hsw) * 0.58).astype(np.float32)
            _b_ft_all = [BONE_INDEX["foot_L"], BONE_INDEX["foot_R"], BONE_INDEX["toe_L"], BONE_INDEX["toe_R"]]
            _hsw[np.isin(mesh.bone_ids[:, 0], _b_ft_all)] = 0.0
            hip_smooth_weights = _hsw

        is_head_skin_sim = np.zeros(n_sv, dtype=bool)
        is_head_neck_sim = np.zeros(n_sv, dtype=bool)
        mouth_vert_role: Optional[np.ndarray] = None
        mouth_seam_vert_idx: Optional[np.ndarray] = None
        mouth_seam_ext_tris: Optional[np.ndarray] = None
        if use_welded_head and welded_head_specs is not None:
            if np.any(is_head_skin_tri):
                is_head_skin_sim[np.unique(mesh.sim_tris[is_head_skin_tri])] = True
            if np.any(is_head_neck_tri):
                is_head_neck_sim[np.unique(mesh.sim_tris[is_head_neck_tri])] = True
            # Portal rim vertices belong to neck-to-head transition; exclude `head_neck` from front-face snap
            is_head_skin_pure = is_head_skin_sim & (~is_head_neck_sim)
            is_eyelid_outer_sim = np.zeros(n_sv, dtype=bool)
            is_eyelid_inner_sim = np.zeros(n_sv, dtype=bool)
            is_eyelid_rim_sim = np.zeros(n_sv, dtype=bool)
            is_eyelid_socket_sim = np.zeros(n_sv, dtype=bool)
            is_ear_sim = np.zeros(n_sv, dtype=bool)
            is_ear_front_sim = np.zeros(n_sv, dtype=bool)
            is_nostril_rim_sim = np.zeros(n_sv, dtype=bool)
            is_nostril_cav_sim = np.zeros(n_sv, dtype=bool)
            if np.any(is_eyelid_outer_tri):
                is_eyelid_outer_sim[np.unique(mesh.sim_tris[is_eyelid_outer_tri])] = True
            if np.any(is_eyelid_inner_tri):
                is_eyelid_inner_sim[np.unique(mesh.sim_tris[is_eyelid_inner_tri])] = True
            if np.any(is_eyelid_rim_tri):
                is_eyelid_rim_sim[np.unique(mesh.sim_tris[is_eyelid_rim_tri])] = True
            if np.any(is_eyelid_socket_tri):
                is_eyelid_socket_sim[np.unique(mesh.sim_tris[is_eyelid_socket_tri])] = True
            if np.any(is_ear_tri):
                is_ear_sim[np.unique(mesh.sim_tris[is_ear_tri])] = True
            if np.any(is_ear_front_tri):
                is_ear_front_sim[np.unique(mesh.sim_tris[is_ear_front_tri])] = True
            if np.any(is_nostril_rim_tri):
                is_nostril_rim_sim[np.unique(mesh.sim_tris[is_nostril_rim_tri])] = True
            if np.any(is_nostril_cav_tri):
                is_nostril_cav_sim[np.unique(mesh.sim_tris[is_nostril_cav_tri])] = True
            m_out_s = np.zeros(n_sv, dtype=bool)
            m_lu_s = np.zeros(n_sv, dtype=bool)
            m_ll_s = np.zeros(n_sv, dtype=bool)
            m_cu_s = np.zeros(n_sv, dtype=bool)
            m_cl_s = np.zeros(n_sv, dtype=bool)
            m_cb_s = np.zeros(n_sv, dtype=bool)
            if np.any(is_mouth_outer_tri):
                m_out_s[np.unique(mesh.sim_tris[is_mouth_outer_tri])] = True
            if np.any(is_mouth_lip_up_tri):
                m_lu_s[np.unique(mesh.sim_tris[is_mouth_lip_up_tri])] = True
            if np.any(is_mouth_lip_lo_tri):
                m_ll_s[np.unique(mesh.sim_tris[is_mouth_lip_lo_tri])] = True
            if np.any(is_mouth_cav_up_tri):
                m_cu_s[np.unique(mesh.sim_tris[is_mouth_cav_up_tri])] = True
            if np.any(is_mouth_cav_lo_tri):
                m_cl_s[np.unique(mesh.sim_tris[is_mouth_cav_lo_tri])] = True
            if np.any(is_mouth_cav_bk_tri):
                m_cb_s[np.unique(mesh.sim_tris[is_mouth_cav_bk_tri])] = True
            mouth_vert_role = np.zeros(n_sv, dtype=np.int8)
            mouth_vert_role[m_out_s] = 7
            mouth_vert_role[m_cu_s] = 4
            mouth_vert_role[m_cl_s] = 5
            mouth_vert_role[m_cb_s] = 6
            mouth_vert_role[m_lu_s] = 1
            mouth_vert_role[m_ll_s] = 2
            # Exterior commissure seam (`m_ring_2..m_ring_4`) strictly excludes recessed cavity corners (`m_ring_5..m_ring_6`)!
            m_comm_s = m_lu_s & m_ll_s & (~m_cb_s)
            mouth_vert_role[m_comm_s] = 3
            # Exact subdivided topological wet-line seam loops (shared vertices between lip and cavity = exact image of `m_ring_4`!)
            m_seam_up_s = m_lu_s & m_cu_s & (~m_comm_s)
            m_seam_lo_s = m_ll_s & m_cl_s & (~m_comm_s)
            m_seam_all_s = m_seam_up_s | m_seam_lo_s | m_comm_s
            mouth_seam_vert_idx = np.nonzero(m_seam_all_s)[0].astype(np.int32)
            is_mouth_cav_tri = is_mouth_cav_up_tri | is_mouth_cav_lo_tri | is_mouth_cav_bk_tri
            if len(mouth_seam_vert_idx) > 0:
                _t_touches_seam = (
                    m_seam_all_s[mesh.sim_tris[:, 0]]
                    | m_seam_all_s[mesh.sim_tris[:, 1]]
                    | m_seam_all_s[mesh.sim_tris[:, 2]]
                )
                mouth_seam_ext_tris = mesh.sim_tris[_t_touches_seam & (~is_mouth_cav_tri)].astype(np.int32)
            else:
                mouth_seam_ext_tris = np.zeros((0, 3), dtype=np.int32)

            from .head import apply_welded_head_detail_and_harmonic_neck
            apply_welded_head_detail_and_harmonic_neck(
                mesh, is_head_skin_pure, is_head_neck_sim, is_head_skin_tri,
                nbr_offsets, nbr_indices, welded_head_specs, config, 0 if skip_head_snap else lvl_i, th,
                is_eyelid_inner_sim=is_eyelid_inner_sim,
                is_eyelid_rim_sim=is_eyelid_rim_sim,
                is_eyelid_socket_sim=is_eyelid_socket_sim,
                is_eyelid_outer_sim=is_eyelid_outer_sim,
                is_ear_sim=is_ear_sim,
                is_ear_front_sim=is_ear_front_sim,
                mouth_vert_role=mouth_vert_role,
                mouth_seam_up_sim=m_seam_up_s,
                mouth_seam_lo_sim=m_seam_lo_s,
                mouth_seam_ext_tris=mouth_seam_ext_tris,
                mouth_seam_vert_idx=mouth_seam_vert_idx,
                is_nostril_rim_sim=is_nostril_rim_sim,
                is_nostril_cav_sim=is_nostril_cav_sim,
            )

        b0_arr = mesh.bone_ids[:, 0]
        hand_l_bones = {BONE_INDEX[k] for k in BONE_INDEX if k.endswith("_L") and ("hand" in k or "thumb" in k or "index" in k or "middle" in k or "ring" in k or "pinky" in k or "metacarpal" in k)}
        hand_r_bones = {BONE_INDEX[k] for k in BONE_INDEX if k.endswith("_R") and ("hand" in k or "thumb" in k or "index" in k or "middle" in k or "ring" in k or "pinky" in k or "metacarpal" in k)}
        arm_l_bones = {
            BONE_INDEX["upper_arm_L"], BONE_INDEX["upper_arm_twist_L"],
            BONE_INDEX["upper_arm_twist_prox_L"], BONE_INDEX["upper_arm_twist_dist_L"],
            BONE_INDEX["lower_arm_L"], BONE_INDEX["forearm_twist_L"],
            BONE_INDEX["forearm_twist_prox_L"], BONE_INDEX["forearm_twist_dist_L"],
            BONE_INDEX["elbow_helper_L"],
        }
        arm_r_bones = {
            BONE_INDEX["upper_arm_R"], BONE_INDEX["upper_arm_twist_R"],
            BONE_INDEX["upper_arm_twist_prox_R"], BONE_INDEX["upper_arm_twist_dist_R"],
            BONE_INDEX["lower_arm_R"], BONE_INDEX["forearm_twist_R"],
            BONE_INDEX["forearm_twist_prox_R"], BONE_INDEX["forearm_twist_dist_R"],
            BONE_INDEX["elbow_helper_R"],
        }
        body_region_id = np.zeros(n_sv, dtype=np.int8)
        body_region_id[np.isin(b0_arr, list(arm_l_bones))] = 1
        body_region_id[np.isin(b0_arr, list(arm_r_bones))] = 2
        body_region_id[np.isin(b0_arr, list(hand_l_bones))] = 3
        body_region_id[np.isin(b0_arr, list(hand_r_bones))] = 4
        if include_legs:
            leg_l_bones = [
                BONE_INDEX["thigh_L"], BONE_INDEX["thigh_twist_L"],
                BONE_INDEX["thigh_twist_prox_L"], BONE_INDEX["thigh_twist_dist_L"],
                BONE_INDEX["shin_L"], BONE_INDEX["foot_L"], BONE_INDEX["toe_L"],
                BONE_INDEX["knee_helper_L"],
            ]
            leg_r_bones = [
                BONE_INDEX["thigh_R"], BONE_INDEX["thigh_twist_R"],
                BONE_INDEX["thigh_twist_prox_R"], BONE_INDEX["thigh_twist_dist_R"],
                BONE_INDEX["shin_R"], BONE_INDEX["foot_R"], BONE_INDEX["toe_R"],
                BONE_INDEX["knee_helper_R"],
            ]
            body_region_id[np.isin(b0_arr, leg_l_bones)] = 6
            body_region_id[np.isin(b0_arr, leg_r_bones)] = 7
        if use_welded_head:
            # Tag welded Head + Neck strictly above `y_nk_base` as region 5 so torso cloth binding (`reg == 0`) stays untouched!
            body_region_id[(is_head_skin_sim | is_head_neck_sim) & (mesh.sim_verts[:, 1] > y_nk_base + 0.05)] = 5
        facial_harmonic_weights: Optional[np.ndarray] = None
        if use_welded_head and welded_head_specs is not None and mouth_vert_role is not None:
            from .facial import build_facial_harmonic_weights

            facial_harmonic_weights = build_facial_harmonic_weights(
                mesh.sim_verts, mesh.sim_quads, welded_head_specs, body_region_id, mouth_vert_role,
            )

        wrist_idx_L = np.nonzero(np.isin(b0_arr, [BONE_INDEX["hand_L"], BONE_INDEX["forearm_twist_L"], BONE_INDEX["forearm_twist_dist_L"]]))[0].astype(np.int32)
        wrist_idx_R = np.nonzero(np.isin(b0_arr, [BONE_INDEX["hand_R"], BONE_INDEX["forearm_twist_R"], BONE_INDEX["forearm_twist_dist_R"]]))[0].astype(np.int32)
        forearm_idx_L = np.nonzero(b0_arr == BONE_INDEX["lower_arm_L"])[0].astype(np.int32)
        forearm_idx_R = np.nonzero(b0_arr == BONE_INDEX["lower_arm_R"])[0].astype(np.int32)

        sv = mesh.sim_verts
        smooth_weights = np.zeros(n_sv, dtype=np.float32)
        for u_b in (BONE_INDEX["upper_arm_L"], BONE_INDEX["upper_arm_R"]):
            sh_p = rest.bone_heads[u_b]
            d_sh = np.linalg.norm(sv - sh_p[None, :], axis=1)
            u_sm = np.clip((ar * 1.95 - d_sh) / max(1e-4, ar * 1.25), 0.0, 1.0)
            w_sm = (u_sm * u_sm * (3.0 - 2.0 * u_sm) * 0.36).astype(np.float32)
            smooth_weights = np.maximum(smooth_weights, w_sm)
        # Phase 65 C2 quintic vertical envelope (replaces hard boolean Y-cutoffs with silky ramp!)
        t_hi_s = np.clip((th * 0.480 - sv[:, 1]) / max(1e-4, th * 0.090), 0.0, 1.0)
        t_lo_s = np.clip((sv[:, 1] - (-th * 0.360)) / max(1e-4, th * 0.100), 0.0, 1.0)
        w_hi_s = t_hi_s * t_hi_s * t_hi_s * (10.0 + t_hi_s * (-15.0 + 6.0 * t_hi_s))
        w_lo_s = t_lo_s * t_lo_s * t_lo_s * (10.0 + t_lo_s * (-15.0 + 6.0 * t_lo_s))
        smooth_weights = (smooth_weights * w_hi_s * w_lo_s).astype(np.float32)

        # Elbow indices for warm antecubital skin crease AO in `_render_3d.py`
        elb_idx_l, elb_side_l, elb_srel_l, elb_r_l = [], [], [], []
        elb_band = ar * 1.15
        for s_id, (u_b, l_b) in (
            (0, (BONE_INDEX["upper_arm_L"], BONE_INDEX["lower_arm_L"])),
            (1, (BONE_INDEX["upper_arm_R"], BONE_INDEX["lower_arm_R"])),
        ):
            el_p = rest.bone_heads[l_b]
            ax_e = rest.bone_dirs[u_b]
            rel_e = sv - el_p[None, :]
            d_ax_e = rel_e @ ax_e
            perp_e = np.linalg.norm(rel_e - np.outer(d_ax_e, ax_e), axis=1)
            in_e = np.isin(b0_arr, (u_b, l_b)) & (np.abs(d_ax_e) <= elb_band) & (perp_e <= ar * 1.15)
            sel_e = np.nonzero(in_e)[0].astype(np.int32)
            if sel_e.size > 0:
                elb_idx_l.append(sel_e)
                elb_side_l.append(np.full(sel_e.shape[0], s_id, dtype=np.int32))
                elb_srel_l.append((d_ax_e[sel_e] / elb_band).astype(np.float32))
                elb_r_l.append(perp_e[sel_e].astype(np.float32))

        # Superior shoulder arch (keeps raised Waving/Overhead trapezius-to-deltoid line smooth)
        arch_idx_l, arch_side_l, arch_t_l, arch_w_l = [], [], [], []
        x_in_a = nk_r_x * 1.05
        x_out_a = sh_x_hyb + ul * 0.46
        x_span_a = max(1e-4, x_out_a - x_in_a)
        for s_id, sx_s, valid_b, u_b_k in (
            (0, -1.0, (BONE_INDEX["spine_chest"], BONE_INDEX["clavicle_L"], BONE_INDEX["upper_arm_L"]), BONE_INDEX["upper_arm_L"]),
            (1,  1.0, (BONE_INDEX["spine_chest"], BONE_INDEX["clavicle_R"], BONE_INDEX["upper_arm_R"]), BONE_INDEX["upper_arm_R"]),
        ):
            ax_side = rest.bone_dirs[u_b_k]
            slope_y = float(ax_side[1] / max(1e-4, abs(float(ax_side[0]))))
            dx_arm = np.maximum(0.0, (sv[:, 0] * sx_s) - sh_x_hyb)
            y_lo_f = sh_y_hyb + dx_arm * slope_y + ar * 0.10
            on_side = np.isin(b0_arr, valid_b) & ((sv[:, 0] * sx_s) >= x_in_a) & ((sv[:, 0] * sx_s) <= x_out_a) & (sv[:, 1] > y_lo_f) & (sv[:, 1] <= th * 0.492)
            sel = np.nonzero(on_side)[0].astype(np.int32)
            if sel.size > 0:
                t_vals = np.clip(((sv[sel, 0] * sx_s) - x_in_a) / x_span_a, 0.0, 1.0).astype(np.float32)
                uy = np.clip((sv[sel, 1] - y_lo_f[sel]) / max(1e-4, ar * 0.56), 0.0, 1.0)
                wy = uy * uy * (3.0 - 2.0 * uy)
                uz = np.clip((ar * 1.05 - np.abs(sv[sel, 2])) / max(1e-4, ar * 0.70), 0.0, 1.0)
                wz = uz * uz * (3.0 - 2.0 * uz)
                arch_idx_l.append(sel)
                arch_side_l.append(np.full(sel.shape[0], s_id, dtype=np.int32))
                arch_t_l.append(t_vals)
                arch_w_l.append((wy * wz).astype(np.float32))

        # Inferior raised-arm axillary arch (eliminates sagging underarm lump in Pointing & Waving!)
        ax_idx_l, ax_side_l, ax_t_l, ax_w_l = [], [], [], []
        for s_id, sx_s, u_b_k, c_b_k in (
            (0, -1.0, BONE_INDEX["upper_arm_L"], BONE_INDEX["clavicle_L"]),
            (1,  1.0, BONE_INDEX["upper_arm_R"], BONE_INDEX["clavicle_R"]),
        ):
            sh_p_ax = rest.bone_heads[u_b_k]
            ax_v_ax = rest.bone_dirs[u_b_k]
            _, up_v_ax, _ = _arm_ring_frame(ax_v_ax, is_left=(s_id == 0))
            rel_ax = sv - sh_p_ax[None, :]
            s_proj = rel_ax @ ax_v_ax
            u_proj = rel_ax @ up_v_ax
            z_abs = np.abs(sv[:, 2])
            w_ua_ax = np.sum(np.where(mesh.bone_ids == u_b_k, mesh.bone_weights, 0.0), axis=1)
            w_cl_ax = np.sum(np.where(mesh.bone_ids == c_b_k, mesh.bone_weights, 0.0), axis=1)
            s_lo_ax = ar * 0.04
            s_hi_ax = ul * 0.46
            cand_ax = (
                (w_ua_ax > 0.08)
                & ((w_ua_ax + w_cl_ax) > 0.22)
                & ((sv[:, 0] * sx_s) >= sh_x_hyb * 0.80)
                & (s_proj >= s_lo_ax)
                & (s_proj <= s_hi_ax)
                & (u_proj < -ar * 0.14)
                & (z_abs < ar * 1.02)
            )
            sel_ax = np.nonzero(cand_ax)[0].astype(np.int32)
            if sel_ax.size > 0:
                t_ax_v = np.clip((s_proj[sel_ax] - s_lo_ax) / max(1e-4, s_hi_ax - s_lo_ax), 0.0, 1.0)
                z_norm = np.clip(z_abs[sel_ax] / max(1e-4, ar * 0.96), 0.0, 1.0)
                wz_ax = np.sqrt(np.maximum(0.0, 1.0 - z_norm * z_norm))
                u_bot = np.clip((-u_proj[sel_ax] - ar * 0.14) / max(1e-4, ar * 0.52), 0.0, 1.0)
                wb_ax = u_bot * u_bot * (3.0 - 2.0 * u_bot)
                ax_idx_l.append(sel_ax)
                ax_side_l.append(np.full(sel_ax.shape[0], s_id, dtype=np.int32))
                ax_t_l.append(t_ax_v.astype(np.float32))
                ax_w_l.append((wz_ax * wb_ax).astype(np.float32))

        # Pose-adaptive armpit fairing band
        pit_idx_l, pit_side_l, pit_pw_l, pit_tw_l = [], [], [], []
        for s_id, sx_s, u_b_k, c_b_k in (
            (0, -1.0, BONE_INDEX["upper_arm_L"], BONE_INDEX["clavicle_L"]),
            (1,  1.0, BONE_INDEX["upper_arm_R"], BONE_INDEX["clavicle_R"]),
        ):
            sh_p = rest.bone_heads[u_b_k]
            rel = sv - sh_p[None, :]
            dist = np.linalg.norm(rel, axis=1)
            ax_d = rest.bone_dirs[u_b_k]
            _, up_v_k, _ = _arm_ring_frame(ax_d, is_left=(s_id == 0))
            u_dot = rel @ up_v_k
            in_p = (
                np.isin(b0_arr, (BONE_INDEX["spine_chest"], c_b_k, u_b_k))
                & ((sv[:, 0] * sx_s) >= sh_x_hyb * 0.62)
                & (dist <= ar * 1.95)
                & (sv[:, 1] <= th * 0.478)
            )
            sel = np.nonzero(in_p)[0].astype(np.int32)
            if sel.size > 0:
                r_w = np.clip((ar * 1.95 - dist[sel]) / max(1e-4, ar * 1.05), 0.0, 1.0)
                r_w = r_w * r_w * (3.0 - 2.0 * r_w)
                u_p = np.clip((-u_dot[sel] + ar * 0.12) / max(1e-4, ar * 0.80), 0.0, 1.0)
                pw = (r_w * (u_p * u_p * (3.0 - 2.0 * u_p))).astype(np.float32)
                u_t = np.clip((u_dot[sel] - ar * 0.10) / max(1e-4, ar * 0.80), 0.0, 1.0)
                tw_v = (r_w * (u_t * u_t * (3.0 - 2.0 * u_t))).astype(np.float32)
                pit_idx_l.append(sel)
                pit_side_l.append(np.full(sel.shape[0], s_id, dtype=np.int32))
                pit_pw_l.append(pw)
                pit_tw_l.append(tw_v)

        # Calibrated Hand AO (hand_ao_base = 1.00 = full unoccluded skin brightness -> ZERO dark-hand wrist seam!)
        hand_fair_weights = np.zeros(n_sv, dtype=np.float32)
        hand_fair_weights[(body_region_id == 3) | (body_region_id == 4)] = 0.22
        # Phase 65 C2 graph diffusion across wrist seam (eliminates binary 0.0 -> 0.22 step cliff!)
        if len(nbr_offsets) == n_sv + 1 and len(nbr_indices) > 0:
            hf_cur = hand_fair_weights.astype(np.float64)
            for _ in range(8):
                hf_nxt = hf_cur.copy()
                for vi_h in range(n_sv):
                    s_h, e_h = int(nbr_offsets[vi_h]), int(nbr_offsets[vi_h + 1])
                    if e_h > s_h:
                        hf_nxt[vi_h] = 0.50 * hf_cur[vi_h] + 0.50 * float(np.mean(hf_cur[nbr_indices[s_h:e_h]]))
                hf_cur = hf_nxt
            hand_fair_weights = hf_cur.astype(np.float32)
        h_ao_idx_l: List[int] = []
        h_ao_side_l: List[int] = []
        h_ao_dig_l: List[int] = []
        h_ao_base_l: List[float] = []
        h_ao_fb_l: List[int] = []
        h_ao_fw_l: List[float] = []
        digit_bone_map = {"thumb": 1, "index": 2, "middle": 3, "ring": 4, "pinky": 5}
        inv_bnames = {v: k for k, v in BONE_INDEX.items()}
        for vi in range(n_sv):
            reg = int(body_region_id[vi])
            if reg not in (3, 4):
                continue
            sd = 0 if reg == 3 else 1
            b0 = int(b0_arr[vi])
            bname = inv_bnames.get(b0, "")
            dig = 0
            for d_pref, d_id in digit_bone_map.items():
                if bname.startswith(d_pref):
                    dig = d_id
                    break
            h_ao_idx_l.append(vi)
            h_ao_side_l.append(sd)
            h_ao_dig_l.append(dig)
            # Ambient brightness = 1.00 (matches wrist/forearm skin 1:1; live inter-finger & palm AO darkens crevices only!)
            h_ao_base_l.append(1.00)
            h_ao_fb_l.append(b0 if dig > 0 else -1)
            h_ao_fw_l.append(0.35 if (dig > 0 and ("pip" in bname or "tip" in bname)) else 0.0)

        torso_cy = 0.02 * th
        sdf_torso_radii = np.array(
            [max(hw_chest_b, hw_rib_b) * 0.94, th * 0.48, max(chest_td_f * 0.92, td_base * 0.46) * 0.98],
            dtype=np.float32,
        )
        bust_sdf_params: Optional[np.ndarray] = None
        if is_fem and bust_size > 1e-4:
            _b_xc = tw_2d * (0.160 + 0.036 * bust_spacing)
            _b_yc = th * (0.176 - 0.020 * bust_size + 0.014 * (bust_fullness - 0.50))
            _b_proj = td_base * (0.16 + 0.30 * bust_size)
            _b_zc = td_base * 0.46 + _b_proj * 0.46
            _b_rx = tw_2d * (0.118 + 0.022 * bust_size)
            _b_ry = th * (0.078 + 0.016 * bust_size)
            _b_rz = max(1.8, _b_proj * 0.74)
            bust_sdf_params = np.array([_b_xc, _b_yc, _b_zc, _b_rx, _b_ry, _b_rz], dtype=np.float32)

        empty_i32 = np.zeros(0, dtype=np.int32)
        empty_f32 = np.zeros(0, dtype=np.float32)
        empty_f32_3 = np.zeros((0, 3), dtype=np.float32)

        rest_edge_avg = compute_rest_edge_avg_numba(mesh.sim_verts, nbr_offsets, nbr_indices)
        normal_protect_mask = np.zeros(n_sv, dtype=np.uint8)
        if use_welded_head and np.any(is_nostril_rim_tri | is_nostril_cav_tri):
            normal_protect_mask[np.unique(mesh.sim_tris[is_nostril_rim_tri | is_nostril_cav_tri])] = 1
        if use_welded_head and mouth_seam_vert_idx is not None and len(mouth_seam_vert_idx) > 0:
            normal_protect_mask[mouth_seam_vert_idx] = 1
        if use_welded_head and mouth_vert_role is not None and len(mouth_vert_role) == n_sv:
            normal_protect_mask[mouth_vert_role > 0] = 1
        if use_welded_head and welded_head_specs is not None:
            _sp_p = welded_head_specs
            _ex, _ey, _ecz, _er = float(_sp_p.eye_x), float(_sp_p.eye_y), float(_sp_p.eye_cz), float(_sp_p.eye_r)
            _dx_e = np.abs(mesh.sim_verts[:, 0]) - _ex
            _dy_e = mesh.sim_verts[:, 1] - _ey
            _dz_e = mesh.sim_verts[:, 2] - _ecz
            _r_e_p = np.sqrt(_dx_e * _dx_e + _dy_e * _dy_e + _dz_e * _dz_e)
            normal_protect_mask[(body_region_id == 5) & (_r_e_p < _er * 1.24)] = 1

        if compute_deform_state:
            cor_pivots, has_cor = _precompute_body_cor_pivots(
                mesh.sim_verts, mesh.sim_tris, mesh.bone_ids, mesh.bone_weights, mesh.rest_pose,
                include_legs=bool(include_legs),
            )
            dm_weights = build_body_delta_mush_weights(
                body_region_id, mesh.bone_ids, mesh.bone_weights, nbr_offsets, nbr_indices, n_diffuse=3,
            )
            sh_l0 = mesh.rest_pose.bone_heads[BONE_INDEX["upper_arm_L"]]
            sh_r0 = mesh.rest_pose.bone_heads[BONE_INDEX["upper_arm_R"]]
            ax_l0 = mesh.rest_pose.bone_dirs[BONE_INDEX["upper_arm_L"]]
            ax_r0 = mesh.rest_pose.bone_dirs[BONE_INDEX["upper_arm_R"]]
            ul_dm = float(mesh.rest_pose.uarm_len)
            s_l_dm = (mesh.sim_verts - sh_l0[None, :]) @ ax_l0
            s_r_dm = (mesh.sim_verts - sh_r0[None, :]) @ ax_r0
            crease_mask = (
                (body_region_id == 0)
                | ((body_region_id == 1) & (s_l_dm < ul_dm * 0.62))
                | ((body_region_id == 2) & (s_r_dm < ul_dm * 0.62))
            )
            if include_legs:
                _hy_dm = float(mesh.rest_pose.bone_heads[BONE_INDEX["thigh_L"], 1])
                _ul_dm = float(mesh.rest_pose.uleg_len)
                crease_mask = crease_mask | (
                    ((body_region_id == 6) | (body_region_id == 7))
                    & (mesh.sim_verts[:, 1] > _hy_dm - _ul_dm * 0.46)
                )
            delta_mush = precompute_delta_mush(
                mesh.sim_verts, mesh.sim_tris, nbr_offsets, nbr_indices, dm_weights,
                n_iters=8, lam=0.50, crease_vert_mask=crease_mask,
            )
            tissue_data = precompute_body_tissue_data(
                mesh.sim_verts,
                mesh.sim_normals,
                mesh.bone_ids,
                mesh.bone_weights,
                body_region_id,
                mesh.rest_pose,
                float(y_nk_base),
                float(y_nk_top),
                body_type=getattr(config, "body_type", None) if config is not None else None,
                fallback_arm_scale=float(0.65 + 0.35 * m_arm),
                nbr_offsets=nbr_offsets,
                nbr_indices=nbr_indices,
                pec_psd_scale=float(0.28 if (is_fem and bust_size > 1e-4) else 1.0),
            )
            rbf_psd = build_body_rbf_psd_data(
                mesh.sim_verts,
                mesh.sim_normals,
                mesh.bone_ids,
                mesh.bone_weights,
                body_region_id,
                mesh.rest_pose,
                include_legs=bool(include_legs),
                muscle_scale=float(tissue_data.muscle_scale),
            )
            bone_colliders = build_body_bone_colliders(
                mesh.sim_verts,
                mesh.bone_ids,
                mesh.bone_weights,
                body_region_id,
                nbr_offsets,
                nbr_indices,
                mesh.rest_pose,
                sdf_torso_radii,
                include_legs=bool(include_legs),
            )
            volumetric_flesh = build_body_volumetric_flesh(
                mesh.sim_verts,
                mesh.sim_tris,
                mesh.bone_ids,
                mesh.bone_weights,
                body_region_id,
                nbr_offsets,
                nbr_indices,
                mesh.rest_pose,
                sdf_torso_radii,
                include_legs=bool(include_legs),
                bust_sdf_params=bust_sdf_params,
            )
        else:
            cor_pivots, has_cor = None, None
            delta_mush = None
            tissue_data = None
            rbf_psd = None
            bone_colliders = None
            volumetric_flesh = None

        osd_cage_rest_b: Optional[np.ndarray] = None
        osd_ip_b: Optional[np.ndarray] = None
        osd_ix_b: Optional[np.ndarray] = None
        osd_dt_b: Optional[np.ndarray] = None
        if apply_limit_proj and lvl_i >= 1:
            osd_cage_rest_b = mesh.sim_verts.copy()
            lock_m = (body_region_id == 5)
            if include_legs and sole_y_welded is not None:
                lock_m = lock_m | (osd_cage_rest_b[:, 1] <= (float(sole_y_welded) + 0.08))
            osd_ip_b, osd_ix_b, osd_dt_b = build_catmull_clark_limit_stencil_csr(
                len(osd_cage_rest_b), mesh.sim_quads, lock_mask=lock_m,
            )
            mesh.sim_verts = apply_csr_stencil_numba(osd_ip_b, osd_ix_b, osd_dt_b, osd_cage_rest_b)
            mesh.sim_normals = compute_normals_numba(mesh.sim_verts, mesh.sim_tris)
            rest_edge_avg = compute_rest_edge_avg_numba(mesh.sim_verts, nbr_offsets, nbr_indices)

        return BareBodyData(
            mesh=mesh,
            torso_w_2d=tw_2d,
            torso_h_2d=th,
            arm_end_dist=arm_end_dist,
            arm_uv_span_frac=arm_uv_span_frac,
            arm_uv_sh_frac=arm_uv_sh_frac,
            wrist_idx_L=wrist_idx_L,
            forearm_idx_L=forearm_idx_L,
            wrist_idx_R=wrist_idx_R,
            forearm_idx_R=forearm_idx_R,
            tri_mask_base=is_base,
            tri_mask_larm_low=is_l_low,
            tri_mask_rarm_low=is_r_low,
            tri_mask_skin=is_skin_tri,
            nbr_offsets=nbr_offsets,
            nbr_indices=nbr_indices,
            smooth_weights=smooth_weights,
            arm_vol_idx=empty_i32,
            arm_vol_side=empty_i32,
            arm_vol_r=empty_f32,
            n_uarm_vol=0,
            sh_arch_idx=np.concatenate(arch_idx_l) if arch_idx_l else empty_i32,
            sh_arch_side=np.concatenate(arch_side_l) if arch_side_l else empty_i32,
            sh_arch_t=np.concatenate(arch_t_l) if arch_t_l else empty_f32,
            sh_arch_w=np.concatenate(arch_w_l) if arch_w_l else empty_f32,
            ax_arch_idx=np.concatenate(ax_idx_l) if ax_idx_l else empty_i32,
            ax_arch_side=np.concatenate(ax_side_l) if ax_side_l else empty_i32,
            ax_arch_t=np.concatenate(ax_t_l) if ax_t_l else empty_f32,
            ax_arch_w=np.concatenate(ax_w_l) if ax_w_l else empty_f32,
            armpit_fair_idx=np.concatenate(pit_idx_l) if pit_idx_l else empty_i32,
            armpit_fair_side=np.concatenate(pit_side_l) if pit_side_l else empty_i32,
            armpit_fair_pit_w=np.concatenate(pit_pw_l) if pit_pw_l else empty_f32,
            armpit_fair_top_w=np.concatenate(pit_tw_l) if pit_tw_l else empty_f32,
            psd_knuckle_idx=tissue_data.psd_knuckle_idx if tissue_data is not None else empty_i32,
            psd_knuckle_parent=tissue_data.psd_knuckle_parent if tissue_data is not None else empty_i32,
            psd_knuckle_bone=tissue_data.psd_knuckle_bone if tissue_data is not None else empty_i32,
            psd_knuckle_dir=tissue_data.psd_knuckle_dir if tissue_data is not None else empty_f32_3,
            psd_knuckle_w=tissue_data.psd_knuckle_w if tissue_data is not None else empty_f32,
            psd_crease_idx=tissue_data.psd_crease_idx if tissue_data is not None else empty_i32,
            psd_crease_parent=tissue_data.psd_crease_parent if tissue_data is not None else empty_i32,
            psd_crease_bone=tissue_data.psd_crease_bone if tissue_data is not None else empty_i32,
            psd_crease_dir=tissue_data.psd_crease_dir if tissue_data is not None else empty_f32_3,
            psd_crease_w=tissue_data.psd_crease_w if tissue_data is not None else empty_f32,
            psd_thenar_idx=tissue_data.psd_thenar_idx if tissue_data is not None else empty_i32,
            psd_thenar_side=tissue_data.psd_thenar_side if tissue_data is not None else empty_i32,
            psd_thenar_dir=tissue_data.psd_thenar_dir if tissue_data is not None else empty_f32_3,
            psd_thenar_w=tissue_data.psd_thenar_w if tissue_data is not None else empty_f32,
            elb_idx=np.concatenate(elb_idx_l) if elb_idx_l else empty_i32,
            elb_side=np.concatenate(elb_side_l) if elb_side_l else empty_i32,
            elb_s_rel=np.concatenate(elb_srel_l) if elb_srel_l else empty_f32,
            elb_r=np.concatenate(elb_r_l) if elb_r_l else empty_f32,
            arm_mus_idx=empty_i32,
            arm_mus_side=empty_i32,
            arm_mus_part=empty_i32,
            arm_mus_t=empty_f32,
            arm_mus_r=empty_f32,
            arm_muscle_scale=float(0.65 + 0.35 * m_arm),
            arm_fair_weights=empty_f32,
            arm_elbow_scale=1.0,
            hand_fair_weights=hand_fair_weights,
            hand_ao_vert_idx=np.asarray(h_ao_idx_l, dtype=np.int32),
            hand_ao_side=np.asarray(h_ao_side_l, dtype=np.int32),
            hand_ao_digit=np.asarray(h_ao_dig_l, dtype=np.int32),
            hand_ao_base=np.asarray(h_ao_base_l, dtype=np.float32),
            hand_ao_flex_bone=np.asarray(h_ao_fb_l, dtype=np.int32),
            hand_ao_flex_w=np.asarray(h_ao_fw_l, dtype=np.float32),
            sdf_torso_radii=sdf_torso_radii,
            sdf_torso_center_y=float(torso_cy),
            sdf_arm_r=ar,
            sdf_wrist_r=float(wri_ru),
            body_region_id=body_region_id,
            neck_base_y=float(y_nk_base),
            neck_top_y=float(y_nk_top),
            is_bare_body=True,
            has_welded_head=bool(use_welded_head),
            tri_mask_head=is_head_tri if use_welded_head else None,
            welded_head_specs=welded_head_specs,
            mouth_vert_role=mouth_vert_role if use_welded_head else None,
            facial_harmonic_weights=facial_harmonic_weights if use_welded_head else None,
            mouth_seam_vert_idx=mouth_seam_vert_idx if use_welded_head else None,
            mouth_seam_ext_tris=mouth_seam_ext_tris if use_welded_head else None,
            rest_edge_avg=rest_edge_avg,
            normal_protect_mask=normal_protect_mask,
            cor_pivots=cor_pivots,
            has_cor=has_cor,
            delta_mush=delta_mush,
            tissue_data=tissue_data,
            has_welded_legs=bool(include_legs),
            hip_smooth_weights=hip_smooth_weights,
            osd_cage_rest=osd_cage_rest_b,
            osd_indptr=osd_ip_b,
            osd_indices=osd_ix_b,
            osd_data=osd_dt_b,
            rbf_psd=rbf_psd,
            bone_colliders=bone_colliders,
            volumetric_flesh=volumetric_flesh,
            bust_sdf_params=bust_sdf_params,
        )

    eff_lvl = max(0, min(3, int(subdiv_levels)))
    if eff_lvl <= 1:
        sub_c = _subdivide_catmull_clark(builder) if eff_lvl == 1 else builder
        out_b = _finalize_body_level(sub_c, eff_lvl, compute_deform_state=True, apply_limit_proj=(eff_lvl == 1))
        out_b.nails_data = build_nails_3d(out_b, config, include_foot_nails=bool(include_legs))
        return out_b

    # Phase 100: Pixar Cage-Deform (L1) + Single OpenSubdiv CSR Limit Surface Evaluation (L2+)
    sub_cage = _subdivide_catmull_clark(builder)
    sub_fine = sub_cage
    s_ip: Optional[np.ndarray] = None
    s_ix: Optional[np.ndarray] = None
    s_dt: Optional[np.ndarray] = None
    for _ in range(eff_lvl - 1):
        st_ip, st_ix, st_dt = build_manifold_cc_stencil_csr(len(sub_fine.verts), sub_fine.quads)
        if s_ip is None:
            s_ip, s_ix, s_dt = st_ip, st_ix, st_dt
        else:
            s_ip, s_ix, s_dt = compose_csr_stencils(st_ip, st_ix, st_dt, s_ip, s_ix, s_dt)
        sub_fine = _subdivide_catmull_clark(sub_fine)

    osd_cage_b = _finalize_body_level(sub_cage, 1, compute_deform_state=True, apply_limit_proj=False, skip_head_snap=True)
    fine_b = _finalize_body_level(sub_fine, eff_lvl, compute_deform_state=False, apply_limit_proj=False, skip_head_snap=False)

    assert s_ip is not None and s_ix is not None and s_dt is not None
    lock_fine = (fine_b.body_region_id == 5)
    if include_legs and sole_y_welded is not None:
        lock_fine = lock_fine | (fine_b.mesh.sim_verts[:, 1] <= (float(sole_y_welded) + 0.08))
    l_ip, l_ix, l_dt = build_catmull_clark_limit_stencil_csr(
        len(fine_b.mesh.sim_verts), fine_b.mesh.sim_quads, lock_mask=lock_fine,
    )
    osd_ip, osd_ix, osd_dt = compose_csr_stencils(l_ip, l_ix, l_dt, s_ip, s_ix, s_dt)
    v_fine_lim = apply_csr_stencil_numba(osd_ip, osd_ix, osd_dt, osd_cage_b.mesh.sim_verts)

    v_fine_orig = fine_b.mesh.sim_verts.copy()
    head_mask_f = (fine_b.body_region_id == 5)
    detail_idx_f = np.nonzero(head_mask_f)[0].astype(np.int32)
    detail_off_f = (
        (v_fine_orig[detail_idx_f] - v_fine_lim[detail_idx_f]).astype(np.float32)
        if detail_idx_f.size > 0
        else np.zeros((0, 3), dtype=np.float32)
    )
    v_fine_final = v_fine_lim.copy()
    if detail_idx_f.size > 0:
        v_fine_final[detail_idx_f] = v_fine_orig[detail_idx_f]
    fine_b.mesh.sim_verts = v_fine_final
    fine_b.mesh.sim_normals = compute_normals_numba(v_fine_final, fine_b.mesh.sim_tris)
    fine_b.rest_edge_avg = compute_rest_edge_avg_numba(v_fine_final, fine_b.nbr_offsets, fine_b.nbr_indices)
    fine_b.osd_cage = osd_cage_b
    fine_b.osd_indptr = osd_ip
    fine_b.osd_indices = osd_ix
    fine_b.osd_data = osd_dt
    fine_b.osd_detail_idx = detail_idx_f
    fine_b.osd_detail_rest_offsets = detail_off_f
    fine_b.cor_pivots = osd_cage_b.cor_pivots
    fine_b.has_cor = osd_cage_b.has_cor
    fine_b.delta_mush = osd_cage_b.delta_mush
    fine_b.tissue_data = osd_cage_b.tissue_data
    fine_b.rbf_psd = osd_cage_b.rbf_psd
    fine_b.bone_colliders = osd_cage_b.bone_colliders
    fine_b.volumetric_flesh = osd_cage_b.volumetric_flesh
    fine_b.nails_data = build_nails_3d(fine_b, config, include_foot_nails=bool(include_legs))
    return fine_b


def deform_bare_body_3d(
    body: BareBodyData,
    rig: Any,
    *,
    tilt_wrist_bone: bool = True,
    apply_hand_psd: bool = True,
    dt: float = 0.0,
    tissue_state: Optional[TissueDynamicsState] = None,
    _skip_facial_morph: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Studio-grade bare anatomical body deformation:
      1. 53-bone kinematics with natural bare scapulohumeral clavicle elevation (broad Idle, non-hunched Hips).
      2. Unified pivot-centered spherical deltoid SLERP + Bishop-frame circular-arc elbow (`deform_bare_body_numba`).
      3. Tangent-continuous superior shoulder arch + inferior axillary arch on raised arms (`Pointing`/`Waving`).
      4. Light volume-preserving fairing + analytical ribcage anti-clipping.
    """
    m_data = body.mesh
    rp = m_data.rest_pose

    # Phase 100 Fast Path: Deform L1 Control Cage -> Single OpenSubdiv CSR Limit Surface Evaluation (L2+)
    # + Rotated Fine Craniofacial Sculpt & Live L2 FACS Morph Residuals (0.000000u exact Rest identity!)
    if body.osd_cage is not None and body.osd_indptr is not None:
        cage_verts, posed_arm_pts_8, dq_r, dq_d, posed_quats, joint_flex_sin, thenar_opp = deform_bare_body_3d(
            body.osd_cage,
            rig,
            tilt_wrist_bone=tilt_wrist_bone,
            apply_hand_psd=apply_hand_psd,
            dt=dt,
            tissue_state=tissue_state,
            _skip_facial_morph=True,
        )
        s_verts = apply_csr_stencil_numba(
            body.osd_indptr, body.osd_indices, body.osd_data, cage_verts,
        )
        d_idx = body.osd_detail_idx
        d_off = body.osd_detail_rest_offsets
        if d_idx is not None and len(d_idx) > 0 and d_off is not None:
            eff_off = d_off
            if (not _skip_facial_morph) and body.has_welded_head and body.welded_head_specs is not None:
                from .facial import apply_facial_skin_morph_rest, resolve_facial_state_3d

                f_state = resolve_facial_state_3d(rig)
                if not f_state.is_neutral():
                    v_m = apply_facial_skin_morph_rest(
                        m_data.sim_verts,
                        body.welded_head_specs,
                        f_state,
                        config=getattr(rig, "config", None),
                        head_mask=(body.body_region_id == 5),
                        mouth_vert_role=body.mouth_vert_role,
                        facial_harmonic_weights=body.facial_harmonic_weights,
                        sim_tris=m_data.sim_tris,
                    )
                    eff_off = (d_off + (v_m[d_idx] - m_data.sim_verts[d_idx])).astype(np.float32)
            s_verts = apply_fine_detail_residual_numba(
                s_verts, dq_r, d_idx, m_data.bone_ids, m_data.bone_weights, eff_off,
            )
        return s_verts, posed_arm_pts_8, dq_r, dq_d, posed_quats, joint_flex_sin, thenar_opp

    dq_r, dq_d, _, _, _, posed_quats, joint_flex_sin, thenar_opp = evaluate_pose_dq_3d_ex(
        rig, rp, tilt_wrist_bone=tilt_wrist_bone,
    )

    sc_b = BONE_INDEX["spine_chest"]
    sc_q = posed_quats[sc_b]
    chest_right = _quat_rotate_vec(sc_q, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    chest_up = _quat_rotate_vec(sc_q, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    chest_fwd = _quat_rotate_vec(sc_q, np.array([0.0, 0.0, 1.0], dtype=np.float32))

    # Calibrate bare clavicle elevation subtly on hanging Idle (0 droop!) while preserving exact hand/elbow chain
    col_x = float(rp.torso_w) * 0.19
    col_y = float(rp.torso_h) * 0.48
    arm_anchors = np.array([
        rp.bone_heads[BONE_INDEX["upper_arm_L"]],
        rp.bone_heads[BONE_INDEX["lower_arm_L"]],
        rp.bone_heads[BONE_INDEX["upper_arm_R"]],
        rp.bone_heads[BONE_INDEX["lower_arm_R"]],
        [-col_x, col_y, 0.0],
        [col_x, col_y, 0.0],
        rp.bone_heads[BONE_INDEX["hand_L"]],
        rp.bone_heads[BONE_INDEX["hand_R"]],
        [0.0, 0.0, 0.0],
    ], dtype=np.float32)
    arm_bids = np.array([
        [BONE_INDEX["upper_arm_L"], 0, 0, 0],
        [BONE_INDEX["upper_arm_L"], 0, 0, 0],
        [BONE_INDEX["upper_arm_R"], 0, 0, 0],
        [BONE_INDEX["upper_arm_R"], 0, 0, 0],
        [sc_b, BONE_INDEX["clavicle_L"], 0, 0],
        [sc_b, BONE_INDEX["clavicle_R"], 0, 0],
        [BONE_INDEX["lower_arm_L"], 0, 0, 0],
        [BONE_INDEX["lower_arm_R"], 0, 0, 0],
        [sc_b, 0, 0, 0],
    ], dtype=np.int32)
    arm_bw = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.75, 0.25, 0.0, 0.0],
        [0.75, 0.25, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ], dtype=np.float32)
    sim_v_rest_base = body.osd_cage_rest if body.osd_cage_rest is not None else m_data.sim_verts
    sim_v_in = sim_v_rest_base
    if (not _skip_facial_morph) and body.has_welded_head and body.welded_head_specs is not None:
        from .facial import apply_facial_skin_morph_rest, resolve_facial_state_3d

        f_state = resolve_facial_state_3d(rig)
        if not f_state.is_neutral():
            sim_v_in = apply_facial_skin_morph_rest(
                sim_v_in,
                body.welded_head_specs,
                f_state,
                config=getattr(rig, "config", None),
                head_mask=(body.body_region_id == 5),
                mouth_vert_role=body.mouth_vert_role,
                facial_harmonic_weights=body.facial_harmonic_weights,
                sim_tris=m_data.sim_tris,
            )

    # Lazy safety initialization if BareBodyData was constructed externally
    cor_pivots = body.cor_pivots
    has_cor = body.has_cor
    if cor_pivots is None or has_cor is None or len(cor_pivots) != len(sim_v_in):
        cor_pivots, has_cor = _precompute_body_cor_pivots(
            m_data.sim_verts, m_data.sim_tris, m_data.bone_ids, m_data.bone_weights, rp,
        )
        body.cor_pivots = cor_pivots
        body.has_cor = has_cor
    dm_data = body.delta_mush
    if dm_data is None or len(dm_data.weights) != len(sim_v_in):
        dm_w = build_body_delta_mush_weights(
            body.body_region_id, m_data.bone_ids, m_data.bone_weights,
            body.nbr_offsets, body.nbr_indices, n_diffuse=3,
        )
        sh_l0 = rp.bone_heads[BONE_INDEX["upper_arm_L"]]
        sh_r0 = rp.bone_heads[BONE_INDEX["upper_arm_R"]]
        ax_l0 = rp.bone_dirs[BONE_INDEX["upper_arm_L"]]
        ax_r0 = rp.bone_dirs[BONE_INDEX["upper_arm_R"]]
        ul_dm = float(rp.uarm_len)
        c_mask_l = (
            (body.body_region_id == 0)
            | ((body.body_region_id == 1) & (((m_data.sim_verts - sh_l0[None, :]) @ ax_l0) < ul_dm * 0.62))
            | ((body.body_region_id == 2) & (((m_data.sim_verts - sh_r0[None, :]) @ ax_r0) < ul_dm * 0.62))
        )
        dm_data = precompute_delta_mush(
            m_data.sim_verts, m_data.sim_tris, body.nbr_offsets, body.nbr_indices, dm_w,
            n_iters=8, lam=0.50, crease_vert_mask=c_mask_l,
        )
        body.delta_mush = dm_data

    # Stage 0 (Phase 102): Unified SO(3) Quaternion RBF Pose-Space Deformer in Rest Space BEFORE skinning!
    # Guarantees 0.000000u exact Rest identity & C-infinity smooth blending across arbitrary 2-axis/3-axis rotations.
    rbf_data = body.rbf_psd
    if rbf_data is not None and len(rbf_data.delta_vidx) > 0:
        sim_v_in = apply_rbf_psd_rest_numba(
            sim_v_in,
            posed_quats,
            rbf_data.drv_parent,
            rbf_data.drv_child,
            rbf_data.drv_key_off,
            rbf_data.drv_gram_off,
            rbf_data.all_key_quats,
            rbf_data.all_sigmas,
            rbf_data.all_inv_gram,
            rbf_data.delta_offsets,
            rbf_data.delta_vidx,
            rbf_data.delta_vecs,
        )

    # Stage 1 (Disney SIGGRAPH 2016): Unified Center-of-Rotation Skinning across all 88 bones
    s_verts = skin_cor_numba(
        sim_v_in, m_data.bone_ids, m_data.bone_weights, dq_r, dq_d, cor_pivots, has_cor,
    )
    posed_arm_pts = skin_dqs_numba(arm_anchors, arm_bids, arm_bw, dq_r, dq_d)
    t_pos = posed_arm_pts[8]
    ar = float(rp.arm_r)

    # Stage 2 (Pixar/Disney SIGGRAPH 2014): Tangent-Space Delta Mush across shoulders, axilla, elbows & wrists
    # (strictly 0.0 on welded head/face and float32-exact identity at Rest!)
    if len(dm_data.active_idx) > 0:
        s_verts = apply_delta_mush_numba(
            s_verts,
            m_data.sim_tris,
            body.nbr_offsets,
            body.nbr_indices,
            dm_data.active_idx,
            dm_data.weights,
            dm_data.ref_nbr,
            dm_data.deltas,
            dm_data.n_iters,
            dm_data.lam,
            dm_data.rest_edge_len,
        )

    # Stage 3: Omni-Directional Shoulder Ball-Socket Fullness (Phase 94) + Elbow Y-Fold Contact
    arm_frames = np.zeros((2, 10, 3), dtype=np.float32)
    shoulder_frames = np.zeros((2, 10, 3), dtype=np.float32)
    sh_deflect_max = 0.0
    for sd, u_k, l_k, h_k, sh_i, el_i, wr_i in (
        (0, "upper_arm_L", "lower_arm_L", "hand_L", 0, 1, 6),
        (1, "upper_arm_R", "lower_arm_R", "hand_R", 2, 3, 7),
    ):
        u_b, l_b, h_b = BONE_INDEX[u_k], BONE_INDEX[l_k], BONE_INDEX[h_k]
        S0 = rp.bone_heads[u_b].astype(np.float64)
        E0 = rp.bone_heads[l_b].astype(np.float64)
        W0 = rp.bone_heads[h_b].astype(np.float64)
        ax0 = E0 - S0
        L1 = max(1e-5, float(np.linalg.norm(ax0)))
        ax0 /= L1
        L2 = max(1e-5, float(np.linalg.norm(W0 - E0)))

        S = posed_arm_pts[sh_i].astype(np.float64)
        E = posed_arm_pts[el_i].astype(np.float64)
        W = posed_arm_pts[wr_i].astype(np.float64)
        t1 = E - S
        t1 /= max(1e-5, float(np.linalg.norm(t1)))
        t2 = W - E
        t2 /= max(1e-5, float(np.linalg.norm(t2)))

        ax0_ch = _quat_rotate_vec(sc_q, ax0.astype(np.float32)).astype(np.float64)
        ax0_ch /= max(1e-8, float(np.linalg.norm(ax0_ch)))
        sh_ang = math.acos(float(np.clip(np.dot(t1, ax0_ch), -1.0, 1.0)))
        if sh_ang > sh_deflect_max:
            sh_deflect_max = sh_ang
        if sh_ang > 0.18:
            b_in_sh = t1 - float(np.dot(t1, ax0_ch)) * ax0_ch
            b_in_n = float(np.linalg.norm(b_in_sh))
            if b_in_n > 1e-4:
                b_in_sh /= b_in_n
                shoulder_frames[sd, 0] = S0
                shoulder_frames[sd, 1] = ax0
                shoulder_frames[sd, 2] = S
                shoulder_frames[sd, 3] = t1
                shoulder_frames[sd, 4] = ax0_ch
                shoulder_frames[sd, 5] = b_in_sh
                shoulder_frames[sd, 6] = chest_up
                shoulder_frames[sd, 7] = (L1, sh_ang, 1.0)
                shoulder_frames[sd, 8] = chest_right
                shoulder_frames[sd, 9] = (float(body.sdf_torso_radii[0]), float(rp.torso_h), float(t_pos[0]))

        theta = math.acos(float(np.clip(np.dot(t1, t2), -0.99, 1.0)))
        hv = np.cross(t1, t2)
        hn = float(np.linalg.norm(hv))
        if hn > 1e-4 and theta >= 0.48:
            h_ax = hv / hn
            b_out = t1 - t2
            b_out /= max(1e-8, float(np.linalg.norm(b_out)))
            n_bis = t1 + t2
            n_bis /= max(1e-8, float(np.linalg.norm(n_bis)))
            arm_frames[sd, 0] = S0
            arm_frames[sd, 1] = ax0
            arm_frames[sd, 2] = E
            arm_frames[sd, 3] = b_out
            arm_frames[sd, 4] = n_bis
            arm_frames[sd, 5] = h_ax
            arm_frames[sd, 6] = (L1, L2, theta)
            arm_frames[sd, 7] = (1.0, 0.0, 0.0)
            arm_frames[sd, 8] = S
            arm_frames[sd, 9] = W

    if shoulder_frames[0, 7, 2] > 0.5 or shoulder_frames[1, 7, 2] > 0.5:
        s_verts = apply_shoulder_ball_socket_numba(
            s_verts, m_data.sim_verts, body.body_region_id, shoulder_frames, ar,
        )
    s_verts = apply_elbow_bisector_contact_numba(
        s_verts, m_data.sim_verts, body.body_region_id, arm_frames, ar, 0,
    )

    t_data = body.tissue_data
    if t_data is None or t_data.fascia_mobility is None:
        t_data = precompute_body_tissue_data(
            m_data.sim_verts, m_data.sim_normals, m_data.bone_ids, m_data.bone_weights,
            body.body_region_id, rp, float(body.neck_base_y), float(body.neck_top_y),
            fallback_arm_scale=float(body.arm_muscle_scale),
            nbr_offsets=body.nbr_offsets,
            nbr_indices=body.nbr_indices,
        )
        body.tissue_data = t_data

    # Stage 3b (Phase 88): 3-Axis Anatomical Ribcage Breathing (0.0000u when breath == 0.0!)
    pose_obj = getattr(rig, "pose", rig)
    breath_val = float(getattr(pose_obj, "breath", 0.0))
    if abs(breath_val) > 1e-4:
        s_verts = apply_ribcage_breathing_numba(
            s_verts,
            m_data.sim_verts,
            body.body_region_id,
            chest_right.astype(np.float32),
            chest_up.astype(np.float32),
            chest_fwd.astype(np.float32),
            float(rp.torso_w),
            float(rp.torso_h),
            body.sdf_torso_radii,
            breath_val,
        )

    # Stage 3c (Phase 88): Articulated Scapula Gliding, Torso/Arm Muscle PSD & Contralateral SCM Neck Tendons
    arm_psd_params = np.zeros((2, 6), dtype=np.float32)
    arm_psd_frames = np.zeros((2, 8, 3), dtype=np.float32)
    ch_r64 = chest_right.astype(np.float64)
    ch_u64 = chest_up.astype(np.float64)
    ch_f64 = chest_fwd.astype(np.float64)
    for sd, u_k, l_k, h_k, ftw_k, sh_i, el_i, wr_i in (
        (0, "upper_arm_L", "lower_arm_L", "hand_L", "forearm_twist_L", 0, 1, 6),
        (1, "upper_arm_R", "lower_arm_R", "hand_R", "forearm_twist_R", 2, 3, 7),
    ):
        u_b, l_b, h_b, ftw_b = BONE_INDEX[u_k], BONE_INDEX[l_k], BONE_INDEX[h_k], BONE_INDEX[ftw_k]
        S0 = rp.bone_heads[u_b].astype(np.float64)
        E0 = rp.bone_heads[l_b].astype(np.float64)
        W0 = rp.bone_heads[h_b].astype(np.float64)
        ax0 = E0 - S0
        L1 = max(1e-5, float(np.linalg.norm(ax0)))
        ax0 /= L1
        L2 = max(1e-5, float(np.linalg.norm(W0 - E0)))

        S = posed_arm_pts[sh_i].astype(np.float64)
        E = posed_arm_pts[el_i].astype(np.float64)
        W = posed_arm_pts[wr_i].astype(np.float64)
        t1 = E - S
        t1 /= max(1e-5, float(np.linalg.norm(t1)))
        t2 = W - E
        t2 /= max(1e-5, float(np.linalg.norm(t2)))

        ax0_ch = _quat_rotate_vec(sc_q, ax0.astype(np.float32)).astype(np.float64)
        ax0_ch /= max(1e-8, float(np.linalg.norm(ax0_ch)))
        el_rise = float(np.dot(t1 - ax0_ch, ch_u64))
        fwd_pro = float(np.dot(t1 - ax0_ch, ch_f64))
        elev_act = max(0.0, min(1.0, (el_rise - 0.14) / 1.15))
        elev_act = elev_act * elev_act * (3.0 - 2.0 * elev_act)
        pro_act = max(0.0, min(1.0, (fwd_pro - 0.12) / 0.85))
        pro_act = pro_act * pro_act * (3.0 - 2.0 * pro_act)
        ret_act = max(0.0, min(1.0, (-fwd_pro - 0.10) / 0.65))
        ret_act = ret_act * ret_act * (3.0 - 2.0 * ret_act)

        elb_flex = math.acos(float(np.clip(np.dot(t1, t2), -0.99, 1.0)))
        q_la = posed_quats[l_b].astype(np.float64)
        q_ft = posed_quats[ftw_b].astype(np.float64)
        dot_ft = min(1.0, abs(float(np.dot(q_la, q_ft))))
        pron_rad = 2.0 * math.acos(dot_ft)
        f_pron = max(0.0, min(1.0, (pron_rad - 0.10) / 0.90))

        q_ua = posed_quats[u_b].astype(np.float32)
        u_ant = _quat_rotate_vec(q_ua, np.array([0.0, 0.0, 1.0], dtype=np.float32)).astype(np.float64)
        u_ant -= t1 * float(np.dot(u_ant, t1))
        u_ant /= max(1e-8, float(np.linalg.norm(u_ant)))

        u_sup = _quat_rotate_vec(q_ua, np.array([0.0, 1.0, 0.0], dtype=np.float32)).astype(np.float64)
        u_sup -= t1 * float(np.dot(u_sup, t1))
        u_sup /= max(1e-8, float(np.linalg.norm(u_sup)))

        f_rad = _quat_rotate_vec(posed_quats[l_b].astype(np.float32), np.array([0.0, 0.65, 0.76], dtype=np.float32)).astype(np.float64)
        f_rad -= t2 * float(np.dot(f_rad, t2))
        f_rad /= max(1e-8, float(np.linalg.norm(f_rad)))

        is_act = 1.0 if (elev_act > 1e-4 or pro_act > 1e-4 or ret_act > 1e-4 or elb_flex > 0.32 or f_pron > 1e-4) else 0.0
        arm_psd_params[sd] = (elev_act, pro_act, ret_act, elb_flex, f_pron, is_act)
        arm_psd_frames[sd, 0] = S0
        arm_psd_frames[sd, 1] = ax0
        arm_psd_frames[sd, 2] = E0
        arm_psd_frames[sd, 3] = t1
        arm_psd_frames[sd, 4] = u_ant
        arm_psd_frames[sd, 5] = u_sup
        arm_psd_frames[sd, 6] = f_rad
        arm_psd_frames[sd, 7] = (L1, L2, 0.0)

    q_hd = posed_quats[BONE_INDEX["head"]].astype(np.float32)
    q_nk = posed_quats[BONE_INDEX["neck"]].astype(np.float32)
    hd_fwd = _quat_rotate_vec(q_hd, np.array([0.0, 0.0, 1.0], dtype=np.float32)).astype(np.float64)
    head_yaw_rad = math.atan2(float(np.dot(hd_fwd, ch_r64)), max(1e-5, float(np.dot(hd_fwd, ch_f64))))
    head_pitch_rad = math.asin(float(np.clip(-float(np.dot(hd_fwd, ch_u64)), -1.0, 1.0)))

    s_verts = apply_scapula_and_torso_muscle_psd_numba(
        s_verts,
        m_data.sim_verts,
        body.body_region_id,
        chest_right.astype(np.float32),
        chest_up.astype(np.float32),
        chest_fwd.astype(np.float32),
        float(rp.torso_w),
        float(rp.torso_h),
        body.sdf_torso_radii,
        ar,
        float(t_data.muscle_scale),
        arm_psd_params,
        arm_psd_frames,
        t_data.neck_idx,
        t_data.neck_side,
        t_data.neck_cord_w,
        t_data.neck_rest_dir,
        q_nk,
        float(head_yaw_rad),
        float(head_pitch_rad),
        float(getattr(t_data, "pec_psd_scale", 1.0)),
    )

    # Stage 3d (Phase 88): Re-wired Articulated Hand Knuckle, Palmar Crease & Thenar Pad PSD
    if apply_hand_psd and len(t_data.psd_knuckle_idx) > 0:
        s_verts = apply_hand_psd_numba(
            s_verts,
            posed_quats,
            joint_flex_sin,
            t_data.psd_knuckle_idx,
            t_data.psd_knuckle_parent,
            t_data.psd_knuckle_bone,
            t_data.psd_knuckle_dir,
            t_data.psd_knuckle_w,
            t_data.psd_crease_idx,
            t_data.psd_crease_parent,
            t_data.psd_crease_bone,
            t_data.psd_crease_dir,
            t_data.psd_crease_w,
            t_data.psd_thenar_idx,
            t_data.psd_thenar_side,
            t_data.psd_thenar_dir,
            t_data.psd_thenar_w,
            thenar_opp,
            BONE_INDEX["hand_L"],
            BONE_INDEX["hand_R"],
        )

    # Stage 4: Dihedral-guided shoulder/axilla crease opener (0.0000u at Rest, <= 0.05u max shift),
    # pose-gated inner-elbow-only pillow fairing (0.0 on outer olecranon & 0.0 at Rest!),
    # ribcage anti-clipping, & subtle hand fairing
    if len(dm_data.crease_edges) > 0:
        s_verts = relax_sharp_joint_creases_numba(s_verts, dm_data.crease_edges, 0.5299, 6, 0.30)

    max_elb_th = max(float(arm_frames[0, 6, 2]), float(arm_frames[1, 6, 2]))
    # Phase 107A: Pose-gated Cervical Neck-Shaft, Carpal Wrist-Collar, & Overhead Acromion Fairing
    # Strictly 0.000000u at Rest Pose and 0.0 on rigid skull/face & distal fingers!
    if len(body.nbr_offsets) == len(s_verts) + 1:
        # (A) Cervical neck-shaft fairing (eliminates throat accordioning on 60 deg yaw + 25 deg pitch!)
        neck_rot_mag = math.hypot(float(head_yaw_rad), float(head_pitch_rad))
        if neck_rot_mag > 0.14:
            _b_nkl, _b_nkm, _b_nkh, _b_hdc = (
                BONE_INDEX["neck_lower"], BONE_INDEX["neck"], BONE_INDEX["neck_upper"], BONE_INDEX["head"],
            )
            _w_nkc = np.sum(
                np.where(
                    (m_data.bone_ids == _b_nkl) | (m_data.bone_ids == _b_nkm) | (m_data.bone_ids == _b_nkh),
                    m_data.bone_weights, 0.0,
                ),
                axis=1,
            )
            _w_hdc = np.sum(np.where(m_data.bone_ids == _b_hdc, m_data.bone_weights, 0.0), axis=1)
            _u_nr = min(1.0, (neck_rot_mag - 0.14) / 0.50)
            _w_nr = _u_nr * _u_nr * (3.0 - 2.0 * _u_nr)
            nk_fair_w = np.where(
                (_w_nkc > 0.08) & (_w_hdc < 0.80),
                np.clip(_w_nkc * 1.25, 0.0, 1.0) * np.clip((0.80 - _w_hdc) / 0.35, 0.0, 1.0) * (0.85 * _w_nr),
                0.0,
            ).astype(np.float32)
            if float(nk_fair_w.max()) > 1e-3:
                s_verts = taubin_smooth_numba(
                    s_verts, body.nbr_offsets, body.nbr_indices, nk_fair_w, 12, 0.44, -0.40,
                )
                # Phase 108: Cervical neck-shaft geodesic strain limiter (eliminates thin-strip throat ripples
                # on combined 60 deg yaw + 25 deg pitch while keeping skull/face 100% locked at 0.0!)
                s_verts = apply_masked_geodesic_strain_limit_numba(
                    s_verts, m_data.sim_verts, body.nbr_offsets, body.nbr_indices,
                    nk_fair_w, 1.44, 0.48, 12,
                )

        # (B) Carpal wrist-collar fairing on deep wrist flexion/extension (strictly 0.0 on fingers!)
        wr_fair_w = np.zeros(len(s_verts), dtype=np.float32)
        sv_r0_w = m_data.sim_verts.astype(np.float64)
        for _sd_w, _sfx_wf in ((0, "L"), (1, "R")):
            _b_la_wf = BONE_INDEX[f"lower_arm_{_sfx_wf}"]
            _b_hd_wf = BONE_INDEX[f"hand_{_sfx_wf}"]
            _q_la_w = posed_quats[_b_la_wf].astype(np.float64)
            _q_hd_w = posed_quats[_b_hd_wf].astype(np.float64)
            _d_la = _quat_rotate_vec(_q_la_w.astype(np.float32), rp.bone_dirs[_b_la_wf]).astype(np.float64)
            _d_hd = _quat_rotate_vec(_q_hd_w.astype(np.float32), rp.bone_dirs[_b_hd_wf]).astype(np.float64)
            _wr_ang = math.acos(float(np.clip(np.dot(_d_la, _d_hd), -0.999, 1.0)))
            if _wr_ang <= 0.22:
                continue
            _u_wa = min(1.0, (_wr_ang - 0.22) / 0.72)
            _w_wa = _u_wa * _u_wa * (3.0 - 2.0 * _u_wa)
            _p_el_wf = rp.bone_heads[_b_la_wf].astype(np.float64)
            _p_wr_wf = rp.bone_heads[_b_hd_wf].astype(np.float64)
            _ax_wf = _p_wr_wf - _p_el_wf
            _ax_wf /= max(1e-5, float(np.linalg.norm(_ax_wf)))
            _s_wf = (sv_r0_w - _p_wr_wf[None, :]) @ _ax_wf
            _reg_a_wf = 1 if _sd_w == 0 else 2
            _reg_h_wf = 3 if _sd_w == 0 else 4
            _m_wc = ((body.body_region_id == _reg_a_wf) | (body.body_region_id == _reg_h_wf)) & (_s_wf > -ar * 1.20) & (_s_wf < ar * 0.78)
            if np.any(_m_wc):
                _idx_wc = np.nonzero(_m_wc)[0]
                _s_loc = _s_wf[_idx_wc]
                _u_wl = np.where(
                    _s_loc < 0.0,
                    np.clip(1.0 + _s_loc / max(1e-4, ar * 1.20), 0.0, 1.0),
                    np.clip(1.0 - _s_loc / max(1e-4, ar * 0.78), 0.0, 1.0),
                )
                _w_wl = _u_wl * _u_wl * (3.0 - 2.0 * _u_wl)
                wr_fair_w[_idx_wc] = np.maximum(wr_fair_w[_idx_wc], (0.72 * _w_wa * _w_wl).astype(np.float32))
        if float(wr_fair_w.max()) > 1e-3:
            s_verts = taubin_smooth_numba(
                s_verts, body.nbr_offsets, body.nbr_indices, wr_fair_w, 8, 0.40, -0.37,
            )

        # (C) Superior acromion overhead fillet fairing (`el_rise > 0.62`, ~115-155 deg overhead)
        oh_fair_w = np.zeros(len(s_verts), dtype=np.float32)
        for sd_o in range(2):
            el_o = float(arm_psd_params[sd_o, 0])
            if el_o <= 0.62:
                continue
            u_oh = min(1.0, (el_o - 0.62) / 0.38)
            w_oh_s = u_oh * u_oh * (3.0 - 2.0 * u_oh)
            sx_o = -1.0 if sd_o == 0 else 1.0
            reg_ao = 1 if sd_o == 0 else 2
            S0_o = rp.bone_heads[BONE_INDEX["upper_arm_L" if sd_o == 0 else "upper_arm_R"]].astype(np.float64)
            m_ac = (
                ((body.body_region_id == 0) | (body.body_region_id == reg_ao))
                & (sx_o * sv_r0_w[:, 0] > rp.torso_w * 0.28)
                & (sv_r0_w[:, 1] > S0_o[1] + 0.10 * ar)
                & (np.linalg.norm(sv_r0_w - (S0_o + np.array([0.0, 0.70 * ar, 0.0]))[None, :], axis=1) < ar * 2.15)
            )
            if np.any(m_ac):
                idx_ac = np.nonzero(m_ac)[0]
                d_ac = np.linalg.norm(sv_r0_w[idx_ac] - (S0_o + np.array([0.0, 0.70 * ar, 0.0]))[None, :], axis=1)
                u_d = np.clip(1.0 - d_ac / max(1e-4, ar * 2.15), 0.0, 1.0)
                w_d = u_d * u_d * (3.0 - 2.0 * u_d)
                oh_fair_w[idx_ac] = np.maximum(oh_fair_w[idx_ac], (0.68 * w_oh_s * w_d).astype(np.float32))
        if float(oh_fair_w.max()) > 1e-3:
            s_verts = taubin_smooth_numba(
                s_verts, body.nbr_offsets, body.nbr_indices, oh_fair_w, 6, 0.40, -0.37,
            )

    if max_elb_th > 0.55 and len(body.nbr_offsets) == len(s_verts) + 1:
        elb_fair_w = np.zeros(len(s_verts), dtype=np.float32)
        for sd_e in range(2):
            th_e = float(arm_frames[sd_e, 6, 2])
            if arm_frames[sd_e, 7, 0] < 0.5 or th_e <= 0.55:
                continue
            reg_e = 1 if sd_e == 0 else 2
            m_re = body.body_region_id == reg_e
            if not np.any(m_re):
                continue
            S0_e = arm_frames[sd_e, 0].astype(np.float64)
            ax0_e = arm_frames[sd_e, 1].astype(np.float64)
            E_e = arm_frames[sd_e, 2].astype(np.float64)
            bo_e = arm_frames[sd_e, 3].astype(np.float64)
            ha_e = arm_frames[sd_e, 5].astype(np.float64)
            L1_e = float(arm_frames[sd_e, 6, 0])
            idx_e = np.nonzero(m_re)[0]
            dz_e = ((m_data.sim_verts[idx_e].astype(np.float64) - S0_e[None, :]) @ ax0_e) - L1_e
            rel_e = s_verts[idx_e].astype(np.float64) - E_e[None, :]
            po_e = rel_e @ bo_e
            pl_e = rel_e @ ha_e
            u_dz = np.clip(1.0 - np.abs(dz_e) / max(1e-4, ar * 1.35), 0.0, 1.0)
            w_dz = u_dz * u_dz * (3.0 - 2.0 * u_dz)
            # Phase 93: Smooth ONLY the lateral dimple flanks & transition band (NEVER pry open the inner Y-fold!)
            u_out_e = np.clip((po_e + 0.08 * ar) / max(1e-4, 0.36 * ar), 0.0, 1.0)
            w_out_e = u_out_e * u_out_e * (3.0 - 2.0 * u_out_e)
            u_lat_e = np.clip((np.abs(pl_e) - 0.38 * ar) / max(1e-4, 0.32 * ar), 0.0, 1.0)
            w_lat_e = u_lat_e * u_lat_e * (3.0 - 2.0 * u_lat_e)
            w_flank = np.maximum(w_out_e, w_lat_e)
            # Phase 107A: Keep outer olecranon silhouette rounded & smooth even at 130 deg deep flex
            u_olec_cut = np.clip((0.68 * ar - po_e) / max(1e-4, 0.38 * ar), 0.0, 1.0)
            w_olec_m = 0.28 + 0.72 * (u_olec_cut * u_olec_cut * (3.0 - 2.0 * u_olec_cut))
            w_flank *= w_olec_m
            u_th_e = min(1.0, (th_e - 0.55) / 0.85)
            w_th_e = u_th_e * u_th_e * (3.0 - 2.0 * u_th_e)
            elb_fair_w[idx_e] = (0.60 * w_th_e * w_dz * w_flank).astype(np.float32)
        if float(elb_fair_w.max()) > 1e-3:
            s_verts = taubin_smooth_numba(
                s_verts, body.nbr_offsets, body.nbr_indices, elb_fair_w, 4, 0.36, -0.34,
            )
            e_ce = body.elbow_crease_edges
            if e_ce is None:
                e_mask = np.zeros(len(s_verts), dtype=bool)
                for reg_c, ub_c, lb_c in (
                    (1, BONE_INDEX["upper_arm_L"], BONE_INDEX["lower_arm_L"]),
                    (2, BONE_INDEX["upper_arm_R"], BONE_INDEX["lower_arm_R"]),
                ):
                    m_c = body.body_region_id == reg_c
                    if np.any(m_c):
                        s0_c = rp.bone_heads[ub_c].astype(np.float64)
                        ax_c = rp.bone_heads[lb_c].astype(np.float64) - s0_c
                        l1_c = max(1e-5, float(np.linalg.norm(ax_c)))
                        ax_c /= l1_c
                        idx_c = np.nonzero(m_c)[0]
                        dz_c = ((m_data.sim_verts[idx_c].astype(np.float64) - s0_c[None, :]) @ ax_c) - l1_c
                        e_mask[idx_c[np.abs(dz_c) < ar * 1.60]] = True
                tris_b = m_data.sim_tris
                t_keep = e_mask[tris_b[:, 0]] & e_mask[tris_b[:, 1]] & e_mask[tris_b[:, 2]]
                t_sub = tris_b[t_keep]
                e_ce = np.zeros((0, 4), dtype=np.int32)
                if len(t_sub) > 0:
                    all_e = np.vstack([t_sub[:, [0, 1]], t_sub[:, [1, 2]], t_sub[:, [2, 0]]])
                    all_t = np.tile(np.arange(len(t_sub), dtype=np.int32), 3)
                    lo_e = np.minimum(all_e[:, 0], all_e[:, 1])
                    hi_e = np.maximum(all_e[:, 0], all_e[:, 1])
                    keys_e = lo_e.astype(np.int64) * 1000000 + hi_e.astype(np.int64)
                    ord_e = np.argsort(keys_e)
                    ks_e, ts_e, los_e, his_e = keys_e[ord_e], all_t[ord_e], lo_e[ord_e], hi_e[ord_e]
                    same_e = ks_e[:-1] == ks_e[1:]
                    if np.any(same_e):
                        u_a, v_a = los_e[:-1][same_e], his_e[:-1][same_e]
                        t1_a, t2_a = ts_e[:-1][same_e], ts_e[1:][same_e]
                        o1_a = np.sum(t_sub[t1_a], axis=1) - u_a - v_a
                        o2_a = np.sum(t_sub[t2_a], axis=1) - u_a - v_a
                        e_ce = np.column_stack([u_a, v_a, o1_a, o2_a]).astype(np.int32)
                body.elbow_crease_edges = e_ce
            if len(e_ce) > 0:
                in_ok = (elb_fair_w[e_ce[:, 0]] > 0.12) & (elb_fair_w[e_ce[:, 1]] > 0.12)
                if np.any(in_ok):
                    s_verts = relax_sharp_joint_creases_numba(s_verts, e_ce[in_ok], 0.7660, 10, 0.34)

    s_verts = project_bare_arms_outside_ribcage_numba(
        s_verts, body.body_region_id, t_pos,
        chest_right, chest_up, chest_fwd,
        body.sdf_torso_center_y, body.sdf_torso_radii, ar,
    )
    if body.bust_sdf_params is not None and len(body.bust_sdf_params) >= 6:
        s_verts = project_bare_arms_outside_bust_numba(
            s_verts, body.body_region_id, t_pos,
            chest_right, chest_up, chest_fwd,
            body.bust_sdf_params, ar,
        )
    if apply_hand_psd and len(body.hand_fair_weights) > 0:
        s_verts = taubin_smooth_numba(
            s_verts, body.nbr_offsets, body.nbr_indices, body.hand_fair_weights, 2, 0.20, -0.208,
        )
        # Phase 108: Pose-gated Thumb-CMC Web & Finger-Knuckle Geodesic Strain Limiter (runs AFTER hand fairing!)
        # Strictly 0.000000u at Rest Pose and 0.0 on rigid fingertips!
        max_dig_fl = float(joint_flex_sin.max()) if len(joint_flex_sin) > 0 else 0.0
        max_th_opp = max(abs(float(thenar_opp[0])), abs(float(thenar_opp[1]))) if len(thenar_opp) >= 2 else 0.0
        if max(max_dig_fl, max_th_opp) > 0.16 and len(body.nbr_offsets) == len(s_verts) + 1:
            _h_mob = np.zeros(len(s_verts), dtype=np.float32)
            _u_df = min(1.0, (max(max_dig_fl, max_th_opp) - 0.16) / 0.50)
            _w_df = _u_df * _u_df * (3.0 - 2.0 * _u_df)
            _tip_bs_h = [
                BONE_INDEX[f"{d}_tip_{s}"]
                for s in ("L", "R")
                for d in ("thumb", "index", "middle", "ring", "pinky")
                if f"{d}_tip_{s}" in BONE_INDEX
            ]
            _is_ft_h = np.any(np.isin(m_data.bone_ids, _tip_bs_h), axis=1) if _tip_bs_h else np.zeros(len(s_verts), dtype=bool)
            _mw_h = m_data.bone_weights.max(axis=1)
            _m_hj = ((body.body_region_id == 3) | (body.body_region_id == 4)) & (~_is_ft_h) & (_mw_h < 0.96)
            if np.any(_m_hj):
                _h_mob[_m_hj] = (np.clip((0.96 - _mw_h[_m_hj]) / 0.28, 0.25, 1.0) * (0.85 * _w_df)).astype(np.float32)
                s_verts = apply_masked_geodesic_strain_limit_numba(
                    s_verts, m_data.sim_verts, body.nbr_offsets, body.nbr_indices,
                    _h_mob, 1.46, 0.45, 24,
                )

    # Stage 4a-legs (Phase 99): Unified welded bare leg/hip anatomy (free-space rounded glutes + diagonal inguinal crease + knees)
    if bool(getattr(body, "has_welded_legs", False)):
        leg_anchors = np.array([
            rp.bone_heads[BONE_INDEX["thigh_L"]],
            rp.bone_heads[BONE_INDEX["shin_L"]],
            rp.bone_heads[BONE_INDEX["foot_L"]],
            rp.bone_heads[BONE_INDEX["thigh_R"]],
            rp.bone_heads[BONE_INDEX["shin_R"]],
            rp.bone_heads[BONE_INDEX["foot_R"]],
        ], dtype=np.float32)
        la_bids = np.array([
            [BONE_INDEX["thigh_L"], 0, 0, 0],
            [BONE_INDEX["shin_L"], 0, 0, 0],
            [BONE_INDEX["foot_L"], 0, 0, 0],
            [BONE_INDEX["thigh_R"], 0, 0, 0],
            [BONE_INDEX["shin_R"], 0, 0, 0],
            [BONE_INDEX["foot_R"], 0, 0, 0],
        ], dtype=np.int32)
        la_bw = np.zeros((6, 4), dtype=np.float32)
        la_bw[:, 0] = 1.0
        posed_leg_pts = skin_dqs_numba(leg_anchors, la_bids, la_bw, dq_r, dq_d)
        pel_b = BONE_INDEX["pelvis"]
        q_pel = posed_quats[pel_b].astype(np.float32)
        pel_down = _quat_rotate_vec(q_pel, np.array([0.0, -1.0, 0.0], dtype=np.float32)).astype(np.float64)
        pel_back = _quat_rotate_vec(q_pel, np.array([0.0, 0.0, -1.0], dtype=np.float32)).astype(np.float64)
        pel_fwd = -pel_back
        leg_frames = np.zeros((2, 11, 3), dtype=np.float32)
        leg_bone_cfg = np.array([
            BONE_INDEX["thigh_L"], BONE_INDEX["thigh_twist_L"], BONE_INDEX["shin_L"], BONE_INDEX["foot_L"],
            BONE_INDEX["thigh_R"], BONE_INDEX["thigh_twist_R"], BONE_INDEX["shin_R"], BONE_INDEX["foot_R"],
        ], dtype=np.int32)
        for sd, t_k, s_k, f_k, hi_i, ki_i, ai_i in (
            (0, "thigh_L", "shin_L", "foot_L", 0, 1, 2),
            (1, "thigh_R", "shin_R", "foot_R", 3, 4, 5),
        ):
            t_b, s_b, f_b = BONE_INDEX[t_k], BONE_INDEX[s_k], BONE_INDEX[f_k]
            H0 = rp.bone_heads[t_b].astype(np.float64)
            K0 = rp.bone_heads[s_b].astype(np.float64)
            A0 = rp.bone_heads[f_b].astype(np.float64)
            ax0 = K0 - H0
            L1 = max(1e-5, float(np.linalg.norm(ax0)))
            ax0 /= L1
            L2 = max(1e-5, float(np.linalg.norm(A0 - K0)))
            H = posed_leg_pts[hi_i].astype(np.float64)
            K = posed_leg_pts[ki_i].astype(np.float64)
            A = posed_leg_pts[ai_i].astype(np.float64)
            t1 = K - H
            t1 /= max(1e-5, float(np.linalg.norm(t1)))
            t2 = A - K
            t2 /= max(1e-5, float(np.linalg.norm(t2)))
            hip_flex_fwd = max(0.0, math.atan2(float(np.dot(t1, pel_fwd)), float(np.dot(t1, pel_down))))
            theta_k = math.acos(float(np.clip(np.dot(t1, t2), -0.99, 1.0)))
            hv = np.cross(t1, t2)
            hn = float(np.linalg.norm(hv))
            knee_act = 0.0
            b_out = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            n_bis = np.array([0.0, -1.0, 0.0], dtype=np.float64)
            h_ax = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if hn > 1e-4 and theta_k > 0.25:
                h_ax = hv / hn
                b_out = t1 - t2
                b_out /= max(1e-8, float(np.linalg.norm(b_out)))
                n_bis = t1 + t2
                n_bis /= max(1e-8, float(np.linalg.norm(n_bis)))
                knee_act = 1.0
            seat_act = 0.0
            o_ht = pel_down - float(np.dot(pel_down, t1)) * t1
            o_ht_n = float(np.linalg.norm(o_ht))
            if hip_flex_fwd > 0.14 and o_ht_n > 1e-4:
                o_ht /= o_ht_n
                seat_act = 1.0
            else:
                o_ht = np.array([0.0, -1.0, 0.0], dtype=np.float64)
            leg_frames[sd, 0] = H0
            leg_frames[sd, 1] = ax0
            leg_frames[sd, 2] = H
            leg_frames[sd, 3] = K
            leg_frames[sd, 4] = b_out
            leg_frames[sd, 5] = n_bis
            leg_frames[sd, 6] = h_ax
            leg_frames[sd, 7] = o_ht
            leg_frames[sd, 8] = (L1, L2, theta_k)
            leg_frames[sd, 9] = (hip_flex_fwd, knee_act, seat_act)
            leg_frames[sd, 10] = A
        s_verts = apply_leg_anatomy_numba(
            s_verts,
            m_data.sim_verts,
            m_data.bone_ids,
            m_data.bone_weights,
            leg_frames,
            pel_down.astype(np.float32),
            pel_back.astype(np.float32),
            leg_bone_cfg,
            float(rp.torso_h),
            float(rp.leg_r),
            1,
        )
        max_hip_fl = max(float(leg_frames[0, 9, 0]), float(leg_frames[1, 9, 0]))
        asym_hip_fl = abs(float(leg_frames[0, 9, 0]) - float(leg_frames[1, 9, 0]))
        # Phase 129: Measure lateral hip abduction alongside forward flexion for pose-adaptive hip & flank fairing!
        pel_lat_vec = np.cross(pel_down, pel_back)
        pl_n = float(np.linalg.norm(pel_lat_vec))
        if pl_n > 1e-6:
            pel_lat_vec = pel_lat_vec / pl_n
        max_hip_abd = 0.0
        for sd_a, sx_a in ((0, -1.0), (1, 1.0)):
            t1_a = leg_frames[sd_a, 3].astype(np.float64) - leg_frames[sd_a, 2].astype(np.float64)
            t1_an = float(np.linalg.norm(t1_a))
            if t1_an > 1e-5:
                t1_a /= t1_an
                abd_rad = max(0.0, math.atan2(float(sx_a * np.dot(t1_a, pel_lat_vec)), max(1e-4, float(np.dot(t1_a, pel_down)))))
                if abd_rad > max_hip_abd:
                    max_hip_abd = abd_rad
        max_hip_bend = max(max_hip_fl, max_hip_abd)
        if max_hip_bend > 0.14 and body.hip_smooth_weights is not None and len(body.hip_smooth_weights) == len(s_verts):
            s_verts = taubin_smooth_numba(
                s_verts, body.nbr_offsets, body.nbr_indices,
                body.hip_smooth_weights, 12 if max_hip_bend > 0.55 else 4, 0.34, -0.354,
            )
            # Tangential-only hip/groin/flank triangle equalization on deep flexion OR lateral abduction (`max_hip_bend > 0.42`):
            if max_hip_bend > 0.42:
                u_hg = min(1.0, (max_hip_bend - 0.42) / 0.55)
                w_hg_act = u_hg * u_hg * (3.0 - 2.0 * u_hg)
                act_hg = np.nonzero(body.hip_smooth_weights > 0.04)[0].astype(np.int32)
                if act_hg.size > 0:
                    n_lap_hg = 10 if max_hip_abd > 0.65 else 6
                    w_hg = (body.hip_smooth_weights * ((1.45 if max_hip_abd > 0.65 else 1.25) * w_hg_act)).astype(np.float32)
                    n_hg = compute_normals_numba(s_verts, m_data.sim_tris)
                    s_lap_h = _laplacian_smooth_sparse_numba(
                        s_verts, body.nbr_offsets, body.nbr_indices,
                        act_hg, w_hg, n_lap_hg, 0.46,
                    )
                    dv_h = s_lap_h[act_hg] - s_verts[act_hg]
                    n_ah = n_hg[act_hg]
                    dn_h = np.sum(dv_h * n_ah, axis=1, keepdims=True)
                    # Strip negative (inward-shrinking) normal component while keeping full tangential unfolding!
                    dv_ht = dv_h - np.minimum(0.0, dn_h) * n_ah
                    s_verts = s_verts.copy()
                    s_verts[act_hg] = s_verts[act_hg] + dv_ht
            # Phase 130: Post-leg dihedral-guided crease opener (`max_hip_bend > 0.45`, exact 0.0000u at Rest!)
            # Opens any razor-thin diagonal hip/flank pinch into a soft anatomical U-furrow at both L1 and L2!
            if max_hip_bend > 0.45 and len(dm_data.crease_edges) > 0:
                s_verts = relax_sharp_joint_creases_numba(s_verts, dm_data.crease_edges, 0.7071, 8, 0.34)
            # Phase 109: Asymmetric Posterior Gluteal-Fold & Inter-Leg Perineal Saddle Fairing (`asym_hip_fl > 0.28`):
            # Smoothly blends the raised buttock cheek across the inter-gluteal cleft & perineal bridge into the
            # standing leg with ZERO inward volume loss and exact 0.000000u Rest identity!
            if asym_hip_fl > 0.28:
                u_as = min(1.0, (asym_hip_fl - 0.28) / 0.65)
                w_as = u_as * u_as * (3.0 - 2.0 * u_as)
                lr_a = float(rp.leg_r)
                hy_a = float(rp.bone_heads[BONE_INDEX["thigh_L"], 1])
                sv_r_a = m_data.sim_verts.astype(np.float64)
                m_gl_as = (
                    (body.body_region_id != 5)
                    & (sv_r_a[:, 2] < lr_a * 0.25)
                    & (sv_r_a[:, 1] > hy_a - float(rp.uleg_len) * 0.42)
                    & (sv_r_a[:, 1] < hy_a + lr_a * 0.35)
                    & (np.abs(sv_r_a[:, 0]) < lr_a * 1.65)
                )
                if np.any(m_gl_as):
                    idx_ga = np.nonzero(m_gl_as)[0]
                    ux_ga = np.clip(1.0 - np.abs(sv_r_a[idx_ga, 0]) / max(1e-4, lr_a * 1.65), 0.0, 1.0)
                    uy_ga = np.clip(
                        (sv_r_a[idx_ga, 1] - (hy_a - float(rp.uleg_len) * 0.42))
                        / max(1e-4, float(rp.uleg_len) * 0.42 + lr_a * 0.35),
                        0.0, 1.0,
                    )
                    uz_ga = np.clip((lr_a * 0.25 - sv_r_a[idx_ga, 2]) / max(1e-4, lr_a * 0.65), 0.0, 1.0)
                    w_ga = np.zeros(len(s_verts), dtype=np.float32)
                    w_ga[idx_ga] = (
                        0.72 * w_as * (ux_ga * ux_ga * (3.0 - 2.0 * ux_ga))
                        * np.sin(math.pi * uy_ga)
                        * (uz_ga * uz_ga * (3.0 - 2.0 * uz_ga))
                    ).astype(np.float32)
                    if float(w_ga.max()) > 1e-3:
                        s_verts = taubin_smooth_numba(
                            s_verts, body.nbr_offsets, body.nbr_indices, w_ga, 12, 0.40, -0.39,
                        )

    # Stage 4a-flesh (Phase 107B): Coarse Volumetric Tetrahedral Flesh (det(F)=1) + General Skin-on-Skin Self-Collision
    # Runs BEFORE Stage 4a-bone so volumetric bulges & self-contact pushes are smoothly strain-limited and bone-guarded!
    vf_data = body.volumetric_flesh
    if vf_data is not None and (len(vf_data.tet_tris) > 0 or len(vf_data.sc_vidx) > 0):
        vf_heads, vf_cp0, vf_cp1 = evaluate_live_volumetric_flesh_anchors(
            vf_data, posed_quats, rp, dq_r, dq_d,
        )
        s_verts = apply_volumetric_flesh_and_self_collision_numba(
            s_verts,
            vf_heads,
            posed_quats,
            vf_data.tet_tris,
            vf_data.tet_bone,
            vf_data.tet_core_local,
            vf_data.tet_rest_vol,
            vf_data.tet_rest_area,
            vf_data.tet_stiff,
            vf_data.vert_inv_mass,
            vf_cp0,
            vf_cp1,
            vf_data.cap_rad_a,
            vf_data.cap_rad_b,
            vf_data.sc_vidx,
            vf_data.sc_cidx,
            vf_data.sc_min_scale,
            vf_data.sc_stiff,
            4,
            0.25,
        )

    # Stage 4a-bone (Phase 103A/106): Internal Anatomical Bone-Collider Sliding + XPBD Elastic Skin Shell + Strain Limiter
    bc_data = body.bone_colliders
    if bc_data is not None and len(bc_data.pair_vidx) > 0:
        bc_surf_n = compute_normals_numba(s_verts, m_data.sim_tris)
        bc_live_c, bc_live_ax = evaluate_live_bone_colliders(
            bc_data, None, posed_quats, rp, dq_r=dq_r, dq_d=dq_d,
        )
        s_verts = apply_bone_collider_sliding_and_xpbd_skin_numba(
            s_verts,
            bc_surf_n,
            bc_live_c,
            bc_live_ax,
            bc_data.col_radii,
            bc_data.pair_vidx,
            bc_data.pair_cidx,
            bc_data.pair_min_rho,
            bc_data.pair_stiff,
            bc_data.xpbd_active_idx,
            bc_data.xpbd_inv_mass,
            bc_data.xpbd_edge_u,
            bc_data.xpbd_edge_v,
            bc_data.xpbd_rest_len,
            3,
            0.08,
        )

    # Phase 131: Post-collider Winding-Invariant Lateral-Anterior Hip Slash Eraser (`max_hip_fl > 0.65`, 0.0000u at Rest!)
    # 1. Pure outward concave-only valley lift (`relax_concave_joint_creases_numba`) strictly on the lateral-anterior
    #    hip flank (`|x0| > 1.12*lr`, `z0 in [-0.20..+0.84]*lr`) — keeps medial/front crease triangle area `>= 0.28x`
    #    while lifting the diagonal side-hip slash cleanly out of its shadow trough!
    # 2. Smooth C1-feathered volume-preserving Taubin polish across the same lateral-anterior flank (`0.0` at `|x| <= 1.05*lr`,
    #    `0.76` on the outer side-hip) eliminates any step edge and creates a silky Pixar lateral hip contour!
    if bool(getattr(body, "has_welded_legs", False)) and len(dm_data.crease_edges) > 0:
        if max_hip_fl > 0.65:
            _u_cf = min(1.0, (max_hip_fl - 0.65) / 0.65)
            _w_cf = _u_cf * _u_cf * (3.0 - 2.0 * _u_cf)
            if _w_cf > 1e-3:
                _hy_cf = float(rp.bone_heads[BONE_INDEX["thigh_L"], 1])
                _lr_cf = float(rp.leg_r)
                _th_cf = float(rp.torso_h)
                _ul_cf = float(rp.uleg_len)
                _ce_all = dm_data.crease_edges
                _p0_ce = 0.5 * (m_data.sim_verts[_ce_all[:, 0]] + m_data.sim_verts[_ce_all[:, 1]])
                _ce_hip = _ce_all[
                    (_p0_ce[:, 1] < -_th_cf * 0.24)
                    & (_p0_ce[:, 1] > _hy_cf - _ul_cf * 0.30)
                    & (np.abs(_p0_ce[:, 0]) > _lr_cf * 1.12)
                    & (_p0_ce[:, 2] > -_lr_cf * 0.20)
                    & (_p0_ce[:, 2] < _lr_cf * 0.85)
                ]
                if len(_ce_hip) > 0:
                    _n_cf = compute_normals_numba(s_verts, m_data.sim_tris)
                    s_verts = relax_concave_joint_creases_numba(
                        s_verts, _n_cf, _ce_hip, 0.9397, 14, float(0.36 * _w_cf),
                    )
                _sv_cf = m_data.sim_verts.astype(np.float64)
                _m_lfl = (
                    (body.body_region_id != 5)
                    & (body.body_region_id != 1)
                    & (body.body_region_id != 2)
                    & (body.body_region_id != 3)
                    & (body.body_region_id != 4)
                    & (np.abs(_sv_cf[:, 0]) > _lr_cf * 1.05)
                    & (_sv_cf[:, 1] < -_th_cf * 0.22)
                    & (_sv_cf[:, 1] > _hy_cf - _ul_cf * 0.34)
                    & (_sv_cf[:, 2] > -_lr_cf * 0.28)
                    & (_sv_cf[:, 2] < _lr_cf * 0.88)
                )
                if np.any(_m_lfl):
                    _ix_l = np.nonzero(_m_lfl)[0]
                    _ux_l = np.clip((np.abs(_sv_cf[_ix_l, 0]) - _lr_cf * 1.05) / max(1e-4, _lr_cf * 0.55), 0.0, 1.0)
                    _uy_l = np.clip(
                        (_sv_cf[_ix_l, 1] - (_hy_cf - _ul_cf * 0.34))
                        / max(1e-4, (-_th_cf * 0.22) - (_hy_cf - _ul_cf * 0.34)),
                        0.0, 1.0,
                    )
                    _uz1_l = np.clip((_sv_cf[_ix_l, 2] + _lr_cf * 0.28) / max(1e-4, _lr_cf * 0.42), 0.0, 1.0)
                    _uz2_l = np.clip((_lr_cf * 0.88 - _sv_cf[_ix_l, 2]) / max(1e-4, _lr_cf * 0.36), 0.0, 1.0)
                    _w_lfl = np.zeros(len(s_verts), dtype=np.float32)
                    _w_lfl[_ix_l] = (
                        0.76 * _w_cf
                        * (_ux_l * _ux_l * (3.0 - 2.0 * _ux_l))
                        * np.sin(math.pi * _uy_l)
                        * (_uz1_l * _uz1_l * (3.0 - 2.0 * _uz1_l))
                        * (_uz2_l * _uz2_l * (3.0 - 2.0 * _uz2_l))
                    ).astype(np.float32)
                    if float(_w_lfl.max()) > 1e-3:
                        s_verts = taubin_smooth_numba(
                            s_verts, body.nbr_offsets, body.nbr_indices, _w_lfl, 10, 0.40, -0.39,
                        )

    # Stage 4b (Phase 89): Tangent-Plane Membrane Strain-Equalizing Fascia Skin Slide (0.0000u at Rest!)
    if (
        t_data.fascia_active_idx is not None
        and len(t_data.fascia_active_idx) > 0
        and t_data.fascia_rest_edge_len is not None
        and len(t_data.fascia_rest_edge_len) > 0
        and len(body.nbr_offsets) == len(s_verts) + 1
    ):
        pre_n = compute_normals_numba(s_verts, m_data.sim_tris)
        s_verts = apply_fascia_skin_slide_numba(
            s_verts,
            pre_n,
            body.nbr_offsets,
            body.nbr_indices,
            t_data.fascia_rest_edge_len,
            t_data.fascia_active_idx,
            t_data.fascia_mobility,
            3,
            0.28,
        )

    # Phase 132: Post-Fascia Pixar Soft U-Pocket Proximal Thigh & Abdominal-Lip Cushion (`max_hip_fl > 0.35`, 0.0000u at Rest!)
    if bool(getattr(body, "has_welded_legs", False)) and max_hip_fl > 0.35:
        s_verts = apply_hip_upocket_cushion_numba(
            s_verts,
            m_data.sim_verts,
            body.body_region_id,
            leg_frames,
            pel_down.astype(np.float32),
            pel_back.astype(np.float32),
            float(rp.leg_r),
            float(rp.torso_h),
        )
        if max_hip_fl > 0.65 and len(body.nbr_offsets) == len(s_verts) + 1:
            _u_upk = min(1.0, (max_hip_fl - 0.65) / 0.65)
            _w_upk = _u_upk * _u_upk * (3.0 - 2.0 * _u_upk)
            _hy_u = float(rp.bone_heads[BONE_INDEX["thigh_L"], 1])
            _lr_u = float(rp.leg_r)
            _th_u = float(rp.torso_h)
            _ul_u = float(rp.uleg_len)
            if len(dm_data.crease_edges) > 0:
                _ce_u = dm_data.crease_edges
                _p0_u = 0.5 * (m_data.sim_verts[_ce_u[:, 0]] + m_data.sim_verts[_ce_u[:, 1]])
                _ce_upk = _ce_u[
                    (_p0_u[:, 1] < -_th_u * 0.22)
                    & (_p0_u[:, 1] > _hy_u - _ul_u * 0.38)
                    & (np.abs(_p0_u[:, 0]) > _lr_u * 0.55)
                    & (_p0_u[:, 2] > -_lr_u * 0.18)
                ]
                if len(_ce_upk) > 0:
                    _st_ce_u = 0.16 if asym_hip_fl < 0.30 else 0.22
                    for _ in range(2):
                        _n_upk = compute_normals_numba(s_verts, m_data.sim_tris)
                        s_verts = relax_concave_joint_creases_numba(
                            s_verts, _n_upk, _ce_upk, 0.9612, 5, float(_st_ce_u * _w_upk),
                        )
            _sv_u = m_data.sim_verts.astype(np.float64)
            _m_upk = (
                (body.body_region_id != 5)
                & (body.body_region_id != 1)
                & (body.body_region_id != 2)
                & (body.body_region_id != 3)
                & (body.body_region_id != 4)
                & (np.abs(_sv_u[:, 0]) > _lr_u * 0.65)
                & (_sv_u[:, 1] < -_th_u * 0.20)
                & (_sv_u[:, 1] > _hy_u - _ul_u * 0.44)
                & (_sv_u[:, 2] > -_lr_u * 0.22)
            )
            if np.any(_m_upk):
                _ix_u = np.nonzero(_m_upk)[0]
                _ux_u = np.clip((np.abs(_sv_u[_ix_u, 0]) - _lr_u * 0.65) / max(1e-4, _lr_u * 0.48), 0.0, 1.0)
                _uy_u = np.clip(
                    (_sv_u[_ix_u, 1] - (_hy_u - _ul_u * 0.44))
                    / max(1e-4, (-_th_u * 0.20) - (_hy_u - _ul_u * 0.44)),
                    0.0, 1.0,
                )
                _uz_u = np.clip((_sv_u[_ix_u, 2] + _lr_u * 0.22) / max(1e-4, _lr_u * 0.45), 0.0, 1.0)
                _wt_u = np.zeros(len(s_verts), dtype=np.float32)
                _wt_u[_ix_u] = (
                    0.72 * _w_upk
                    * (_ux_u * _ux_u * (3.0 - 2.0 * _ux_u))
                    * np.sin(math.pi * _uy_u)
                    * (_uz_u * _uz_u * (3.0 - 2.0 * _uz_u))
                ).astype(np.float32)
                if float(_wt_u.max()) > 1e-3:
                    s_verts = taubin_smooth_numba(
                        s_verts, body.nbr_offsets, body.nbr_indices, _wt_u, 8, 0.36, -0.35,
                    )

    # Stage 4c (Phase 89): Critically-Damped Soft-Tissue Dynamics (active ONLY when dt > 0.0!)
    if (
        dt > 1e-6
        and tissue_state is not None
        and t_data.soft_active_idx is not None
        and len(t_data.soft_active_idx) > 0
        and t_data.soft_tissue_mass is not None
    ):
        n_sv = len(s_verts)
        if (
            tissue_state.prev_kin_verts is None
            or tissue_state.prev_kin_verts.shape != s_verts.shape
            or tissue_state.disp is None
            or tissue_state.vel is None
        ):
            tissue_state.prev_kin_verts = s_verts.copy()
            tissue_state.disp = np.zeros((n_sv, 3), dtype=np.float32)
            tissue_state.vel = np.zeros((n_sv, 3), dtype=np.float32)
        else:
            kin_snap = s_verts.copy()
            dyn_n = compute_normals_numba(s_verts, m_data.sim_tris)
            s_verts = step_soft_tissue_dynamics_numba(
                s_verts,
                dyn_n,
                tissue_state.prev_kin_verts,
                tissue_state.disp,
                tissue_state.vel,
                t_data.soft_active_idx,
                t_data.soft_tissue_mass,
                float(dt),
                float(ar * 0.14),
                4.2,
                0.72,
                0.34,
            )
            tissue_state.prev_kin_verts = kin_snap

    # Phase 100: Exact C2 Catmull-Clark Limit Surface projection at L1 (exact 0.000u identity at Rest!)
    if body.osd_indptr is not None and body.osd_cage is None:
        s_verts = apply_csr_stencil_numba(
            body.osd_indptr, body.osd_indices, body.osd_data, s_verts,
        )

    return s_verts, posed_arm_pts[:8], dq_r, dq_d, posed_quats, joint_flex_sin, thenar_opp



def compute_body_skin_normals(s_verts: np.ndarray, body: BareBodyData) -> np.ndarray:
    """
    Computes smooth vertex normals for `BareBodyData` while decoupling exterior lip wet-line
    normals (`mouth_seam_vert_idx`) from the large recessed oral-cavity ceiling/floor quads.
    Prevents huge interior cavity faces from pulling closed upper/lower lip rim normals to
    `(0, +-1, 0)`, eliminating the artificial dark black band between closed lips while keeping
    the mesh 100% watertight and manifold for deformation.
    """
    s_norms = compute_normals_numba(s_verts, body.mesh.sim_tris)
    seam_idx = body.mouth_seam_vert_idx
    ext_tris = body.mouth_seam_ext_tris
    if seam_idx is not None and ext_tris is not None and len(seam_idx) > 0 and len(ext_tris) > 0:
        v0 = s_verts[ext_tris[:, 0]].astype(np.float64)
        v1 = s_verts[ext_tris[:, 1]].astype(np.float64)
        v2 = s_verts[ext_tris[:, 2]].astype(np.float64)
        fn = np.cross(v1 - v0, v2 - v0)
        acc = np.zeros((len(s_verts), 3), dtype=np.float64)
        np.add.at(acc, ext_tris[:, 0], fn)
        np.add.at(acc, ext_tris[:, 1], fn)
        np.add.at(acc, ext_tris[:, 2], fn)
        sn_sub = acc[seam_idx]
        nlen = np.linalg.norm(sn_sub, axis=1, keepdims=True)
        valid = (nlen[:, 0] > 1e-10)
        if np.any(valid):
            s_norms = s_norms.copy()
            s_norms[seam_idx[valid]] = (sn_sub[valid] / nlen[valid]).astype(np.float32)
    if (
        body.rest_edge_avg is not None
        and body.normal_protect_mask is not None
        and len(body.nbr_offsets) == len(s_verts) + 1
    ):
        s_norms = regularize_stressed_normals_numba(
            s_verts,
            s_norms,
            body.rest_edge_avg,
            body.nbr_offsets,
            body.nbr_indices,
            body.body_region_id,
            body.normal_protect_mask,
            2,
        )
    return s_norms


__all__ = [
    "BareBodyData",
    "build_bare_anatomical_body",
    "compute_body_skin_normals",
    "deform_bare_body_3d",
    "deform_bare_body_numba",
    "eval_body_sdf_and_normal_numba",
    "project_bare_arms_outside_ribcage_numba",
]
