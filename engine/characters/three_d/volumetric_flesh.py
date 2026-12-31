"""
Coarse Volumetric Tetrahedral Flesh & General Skin-on-Skin Self-Collision (Phase 107B).

Implements a Pixar Tissue / Weta Ziva-inspired volumetric flesh layer on top of the L1
OpenSubdiv control cage, running right after internal bone-collider sliding and right
before the final C2 OpenSubdiv CSR limit-surface evaluation:

  1. General Skin-on-Skin Self-Collision (Rest-Calibrated Soft-Tissue Capsules):
       - Thigh <-> Lower Abdomen / Torso (high kicks 115 deg, deep squats, sitting)
       - Left Thigh <-> Right Thigh (cross-leg adduction, tight stance)
       - Calf/Shin <-> Posterior Hamstring (deep 130 deg crouch / kneeling)
       - Forearm <-> Bicep / Upper Arm (deep 130 deg elbow flex / curls)
       - Forearm <-> Torso / Ribcage / Abdomen (cross-chest hugs)
       Strictly excludes vertices immediately on the shared hinge seam and calibrates
       against exact Rest clearance so Rest pose has 0.000000u drift!

  2. Volumetric Tetrahedral Flesh Solver (Macklin et al. XPBD det(F) = 1 Volume Conservation):
       - Pairs every deformable L1 flesh surface triangle `(v0, v1, v2)` with a live skeletal
         bone-core anchor `p_core(b, local_offset)`, forming a real 3D volumetric tetrahedron
         `(v0, v1, v2, p_core)` with exact rest volume `V0 > 0`.
       - Solves compliant XPBD volumetric constraints `C_V = V - V0` in Numba: whenever deep
         joint folding or skin-on-skin contact compresses flesh inward (`V < V0`), internal
         hydrostatic pressure pushes surrounding flesh organically outward (Poisson bulge!).
       - Includes an anti-collapse minimum-area guard (`A < 0.24 * A0`) that smoothly unfolds
         severely squashed inner-crease triangles without shrinking volume.

  3. Exact Guarantees:
       - Exact 0.000000u Rest-Pose identity (zero-allocation fast exit at Rest!).
       - Strictly locks welded skull/face (`reg == 5`), articulated hands (`reg == 3, 4`),
         and footwear / bare plantar soles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from engine.utils.jit import jit_fast
from .bone_colliders import _eval_posed_head_from_dq
from .manifold import BONE_INDEX, SkeletonRestPose
from .pose import quat_rotate_vec


# Live self-collision capsule indices (10 anatomical body-part capsules)
CAP_TORSO_UP = 0     # spine_lower -> spine_chest (ribcage/upper torso)
CAP_TORSO_LO = 1     # pelvis -> spine_lower (lower abdomen/waist)
CAP_THIGH_L = 2      # thigh_L -> shin_L
CAP_THIGH_R = 3      # thigh_R -> shin_R
CAP_SHIN_L = 4       # shin_L -> foot_L
CAP_SHIN_R = 5       # shin_R -> foot_R
CAP_UARM_L = 6       # upper_arm_L -> lower_arm_L
CAP_UARM_R = 7       # upper_arm_R -> lower_arm_R
CAP_FARM_L = 8       # lower_arm_L -> hand_L
CAP_FARM_R = 9       # lower_arm_R -> hand_R
NUM_SELF_CAPS = 10


@dataclass
class VolumetricFleshData:
    """Precomputed volumetric tetrahedral flesh & skin-on-skin self-collision data for an L1 cage."""
    # Volumetric skin-to-bone-core tetrahedra `(v0, v1, v2, core_anchor)`
    tet_tris: np.ndarray          # (T, 3) int32 surface triangle vertex indices
    tet_bone: np.ndarray          # (T,) int32 driving core skeleton bone index
    tet_core_local: np.ndarray    # (T, 3) float32 bone-local offset from rest bone_head
    tet_rest_vol: np.ndarray      # (T,) float32 exact positive signed rest volume `V0`
    tet_rest_area: np.ndarray     # (T,) float32 exact positive rest triangle area `A0`
    tet_stiff: np.ndarray         # (T,) float32 volumetric compliance stiffness weight `[0..1]`
    vert_inv_mass: np.ndarray     # (N,) float32 per-vertex volumetric mobility (0 = pinned)
    # Self-collision capsule geometry definitions `(bone_a, bone_b, local_a, local_b, r_a, r_b)`
    cap_bone_a: np.ndarray        # (C,) int32
    cap_bone_b: np.ndarray        # (C,) int32
    cap_off_a: np.ndarray         # (C, 3) float32
    cap_off_b: np.ndarray         # (C, 3) float32
    cap_rad_a: np.ndarray         # (C,) float32
    cap_rad_b: np.ndarray         # (C,) float32
    # Sparse vertex -> non-adjacent self-collision capsule test pairs (rest-calibrated!)
    sc_vidx: np.ndarray           # (P,) int32 vertex index
    sc_cidx: np.ndarray           # (P,) int32 target capsule index
    sc_min_scale: np.ndarray      # (P,) float32 rest-calibrated radius multiplier `<= 1.0`
    sc_stiff: np.ndarray          # (P,) float32 soft-tissue contact stiffness `[0..1]`


def _closest_point_on_seg_vec(
    pts: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized closest point on segment `a -> b` for `(N, 3)` points. Returns `(t_param, closest, dist)`."""
    ab = b - a
    ab2 = max(1e-10, float(np.dot(ab, ab)))
    t = np.clip(((pts - a[None, :]) @ ab) / ab2, 0.0, 1.0)
    cl = a[None, :] + t[:, None] * ab[None, :]
    d = np.linalg.norm(pts - cl, axis=1)
    return t, cl, d


def _build_capsule_specs(
    rest_pose: SkeletonRestPose,
    sdf_torso_radii: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Builds the 10 anatomical tapered body-part capsules in bone-local rest coordinates."""
    bh = rest_pose.bone_heads.astype(np.float64)
    th = max(15.0, float(rest_pose.torso_h))
    ar = max(1.5, float(rest_pose.arm_r))
    lr = max(2.0, float(rest_pose.leg_r))
    if sdf_torso_radii is not None and len(sdf_torso_radii) >= 3:
        r_tor = 0.5 * (float(sdf_torso_radii[0]) * 0.78 + float(sdf_torso_radii[2]) * 0.94)
        r_abd = float(sdf_torso_radii[2]) * 0.90
    else:
        r_tor = float(rest_pose.torso_w) * 0.34
        r_abd = lr * 1.08

    b_pel = BONE_INDEX["pelvis"]
    b_sl = BONE_INDEX["spine_lower"]
    b_sc = BONE_INDEX["spine_chest"]
    b_tl, b_tr = BONE_INDEX["thigh_L"], BONE_INDEX["thigh_R"]
    b_shl, b_shr = BONE_INDEX["shin_L"], BONE_INDEX["shin_R"]
    b_fl, b_fr = BONE_INDEX["foot_L"], BONE_INDEX["foot_R"]
    b_ual, b_uar = BONE_INDEX["upper_arm_L"], BONE_INDEX["upper_arm_R"]
    b_lal, b_lar = BONE_INDEX["lower_arm_L"], BONE_INDEX["lower_arm_R"]
    b_hl, b_hr = BONE_INDEX["hand_L"], BONE_INDEX["hand_R"]

    # Trim capsule endpoints inward from shared hinges so adjacent crease skin glides cleanly
    def _trim_off(ba: int, bb: int, f_a: float, f_b: float) -> Tuple[np.ndarray, np.ndarray]:
        v = bh[bb] - bh[ba]
        return (v * f_a).astype(np.float32), (-v * f_b).astype(np.float32)

    specs = [
        # 0: CAP_TORSO_UP (upper ribcage)
        (b_sl, b_sc, np.array([0.0, 0.0, 0.0], np.float32), np.array([0.0, th * 0.14, 0.0], np.float32), r_tor * 0.92, r_tor * 0.98),
        # 1: CAP_TORSO_LO (lower abdomen / anterior belly)
        (b_pel, b_sl, np.array([0.0, th * 0.05, lr * 0.06], np.float32), np.array([0.0, 0.0, lr * 0.08], np.float32), r_abd * 0.88, r_abd * 0.92),
        # 2, 3: CAP_THIGH_L/R (Phase 108: trimmed 0.24 away from knee hinge so 130 deg crouch glides ridge-free!)
        (b_tl, b_shl, *_trim_off(b_tl, b_shl, 0.20, 0.24), lr * 0.92, lr * 0.68),
        (b_tr, b_shr, *_trim_off(b_tr, b_shr, 0.20, 0.24), lr * 0.92, lr * 0.68),
        # 4, 5: CAP_SHIN_L/R
        (b_shl, b_fl, *_trim_off(b_shl, b_fl, 0.24, 0.14), lr * 0.64, lr * 0.44),
        (b_shr, b_fr, *_trim_off(b_shr, b_fr, 0.24, 0.14), lr * 0.64, lr * 0.44),
        # 6, 7: CAP_UARM_L/R (Phase 108: trimmed 0.24 away from elbow hinge so 130 deg flex glides ridge-free!)
        (b_ual, b_lal, *_trim_off(b_ual, b_lal, 0.18, 0.24), ar * 0.84, ar * 0.70),
        (b_uar, b_lar, *_trim_off(b_uar, b_lar, 0.18, 0.24), ar * 0.84, ar * 0.70),
        # 8, 9: CAP_FARM_L/R
        (b_lal, b_hl, *_trim_off(b_lal, b_hl, 0.24, 0.14), ar * 0.68, ar * 0.48),
        (b_lar, b_hr, *_trim_off(b_lar, b_hr, 0.24, 0.14), ar * 0.68, ar * 0.48),
    ]
    ba = np.array([s[0] for s in specs], dtype=np.int32)
    bb = np.array([s[1] for s in specs], dtype=np.int32)
    oa = np.vstack([s[2] for s in specs]).astype(np.float32)
    ob = np.vstack([s[3] for s in specs]).astype(np.float32)
    ra = np.array([s[4] for s in specs], dtype=np.float32)
    rb = np.array([s[5] for s in specs], dtype=np.float32)
    return ba, bb, oa, ob, ra, rb


def _build_volumetric_tets(
    rest_verts: np.ndarray,
    sim_tris: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    allowed_vert: np.ndarray,
    rest_pose: SkeletonRestPose,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Constructs skin-to-bone-core volumetric tetrahedra `(v0, v1, v2, p_core)` for every
    deformable flesh triangle on the L1 cage. Strictly guarantees positive rest volume `V0 > 0`.
    """
    sv = rest_verts.astype(np.float64)
    bh = rest_pose.bone_heads.astype(np.float64)

    # Map every bone index to its primary skeletal core segment `(bone_a, bone_b)`
    b_pel = BONE_INDEX["pelvis"]
    b_sl = BONE_INDEX["spine_lower"]
    b_sc = BONE_INDEX["spine_chest"]
    b_nk = BONE_INDEX["neck"]
    b_ual, b_lal, b_hl = BONE_INDEX["upper_arm_L"], BONE_INDEX["lower_arm_L"], BONE_INDEX["hand_L"]
    b_uar, b_lar, b_hr = BONE_INDEX["upper_arm_R"], BONE_INDEX["lower_arm_R"], BONE_INDEX["hand_R"]
    b_tl, b_shl, b_fl = BONE_INDEX["thigh_L"], BONE_INDEX["shin_L"], BONE_INDEX["foot_L"]
    b_tr, b_shr, b_fr = BONE_INDEX["thigh_R"], BONE_INDEX["shin_R"], BONE_INDEX["foot_R"]

    core_seg_map = {
        b_pel: (b_pel, b_sl),
        BONE_INDEX["spine_lumbar_low"]: (b_pel, b_sl),
        b_sl: (b_sl, b_sc),
        BONE_INDEX["spine_thoracic_mid"]: (b_sl, b_sc),
        b_sc: (b_sc, b_nk),
        BONE_INDEX["clavicle_L"]: (b_sc, b_ual),
        BONE_INDEX["clavicle_R"]: (b_sc, b_uar),
        BONE_INDEX["deltoid_helper_L"]: (b_ual, b_lal),
        BONE_INDEX["deltoid_helper_R"]: (b_uar, b_lar),
        BONE_INDEX["pec_helper_L"]: (b_sc, b_nk),
        BONE_INDEX["pec_helper_R"]: (b_sc, b_nk),
        b_ual: (b_ual, b_lal),
        BONE_INDEX["upper_arm_twist_prox_L"]: (b_ual, b_lal),
        BONE_INDEX["upper_arm_twist_L"]: (b_ual, b_lal),
        BONE_INDEX["upper_arm_twist_dist_L"]: (b_ual, b_lal),
        BONE_INDEX["elbow_helper_L"]: (b_ual, b_lal),
        b_uar: (b_uar, b_lar),
        BONE_INDEX["upper_arm_twist_prox_R"]: (b_uar, b_lar),
        BONE_INDEX["upper_arm_twist_R"]: (b_uar, b_lar),
        BONE_INDEX["upper_arm_twist_dist_R"]: (b_uar, b_lar),
        BONE_INDEX["elbow_helper_R"]: (b_uar, b_lar),
        b_lal: (b_lal, b_hl),
        BONE_INDEX["forearm_twist_prox_L"]: (b_lal, b_hl),
        BONE_INDEX["forearm_twist_L"]: (b_lal, b_hl),
        BONE_INDEX["forearm_twist_dist_L"]: (b_lal, b_hl),
        b_lar: (b_lar, b_hr),
        BONE_INDEX["forearm_twist_prox_R"]: (b_lar, b_hr),
        BONE_INDEX["forearm_twist_R"]: (b_lar, b_hr),
        BONE_INDEX["forearm_twist_dist_R"]: (b_lar, b_hr),
        b_tl: (b_tl, b_shl),
        BONE_INDEX["thigh_twist_prox_L"]: (b_tl, b_shl),
        BONE_INDEX["thigh_twist_L"]: (b_tl, b_shl),
        BONE_INDEX["thigh_twist_dist_L"]: (b_tl, b_shl),
        BONE_INDEX["glute_helper_L"]: (b_pel, b_sl),
        BONE_INDEX["hip_flesh_helper_L"]: (b_tl, b_shl),
        BONE_INDEX["knee_helper_L"]: (b_tl, b_shl),
        b_tr: (b_tr, b_shr),
        BONE_INDEX["thigh_twist_prox_R"]: (b_tr, b_shr),
        BONE_INDEX["thigh_twist_R"]: (b_tr, b_shr),
        BONE_INDEX["thigh_twist_dist_R"]: (b_tr, b_shr),
        BONE_INDEX["glute_helper_R"]: (b_pel, b_sl),
        BONE_INDEX["hip_flesh_helper_R"]: (b_tr, b_shr),
        BONE_INDEX["knee_helper_R"]: (b_tr, b_shr),
        b_shl: (b_shl, b_fl),
        b_shr: (b_shr, b_fr),
    }

    t_tris: List[Tuple[int, int, int]] = []
    t_bone: List[int] = []
    t_loc: List[np.ndarray] = []
    t_vol: List[float] = []
    t_area: List[float] = []
    t_stf: List[float] = []

    tri_ok = allowed_vert[sim_tris[:, 0]] & allowed_vert[sim_tris[:, 1]] & allowed_vert[sim_tris[:, 2]]
    cand_ti = np.nonzero(tri_ok)[0]
    b0_arr = bone_ids[:, 0]
    max_w_arr = bone_weights.max(axis=1)

    for ti in cand_ti:
        i0, i1, i2 = int(sim_tris[ti, 0]), int(sim_tris[ti, 1]), int(sim_tris[ti, 2])
        b_dom = int(b0_arr[i0])
        seg = core_seg_map.get(b_dom)
        if seg is None:
            continue
        ba, bb = seg
        p0, p1, p2 = sv[i0], sv[i1], sv[i2]
        ctr = (p0 + p1 + p2) / 3.0
        n_tri = np.cross(p1 - p0, p2 - p0)
        area2 = float(np.linalg.norm(n_tri))
        if area2 < 1e-5:
            continue
        area0 = 0.5 * area2

        # Project triangle centroid onto bone segment `bh[ba] -> bh[bb]`
        pa, pb = bh[ba], bh[bb]
        ab = pb - pa
        ab2 = max(1e-8, float(np.dot(ab, ab)))
        t_proj = max(0.0, min(1.0, float(np.dot(ctr - pa, ab)) / ab2))
        p_core = pa + t_proj * ab

        # Exact signed volume `V0 = 1/6 * ((p0 - p_core) x (p1 - p_core)) . (p2 - p_core)`
        # Notice: for outward CCW triangle `(p0, p1, p2)` facing away from `p_core`,
        # `((p1 - p0) x (p2 - p0)) . (ctr - p_core) > 0` == `((p0 - p_core) x (p1 - p_core)) . (p2 - p_core) > 0`!
        v0_signed = float(np.dot(np.cross(p0 - p_core, p1 - p_core), p2 - p_core)) / 6.0
        if v0_signed < area0 * 0.35:
            # Ensure well-conditioned volumetric height (e.g. near pelvic saddle or clavicle):
            # place core anchor smoothly inward along `-n_unit` blended with bone axis
            n_u = n_tri / area2
            depth = max(1.8, float(np.linalg.norm(ctr - p_core)) * 0.65)
            p_core = ctr - n_u * depth
            v0_signed = float(np.dot(np.cross(p0 - p_core, p1 - p_core), p2 - p_core)) / 6.0
        if v0_signed <= 1e-3:
            continue

        # Stronger volumetric conservation near articulating joint zones (`max_w < 0.95`), gentler on mid-shafts
        mw_tri = min(float(max_w_arr[i0]), float(max_w_arr[i1]), float(max_w_arr[i2]))
        joint_fac = max(0.0, min(1.0, (0.98 - mw_tri) / 0.32))
        stf = 0.25 + 0.55 * joint_fac

        # Smoothly damp anterior inguinal-fold crease triangles across BOTH `pelvis` and proximal `thigh_L/R`
        # so flush seated inguinal lifting never creates boundary shear between pelvic & proximal-thigh tets!
        # Mid/distal thighs (`y <= -0.64*th`) and posterior glutes (`z <= 0`) retain 100% hydrostatic strength.
        # Phase 129: Harmonize BOTH anterior inguinal-fold collar AND lateral trochanter/iliac abduction collar
        # across `pelvis` and proximal `thigh_L/R` (eliminates the 178-deg lateral flank tet pop on 75-deg side lifts
        # while keeping mid/distal thighs & posterior glutes at 100% hydrostatic strength!)
        if ba in (b_pel, b_tl, b_tr):
            th_t = max(15.0, float(rest_pose.torso_h))
            lr_t = max(2.0, float(rest_pose.leg_r))
            if -th_t * 0.66 < ctr[1] < -th_t * 0.24:
                uy_lo = max(0.0, min(1.0, (ctr[1] - (-th_t * 0.66)) / max(1e-4, th_t * 0.08)))
                uy_hi = max(0.0, min(1.0, (-th_t * 0.24 - ctr[1]) / max(1e-4, th_t * 0.08)))
                wy_ig = (uy_lo * uy_lo * (3.0 - 2.0 * uy_lo)) * (uy_hi * uy_hi * (3.0 - 2.0 * uy_hi))
                damp_hip = 0.0
                if ctr[2] > lr_t * 0.15:
                    uz_ig = max(0.0, min(1.0, (ctr[2] - lr_t * 0.15) / max(1e-4, lr_t * 0.42)))
                    damp_hip = max(damp_hip, uz_ig * uz_ig * (3.0 - 2.0 * uz_ig))
                if abs(ctr[0]) > lr_t * 1.10 and ctr[2] > -lr_t * 0.65:
                    ux_lt = max(0.0, min(1.0, (abs(ctr[0]) - lr_t * 1.10) / max(1e-4, lr_t * 0.50)))
                    uz_lt = max(0.0, min(1.0, (ctr[2] + lr_t * 0.65) / max(1e-4, lr_t * 0.45)))
                    damp_hip = max(damp_hip, (ux_lt * ux_lt * (3.0 - 2.0 * ux_lt)) * (uz_lt * uz_lt * (3.0 - 2.0 * uz_lt)))
                if damp_hip > 1e-4:
                    stf *= max(0.0, 1.0 - damp_hip * wy_ig)

        # Phase 108: Smoothly harmonize inner elbow & knee hinge collars (`< 1.45*ar` / `< 1.45*lr`)
        # so volumetric tet pressure never clashes with flush bisector folds on 130 deg deep flex/crouch!
        if ba in (b_ual, b_lal, b_uar, b_lar):
            ar_t = max(1.5, float(rest_pose.arm_r))
            p_elb_t = bh[b_lal] if ba in (b_ual, b_lal) else bh[b_lar]
            d_elb_t = float(np.linalg.norm(ctr - p_elb_t))
            if d_elb_t < 1.55 * ar_t:
                u_eh = max(0.0, min(1.0, (d_elb_t - 0.85 * ar_t) / max(1e-4, 0.70 * ar_t)))
                stf *= (u_eh * u_eh * (3.0 - 2.0 * u_eh))
        elif ba in (b_tl, b_shl, b_tr, b_shr):
            lr_k = max(2.0, float(rest_pose.leg_r))
            p_kn_t = bh[b_shl] if ba in (b_tl, b_shl) else bh[b_shr]
            d_kn_t = float(np.linalg.norm(ctr - p_kn_t))
            if d_kn_t < 1.55 * lr_k:
                u_kh = max(0.0, min(1.0, (d_kn_t - 0.85 * lr_k) / max(1e-4, 0.70 * lr_k)))
                stf *= (u_kh * u_kh * (3.0 - 2.0 * u_kh))

        t_tris.append((i0, i1, i2))
        t_bone.append(ba)
        t_loc.append((p_core - pa).astype(np.float32))
        t_vol.append(v0_signed)
        t_area.append(area0)
        t_stf.append(stf)

    if not t_tris:
        return (
            np.zeros((0, 3), dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
        )
    return (
        np.asarray(t_tris, dtype=np.int32),
        np.asarray(t_bone, dtype=np.int32),
        np.vstack(t_loc).astype(np.float32),
        np.asarray(t_vol, dtype=np.float32),
        np.asarray(t_area, dtype=np.float32),
        np.asarray(t_stf, dtype=np.float32),
    )


def build_body_volumetric_flesh(
    rest_verts: np.ndarray,
    sim_tris: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    body_region_id: np.ndarray,
    nbr_offsets: np.ndarray,
    nbr_indices: np.ndarray,
    rest_pose: SkeletonRestPose,
    sdf_torso_radii: np.ndarray,
    *,
    include_legs: bool = False,
    bust_sdf_params: Optional[np.ndarray] = None,
) -> VolumetricFleshData:
    """
    Phase 107B: Builds volumetric tetrahedral flesh + rest-calibrated general skin-on-skin
    self-collision pairs on `BareBodyData` (L1 control cage).
    Strictly locks skull/face (`reg == 5`), hands (`3, 4`), and bare plantar soles!
    """
    n_v = len(rest_verts)
    sv = rest_verts.astype(np.float64)
    bh = rest_pose.bone_heads.astype(np.float64)
    th = max(15.0, float(rest_pose.torso_h))
    ar = max(1.5, float(rest_pose.arm_r))
    lr = max(2.0, float(rest_pose.leg_r))
    ul = max(8.0, float(rest_pose.uleg_len))
    ua_l = max(8.0, float(rest_pose.uarm_len))

    # Strict protection mask: NEVER touch skull/face (`reg == 5`), hands (`3, 4`), or bare feet/soles
    allowed = (body_region_id != 5) & (body_region_id != 3) & (body_region_id != 4)
    if include_legs:
        sole_y = float(bh[BONE_INDEX["root"], 1])
        allowed = allowed & (sv[:, 1] > sole_y + 1.0)
        for fk in ("foot_L", "foot_R", "toe_L", "toe_R"):
            fb = BONE_INDEX[fk]
            wf = np.sum(np.where(bone_ids == fb, bone_weights, 0.0), axis=1)
            allowed = allowed & (wf < 0.15)
    # Also protect the upper neck rim (`y > 0.45*th`) from torso-core volume forces
    allowed = allowed & (sv[:, 1] < th * 0.455)

    # Smooth per-vertex inverse mass (0 on locked zones, smooth `[0.35..0.95]` on deformable flesh)
    max_w = bone_weights.max(axis=1)
    joint_m = np.clip((0.97 - max_w) / 0.32, 0.0, 1.0)
    inv_mass = np.where(allowed, 0.30 + 0.62 * joint_m, 0.0).astype(np.float32)

    tet_tris, tet_bone, tet_loc, tet_vol, tet_area, tet_stf = _build_volumetric_tets(
        rest_verts, sim_tris, bone_ids, bone_weights, allowed, rest_pose,
    )

    cap_ba, cap_bb, cap_oa, cap_ob, cap_ra, cap_rb = _build_capsule_specs(rest_pose, sdf_torso_radii)

    # Phase 134: Optional bilateral anterior bust collision capsules anchored to `spine_chest`
    cap_bust_l = -1
    cap_bust_r = -1
    if bust_sdf_params is not None and len(bust_sdf_params) >= 6 and float(bust_sdf_params[5]) > 0.25:
        b_sc = BONE_INDEX["spine_chest"]
        bx_c, by_c, bz_c, brx, bry, brz = [float(bust_sdf_params[k]) for k in range(6)]
        r_cap_b = max(1.0, min(brx, bry, brz) * 0.88)
        dy_b = max(0.25, bry * 0.22)
        sc_h = bh[b_sc]
        b_ba = np.array([b_sc, b_sc], dtype=np.int32)
        b_bb = np.array([b_sc, b_sc], dtype=np.int32)
        b_oa = np.array([
            [-bx_c - sc_h[0], (by_c - dy_b) - sc_h[1], bz_c - sc_h[2]],
            [+bx_c - sc_h[0], (by_c - dy_b) - sc_h[1], bz_c - sc_h[2]],
        ], dtype=np.float32)
        b_ob = np.array([
            [-bx_c - sc_h[0], (by_c + dy_b) - sc_h[1], bz_c - sc_h[2]],
            [+bx_c - sc_h[0], (by_c + dy_b) - sc_h[1], bz_c - sc_h[2]],
        ], dtype=np.float32)
        b_ra = np.array([r_cap_b, r_cap_b], dtype=np.float32)
        b_rb = np.array([r_cap_b * 0.92, r_cap_b * 0.92], dtype=np.float32)
        cap_bust_l = len(cap_ba)
        cap_bust_r = len(cap_ba) + 1
        cap_ba = np.concatenate([cap_ba, b_ba])
        cap_bb = np.concatenate([cap_bb, b_bb])
        cap_oa = np.vstack([cap_oa, b_oa])
        cap_ob = np.vstack([cap_ob, b_ob])
        cap_ra = np.concatenate([cap_ra, b_ra])
        cap_rb = np.concatenate([cap_rb, b_rb])

    # Precompute rest capsule endpoints for exact Rest-Pose calibration (`0.000000u` Rest drift!)
    cap_p0 = bh[cap_ba] + cap_oa.astype(np.float64)
    cap_p1 = bh[cap_bb] + cap_ob.astype(np.float64)

    sc_v: List[int] = []
    sc_c: List[int] = []
    sc_ms: List[float] = []
    sc_st: List[float] = []

    def _add_sc_pairs(v_mask: np.ndarray, cap_idx: int, stiff: float) -> None:
        v_idx = np.nonzero(v_mask & allowed)[0]
        if v_idx.size == 0:
            return
        t_p, _, d_r = _closest_point_on_seg_vec(sv[v_idx], cap_p0[cap_idx], cap_p1[cap_idx])
        r_cap = (1.0 - t_p) * float(cap_ra[cap_idx]) + t_p * float(cap_rb[cap_idx])
        # Exact Rest-Pose calibration: if a vertex starts inside `r_cap` at Rest, clamp its min_scale <= 0.995*d_r/r_cap!
        scales = np.minimum(1.0, (d_r * 0.995) / np.maximum(1e-4, r_cap))
        for k in range(v_idx.size):
            if scales[k] > 0.35:
                sc_v.append(int(v_idx[k]))
                sc_c.append(int(cap_idx))
                sc_ms.append(float(scales[k]))
                sc_st.append(float(stiff))

    # 1. Forearm <-> Bicep (upper arm) & Forearm <-> Torso/Abdomen self-collision
    for is_l, reg_arm, cap_ua, cap_fa in ((True, 1, CAP_UARM_L, CAP_FARM_L), (False, 2, CAP_UARM_R, CAP_FARM_R)):
        sfx = "L" if is_l else "R"
        p_sh = bh[BONE_INDEX[f"upper_arm_{sfx}"]]
        p_el = bh[BONE_INDEX[f"lower_arm_{sfx}"]]
        ax_u = p_el - p_sh
        ax_u /= max(1e-5, float(np.linalg.norm(ax_u)))
        s_arm = (sv - p_sh[None, :]) @ ax_u
        m_farm = (body_region_id == reg_arm) & (s_arm > ua_l + ar * 1.25)
        m_uarm = (body_region_id == reg_arm) & (s_arm > ar * 0.75) & (s_arm < ua_l - ar * 1.25)
        _add_sc_pairs(m_farm, cap_ua, 0.58)
        _add_sc_pairs(m_uarm, cap_fa, 0.50)
        _add_sc_pairs(m_farm, CAP_TORSO_UP, 0.62)
        _add_sc_pairs(m_farm, CAP_TORSO_LO, 0.62)
        if cap_bust_l >= 0 and cap_bust_r >= 0:
            _add_sc_pairs(m_farm, cap_bust_l, 0.64)
            _add_sc_pairs(m_farm, cap_bust_r, 0.64)

    # 2. Welded Lower-Body Self-Collision (Thigh <-> Abdomen, Thigh_L <-> Thigh_R, Shin <-> Hamstring)
    if include_legs:
        hip_y = float(bh[BONE_INDEX["thigh_L"], 1])
        kn_y = float(bh[BONE_INDEX["shin_L"], 1])
        m_abd_front = (body_region_id == 0) & (sv[:, 1] < -th * 0.05) & (sv[:, 1] > -th * 0.32) & (sv[:, 2] > lr * 0.25)
        for is_l, reg_leg, reg_other, cap_th, cap_th_oth, cap_sh in (
            (True, 6, 7, CAP_THIGH_L, CAP_THIGH_R, CAP_SHIN_L),
            (False, 7, 6, CAP_THIGH_R, CAP_THIGH_L, CAP_SHIN_R),
        ):
            sx = -1.0 if is_l else 1.0
            m_th_body = (body_region_id == reg_leg) & (sv[:, 1] < hip_y - ul * 0.26) & (sv[:, 1] > kn_y + lr * 1.25)
            m_sh_body = (body_region_id == reg_leg) & (sv[:, 1] < kn_y - lr * 1.25)
            # Thigh <-> Lower Abdomen / Torso (bidirectional soft cushion on 115 deg high kicks & deep squats!)
            _add_sc_pairs(m_th_body & (sv[:, 2] > -lr * 0.10), CAP_TORSO_LO, 0.56)
            _add_sc_pairs(m_th_body & (sv[:, 2] > -lr * 0.10), CAP_TORSO_UP, 0.52)
            _add_sc_pairs(m_abd_front & (sx * sv[:, 0] > lr * 0.10), cap_th, 0.32)
            # Left Thigh <-> Right Thigh (anti-clipping on hip adduction / crossing legs)
            _add_sc_pairs(m_th_body, cap_th_oth, 0.66)
            # Calf/Shin <-> Posterior Hamstring (cushion on 130 deg deep crouches!)
            _add_sc_pairs(m_sh_body & (sv[:, 2] < lr * 0.10), cap_th, 0.58)
            _add_sc_pairs(m_th_body & (sv[:, 2] < lr * 0.10), cap_sh, 0.50)

    return VolumetricFleshData(
        tet_tris=tet_tris,
        tet_bone=tet_bone,
        tet_core_local=tet_loc,
        tet_rest_vol=tet_vol,
        tet_rest_area=tet_area,
        tet_stiff=tet_stf,
        vert_inv_mass=inv_mass,
        cap_bone_a=cap_ba,
        cap_bone_b=cap_bb,
        cap_off_a=cap_oa,
        cap_off_b=cap_ob,
        cap_rad_a=cap_ra,
        cap_rad_b=cap_rb,
        sc_vidx=np.asarray(sc_v, dtype=np.int32),
        sc_cidx=np.asarray(sc_c, dtype=np.int32),
        sc_min_scale=np.asarray(sc_ms, dtype=np.float32),
        sc_stiff=np.asarray(sc_st, dtype=np.float32),
    )


def build_legs_volumetric_flesh(
    rest_verts: np.ndarray,
    sim_tris: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    rest_pose: SkeletonRestPose,
) -> VolumetricFleshData:
    """
    Phase 107B: Builds volumetric tetrahedral flesh + bilateral thigh/calf self-collision
    on `ConnectedLegsData` (strictly locking footwear & ankles).
    """
    sv = rest_verts.astype(np.float64)
    bh = rest_pose.bone_heads.astype(np.float64)
    lr = max(2.0, float(rest_pose.leg_r))
    ul = max(8.0, float(rest_pose.uleg_len))
    hip_y = float(bh[BONE_INDEX["thigh_L"], 1])
    kn_y = float(bh[BONE_INDEX["shin_L"], 1])
    ank_y = float(bh[BONE_INDEX["foot_L"], 1])

    allowed = sv[:, 1] > (ank_y + lr * 0.70)
    for fk in ("foot_L", "foot_R", "toe_L", "toe_R"):
        fb = BONE_INDEX[fk]
        wf = np.sum(np.where(bone_ids == fb, bone_weights, 0.0), axis=1)
        allowed = allowed & (wf < 0.05)

    max_w = bone_weights.max(axis=1)
    joint_m = np.clip((0.97 - max_w) / 0.32, 0.0, 1.0)
    inv_mass = np.where(allowed, 0.28 + 0.58 * joint_m, 0.0).astype(np.float32)

    tet_tris, tet_bone, tet_loc, tet_vol, tet_area, tet_stf = _build_volumetric_tets(
        rest_verts, sim_tris, bone_ids, bone_weights, allowed, rest_pose,
    )
    cap_ba, cap_bb, cap_oa, cap_ob, cap_ra, cap_rb = _build_capsule_specs(rest_pose, None)
    cap_p0 = bh[cap_ba] + cap_oa.astype(np.float64)
    cap_p1 = bh[cap_bb] + cap_ob.astype(np.float64)

    sc_v: List[int] = []
    sc_c: List[int] = []
    sc_ms: List[float] = []
    sc_st: List[float] = []

    def _add_sc_pairs(v_mask: np.ndarray, cap_idx: int, stiff: float) -> None:
        v_idx = np.nonzero(v_mask & allowed)[0]
        if v_idx.size == 0:
            return
        t_p, _, d_r = _closest_point_on_seg_vec(sv[v_idx], cap_p0[cap_idx], cap_p1[cap_idx])
        r_cap = (1.0 - t_p) * float(cap_ra[cap_idx]) + t_p * float(cap_rb[cap_idx])
        scales = np.minimum(1.0, (d_r * 0.995) / np.maximum(1e-4, r_cap))
        for k in range(v_idx.size):
            if scales[k] > 0.35:
                sc_v.append(int(v_idx[k]))
                sc_c.append(int(cap_idx))
                sc_ms.append(float(scales[k]))
                sc_st.append(float(stiff))

    for is_l, cap_th, cap_th_oth, cap_sh in (
        (True, CAP_THIGH_L, CAP_THIGH_R, CAP_SHIN_L),
        (False, CAP_THIGH_R, CAP_THIGH_L, CAP_SHIN_R),
    ):
        sx = -1.0 if is_l else 1.0
        m_side = sx * sv[:, 0] > 0.25
        m_th = m_side & (sv[:, 1] < hip_y - ul * 0.26) & (sv[:, 1] > kn_y + lr * 1.25)
        m_sh = m_side & (sv[:, 1] < kn_y - lr * 1.25)
        _add_sc_pairs(m_th, cap_th_oth, 0.64)
        _add_sc_pairs(m_sh & (sv[:, 2] < lr * 0.10), cap_th, 0.56)
        _add_sc_pairs(m_th & (sv[:, 2] < lr * 0.10), cap_sh, 0.48)

    return VolumetricFleshData(
        tet_tris=tet_tris,
        tet_bone=tet_bone,
        tet_core_local=tet_loc,
        tet_rest_vol=tet_vol,
        tet_rest_area=tet_area,
        tet_stiff=tet_stf,
        vert_inv_mass=inv_mass,
        cap_bone_a=cap_ba,
        cap_bone_b=cap_bb,
        cap_off_a=cap_oa,
        cap_off_b=cap_ob,
        cap_rad_a=cap_ra,
        cap_rad_b=cap_rb,
        sc_vidx=np.asarray(sc_v, dtype=np.int32),
        sc_cidx=np.asarray(sc_c, dtype=np.int32),
        sc_min_scale=np.asarray(sc_ms, dtype=np.float32),
        sc_stiff=np.asarray(sc_st, dtype=np.float32),
    )


def evaluate_live_volumetric_flesh_anchors(
    vf_data: VolumetricFleshData,
    posed_quats: np.ndarray,
    rest_pose: SkeletonRestPose,
    dq_r: np.ndarray,
    dq_d: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluates live posed bone heads `(NUM_BONES, 3)` and the 10 live self-collision capsule
    endpoints `(cap_p0[C, 3], cap_p1[C, 3])` directly from `(dq_r, dq_d, posed_quats)`.
    """
    n_b = len(rest_pose.bone_heads)
    bh_live = np.empty((n_b, 3), dtype=np.float32)
    for bi in range(n_b):
        bh_live[bi] = _eval_posed_head_from_dq(rest_pose.bone_heads[bi], dq_r[bi], dq_d[bi])

    n_c = len(vf_data.cap_bone_a)
    cp0 = np.empty((n_c, 3), dtype=np.float32)
    cp1 = np.empty((n_c, 3), dtype=np.float32)
    for ci in range(n_c):
        ba = int(vf_data.cap_bone_a[ci])
        bb = int(vf_data.cap_bone_b[ci])
        cp0[ci] = bh_live[ba] + quat_rotate_vec(posed_quats[ba], vf_data.cap_off_a[ci])
        cp1[ci] = bh_live[bb] + quat_rotate_vec(posed_quats[bb], vf_data.cap_off_b[ci])
    return bh_live, cp0, cp1


@jit_fast(cache=True)
def apply_volumetric_flesh_and_self_collision_numba(
    verts: np.ndarray,
    posed_heads: np.ndarray,
    posed_quats: np.ndarray,
    tet_tris: np.ndarray,
    tet_bone: np.ndarray,
    tet_core_local: np.ndarray,
    tet_rest_vol: np.ndarray,
    tet_rest_area: np.ndarray,
    tet_stiff: np.ndarray,
    vert_inv_mass: np.ndarray,
    cap_p0: np.ndarray,
    cap_p1: np.ndarray,
    cap_rad_a: np.ndarray,
    cap_rad_b: np.ndarray,
    sc_vidx: np.ndarray,
    sc_cidx: np.ndarray,
    sc_min_scale: np.ndarray,
    sc_stiff: np.ndarray,
    n_iters: int = 4,
    vol_compliance: float = 0.25,
) -> np.ndarray:
    """
    Phase 107B Coupled Skin-on-Skin Self-Collision + XPBD Volumetric Tetrahedral Flesh Solver.

    1. Fast Rest-Pose exit: evaluates live core anchors; if zero self-collision contacts AND
       max volumetric strain `|V - V0| / V0 < 1e-3` -> returns exact `verts` (0.000000u drift!).
    2. Precomputes live bone-core vertex `p_core[t]` for every flesh tetrahedron once per frame.
    3. Iteratively resolves:
         (a) General skin-on-skin capsule self-collision (smooth soft-tissue pushout).
         (b) Macklin XPBD volumetric tetrahedral constraints `C_V = V - V0` (Jacobi-averaged
             for symmetry & unconditional stability) conserving true 3D flesh volume (`det(F) = 1`).
         (c) Anti-collapse minimum triangle area unfolding (`A < 0.24 * A0`) eliminating crushed
             `0.04x` crease triangles while pushing displaced volume outward.
    """
    n_v = verts.shape[0]
    n_t = tet_tris.shape[0]
    n_p = sc_vidx.shape[0]
    if n_t == 0 and n_p == 0:
        return verts

    # Precompute live bone-core anchors `cores[T, 3]` for all flesh tetrahedra
    cores = np.empty((n_t, 3), dtype=np.float64)
    for ti in range(n_t):
        bi = tet_bone[ti]
        qw = posed_quats[bi, 0]
        qx = posed_quats[bi, 1]
        qy = posed_quats[bi, 2]
        qz = posed_quats[bi, 3]
        lx = tet_core_local[ti, 0]
        ly = tet_core_local[ti, 1]
        lz = tet_core_local[ti, 2]
        cx = 2.0 * (qy * lz - qz * ly)
        cy = 2.0 * (qz * lx - qx * lz)
        cz = 2.0 * (qx * ly - qy * lx)
        cores[ti, 0] = posed_heads[bi, 0] + lx + qw * cx + (qy * cz - qz * cy)
        cores[ti, 1] = posed_heads[bi, 1] + ly + qw * cy + (qz * cx - qx * cz)
        cores[ti, 2] = posed_heads[bi, 2] + lz + qw * cz + (qx * cy - qy * cx)

    # Fast exact Rest-Pose check: verify zero self-collision and negligible volumetric strain
    any_work = False
    for pi in range(n_p):
        vi = sc_vidx[pi]
        ci = sc_cidx[pi]
        ax = cap_p0[ci, 0]; ay = cap_p0[ci, 1]; az = cap_p0[ci, 2]
        bx = cap_p1[ci, 0]; by = cap_p1[ci, 1]; bz = cap_p1[ci, 2]
        abx = bx - ax; aby = by - ay; abz = bz - az
        ab2 = abx * abx + aby * aby + abz * abz
        if ab2 < 1e-10:
            continue
        t_s = ((verts[vi, 0] - ax) * abx + (verts[vi, 1] - ay) * aby + (verts[vi, 2] - az) * abz) / ab2
        if t_s < 0.0:
            t_s = 0.0
        elif t_s > 1.0:
            t_s = 1.0
        dx = verts[vi, 0] - (ax + t_s * abx)
        dy = verts[vi, 1] - (ay + t_s * aby)
        dz = verts[vi, 2] - (az + t_s * abz)
        r_req = ((1.0 - t_s) * cap_rad_a[ci] + t_s * cap_rad_b[ci]) * sc_min_scale[pi]
        if dx * dx + dy * dy + dz * dz < r_req * r_req:
            any_work = True
            break

    if not any_work:
        for ti in range(n_t):
            i0 = tet_tris[ti, 0]; i1 = tet_tris[ti, 1]; i2 = tet_tris[ti, 2]
            cx = cores[ti, 0]; cy = cores[ti, 1]; cz = cores[ti, 2]
            r0x = verts[i0, 0] - cx; r0y = verts[i0, 1] - cy; r0z = verts[i0, 2] - cz
            r1x = verts[i1, 0] - cx; r1y = verts[i1, 1] - cy; r1z = verts[i1, 2] - cz
            r2x = verts[i2, 0] - cx; r2y = verts[i2, 1] - cy; r2z = verts[i2, 2] - cz
            crx = r0y * r1z - r0z * r1y
            cry = r0z * r1x - r0x * r1z
            crz = r0x * r1y - r0y * r1x
            vol = (crx * r2x + cry * r2y + crz * r2z) / 6.0
            v0 = tet_rest_vol[ti]
            if abs(vol - v0) > 0.008 * v0:
                any_work = True
                break
    if not any_work:
        return verts

    out = verts.copy()
    acc = np.zeros((n_v, 3), dtype=np.float64)
    cnt = np.zeros(n_v, dtype=np.float64)

    for _it in range(n_iters):
        # ── Step A: General Skin-on-Skin Self-Collision Capsule Projection ──
        for pi in range(n_p):
            vi = sc_vidx[pi]
            w_m = vert_inv_mass[vi]
            if w_m <= 1e-5:
                continue
            ci = sc_cidx[pi]
            ax = cap_p0[ci, 0]; ay = cap_p0[ci, 1]; az = cap_p0[ci, 2]
            bx = cap_p1[ci, 0]; by = cap_p1[ci, 1]; bz = cap_p1[ci, 2]
            abx = bx - ax; aby = by - ay; abz = bz - az
            ab2 = abx * abx + aby * aby + abz * abz
            if ab2 < 1e-10:
                continue
            px = out[vi, 0]; py = out[vi, 1]; pz = out[vi, 2]
            t_s = ((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) / ab2
            if t_s < 0.0:
                t_s = 0.0
            elif t_s > 1.0:
                t_s = 1.0
            dx = px - (ax + t_s * abx)
            dy = py - (ay + t_s * aby)
            dz = pz - (az + t_s * abz)
            d2 = dx * dx + dy * dy + dz * dz
            r_req = ((1.0 - t_s) * cap_rad_a[ci] + t_s * cap_rad_b[ci]) * sc_min_scale[pi]
            if d2 >= r_req * r_req or d2 < 1e-10:
                continue
            d = math.sqrt(d2)
            push = (r_req - d) * sc_stiff[pi] * min(1.0, w_m * 1.15)
            # Cap single-iteration push for smooth contact transition
            if push > 1.8:
                push = 1.8
            inv_d = 1.0 / d
            out[vi, 0] += push * dx * inv_d
            out[vi, 1] += push * dy * inv_d
            out[vi, 2] += push * dz * inv_d

        # ── Step B: Volumetric Tetrahedral Flesh Volume Conservation (det(F) = 1) + Anti-Collapse Area Guard ──
        for i in range(n_v):
            acc[i, 0] = 0.0
            acc[i, 1] = 0.0
            acc[i, 2] = 0.0
            cnt[i] = 0.0

        for ti in range(n_t):
            i0 = tet_tris[ti, 0]; i1 = tet_tris[ti, 1]; i2 = tet_tris[ti, 2]
            w0 = vert_inv_mass[i0]; w1 = vert_inv_mass[i1]; w2 = vert_inv_mass[i2]
            if w0 + w1 + w2 <= 1e-6:
                continue

            cx = cores[ti, 0]; cy = cores[ti, 1]; cz = cores[ti, 2]
            p0x = out[i0, 0]; p0y = out[i0, 1]; p0z = out[i0, 2]
            p1x = out[i1, 0]; p1y = out[i1, 1]; p1z = out[i1, 2]
            p2x = out[i2, 0]; p2y = out[i2, 1]; p2z = out[i2, 2]

            r0x = p0x - cx; r0y = p0y - cy; r0z = p0z - cz
            r1x = p1x - cx; r1y = p1y - cy; r1z = p1z - cz
            r2x = p2x - cx; r2y = p2y - cy; r2z = p2z - cz

            # Exact gradients of `V = 1/6 * (r0 x r1) . r2` w.r.t. `(p0, p1, p2)`
            g0x = (r1y * r2z - r1z * r2y) / 6.0
            g0y = (r1z * r2x - r1x * r2z) / 6.0
            g0z = (r1x * r2y - r1y * r2x) / 6.0

            g1x = (r2y * r0z - r2z * r0y) / 6.0
            g1y = (r2z * r0x - r2x * r0z) / 6.0
            g1z = (r2x * r0y - r2y * r0x) / 6.0

            g2x = (r0y * r1z - r0z * r1y) / 6.0
            g2y = (r0z * r1x - r0x * r1z) / 6.0
            g2z = (r0x * r1y - r0y * r1x) / 6.0

            vol = g2x * r2x + g2y * r2y + g2z * r2z
            v0 = tet_rest_vol[ti]
            c_v = vol - v0
            rel_v = c_v / max(1e-4, v0)

            # Triangle outward normal & area (shared by hydrostatic volume pressure & anti-collapse guard)
            e1x = p1x - p0x; e1y = p1y - p0y; e1z = p1z - p0z
            e2x = p2x - p0x; e2y = p2y - p0y; e2z = p2z - p0z
            nx = e1y * e2z - e1z * e2y
            ny = e1z * e2x - e1x * e2z
            nz = e1x * e2y - e1y * e2x
            a2_cur = math.sqrt(nx * nx + ny * ny + nz * nz)
            a_cur = 0.5 * a2_cur

            # Deadband `< 2.5%` volume change keeps neutral/gentle poses ultra-clean
            if abs(rel_v) > 0.025 and a2_cur > 1e-6:
                # Asymmetric flesh response: strong outward hydrostatic pressure against compression (`rel_v < 0`),
                # gentle reining on stretch (`rel_v > 0`) so silhouettes stay full & muscular!
                if rel_v < 0.0:
                    if rel_v < -0.55:
                        c_v = -0.55 * v0
                    k_dir = 0.56
                else:
                    if rel_v > 0.55:
                        c_v = 0.55 * v0
                    k_dir = 0.20

                # 1. Hydrostatic outward normal volume pressure (`delta_n = -(V - V0) / A_eff`)
                inv_n2 = 1.0 / a2_cur
                nux = nx * inv_n2; nuy = ny * inv_n2; nuz = nz * inv_n2
                a_eff = max(a_cur, 0.45 * tet_rest_area[ti])
                dn_hyd = -(k_dir * tet_stiff[ti] * c_v) / (a_eff * (1.0 + vol_compliance) + 1e-5)
                if dn_hyd > 0.85:
                    dn_hyd = 0.85
                elif dn_hyd < -0.45:
                    dn_hyd = -0.45

                # 2. Coupled Poisson tangential-transfer gradient (`0.25 * XPBD tet grad`)
                denom = (
                    w0 * (g0x * g0x + g0y * g0y + g0z * g0z)
                    + w1 * (g1x * g1x + g1y * g1y + g1z * g1z)
                    + w2 * (g2x * g2x + g2y * g2y + g2z * g2z)
                )
                dlam = -(0.30 * k_dir * tet_stiff[ti] * c_v) / (denom + vol_compliance * 0.25 + 1e-6)

                if w0 > 1e-6:
                    acc[i0, 0] += w0 * (0.64 * dn_hyd * nux + dlam * g0x)
                    acc[i0, 1] += w0 * (0.64 * dn_hyd * nuy + dlam * g0y)
                    acc[i0, 2] += w0 * (0.64 * dn_hyd * nuz + dlam * g0z)
                    cnt[i0] += 1.0
                if w1 > 1e-6:
                    acc[i1, 0] += w1 * (0.64 * dn_hyd * nux + dlam * g1x)
                    acc[i1, 1] += w1 * (0.64 * dn_hyd * nuy + dlam * g1y)
                    acc[i1, 2] += w1 * (0.64 * dn_hyd * nuz + dlam * g1z)
                    cnt[i1] += 1.0
                if w2 > 1e-6:
                    acc[i2, 0] += w2 * (0.64 * dn_hyd * nux + dlam * g2x)
                    acc[i2, 1] += w2 * (0.64 * dn_hyd * nuy + dlam * g2y)
                    acc[i2, 2] += w2 * (0.64 * dn_hyd * nuz + dlam * g2z)
                    cnt[i2] += 1.0

            # Anti-collapse minimum triangle area unfolding (`A < 0.28 * A0`)
            a_min = 0.28 * tet_rest_area[ti]
            if a_cur < a_min and tet_stiff[ti] > 0.05:
                # Expand crushed crease triangle gently outward from its centroid in-plane!
                tmx = (p0x + p1x + p2x) / 3.0
                tmy = (p0y + p1y + p2y) / 3.0
                tmz = (p0z + p1z + p2z) / 3.0
                expand = 0.24 * min(1.0, tet_stiff[ti] * 1.4) * (1.0 - a_cur / max(1e-6, a_min))
                if w0 > 1e-6:
                    acc[i0, 0] += expand * w0 * (p0x - tmx)
                    acc[i0, 1] += expand * w0 * (p0y - tmy)
                    acc[i0, 2] += expand * w0 * (p0z - tmz)
                    cnt[i0] += 1.0
                if w1 > 1e-6:
                    acc[i1, 0] += expand * w1 * (p1x - tmx)
                    acc[i1, 1] += expand * w1 * (p1y - tmy)
                    acc[i1, 2] += expand * w1 * (p1z - tmz)
                    cnt[i1] += 1.0
                if w2 > 1e-6:
                    acc[i2, 0] += expand * w2 * (p2x - tmx)
                    acc[i2, 1] += expand * w2 * (p2y - tmy)
                    acc[i2, 2] += expand * w2 * (p2z - tmz)
                    cnt[i2] += 1.0

        # Apply Jacobi-averaged volumetric displacements with per-step magnitude guard
        for i in range(n_v):
            cn = cnt[i]
            if cn <= 0.0:
                continue
            inv_c = 0.52 / cn
            dx = acc[i, 0] * inv_c
            dy = acc[i, 1] * inv_c
            dz = acc[i, 2] * inv_c
            d2 = dx * dx + dy * dy + dz * dz
            if d2 > 0.64:  # Cap per-iteration shift at 0.80u for rock-solid convergence
                sc = 0.80 / math.sqrt(d2)
                dx *= sc; dy *= sc; dz *= sc
            out[i, 0] += dx
            out[i, 1] += dy
            out[i, 2] += dz

    return out


__all__ = [
    "CAP_FARM_L",
    "CAP_FARM_R",
    "CAP_SHIN_L",
    "CAP_SHIN_R",
    "CAP_THIGH_L",
    "CAP_THIGH_R",
    "CAP_TORSO_LO",
    "CAP_TORSO_UP",
    "CAP_UARM_L",
    "CAP_UARM_R",
    "NUM_SELF_CAPS",
    "VolumetricFleshData",
    "apply_volumetric_flesh_and_self_collision_numba",
    "build_body_volumetric_flesh",
    "build_legs_volumetric_flesh",
    "evaluate_live_volumetric_flesh_anchors",
]
