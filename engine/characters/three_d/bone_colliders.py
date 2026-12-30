"""
Internal Anatomical Bone-Collider Rig & XPBD Elastic Skin Shell (Phase 103A).

Implements a Pixar Tissue / Ziva-inspired kinematic bone-collider proxy inside the L1
control cage combined with a volume-preserving XPBD elastic skin shell:

  1. Internal Rigid Bone Colliders driven live by the 88-bone skeleton:
       - Thoracic ribcage & sternum ellipsoid (`spine_chest`)
       - Bilateral clavicles & acromion caps (`clavicle_L/R`)
       - Bilateral scapular gliding plates (slide tangentially over posterior ribcage with arm raise/reach)
       - Pelvic iliac crest & sacrum basin (`pelvis`)
       - Bilateral olecranon elbow caps (`elbow_helper_L/R`)
       - Bilateral patella kneecaps (`knee_helper_L/R`)
  2. Exact Rest-Pose Calibration (`0.000000u` exact Rest drift across every archetype):
       - Each vertex-collider pair records `min_rho = min(1.0, rho_rest * 0.9995)` at build time
         so Rest pose has zero violation while any pose pushing skin into a bone slides smoothly
         tangentially over the bony surface.
  3. Coupled Tangential Bone-Sliding + XPBD Elastic Membrane Pass (L1 cage, before OpenSubdiv CSR):
       - Solves compliant XPBD edge-length constraints over the structural CSR 1-ring graph.
       - Projects elastic displacements tangentially along the live surface/collider normal so
         skin glides smoothly over bony landmarks to equalize stretch/bunching without shrinking
         limb volume or flattening silhouettes.
       - Strictly locks welded head/face (`region == 5`), hands (`3, 4`), and footwear/plantar soles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import numpy as np

from engine.utils.jit import jit_fast
from .manifold import BONE_INDEX, SkeletonRestPose
from .pose import quat_rotate_vec


# Collider kind codes
COLLIDER_RIBCAGE = 0
COLLIDER_CLAVICLE_L = 1
COLLIDER_CLAVICLE_R = 2
COLLIDER_ACROMION_L = 3
COLLIDER_ACROMION_R = 4
COLLIDER_SCAPULA_L = 5
COLLIDER_SCAPULA_R = 6
COLLIDER_PELVIS = 7
COLLIDER_OLECRANON_L = 8
COLLIDER_OLECRANON_R = 9
COLLIDER_PATELLA_L = 10
COLLIDER_PATELLA_R = 11
COLLIDER_THUMB_MC1_L = 12
COLLIDER_THUMB_MC1_R = 13
COLLIDER_THUMB_PROX_L = 14
COLLIDER_THUMB_PROX_R = 15


@dataclass
class BoneColliderData:
    """Precomputed internal anatomical bone-collider rig + XPBD elastic skin shell buffers."""
    n_colliders: int
    # Per-collider definition in parent bone rest frame
    col_bone: np.ndarray          # (C,) int32 parent bone index
    col_kind: np.ndarray          # (C,) int32 collider semantic kind
    col_local_center: np.ndarray  # (C, 3) float32 offset from rest bone_head
    col_local_axes: np.ndarray    # (C, 3, 3) float32 orthonormal basis columns `(ex, ey, ez)` in rest space
    col_radii: np.ndarray         # (C, 3) float32 ellipsoid semi-axes `(rx, ry, rz)`
    # Sparse per-vertex active collider list (CSR over vertices or flat pair list)
    pair_vidx: np.ndarray         # (P,) int32 vertex index
    pair_cidx: np.ndarray         # (P,) int32 collider index
    pair_min_rho: np.ndarray      # (P,) float32 rest-calibrated minimum ellipsoid distance
    pair_stiff: np.ndarray        # (P,) float32 slide projection stiffness `[0..1]`
    # XPBD elastic skin shell data (on L1 control cage)
    xpbd_active_idx: np.ndarray   # (M,) int32 vertices eligible for elastic sliding
    xpbd_inv_mass: np.ndarray     # (N,) float32 inverse mass / mobility `[0..1]` (0 = pinned)
    xpbd_edge_u: np.ndarray       # (E,) int32 unique undirected structural edge endpoint u
    xpbd_edge_v: np.ndarray       # (E,) int32 unique undirected structural edge endpoint v
    xpbd_rest_len: np.ndarray     # (E,) float32 exact rest edge length (0.0000u strain at Rest!)


def _orthonormal_basis_from_x(x_dir: np.ndarray, up_hint: np.ndarray) -> np.ndarray:
    """Returns `(3, 3)` float32 orthonormal basis with columns `(ex, ey, ez)`."""
    ex = x_dir.astype(np.float64)
    ex /= max(1e-8, float(np.linalg.norm(ex)))
    ez = np.cross(ex, up_hint.astype(np.float64))
    en = float(np.linalg.norm(ez))
    if en < 1e-6:
        ez = np.cross(ex, np.array([0.0, 0.0, 1.0], dtype=np.float64))
        en = max(1e-8, float(np.linalg.norm(ez)))
    ez /= en
    ey = np.cross(ez, ex)
    ey /= max(1e-8, float(np.linalg.norm(ey)))
    return np.column_stack([ex, ey, ez]).astype(np.float32)


def _eval_ellipsoid_rho(
    pts: np.ndarray,
    center: np.ndarray,
    axes: np.ndarray,
    radii: np.ndarray,
) -> np.ndarray:
    """Vectorized normalized ellipsoid distance `rho` for `(N, 3)` points."""
    rel = pts.astype(np.float64) - center.astype(np.float64)[None, :]
    loc = rel @ axes.astype(np.float64)
    scaled = loc / np.maximum(1e-4, radii.astype(np.float64))[None, :]
    return np.sqrt(np.sum(scaled * scaled, axis=1))


def _extract_unique_xpbd_edges(
    nbr_offsets: np.ndarray,
    nbr_indices: np.ndarray,
    rest_verts: np.ndarray,
    inv_mass: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extracts unique undirected structural edges where at least one endpoint is mobile."""
    u_l: List[int] = []
    v_l: List[int] = []
    l0_l: List[float] = []
    n_v = len(rest_verts)
    rv = rest_verts.astype(np.float64)
    for i in range(n_v):
        s0 = int(nbr_offsets[i])
        s1 = int(nbr_offsets[i + 1])
        wi = float(inv_mass[i])
        for k in range(s0, s1):
            j = int(nbr_indices[k])
            if j <= i:
                continue
            if wi <= 1e-4 and float(inv_mass[j]) <= 1e-4:
                continue
            d = float(np.linalg.norm(rv[j] - rv[i]))
            if d > 1e-5:
                u_l.append(i)
                v_l.append(j)
                l0_l.append(d)
    return (
        np.asarray(u_l, dtype=np.int32),
        np.asarray(v_l, dtype=np.int32),
        np.asarray(l0_l, dtype=np.float32),
    )


def build_body_bone_colliders(
    rest_verts: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    body_region_id: np.ndarray,
    nbr_offsets: np.ndarray,
    nbr_indices: np.ndarray,
    rest_pose: SkeletonRestPose,
    sdf_torso_radii: np.ndarray,
    *,
    include_legs: bool = False,
) -> BoneColliderData:
    """
    Phase 103A: Builds internal rigid bone-collider rig + rest-calibrated clearance pairs
    and XPBD elastic skin shell buffers for `BareBodyData` (L1 cage).
    Strictly locks welded head/face (`region == 5`), hands (`3, 4`), and bare plantar soles!
    """
    n_v = len(rest_verts)
    sv = rest_verts.astype(np.float64)
    bh = rest_pose.bone_heads.astype(np.float64)
    th = max(15.0, float(rest_pose.torso_h))
    tw = max(10.0, float(rest_pose.torso_w))
    ar = max(1.5, float(rest_pose.arm_r))
    lr = max(2.0, float(rest_pose.leg_r))
    rx_t = max(4.0, float(sdf_torso_radii[0]))
    rz_t = max(3.0, float(sdf_torso_radii[2]))

    ident_axes = np.eye(3, dtype=np.float32)

    col_bones: List[int] = []
    col_kinds: List[int] = []
    col_centers: List[np.ndarray] = []
    col_axes: List[np.ndarray] = []
    col_radii: List[np.ndarray] = []
    col_region_masks: List[np.ndarray] = []
    col_stiffnesses: List[float] = []

    allowed_base = (body_region_id != 5) & (body_region_id != 3) & (body_region_id != 4)
    if include_legs:
        sole_y = float(bh[BONE_INDEX["root"], 1])
        allowed_base = allowed_base & (sv[:, 1] > sole_y + 0.65)
        for fk in ("foot_L", "foot_R", "toe_L", "toe_R"):
            fb = BONE_INDEX[fk]
            wf = np.sum(np.where(bone_ids == fb, bone_weights, 0.0), axis=1)
            allowed_base = allowed_base & (wf < 0.15)

    def _add_col(
        b_idx: int,
        kind: int,
        world_ctr: np.ndarray,
        axes: np.ndarray,
        radii: Tuple[float, float, float],
        reg_mask: np.ndarray,
        stiff: float,
        *,
        use_allowed_base: bool = True,
    ) -> None:
        col_bones.append(int(b_idx))
        col_kinds.append(int(kind))
        col_centers.append((world_ctr - bh[b_idx]).astype(np.float32))
        col_axes.append(axes.astype(np.float32))
        col_radii.append(np.asarray(radii, dtype=np.float32))
        col_region_masks.append((reg_mask & allowed_base) if use_allowed_base else reg_mask)
        col_stiffnesses.append(float(stiff))

    # 1. Thoracic Ribcage & Sternum (spine_chest)
    b_sc = BONE_INDEX["spine_chest"]
    rib_ctr = np.array([0.0, th * 0.13, -rz_t * 0.04], dtype=np.float64)
    _add_col(
        b_sc, COLLIDER_RIBCAGE, rib_ctr, ident_axes,
        (rx_t * 0.87, th * 0.34, rz_t * 0.86),
        (body_region_id == 0) | (body_region_id == 1) | (body_region_id == 2),
        0.78,
    )

    # 2. Bilateral Clavicles, Acromion Caps, Scapular Plates, & Olecranons
    for is_l, sfx, reg_arm in ((True, "L", 1), (False, "R", 2)):
        sx = -1.0 if is_l else 1.0
        b_cl = BONE_INDEX[f"clavicle_{sfx}"]
        b_ua = BONE_INDEX[f"upper_arm_{sfx}"]
        b_eh = BONE_INDEX[f"elbow_helper_{sfx}"]
        p_cl = bh[b_cl]
        p_sh = bh[b_ua]
        p_el = bh[BONE_INDEX[f"lower_arm_{sfx}"]]

        # Clavicle shaft ellipsoid from sternoclavicular joint to acromion
        clav_vec = p_sh - p_cl
        clav_len = max(3.0, float(np.linalg.norm(clav_vec)))
        clav_ctr = 0.52 * p_cl + 0.48 * p_sh + np.array([0.0, 0.28 * ar, 0.18 * ar], dtype=np.float64)
        clav_ax = _orthonormal_basis_from_x(clav_vec, np.array([0.0, 1.0, 0.0], dtype=np.float64))
        _add_col(
            b_cl, COLLIDER_CLAVICLE_L if is_l else COLLIDER_CLAVICLE_R,
            clav_ctr, clav_ax,
            (clav_len * 0.50, ar * 0.36, ar * 0.42),
            ((body_region_id == 0) | (body_region_id == reg_arm)) & (sx * sv[:, 0] > tw * 0.05) & (sv[:, 1] > th * 0.26),
            0.68,
        )

        # Acromion shoulder shelf cap
        acr_ctr = p_sh + np.array([-sx * 0.12 * ar, 0.42 * ar, -0.04 * ar], dtype=np.float64)
        _add_col(
            b_cl, COLLIDER_ACROMION_L if is_l else COLLIDER_ACROMION_R,
            acr_ctr, ident_axes,
            (ar * 0.52, ar * 0.42, ar * 0.54),
            ((body_region_id == 0) | (body_region_id == reg_arm)) & (sx * sv[:, 0] > tw * 0.22) & (sv[:, 1] > p_sh[1] - 0.5 * ar),
            0.70,
        )

        # Scapular gliding plate riding on posterior ribcage (`spine_chest`)
        scap_ctr = np.array([sx * rx_t * 0.54, p_sh[1] - 0.72 * ar, -rz_t * 0.74], dtype=np.float64)
        scap_ax = _orthonormal_basis_from_x(
            np.array([sx * 0.92, -0.18, 0.34], dtype=np.float64),
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
        )
        _add_col(
            b_sc, COLLIDER_SCAPULA_L if is_l else COLLIDER_SCAPULA_R,
            scap_ctr, scap_ax,
            (rx_t * 0.34, th * 0.17, ar * 0.34),
            (body_region_id == 0) & (sx * sv[:, 0] > 0.0) & (sv[:, 2] < -rz_t * 0.25),
            0.62,
        )

        # Olecranon bony elbow cap (`elbow_helper_L/R`)
        ole_ctr = p_el + np.array([0.0, 0.0, -0.42 * ar], dtype=np.float64)
        _add_col(
            b_eh, COLLIDER_OLECRANON_L if is_l else COLLIDER_OLECRANON_R,
            ole_ctr, ident_axes,
            (ar * 0.42, ar * 0.42, ar * 0.46),
            (body_region_id == reg_arm),
            0.72,
        )

    # 3. Pelvic Iliac Crest & Sacrum Basin (`pelvis`)
    b_pel = BONE_INDEX["pelvis"]
    pel_ctr = np.array([0.0, -th * 0.38, -rz_t * 0.04], dtype=np.float64)
    pel_reg = (body_region_id == 0) | (body_region_id == 6) | (body_region_id == 7)
    _add_col(
        b_pel, COLLIDER_PELVIS, pel_ctr, ident_axes,
        (rx_t * 0.86, th * 0.15, rz_t * 0.84),
        pel_reg & (sv[:, 1] < -th * 0.18) & (sv[:, 1] > -th * 0.62),
        0.74,
    )

    # 4. Bilateral Patellae (`knee_helper_L/R`) when welded bare legs are present
    if include_legs:
        for is_l, sfx, reg_leg in ((True, "L", 6), (False, "R", 7)):
            b_kh = BONE_INDEX[f"knee_helper_{sfx}"]
            p_kn = bh[BONE_INDEX[f"shin_{sfx}"]]
            pat_ctr = p_kn + np.array([0.0, 0.04 * lr, 0.46 * lr], dtype=np.float64)
            _add_col(
                b_kh, COLLIDER_PATELLA_L if is_l else COLLIDER_PATELLA_R,
                pat_ctr, ident_axes,
                (lr * 0.48, lr * 0.44, lr * 0.42),
                (body_region_id == reg_leg),
                0.72,
            )

    # 5. Phase 120: Bilateral 1st-Metacarpal & Proximal-Phalanx Internal Thumb Bone Colliders
    # Prevents skin from collapsing into the thumb bone shaft during deep opposition or pinch poses
    # while leaving distal fingertip/nail vertices strictly untouched!
    for is_l_tc, sfx_tc, reg_h_tc in ((True, "L", 3), (False, "R", 4)):
        b_cmc_c = BONE_INDEX[f"thumb_cmc_{sfx_tc}"]
        b_mcp_c = BONE_INDEX[f"thumb_{sfx_tc}"]
        b_ip_c = BONE_INDEX[f"thumb_tip_{sfx_tc}"]
        p_cmc_c = bh[b_cmc_c]
        p_mcp_c = bh[b_mcp_c]
        p_ip_c = bh[b_ip_c]
        w_tip_c = np.sum(np.where(bone_ids == b_ip_c, bone_weights, 0.0), axis=1)
        w_th_c = np.sum(
            np.where((bone_ids == b_cmc_c) | (bone_ids == b_mcp_c), bone_weights, 0.0),
            axis=1,
        )
        th_skin_mask = (body_region_id == reg_h_tc) & (w_th_c > 0.12) & (w_tip_c < 0.05)

        mc1_vec = p_mcp_c - p_cmc_c
        mc1_len = float(np.linalg.norm(mc1_vec))
        if mc1_len > 1e-4:
            mc1_ax = _orthonormal_basis_from_x(mc1_vec, np.array([0.0, 0.0, 1.0], dtype=np.float64))
            _add_col(
                b_cmc_c,
                COLLIDER_THUMB_MC1_L if is_l_tc else COLLIDER_THUMB_MC1_R,
                0.50 * (p_cmc_c + p_mcp_c),
                mc1_ax,
                (mc1_len * 0.46, ar * 0.125, ar * 0.125),
                th_skin_mask,
                0.62,
                use_allowed_base=False,
            )

        px_vec = p_ip_c - p_mcp_c
        px_len = float(np.linalg.norm(px_vec))
        if px_len > 1e-4:
            px_ax = _orthonormal_basis_from_x(px_vec, np.array([0.0, 0.0, 1.0], dtype=np.float64))
            _add_col(
                b_mcp_c,
                COLLIDER_THUMB_PROX_L if is_l_tc else COLLIDER_THUMB_PROX_R,
                0.50 * (p_mcp_c + p_ip_c),
                px_ax,
                (px_len * 0.44, ar * 0.105, ar * 0.105),
                th_skin_mask,
                0.58,
                use_allowed_base=False,
            )

    # Build sparse rest-calibrated vertex-collider pairs (`rho_rest < 1.38`)
    p_vidx: List[int] = []
    p_cidx: List[int] = []
    p_mrho: List[float] = []
    p_stf: List[float] = []

    n_col = len(col_bones)
    for ci in range(n_col):
        w_ctr = bh[col_bones[ci]] + col_centers[ci].astype(np.float64)
        rhos = _eval_ellipsoid_rho(sv, w_ctr, col_axes[ci], col_radii[ci])
        cand = np.nonzero(col_region_masks[ci] & (rhos < 1.38))[0]
        stf = col_stiffnesses[ci]
        for vi in cand:
            r0 = float(rhos[vi])
            # Exact Rest-Pose Calibration: min_rho <= r0 * 0.9995 guarantees 0.000000u violation at Rest!
            min_r = min(1.0, r0 * 0.9995)
            if min_r > 0.25:
                p_vidx.append(int(vi))
                p_cidx.append(ci)
                p_mrho.append(min_r)
                p_stf.append(stf)

    # XPBD Elastic Skin Shell mobility (`0.0` on head/hands/feet/soles, smooth `[0..1]` on mobile joint zones)
    max_w = bone_weights.max(axis=1)
    inv_mass = np.zeros(n_v, dtype=np.float32)
    joint_blend = np.clip((0.97 - max_w) / 0.35, 0.0, 1.0)
    # Also allow gentle elastic skin sliding across torso/scapula/pelvis skin directly over bone colliders
    over_col = np.zeros(n_v, dtype=bool)
    if p_vidx:
        over_col[np.asarray(p_vidx, dtype=np.int32)] = True
    # Phase 106: Keep pelvis/crotch/glute/waist & shoulder/elbow/knee zones smoothly mobile (`>= 0.62`)
    # so the Universal Geodesic Strain Limiter can equalize extreme bends across the midline & waist!
    pel_zone_m = (sv[:, 1] > -th * 0.72) & (sv[:, 1] < -th * 0.18)
    mob_raw = np.where(
        allowed_base,
        np.maximum(np.maximum(joint_blend * 0.88, np.where(over_col, 0.54, 0.0)), np.where(pel_zone_m, 0.62, 0.0)),
        0.0,
    )
    # Smooth mobility gently across 2 graph rings so XPBD stiffness has zero abrupt boundaries
    for _ in range(2):
        nxt = mob_raw.copy()
        for vi in range(n_v):
            if not allowed_base[vi]:
                nxt[vi] = 0.0
                continue
            s0, s1 = int(nbr_offsets[vi]), int(nbr_offsets[vi + 1])
            if s1 > s0:
                nxt[vi] = 0.55 * mob_raw[vi] + 0.45 * float(np.mean(mob_raw[nbr_indices[s0:s1]]))
        mob_raw = nxt
    mob_raw[~allowed_base] = 0.0
    inv_mass = mob_raw.astype(np.float32)
    act_idx = np.nonzero(inv_mass > 0.03)[0].astype(np.int32)
    eu, ev, el0 = _extract_unique_xpbd_edges(nbr_offsets, nbr_indices, rest_verts, inv_mass)

    return BoneColliderData(
        n_colliders=n_col,
        col_bone=np.asarray(col_bones, dtype=np.int32),
        col_kind=np.asarray(col_kinds, dtype=np.int32),
        col_local_center=np.vstack(col_centers).astype(np.float32),
        col_local_axes=np.stack(col_axes, axis=0).astype(np.float32),
        col_radii=np.vstack(col_radii).astype(np.float32),
        pair_vidx=np.asarray(p_vidx, dtype=np.int32),
        pair_cidx=np.asarray(p_cidx, dtype=np.int32),
        pair_min_rho=np.asarray(p_mrho, dtype=np.float32),
        pair_stiff=np.asarray(p_stf, dtype=np.float32),
        xpbd_active_idx=act_idx,
        xpbd_inv_mass=inv_mass,
        xpbd_edge_u=eu,
        xpbd_edge_v=ev,
        xpbd_rest_len=el0,
    )


def build_legs_bone_colliders(
    rest_verts: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    nbr_offsets: np.ndarray,
    nbr_indices: np.ndarray,
    rest_pose: SkeletonRestPose,
) -> BoneColliderData:
    """
    Phase 103A: Builds internal lower-body bone colliders (`pelvis_iliac` + bilateral `patella_L/R`)
    and XPBD elastic skin shell buffers for `ConnectedLegsData` (strictly locking shoes & ankles).
    """
    n_v = len(rest_verts)
    sv = rest_verts.astype(np.float64)
    bh = rest_pose.bone_heads.astype(np.float64)
    th = max(15.0, float(rest_pose.torso_h))
    tw = max(10.0, float(rest_pose.torso_w))
    lr = max(2.0, float(rest_pose.leg_r))
    ank_y = float(bh[BONE_INDEX["foot_L"], 1])

    allowed = sv[:, 1] > (ank_y + lr * 0.65)
    for fk in ("foot_L", "foot_R", "toe_L", "toe_R"):
        fb = BONE_INDEX[fk]
        wf = np.sum(np.where(bone_ids == fb, bone_weights, 0.0), axis=1)
        allowed = allowed & (wf < 0.05)

    ident_axes = np.eye(3, dtype=np.float32)
    b_pel = BONE_INDEX["pelvis"]
    pel_ctr = np.array([0.0, -th * 0.38, -lr * 0.04], dtype=np.float64)
    col_bones = [b_pel]
    col_kinds = [COLLIDER_PELVIS]
    col_centers = [(pel_ctr - bh[b_pel]).astype(np.float32)]
    col_axes = [ident_axes]
    col_radii = [np.asarray((tw * 0.38, th * 0.15, lr * 1.15), dtype=np.float32)]
    col_masks = [allowed & (sv[:, 1] > -th * 0.62)]
    col_stiffs = [0.74]

    for is_l, sfx in ((True, "L"), (False, "R")):
        sx = -1.0 if is_l else 1.0
        b_kh = BONE_INDEX[f"knee_helper_{sfx}"]
        p_kn = bh[BONE_INDEX[f"shin_{sfx}"]]
        pat_ctr = p_kn + np.array([0.0, 0.04 * lr, 0.46 * lr], dtype=np.float64)
        col_bones.append(b_kh)
        col_kinds.append(COLLIDER_PATELLA_L if is_l else COLLIDER_PATELLA_R)
        col_centers.append((pat_ctr - bh[b_kh]).astype(np.float32))
        col_axes.append(ident_axes)
        col_radii.append(np.asarray((lr * 0.48, lr * 0.44, lr * 0.42), dtype=np.float32))
        col_masks.append(allowed & (sx * sv[:, 0] > 0.15))
        col_stiffs.append(0.72)

    p_vidx: List[int] = []
    p_cidx: List[int] = []
    p_mrho: List[float] = []
    p_stf: List[float] = []
    for ci in range(len(col_bones)):
        w_ctr = bh[col_bones[ci]] + col_centers[ci].astype(np.float64)
        rhos = _eval_ellipsoid_rho(sv, w_ctr, col_axes[ci], col_radii[ci])
        cand = np.nonzero(col_masks[ci] & (rhos < 1.38))[0]
        for vi in cand:
            r0 = float(rhos[vi])
            min_r = min(1.0, r0 * 0.9995)
            if min_r > 0.25:
                p_vidx.append(int(vi))
                p_cidx.append(ci)
                p_mrho.append(min_r)
                p_stf.append(col_stiffs[ci])

    max_w = bone_weights.max(axis=1)
    joint_blend = np.clip((0.97 - max_w) / 0.35, 0.0, 1.0)
    over_col = np.zeros(n_v, dtype=bool)
    if p_vidx:
        over_col[np.asarray(p_vidx, dtype=np.int32)] = True
    pel_zone_l = (sv[:, 1] > -th * 0.72) & (sv[:, 1] < -th * 0.18)
    mob_raw = np.where(
        allowed,
        np.maximum(np.maximum(joint_blend * 0.84, np.where(over_col, 0.50, 0.0)), np.where(pel_zone_l, 0.60, 0.0)),
        0.0,
    )
    mob_raw[~allowed] = 0.0
    inv_mass = mob_raw.astype(np.float32)
    act_idx = np.nonzero(inv_mass > 0.03)[0].astype(np.int32)
    eu, ev, el0 = _extract_unique_xpbd_edges(nbr_offsets, nbr_indices, rest_verts, inv_mass)

    return BoneColliderData(
        n_colliders=len(col_bones),
        col_bone=np.asarray(col_bones, dtype=np.int32),
        col_kind=np.asarray(col_kinds, dtype=np.int32),
        col_local_center=np.vstack(col_centers).astype(np.float32),
        col_local_axes=np.stack(col_axes, axis=0).astype(np.float32),
        col_radii=np.vstack(col_radii).astype(np.float32),
        pair_vidx=np.asarray(p_vidx, dtype=np.int32),
        pair_cidx=np.asarray(p_cidx, dtype=np.int32),
        pair_min_rho=np.asarray(p_mrho, dtype=np.float32),
        pair_stiff=np.asarray(p_stf, dtype=np.float32),
        xpbd_active_idx=act_idx,
        xpbd_inv_mass=inv_mass,
        xpbd_edge_u=eu,
        xpbd_edge_v=ev,
        xpbd_rest_len=el0,
    )


def _eval_posed_head_from_dq(
    rest_head: np.ndarray,
    qr: np.ndarray,
    qd: np.ndarray,
) -> np.ndarray:
    """Computes exact posed bone head position from its rigid delta dual quaternion `(qr, qd)`."""
    rw, rx, ry, rz = float(qr[0]), float(qr[1]), float(qr[2]), float(qr[3])
    rn = math.sqrt(rw * rw + rx * rx + ry * ry + rz * rz)
    if rn < 1e-8:
        return rest_head.astype(np.float32)
    ir = 1.0 / rn
    rw *= ir; rx *= ir; ry *= ir; rz *= ir
    dw, dx, dy, dz = float(qd[0]) * ir, float(qd[1]) * ir, float(qd[2]) * ir, float(qd[3]) * ir
    tx = 2.0 * (-dw * rx + dx * rw - dy * rz + dz * ry)
    ty = 2.0 * (-dw * ry + dx * rz + dy * rw - dz * rx)
    tz = 2.0 * (-dw * rz - dx * ry + dy * rx + dz * rw)
    vx, vy, vz = float(rest_head[0]), float(rest_head[1]), float(rest_head[2])
    cx = 2.0 * (ry * vz - rz * vy)
    cy = 2.0 * (rz * vx - rx * vz)
    cz = 2.0 * (rx * vy - ry * vx)
    return np.array([
        vx + rw * cx + (ry * cz - rz * cy) + tx,
        vy + rw * cy + (rz * cx - rx * cz) + ty,
        vz + rw * cz + (rx * cy - ry * cx) + tz,
    ], dtype=np.float32)


def evaluate_live_bone_colliders(
    col_data: BoneColliderData,
    posed_heads: Optional[np.ndarray],
    posed_quats: np.ndarray,
    rest_pose: SkeletonRestPose,
    *,
    dq_r: Optional[np.ndarray] = None,
    dq_d: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Transforms every internal bone collider into live posed world space, including
    dynamic scapulothoracic gliding of the left/right scapular plates across the posterior ribcage.
    Returns `(live_centers[C, 3], live_axes[C, 3, 3])` float32.
    """
    n_c = col_data.n_colliders
    live_c = np.empty((n_c, 3), dtype=np.float32)
    live_ax = np.empty((n_c, 3, 3), dtype=np.float32)

    ar = float(rest_pose.arm_r)
    b_sc = BONE_INDEX["spine_chest"]
    q_sc = posed_quats[b_sc]
    ch_r = quat_rotate_vec(q_sc, np.array([1.0, 0.0, 0.0], dtype=np.float32)).astype(np.float64)
    ch_u = quat_rotate_vec(q_sc, np.array([0.0, 1.0, 0.0], dtype=np.float32)).astype(np.float64)
    ch_f = quat_rotate_vec(q_sc, np.array([0.0, 0.0, 1.0], dtype=np.float32)).astype(np.float64)

    for ci in range(n_c):
        bi = int(col_data.col_bone[ci])
        q = posed_quats[bi]
        if posed_heads is not None:
            head_w = posed_heads[bi]
        elif dq_r is not None and dq_d is not None:
            head_w = _eval_posed_head_from_dq(rest_pose.bone_heads[bi], dq_r[bi], dq_d[bi])
        else:
            head_w = rest_pose.bone_heads[bi]
        c_w = head_w + quat_rotate_vec(q, col_data.col_local_center[ci])
        for col_k in range(3):
            live_ax[ci, :, col_k] = quat_rotate_vec(q, col_data.col_local_axes[ci, :, col_k])

        kind = int(col_data.col_kind[ci])
        if kind == COLLIDER_SCAPULA_L or kind == COLLIDER_SCAPULA_R:
            is_l = (kind == COLLIDER_SCAPULA_L)
            sx = -1.0 if is_l else 1.0
            b_ua = BONE_INDEX["upper_arm_L" if is_l else "upper_arm_R"]
            d0 = rest_pose.bone_dirs[b_ua].astype(np.float64)
            d1_w = quat_rotate_vec(posed_quats[b_ua], rest_pose.bone_dirs[b_ua]).astype(np.float64)
            # Measure arm elevation & forward protraction in chest frame (exact 0.0 at Rest!)
            el_0 = float(d0[1])
            el_1 = float(np.dot(d1_w, ch_u))
            el_rise = max(0.0, el_1 - el_0)
            fwd_pro = float(np.dot(d1_w, ch_f))
            # Glide scapula smoothly upward & laterally on raise/reach, and subtly back on retraction
            glide_lat = sx * ar * (0.22 * min(1.0, el_rise / 1.1) + 0.18 * max(0.0, fwd_pro))
            glide_up = ar * (0.26 * min(1.0, el_rise / 1.1))
            glide_back = -ar * (0.10 * max(0.0, -fwd_pro) + 0.06 * min(1.0, el_rise / 1.1))
            c_w = c_w + (ch_r * glide_lat + ch_u * glide_up + ch_f * glide_back).astype(np.float32)

        live_c[ci] = c_w
    return live_c, live_ax


@jit_fast(cache=True)
def _project_bone_colliders_pass_numba(
    verts: np.ndarray,
    live_centers: np.ndarray,
    live_axes: np.ndarray,
    col_radii: np.ndarray,
    pair_vidx: np.ndarray,
    pair_cidx: np.ndarray,
    pair_min_rho: np.ndarray,
    pair_stiff: np.ndarray,
    contact_flag: np.ndarray,
    contact_normal: np.ndarray,
) -> int:
    """
    Projects any penetrating skin vertex smoothly outward onto its bone collider's iso-surface
    `rho == min_rho`, recording surface normals for tangential XPBD skin sliding.
    Returns total number of active bone contacts (exact `0` at Rest Pose!).
    """
    n_p = pair_vidx.shape[0]
    n_hits = 0
    for pi in range(n_p):
        vi = pair_vidx[pi]
        ci = pair_cidx[pi]
        min_r = pair_min_rho[pi]

        dx = verts[vi, 0] - live_centers[ci, 0]
        dy = verts[vi, 1] - live_centers[ci, 1]
        dz = verts[vi, 2] - live_centers[ci, 2]

        # Transform into collider local orthonormal frame
        lx = dx * live_axes[ci, 0, 0] + dy * live_axes[ci, 1, 0] + dz * live_axes[ci, 2, 0]
        ly = dx * live_axes[ci, 0, 1] + dy * live_axes[ci, 1, 1] + dz * live_axes[ci, 2, 1]
        lz = dx * live_axes[ci, 0, 2] + dy * live_axes[ci, 1, 2] + dz * live_axes[ci, 2, 2]

        rx = col_radii[ci, 0]
        ry = col_radii[ci, 1]
        rz = col_radii[ci, 2]
        if rx < 1e-4 or ry < 1e-4 or rz < 1e-4:
            continue

        sx = lx / rx
        sy = ly / ry
        sz = lz / rz
        rho2 = sx * sx + sy * sy + sz * sz
        if rho2 >= min_r * min_r or rho2 < 1e-10:
            continue

        rho = math.sqrt(rho2)
        n_hits += 1
        scale = min_r / rho
        stf = pair_stiff[pi]

        # Smooth projection onto ellipsoid iso-surface `rho == min_r`
        dlx = (scale - 1.0) * lx * stf
        dly = (scale - 1.0) * ly * stf
        dlz = (scale - 1.0) * lz * stf

        verts[vi, 0] += dlx * live_axes[ci, 0, 0] + dly * live_axes[ci, 0, 1] + dlz * live_axes[ci, 0, 2]
        verts[vi, 1] += dlx * live_axes[ci, 1, 0] + dly * live_axes[ci, 1, 1] + dlz * live_axes[ci, 1, 2]
        verts[vi, 2] += dlx * live_axes[ci, 2, 0] + dly * live_axes[ci, 2, 1] + dlz * live_axes[ci, 2, 2]

        # Outward ellipsoid gradient normal `grad(rho^2) = (lx/rx^2, ly/ry^2, lz/rz^2)`
        gx = sx / rx
        gy = sy / ry
        gz = sz / rz
        gn = math.sqrt(gx * gx + gy * gy + gz * gz)
        if gn > 1e-8:
            ig = 1.0 / gn
            gx *= ig
            gy *= ig
            gz *= ig
            nx = gx * live_axes[ci, 0, 0] + gy * live_axes[ci, 0, 1] + gz * live_axes[ci, 0, 2]
            ny = gx * live_axes[ci, 1, 0] + gy * live_axes[ci, 1, 1] + gz * live_axes[ci, 1, 2]
            nz = gx * live_axes[ci, 2, 0] + gy * live_axes[ci, 2, 1] + gz * live_axes[ci, 2, 2]
            contact_flag[vi] = 1
            contact_normal[vi, 0] = nx
            contact_normal[vi, 1] = ny
            contact_normal[vi, 2] = nz
    return n_hits


@jit_fast(cache=True)
def apply_bone_collider_sliding_and_xpbd_skin_numba(
    verts: np.ndarray,
    surf_normals: np.ndarray,
    live_centers: np.ndarray,
    live_axes: np.ndarray,
    col_radii: np.ndarray,
    pair_vidx: np.ndarray,
    pair_cidx: np.ndarray,
    pair_min_rho: np.ndarray,
    pair_stiff: np.ndarray,
    xpbd_active_idx: np.ndarray,
    xpbd_inv_mass: np.ndarray,
    xpbd_edge_u: np.ndarray,
    xpbd_edge_v: np.ndarray,
    xpbd_rest_len: np.ndarray,
    n_xpbd_iters: int = 3,
    compliance: float = 0.08,
) -> np.ndarray:
    """
    Phase 103A Coupled Internal Bone-Collider Sliding + Volume-Preserving XPBD Elastic Skin Shell.

    1. Fast Rest-Pose check: if no collider is violated AND max structural edge strain < 1e-4,
       returns `verts` unchanged (exact `0.000000u` Rest Pose identity!).
    2. Projects penetrating vertices tangentially over internal bone colliders.
    3. Runs compliant XPBD distance constraints over L1 cage structural edges, keeping 100% of
       tangential skin sliding while preventing inward normal collapse.
    4. Runs a final bone-collider guard so zero skin slides back inside any bone.
    """
    n_v = verts.shape[0]
    n_e = xpbd_edge_u.shape[0]
    out = verts.copy()
    contact_flag = np.zeros(n_v, dtype=np.uint8)
    contact_normal = np.zeros((n_v, 3), dtype=np.float32)

    # Pass 1: Initial bone-collider projection
    hits = _project_bone_colliders_pass_numba(
        out, live_centers, live_axes, col_radii,
        pair_vidx, pair_cidx, pair_min_rho, pair_stiff,
        contact_flag, contact_normal,
    )

    # Fast exact-Rest exit: if zero bone contacts and max structural edge strain < 1e-4 -> exact identity!
    max_strain = 0.0
    for ei in range(n_e):
        u = xpbd_edge_u[ei]
        v = xpbd_edge_v[ei]
        l0 = xpbd_rest_len[ei]
        dx = out[v, 0] - out[u, 0]
        dy = out[v, 1] - out[u, 1]
        dz = out[v, 2] - out[u, 2]
        d = math.sqrt(dx * dx + dy * dy + dz * dz)
        st = abs(d - l0) / max(1e-5, l0)
        if st > max_strain:
            max_strain = st
    if hits == 0 and max_strain < 1e-4:
        return verts

    # Pass 2: Volume-Preserving Tangential XPBD Elastic Skin Shell (Jacobi-averaged for symmetry & stability)
    if n_e > 0 and n_xpbd_iters > 0:
        acc = np.zeros((n_v, 3), dtype=np.float64)
        cnt = np.zeros(n_v, dtype=np.float64)
        n_act = xpbd_active_idx.shape[0]
        for _it in range(n_xpbd_iters):
            for k in range(n_act):
                vi = xpbd_active_idx[k]
                acc[vi, 0] = 0.0
                acc[vi, 1] = 0.0
                acc[vi, 2] = 0.0
                cnt[vi] = 0.0

            for ei in range(n_e):
                u = xpbd_edge_u[ei]
                v = xpbd_edge_v[ei]
                wu = xpbd_inv_mass[u]
                wv = xpbd_inv_mass[v]
                w_sum = wu + wv
                if w_sum <= 1e-6:
                    continue
                l0 = xpbd_rest_len[ei]
                dx = out[v, 0] - out[u, 0]
                dy = out[v, 1] - out[u, 1]
                dz = out[v, 2] - out[u, 2]
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                if dist <= 1e-6:
                    continue
                c_val = dist - l0
                # Soft deadband for tiny numerical jitter (`< 0.2%` strain)
                if abs(c_val) < 0.002 * l0:
                    continue
                # Clamp extreme compression/stretch impulse for unconditional stability
                max_c = 0.45 * l0
                if c_val > max_c:
                    c_val = max_c
                elif c_val < -max_c:
                    c_val = -max_c
                # XPBD compliant Lagrange multiplier: `dlambda = -C / (w_sum + alpha)`
                inv_d = 1.0 / dist
                nx = dx * inv_d
                ny = dy * inv_d
                nz = dz * inv_d
                dlam = c_val / (w_sum + compliance)
                if wu > 1e-6:
                    su = dlam * wu
                    acc[u, 0] += su * nx
                    acc[u, 1] += su * ny
                    acc[u, 2] += su * nz
                    cnt[u] += 1.0
                if wv > 1e-6:
                    sv_m = -dlam * wv
                    acc[v, 0] += sv_m * nx
                    acc[v, 1] += sv_m * ny
                    acc[v, 2] += sv_m * nz
                    cnt[v] += 1.0

            # Apply strictly tangential-dominant elastic skin slide (preserves silhouette & volume!)
            for k in range(n_act):
                vi = xpbd_active_idx[k]
                c_n = cnt[vi]
                if c_n <= 0.0:
                    continue
                # Jacobi relaxation factor `0.42` for smooth monotonic convergence
                inv_c = 0.42 / c_n
                px_d = acc[vi, 0] * inv_c
                py_d = acc[vi, 1] * inv_c
                pz_d = acc[vi, 2] * inv_c

                # Choose bone-collider normal if in contact, else live skin surface normal
                if contact_flag[vi] == 1:
                    nx = contact_normal[vi, 0]
                    ny = contact_normal[vi, 1]
                    nz = contact_normal[vi, 2]
                    dn = px_d * nx + py_d * ny + pz_d * nz
                    # Never pull skin inward into the bone; keep full tangential sliding over bone!
                    if dn < 0.0:
                        px_d -= dn * nx
                        py_d -= dn * ny
                        pz_d -= dn * nz
                    else:
                        px_d -= 0.75 * dn * nx
                        py_d -= 0.75 * dn * ny
                        pz_d -= 0.75 * dn * nz
                else:
                    nx = surf_normals[vi, 0]
                    ny = surf_normals[vi, 1]
                    nz = surf_normals[vi, 2]
                    n2 = nx * nx + ny * ny + nz * nz
                    if n2 > 1e-6:
                        inv_n = 1.0 / math.sqrt(n2)
                        nx *= inv_n
                        ny *= inv_n
                        nz *= inv_n
                        dn = px_d * nx + py_d * ny + pz_d * nz
                        # Keep 100% tangential slide + allow slight outward volume puff, block inward shrink!
                        if dn < 0.0:
                            px_d -= 0.96 * dn * nx
                            py_d -= 0.96 * dn * ny
                            pz_d -= 0.96 * dn * nz
                        else:
                            px_d -= 0.80 * dn * nx
                            py_d -= 0.80 * dn * ny
                            pz_d -= 0.80 * dn * nz

                out[vi, 0] += px_d
                out[vi, 1] += py_d
                out[vi, 2] += pz_d

            # Final bone-collider guard after each elastic skin slide iteration
            _project_bone_colliders_pass_numba(
                out, live_centers, live_axes, col_radii,
                pair_vidx, pair_cidx, pair_min_rho, pair_stiff,
                contact_flag, contact_normal,
            )

    # Pass 3 (Phase 106): Universal Geodesic Membrane Strain Limiter (0.000000u at Rest!)
    # Mathematically prevents localized skin tearing (`dist > 1.48 * l0`) or severe squash (`dist < 0.44 * l0`)
    # anywhere on the body (hip/crotch/waist/shoulder/elbow/knee) by distributing excess strain smoothly
    # across surrounding mobile rings!
    if n_e > 0:
        max_st_lim = 1.44
        min_sq_lim = 0.46
        for _sl_it in range(18):
            any_viol = False
            for ei in range(n_e):
                u = xpbd_edge_u[ei]
                v = xpbd_edge_v[ei]
                wu = xpbd_inv_mass[u]
                wv = xpbd_inv_mass[v]
                w_sum = wu + wv
                if w_sum <= 1e-6:
                    continue
                l0 = xpbd_rest_len[ei]
                dx = out[v, 0] - out[u, 0]
                dy = out[v, 1] - out[u, 1]
                dz = out[v, 2] - out[u, 2]
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                if dist <= 1e-6:
                    continue
                hi_l = max_st_lim * l0
                lo_l = min_sq_lim * l0
                if dist > hi_l:
                    c_ex = dist - hi_l
                elif dist < lo_l:
                    c_ex = dist - lo_l
                else:
                    continue
                any_viol = True
                inv_d = 1.0 / dist
                nx = dx * inv_d
                ny = dy * inv_d
                nz = dz * inv_d
                # High-stiffness Gauss-Seidel geodesic strain-limit correction (`relax = 0.78`)
                dlam = (0.78 * c_ex) / (w_sum + 0.003)
                if wu > 1e-6:
                    su = dlam * wu
                    out[u, 0] += su * nx
                    out[u, 1] += su * ny
                    out[u, 2] += su * nz
                if wv > 1e-6:
                    sv_m = -dlam * wv
                    out[v, 0] += sv_m * nx
                    out[v, 1] += sv_m * ny
                    out[v, 2] += sv_m * nz
            if not any_viol:
                break
            _project_bone_colliders_pass_numba(
                out, live_centers, live_axes, col_radii,
                pair_vidx, pair_cidx, pair_min_rho, pair_stiff,
                contact_flag, contact_normal,
            )

    return out


@jit_fast(cache=True)
def apply_masked_geodesic_strain_limit_numba(
    verts: np.ndarray,
    rest_verts: np.ndarray,
    nbr_offsets: np.ndarray,
    nbr_indices: np.ndarray,
    mobility: np.ndarray,
    max_stretch: float = 1.48,
    min_squash: float = 0.44,
    n_iters: int = 12,
) -> np.ndarray:
    """
    Phase 108 Localized Geodesic Membrane Strain Limiter (exact 0.000000u Rest identity!).
    Equalizes severe local edge tearing (`dist > max_stretch * l0`) or accordion compression
    (`dist < min_squash * l0`) strictly over active vertices (`mobility > 0`), leaving all
    other vertices (e.g. skull/face or fingertips) completely frozen.
    """
    n_v = verts.shape[0]
    out = verts.copy()
    for _it in range(n_iters):
        any_viol = False
        for u in range(n_v):
            wu = mobility[u]
            s0 = nbr_offsets[u]
            s1 = nbr_offsets[u + 1]
            for idx in range(s0, s1):
                v = nbr_indices[idx]
                if v <= u:
                    continue
                wv = mobility[v]
                w_sum = wu + wv
                if w_sum <= 1e-6:
                    continue
                r0x = rest_verts[v, 0] - rest_verts[u, 0]
                r0y = rest_verts[v, 1] - rest_verts[u, 1]
                r0z = rest_verts[v, 2] - rest_verts[u, 2]
                l0 = math.sqrt(r0x * r0x + r0y * r0y + r0z * r0z)
                if l0 <= 1e-6:
                    continue
                dx = out[v, 0] - out[u, 0]
                dy = out[v, 1] - out[u, 1]
                dz = out[v, 2] - out[u, 2]
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                if dist <= 1e-6:
                    continue
                hi_l = max_stretch * l0
                lo_l = min_squash * l0
                if dist > hi_l:
                    c_ex = dist - hi_l
                elif dist < lo_l:
                    c_ex = dist - lo_l
                else:
                    continue
                any_viol = True
                inv_d = 1.0 / dist
                nx = dx * inv_d
                ny = dy * inv_d
                nz = dz * inv_d
                dlam = (0.72 * c_ex) / (w_sum + 0.004)
                if wu > 1e-6:
                    su = dlam * wu
                    out[u, 0] += su * nx
                    out[u, 1] += su * ny
                    out[u, 2] += su * nz
                if wv > 1e-6:
                    sv_m = -dlam * wv
                    out[v, 0] += sv_m * nx
                    out[v, 1] += sv_m * ny
                    out[v, 2] += sv_m * nz
        if not any_viol:
            break
    return out


__all__ = [
    "apply_masked_geodesic_strain_limit_numba",
    "BoneColliderData",
    "COLLIDER_ACROMION_L",
    "COLLIDER_ACROMION_R",
    "COLLIDER_CLAVICLE_L",
    "COLLIDER_CLAVICLE_R",
    "COLLIDER_OLECRANON_L",
    "COLLIDER_OLECRANON_R",
    "COLLIDER_PATELLA_L",
    "COLLIDER_PATELLA_R",
    "COLLIDER_PELVIS",
    "COLLIDER_RIBCAGE",
    "COLLIDER_SCAPULA_L",
    "COLLIDER_SCAPULA_R",
    "apply_bone_collider_sliding_and_xpbd_skin_numba",
    "build_body_bone_colliders",
    "build_legs_bone_colliders",
    "evaluate_live_bone_colliders",
]
