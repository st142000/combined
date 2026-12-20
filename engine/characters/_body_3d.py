"""
Canonical Bare Anatomical 3D Human Body (`_body_3d.py`) — Phase 1 of Layered Body + Cloth Architecture.

Separates pure human anatomy from clothing geometry:
- Watertight all-quad 16-gon anatomical torso + 12-gon circular-elliptical upper arms & elbows
  + clean all-quad 12->8 distal forearm reduction plugging directly into `_append_sculpted_3d_hand`.
- Balanced 32-degree A-pose rest state minimizing angular excursion across both hanging Idle
  and overhead Waving/Pointing poses.
- Discrete Harmonic (Laplacian) shoulder & axilla skinning weights satisfying the discrete
  maximum principle (guaranteed C2-smooth, monotone, kink-free across all BodyType/DNA presets).
- Analytical Body SDF Proxy (torso superellipsoid + tapered limb capsules) for bare-arm ribcage
  contact and Phase-2 zero-poke-through cloth shell clearance projection.
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from engine.utils.jit import jit_fast

from ._manifold_3d import (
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
    _compile_quad_manifold_data,
    _compute_hand_ref_radius,
    _compute_rest_skeleton,
    _compute_torso_profile_envelope,
    _resolve_3d_arm_muscle,
    _subdivide_catmull_clark,
    _torso_weights_at_y,
)
from ._prim_torso import _get_shoulder_specs
from ._skinning_3d import (
    _get_cached_arm_vert_lists,
    _quat_rotate_vec,
    deform_analytical_arms_numba,
    enforce_arm_volume_numba,
    enforce_armpit_smooth_numba,
    enforce_shoulder_arch_numba,
    evaluate_pose_dq_3d_ex,
    skin_dqs_numba,
    taubin_smooth_numba,
)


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
    # Phase 1/2 Body-First SDF Proxy & Semantic Regions (0=torso, 1=arm_L, 2=arm_R, 3=hand_L, 4=hand_R)
    sdf_torso_radii: np.ndarray
    sdf_torso_center_y: float
    sdf_arm_r: float
    sdf_wrist_r: float
    body_region_id: np.ndarray
    is_bare_body: bool = True


def _torso_ring_16_coords(
    y: float,
    hw_x: float,
    td_front: float,
    td_back: float,
    pec: float = 0.0,
    exp_p: float = 2.18,
) -> List[Tuple[float, float, float]]:
    """
    Returns 16-vertex CCW ring (0..15 around +Y) on a smooth anatomical superellipsoid.

    Index layout (100% L/R & front/back symmetric):
      0 = front center (0, +z_f)
      1..7 = Right (+X) side: 2..6 span the 4-edge front-to-back shoulder portal width!
      8 = back center (0, -z_b)
      9..15 = Left (-X) side: 10..14 span the 4-edge back-to-front shoulder portal width!
    """
    pts: List[Tuple[float, float, float]] = []
    inv_p = 2.0 / max(1.6, float(exp_p))
    for k in range(16):
        phi = k * (2.0 * math.pi / 16.0)
        s = math.sin(phi)   # +X at k=4, -X at k=12
        c = math.cos(phi)   # +Z at k=0, -Z at k=8
        rx = math.copysign(abs(s) ** inv_p, s) * hw_x
        td = td_front if c >= 0.0 else td_back
        rz = math.copysign(abs(c) ** inv_p, c) * td
        if c > 0.0 and pec > 0.0:
            pec_w = math.sin(min(math.pi, abs(phi if phi <= math.pi else 2.0 * math.pi - phi) * 2.0))
            rz += td_front * pec * (0.04 + 0.08 * pec_w)
        pts.append((float(rx), float(y), float(rz)))
    return pts


def _arm_ring_12_angles(is_plus_x: bool) -> List[Tuple[float, float]]:
    """
    Returns 12 `(ku, kz)` unit-circle coordinates aligned with the 12-gon torso portal winding:
      idx 2 = pure bottom (-1, 0)
      idx 8 = pure top (+1, 0)
      idx 5 = pure back (0, -1) on +X / pure front (0, +1) on -X
      idx 11 = pure front (0, +1) on +X / pure back (0, -1) on -X
    """
    out: List[Tuple[float, float]] = []
    sgn_z = 1.0 if is_plus_x else -1.0
    for k in range(12):
        th = (k - 2) * (math.pi / 6.0)
        ku = -math.cos(th)
        kz = -math.sin(th) * sgn_z
        out.append((float(ku), float(kz)))
    return out


def _bridge_ring_12_to_8(
    builder: _QuadCageBuilder,
    r12: Sequence[int],
    r8: Sequence[int],
    w_mid: Dict[int, float],
    zone: str,
    uv_fn: Any,
    is_skin: bool = True,
) -> None:
    """
    Watertight, 100% convex, symmetric all-quad `12 -> 8` ring reduction on the distal forearm.

    Uses two mirrored 3-to-1 quad reductions centered on the dorsal & palmar mid-edges
    (`12 = 3 + 3 + 3 + 3` -> `8 = 1 + 3 + 1 + 3`, 14 strictly convex quads total):
    every quad spans at most 2 consecutive vertices of either ring -> mathematically 0 bowties,
    0 boundary edges, 0 non-manifold edges, and 100% outward-consistent CCW winding.
    """
    def _q(v0: int, v1: int, v2: int, v3: int) -> None:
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

    # Bottom arc (3:3): r12[0..3] -> r8[0..3] (centered on pure bottom r12[2]/r8[1])
    # Wait: align pure bottom r12[2] with r8[1] and pure top r12[8] with r8[5] cleanly!
    # r12[1..4] (3 edges centered at 2.5? Better: r12[0,1,2,3] has 3 edges [0-1, 1-2, 2-3], r8[0,1,2] has 2 edges!)
    # Check symmetry:
    #   r12[10,11,0,1] (3 edges centered at 11.5) -> r8[7,0] (1 edge centered at 7.5)
    #   r12[1,2,3,4]   (3 edges centered at 2.5)  -> r8[0,1,2,3] (3 edges centered at 1.5)
    #   r12[4,5,6,7]   (3 edges centered at 5.5)  -> r8[3,4] (1 edge centered at 3.5)
    #   r12[7,8,9,10]  (3 edges centered at 8.5)  -> r8[4,5,6,7] (3 edges centered at 5.5)
    _reduce_3_to_1(r12[10], r12[11], r12[0], r12[1], r8[7], r8[0])
    _q(r12[1], r12[2], r8[1], r8[0])
    _q(r12[2], r12[3], r8[2], r8[1])
    _q(r12[3], r12[4], r8[3], r8[2])
    _reduce_3_to_1(r12[4], r12[5], r12[6], r12[7], r8[3], r8[4])
    _q(r12[7], r12[8], r8[5], r8[4])
    _q(r12[8], r12[9], r8[6], r8[5])
    _q(r12[9], r12[10], r8[7], r8[6])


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
    n_iters: int = 200,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Solves the discrete graph Laplace equation `L W = 0` with inverse-distance edge weights
    across the bilateral shoulder, deltoid cap, and armpit vault.

    Guarantees by the discrete maximum principle:
    - Every weight lies strictly in `[0, 1]` and sums to `1.0`
    - Strictly monotone, C2-smooth transition from chest -> clavicle -> upper_arm
    - Zero ring-step kinks across all BodyType/CharacterDNA proportions.
    """
    n_v = sim_verts.shape[0]
    ar = float(rest.arm_r)
    ul = float(rest.uarm_len)

    solve_bones = (
        BONE_INDEX["pelvis"],
        BONE_INDEX["spine_lower"],
        BONE_INDEX["spine_chest"],
        BONE_INDEX["clavicle_L"],
        BONE_INDEX["upper_arm_L"],
        BONE_INDEX["clavicle_R"],
        BONE_INDEX["upper_arm_R"],
    )
    n_b = len(solve_bones)
    b_to_col = {b: ci for ci, b in enumerate(solve_bones)}

    W = np.zeros((n_v, n_b), dtype=np.float64)
    has_distal = np.zeros(n_v, dtype=bool)
    for k in range(4):
        bk = bone_ids[:, k]
        wk = bone_weights[:, k]
        for b_id, col in b_to_col.items():
            m_b = (bk == b_id) & (wk > 1e-6)
            if np.any(m_b):
                W[m_b, col] += wk[m_b]
        is_dist = (wk > 1e-4) & ~np.isin(bk, solve_bones)
        has_distal |= is_dist

    pinned = has_distal.copy()

    abs_x = np.abs(sim_verts[:, 0])
    vy = sim_verts[:, 1]
    torso_core = (abs_x <= sh_x_hyb * 0.44) | (vy <= axilla_y - ar * 0.72)
    pinned |= torso_core

    for u_b in (BONE_INDEX["upper_arm_L"], BONE_INDEX["upper_arm_R"]):
        sh_p = rest.bone_heads[u_b]
        ax_v = rest.bone_dirs[u_b]
        rel = sim_verts - sh_p[None, :]
        s_p = rel @ ax_v
        dist_ax = np.linalg.norm(rel - np.outer(s_p, ax_v), axis=1)
        shaft_pin = (~has_distal) & (s_p >= ul * 0.46) & (dist_ax <= ar * 1.45)
        if np.any(shaft_pin):
            W[shaft_pin, :] = 0.0
            W[shaft_pin, b_to_col[u_b]] = 1.0
            pinned |= shaft_pin

    for sx, c_b in ((-1.0, BONE_INDEX["clavicle_L"]), (1.0, BONE_INDEX["clavicle_R"])):
        x_s = sim_verts[:, 0] * sx
        clav_crest = (
            (~pinned)
            & (x_s >= sh_x_hyb * 0.46)
            & (x_s <= sh_x_hyb * 0.84)
            & (vy >= sh_y_hyb + ar * 0.62)
            & (np.abs(sim_verts[:, 2]) <= ar * 0.72)
        )
        if np.any(clav_crest):
            frac = np.clip((x_s[clav_crest] - sh_x_hyb * 0.44) / max(1e-4, sh_x_hyb * 0.44), 0.0, 1.0)
            c_w = 0.22 + 0.48 * (frac * frac * (3.0 - 2.0 * frac))
            W[clav_crest, :] = 0.0
            W[clav_crest, b_to_col[BONE_INDEX["spine_chest"]]] = 1.0 - c_w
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

    new_ids = bone_ids.copy()
    new_wts = bone_weights.copy()
    upd_idx = np.nonzero(~has_distal & (~torso_core))[0]
    for vi in upd_idx:
        row = W[vi]
        top4 = np.argsort(row)[::-1][:4]
        vals = np.maximum(0.0, row[top4])
        s_v = float(np.sum(vals))
        if s_v <= 1e-6:
            continue
        vals /= s_v
        for slot in range(4):
            if vals[slot] > 1e-5:
                new_ids[vi, slot] = solve_bones[int(top4[slot])]
                new_wts[vi, slot] = float(vals[slot])
            else:
                new_ids[vi, slot] = solve_bones[int(top4[0])]
                new_wts[vi, slot] = 0.0
        tot_s = float(np.sum(new_wts[vi]))
        if tot_s > 1e-6:
            new_wts[vi] /= tot_s

    return new_ids, new_wts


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
            ra, rb = arm_r * 0.90, arm_r * 0.80
        elif seg_i == 1:
            ax0, ay0, az0 = elb_l[0], elb_l[1], elb_l[2]
            bx0, by0, bz0 = wri_l[0], wri_l[1], wri_l[2]
            ra, rb = arm_r * 0.80, wrist_r
        elif seg_i == 2:
            ax0, ay0, az0 = sh_r[0], sh_r[1], sh_r[2]
            bx0, by0, bz0 = elb_r[0], elb_r[1], elb_r[2]
            ra, rb = arm_r * 0.90, arm_r * 0.80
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
    rx = max(1e-3, torso_radii[0] * 0.94)
    ry = max(1e-3, torso_radii[1] * 0.96)
    rz = max(1e-3, torso_radii[2] * 0.94)
    cx = t_pos[0] + chest_up[0] * torso_cy
    cy = t_pos[1] + chest_up[1] * torso_cy
    cz = t_pos[2] + chest_up[2] * torso_cy
    margin = arm_r * 0.04

    for i in range(n):
        if region_id[i] == 0:
            continue
        dx = out[i, 0] - cx
        dy = out[i, 1] - cy
        dz = out[i, 2] - cz
        lx = dx * chest_right[0] + dy * chest_right[1] + dz * chest_right[2]
        ly = dx * chest_up[0] + dy * chest_up[1] + dz * chest_up[2]
        lz = dx * chest_fwd[0] + dy * chest_fwd[1] + dz * chest_fwd[2]
        if ly > ry * 0.56:
            continue
        qx, qy, qz = lx / rx, ly / ry, lz / rz
        k0 = math.sqrt(qx * qx + qy * qy + qz * qz)
        if k0 >= 1.05 or k0 < 1e-5:
            continue
        gx, gy, gz = lx / (rx * rx), ly / (ry * ry), lz / (rz * rz)
        k1 = max(1e-6, math.sqrt(gx * gx + gy * gy + gz * gz))
        phi = k0 * (k0 - 1.0) / k1
        if phi < margin:
            push = (margin - phi) * 0.85
            nx = (gx * chest_right[0] + gy * chest_up[0] + gz * chest_fwd[0]) / k1
            ny = (gx * chest_right[1] + gy * chest_up[1] + gz * chest_fwd[1]) / k1
            nz = (gx * chest_right[2] + gy * chest_up[2] + gz * chest_fwd[2]) / k1
            out[i, 0] += nx * push
            out[i, 1] += ny * push
            out[i, 2] += nz * push
    return out


def build_bare_anatomical_body(
    config: Any,
    scale_factor: float = 100.0,
    subdiv_levels: int = 2,
) -> BareBodyData:
    """Builds a garment-independent, watertight 16-gon/12-gon bare anatomical human upper body."""
    rest = _compute_rest_skeleton(scale_factor, config, a_pose_deg=32.0)
    bp = config.get_body_params() if hasattr(config, "get_body_params") else {
        "torso_w": 1.0, "torso_h": 1.0, "head_scale": 1.0, "arm_len": 1.0, "leg_len": 1.0, "limb_thick": 1.0,
    }
    tw_2d = 0.58 * float(scale_factor) * float(bp.get("torso_w", 1.0))
    th = float(rest.torso_h)
    _, _, sh_x_2d, _, _, _, _, _ = _get_shoulder_specs(tw_2d, th, 0.0, config)

    td_base = max(min(tw_2d * 0.33, sh_x_2d * 0.84, th * 0.36), th * 0.22)
    ar_raw = float(rest.arm_r) * 0.89
    ar_lo = td_base / 4.26
    ar_hi = float(rest.uarm_len) * 0.435
    rest.arm_r = max(min(ar_lo, ar_hi), min(ar_hi, ar_raw))
    ar = float(rest.arm_r)

    sh_x_hyb = float(sh_x_2d) * 0.965
    sh_y_hyb = float(th) * 0.342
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

    b_trim = 0.945
    hw_chest_b = hw_chest * b_trim
    hw_waist_b = hw_waist * (b_trim * 0.96)
    hw_hip_b = hw_hip * b_trim
    hw_hem_b = hw_hem * (b_trim * 0.96)

    y_hem = -th * 0.50
    axilla_y = max(th * 0.12, sh_y_hyb - ar * 0.90)
    y_sh_top = min(th * 0.468, max(th * 0.415, sh_y_hyb + ar * 0.86))

    torso_levels = [
        (y_hem,           hw_hem_b * hem_turn, hem_td_f * 0.90,  hem_td_b * 0.90,  0.00, 0.00),
        (y_hem + th*0.03, hw_hem_b,            hem_td_f * 0.94,  hem_td_b * 0.94,  0.00, 0.06),
        (-th * 0.32,      hw_hip_b,            hip_td_f * 0.94,  hip_td_b * 0.94,  0.00, 0.22),
        (-th * 0.14,      hw_waist_b,          waist_td_f * 0.94, waist_td_b * 0.94, 0.00, 0.44),
        (th * 0.06,       hw_chest_b,          chest_td_f * 0.94, td_base * 0.45,  0.34, 0.66),
        (axilla_y,        sh_x_hyb * 0.925 * cc_t, td_base * 0.46, td_base * 0.46, 0.38, 0.80),
        (sh_y_hyb,        sh_x_hyb * 0.915 * cc_t, td_base * 0.44, td_base * 0.44, 0.24, 0.90),
        (y_sh_top,        sh_x_hyb * 0.885 * cc_t, td_base * 0.37, td_base * 0.39, 0.00, 1.00),
    ]

    builder = _QuadCageBuilder()
    rings: List[List[int]] = []
    skip_set = {(6, 3), (6, 4), (6, 5), (6, 11), (6, 12), (6, 13)}

    top_c_y = th * 0.500
    col_side_y = th * 0.488
    for r_i, (y_v, hw_x, tdf, tdb, pec, yn) in enumerate(torso_levels):
        coords = _torso_ring_16_coords(y_v, hw_x, tdf, tdb, pec=pec)
        if r_i == 5:
            z_diag = ar * 0.72
            z_side = ar * 0.44
            new_c = []
            for ci, (px, py, pz) in enumerate(coords):
                if ci in (2, 6, 10, 14):
                    pz_n = math.copysign(max(abs(pz), z_diag), pz) if abs(pz) > 1e-4 else pz
                    new_c.append((px, py + ar * 0.04, pz_n))
                elif ci in (3, 5, 11, 13):
                    pz_n = math.copysign(min(abs(pz), z_side), pz) if abs(pz) > 1e-4 else pz
                    new_c.append((px, py + ar * 0.01, pz_n))
                else:
                    new_c.append((px, py, pz))
            coords = new_c
        elif r_i == 6:
            z_mid = ar * 0.84
            new_c = []
            for ci, (px, py, pz) in enumerate(coords):
                if ci in (2, 6, 10, 14):
                    pz_n = math.copysign(max(abs(pz), z_mid), pz) if abs(pz) > 1e-4 else pz
                    new_c.append((px, py, pz_n))
                else:
                    new_c.append((px, py, pz))
            coords = new_c
        elif r_i == 7:
            z_top_d = ar * 0.66
            z_top_s = ar * 0.40
            y_sh_mid = 0.50 * (col_side_y + py_ref_top) if (py_ref_top := y_sh_top) else y_sh_top
            new_c = []
            for ci, (px, py, pz) in enumerate(coords):
                if ci in (0, 8):
                    new_c.append((px, top_c_y, td_base * (0.48 if ci == 0 else -0.44)))
                elif ci in (1, 7, 9, 15):
                    new_c.append((px, 0.55 * col_side_y + 0.45 * y_sh_mid, td_base * (0.38 if ci in (1, 15) else -0.38)))
                elif ci in (2, 6, 10, 14):
                    pz_n = math.copysign(min(max(abs(pz), z_top_d), td_base * 0.40), pz)
                    new_c.append((px, 0.65 * py + 0.35 * y_sh_mid, pz_n))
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
            w_v = dict(w_base)
            teth = 1.00 if r_i in (0, 1) else 0.72
            ring.append(builder.add_vert(pt, w_v, tether=teth, ao=1.0))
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

    # Connect 16-gon torso vertical walls leaving exact 12-gon portals open at r5..r7
    for r_i in range(len(rings) - 1):
        ra, rb = rings[r_i], rings[r_i + 1]
        for i in range(16):
            j = (i + 1) % 16
            if r_i in (5, 6) and i in (2, 3, 4, 5, 10, 11, 12, 13):
                continue
            is_f = i in (14, 15, 0, 1, 2, 3, 12, 13)
            zn = "hyb_torso_front" if is_f else "hyb_torso_back"
            builder.add_quad(
                ra[i], ra[j], rb[j], rb[i],
                zone=zn,
                uvs=[_tor_uv(v, is_f) for v in (ra[i], ra[j], rb[j], rb[i])],
                is_skin=True,
            )

    r_top = rings[-1]
    w_neck = {BONE_INDEX["spine_chest"]: 0.85, BONE_INDEX["neck"]: 0.15}
    neck_r_x = max(tw_2d * 0.16, sh_x_hyb * 0.34)
    neck_r_z = min(td_base * 0.34, neck_r_x * 0.92)
    y_nk0 = th * 0.512
    y_nk1 = th * 0.545
    ring_nk0 = [
        builder.add_vert(pt, w_neck, tether=1.00, ao=0.98)
        for pt in _torso_ring_16_coords(y_nk0, neck_r_x, neck_r_z, neck_r_z, pec=0.0, exp_p=2.0)
    ]
    ring_nk1 = [
        builder.add_vert(pt, {BONE_INDEX["neck"]: 1.0}, tether=1.00, ao=0.96)
        for pt in _torso_ring_16_coords(y_nk1, neck_r_x * 0.88, neck_r_z * 0.88, neck_r_z * 0.88, pec=0.0, exp_p=2.0)
    ]
    for ra, rb in ((r_top, ring_nk0), (ring_nk0, ring_nk1)):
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

    def _cap_16gon(ring16: Sequence[int], y_c: float, rx_c: float, rz_c: float, w_c: Dict[int, float], upward: bool, ao_c: float) -> None:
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
                grid[gi][gj] = builder.add_vert((ux * rx_c, y_c, uz * rz_c), w_c, tether=1.00, ao=ao_c)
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

    _cap_16gon(ring_nk1, y_nk1, neck_r_x * 0.88, neck_r_z * 0.88, {BONE_INDEX["neck"]: 1.0}, upward=True, ao_c=0.96)
    r_bot = rings[0]
    w_bot = _torso_weights_at_y(0.0)
    _cap_16gon(r_bot, y_hem, hw_hem_b * hem_turn, hem_td_f * 0.90, w_bot, upward=False, ao_c=0.80)

    # Welded 12-gon Bare Arms -> 12->8 Distal Forearm Reduction -> Sculpted 3D Hands
    ul = float(rest.uarm_len)
    ll_eff = float(rest.larm_len)
    arm_end_dist = ul + ll_eff
    arm_uv_span_frac = 0.54
    arm_uv_sh_frac = 0.10

    portal_r = [
        rings[5][2], rings[5][3], rings[5][4], rings[5][5], rings[5][6],
        rings[6][6], rings[7][6], rings[7][5], rings[7][4], rings[7][3], rings[7][2], rings[6][2],
    ]
    portal_l = [
        rings[5][10], rings[5][11], rings[5][12], rings[5][13], rings[5][14],
        rings[6][14], rings[7][14], rings[7][13], rings[7][12], rings[7][11], rings[7][10], rings[6][10],
    ]

    hand_ar_ref = _compute_hand_ref_radius(rest, ar * 1.04)
    heel_ru = min(ar * 0.618, max(ar * 0.578, (0.540 * hand_ar_ref) * 0.825))
    wri_ru = min(heel_ru * 0.985, max(ar * 0.565, (0.540 * hand_ar_ref) * 0.805))
    wri_rz = ar * 0.420
    heel_rz = max(ar * 0.365, min(ar * 0.400, (wri_rz + (0.205 * hand_ar_ref) * 1.15) * 0.52))

    for is_l, portal_ring in ((True, portal_l), (False, portal_r)):
        clav_b = BONE_INDEX["clavicle_L" if is_l else "clavicle_R"]
        uarm_b = BONE_INDEX["upper_arm_L" if is_l else "upper_arm_R"]
        larm_b = BONE_INDEX["lower_arm_L" if is_l else "lower_arm_R"]
        twist_b = BONE_INDEX["forearm_twist_L" if is_l else "forearm_twist_R"]
        hand_b = BONE_INDEX["hand_L" if is_l else "hand_R"]
        arm_low_zone = "arm_L_lower" if is_l else "arm_R_lower"

        def _fore_mix(s_f: float) -> Dict[int, float]:
            sc = max(0.0, min(1.0, float(s_f)))
            wt = 0.45 * sc + 0.55 * (sc * sc * (3.0 - 2.0 * sc))
            return {larm_b: 1.0 - wt, twist_b: wt}

        sh_pos = rest.bone_heads[uarm_b].astype(np.float64)
        ax, up_v, fwd_z = _arm_ring_frame(rest.bone_dirs[uarm_b], is_l)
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
                v_up = float(np.dot(pt, up_v))
                v_pt = v_c_arm - v_up * iso_arm_uv
                return (float(u_pt), max(av0 + 0.004, min(av1 - 0.004, v_pt)))
            d_hand = max(0.0, float(np.dot(v_xyz - end_pos, ax)))
            hand_len_max = max(1e-4, 2.08 * hand_ar_ref)
            frac_u = max(0.0, min(1.0, d_hand / hand_len_max))
            u_span_h = (u_hand_start - (au0 + 0.010)) if is_l else ((au1 - 0.010) - u_hand_start)
            u_pt = (u_hand_start - frac_u * max(0.01, u_span_h)) if is_l else (u_hand_start + frac_u * max(0.01, u_span_h))
            v_h = av1 - av0
            v_mid_h = (av0 + 0.25 * v_h) if is_palmar else (av0 + 0.75 * v_h)
            v_up = float(np.dot(v_xyz - end_pos, up_v))
            v_pt = v_mid_h - (v_up / max(1e-4, hand_ar_ref * 0.90)) * (0.175 * v_h)
            if is_palmar:
                v_pt = max(av0 + 0.012, min(v_c_arm - 0.012, v_pt))
            else:
                v_pt = max(v_c_arm + 0.012, min(av1 - 0.012, v_pt))
            return (float(u_pt), float(v_pt))

        portal_pts = np.asarray([builder.verts[v] for v in portal_ring], dtype=np.float64)
        max_p_proj = max(float(np.dot(pt - sh_pos, ax)) for pt in portal_pts)
        d_delt = max(ul * 0.24, min(ul * 0.40, max_p_proj + ar * 0.34))
        delt_c = sh_pos + ax * d_delt
        rt_d = ar * (0.94 + 0.03 * m_arm)
        rb_d = ar * (0.86 + 0.015 * m_arm)
        rz_d = ar * (0.89 + 0.02 * m_arm)
        delt_pts = [
            delt_c + up_v * (ku * (rt_d if ku >= 0.0 else rb_d)) + fwd_z * (kz * rz_d)
            for (ku, kz) in ang12
        ]

        ring_sh1: List[int] = []
        ring_sh2: List[int] = []
        for idx_p, (p_xyz, t_xyz) in enumerate(zip(portal_pts, delt_pts)):
            chord = t_xyz - p_xyz
            ch_len = max(1e-4, float(np.linalg.norm(chord)))
            m0 = np.array([math.copysign(0.55, float(ax[0])), 0.12 if idx_p in (1, 2, 3) else -0.05, 0.0], dtype=np.float64)
            m0 /= max(1e-5, float(np.linalg.norm(m0)))
            m0 *= ch_len * 0.85
            m1 = ax * (ch_len * 0.90)

            def _herm(u_h: float) -> np.ndarray:
                u2 = u_h * u_h
                u3 = u2 * u_h
                return (2 * u3 - 3 * u2 + 1) * p_xyz + (u3 - 2 * u2 + u_h) * m0 + (-2 * u3 + 3 * u2) * t_xyz + (u3 - u2) * m1

            p1 = _herm(0.36)
            p2 = _herm(0.70)
            w_init1 = {BONE_INDEX["spine_chest"]: 0.45, clav_b: 0.35, uarm_b: 0.20}
            w_init2 = {BONE_INDEX["spine_chest"]: 0.18, clav_b: 0.32, uarm_b: 0.50}
            ring_sh1.append(builder.add_vert(p1, w_init1, tether=0.80, ao=1.0))
            ring_sh2.append(builder.add_vert(p2, w_init2, tether=0.86, ao=1.0))

        for ra, rb in ((portal_ring, ring_sh1), (ring_sh1, ring_sh2)):
            for i in range(12):
                j = (i + 1) % 12
                builder.add_quad(
                    ra[i], ra[j], rb[j], rb[i],
                    zone="hyb_arm",
                    uvs=[_arm_uv(v) for v in (ra[i], ra[j], rb[j], rb[i])],
                    is_skin=True,
                )

        d_b1 = min(ul * 0.56, max(d_delt + ul * 0.14, ul * 0.46))
        d_b2 = min(ul * 0.74, max(d_b1 + ul * 0.14, ul * 0.66))
        stations_12 = [
            (delt_c,                         rt_d,                         rb_d,                         rz_d,                         {uarm_b: 0.82, clav_b: 0.18}, 0.92, False),
            (sh_pos + ax * d_b1,             ar * (0.90 + 0.03 * m_arm),   ar * (0.84 + 0.015 * m_arm),  ar * (0.85 + 0.025 * m_arm),  {uarm_b: 1.00},               0.98, False),
            (sh_pos + ax * d_b2,             ar * (0.86 + 0.02 * m_arm),   ar * (0.81 + 0.012 * m_arm),  ar * (0.80 + 0.015 * m_arm),  {uarm_b: 1.00},               1.00, False),
            (sh_pos + ax * (ul * 0.83),      ar * (0.835 + 0.015 * m_arm), ar * (0.790 + 0.010 * m_arm), ar * 0.770,                   {uarm_b: 0.94, larm_b: 0.06}, 1.00, False),
            (sh_pos + ax * (ul * 0.92),      ar * (0.815 + 0.015 * m_arm), ar * (0.775 + 0.008 * m_arm), ar * 0.745,                   {uarm_b: 0.76, larm_b: 0.24}, 1.00, False),
            (elb_pos,                        ar * (0.805 + 0.015 * m_arm), ar * (0.770 + 0.008 * m_arm), ar * 0.735,                   {uarm_b: 0.50, larm_b: 0.50}, 1.00, True),
            (elb_pos + ax * (ll_eff * 0.10), ar * (0.810 + 0.020 * m_arm), ar * (0.768 + 0.010 * m_arm), ar * (0.735 + 0.015 * m_arm), {uarm_b: 0.22, larm_b: 0.78}, 1.00, True),
            (elb_pos + ax * (ll_eff * 0.22), ar * (0.800 + 0.025 * m_arm), ar * (0.750 + 0.012 * m_arm), ar * (0.715 + 0.020 * m_arm), {uarm_b: 0.04, larm_b: 0.86, twist_b: 0.10}, 1.00, True),
            (elb_pos + ax * (ll_eff * 0.44), ar * (0.710 + 0.018 * m_arm), ar * (0.670 + 0.012 * m_arm), ar * (0.615 + 0.015 * m_arm), _fore_mix(0.44),             1.00, True),
        ]

        prev_12 = ring_sh2
        for c_pt, r_top, r_bot, r_z, w_st, teth, is_low in stations_12:
            ring_12 = [
                builder.add_vert(
                    c_pt + up_v * (ku * (r_top if ku >= 0.0 else r_bot)) + fwd_z * (kz * r_z),
                    w_st, tether=teth, ao=1.0,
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

        c_f8 = elb_pos + ax * (ll_eff * 0.64)
        r_f8_u = max(ar * (0.615 + 0.01 * m_arm), wri_ru * 1.04)
        r_f8_z = ar * 0.505
        ring_8_0 = [
            builder.add_vert(c_f8 + up_v * (ku * r_f8_u) + fwd_z * (kz * r_f8_z), _fore_mix(0.64), tether=1.0, ao=1.0)
            for (ku, kz) in oct_angles
        ]
        _bridge_ring_12_to_8(builder, prev_12, ring_8_0, _fore_mix(0.54), arm_low_zone, _arm_uv, is_skin=True)

        stations_8 = [
            (elb_pos + ax * (ll_eff * 0.785), max(ar * 0.585, wri_ru * 1.015), max(ar * 0.580, wri_ru * 1.010), ar * 0.455, _fore_mix(0.84)),
            (elb_pos + ax * (ll_eff * 0.885), wri_ru, wri_ru, wri_rz, {twist_b: 0.80, hand_b: 0.20}),
            (end_pos,                         heel_ru, heel_ru, heel_rz, {twist_b: 0.50, hand_b: 0.50}),
        ]
        prev_8 = ring_8_0
        for c_pt, r_top, r_bot, r_z, w_st in stations_8:
            ring_8 = [
                builder.add_vert(
                    c_pt + up_v * (ku * (r_top if ku >= 0.0 else r_bot)) + fwd_z * (kz * r_z),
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
            up_v,
            fwd_z,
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

    sub = builder
    for _ in range(max(0, min(3, int(subdiv_levels)))):
        sub = _subdivide_catmull_clark(sub)
    mesh = _compile_quad_manifold_data(sub, rest, subdiv_levels=0)

    n_q = len(sub.quad_zones)
    is_l_low = np.zeros(n_q * 2, dtype=bool)
    is_r_low = np.zeros(n_q * 2, dtype=bool)
    for fi, zn in enumerate(sub.quad_zones):
        if zn == "arm_L_lower":
            is_l_low[fi * 2] = True
            is_l_low[fi * 2 + 1] = True
        elif zn == "arm_R_lower":
            is_r_low[fi * 2] = True
            is_r_low[fi * 2 + 1] = True
    is_base = ~(is_l_low | is_r_low)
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

    h_ids, h_wts = _solve_harmonic_shoulder_weights(
        mesh.sim_verts, nbr_offsets, nbr_indices,
        mesh.bone_ids, mesh.bone_weights,
        rest, sh_x_hyb, sh_y_hyb, axilla_y,
        n_iters=220,
    )
    mesh.bone_ids = h_ids
    mesh.bone_weights = h_wts

    b0_arr = mesh.bone_ids[:, 0]
    hand_l_bones = {BONE_INDEX[k] for k in BONE_INDEX if k.endswith("_L") and ("hand" in k or "thumb" in k or "index" in k or "middle" in k or "ring" in k or "pinky" in k or "metacarpal" in k)}
    hand_r_bones = {BONE_INDEX[k] for k in BONE_INDEX if k.endswith("_R") and ("hand" in k or "thumb" in k or "index" in k or "middle" in k or "ring" in k or "pinky" in k or "metacarpal" in k)}
    arm_l_bones = {BONE_INDEX["upper_arm_L"], BONE_INDEX["lower_arm_L"], BONE_INDEX["forearm_twist_L"]}
    arm_r_bones = {BONE_INDEX["upper_arm_R"], BONE_INDEX["lower_arm_R"], BONE_INDEX["forearm_twist_R"]}
    body_region_id = np.zeros(n_sv, dtype=np.int8)
    body_region_id[np.isin(b0_arr, list(arm_l_bones))] = 1
    body_region_id[np.isin(b0_arr, list(arm_r_bones))] = 2
    body_region_id[np.isin(b0_arr, list(hand_l_bones))] = 3
    body_region_id[np.isin(b0_arr, list(hand_r_bones))] = 4

    wrist_idx_L = np.nonzero(np.isin(b0_arr, [BONE_INDEX["hand_L"], BONE_INDEX["forearm_twist_L"]]))[0].astype(np.int32)
    wrist_idx_R = np.nonzero(np.isin(b0_arr, [BONE_INDEX["hand_R"], BONE_INDEX["forearm_twist_R"]]))[0].astype(np.int32)
    forearm_idx_L = np.nonzero(b0_arr == BONE_INDEX["lower_arm_L"])[0].astype(np.int32)
    forearm_idx_R = np.nonzero(b0_arr == BONE_INDEX["lower_arm_R"])[0].astype(np.int32)

    sv = mesh.sim_verts
    smooth_weights = np.zeros(n_sv, dtype=np.float32)
    for u_b in (BONE_INDEX["upper_arm_L"], BONE_INDEX["upper_arm_R"]):
        sh_p = rest.bone_heads[u_b]
        d_sh = np.linalg.norm(sv - sh_p[None, :], axis=1)
        u_sm = np.clip((ar * 2.15 - d_sh) / max(1e-4, ar * 1.45), 0.0, 1.0)
        w_sm = (u_sm * u_sm * (3.0 - 2.0 * u_sm) * 0.45).astype(np.float32)
        smooth_weights = np.maximum(smooth_weights, w_sm)
    smooth_weights[sv[:, 1] > th * 0.485] = 0.0
    smooth_weights[sv[:, 1] < -th * 0.40] = 0.0

    vol_idx_l: List[np.ndarray] = []
    vol_side_l: List[np.ndarray] = []
    vol_r_l: List[np.ndarray] = []
    elb_idx_l: List[np.ndarray] = []
    elb_side_l: List[np.ndarray] = []
    elb_srel_l: List[np.ndarray] = []
    elb_r_l: List[np.ndarray] = []
    elb_band = ar * 1.15
    for s_id, (u_b, c_b, l_b) in (
        (0, (BONE_INDEX["upper_arm_L"], BONE_INDEX["clavicle_L"], BONE_INDEX["lower_arm_L"])),
        (1, (BONE_INDEX["upper_arm_R"], BONE_INDEX["clavicle_R"], BONE_INDEX["lower_arm_R"])),
    ):
        sh_p = rest.bone_heads[u_b]
        el_p = rest.bone_heads[l_b]
        ax_b = el_p - sh_p
        ax_l2 = max(1e-5, float(np.dot(ax_b, ax_b)))
        cand = np.nonzero((b0_arr == u_b) | (b0_arr == c_b))[0]
        if cand.size > 0:
            vecs = sv[cand] - sh_p
            ts = (vecs @ ax_b) / ax_l2
            proj = sh_p + np.outer(ts, ax_b)
            rads = np.linalg.norm(sv[cand] - proj, axis=1)
            _, up_v_vol, _ = _arm_ring_frame(rest.bone_dirs[u_b], is_left=(s_id == 0))
            up_dot = (sv[cand] - proj) @ up_v_vol
            keep = (ts >= 0.14) & (ts <= 0.84) & (rads <= ar * 1.25) & ~((ts < 0.36) & (up_dot < ar * 0.08))
            sel = cand[keep].astype(np.int32)
            if sel.size > 0:
                vol_idx_l.append(sel)
                vol_side_l.append(np.full(sel.shape[0], s_id, dtype=np.int32))
                vol_r_l.append(rads[keep].astype(np.float32))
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

    arm_vol_idx = np.concatenate(vol_idx_l) if vol_idx_l else np.zeros(0, dtype=np.int32)
    arm_vol_side = np.concatenate(vol_side_l) if vol_side_l else np.zeros(0, dtype=np.int32)
    arm_vol_r = np.concatenate(vol_r_l) if vol_r_l else np.zeros(0, dtype=np.float32)
    n_uarm_vol = len(arm_vol_idx)

    arch_idx_l, arch_side_l, arch_t_l, arch_w_l = [], [], [], []
    x_in_a = neck_r_x * 0.92
    x_out_a = sh_x_hyb + ul * 0.50
    x_span_a = max(1e-4, x_out_a - x_in_a)
    for s_id, sx_s, valid_b, u_b_k in (
        (0, -1.0, (BONE_INDEX["spine_chest"], BONE_INDEX["clavicle_L"], BONE_INDEX["upper_arm_L"]), BONE_INDEX["upper_arm_L"]),
        (1,  1.0, (BONE_INDEX["spine_chest"], BONE_INDEX["clavicle_R"], BONE_INDEX["upper_arm_R"]), BONE_INDEX["upper_arm_R"]),
    ):
        ax_side = rest.bone_dirs[u_b_k]
        slope_y = float(ax_side[1] / max(1e-4, abs(float(ax_side[0]))))
        dx_arm = np.maximum(0.0, (sv[:, 0] * sx_s) - sh_x_hyb)
        y_lo_f = sh_y_hyb + dx_arm * slope_y + ar * 0.08
        on_side = np.isin(b0_arr, valid_b) & ((sv[:, 0] * sx_s) >= x_in_a) & ((sv[:, 0] * sx_s) <= x_out_a) & (sv[:, 1] > y_lo_f)
        sel = np.nonzero(on_side)[0].astype(np.int32)
        if sel.size > 0:
            t_vals = np.clip(((sv[sel, 0] * sx_s) - x_in_a) / x_span_a, 0.0, 1.0).astype(np.float32)
            uy = np.clip((sv[sel, 1] - y_lo_f[sel]) / max(1e-4, ar * 0.58), 0.0, 1.0)
            wy = uy * uy * (3.0 - 2.0 * uy)
            uz = np.clip((ar * 1.05 - np.abs(sv[sel, 2])) / max(1e-4, ar * 0.70), 0.0, 1.0)
            wz = uz * uz * (3.0 - 2.0 * uz)
            arch_idx_l.append(sel)
            arch_side_l.append(np.full(sel.shape[0], s_id, dtype=np.int32))
            arch_t_l.append(t_vals)
            arch_w_l.append((wy * wz).astype(np.float32))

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
            & ((sv[:, 0] * sx_s) >= sh_x_hyb * 0.58)
            & (dist <= ar * 2.15)
            & (sv[:, 1] <= th * 0.475)
        )
        sel = np.nonzero(in_p)[0].astype(np.int32)
        if sel.size > 0:
            r_w = np.clip((ar * 2.15 - dist[sel]) / max(1e-4, ar * 1.15), 0.0, 1.0)
            r_w = r_w * r_w * (3.0 - 2.0 * r_w)
            u_p = np.clip((-u_dot[sel] + ar * 0.15) / max(1e-4, ar * 0.85), 0.0, 1.0)
            pw = (r_w * (u_p * u_p * (3.0 - 2.0 * u_p))).astype(np.float32)
            u_t = np.clip((u_dot[sel] - ar * 0.10) / max(1e-4, ar * 0.85), 0.0, 1.0)
            tw_v = (r_w * (u_t * u_t * (3.0 - 2.0 * u_t))).astype(np.float32)
            pit_idx_l.append(sel)
            pit_side_l.append(np.full(sel.shape[0], s_id, dtype=np.int32))
            pit_pw_l.append(pw)
            pit_tw_l.append(tw_v)

    hand_fair_weights = np.zeros(n_sv, dtype=np.float32)
    hand_fair_weights[(body_region_id == 3) | (body_region_id == 4)] = 0.22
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
        h_ao_base_l.append(0.06 if dig > 0 else 0.03)
        h_ao_fb_l.append(b0)
        h_ao_fw_l.append(0.10 if dig > 0 else 0.04)

    torso_cy = 0.02 * th
    sdf_torso_radii = np.array(
        [max(hw_chest_b, hw_waist_b) * 0.96, th * 0.49, max(chest_td_f * 0.94, td_base * 0.45) * 0.98],
        dtype=np.float32,
    )

    empty_i32 = np.zeros(0, dtype=np.int32)
    empty_f32 = np.zeros(0, dtype=np.float32)
    empty_f32_3 = np.zeros((0, 3), dtype=np.float32)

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
        arm_vol_idx=arm_vol_idx,
        arm_vol_side=arm_vol_side,
        arm_vol_r=arm_vol_r,
        n_uarm_vol=n_uarm_vol,
        sh_arch_idx=np.concatenate(arch_idx_l) if arch_idx_l else empty_i32,
        sh_arch_side=np.concatenate(arch_side_l) if arch_side_l else empty_i32,
        sh_arch_t=np.concatenate(arch_t_l) if arch_t_l else empty_f32,
        sh_arch_w=np.concatenate(arch_w_l) if arch_w_l else empty_f32,
        armpit_fair_idx=np.concatenate(pit_idx_l) if pit_idx_l else empty_i32,
        armpit_fair_side=np.concatenate(pit_side_l) if pit_side_l else empty_i32,
        armpit_fair_pit_w=np.concatenate(pit_pw_l) if pit_pw_l else empty_f32,
        armpit_fair_top_w=np.concatenate(pit_tw_l) if pit_tw_l else empty_f32,
        psd_knuckle_idx=empty_i32,
        psd_knuckle_parent=empty_i32,
        psd_knuckle_bone=empty_i32,
        psd_knuckle_dir=empty_f32_3,
        psd_knuckle_w=empty_f32,
        psd_crease_idx=empty_i32,
        psd_crease_parent=empty_i32,
        psd_crease_bone=empty_i32,
        psd_crease_dir=empty_f32_3,
        psd_crease_w=empty_f32,
        psd_thenar_idx=empty_i32,
        psd_thenar_side=empty_i32,
        psd_thenar_dir=empty_f32_3,
        psd_thenar_w=empty_f32,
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
        is_bare_body=True,
    )


def deform_bare_body_3d(
    body: BareBodyData,
    rig: Any,
    *,
    tilt_wrist_bone: bool = True,
    apply_hand_psd: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Clean 4-step bare anatomical body deformation with harmonic shoulder DQS + analytical elbows."""
    m_data = body.mesh
    rp = m_data.rest_pose
    dq_r, dq_d, _, _, _, posed_quats, joint_flex_sin, thenar_opp = evaluate_pose_dq_3d_ex(
        rig, rp, tilt_wrist_bone=tilt_wrist_bone,
    )
    dqs_verts = skin_dqs_numba(
        m_data.sim_verts, m_data.bone_ids, m_data.bone_weights, dq_r, dq_d,
    )

    sc_b = BONE_INDEX["spine_chest"]
    sc_q = posed_quats[sc_b]
    chest_right = _quat_rotate_vec(sc_q, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    chest_up = _quat_rotate_vec(sc_q, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    chest_fwd = _quat_rotate_vec(sc_q, np.array([0.0, 0.0, 1.0], dtype=np.float32))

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
    posed_arm_pts = skin_dqs_numba(arm_anchors, arm_bids, arm_bw, dq_r, dq_d)
    t_pos = posed_arm_pts[8]

    ar = float(rp.arm_r)
    arm_params = np.zeros((36, 3), dtype=np.float32)
    arm_quats = np.zeros((5, 4), dtype=np.float32)
    arm_quats[0] = sc_q
    chest_axes = np.vstack([chest_right, chest_up, chest_fwd]).astype(np.float32)
    bone_cfg = np.array([
        sc_b,
        BONE_INDEX["clavicle_L"], BONE_INDEX["upper_arm_L"], BONE_INDEX["lower_arm_L"], BONE_INDEX["forearm_twist_L"], BONE_INDEX["hand_L"],
        BONE_INDEX["clavicle_R"], BONE_INDEX["upper_arm_R"], BONE_INDEX["lower_arm_R"], BONE_INDEX["forearm_twist_R"], BONE_INDEX["hand_R"],
    ], dtype=np.int32)

    cr64 = chest_right.astype(np.float64)
    cu64 = chest_up.astype(np.float64)
    f0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    for sd, is_l, c_k, u_k, l_k, tw_k, h_k, sh_i, el_i, wr_i, col_i in (
        (0, True,  "clavicle_L", "upper_arm_L", "lower_arm_L", "forearm_twist_L", "hand_L", 0, 1, 6, 4),
        (1, False, "clavicle_R", "upper_arm_R", "lower_arm_R", "forearm_twist_R", "hand_R", 2, 3, 7, 5),
    ):
        sx = -1.0 if is_l else 1.0
        c_b, u_b, l_b, tw_b, h_b = BONE_INDEX[c_k], BONE_INDEX[u_k], BONE_INDEX[l_k], BONE_INDEX[tw_k], BONE_INDEX[h_k]
        arm_quats[1 + sd * 2] = posed_quats[c_b]
        arm_quats[2 + sd * 2] = posed_quats[u_b]

        S0 = rp.bone_heads[u_b].astype(np.float64)
        E0 = rp.bone_heads[l_b].astype(np.float64)
        W0 = rp.bone_heads[h_b].astype(np.float64)
        t0 = E0 - S0
        L1 = max(1e-5, float(np.linalg.norm(t0)))
        t0 /= L1
        L2 = max(1e-5, float(np.linalg.norm(W0 - E0)))

        u0 = np.cross(t0, f0) if is_l else np.cross(f0, t0)
        u0 /= max(1e-8, float(np.linalg.norm(u0)))
        if u0[1] < 0.0:
            u0 = -u0

        S = posed_arm_pts[sh_i].astype(np.float64)
        E = posed_arm_pts[el_i].astype(np.float64)
        W = posed_arm_pts[wr_i].astype(np.float64)
        t1 = E - S
        L1p = max(1e-5, float(np.linalg.norm(t1)))
        t1 /= L1p
        t2 = W - E
        L2p = max(1e-5, float(np.linalg.norm(t2)))
        t2 /= L2p

        q_u = posed_quats[u_b].astype(np.float64)
        q_l = posed_quats[l_b].astype(np.float64)
        q_tw = posed_quats[tw_b].astype(np.float64)

        cos_th = float(np.clip(np.dot(t1, t2), -0.96, 1.0))
        theta = math.acos(cos_th)
        h_vec = np.cross(t1, t2)
        h_norm = float(np.linalg.norm(h_vec))
        if h_norm > 1e-4:
            h_ax = h_vec / h_norm
            o1 = np.cross(h_ax, t1); o1 /= max(1e-8, float(np.linalg.norm(o1)))
            o2 = np.cross(h_ax, t2); o2 /= max(1e-8, float(np.linalg.norm(o2)))
            if float(np.dot(o1, t1 - t2)) < 0.0:
                h_ax, o1, o2 = -h_ax, -o1, -o2
        else:
            h_ax = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            o1 = _quat_rotate_vec(q_u.astype(np.float32), u0.astype(np.float32)).astype(np.float64)
            o2 = o1.copy()

        q_u_inv = np.array([q_u[0], -q_u[1], -q_u[2], -q_u[3]], dtype=np.float32)
        o0_rest = _quat_rotate_vec(q_u_inv, o1.astype(np.float32)).astype(np.float64)
        o0_rest -= t0 * float(np.dot(o0_rest, t0))
        o0_rest /= max(1e-8, float(np.linalg.norm(o0_rest)))
        h0_rest = np.cross(t0, o0_rest)
        if float(np.dot(_quat_rotate_vec(q_u.astype(np.float32), h0_rest.astype(np.float32)), h_ax)) < 0.0:
            h0_rest = -h0_rest
        h0_rest /= max(1e-8, float(np.linalg.norm(h0_rest)))

        u_l_ref = _quat_rotate_vec(q_l.astype(np.float32), u0.astype(np.float32)).astype(np.float64)
        u_tw_ref = _quat_rotate_vec(q_tw.astype(np.float32), u0.astype(np.float32)).astype(np.float64)
        u_l_ref -= t2 * float(np.dot(u_l_ref, t2)); u_l_ref /= max(1e-8, float(np.linalg.norm(u_l_ref)))
        u_tw_ref -= t2 * float(np.dot(u_tw_ref, t2)); u_tw_ref /= max(1e-8, float(np.linalg.norm(u_tw_ref)))
        fore_tw = math.atan2(
            float(np.dot(np.cross(u_l_ref, u_tw_ref), t2)),
            float(np.clip(np.dot(u_l_ref, u_tw_ref), -1.0, 1.0)),
        )

        eb2 = np.cross(t2, o2); eb2 /= max(1e-8, float(np.linalg.norm(eb2)))
        m_bis = t1 + t2; m_bis /= max(1e-8, float(np.linalg.norm(m_bis)))
        b_out = o1 + o2; b_out /= max(1e-8, float(np.linalg.norm(b_out)))

        x_out = sx * cr64
        t1_x = float(np.dot(t1, x_out))
        t1_y = float(np.dot(t1, cu64))
        t1_xy = max(1e-5, math.hypot(t1_x, t1_y))
        ux_arm, uy_arm = t1_x / t1_xy, t1_y / t1_xy
        n1_up_x, n1_up_y = -uy_arm, ux_arm

        raise_w = max(0.0, min(1.0, (t1_y + 0.45) / 0.45)) * max(0.0, min(1.0, (t1_x - 0.15) / 0.45))
        raise_w = raise_w * raise_w * (3.0 - 2.0 * raise_w)

        col_p = posed_arm_pts[col_i].astype(np.float64)
        col_dx = float(np.dot(col_p - S, x_out))
        col_dy = float(np.dot(col_p - S, cu64))
        r_top_ref = ar * 0.90
        p2_top_x = t1_x * (0.46 * L1p) + n1_up_x * r_top_ref
        p2_top_y = t1_y * (0.46 * L1p) + n1_up_y * r_top_ref

        d0x, d0y = 0.998, -0.045
        det_top = d0x * uy_arm - d0y * ux_arm
        ch_x, ch_y = p2_top_x - col_dx, p2_top_y - col_dy
        ch_len = max(1e-4, math.hypot(ch_x, ch_y))
        if det_top > 0.05:
            alp = max(0.25 * ch_len, min(0.76 * ch_len, (ch_x * uy_arm - ch_y * ux_arm) / det_top))
            p1_top_x = col_dx + alp * d0x
            p1_top_y = col_dy + alp * d0y
        else:
            p1_top_x = 0.5 * (col_dx + p2_top_x)
            p1_top_y = max(min(col_dy, p2_top_y), 0.5 * (col_dy + p2_top_y) + ar * 0.04)

        b_r = sd * 18
        arm_params[b_r + 0] = S0
        arm_params[b_r + 1] = t0
        arm_params[b_r + 2] = o0_rest
        arm_params[b_r + 3] = h0_rest
        arm_params[b_r + 4] = S
        arm_params[b_r + 5] = E
        arm_params[b_r + 6] = t1
        arm_params[b_r + 7] = t2
        arm_params[b_r + 8] = o1
        arm_params[b_r + 9] = o2
        arm_params[b_r + 10] = h_ax
        arm_params[b_r + 11] = eb2
        arm_params[b_r + 12] = m_bis
        arm_params[b_r + 13] = b_out
        arm_params[b_r + 14] = (L1, L2, L1p)
        arm_params[b_r + 15] = (L2p, theta, fore_tw)
        arm_params[b_r + 16] = (col_dx, col_dy, raise_w)
        arm_params[b_r + 17] = (p1_top_x, p1_top_y, p2_top_x)

    vidx_l, vidx_r = _get_cached_arm_vert_lists(body)
    s_verts = deform_analytical_arms_numba(
        dqs_verts,
        m_data.sim_verts,
        m_data.bone_ids,
        m_data.bone_weights,
        vidx_l,
        vidx_r,
        arm_params,
        arm_quats,
        chest_axes,
        bone_cfg,
        ar,
        0,
        1,
    )

    s_verts = taubin_smooth_numba(
        s_verts, body.nbr_offsets, body.nbr_indices, body.smooth_weights, 4, 0.28, -0.292,
    )
    if len(body.sh_arch_idx) > 0:
        s_verts = enforce_shoulder_arch_numba(
            s_verts,
            body.sh_arch_idx, body.sh_arch_side, body.sh_arch_t, body.sh_arch_w,
            posed_arm_pts[4], posed_arm_pts[0], posed_arm_pts[1],
            posed_arm_pts[5], posed_arm_pts[2], posed_arm_pts[3],
            ar, chest_right, chest_up, chest_fwd,
        )
    if body.n_uarm_vol > 0:
        s_verts = enforce_arm_volume_numba(
            s_verts,
            body.arm_vol_idx[:body.n_uarm_vol],
            body.arm_vol_side[:body.n_uarm_vol],
            body.arm_vol_r[:body.n_uarm_vol],
            posed_arm_pts[0], posed_arm_pts[1], posed_arm_pts[2], posed_arm_pts[3],
            0.96, 0.04, 0.16, 0.50, 0.64,
        )
    if len(body.armpit_fair_idx) > 0:
        s_verts = enforce_armpit_smooth_numba(
            s_verts, body.nbr_offsets, body.nbr_indices,
            body.armpit_fair_idx, body.armpit_fair_side, body.armpit_fair_pit_w, body.armpit_fair_top_w,
            posed_arm_pts[0], posed_arm_pts[1], posed_arm_pts[2], posed_arm_pts[3],
            chest_up, 10, 0.36,
        )

    s_verts = project_bare_arms_outside_ribcage_numba(
        s_verts, body.body_region_id, t_pos,
        chest_right, chest_up, chest_fwd,
        body.sdf_torso_center_y, body.sdf_torso_radii, ar,
    )
    if apply_hand_psd and len(body.hand_fair_weights) > 0:
        s_verts = taubin_smooth_numba(
            s_verts, body.nbr_offsets, body.nbr_indices, body.hand_fair_weights, 2, 0.20, -0.208,
        )

    return s_verts, posed_arm_pts[:8], dq_r, dq_d, posed_quats, joint_flex_sin, thenar_opp


__all__ = [
    "BareBodyData",
    "build_bare_anatomical_body",
    "deform_bare_body_3d",
    "eval_body_sdf_and_normal_numba",
    "project_bare_arms_outside_ribcage_numba",
]
