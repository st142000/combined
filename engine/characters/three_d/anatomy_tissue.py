"""
Phase 88: Studio Anatomical Tissue Deformer (Articulated Scapula, Ribcage Breathing,
Muscle/Tendon Fiber PSD & Hand Knuckle/Crease/Thenar PSD).

Stacks deterministically on top of Disney CoR (`cor_skinning.py`) + Compression-Aware
Delta Mush (`delta_mush.py`) with strict mathematical guarantees:
  - Exact `0.0000u` displacement at neutral rest pose (`breath == 0`, identity joints).
  - Proportional `BodyType` scaling (`CHILD=0.35`, `SLIM=0.58`, `TALL=0.72`,
    `AVERAGE=0.76`, `STOCKY=0.94`) so tailored characters stay refined while stocky/athletic
    builds show crisp, natural anatomical relief (never over-emphasized).
  - Full Python 3.13 + Numba safety (zero inline ternaries inside multi-arg JIT calls).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, List, Optional, Tuple

import numpy as np

from engine.utils.jit import jit_fast
from ..types import BodyType
from .manifold import BONE_INDEX, SkeletonRestPose


_BODY_TYPE_MUSCLE_SCALE = {
    BodyType.CHILD: 0.35,
    BodyType.SLIM: 0.58,
    BodyType.TALL: 0.72,
    BodyType.AVERAGE: 0.76,
    BodyType.STOCKY: 0.94,
}

_BODY_TYPE_SOFT_MASS_SCALE = {
    BodyType.CHILD: 0.52,
    BodyType.SLIM: 0.58,
    BodyType.TALL: 0.68,
    BodyType.AVERAGE: 0.80,
    BodyType.STOCKY: 1.00,
}


@dataclass
class BodyTissueData:
    """Precomputed anatomical landmarks, neck SCM masks, and hand PSD tables for `BareBodyData`."""

    muscle_scale: float
    # Sternocleidomastoid (SCM) neck tendon vertices (spans both region 0 and welded region 5)
    neck_idx: np.ndarray        # (K_nk,) int32
    neck_side: np.ndarray       # (K_nk,) int32 (0=left -X cord, 1=right +X cord)
    neck_cord_w: np.ndarray     # (K_nk,) float32 [0..1] cord prominence weight
    neck_rest_dir: np.ndarray   # (K_nk, 3) float32 unit outward-anterior normal in rest neck frame
    # Hand Pose-Space Deformation tables (wired to `apply_hand_psd_numba`)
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
    # Phase 89: Fascia Skin Sliding & Soft-Tissue Dynamics mass/mobility fields
    fascia_mobility: Optional[np.ndarray] = None
    fascia_active_idx: Optional[np.ndarray] = None
    fascia_rest_edge_len: Optional[np.ndarray] = None
    soft_tissue_mass: Optional[np.ndarray] = None
    soft_active_idx: Optional[np.ndarray] = None
    pec_psd_scale: float = 1.0


@dataclass
class LegsTissueData:
    """Precomputed lower-body fascia mobility & gluteal/thigh soft-tissue mass fields (Phase 89)."""

    soft_scale: float
    fascia_mobility: np.ndarray
    fascia_active_idx: np.ndarray
    fascia_rest_edge_len: np.ndarray
    soft_tissue_mass: np.ndarray
    soft_active_idx: np.ndarray


@dataclass
class TissueDynamicsState:
    """Per-mesh stateful temporal buffer for critically-damped soft-tissue inertia (Phase 89)."""

    prev_kin_verts: Optional[np.ndarray] = None
    disp: Optional[np.ndarray] = None
    vel: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Clears temporal history and zeroes soft-tissue displacement & velocity."""
        self.prev_kin_verts = None
        self.disp = None
        self.vel = None


def _resolve_soft_mass_scale(body_type: Optional[Any]) -> float:
    if isinstance(body_type, BodyType) and body_type in _BODY_TYPE_SOFT_MASS_SCALE:
        return float(_BODY_TYPE_SOFT_MASS_SCALE[body_type])
    bt_str = str(getattr(body_type, "value", body_type or "")).strip().lower()
    for bt, val in _BODY_TYPE_SOFT_MASS_SCALE.items():
        if bt.value == bt_str:
            return float(val)
    return 0.80


def _compute_csr_rest_edge_lengths(
    rest_verts: np.ndarray,
    nbr_offsets: np.ndarray,
    nbr_indices: np.ndarray,
) -> np.ndarray:
    """Computes exact rest Euclidean length for every directed CSR neighbor edge."""
    n_v = len(rest_verts)
    if len(nbr_offsets) != n_v + 1 or len(nbr_indices) == 0:
        return np.zeros(0, dtype=np.float32)
    deg = nbr_offsets[1:] - nbr_offsets[:-1]
    row_i = np.repeat(np.arange(n_v, dtype=np.int32), deg)
    diff = rest_verts[nbr_indices].astype(np.float64) - rest_verts[row_i].astype(np.float64)
    return np.linalg.norm(diff, axis=1).astype(np.float32)


def _diffuse_csr_weights(
    weights: np.ndarray,
    protected_mask: np.ndarray,
    nbr_offsets: np.ndarray,
    nbr_indices: np.ndarray,
    n_iters: int = 2,
) -> np.ndarray:
    """Smooths scalar vertex weights over the CSR adjacency graph while keeping `protected_mask` locked to 0.0."""
    n_v = len(weights)
    if n_iters <= 0 or len(nbr_offsets) != n_v + 1 or len(nbr_indices) == 0:
        out = weights.astype(np.float32, copy=True)
        out[protected_mask] = 0.0
        return out
    deg = np.maximum(1, nbr_offsets[1:] - nbr_offsets[:-1]).astype(np.float64)
    row_i = np.repeat(np.arange(n_v, dtype=np.int32), nbr_offsets[1:] - nbr_offsets[:-1])
    cur = weights.astype(np.float64, copy=True)
    cur[protected_mask] = 0.0
    free_m = ~protected_mask
    for _ in range(int(n_iters)):
        acc = np.zeros(n_v, dtype=np.float64)
        np.add.at(acc, row_i, cur[nbr_indices])
        avg = acc / deg
        cur[free_m] = 0.55 * cur[free_m] + 0.45 * avg[free_m]
        cur[protected_mask] = 0.0
    return cur.astype(np.float32)


def _resolve_muscle_scale(body_type: Optional[Any], fallback_arm_scale: float = 0.75) -> float:
    if isinstance(body_type, BodyType) and body_type in _BODY_TYPE_MUSCLE_SCALE:
        return float(_BODY_TYPE_MUSCLE_SCALE[body_type])
    bt_str = str(getattr(body_type, "value", body_type or "")).strip().lower()
    for bt, val in _BODY_TYPE_MUSCLE_SCALE.items():
        if bt.value == bt_str:
            return float(val)
    return float(max(0.35, min(1.0, fallback_arm_scale)))


def precompute_body_tissue_data(
    rest_verts: np.ndarray,
    rest_normals: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    body_region_id: np.ndarray,
    rest_pose: SkeletonRestPose,
    neck_base_y: float,
    neck_top_y: float,
    body_type: Optional[Any] = None,
    fallback_arm_scale: float = 0.75,
    nbr_offsets: Optional[np.ndarray] = None,
    nbr_indices: Optional[np.ndarray] = None,
    pec_psd_scale: float = 1.0,
) -> BodyTissueData:
    """
    Precomputes Sternocleidomastoid (SCM) neck tendon descriptors and articulated Hand PSD
    (dorsal knuckles, palmar creases, and thenar pad) from the rest-pose bare body mesh.
    """
    sv = rest_verts.astype(np.float64)
    sn = rest_normals.astype(np.float64)
    m_scale = _resolve_muscle_scale(body_type, fallback_arm_scale)

    # ── 1. Sternocleidomastoid (SCM) Neck Tendon Precomputation ──
    tw = max(10.0, float(rest_pose.torso_w))
    y_nb = float(neck_base_y)
    y_nt = float(neck_top_y)
    nh = max(3.0, y_nt - y_nb)
    b_nk = BONE_INDEX["neck"]
    b_hd = BONE_INDEX["head"]
    w_nk = np.sum(np.where((bone_ids == b_nk) | (bone_ids == b_hd), bone_weights, 0.0), axis=1)

    nk_idx_l: List[int] = []
    nk_side_l: List[int] = []
    nk_w_l: List[float] = []
    nk_dir_l: List[Tuple[float, float, float]] = []

    nk_mask = (
        ((body_region_id == 0) | (body_region_id == 5))
        & (w_nk > 0.08)
        & (sv[:, 1] >= y_nb - nh * 0.45)
        & (sv[:, 1] <= y_nt + nh * 0.28)
        & (sv[:, 2] >= -tw * 0.09)
    )
    nk_cands = np.nonzero(nk_mask)[0]
    if nk_cands.size > 0:
        r_nk = max(2.0, float(np.percentile(np.hypot(sv[nk_cands, 0], sv[nk_cands, 2]), 75)))
        for vi in nk_cands:
            vx, vy, vz = float(sv[vi, 0]), float(sv[vi, 1]), float(sv[vi, 2])
            if abs(vx) < 0.25:
                continue
            sd = 0 if vx < 0.0 else 1
            sx = -1.0 if sd == 0 else 1.0
            u_y = (vy - (y_nb - nh * 0.35)) / max(1e-4, nh * 1.55)
            if u_y <= 0.0 or u_y >= 1.0:
                continue
            x_cord = sx * r_nk * (0.26 + 0.62 * u_y)
            z_cord = r_nk * (0.86 - 1.15 * u_y)
            d_perp = math.hypot((vx - x_cord) / max(1.0, r_nk * 0.34), (vz - z_cord) / max(1.0, r_nk * 0.42))
            if d_perp >= 2.2:
                continue
            w_end = math.sin(math.pi * u_y)
            w_cord = math.exp(-0.5 * d_perp * d_perp) * (w_end ** 0.75)
            if w_cord > 0.06:
                nx, ny, nz = float(sn[vi, 0]), float(sn[vi, 1]), float(sn[vi, 2])
                nl = max(1e-6, math.sqrt(nx * nx + ny * ny + nz * nz))
                dx = nx / nl * 0.78 + sx * 0.22
                dy = ny / nl * 0.35
                dz = nz / nl * 0.78 + 0.22 * (1.0 - u_y)
                dl = max(1e-6, math.sqrt(dx * dx + dy * dy + dz * dz))
                nk_idx_l.append(int(vi))
                nk_side_l.append(sd)
                nk_w_l.append(float(w_cord))
                nk_dir_l.append((dx / dl, dy / dl, dz / dl))

    # ── 2. Articulated Hand PSD Precomputation (Knuckles, Palmar Creases & Thenar Eminence) ──
    kn_idx_l: List[int] = []
    kn_par_l: List[int] = []
    kn_bon_l: List[int] = []
    kn_dir_l: List[Tuple[float, float, float]] = []
    kn_w_l: List[float] = []

    cr_idx_l: List[int] = []
    cr_par_l: List[int] = []
    cr_bon_l: List[int] = []
    cr_dir_l: List[Tuple[float, float, float]] = []
    cr_w_l: List[float] = []

    th_idx_l: List[int] = []
    th_sd_l: List[int] = []
    th_dir_l: List[Tuple[float, float, float]] = []
    th_w_l: List[float] = []

    ar = max(2.0, float(rest_pose.arm_r))
    for sd, sfx, reg_id in ((0, "L", 3), (1, "R", 4)):
        h_verts = np.nonzero(body_region_id == reg_id)[0]
        if h_verts.size == 0:
            continue
        sx = -1.0 if sd == 0 else 1.0

        finger_joints = [
            (f"hand_{sfx}", f"index_{sfx}", 0.135, 0.085, 0.34),
            (f"hand_{sfx}", f"middle_{sfx}", 0.145, 0.085, 0.36),
            (f"hand_{sfx}", f"ring_{sfx}", 0.130, 0.080, 0.34),
            (f"hand_{sfx}", f"pinky_{sfx}", 0.115, 0.072, 0.30),
            (f"index_{sfx}", f"index_pip_{sfx}", 0.095, 0.065, 0.25),
            (f"middle_{sfx}", f"middle_pip_{sfx}", 0.100, 0.065, 0.26),
            (f"ring_{sfx}", f"ring_pip_{sfx}", 0.092, 0.062, 0.25),
            (f"pinky_{sfx}", f"pinky_pip_{sfx}", 0.082, 0.055, 0.22),
            (f"index_pip_{sfx}", f"index_tip_{sfx}", 0.065, 0.045, 0.20),
            (f"middle_pip_{sfx}", f"middle_tip_{sfx}", 0.068, 0.045, 0.20),
            (f"ring_pip_{sfx}", f"ring_tip_{sfx}", 0.062, 0.042, 0.20),
            (f"pinky_pip_{sfx}", f"pinky_tip_{sfx}", 0.056, 0.038, 0.18),
            (f"thumb_cmc_{sfx}", f"thumb_{sfx}", 0.095, 0.065, 0.28),
            (f"thumb_{sfx}", f"thumb_tip_{sfx}", 0.070, 0.048, 0.22),
        ]

        hv_pts = sv[h_verts]
        hv_nrm = sn[h_verts]
        for p_nm, c_nm, k_amp, c_amp, r_sc in finger_joints:
            pb = BONE_INDEX[p_nm]
            cb = BONE_INDEX[c_nm]
            j_pos = rest_pose.bone_heads[cb].astype(np.float64)
            j_dir = rest_pose.bone_dirs[cb].astype(np.float64)
            j_dir /= max(1e-6, float(np.linalg.norm(j_dir)))
            r_rad = ar * r_sc
            rel = hv_pts - j_pos[None, :]
            d2 = np.sum(rel * rel, axis=1)
            near = np.nonzero(d2 < (r_rad * 1.45) ** 2)[0]
            if near.size == 0:
                continue
            for li in near:
                vi = int(h_verts[li])
                w_pair = 0.0
                for sl in range(4):
                    b_sl = int(bone_ids[vi, sl])
                    if b_sl == pb or b_sl == cb:
                        w_pair += float(bone_weights[vi, sl])
                if w_pair < 0.25:
                    continue
                rz = float(rel[li, 2])
                dist = math.sqrt(float(d2[li]))
                g_dist = math.exp(-0.5 * (dist / max(0.35, r_rad * 0.62)) ** 2)
                if g_dist < 0.08:
                    continue
                nz_v = float(hv_nrm[li, 2])
                if nz_v < -0.22 and rz < r_rad * 0.12:
                    w_dors = min(1.0, (-nz_v - 0.22) / 0.65)
                    w_k = float(k_amp * ar * g_dist * w_dors * (0.75 + 0.25 * m_scale))
                    if w_k > 0.015:
                        ddx = 0.18 * float(j_dir[0])
                        ddy = 0.18 * float(j_dir[1])
                        ddz = -0.98
                        dl = math.sqrt(ddx * ddx + ddy * ddy + ddz * ddz)
                        kn_idx_l.append(vi)
                        kn_par_l.append(pb)
                        kn_bon_l.append(cb)
                        kn_dir_l.append((ddx / dl, ddy / dl, ddz / dl))
                        kn_w_l.append(w_k)
                elif nz_v > 0.25 and rz > -r_rad * 0.10:
                    w_palm = min(1.0, (nz_v - 0.25) / 0.65)
                    w_c = float(c_amp * ar * g_dist * w_palm)
                    if w_c > 0.012:
                        cr_idx_l.append(vi)
                        cr_par_l.append(pb)
                        cr_bon_l.append(cb)
                        cr_dir_l.append((0.0, 0.0, -1.0))
                        cr_w_l.append(w_c)

        # Phase 120: Local hand-basis teardrop thenar dome PSD (orientation-invariant & signed opposition/abduction)
        p_tcmc = rest_pose.bone_heads[BONE_INDEX[f"thumb_cmc_{sfx}"]].astype(np.float64)
        p_tmcp = rest_pose.bone_heads[BONE_INDEX[f"thumb_{sfx}"]].astype(np.float64)
        ax_h_t = rest_pose.bone_dirs[BONE_INDEX[f"hand_{sfx}"]].astype(np.float64)
        ax_h_t /= max(1e-6, float(np.linalg.norm(ax_h_t)))
        fwd_h_t = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        up_h_t = np.cross(fwd_h_t, ax_h_t) * (-1.0 if sd == 0 else 1.0)
        up_h_t /= max(1e-6, float(np.linalg.norm(up_h_t)))
        thenar_ctr = 0.54 * p_tcmc + 0.46 * p_tmcp + ax_h_t * (ar * 0.08) - up_h_t * (ar * 0.14) + fwd_h_t * (ar * 0.14)
        th_bdir = fwd_h_t * 0.94 - up_h_t * 0.26 + ax_h_t * 0.12
        th_bdir /= max(1e-6, float(np.linalg.norm(th_bdir)))
        r_th = ar * 0.64
        rel_th = hv_pts - thenar_ctr[None, :]
        d2_th = np.sum(rel_th * rel_th, axis=1)
        near_th = np.nonzero(d2_th < (r_th * 1.45) ** 2)[0]
        for li in near_th:
            vi = int(h_verts[li])
            nz_v = float(np.dot(hv_nrm[li], fwd_h_t))
            if nz_v <= 0.18:
                continue
            dist = math.sqrt(float(d2_th[li]))
            g_th = math.exp(-0.5 * (dist / max(0.5, r_th * 0.68)) ** 2)
            w_p = min(1.0, (nz_v - 0.18) / 0.62)
            w_t = float(0.115 * ar * g_th * w_p * (0.80 + 0.20 * m_scale))
            if w_t > 0.015:
                th_idx_l.append(vi)
                th_sd_l.append(sd)
                th_dir_l.append((float(th_bdir[0]), float(th_bdir[1]), float(th_bdir[2])))
                th_w_l.append(w_t)

    empty_i32 = np.zeros(0, dtype=np.int32)
    empty_f32 = np.zeros(0, dtype=np.float32)
    empty_f32_3 = np.zeros((0, 3), dtype=np.float32)

    # ── 3. Phase 89: Upper-Body Fascia Mobility & Soft-Tissue Mass Fields ──
    n_v = len(sv)
    th = max(10.0, float(rest_pose.torso_h))
    soft_sc = _resolve_soft_mass_scale(body_type)
    sh_l0 = rest_pose.bone_heads[BONE_INDEX["upper_arm_L"]].astype(np.float64)
    sh_r0 = rest_pose.bone_heads[BONE_INDEX["upper_arm_R"]].astype(np.float64)
    ax_l0 = rest_pose.bone_dirs[BONE_INDEX["upper_arm_L"]].astype(np.float64)
    ax_r0 = rest_pose.bone_dirs[BONE_INDEX["upper_arm_R"]].astype(np.float64)
    ul_a = max(5.0, float(rest_pose.uarm_len))
    s_al = (sv - sh_l0[None, :]) @ ax_l0
    s_ar = (sv - sh_r0[None, :]) @ ax_r0

    fascia_mob = np.zeros(n_v, dtype=np.float32)
    soft_mass = np.zeros(n_v, dtype=np.float32)

    m_t = body_region_id == 0
    if np.any(m_t):
        xt = sv[m_t, 0]
        yt = sv[m_t, 1]
        zt = sv[m_t, 2]
        yn_t = yt / th
        u_lo_t = np.clip((yn_t + 0.42) / 0.14, 0.0, 1.0)
        u_hi_t = np.clip((0.46 - yn_t) / 0.10, 0.0, 1.0)
        w_yt = (u_lo_t * u_lo_t * (3.0 - 2.0 * u_lo_t)) * (u_hi_t * u_hi_t * (3.0 - 2.0 * u_hi_t))
        u_mid_t = np.clip((np.abs(xt) - tw * 0.05) / max(1.0, tw * 0.12), 0.0, 1.0)
        w_mid_t = u_mid_t * u_mid_t * (3.0 - 2.0 * u_mid_t)
        fascia_mob[m_t] = (0.78 * w_yt * (0.28 + 0.72 * w_mid_t)).astype(np.float32)
        w_pec_m = np.exp(-0.5 * ((yn_t - 0.22) / 0.13) ** 2) * np.clip((zt + 1.0) / max(1.0, tw * 0.15), 0.0, 1.0) * w_mid_t
        w_bel_m = np.exp(-0.5 * ((yn_t + 0.15) / 0.16) ** 2) * np.clip((zt + tw * 0.08) / max(1.0, tw * 0.18), 0.0, 1.0)
        w_bk_m = np.exp(-0.5 * ((yn_t - 0.20) / 0.15) ** 2) * np.clip((-zt) / max(1.0, tw * 0.15), 0.0, 1.0) * w_mid_t * 0.55
        soft_mass[m_t] = (soft_sc * w_yt * np.clip(np.maximum.reduce([0.85 * w_pec_m, 0.92 * w_bel_m, w_bk_m]), 0.0, 1.0)).astype(np.float32)

    for reg_id, s_arm in ((1, s_al), (2, s_ar)):
        m_a = (body_region_id == reg_id) & (s_arm < ul_a * 0.76)
        if np.any(m_a):
            sa = s_arm[m_a]
            u_end_a = np.clip((ul_a * 0.76 - sa) / max(1.0, ul_a * 0.24), 0.0, 1.0)
            w_end_a = u_end_a * u_end_a * (3.0 - 2.0 * u_end_a)
            fascia_mob[m_a] = (0.72 * w_end_a).astype(np.float32)
            u_sh_a = np.clip(sa / max(1.0, ul_a * 0.18), 0.0, 1.0)
            w_sh_a = u_sh_a * u_sh_a * (3.0 - 2.0 * u_sh_a)
            soft_mass[m_a] = (soft_sc * 0.68 * w_sh_a * w_end_a).astype(np.float32)

    prot_body = (
        (body_region_id == 5)
        | (body_region_id == 3)
        | (body_region_id == 4)
        | ((body_region_id == 1) & (s_al >= ul_a * 0.74))
        | ((body_region_id == 2) & (s_ar >= ul_a * 0.74))
        | (sv[:, 1] >= y_nb - nh * 0.10)
    )
    fascia_mob[prot_body] = 0.0
    soft_mass[prot_body] = 0.0

    rest_edge_len = empty_f32
    if nbr_offsets is not None and nbr_indices is not None and len(nbr_offsets) == n_v + 1:
        rest_edge_len = _compute_csr_rest_edge_lengths(rest_verts, nbr_offsets, nbr_indices)
        fascia_mob = _diffuse_csr_weights(fascia_mob, prot_body, nbr_offsets, nbr_indices, n_iters=2)
        soft_mass = _diffuse_csr_weights(soft_mass, prot_body, nbr_offsets, nbr_indices, n_iters=2)

    fascia_act = np.nonzero(fascia_mob > 0.01)[0].astype(np.int32)
    soft_act = np.nonzero(soft_mass > 0.01)[0].astype(np.int32)

    return BodyTissueData(
        muscle_scale=float(m_scale),
        neck_idx=np.asarray(nk_idx_l, dtype=np.int32) if nk_idx_l else empty_i32,
        neck_side=np.asarray(nk_side_l, dtype=np.int32) if nk_side_l else empty_i32,
        neck_cord_w=np.asarray(nk_w_l, dtype=np.float32) if nk_w_l else empty_f32,
        neck_rest_dir=np.asarray(nk_dir_l, dtype=np.float32) if nk_dir_l else empty_f32_3,
        psd_knuckle_idx=np.asarray(kn_idx_l, dtype=np.int32) if kn_idx_l else empty_i32,
        psd_knuckle_parent=np.asarray(kn_par_l, dtype=np.int32) if kn_par_l else empty_i32,
        psd_knuckle_bone=np.asarray(kn_bon_l, dtype=np.int32) if kn_bon_l else empty_i32,
        psd_knuckle_dir=np.asarray(kn_dir_l, dtype=np.float32) if kn_dir_l else empty_f32_3,
        psd_knuckle_w=np.asarray(kn_w_l, dtype=np.float32) if kn_w_l else empty_f32,
        psd_crease_idx=np.asarray(cr_idx_l, dtype=np.int32) if cr_idx_l else empty_i32,
        psd_crease_parent=np.asarray(cr_par_l, dtype=np.int32) if cr_par_l else empty_i32,
        psd_crease_bone=np.asarray(cr_bon_l, dtype=np.int32) if cr_bon_l else empty_i32,
        psd_crease_dir=np.asarray(cr_dir_l, dtype=np.float32) if cr_dir_l else empty_f32_3,
        psd_crease_w=np.asarray(cr_w_l, dtype=np.float32) if cr_w_l else empty_f32,
        psd_thenar_idx=np.asarray(th_idx_l, dtype=np.int32) if th_idx_l else empty_i32,
        psd_thenar_side=np.asarray(th_sd_l, dtype=np.int32) if th_sd_l else empty_i32,
        psd_thenar_dir=np.asarray(th_dir_l, dtype=np.float32) if th_dir_l else empty_f32_3,
        psd_thenar_w=np.asarray(th_w_l, dtype=np.float32) if th_w_l else empty_f32,
        fascia_mobility=fascia_mob,
        fascia_active_idx=fascia_act,
        fascia_rest_edge_len=rest_edge_len,
        soft_tissue_mass=soft_mass,
        soft_active_idx=soft_act,
        pec_psd_scale=float(max(0.0, min(1.5, pec_psd_scale))),
    )


@jit_fast(cache=True)
def apply_ribcage_breathing_numba(
    verts: np.ndarray,
    rest_verts: np.ndarray,
    body_region_id: np.ndarray,
    chest_right: np.ndarray,
    chest_up: np.ndarray,
    chest_fwd: np.ndarray,
    torso_w: float,
    torso_h: float,
    torso_radii: np.ndarray,
    breath: float,
) -> np.ndarray:
    """
    Applies 3-axis anatomical respiration strictly on the thoracic & abdominal torso (`body_region_id == 0`):
      1. Pump-handle sternum lift (anterior upper chest expands `+chest_fwd` & lifts `+chest_up`).
      2. Bucket-handle lateral ribcage expansion (`|x|` mid/lower ribs expand along `±chest_right`).
      3. Gentle diaphragmatic lower-abdomen expansion.

    Exact `0.0000u` displacement when `abs(breath) <= 1e-4`, and strictly `0.0` on head, neck,
    pelvis seam, arms, and hands.
    """
    out = verts.copy()
    if abs(breath) <= 1e-4 or torso_h <= 1e-3 or torso_w <= 1e-3:
        return out

    b_cl = max(-1.0, min(1.0, breath))
    n_v = out.shape[0]
    crx, cry, crz = chest_right[0], chest_right[1], chest_right[2]
    cux, cuy, cuz = chest_up[0], chest_up[1], chest_up[2]
    cfx, cfy, cfz = chest_fwd[0], chest_fwd[1], chest_fwd[2]

    rx_r = max(1.0, torso_radii[0])
    rz_r = max(1.0, torso_radii[2])
    y_bot = -torso_h * 0.36
    y_top = torso_h * 0.46

    amp_sternum_z = torso_w * 0.022 * b_cl
    amp_sternum_y = torso_h * 0.0075 * b_cl
    amp_rib_x = torso_w * 0.017 * b_cl
    amp_belly_z = torso_w * 0.014 * b_cl

    for i in range(n_v):
        if body_region_id[i] != 0:
            continue
        x0 = rest_verts[i, 0]
        y0 = rest_verts[i, 1]
        z0 = rest_verts[i, 2]
        if y0 <= y_bot or y0 >= y_top:
            continue

        u_lo = (y0 - y_bot) / (torso_h * 0.12)
        if u_lo > 1.0:
            u_lo = 1.0
        w_lo = u_lo * u_lo * (3.0 - 2.0 * u_lo)
        u_hi = (y_top - y0) / (torso_h * 0.10)
        if u_hi > 1.0:
            u_hi = 1.0
        w_hi = u_hi * u_hi * (3.0 - 2.0 * u_hi)
        w_y_env = w_lo * w_hi

        yn = y0 / torso_h
        xn = x0 / rx_r
        zn = z0 / rz_r

        q_st_y = (yn - 0.20) / 0.18
        w_st_y = math.exp(-0.5 * q_st_y * q_st_y)
        w_ant = max(0.0, min(1.0, (zn + 0.10) / 0.85))
        w_ant = w_ant * w_ant * (3.0 - 2.0 * w_ant)
        w_lat_c = math.exp(-0.5 * (xn / 0.85) ** 2)
        w_pump = w_y_env * w_st_y * w_ant * w_lat_c

        q_rb_y = (yn - 0.08) / 0.19
        w_rb_y = math.exp(-0.5 * q_rb_y * q_rb_y)
        u_lx = (abs(xn) - 0.22) / 0.55
        if u_lx < 0.0:
            u_lx = 0.0
        elif u_lx > 1.0:
            u_lx = 1.0
        w_lx = u_lx * u_lx * (3.0 - 2.0 * u_lx)
        u_sp = (zn + 0.72) / 0.50
        if u_sp < 0.0:
            u_sp = 0.0
        elif u_sp > 1.0:
            u_sp = 1.0
        w_bucket = w_y_env * w_rb_y * w_lx * (u_sp * u_sp * (3.0 - 2.0 * u_sp))

        q_bl_y = (yn + 0.17) / 0.13
        w_bl_y = math.exp(-0.5 * q_bl_y * q_bl_y)
        w_bl_x = math.exp(-0.5 * (xn / 0.62) ** 2)
        w_belly = w_y_env * w_bl_y * w_ant * w_bl_x

        sx = -1.0 if x0 < 0.0 else (1.0 if x0 > 0.0 else 0.0)
        df = amp_sternum_z * w_pump + amp_belly_z * w_belly
        du = amp_sternum_y * w_pump
        dr = sx * amp_rib_x * w_bucket

        out[i, 0] += dr * crx + du * cux + df * cfx
        out[i, 1] += dr * cry + du * cuy + df * cfy
        out[i, 2] += dr * crz + du * cuz + df * cfz

    return out


@jit_fast(cache=True)
def apply_scapula_and_torso_muscle_psd_numba(
    verts: np.ndarray,
    rest_verts: np.ndarray,
    body_region_id: np.ndarray,
    chest_right: np.ndarray,
    chest_up: np.ndarray,
    chest_fwd: np.ndarray,
    torso_w: float,
    torso_h: float,
    torso_radii: np.ndarray,
    arm_r: float,
    muscle_scale: float,
    arm_psd_params: np.ndarray,
    arm_psd_frames: np.ndarray,
    neck_idx: np.ndarray,
    neck_side: np.ndarray,
    neck_cord_w: np.ndarray,
    neck_rest_dir: np.ndarray,
    neck_quat: np.ndarray,
    head_yaw_rad: float,
    head_pitch_rad: float,
    pec_psd_scale: float = 1.0,
) -> np.ndarray:
    """
    Studio Anatomical Pose-Space Sculpting (Phase 88):
      1. Articulated Scapulothoracic Gliding (posterior shoulder blades glide tangentially along the
         thoracic ellipsoid with arm elevation, protraction, and retraction + trapezius ridge lift).
      2. Pectoralis Major & Posterior Latissimus/Teres Axillary Wall tension.
      3. 3-Head Deltoid cap engagement + subtle fiber-length Biceps / Brachioradialis / Triceps PSD
         (scaled by `muscle_scale`, strictly modest and studio-refined — zero cartoon puffing!).
      4. Contralateral Sternocleidomastoid (SCM) neck tendon cords driven by head+neck yaw.

    Exact `0.0000u` displacement at neutral Rest Pose!
    """
    out = verts.copy()
    n_v = out.shape[0]
    if n_v <= 0 or muscle_scale <= 1e-4 or torso_h <= 1e-3 or arm_r <= 1e-3:
        return out

    any_arm = (arm_psd_params[0, 5] > 0.5) or (arm_psd_params[1, 5] > 0.5)
    scm_active = abs(head_yaw_rad) > 0.04 or head_pitch_rad > 0.08
    if not any_arm and not scm_active:
        return out

    crx, cry, crz = chest_right[0], chest_right[1], chest_right[2]
    cux, cuy, cuz = chest_up[0], chest_up[1], chest_up[2]
    cfx, cfy, cfz = chest_fwd[0], chest_fwd[1], chest_fwd[2]
    rx_r = max(1.0, torso_radii[0])
    rz_r = max(1.0, torso_radii[2])

    # ── A. Torso: Articulated Scapulothoracic Gliding, Trapezius, Pectoralis & Latissimus ──
    if any_arm:
        el_l, pro_l, ret_l = arm_psd_params[0, 0], arm_psd_params[0, 1], arm_psd_params[0, 2]
        el_r, pro_r, ret_r = arm_psd_params[1, 0], arm_psd_params[1, 1], arm_psd_params[1, 2]

        for i in range(n_v):
            if body_region_id[i] != 0:
                continue
            x0 = rest_verts[i, 0]
            y0 = rest_verts[i, 1]
            z0 = rest_verts[i, 2]
            yn = y0 / torso_h
            if yn < -0.10 or yn > 0.49:
                continue

            xn = x0 / rx_r
            zn = z0 / rz_r
            sd = 0 if x0 < 0.0 else 1
            sx = -1.0 if sd == 0 else 1.0
            el_s = el_l if sd == 0 else el_r
            pro_s = pro_l if sd == 0 else pro_r
            ret_s = ret_l if sd == 0 else ret_r
            if el_s <= 1e-4 and pro_s <= 1e-4 and ret_s <= 1e-4:
                continue

            ux_mid = min(1.0, abs(xn) / 0.22)
            w_mid = ux_mid * ux_mid * (3.0 - 2.0 * ux_mid)

            # 1. Articulated Scapulothoracic Ellipsoid Gliding (`zn < -0.12`, upper back)
            if zn < -0.12 and yn > 0.02 and yn < 0.46:
                u_bk = min(1.0, (-zn - 0.12) / 0.55)
                w_bk = u_bk * u_bk * (3.0 - 2.0 * u_bk)

                sc_x = sx * (0.46 + 0.18 * el_s + 0.16 * pro_s - 0.14 * ret_s)
                sc_y = 0.24 + 0.075 * el_s + 0.02 * ret_s

                dx_sc = (xn - sc_x) / 0.24
                dy_sc = (yn - sc_y) / 0.115
                w_sc = math.exp(-0.5 * (dx_sc * dx_sc + dy_sc * dy_sc)) * w_bk * w_mid

                back_pop = (0.048 * arm_r * muscle_scale) * (0.55 * el_s + 0.70 * pro_s + 0.85 * ret_s) * w_sc
                lat_glide = sx * (0.055 * arm_r * muscle_scale) * (0.65 * el_s + 0.80 * pro_s - 0.65 * ret_s) * w_sc
                up_glide = (0.045 * arm_r * muscle_scale) * el_s * w_sc

                if ret_s > 0.02 and abs(xn) < 0.30:
                    w_fur = math.exp(-0.5 * (xn / 0.14) ** 2) * math.exp(-0.5 * ((yn - 0.24) / 0.12) ** 2) * w_bk
                    back_pop -= (0.032 * arm_r * muscle_scale) * ret_s * w_fur

                out[i, 0] += -back_pop * cfx + lat_glide * crx + up_glide * cux
                out[i, 1] += -back_pop * cfy + lat_glide * cry + up_glide * cuy
                out[i, 2] += -back_pop * cfz + lat_glide * crz + up_glide * cuz

            # 2. Upper Trapezius Ridge Lift (`yn in [0.28..0.485]`)
            if el_s > 0.02 and yn > 0.28 and yn < 0.485:
                q_ty = (yn - 0.39) / 0.075
                q_tx = (abs(xn) - 0.56) / 0.28
                w_tr = math.exp(-0.5 * (q_ty * q_ty + q_tx * q_tx)) * w_mid
                u_tz = min(1.0, max(0.0, (0.55 - zn) / 0.95))
                w_tr *= u_tz * u_tz * (3.0 - 2.0 * u_tz)
                trap_up = (0.068 * arm_r * muscle_scale) * el_s * w_tr
                out[i, 0] += trap_up * cux
                out[i, 1] += trap_up * cuy
                out[i, 2] += trap_up * cuz

            # 3. Pectoralis Major & Anterior Axillary Fold (`zn > 0.12`, upper anterior chest)
            if pec_psd_scale > 1e-4 and zn > 0.12 and yn > 0.04 and yn < 0.42:
                u_fr = min(1.0, (zn - 0.12) / 0.55)
                w_fr = u_fr * u_fr * (3.0 - 2.0 * u_fr)
                q_py = (yn - 0.24) / 0.105
                q_px = (abs(xn) - 0.54) / 0.30
                w_pec = math.exp(-0.5 * (q_py * q_py + q_px * q_px)) * w_fr * w_mid * pec_psd_scale
                pec_fwd = (0.052 * arm_r * muscle_scale) * (0.85 * pro_s + 0.30 * el_s) * w_pec
                pec_up = (0.062 * arm_r * muscle_scale) * el_s * w_pec
                pec_lat = sx * (0.040 * arm_r * muscle_scale) * (0.65 * el_s - 0.55 * pro_s) * w_pec
                out[i, 0] += pec_fwd * cfx + pec_up * cux + pec_lat * crx
                out[i, 1] += pec_fwd * cfy + pec_up * cuy + pec_lat * cry
                out[i, 2] += pec_fwd * cfz + pec_up * cuz + pec_lat * crz

            # 4. Latissimus Dorsi / Posterior Axilla Wall Lift (`zn < 0.10`, lateral-posterior ribcage)
            if el_s > 0.02 and zn < 0.10 and yn > -0.02 and yn < 0.34:
                q_ly = (yn - 0.16) / 0.115
                q_lx = (abs(xn) - 0.84) / 0.22
                w_lat = math.exp(-0.5 * (q_ly * q_ly + q_lx * q_lx)) * w_mid
                u_lb = min(1.0, max(0.0, (0.15 - zn) / 0.60))
                w_lat *= u_lb * u_lb * (3.0 - 2.0 * u_lb)
                lat_up = (0.058 * arm_r * muscle_scale) * el_s * w_lat
                lat_out = sx * (0.036 * arm_r * muscle_scale) * el_s * w_lat
                out[i, 0] += lat_up * cux + lat_out * crx
                out[i, 1] += lat_up * cuy + lat_out * cry
                out[i, 2] += lat_up * cuz + lat_out * crz

        # ── B. Upper & Lower Arms: 3-Head Deltoid Cap + Subtle Fiber-Length Biceps / Brachioradialis PSD ──
        for sd in range(2):
            if arm_psd_params[sd, 5] <= 0.5:
                continue
            reg_arm = 1 if sd == 0 else 2
            el_s = arm_psd_params[sd, 0]
            pro_s = arm_psd_params[sd, 1]
            elb_fl = arm_psd_params[sd, 3]
            f_pron = arm_psd_params[sd, 4]

            u_eb = (elb_fl - 0.32) / 1.75
            if u_eb < 0.0:
                u_eb = 0.0
            elif u_eb > 1.0:
                u_eb = 1.0
            w_eb = u_eb * u_eb * (3.0 - 2.0 * u_eb)

            S0x, S0y, S0z = arm_psd_frames[sd, 0, 0], arm_psd_frames[sd, 0, 1], arm_psd_frames[sd, 0, 2]
            ax0x, ax0y, ax0z = arm_psd_frames[sd, 1, 0], arm_psd_frames[sd, 1, 1], arm_psd_frames[sd, 1, 2]
            E0x, E0y, E0z = arm_psd_frames[sd, 2, 0], arm_psd_frames[sd, 2, 1], arm_psd_frames[sd, 2, 2]
            t1x, t1y, t1z = arm_psd_frames[sd, 3, 0], arm_psd_frames[sd, 3, 1], arm_psd_frames[sd, 3, 2]
            uax, uay, uaz = arm_psd_frames[sd, 4, 0], arm_psd_frames[sd, 4, 1], arm_psd_frames[sd, 4, 2]
            usx, usy, usz = arm_psd_frames[sd, 5, 0], arm_psd_frames[sd, 5, 1], arm_psd_frames[sd, 5, 2]
            frx, fry, frz = arm_psd_frames[sd, 6, 0], arm_psd_frames[sd, 6, 1], arm_psd_frames[sd, 6, 2]
            L1 = arm_psd_frames[sd, 7, 0]
            L2 = arm_psd_frames[sd, 7, 1]

            if el_s <= 1e-4 and pro_s <= 1e-4 and w_eb <= 1e-4 and f_pron <= 1e-4:
                continue

            for i in range(n_v):
                if body_region_id[i] != reg_arm:
                    continue
                x0 = rest_verts[i, 0]
                y0 = rest_verts[i, 1]
                z0 = rest_verts[i, 2]
                s_u = (x0 - S0x) * ax0x + (y0 - S0y) * ax0y + (z0 - S0z) * ax0z
                py_r = (y0 - S0y) - s_u * ax0y
                pz_r = (z0 - S0z) - s_u * ax0z
                up_r = py_r / max(1.0, arm_r)
                ant_r = pz_r / max(1.0, arm_r)

                if (el_s > 0.02 or pro_s > 0.02) and s_u >= -arm_r * 0.20 and s_u < L1 * 0.38:
                    q_ds = (s_u - L1 * 0.14) / max(1.0, L1 * 0.14)
                    w_ds = math.exp(-0.5 * q_ds * q_ds)
                    u_top = min(1.0, max(0.0, (up_r + 0.25) / 0.95))
                    w_top = u_top * u_top * (3.0 - 2.0 * u_top)
                    delt_a = (0.044 * arm_r * muscle_scale) * (0.85 * el_s + 0.40 * pro_s) * w_ds * w_top
                    out[i, 0] += delt_a * usx
                    out[i, 1] += delt_a * usy
                    out[i, 2] += delt_a * usz

                if w_eb > 0.01 and s_u > L1 * 0.20 and s_u < L1 * 0.78:
                    s_peak = L1 * (0.50 - 0.04 * w_eb)
                    q_bs = (s_u - s_peak) / max(1.0, L1 * 0.16)
                    w_bs = math.exp(-0.5 * q_bs * q_bs)
                    if ant_r > 0.05:
                        u_ba = min(1.0, (ant_r - 0.05) / 0.75)
                        w_ba = u_ba * u_ba * (3.0 - 2.0 * u_ba)
                        bic_amp = (0.042 * arm_r * muscle_scale) * w_eb * w_bs * w_ba
                        sh_prox = -0.35 * bic_amp
                        out[i, 0] += bic_amp * uax + sh_prox * t1x
                        out[i, 1] += bic_amp * uay + sh_prox * t1y
                        out[i, 2] += bic_amp * uaz + sh_prox * t1z
                    elif ant_r < -0.15:
                        u_tr = min(1.0, (-ant_r - 0.15) / 0.75)
                        w_tr = u_tr * u_tr * (3.0 - 2.0 * u_tr)
                        tri_in = (0.014 * arm_r * muscle_scale) * w_eb * w_bs * w_tr
                        out[i, 0] += tri_in * uax
                        out[i, 1] += tri_in * uay
                        out[i, 2] += tri_in * uaz

                s_f = (x0 - E0x) * ax0x + (y0 - E0y) * ax0y + (z0 - E0z) * ax0z
                if (w_eb > 0.01 or f_pron > 0.05) and s_f > L2 * 0.05 and s_f < L2 * 0.42:
                    q_fs = (s_f - L2 * 0.21) / max(1.0, L2 * 0.10)
                    w_fs = math.exp(-0.5 * q_fs * q_fs)
                    u_fr = min(1.0, max(0.0, (ant_r * 0.65 + up_r * 0.65 - 0.10) / 0.80))
                    w_fr = u_fr * u_fr * (3.0 - 2.0 * u_fr)
                    br_act = max(w_eb * 0.85, f_pron * 0.65)
                    br_amp = (0.032 * arm_r * muscle_scale) * br_act * w_fs * w_fr
                    out[i, 0] += br_amp * frx
                    out[i, 1] += br_amp * fry
                    out[i, 2] += br_amp * frz

    # ── C. Sternocleidomastoid (SCM) Contralateral Neck Tendons ──
    n_nk = neck_idx.shape[0]
    if scm_active and n_nk > 0:
        act_l = min(1.0, max(0.0, (head_yaw_rad - 0.04) / 0.65) + max(0.0, (head_pitch_rad - 0.08) / 0.60) * 0.45)
        act_r = min(1.0, max(0.0, (-head_yaw_rad - 0.04) / 0.65) + max(0.0, (head_pitch_rad - 0.08) / 0.60) * 0.45)
        act_l = act_l * act_l * (3.0 - 2.0 * act_l)
        act_r = act_r * act_r * (3.0 - 2.0 * act_r)

        qw, qx, qy, qz = neck_quat[0], neck_quat[1], neck_quat[2], neck_quat[3]
        scm_max = 0.050 * arm_r * muscle_scale
        for k in range(n_nk):
            sd_k = neck_side[k]
            act_k = act_l if sd_k == 0 else act_r
            if act_k <= 1e-4:
                continue
            vi = neck_idx[k]
            amt = scm_max * act_k * neck_cord_w[k]
            dx0, dy0, dz0 = neck_rest_dir[k, 0], neck_rest_dir[k, 1], neck_rest_dir[k, 2]
            tx = 2.0 * (qy * dz0 - qz * dy0)
            ty = 2.0 * (qz * dx0 - qx * dz0)
            tz = 2.0 * (qx * dy0 - qy * dx0)
            rx = dx0 + qw * tx + (qy * tz - qz * ty)
            ry = dy0 + qw * ty + (qz * tx - qx * tz)
            rz = dz0 + qw * tz + (qx * ty - qy * tx)
            out[vi, 0] += rx * amt
            out[vi, 1] += ry * amt
            out[vi, 2] += rz * amt

    return out




def precompute_legs_tissue_data(
    rest_verts: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    nbr_offsets: np.ndarray,
    nbr_indices: np.ndarray,
    rest_pose: SkeletonRestPose,
    body_type: Optional[Any] = None,
) -> LegsTissueData:
    """
    Precomputes lower-body fascia mobility & gluteal/proximal-thigh soft-tissue mass fields (Phase 89).
    Strictly locks `0.0` on footwear/ankles, knees, and rigid mid-thigh/mid-shin cylindrical shaft bands
    so cylindrical volume preservation (`< 1.5%` drift) and shoe floor contact stay bit-exact!
    """
    sv = rest_verts.astype(np.float64)
    n_v = len(sv)
    soft_sc = _resolve_soft_mass_scale(body_type)

    b_fl, b_fr = BONE_INDEX["foot_L"], BONE_INDEX["foot_R"]
    b_tol, b_tor = BONE_INDEX["toe_L"], BONE_INDEX["toe_R"]
    w_shoe = np.sum(
        np.where(
            (bone_ids == b_fl) | (bone_ids == b_fr) | (bone_ids == b_tol) | (bone_ids == b_tor),
            bone_weights, 0.0,
        ),
        axis=1,
    )
    ank_y = float(rest_pose.bone_heads[b_fl, 1])
    h_y = float(rest_pose.bone_heads[BONE_INDEX["thigh_L"], 1])
    ul = max(5.0, float(rest_pose.uleg_len))
    lr = max(2.0, float(rest_pose.leg_r))
    th = max(10.0, float(rest_pose.torso_h))
    vy = sv[:, 1]

    is_protected = (
        (w_shoe > 0.02)
        | (vy < ank_y + lr * 0.85)
        | (vy > -th * 0.30)
        | (vy < h_y - ul * 0.34)
    )

    fascia_mob = np.zeros(n_v, dtype=np.float32)
    soft_mass = np.zeros(n_v, dtype=np.float32)

    m_hip = ~is_protected
    if np.any(m_hip):
        y_hi = -th * 0.30
        y_lo = h_y - ul * 0.34
        span_y = max(1.0, y_hi - y_lo)
        u_y = np.clip((vy[m_hip] - y_lo) / span_y, 0.0, 1.0)
        w_y = np.sin(math.pi * u_y)
        u_x = np.clip((np.abs(sv[m_hip, 0]) - 0.6) / max(1.0, lr * 0.45), 0.0, 1.0)
        w_x = u_x * u_x * (3.0 - 2.0 * u_x)
        fascia_mob[m_hip] = (0.70 * w_y * (0.25 + 0.75 * w_x)).astype(np.float32)

        z_m = sv[m_hip, 2]
        w_gl = np.clip((-z_m + lr * 0.25) / max(1.0, lr * 0.85), 0.0, 1.0)
        w_gl = w_gl * w_gl * (3.0 - 2.0 * w_gl)
        soft_mass[m_hip] = (soft_sc * 0.88 * w_y * w_x * (0.30 + 0.70 * w_gl)).astype(np.float32)

    rest_edge_len = _compute_csr_rest_edge_lengths(rest_verts, nbr_offsets, nbr_indices)
    fascia_mob = _diffuse_csr_weights(fascia_mob, is_protected, nbr_offsets, nbr_indices, n_iters=2)
    soft_mass = _diffuse_csr_weights(soft_mass, is_protected, nbr_offsets, nbr_indices, n_iters=2)

    return LegsTissueData(
        soft_scale=float(soft_sc),
        fascia_mobility=fascia_mob,
        fascia_active_idx=np.nonzero(fascia_mob > 0.01)[0].astype(np.int32),
        fascia_rest_edge_len=rest_edge_len,
        soft_tissue_mass=soft_mass,
        soft_active_idx=np.nonzero(soft_mass > 0.01)[0].astype(np.int32),
    )


@jit_fast(cache=True)
def apply_fascia_skin_slide_numba(
    verts: np.ndarray,
    normals: np.ndarray,
    nbr_offsets: np.ndarray,
    nbr_indices: np.ndarray,
    rest_edge_len: np.ndarray,
    active_idx: np.ndarray,
    mobility: np.ndarray,
    n_iters: int = 3,
    stiffness: float = 0.28,
) -> np.ndarray:
    """
    Phase 89 Tangent-Plane Membrane Strain-Equalizing Fascia Skin Slide:
      - Computes exact per-edge membrane strain `(dist - L0) / L0` over the CSR 1-ring graph.
      - Projects the resulting spring force STRICTLY onto each vertex's local tangent plane
        (`d_tan = f - (f . n) * n`) so skin slides across underlying bone & muscle contours
        to equalize stretching/bunching WITHOUT shrinking volume or flattening silhouettes!
      - Exact `0.0000u` displacement at Rest Pose (`dist == L0` -> zero strain!).
    """
    out = verts.copy()
    n_act = active_idx.shape[0]
    if n_act <= 0 or n_iters <= 0 or rest_edge_len.shape[0] == 0:
        return out

    tmp = out.copy()
    for _it in range(n_iters):
        for k in range(n_act):
            i = active_idx[k]
            mob = mobility[i]
            if mob <= 1e-4:
                continue
            s0 = nbr_offsets[i]
            s1 = nbr_offsets[i + 1]
            deg = s1 - s0
            if deg <= 0:
                continue

            px, py, pz = out[i, 0], out[i, 1], out[i, 2]
            fx, fy, fz = 0.0, 0.0, 0.0
            avg_l0 = 0.0
            for e in range(s0, s1):
                nb = nbr_indices[e]
                l0 = rest_edge_len[e]
                if l0 <= 1e-5:
                    continue
                avg_l0 += l0
                dx = out[nb, 0] - px
                dy = out[nb, 1] - py
                dz = out[nb, 2] - pz
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                if dist <= 1e-6:
                    continue
                strain = (dist - l0) / l0
                if strain > 0.65:
                    strain = 0.65
                elif strain < -0.55:
                    strain = -0.55
                w_e = (strain * l0) / dist
                fx += dx * w_e
                fy += dy * w_e
                fz += dz * w_e

            inv_deg = 1.0 / float(deg)
            fx *= inv_deg
            fy *= inv_deg
            fz *= inv_deg
            avg_l0 *= inv_deg

            nx, ny, nz = normals[i, 0], normals[i, 1], normals[i, 2]
            n2 = nx * nx + ny * ny + nz * nz
            if n2 > 1e-6:
                inv_n = 1.0 / math.sqrt(n2)
                nx *= inv_n
                ny *= inv_n
                nz *= inv_n
                f_dot_n = fx * nx + fy * ny + fz * nz
                fx -= f_dot_n * nx
                fy -= f_dot_n * ny
                fz -= f_dot_n * nz

            step_w = stiffness * mob
            dx_s = fx * step_w
            dy_s = fy * step_w
            dz_s = fz * step_w
            s_len = math.sqrt(dx_s * dx_s + dy_s * dy_s + dz_s * dz_s)
            max_s = 0.18 * avg_l0
            if s_len > max_s and s_len > 1e-6:
                sc = max_s / s_len
                dx_s *= sc
                dy_s *= sc
                dz_s *= sc
            tmp[i, 0] = px + dx_s
            tmp[i, 1] = py + dy_s
            tmp[i, 2] = pz + dz_s

        for k in range(n_act):
            i = active_idx[k]
            out[i, 0] = tmp[i, 0]
            out[i, 1] = tmp[i, 1]
            out[i, 2] = tmp[i, 2]

    return out


@jit_fast(cache=True)
def step_soft_tissue_dynamics_numba(
    kin_verts: np.ndarray,
    normals: np.ndarray,
    prev_kin_verts: np.ndarray,
    disp: np.ndarray,
    vel: np.ndarray,
    active_idx: np.ndarray,
    soft_mass: np.ndarray,
    dt: float,
    max_amp: float,
    freq_hz: float = 4.2,
    damping_ratio: float = 0.72,
    inertia_gain: float = 0.32,
) -> np.ndarray:
    """
    Phase 89 Unconditionally Stable Critically-Damped Soft-Tissue Dynamics (Backward Euler):
      - Integrates local soft-tissue lag displacement `disp` and velocity `vel` in-place
        in response to kinematic limb/torso acceleration (`dp = kin_verts - prev_kin_verts`).
      - Backward Euler denominator `1 + dt*c + dt^2*k` guarantees unconditional stability for
        ANY positive `dt` (zero blow-up or Jell-O oscillation!).
      - Enforces anatomical amplitude caps & prevents deep inward bone penetration.
    """
    out = kin_verts.copy()
    n_act = active_idx.shape[0]
    if n_act <= 0 or dt <= 1e-6 or max_amp <= 1e-5:
        return out

    sum_dp = 0.0
    for k in range(n_act):
        i = active_idx[k]
        ddx = kin_verts[i, 0] - prev_kin_verts[i, 0]
        ddy = kin_verts[i, 1] - prev_kin_verts[i, 1]
        ddz = kin_verts[i, 2] - prev_kin_verts[i, 2]
        sum_dp += math.sqrt(ddx * ddx + ddy * ddy + ddz * ddz)
    if (sum_dp / float(n_act)) > 35.0:
        for k in range(n_act):
            i = active_idx[k]
            disp[i, 0] = 0.0
            disp[i, 1] = 0.0
            disp[i, 2] = 0.0
            vel[i, 0] = 0.0
            vel[i, 1] = 0.0
            vel[i, 2] = 0.0
        return out

    n_sub = 1 if dt <= 0.05 else int(math.ceil(dt / 0.05))
    if n_sub > 6:
        n_sub = 6
    h = dt / float(n_sub)

    omega = 2.0 * 3.14159265 * freq_hz
    k_spr = omega * omega
    c_dmp = 2.0 * damping_ratio * omega
    inv_denom = 1.0 / (1.0 + h * c_dmp + h * h * k_spr)

    for k in range(n_act):
        i = active_idx[k]
        m_i = soft_mass[i]
        if m_i <= 1e-4:
            continue

        dpx = (kin_verts[i, 0] - prev_kin_verts[i, 0]) * (inertia_gain * m_i)
        dpy = (kin_verts[i, 1] - prev_kin_verts[i, 1]) * (inertia_gain * m_i)
        dpz = (kin_verts[i, 2] - prev_kin_verts[i, 2]) * (inertia_gain * m_i)

        dx = disp[i, 0] - dpx
        dy = disp[i, 1] - dpy
        dz = disp[i, 2] - dpz
        vx = vel[i, 0]
        vy = vel[i, 1]
        vz = vel[i, 2]

        for _s in range(n_sub):
            vx = (vx - h * k_spr * dx) * inv_denom
            vy = (vy - h * k_spr * dy) * inv_denom
            vz = (vz - h * k_spr * dz) * inv_denom
            dx = dx + h * vx
            dy = dy + h * vy
            dz = dz + h * vz

        nx, ny, nz = normals[i, 0], normals[i, 1], normals[i, 2]
        n2 = nx * nx + ny * ny + nz * nz
        lim = max_amp * m_i
        if n2 > 1e-6:
            inv_n = 1.0 / math.sqrt(n2)
            nx *= inv_n
            ny *= inv_n
            nz *= inv_n
            dn = dx * nx + dy * ny + dz * nz
            min_in = -0.35 * lim
            if dn < min_in:
                push = min_in - dn
                dx += nx * push
                dy += ny * push
                dz += nz * push

        d_len = math.sqrt(dx * dx + dy * dy + dz * dz)
        if d_len > lim and d_len > 1e-6:
            sc = lim / d_len
            dx *= sc
            dy *= sc
            dz *= sc
            vx *= sc
            vy *= sc
            vz *= sc

        disp[i, 0] = dx
        disp[i, 1] = dy
        disp[i, 2] = dz
        vel[i, 0] = vx
        vel[i, 1] = vy
        vel[i, 2] = vz

        out[i, 0] = kin_verts[i, 0] + dx
        out[i, 1] = kin_verts[i, 1] + dy
        out[i, 2] = kin_verts[i, 2] + dz

    return out


__all__ = [
    "BodyTissueData",
    "LegsTissueData",
    "TissueDynamicsState",
    "apply_fascia_skin_slide_numba",
    "apply_ribcage_breathing_numba",
    "apply_scapula_and_torso_muscle_psd_numba",
    "precompute_body_tissue_data",
    "precompute_legs_tissue_data",
    "step_soft_tissue_dynamics_numba",
]
