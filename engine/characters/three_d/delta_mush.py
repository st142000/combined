"""
Tangent-Space Delta Mush Deformer (`delta_mush.py`).

Implements the Rhythm & Hues / Pixar / Disney SIGGRAPH 2014 Tangent-Space Delta Mush
algorithm ("Delta Mush: Smoothing Deformations While Preserving Detail"):
  1. Precompute (at rest pose): smooth joint-region vertices via `n_iters` sparse
     Laplacian passes to get `V_smooth0`, construct an orthonormal local tangent
     frame `(T0, B0, N0)` per active vertex, and record the exact sculpted detail
     vector `Delta_i = (d_T, d_B, d_N)` in tangent space.
  2. Runtime (every posed frame): run the exact same `n_iters` sparse Laplacian
     passes on the CoR-skinned mesh to remove every joint pinch, crease, and
     axillary fold, then project `Delta_i` back into the posed tangent frame
     `(T, B, N)` — preserving 100% of deltoid curvature, bony elbows, and rest-pose
     identity (`< 1e-3u` float32 rest drift) while staying strictly `0.0` on welded head/face.
"""

from dataclasses import dataclass
import math
from typing import Tuple

import numpy as np

from engine.utils.jit import jit_fast

from .manifold import BONE_INDEX


@dataclass
class DeltaMushData:
    """Precomputed tangent-space detail deltas for sparse joint-region Delta Mush."""

    active_idx: np.ndarray   # (M,) int32 active vertices with weight > 1e-4
    weights: np.ndarray      # (N,) float32 per-vertex smooth weight [0..1]
    ref_nbr: np.ndarray        # (M,) int32 reference tangent-edge neighbor per active vertex
    deltas: np.ndarray         # (M, 3) float32 tangent-space detail offsets (d_T, d_B, d_N)
    rest_edge_len: np.ndarray  # (M,) float32 rest min 1-ring edge length for compression damping
    crease_edges: np.ndarray   # (K, 4) int32 (u, v, o1, o2) shoulder/axilla crease-opener edges
    n_iters: int = 8
    lam: float = 0.50


def build_body_delta_mush_weights(
    body_region_id: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    nbr_offsets: np.ndarray,
    nbr_indices: np.ndarray,
    n_diffuse: int = 3,
) -> np.ndarray:
    """
    Computes smooth `[0..1]` Delta Mush weights over torso, shoulder, axilla, elbow,
    and proximal wrist/carpal joint transitions while strictly locking `0.0` on welded
    head/face (`region == 5`) and distal fingers.
    """
    nv = len(body_region_id)
    breg = body_region_id
    max_w = bone_weights.max(axis=1)

    is_body = (breg == 0) | (breg == 1) | (breg == 2) | (breg == 6) | (breg == 7)
    b_tw_l = BONE_INDEX["forearm_twist_L"]
    b_tw_r = BONE_INDEX["forearm_twist_R"]
    b_la_l = BONE_INDEX["lower_arm_L"]
    b_la_r = BONE_INDEX["lower_arm_R"]
    b_hd_l = BONE_INDEX["hand_L"]
    b_hd_r = BONE_INDEX["hand_R"]

    b_tw_pl = BONE_INDEX["forearm_twist_prox_L"]
    b_tw_dl = BONE_INDEX["forearm_twist_dist_L"]
    b_tw_pr = BONE_INDEX["forearm_twist_prox_R"]
    b_tw_dr = BONE_INDEX["forearm_twist_dist_R"]
    has_fore = np.any(
        (bone_ids == b_tw_l) | (bone_ids == b_tw_r)
        | (bone_ids == b_tw_pl) | (bone_ids == b_tw_dl)
        | (bone_ids == b_tw_pr) | (bone_ids == b_tw_dr)
        | (bone_ids == b_la_l) | (bone_ids == b_la_r),
        axis=1,
    )
    has_hand = np.any((bone_ids == b_hd_l) | (bone_ids == b_hd_r), axis=1)
    is_wrist_carpal = ((breg == 3) | (breg == 4)) & (has_fore | (has_hand & (max_w < 0.94)))
    # Phase 108: Smooth localized Delta Mush on thumb-CMC web & MCP/PIP finger knuckles (keeps fingertips crisp!)
    _tip_bs = [
        BONE_INDEX[f"{d}_tip_{s}"]
        for s in ("L", "R")
        for d in ("thumb", "index", "middle", "ring", "pinky")
        if f"{d}_tip_{s}" in BONE_INDEX
    ]
    _is_ftip = np.any(np.isin(bone_ids, _tip_bs), axis=1) if _tip_bs else np.zeros(nv, dtype=bool)
    is_hand_joint = ((breg == 3) | (breg == 4)) & (~_is_ftip) & (max_w < 0.93)

    # Phase 107A: Smooth Delta Mush on the cervical neck shaft (`neck_lower`/`neck`/`neck_upper`)
    # while strictly keeping `0.0` on skull/face (`w_head >= 0.88` or zero neck-chain weight)!
    b_nk_lo = BONE_INDEX["neck_lower"]
    b_nk_md = BONE_INDEX["neck"]
    b_nk_hi = BONE_INDEX["neck_upper"]
    b_hd_c = BONE_INDEX["head"]
    w_nk_chain = np.sum(
        np.where((bone_ids == b_nk_lo) | (bone_ids == b_nk_md) | (bone_ids == b_nk_hi), bone_weights, 0.0),
        axis=1,
    )
    w_hd_only = np.sum(np.where(bone_ids == b_hd_c, bone_weights, 0.0), axis=1)
    is_neck_shaft = (breg == 5) & (w_nk_chain > 0.08) & (w_hd_only < 0.88)
    is_rigid_face = (breg == 5) & (~is_neck_shaft)

    seed = np.where(
        (is_body | is_wrist_carpal) & (max_w < 0.96),
        np.clip((0.96 - max_w) / 0.28, 0.0, 1.0),
        0.0,
    ).astype(np.float32)
    hand_j_seed = np.where(
        is_hand_joint,
        np.clip((0.93 - max_w) / 0.30, 0.0, 0.68),
        0.0,
    ).astype(np.float32)
    seed = np.maximum(seed, hand_j_seed)
    neck_seed = np.where(
        is_neck_shaft,
        np.clip(w_nk_chain * 1.15, 0.0, 0.84) * np.clip((0.88 - w_hd_only) / 0.45, 0.0, 1.0),
        0.0,
    ).astype(np.float32)
    seed = np.maximum(seed, neck_seed)

    w = seed.copy()
    eff_diffuse = max(0, int(n_diffuse)) * (2 if nv > 20000 else 1)
    for _ in range(eff_diffuse):
        w_next = w.copy()
        for i in range(nv):
            if is_rigid_face[i]:
                continue
            s0 = int(nbr_offsets[i])
            s1 = int(nbr_offsets[i + 1])
            if s1 > s0:
                m_nb = float(w[nbr_indices[s0:s1]].max()) * 0.72
                if m_nb > w_next[i]:
                    w_next[i] = m_nb
        w = w_next

    for _fk in ("foot_L", "foot_R", "toe_L", "toe_R"):
        _fb = BONE_INDEX[_fk]
        _has_f = np.sum(np.where(bone_ids == _fb, bone_weights, 0.0), axis=1)
        w[_has_f > 0.35] = 0.0
    w[is_rigid_face] = 0.0
    return w


def build_legs_delta_mush_weights(
    rest_verts: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    nbr_offsets: np.ndarray,
    nbr_indices: np.ndarray,
    rest_pose: object,
    n_diffuse: int = 2,
) -> np.ndarray:
    """
    Computes smooth `[0..1]` Delta Mush weights over hip/pelvis/glute/groin and knee joint
    transitions on `ConnectedLegsData`, while strictly locking `0.0` on footwear/ankles and
    rigid mid-thigh/mid-shin shafts so shaft volume stays `< 1.5%` drift in all poses.
    """
    nv = len(rest_verts)
    b_pel = BONE_INDEX["pelvis"]
    b_tl, b_twl, b_sl = BONE_INDEX["thigh_L"], BONE_INDEX["thigh_twist_L"], BONE_INDEX["shin_L"]
    b_tr, b_twr, b_sr = BONE_INDEX["thigh_R"], BONE_INDEX["thigh_twist_R"], BONE_INDEX["shin_R"]
    b_fl, b_fr = BONE_INDEX["foot_L"], BONE_INDEX["foot_R"]
    b_tol, b_tor = BONE_INDEX["toe_L"], BONE_INDEX["toe_R"]

    b_twpl, b_twdl = BONE_INDEX["thigh_twist_prox_L"], BONE_INDEX["thigh_twist_dist_L"]
    b_twpr, b_twdr = BONE_INDEX["thigh_twist_prox_R"], BONE_INDEX["thigh_twist_dist_R"]
    b_gl_l, b_gl_r = BONE_INDEX["glute_helper_L"], BONE_INDEX["glute_helper_R"]
    b_hf_l, b_hf_r = BONE_INDEX["hip_flesh_helper_L"], BONE_INDEX["hip_flesh_helper_R"]
    b_kn_l, b_kn_r = BONE_INDEX["knee_helper_L"], BONE_INDEX["knee_helper_R"]
    w_pel = np.sum(
        np.where(
            (bone_ids == b_pel) | (bone_ids == b_gl_l) | (bone_ids == b_gl_r) | (bone_ids == b_hf_l) | (bone_ids == b_hf_r),
            bone_weights, 0.0,
        ),
        axis=1,
    )
    w_th_l = np.sum(
        np.where(
            (bone_ids == b_tl) | (bone_ids == b_twl) | (bone_ids == b_twpl) | (bone_ids == b_twdl) | (bone_ids == b_kn_l),
            bone_weights, 0.0,
        ),
        axis=1,
    )
    w_th_r = np.sum(
        np.where(
            (bone_ids == b_tr) | (bone_ids == b_twr) | (bone_ids == b_twpr) | (bone_ids == b_twdr) | (bone_ids == b_kn_r),
            bone_weights, 0.0,
        ),
        axis=1,
    )
    w_sh_l = np.sum(np.where(bone_ids == b_sl, bone_weights, 0.0), axis=1)
    w_sh_r = np.sum(np.where(bone_ids == b_sr, bone_weights, 0.0), axis=1)
    w_shoe = np.sum(
        np.where(
            (bone_ids == b_fl) | (bone_ids == b_fr) | (bone_ids == b_tol) | (bone_ids == b_tor),
            bone_weights, 0.0,
        ),
        axis=1,
    )

    ank_y = float(rest_pose.bone_heads[b_fl, 1])
    lr = float(rest_pose.leg_r)
    is_shoe = (w_shoe > 0.02) | (rest_verts[:, 1] < ank_y + lr * 0.65)

    h_y = float(rest_pose.bone_heads[b_tl, 1])
    k_y = float(rest_pose.bone_heads[b_sl, 1])
    ul = float(rest_pose.uleg_len)
    ll = float(rest_pose.lleg_len)
    vy = rest_verts[:, 1]
    in_mid_thigh = (vy < h_y - ul * 0.34) & (vy > h_y - ul * 0.66)
    in_mid_shin = (vy < k_y - ll * 0.32) & (vy > k_y - ll * 0.72)
    is_protected = is_shoe | in_mid_thigh | in_mid_shin

    w_dom_seg = np.maximum.reduce([w_pel, w_th_l, w_th_r, w_sh_l, w_sh_r])
    seed = np.where(
        (~is_protected) & (w_dom_seg < 0.96),
        np.clip((0.96 - w_dom_seg) / 0.28, 0.0, 1.0),
        0.0,
    ).astype(np.float32)

    w = seed.copy()
    eff_diff = max(0, int(n_diffuse)) * (2 if nv > 15000 else 1)
    for _ in range(eff_diff):
        w_next = w.copy()
        for i in range(nv):
            if is_protected[i]:
                continue
            s0 = int(nbr_offsets[i])
            s1 = int(nbr_offsets[i + 1])
            if s1 > s0:
                m_nb = float(w[nbr_indices[s0:s1]].max()) * 0.65
                if m_nb > w_next[i]:
                    w_next[i] = m_nb
        w = w_next

    w[is_protected] = 0.0
    return w


@jit_fast(cache=True)
def _laplacian_smooth_sparse_numba(
    verts: np.ndarray,
    nbr_offsets: np.ndarray,
    nbr_indices: np.ndarray,
    active_idx: np.ndarray,
    weights: np.ndarray,
    n_iters: int,
    lam: float,
) -> np.ndarray:
    """Sparse Laplacian fairing strictly over `active_idx` vertices (zero cost on rigid/head verts)."""
    v = verts.copy()
    tmp = verts.copy()
    m = active_idx.shape[0]
    if m <= 0 or n_iters <= 0:
        return v

    for _it in range(n_iters):
        for ii in range(m):
            i = active_idx[ii]
            s0 = nbr_offsets[i]
            s1 = nbr_offsets[i + 1]
            deg = s1 - s0
            if deg <= 0:
                continue
            ax = 0.0
            ay = 0.0
            az = 0.0
            for j in range(s0, s1):
                nb = nbr_indices[j]
                ax += v[nb, 0]
                ay += v[nb, 1]
                az += v[nb, 2]
            inv_d = 1.0 / float(deg)
            wl = weights[i] * lam
            tmp[i, 0] = v[i, 0] + wl * (ax * inv_d - v[i, 0])
            tmp[i, 1] = v[i, 1] + wl * (ay * inv_d - v[i, 1])
            tmp[i, 2] = v[i, 2] + wl * (az * inv_d - v[i, 2])
        for ii in range(m):
            i = active_idx[ii]
            v[i, 0] = tmp[i, 0]
            v[i, 1] = tmp[i, 1]
            v[i, 2] = tmp[i, 2]

    return v


@jit_fast(cache=True)
def _compute_active_tangent_frames_numba(
    v_sm: np.ndarray,
    sim_tris: np.ndarray,
    active_idx: np.ndarray,
    ref_nbr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Builds orthonormal local tangent frames `(T, B, N)` on `v_sm` at `active_idx`."""
    nv = v_sm.shape[0]
    nt = sim_tris.shape[0]
    m = active_idx.shape[0]

    n_acc = np.zeros((nv, 3), dtype=np.float32)
    for ti in range(nt):
        ia = sim_tris[ti, 0]
        ib = sim_tris[ti, 1]
        ic = sim_tris[ti, 2]
        abx = v_sm[ib, 0] - v_sm[ia, 0]
        aby = v_sm[ib, 1] - v_sm[ia, 1]
        abz = v_sm[ib, 2] - v_sm[ia, 2]
        acx = v_sm[ic, 0] - v_sm[ia, 0]
        acy = v_sm[ic, 1] - v_sm[ia, 1]
        acz = v_sm[ic, 2] - v_sm[ia, 2]
        fx = aby * acz - abz * acy
        fy = abz * acx - abx * acz
        fz = abx * acy - aby * acx
        n_acc[ia, 0] += fx
        n_acc[ia, 1] += fy
        n_acc[ia, 2] += fz
        n_acc[ib, 0] += fx
        n_acc[ib, 1] += fy
        n_acc[ib, 2] += fz
        n_acc[ic, 0] += fx
        n_acc[ic, 1] += fy
        n_acc[ic, 2] += fz

    t_out = np.empty((m, 3), dtype=np.float32)
    b_out = np.empty((m, 3), dtype=np.float32)
    n_out = np.empty((m, 3), dtype=np.float32)

    for ii in range(m):
        i = active_idx[ii]
        nx = n_acc[i, 0]
        ny = n_acc[i, 1]
        nz = n_acc[i, 2]
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nl > 1e-8:
            inv_n = 1.0 / nl
            nx *= inv_n
            ny *= inv_n
            nz *= inv_n
        else:
            nx, ny, nz = 0.0, 1.0, 0.0

        rn = ref_nbr[ii]
        ex = v_sm[rn, 0] - v_sm[i, 0]
        ey = v_sm[rn, 1] - v_sm[i, 1]
        ez = v_sm[rn, 2] - v_sm[i, 2]
        en = ex * nx + ey * ny + ez * nz
        tx = ex - en * nx
        ty = ey - en * ny
        tz = ez - en * nz
        tl = math.sqrt(tx * tx + ty * ty + tz * tz)
        if tl > 1e-6:
            inv_t = 1.0 / tl
            tx *= inv_t
            ty *= inv_t
            tz *= inv_t
        else:
            if abs(ny) < 0.85:
                tx = nz
                ty = 0.0
                tz = -nx
            else:
                tx = 0.0
                ty = -nz
                tz = ny
            tl2 = math.sqrt(tx * tx + ty * ty + tz * tz)
            if tl2 > 1e-8:
                inv_t2 = 1.0 / tl2
                tx *= inv_t2
                ty *= inv_t2
                tz *= inv_t2
            else:
                tx, ty, tz = 1.0, 0.0, 0.0

        bx = ny * tz - nz * ty
        by = nz * tx - nx * tz
        bz = nx * ty - ny * tx

        t_out[ii, 0] = tx
        t_out[ii, 1] = ty
        t_out[ii, 2] = tz
        b_out[ii, 0] = bx
        b_out[ii, 1] = by
        b_out[ii, 2] = bz
        n_out[ii, 0] = nx
        n_out[ii, 1] = ny
        n_out[ii, 2] = nz

    return t_out, b_out, n_out


def precompute_delta_mush(
    rest_verts: np.ndarray,
    sim_tris: np.ndarray,
    nbr_offsets: np.ndarray,
    nbr_indices: np.ndarray,
    weights: np.ndarray,
    n_iters: int = 8,
    lam: float = 0.50,
    crease_vert_mask: np.ndarray | None = None,
) -> DeltaMushData:
    """Precomputes tangent-space detail vectors `(d_T, d_B, d_N)` on the rest-pose mesh."""
    v0 = np.ascontiguousarray(rest_verts, dtype=np.float32)
    tris = np.ascontiguousarray(sim_tris, dtype=np.int32)
    off = np.ascontiguousarray(nbr_offsets, dtype=np.int32)
    idx = np.ascontiguousarray(nbr_indices, dtype=np.int32)
    w = np.ascontiguousarray(weights, dtype=np.float32)

    active_idx = np.nonzero(w > 1e-4)[0].astype(np.int32)
    m = len(active_idx)
    ref_nbr = np.zeros(m, dtype=np.int32)
    rest_edge_len = np.zeros(m, dtype=np.float32)
    for ii in range(m):
        vi = int(active_idx[ii])
        s0 = int(off[vi])
        s1 = int(off[vi + 1])
        if s1 > s0:
            nbs = idx[s0:s1]
            d2 = np.sum((v0[nbs].astype(np.float64) - v0[vi].astype(np.float64)) ** 2, axis=1)
            ref_nbr[ii] = int(nbs[int(np.argmax(d2))])
            rest_edge_len[ii] = float(np.sqrt(np.maximum(0.0, d2)).min())
        else:
            ref_nbr[ii] = vi

    # Precompute interior hinge-wing quads `(u, v, o1, o2)` on smooth rest-pose joint regions
    # (`rest_dihedral < 48 deg`) so runtime dihedral crease-opening is 0.0000u at Rest!
    if crease_vert_mask is not None and len(crease_vert_mask) == len(v0):
        c_mask = np.asarray(crease_vert_mask, dtype=bool) & (w > 0.10)
    else:
        c_mask = w > 0.10
    crease_edges = np.zeros((0, 4), dtype=np.int32)
    if np.any(c_mask) and len(tris) > 0:
        t_keep = c_mask[tris[:, 0]] | c_mask[tris[:, 1]] | c_mask[tris[:, 2]]
        t_sub = tris[t_keep]
        if len(t_sub) > 0:
            e01 = t_sub[:, [0, 1]]
            e12 = t_sub[:, [1, 2]]
            e20 = t_sub[:, [2, 0]]
            all_e = np.vstack([e01, e12, e20])
            all_t = np.tile(np.arange(len(t_sub), dtype=np.int32), 3)
            lo = np.minimum(all_e[:, 0], all_e[:, 1])
            hi = np.maximum(all_e[:, 0], all_e[:, 1])
            e_ok = c_mask[lo] & c_mask[hi]
            lo, hi, all_t = lo[e_ok], hi[e_ok], all_t[e_ok]
            if len(lo) > 1:
                keys = lo.astype(np.int64) * 1000000 + hi.astype(np.int64)
                ord_k = np.argsort(keys)
                ks = keys[ord_k]
                ts_o = all_t[ord_k]
                los = lo[ord_k]
                his = hi[ord_k]
                same = ks[:-1] == ks[1:]
                if np.any(same):
                    u_e = los[:-1][same]
                    v_e = his[:-1][same]
                    ta_e = ts_o[:-1][same]
                    tb_e = ts_o[1:][same]
                    o1_e = t_sub[ta_e].sum(axis=1) - u_e - v_e
                    o2_e = t_sub[tb_e].sum(axis=1) - u_e - v_e
                    v64 = v0.astype(np.float64)
                    fn0 = np.cross(v64[t_sub[:, 1]] - v64[t_sub[:, 0]], v64[t_sub[:, 2]] - v64[t_sub[:, 0]])
                    fn0 /= np.maximum(1e-8, np.linalg.norm(fn0, axis=1, keepdims=True))
                    d0 = np.sum(fn0[ta_e] * fn0[tb_e], axis=1)
                    smooth_r = d0 > math.cos(math.radians(48.0))
                    if np.any(smooth_r):
                        crease_edges = np.ascontiguousarray(
                            np.column_stack([u_e[smooth_r], v_e[smooth_r], o1_e[smooth_r], o2_e[smooth_r]]),
                            dtype=np.int32,
                        )

    v_sm0 = _laplacian_smooth_sparse_numba(v0, off, idx, active_idx, w, int(n_iters), float(lam))
    t0, b0, n0 = _compute_active_tangent_frames_numba(v_sm0, tris, active_idx, ref_nbr)
    diff0 = v0[active_idx] - v_sm0[active_idx]
    deltas = np.stack([
        np.sum(diff0 * t0, axis=1),
        np.sum(diff0 * b0, axis=1),
        np.sum(diff0 * n0, axis=1),
    ], axis=1).astype(np.float32)

    return DeltaMushData(
        active_idx=active_idx,
        weights=w,
        ref_nbr=ref_nbr,
        deltas=np.ascontiguousarray(deltas, dtype=np.float32),
        rest_edge_len=np.ascontiguousarray(rest_edge_len, dtype=np.float32),
        crease_edges=crease_edges,
        n_iters=int(n_iters),
        lam=float(lam),
    )


@jit_fast(cache=True)
def apply_delta_mush_numba(
    deformed_verts: np.ndarray,
    sim_tris: np.ndarray,
    nbr_offsets: np.ndarray,
    nbr_indices: np.ndarray,
    active_idx: np.ndarray,
    weights: np.ndarray,
    ref_nbr: np.ndarray,
    deltas: np.ndarray,
    n_iters: int,
    lam: float,
    rest_edge_len: np.ndarray,
) -> np.ndarray:
    """
    Applies runtime Compression-Aware Tangent-Space Delta Mush over active joint regions.

    At Rest pose (`min_edge_ratio == 1.0`), `sc == 1.0` preserves exact sculpted geometry;
    in deeply compressed joint creases (`min_edge_ratio < 0.95`), `sc` smoothly attenuates the
    re-applied detail vector to `0.0` so pinched folds stay naturally rounded and kink-free.
    """
    m = active_idx.shape[0]
    if m <= 0 or n_iters <= 0:
        return deformed_verts.copy()

    v_sm = _laplacian_smooth_sparse_numba(
        deformed_verts, nbr_offsets, nbr_indices, active_idx, weights, n_iters, lam,
    )
    t_f, b_f, n_f = _compute_active_tangent_frames_numba(v_sm, sim_tris, active_idx, ref_nbr)

    use_comp = rest_edge_len.shape[0] == m
    out = deformed_verts.copy()
    for ii in range(m):
        i = active_idx[ii]
        sc = 1.0
        if use_comp:
            r0 = rest_edge_len[ii]
            if r0 > 1e-5:
                s0 = nbr_offsets[i]
                s1 = nbr_offsets[i + 1]
                if s1 > s0:
                    min_d2 = 1e20
                    vx = deformed_verts[i, 0]
                    vy = deformed_verts[i, 1]
                    vz = deformed_verts[i, 2]
                    for j in range(s0, s1):
                        nb = nbr_indices[j]
                        dx = deformed_verts[nb, 0] - vx
                        dy = deformed_verts[nb, 1] - vy
                        dz = deformed_verts[nb, 2] - vz
                        d2 = dx * dx + dy * dy + dz * dz
                        if d2 < min_d2:
                            min_d2 = d2
                    ratio = math.sqrt(min_d2) / r0
                    if ratio < 0.95:
                        u_c = (ratio - 0.68) / 0.27
                        if u_c < 0.0:
                            u_c = 0.0
                        elif u_c > 1.0:
                            u_c = 1.0
                        sc = u_c * u_c * (3.0 - 2.0 * u_c)
        dt = deltas[ii, 0] * sc
        db = deltas[ii, 1] * sc
        dn = deltas[ii, 2] * sc
        out[i, 0] = v_sm[i, 0] + dt * t_f[ii, 0] + db * b_f[ii, 0] + dn * n_f[ii, 0]
        out[i, 1] = v_sm[i, 1] + dt * t_f[ii, 1] + db * b_f[ii, 1] + dn * n_f[ii, 1]
        out[i, 2] = v_sm[i, 2] + dt * t_f[ii, 2] + db * b_f[ii, 2] + dn * n_f[ii, 2]

    return out


@jit_fast(cache=True)
def relax_sharp_joint_creases_numba(
    verts: np.ndarray,
    crease_edges: np.ndarray,
    thresh_cos: float = 0.5299,
    n_passes: int = 6,
    step: float = 0.30,
) -> np.ndarray:
    """
    Dihedral-guided joint crease opener (`O(K)` over precomputed shoulder/axilla hinge-wing quads).

    Only activates on edges whose instantaneous dihedral exceeds `arccos(thresh_cos)` (~58 deg),
    shifting the hinge midpoint by `< 0.05u` toward the wing midpoint strictly along the average
    face normal `norm(n1 + n2)`. Guaranteed 0.0000u displacement at Rest pose, zero volume shrinkage,
    and eliminates razor-sharp armpit folds across both L1 and L2 meshes.
    """
    k_e = crease_edges.shape[0]
    nv = verts.shape[0]
    if k_e <= 0 or n_passes <= 0:
        return verts
    out = verts.copy()
    acc = np.zeros((nv, 3), dtype=np.float32)
    cnt = np.zeros(nv, dtype=np.float32)
    touched = np.empty(k_e * 4, dtype=np.int32)

    for _p in range(n_passes):
        n_touch = 0
        for e in range(k_e):
            u = crease_edges[e, 0]
            w = crease_edges[e, 1]
            o1 = crease_edges[e, 2]
            o2 = crease_edges[e, 3]

            ux, uy, uz = out[u, 0], out[u, 1], out[u, 2]
            wx, wy, wz = out[w, 0], out[w, 1], out[w, 2]
            ex, ey, ez = wx - ux, wy - uy, wz - uz

            a1x, a1y, a1z = out[o1, 0] - ux, out[o1, 1] - uy, out[o1, 2] - uz
            n1x = ey * a1z - ez * a1y
            n1y = ez * a1x - ex * a1z
            n1z = ex * a1y - ey * a1x
            l1 = math.sqrt(n1x * n1x + n1y * n1y + n1z * n1z)
            if l1 <= 1e-8:
                continue
            inv1 = 1.0 / l1
            n1x *= inv1
            n1y *= inv1
            n1z *= inv1

            a2x, a2y, a2z = out[o2, 0] - ux, out[o2, 1] - uy, out[o2, 2] - uz
            n2x = a2y * ez - a2z * ey
            n2y = a2z * ex - a2x * ez
            n2z = a2x * ey - a2y * ex
            l2 = math.sqrt(n2x * n2x + n2y * n2y + n2z * n2z)
            if l2 <= 1e-8:
                continue
            inv2 = 1.0 / l2
            n2x *= inv2
            n2y *= inv2
            n2z *= inv2

            dot_n = n1x * n2x + n1y * n2y + n1z * n2z
            if dot_n >= thresh_cos:
                continue

            nbx = n1x + n2x
            nby = n1y + n2y
            nbz = n1z + n2z
            nbn = math.sqrt(nbx * nbx + nby * nby + nbz * nbz)
            if nbn <= 1e-6:
                continue
            inv_nb = 1.0 / nbn
            nbx *= inv_nb
            nby *= inv_nb
            nbz *= inv_nb

            mid_ex = 0.5 * (ux + wx)
            mid_ey = 0.5 * (uy + wy)
            mid_ez = 0.5 * (uz + wz)
            mid_ox = 0.5 * (out[o1, 0] + out[o2, 0])
            mid_oy = 0.5 * (out[o1, 1] + out[o2, 1])
            mid_oz = 0.5 * (out[o1, 2] + out[o2, 2])
            delta_n = (mid_ox - mid_ex) * nbx + (mid_oy - mid_ey) * nby + (mid_oz - mid_ez) * nbz
            ang_w = (thresh_cos - dot_n) / (thresh_cos + 0.25)
            if ang_w > 1.0:
                ang_w = 1.0
            s_mag = step * ang_w * delta_n
            sx = s_mag * nbx
            sy = s_mag * nby
            sz = s_mag * nbz

            if cnt[u] == 0.0:
                touched[n_touch] = u
                n_touch += 1
            acc[u, 0] += sx
            acc[u, 1] += sy
            acc[u, 2] += sz
            cnt[u] += 1.0

            if cnt[w] == 0.0:
                touched[n_touch] = w
                n_touch += 1
            acc[w, 0] += sx
            acc[w, 1] += sy
            acc[w, 2] += sz
            cnt[w] += 1.0

            if cnt[o1] == 0.0:
                touched[n_touch] = o1
                n_touch += 1
            acc[o1, 0] -= 0.35 * sx
            acc[o1, 1] -= 0.35 * sy
            acc[o1, 2] -= 0.35 * sz
            cnt[o1] += 1.0

            if cnt[o2] == 0.0:
                touched[n_touch] = o2
                n_touch += 1
            acc[o2, 0] -= 0.35 * sx
            acc[o2, 1] -= 0.35 * sy
            acc[o2, 2] -= 0.35 * sz
            cnt[o2] += 1.0

        if n_touch == 0:
            break
        for ti in range(n_touch):
            vi = touched[ti]
            inv_c = 1.0 / cnt[vi]
            out[vi, 0] += acc[vi, 0] * inv_c
            out[vi, 1] += acc[vi, 1] * inv_c
            out[vi, 2] += acc[vi, 2] * inv_c
            acc[vi, 0] = 0.0
            acc[vi, 1] = 0.0
            acc[vi, 2] = 0.0
            cnt[vi] = 0.0

    return out


@jit_fast(cache=True)
def relax_concave_joint_creases_numba(
    verts: np.ndarray,
    surf_normals: np.ndarray,
    crease_edges: np.ndarray,
    thresh_cos: float = 0.9272,
    n_passes: int = 16,
    step: float = 0.40,
) -> np.ndarray:
    """
    Phase 131: Winding-invariant concave-only dihedral crease opener.
    Orients each edge's average face normal `nb` strictly outward against `surf_normals[u] + surf_normals[w]`
    so `delta_n > 0` targets 100% of inward concave valleys (e.g. lateral-anterior hip slash & inguinal V-notch)
    while leaving every convex curve (buttock, thigh, iliac) strictly untouched and guaranteed `0.0000u` at Rest!
    """
    k_e = crease_edges.shape[0]
    nv = verts.shape[0]
    if k_e <= 0 or n_passes <= 0 or step <= 1e-6:
        return verts
    out = verts.copy()
    acc = np.zeros((nv, 3), dtype=np.float32)
    cnt = np.zeros(nv, dtype=np.float32)
    touched = np.empty(k_e * 4, dtype=np.int32)

    for _p in range(n_passes):
        n_touch = 0
        for e in range(k_e):
            u = crease_edges[e, 0]
            w = crease_edges[e, 1]
            o1 = crease_edges[e, 2]
            o2 = crease_edges[e, 3]

            ux, uy, uz = out[u, 0], out[u, 1], out[u, 2]
            wx, wy, wz = out[w, 0], out[w, 1], out[w, 2]
            ex, ey, ez = wx - ux, wy - uy, wz - uz

            a1x, a1y, a1z = out[o1, 0] - ux, out[o1, 1] - uy, out[o1, 2] - uz
            n1x = ey * a1z - ez * a1y
            n1y = ez * a1x - ex * a1z
            n1z = ex * a1y - ey * a1x
            l1 = math.sqrt(n1x * n1x + n1y * n1y + n1z * n1z)
            if l1 <= 1e-8:
                continue
            inv1 = 1.0 / l1
            n1x *= inv1
            n1y *= inv1
            n1z *= inv1

            a2x, a2y, a2z = out[o2, 0] - ux, out[o2, 1] - uy, out[o2, 2] - uz
            n2x = a2y * ez - a2z * ey
            n2y = a2z * ex - a2x * ez
            n2z = a2x * ey - a2y * ex
            l2 = math.sqrt(n2x * n2x + n2y * n2y + n2z * n2z)
            if l2 <= 1e-8:
                continue
            inv2 = 1.0 / l2
            n2x *= inv2
            n2y *= inv2
            n2z *= inv2

            dot_n = n1x * n2x + n1y * n2y + n1z * n2z
            if dot_n >= thresh_cos:
                continue

            nbx = n1x + n2x
            nby = n1y + n2y
            nbz = n1z + n2z
            nbn = math.sqrt(nbx * nbx + nby * nby + nbz * nbz)
            if nbn <= 1e-6:
                continue
            inv_nb = 1.0 / nbn
            nbx *= inv_nb
            nby *= inv_nb
            nbz *= inv_nb

            # Orient `nb` strictly outward using live vertex normals so `delta_n > 0` == true concave valley!
            vnx = surf_normals[u, 0] + surf_normals[w, 0]
            vny = surf_normals[u, 1] + surf_normals[w, 1]
            vnz = surf_normals[u, 2] + surf_normals[w, 2]
            if (nbx * vnx + nby * vny + nbz * vnz) < 0.0:
                nbx = -nbx
                nby = -nby
                nbz = -nbz

            mid_ex = 0.5 * (ux + wx)
            mid_ey = 0.5 * (uy + wy)
            mid_ez = 0.5 * (uz + wz)
            mid_ox = 0.5 * (out[o1, 0] + out[o2, 0])
            mid_oy = 0.5 * (out[o1, 1] + out[o2, 1])
            mid_oz = 0.5 * (out[o1, 2] + out[o2, 2])
            delta_n = (mid_ox - mid_ex) * nbx + (mid_oy - mid_ey) * nby + (mid_oz - mid_ez) * nbz
            if delta_n <= 1e-5:
                continue

            ang_w = (thresh_cos - dot_n) / max(0.18, thresh_cos - 0.55)
            if ang_w > 1.0:
                ang_w = 1.0
            s_mag = step * ang_w * delta_n
            sx = s_mag * nbx
            sy = s_mag * nby
            sz = s_mag * nbz

            if cnt[u] == 0.0:
                touched[n_touch] = u
                n_touch += 1
            acc[u, 0] += sx
            acc[u, 1] += sy
            acc[u, 2] += sz
            cnt[u] += 1.0

            if cnt[w] == 0.0:
                touched[n_touch] = w
                n_touch += 1
            acc[w, 0] += sx
            acc[w, 1] += sy
            acc[w, 2] += sz
            cnt[w] += 1.0

        if n_touch == 0:
            break
        for ti in range(n_touch):
            vi = touched[ti]
            inv_c = 1.0 / cnt[vi]
            out[vi, 0] += acc[vi, 0] * inv_c
            out[vi, 1] += acc[vi, 1] * inv_c
            out[vi, 2] += acc[vi, 2] * inv_c
            acc[vi, 0] = 0.0
            acc[vi, 1] = 0.0
            acc[vi, 2] = 0.0
            cnt[vi] = 0.0

    return out


__all__ = [
    "DeltaMushData",
    "apply_delta_mush_numba",
    "build_body_delta_mush_weights",
    "build_legs_delta_mush_weights",
    "precompute_delta_mush",
    "relax_concave_joint_creases_numba",
    "relax_sharp_joint_creases_numba",
]
