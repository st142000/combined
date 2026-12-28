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
    ref_nbr: np.ndarray      # (M,) int32 reference tangent-edge neighbor per active vertex
    deltas: np.ndarray       # (M, 3) float32 tangent-space detail offsets (d_T, d_B, d_N)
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

    is_body = (breg == 0) | (breg == 1) | (breg == 2)
    b_tw_l = BONE_INDEX["forearm_twist_L"]
    b_tw_r = BONE_INDEX["forearm_twist_R"]
    b_la_l = BONE_INDEX["lower_arm_L"]
    b_la_r = BONE_INDEX["lower_arm_R"]
    b_hd_l = BONE_INDEX["hand_L"]
    b_hd_r = BONE_INDEX["hand_R"]

    has_fore = np.any(
        (bone_ids == b_tw_l) | (bone_ids == b_tw_r) | (bone_ids == b_la_l) | (bone_ids == b_la_r),
        axis=1,
    )
    has_hand = np.any((bone_ids == b_hd_l) | (bone_ids == b_hd_r), axis=1)
    is_wrist_carpal = ((breg == 3) | (breg == 4)) & (has_fore | (has_hand & (max_w < 0.94)))

    seed = np.where(
        (is_body | is_wrist_carpal) & (max_w < 0.96),
        np.clip((0.96 - max_w) / 0.28, 0.0, 1.0),
        0.0,
    ).astype(np.float32)

    w = seed.copy()
    for _ in range(max(0, int(n_diffuse))):
        w_next = w.copy()
        for i in range(nv):
            if breg[i] == 5:
                continue
            s0 = int(nbr_offsets[i])
            s1 = int(nbr_offsets[i + 1])
            if s1 > s0:
                m_nb = float(w[nbr_indices[s0:s1]].max()) * 0.72
                if m_nb > w_next[i]:
                    w_next[i] = m_nb
        w = w_next

    w[breg == 5] = 0.0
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
    for ii in range(m):
        vi = int(active_idx[ii])
        s0 = int(off[vi])
        s1 = int(off[vi + 1])
        if s1 > s0:
            nbs = idx[s0:s1]
            d2 = np.sum((v0[nbs].astype(np.float64) - v0[vi].astype(np.float64)) ** 2, axis=1)
            ref_nbr[ii] = int(nbs[int(np.argmax(d2))])
        else:
            ref_nbr[ii] = vi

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
) -> np.ndarray:
    """Applies runtime Tangent-Space Delta Mush over active joint regions."""
    m = active_idx.shape[0]
    if m <= 0 or n_iters <= 0:
        return deformed_verts.copy()

    v_sm = _laplacian_smooth_sparse_numba(
        deformed_verts, nbr_offsets, nbr_indices, active_idx, weights, n_iters, lam,
    )
    t_f, b_f, n_f = _compute_active_tangent_frames_numba(v_sm, sim_tris, active_idx, ref_nbr)

    out = deformed_verts.copy()
    for ii in range(m):
        i = active_idx[ii]
        dt = deltas[ii, 0]
        db = deltas[ii, 1]
        dn = deltas[ii, 2]
        out[i, 0] = v_sm[i, 0] + dt * t_f[ii, 0] + db * b_f[ii, 0] + dn * n_f[ii, 0]
        out[i, 1] = v_sm[i, 1] + dt * t_f[ii, 1] + db * b_f[ii, 1] + dn * n_f[ii, 1]
        out[i, 2] = v_sm[i, 2] + dt * t_f[ii, 2] + db * b_f[ii, 2] + dn * n_f[ii, 2]

    return out


__all__ = [
    "DeltaMushData",
    "apply_delta_mush_numba",
    "build_body_delta_mush_weights",
    "precompute_delta_mush",
]
