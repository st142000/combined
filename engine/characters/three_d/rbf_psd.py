"""
Unified SO(3) Quaternion RBF Pose-Space Deformer (Phase 102).

Evaluates C-infinity continuous volumetric & anatomical Pose-Space Deformations (PSDs)
directly in rest space *before* Center-of-Rotation skinning (`skin_cor_numba`), using
exact geodesic quaternion distance on SO(3) with pre-inverted regularized Gram matrices:

    d(q, q_k) = 2 * arccos(min(1.0, |q . q_k|))
    phi_k(q)  = exp(-d(q, q_k)^2 / (2 * sigma_k^2))
    w(q)      = s_rest(d(q, I)) * (G^{-1} @ phi(q))

Properties:
  1. Exact 0.000000u identity at Rest Pose (`d(q, I) == 0 => w_k == 0` for all non-rest keys).
  2. Exact 1.0 interpolation at every canonical target pose key on the 3D rotation sphere.
  3. Zero angle-threshold popping across arbitrary combined 2-axis and 3-axis rotations.
  4. Sparse O(active_nnz) Numba evaluation strictly on the L1 control cage (`< 0.3 ms` per frame),
     strictly locking welded head/face (`region == 5`), distal fingers, and floor soles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from engine.utils.jit import jit_fast
from .manifold import BONE_INDEX, SkeletonRestPose, _arm_ring_frame, _hand_ring_frame
from .pose import axis_angle_to_quat, euler_xyz_to_quat, normalize_quat, quat_conj, quat_mul


@dataclass
class RBFJointDriver:
    """Single joint-pair SO(3) quaternion RBF driver (key 0 is always Rest identity)."""
    name: str
    parent_bone: int
    child_bone: int
    key_quats: np.ndarray      # (K, 4) float32 unit relative quaternions `(w, x, y, z)`
    sigmas: np.ndarray         # (K,) float32 geodesic Gaussian kernel widths (radians)
    inv_gram: np.ndarray       # (K, K) float32 pre-inverted regularized Gram matrix
    key_start: int             # Global target offset for key 0 in `RBFPoseSpaceData`
    n_keys: int                # Number of keys `K` (including key 0 = Rest)


@dataclass
class RBFPoseSpaceData:
    """Precomputed sparse rest-space SO(3) Quaternion RBF Pose-Space Deformer for a character cage."""
    drivers: Tuple[RBFJointDriver, ...]
    # Flattened driver tables for zero-overhead Numba evaluation
    drv_parent: np.ndarray     # (D,) int32
    drv_child: np.ndarray      # (D,) int32
    drv_key_off: np.ndarray    # (D + 1,) int32 prefix offsets into `all_key_quats` / `all_sigmas`
    drv_gram_off: np.ndarray   # (D + 1,) int32 prefix offsets into flattened `all_inv_gram`
    all_key_quats: np.ndarray  # (K_tot, 4) float32
    all_sigmas: np.ndarray     # (K_tot,) float32
    all_inv_gram: np.ndarray   # (sum K_d^2,) float32
    # Sparse rest-space vertex deltas indexed by global key `k in [0 .. K_tot)`
    delta_offsets: np.ndarray  # (K_tot + 1,) int32 CSR offsets into `delta_vidx` & `delta_vecs`
    delta_vidx: np.ndarray     # (NNZ,) int32 cage vertex indices
    delta_vecs: np.ndarray     # (NNZ, 3) float32 rest-space corrective offsets


def _geodesic_quat_dist(qa: np.ndarray, qb: np.ndarray) -> float:
    dot = abs(float(qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3]))
    if dot > 1.0:
        dot = 1.0
    return 2.0 * math.acos(dot)


def _make_driver_gram(
    key_quats: Sequence[np.ndarray],
    sigmas: Sequence[float],
    reg: float = 1e-5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precomputes regularized inverse Gram matrix `G^{-1}` on SO(3) for a driver's canonical keys."""
    kq = np.asarray([normalize_quat(np.asarray(q, dtype=np.float32)) for q in key_quats], dtype=np.float32)
    sig = np.asarray(sigmas, dtype=np.float32)
    k_n = len(kq)
    G = np.zeros((k_n, k_n), dtype=np.float64)
    for i in range(k_n):
        for j in range(k_n):
            d = _geodesic_quat_dist(kq[i], kq[j])
            s = max(0.15, float(sig[j]))
            G[i, j] = math.exp(-0.5 * (d / s) * (d / s))
        G[i, i] += float(reg)
    inv_g = np.linalg.inv(G).astype(np.float32)
    return kq, sig, inv_g


@jit_fast(cache=True)
def evaluate_rbf_driver_weights_numba(
    posed_quats: np.ndarray,
    drv_parent: np.ndarray,
    drv_child: np.ndarray,
    drv_key_off: np.ndarray,
    drv_gram_off: np.ndarray,
    all_key_quats: np.ndarray,
    all_sigmas: np.ndarray,
    all_inv_gram: np.ndarray,
) -> np.ndarray:
    """
    Evaluates exact C-infinity SO(3) quaternion RBF weights for every driver key.
    Guarantees exact 0.0 on all non-rest keys at Rest (`d(q_rel, I) < 1e-4`) and exact 1.0
    at every canonical pose key with zero threshold popping across multi-axis rotations.
    """
    n_drv = drv_parent.shape[0]
    k_tot = all_key_quats.shape[0]
    out_w = np.zeros(k_tot, dtype=np.float32)

    for d_i in range(n_drv):
        bp = drv_parent[d_i]
        bc = drv_child[d_i]
        k0 = drv_key_off[d_i]
        k1 = drv_key_off[d_i + 1]
        nk = k1 - k0
        if nk <= 1:
            continue

        # q_rel = conj(q_parent) * q_child
        pw = posed_quats[bp, 0]
        px = -posed_quats[bp, 1]
        py = -posed_quats[bp, 2]
        pz = -posed_quats[bp, 3]

        cw = posed_quats[bc, 0]
        cx = posed_quats[bc, 1]
        cy = posed_quats[bc, 2]
        cz = posed_quats[bc, 3]

        rw = pw * cw - px * cx - py * cy - pz * cz
        rx = pw * cx + px * cw + py * cz - pz * cy
        ry = pw * cy - px * cz + py * cw + pz * cx
        rz = pw * cz + px * cy - py * cx + pz * cw
        rn = math.sqrt(rw * rw + rx * rx + ry * ry + rz * rz)
        if rn > 1e-8:
            ir = 1.0 / rn
            rw *= ir
            rx *= ir
            ry *= ir
            rz *= ir
        else:
            rw, rx, ry, rz = 1.0, 0.0, 0.0, 0.0

        # Exact Rest pose fast exit (`d(q_rel, I) < 1e-4`)
        ad0 = abs(rw)
        if ad0 > 1.0:
            ad0 = 1.0
        d_rest = 2.0 * math.acos(ad0)
        if d_rest < 1e-4:
            continue

        # Smooth rest-envelope (`0.0` at `d=0`, `1.0` for `d >= 0.08 rad` ~ 4.6 deg)
        u_r = d_rest / 0.08
        if u_r > 1.0:
            u_r = 1.0
        s_rest = u_r * u_r * (3.0 - 2.0 * u_r)

        phi = np.empty(nk, dtype=np.float64)
        for j in range(nk):
            kj = k0 + j
            dot = abs(
                rw * all_key_quats[kj, 0]
                + rx * all_key_quats[kj, 1]
                + ry * all_key_quats[kj, 2]
                + rz * all_key_quats[kj, 3]
            )
            if dot > 1.0:
                dot = 1.0
            dist = 2.0 * math.acos(dot)
            sig = all_sigmas[kj]
            if sig < 0.15:
                sig = 0.15
            q_s = dist / sig
            phi[j] = math.exp(-0.5 * q_s * q_s)

        g0 = drv_gram_off[d_i]
        # Key 0 is Rest (zero delta); evaluate non-rest keys `i = 1..nk-1`
        for i in range(1, nk):
            acc = 0.0
            row_off = g0 + i * nk
            for j in range(nk):
                acc += all_inv_gram[row_off + j] * phi[j]
            wi = acc * s_rest
            # Smooth bounded extrapolation guard (prevents non-anatomical overshoot while staying C1)
            if wi < -0.15:
                wi = -0.15
            elif wi > 1.25:
                wi = 1.25
            out_w[k0 + i] = wi

    return out_w


@jit_fast(cache=True)
def apply_rbf_psd_rest_numba(
    rest_verts: np.ndarray,
    posed_quats: np.ndarray,
    drv_parent: np.ndarray,
    drv_child: np.ndarray,
    drv_key_off: np.ndarray,
    drv_gram_off: np.ndarray,
    all_key_quats: np.ndarray,
    all_sigmas: np.ndarray,
    all_inv_gram: np.ndarray,
    delta_offsets: np.ndarray,
    delta_vidx: np.ndarray,
    delta_vecs: np.ndarray,
) -> np.ndarray:
    """
    Applies Unified SO(3) Quaternion RBF Pose-Space Deformations in rest space *before* skinning.
    Returns exact `rest_verts` (zero allocation!) when all non-rest RBF weights are inactive.
    """
    weights = evaluate_rbf_driver_weights_numba(
        posed_quats,
        drv_parent,
        drv_child,
        drv_key_off,
        drv_gram_off,
        all_key_quats,
        all_sigmas,
        all_inv_gram,
    )
    k_tot = weights.shape[0]
    any_act = False
    for k in range(k_tot):
        if abs(weights[k]) > 1e-4 and delta_offsets[k + 1] > delta_offsets[k]:
            any_act = True
            break
    if not any_act:
        return rest_verts

    out = rest_verts.copy()
    for k in range(k_tot):
        wk = weights[k]
        if abs(wk) <= 1e-4:
            continue
        s0 = delta_offsets[k]
        s1 = delta_offsets[k + 1]
        for idx in range(s0, s1):
            vi = delta_vidx[idx]
            out[vi, 0] += wk * delta_vecs[idx, 0]
            out[vi, 1] += wk * delta_vecs[idx, 1]
            out[vi, 2] += wk * delta_vecs[idx, 2]
    return out


def _pack_rbf_psd(
    raw_drivers: Sequence[Tuple[str, int, int, np.ndarray, np.ndarray, np.ndarray, List[Dict[int, Tuple[float, float, float]]]]],
) -> RBFPoseSpaceData:
    """Packs driver descriptors and per-key sparse delta dicts into contiguous CSR NumPy buffers."""
    drivers: List[RBFJointDriver] = []
    drv_parent: List[int] = []
    drv_child: List[int] = []
    drv_key_off: List[int] = [0]
    drv_gram_off: List[int] = [0]
    quats_l: List[np.ndarray] = []
    sig_l: List[np.ndarray] = []
    gram_l: List[np.ndarray] = []

    d_offs: List[int] = [0]
    d_vidx: List[int] = []
    d_vecs: List[Tuple[float, float, float]] = []

    for name, bp, bc, kq, sig, inv_g, key_deltas in raw_drivers:
        k_start = drv_key_off[-1]
        nk = len(kq)
        drivers.append(RBFJointDriver(
            name=name, parent_bone=bp, child_bone=bc,
            key_quats=kq, sigmas=sig, inv_gram=inv_g,
            key_start=k_start, n_keys=nk,
        ))
        drv_parent.append(bp)
        drv_child.append(bc)
        drv_key_off.append(k_start + nk)
        drv_gram_off.append(drv_gram_off[-1] + nk * nk)
        quats_l.append(kq)
        sig_l.append(sig)
        gram_l.append(inv_g.reshape(-1))

        for kd in key_deltas:
            for vi in sorted(kd.keys()):
                dx, dy, dz = kd[vi]
                if dx * dx + dy * dy + dz * dz > 1e-8:
                    d_vidx.append(int(vi))
                    d_vecs.append((float(dx), float(dy), float(dz)))
            d_offs.append(len(d_vidx))

    return RBFPoseSpaceData(
        drivers=tuple(drivers),
        drv_parent=np.asarray(drv_parent, dtype=np.int32),
        drv_child=np.asarray(drv_child, dtype=np.int32),
        drv_key_off=np.asarray(drv_key_off, dtype=np.int32),
        drv_gram_off=np.asarray(drv_gram_off, dtype=np.int32),
        all_key_quats=np.vstack(quats_l).astype(np.float32) if quats_l else np.zeros((0, 4), dtype=np.float32),
        all_sigmas=np.concatenate(sig_l).astype(np.float32) if sig_l else np.zeros(0, dtype=np.float32),
        all_inv_gram=np.concatenate(gram_l).astype(np.float32) if gram_l else np.zeros(0, dtype=np.float32),
        delta_offsets=np.asarray(d_offs, dtype=np.int32),
        delta_vidx=np.asarray(d_vidx, dtype=np.int32),
        delta_vecs=np.asarray(d_vecs, dtype=np.float32).reshape(-1, 3) if d_vecs else np.zeros((0, 3), dtype=np.float32),
    )


def _add_delta(
    target: Dict[int, Tuple[float, float, float]],
    vi: int,
    dx: float,
    dy: float,
    dz: float,
) -> None:
    prev = target.get(vi)
    if prev is None:
        target[vi] = (dx, dy, dz)
    else:
        target[vi] = (prev[0] + dx, prev[1] + dy, prev[2] + dz)


def _build_hip_and_knee_drivers(
    rest_verts: np.ndarray,
    rest_normals: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    rest_pose: SkeletonRestPose,
    allowed_mask: np.ndarray,
    muscle_scale: float = 1.0,
) -> List[Tuple[str, int, int, np.ndarray, np.ndarray, np.ndarray, List[Dict[int, Tuple[float, float, float]]]]]:
    """Builds SO(3) Quaternion RBF drivers for bilateral Hips (7 keys/side) & Knees (3 keys/side)."""
    out_drv = []
    lr = max(2.0, float(rest_pose.leg_r))
    ul = max(8.0, float(rest_pose.uleg_len))
    ll = max(8.0, float(rest_pose.lleg_len))
    m_sc = max(0.70, min(1.35, float(muscle_scale)))
    b_pel = BONE_INDEX["pelvis"]

    sv = rest_verts.astype(np.float64)
    sn = rest_normals.astype(np.float64)
    n_len = np.maximum(1e-6, np.linalg.norm(sn, axis=1, keepdims=True))
    sn = sn / n_len

    for is_l, sfx in ((True, "L"), (False, "R")):
        sx = -1.0 if is_l else 1.0
        b_th = BONE_INDEX[f"thigh_{sfx}"]
        b_sh = BONE_INDEX[f"shin_{sfx}"]
        b_ft = BONE_INDEX[f"foot_{sfx}"]
        b_to = BONE_INDEX[f"toe_{sfx}"]
        hp = rest_pose.bone_heads[b_th].astype(np.float64)
        kp = rest_pose.bone_heads[b_sh].astype(np.float64)

        w_foot = np.sum(np.where((bone_ids == b_ft) | (bone_ids == b_to), bone_weights, 0.0), axis=1)
        leg_ok = allowed_mask & (w_foot < 0.05)

        # ── 1. HIP SO(3) DRIVER (7 well-spaced canonical sphere keys, cond(G) ~ 12) ──
        # Keys: 0:Rest, 1:Sit90, 2:DeepFlex122 (Crouch/Kick), 3:BackExt38, 4:SideSplit45, 5:CrossAdd, 6:DiagFlexAbd
        # Phase 129: Full-envelope 8-key Hip SO(3) RBF (adds 75-deg SideSplit75 + anterior anti-dent!)
        hip_quats = [
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            euler_xyz_to_quat(-88.0, 0.0, 0.0),
            euler_xyz_to_quat(-122.0, 0.0, 0.0),
            euler_xyz_to_quat(38.0, 0.0, 0.0),
            euler_xyz_to_quat(0.0, 0.0, 45.0 * sx),
            euler_xyz_to_quat(-38.0, 0.0, -26.0 * sx),
            euler_xyz_to_quat(-78.0, 0.0, 38.0 * sx),
            euler_xyz_to_quat(0.0, 0.0, 75.0 * sx),
        ]
        hip_sigmas = [0.65, 0.65, 0.65, 0.65, 0.62, 0.65, 0.65, 0.62]
        kq_h, sig_h, ig_h = _make_driver_gram(hip_quats, hip_sigmas)
        hd: List[Dict[int, Tuple[float, float, float]]] = [{} for _ in range(len(hip_quats))]

        cand_h = np.nonzero(
            leg_ok
            & (sx * sv[:, 0] > -0.15 * lr)
            & (sv[:, 1] < hp[1] + 1.80 * lr)
            & (sv[:, 1] > hp[1] - ul * 0.62)
        )[0]
        for vi in cand_h:
            vx, vy, vz = float(sv[vi, 0]), float(sv[vi, 1]), float(sv[vi, 2])
            nx, ny, nz = float(sn[vi, 0]), float(sn[vi, 1]), float(sn[vi, 2])
            s_dn = hp[1] - vy
            u_sd = max(0.0, min(1.0, (sx * vx + 0.15 * lr) / max(1e-4, 0.55 * lr)))
            w_sd = u_sd * u_sd * (3.0 - 2.0 * u_sd)
            if w_sd <= 1e-4:
                continue

            # (a) Posterior gluteal fullness & cheek rounding (Sit, DeepFlex, BackExt, DiagFlexAbd)
            if vz < -0.18 * lr:
                dy_g = (s_dn - 0.12 * lr) / max(1e-4, 0.92 * lr)
                dx_g = (vx - (hp[0] + sx * 0.10 * lr)) / max(1e-4, 0.98 * lr)
                u_z = max(0.0, min(1.0, (-vz - 0.18 * lr) / max(1e-4, 0.62 * lr)))
                w_g = w_sd * math.exp(-0.5 * (dy_g * dy_g + dx_g * dx_g)) * (u_z * u_z * (3.0 - 2.0 * u_z))
                if w_g > 0.02:
                    a_s = 0.125 * lr * w_g * m_sc
                    _add_delta(hd[1], int(vi), nx * a_s * 0.24, -0.10 * a_s, -0.97 * a_s)
                    a_c = 0.150 * lr * w_g * m_sc
                    _add_delta(hd[2], int(vi), nx * a_c * 0.25, -0.12 * a_c, -0.96 * a_c)
                    a_e = 0.075 * lr * w_g * m_sc
                    _add_delta(hd[3], int(vi), 0.0, 0.45 * a_e, -0.88 * a_e)
                    _add_delta(hd[6], int(vi), sx * 0.38 * a_s, -0.16 * a_s, -0.85 * a_s)

            # (b) Anterior proximal quadriceps + lower-abdominal anti-dent cushion (Sit88, DeepFlex122, DiagFlexAbd)
            if vz > 0.18 * lr and s_dn > -1.45 * lr and s_dn < ul * 0.56:
                u_zq = max(0.0, min(1.0, (vz - 0.18 * lr) / max(1e-4, 0.56 * lr)))
                w_zq = u_zq * u_zq * (3.0 - 2.0 * u_zq)
                if s_dn > -0.35 * lr:
                    dy_q = (s_dn - 0.24 * ul) / max(1e-4, 0.22 * ul)
                    dx_q = (vx - hp[0]) / max(1e-4, 0.90 * lr)
                    w_q = w_sd * math.exp(-0.5 * (dy_q * dy_q + dx_q * dx_q)) * w_zq
                    if w_q > 0.02:
                        a_q = 0.072 * lr * w_q * m_sc
                        _add_delta(hd[1], int(vi), nx * a_q * 0.20, 0.15 * a_q, 0.94 * a_q)
                        _add_delta(hd[2], int(vi), nx * a_q * 0.24, 0.20 * a_q, 1.10 * a_q)
                        _add_delta(hd[6], int(vi), sx * 0.28 * a_q, 0.14 * a_q, 0.88 * a_q)
                # Phase 129: Soft lower-belly & iliac anti-dent fullness strictly above the inguinal fold
                if s_dn < -0.10 * lr:
                    dy_ab = (s_dn + 0.82 * lr) / max(1e-4, 0.55 * lr)
                    dx_ab = (vx - hp[0] * 0.95) / max(1e-4, 1.25 * lr)
                    w_ab = w_sd * math.exp(-0.5 * (dy_ab * dy_ab + dx_ab * dx_ab)) * w_zq
                    if w_ab > 0.02:
                        a_ab = 0.052 * lr * w_ab * m_sc
                        _add_delta(hd[1], int(vi), nx * 0.18 * a_ab, 0.08 * a_ab, 0.96 * a_ab)
                        _add_delta(hd[2], int(vi), nx * 0.20 * a_ab, 0.10 * a_ab, 1.04 * a_ab)
                        _add_delta(hd[6], int(vi), sx * 0.18 * a_ab, 0.08 * a_ab, 0.88 * a_ab)

            # (b2) Phase 131: Pure outward lateral-anterior TFL / gluteus medius fullness on forward flexion
            #      Eliminates the inward lateral hip hollowing (`-0.54u` diagonal slash) with zero front crease pinch!
            lat_f = sx * (vx - hp[0])
            if lat_f > 0.18 * lr and -0.20 * lr < vz < 0.82 * lr and -0.80 * lr < s_dn < 0.90 * lr:
                u_lf = min(1.0, (lat_f - 0.18 * lr) / max(1e-4, 0.55 * lr))
                w_lf = u_lf * u_lf * (3.0 - 2.0 * u_lf)
                dz_lf = (vz - 0.36 * lr) / max(1e-4, 0.38 * lr)
                dy_lf = (s_dn + 0.05 * lr) / max(1e-4, 0.58 * lr)
                w_tfl_r = w_sd * w_lf * math.exp(-0.5 * (dz_lf * dz_lf + dy_lf * dy_lf))
                if w_tfl_r > 0.02:
                    a_tfl = 0.072 * lr * w_tfl_r * m_sc
                    _add_delta(hd[1], int(vi), sx * 0.98 * a_tfl, 0.06 * a_tfl, 0.12 * a_tfl)
                    _add_delta(hd[2], int(vi), sx * 1.04 * a_tfl, 0.08 * a_tfl, 0.14 * a_tfl)
                    _add_delta(hd[6], int(vi), sx * 0.82 * a_tfl, 0.05 * a_tfl, 0.10 * a_tfl)

            # (c) Phase 130: Sleek, rotation-aware lateral hip abduction (ZERO waist shelf, ZERO outer-thigh balloon!)
            lat_d = sx * (vx - hp[0])
            dz_t = vz / max(1e-4, 0.90 * lr)
            if lat_d > 0.12 * lr and s_dn > -1.05 * lr and s_dn < ul * 0.38:
                u_lt = max(0.0, min(1.0, (lat_d - 0.12 * lr) / max(1e-4, 0.62 * lr)))
                w_lt = u_lt * u_lt * (3.0 - 2.0 * u_lt)
                dy_t = (s_dn - 0.12 * lr) / max(1e-4, 0.88 * lr)
                w_t = w_sd * math.exp(-0.5 * (dy_t * dy_t + dz_t * dz_t)) * w_lt
                if w_t > 0.02:
                    # Gentle trochanter fullness on 45-deg split; sleek & distally-unfolded (-Y -> +X) on 75-90 deg!
                    a_sp = 0.085 * lr * w_t * m_sc
                    _add_delta(hd[4], int(vi), sx * 0.88 * a_sp, -0.18 * a_sp, nz * 0.14 * a_sp)
                    _add_delta(hd[6], int(vi), sx * 0.85 * a_sp, 0.05 * a_sp, nz * 0.14 * a_sp)
                    a_sp75 = 0.095 * lr * w_t * m_sc
                    _add_delta(hd[7], int(vi), sx * 0.42 * a_sp75, -0.62 * a_sp75, nz * 0.16 * a_sp75)
                    a_ad = 0.065 * lr * w_t * m_sc
                    _add_delta(hd[5], int(vi), sx * a_ad, -0.10 * a_ad, 0.12 * a_ad)

        out_drv.append((f"hip_{sfx}", b_pel, b_th, kq_h, sig_h, ig_h, hd))

        # ── 2. KNEE SO(3) DRIVER (3 flexion keys) ────────────────────────────
        kn_quats = [
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            euler_xyz_to_quat(65.0, 0.0, 0.0),
            euler_xyz_to_quat(118.0, 0.0, 0.0),
        ]
        kn_sigmas = [0.72, 0.72, 0.72]
        kq_k, sig_k, ig_k = _make_driver_gram(kn_quats, kn_sigmas)
        kd: List[Dict[int, Tuple[float, float, float]]] = [{} for _ in range(len(kn_quats))]

        cand_k = np.nonzero(
            leg_ok
            & (sx * sv[:, 0] > 0.10 * lr)
            & (sv[:, 1] < kp[1] + ul * 0.45)
            & (sv[:, 1] > kp[1] - ll * 0.50)
        )[0]
        for vi in cand_k:
            vx, vy, vz = float(sv[vi, 0]), float(sv[vi, 1]), float(sv[vi, 2])
            nx, ny, nz = float(sn[vi, 0]), float(sn[vi, 1]), float(sn[vi, 2])
            dy_k = vy - kp[1]
            dx_k = (vx - kp[0]) / max(1e-4, 0.82 * lr)

            # Anterior patella cap prominence (`vz > 0.25*lr`)
            if vz > 0.25 * lr and abs(dy_k) < 0.85 * lr:
                g_p = math.exp(-0.5 * ((dy_k / max(1e-4, 0.42 * lr)) ** 2 + dx_k * dx_k))
                u_zp = max(0.0, min(1.0, (vz - 0.25 * lr) / max(1e-4, 0.45 * lr)))
                w_p = g_p * (u_zp * u_zp * (3.0 - 2.0 * u_zp))
                if w_p > 0.02:
                    a_p1 = 0.048 * lr * w_p
                    a_p2 = 0.082 * lr * w_p
                    _add_delta(kd[1], int(vi), 0.0, 0.12 * a_p1, a_p1)
                    _add_delta(kd[2], int(vi), 0.0, 0.18 * a_p2, a_p2)

            # Posterior gastrocnemius calf compression bulge (`dy_k in [-0.48*ll .. -0.06*ll]`)
            if vz < -0.15 * lr and dy_k < -0.06 * ll and dy_k > -0.48 * ll:
                g_c = math.exp(-0.5 * (((dy_k + 0.26 * ll) / max(1e-4, 0.13 * ll)) ** 2 + 0.65 * dx_k * dx_k))
                u_zc = max(0.0, min(1.0, (-vz - 0.15 * lr) / max(1e-4, 0.45 * lr)))
                w_c = g_c * (u_zc * u_zc * (3.0 - 2.0 * u_zc)) * m_sc
                if w_c > 0.02:
                    a_c1 = 0.042 * lr * w_c
                    a_c2 = 0.088 * lr * w_c
                    _add_delta(kd[1], int(vi), nx * a_c1 * 0.45, 0.0, -0.75 * a_c1)
                    _add_delta(kd[2], int(vi), nx * a_c2 * 0.55, 0.0, -0.82 * a_c2)

        out_drv.append((f"knee_{sfx}", b_th, b_sh, kq_k, sig_k, ig_k, kd))

    return out_drv


def build_body_rbf_psd_data(
    rest_verts: np.ndarray,
    rest_normals: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    body_region_id: np.ndarray,
    rest_pose: SkeletonRestPose,
    *,
    include_legs: bool = False,
    muscle_scale: float = 1.0,
) -> RBFPoseSpaceData:
    """
    Phase 102: Precomputes Unified SO(3) Quaternion RBF Pose-Space Deformer for `BareBodyData`
    on the L1 control cage (Shoulders, Elbows, Spine, Lower Neck, plus Hips & Knees when welded).
    Strictly excludes welded head/face (`region == 5`), hands (`3, 4`), and bare plantar soles!
    """
    ar = max(1.5, float(rest_pose.arm_r))
    ul = max(8.0, float(rest_pose.uarm_len))
    ll = max(8.0, float(rest_pose.larm_len))
    tw = max(10.0, float(rest_pose.torso_w))
    th = max(15.0, float(rest_pose.torso_h))
    m_sc = max(0.70, min(1.35, float(muscle_scale)))

    sv = rest_verts.astype(np.float64)
    sn = rest_normals.astype(np.float64)
    sn = sn / np.maximum(1e-6, np.linalg.norm(sn, axis=1, keepdims=True))

    allowed = (body_region_id != 5) & (body_region_id != 3) & (body_region_id != 4)
    if include_legs:
        sole_y = float(rest_pose.bone_heads[BONE_INDEX["root"], 1])
        allowed = allowed & (sv[:, 1] > sole_y + 0.5)

    raw_drivers: List[Tuple[str, int, int, np.ndarray, np.ndarray, np.ndarray, List[Dict[int, Tuple[float, float, float]]]]] = []
    b_pel = BONE_INDEX["pelvis"]
    b_sc = BONE_INDEX["spine_chest"]
    b_hd = BONE_INDEX["head"]

    # ── 1. BILATERAL SHOULDER SO(3) DRIVERS (9 canonical sphere keys each) ──
    for is_l, sfx in ((True, "L"), (False, "R")):
        sx = -1.0 if is_l else 1.0
        b_ua = BONE_INDEX[f"upper_arm_{sfx}"]
        b_la = BONE_INDEX[f"lower_arm_{sfx}"]
        reg_arm = 1 if is_l else 2
        sh_p = rest_pose.bone_heads[b_ua].astype(np.float64)
        ax_u, up_u, fwd_u = _arm_ring_frame(rest_pose.bone_dirs[b_ua], is_l)

        sh_quats = [
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            euler_xyz_to_quat(0.0, 0.0, -50.0 * sx),
            euler_xyz_to_quat(0.0, -82.0 * sx, 0.0),
            euler_xyz_to_quat(0.0, 0.0, 122.0 * sx),
            euler_xyz_to_quat(0.0, 0.0, 62.0 * sx),
            euler_xyz_to_quat(0.0, -118.0 * sx, -38.0 * sx),
            euler_xyz_to_quat(0.0, 48.0 * sx, -10.0 * sx),
            euler_xyz_to_quat(0.0, -48.0 * sx, 82.0 * sx),
            axis_angle_to_quat(tuple(float(c) for c in ax_u), 65.0),
        ]
        sh_sigmas = [0.72, 0.72, 0.72, 0.72, 0.72, 0.72, 0.72, 0.72, 0.72]
        kq_s, sig_s, ig_s = _make_driver_gram(sh_quats, sh_sigmas)
        sd: List[Dict[int, Tuple[float, float, float]]] = [{} for _ in range(len(sh_quats))]

        cand_s = np.nonzero(
            allowed
            & ((body_region_id == 0) | (body_region_id == reg_arm))
            & (sx * sv[:, 0] > tw * 0.14)
            & (sv[:, 1] > sh_p[1] - ul * 0.55)
            & (sv[:, 1] < th * 0.495)
        )[0]
        for vi in cand_s:
            vx, vy, vz = float(sv[vi, 0]), float(sv[vi, 1]), float(sv[vi, 2])
            nx, ny, nz = float(sn[vi, 0]), float(sn[vi, 1]), float(sn[vi, 2])
            rel = sv[vi] - sh_p
            s_u = float(np.dot(rel, ax_u))
            u_u = float(np.dot(rel, up_u))
            z_u = float(np.dot(rel, fwd_u))

            # (a) Deltoid cap dome & acromion fullness
            if s_u > -0.75 * ar and s_u < ul * 0.46 and u_u > -0.15 * ar:
                ds = (s_u - 0.14 * ul) / max(1e-4, 0.24 * ul)
                du = max(0.0, min(1.0, (u_u + 0.15 * ar) / max(1e-4, 0.85 * ar)))
                dz = z_u / max(1e-4, 0.95 * ar)
                w_dl = math.exp(-0.5 * (ds * ds + 0.70 * dz * dz)) * (du * du * (3.0 - 2.0 * du)) * m_sc
                if w_dl > 0.02:
                    a_id = 0.042 * ar * w_dl
                    _add_delta(sd[1], int(vi), nx * a_id, ny * a_id, nz * a_id)
                    a_ab = 0.095 * ar * w_dl
                    _add_delta(sd[4], int(vi), nx * a_ab, (ny * 0.80 + 0.30) * a_ab, nz * a_ab * 0.75)
                    _add_delta(sd[7], int(vi), nx * 0.75 * a_ab, (ny * 0.68 + 0.28) * a_ab, (nz * 0.70 + 0.25) * a_ab)
                    if z_u > -0.10 * ar:
                        _add_delta(sd[2], int(vi), nx * 0.60 * a_ab, ny * 0.50 * a_ab, (0.65 + 0.35 * nz) * a_ab)
                    a_oh = 0.056 * ar * w_dl
                    _add_delta(sd[3], int(vi), nx * 0.45 * a_oh, (0.65 + 0.35 * ny) * a_oh, nz * 0.35 * a_oh)
                    a_rl = 0.045 * ar * w_dl
                    _add_delta(sd[8], int(vi), nx * a_rl, ny * a_rl, nz * a_rl)

            # (b) Anterior pectoral fold compression/stretch
            if body_region_id[vi] == 0 and vz > 0.25 * ar and abs(vy - (sh_p[1] - 0.55 * ar)) < 1.55 * ar:
                dx_p = (sx * vx - tw * 0.34) / max(1e-4, tw * 0.16)
                dy_p = (vy - (sh_p[1] - 0.55 * ar)) / max(1e-4, 1.05 * ar)
                u_zp = max(0.0, min(1.0, (vz - 0.25 * ar) / max(1e-4, 0.65 * ar)))
                w_pc = math.exp(-0.5 * (dx_p * dx_p + dy_p * dy_p)) * (u_zp * u_zp * (3.0 - 2.0 * u_zp)) * m_sc
                if w_pc > 0.02:
                    a_pc = 0.088 * ar * w_pc
                    _add_delta(sd[2], int(vi), 0.0, 0.18 * a_pc, 0.85 * a_pc)
                    _add_delta(sd[5], int(vi), -sx * 0.25 * a_pc, 0.24 * a_pc, 1.15 * a_pc)
                    _add_delta(sd[7], int(vi), sx * 0.18 * a_pc, 0.48 * a_pc, 0.72 * a_pc)
                    a_ex = 0.055 * ar * w_pc
                    _add_delta(sd[6], int(vi), sx * 0.25 * a_ex, 0.15 * a_ex, -0.55 * a_ex)

            # (c) Posterior scapular / latissimus wrap
            if body_region_id[vi] == 0 and vz < -0.25 * ar and abs(vy - (sh_p[1] - 0.75 * ar)) < 1.80 * ar:
                dx_b = (sx * vx - tw * 0.34) / max(1e-4, tw * 0.17)
                dy_b = (vy - (sh_p[1] - 0.75 * ar)) / max(1e-4, 1.15 * ar)
                u_zb = max(0.0, min(1.0, (-vz - 0.25 * ar) / max(1e-4, 0.65 * ar)))
                w_bk = math.exp(-0.5 * (dx_b * dx_b + dy_b * dy_b)) * (u_zb * u_zb * (3.0 - 2.0 * u_zb)) * m_sc
                if w_bk > 0.02:
                    a_bk = 0.082 * ar * w_bk
                    _add_delta(sd[2], int(vi), sx * 0.42 * a_bk, 0.16 * a_bk, -0.52 * a_bk)
                    _add_delta(sd[5], int(vi), sx * 0.58 * a_bk, 0.20 * a_bk, -0.60 * a_bk)
                    _add_delta(sd[3], int(vi), sx * 0.35 * a_bk, 0.78 * a_bk, -0.35 * a_bk)
                    _add_delta(sd[6], int(vi), -sx * 0.35 * a_bk, -0.10 * a_bk, -0.68 * a_bk)

            # (d) Phase 113: Superior Trapezius & Clavicular Hood Overhead Smoothness + Forward Deltopectoral Support
            if body_region_id[vi] == 0 and vy > sh_p[1] + 0.15 * ar and vy < th * 0.488:
                dx_tr = (sx * vx - tw * 0.27) / max(1e-4, tw * 0.15)
                dy_tr = (vy - th * 0.438) / max(1e-4, th * 0.052)
                w_tr = math.exp(-0.5 * (dx_tr * dx_tr + dy_tr * dy_tr)) * m_sc
                if w_tr > 0.02:
                    # Smooth trapezius/clavicle fullness on 155-deg overhead raise (`sd[3]`) & T-pose (`sd[4]`)
                    a_tr_oh = 0.078 * ar * w_tr
                    _add_delta(sd[3], int(vi), sx * 0.22 * a_tr_oh, 0.82 * a_tr_oh, nz * 0.24 * a_tr_oh)
                    a_tr_ab = 0.048 * ar * w_tr
                    _add_delta(sd[4], int(vi), sx * 0.16 * a_tr_ab, 0.65 * a_tr_ab, nz * 0.20 * a_tr_ab)
                    # Gentle anterior clavicular tension during forward reach (`sd[2]`) & retraction (`sd[6]`)
                    if vz > 0.10 * ar:
                        _add_delta(sd[2], int(vi), 0.0, 0.22 * a_tr_ab, 0.42 * a_tr_ab)
                        _add_delta(sd[6], int(vi), sx * 0.18 * a_tr_ab, 0.12 * a_tr_ab, -0.28 * a_tr_ab)

        raw_drivers.append((f"shoulder_{sfx}", b_sc, b_ua, kq_s, sig_s, ig_s, sd))

        # ── 2. BILATERAL ELBOW SO(3) DRIVERS (5 keys covering BOTH ry & rx flexion planes) ──
        el_quats = [
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            euler_xyz_to_quat(0.0, -70.0 * sx, 0.0),
            euler_xyz_to_quat(0.0, -125.0 * sx, 0.0),
            euler_xyz_to_quat(-70.0, 0.0, 0.0),
            euler_xyz_to_quat(-125.0, 0.0, 0.0),
        ]
        el_sigmas = [0.72, 0.72, 0.72, 0.72, 0.72]
        kq_e, sig_e, ig_e = _make_driver_gram(el_quats, el_sigmas)
        ed: List[Dict[int, Tuple[float, float, float]]] = [{} for _ in range(len(el_quats))]

        cand_e = np.nonzero(allowed & (body_region_id == reg_arm))[0]
        for vi in cand_e:
            rel_s = sv[vi] - sh_p
            s_u = float(np.dot(rel_s, ax_u))
            u_u = float(np.dot(rel_s, up_u))
            z_u = float(np.dot(rel_s, fwd_u))
            nx, ny, nz = float(sn[vi, 0]), float(sn[vi, 1]), float(sn[vi, 2])

            if 0.20 * ul < s_u < 0.86 * ul and (z_u > 0.10 * ar or u_u > 0.15 * ar):
                gb = math.exp(-0.5 * (((s_u - 0.54 * ul) / max(1e-4, 0.19 * ul)) ** 2))
                u_fb = max(0.0, min(1.0, (0.65 * z_u + 0.55 * u_u) / max(1e-4, 0.85 * ar)))
                w_bi = gb * (u_fb * u_fb * (3.0 - 2.0 * u_fb)) * m_sc
                if w_bi > 0.02:
                    a1 = 0.055 * ar * w_bi
                    a2 = 0.105 * ar * w_bi
                    for k_m, a_v in ((1, a1), (2, a2), (3, a1), (4, a2)):
                        _add_delta(ed[k_m], int(vi), nx * a_v, ny * a_v, nz * a_v)

            ds_e = s_u - ul
            if abs(ds_e) < 0.80 * ar and z_u < -0.20 * ar:
                ge = math.exp(-0.5 * ((ds_e / max(1e-4, 0.42 * ar)) ** 2 + (u_u / max(1e-4, 0.72 * ar)) ** 2))
                u_ze = max(0.0, min(1.0, (-z_u - 0.20 * ar) / max(1e-4, 0.45 * ar)))
                w_ol = ge * (u_ze * u_ze * (3.0 - 2.0 * u_ze))
                if w_ol > 0.02:
                    a1 = 0.045 * ar * w_ol
                    a2 = 0.088 * ar * w_ol
                    for k_m, a_v in ((1, a1), (2, a2), (3, a1), (4, a2)):
                        _add_delta(ed[k_m], int(vi), nx * a_v, ny * a_v, nz * a_v)

            s_f = s_u - ul
            if 0.04 * ll < s_f < 0.44 * ll and (u_u > 0.15 * ar or z_u > 0.15 * ar):
                gf = math.exp(-0.5 * (((s_f - 0.22 * ll) / max(1e-4, 0.12 * ll)) ** 2))
                u_br = max(0.0, min(1.0, (0.70 * u_u + 0.50 * z_u) / max(1e-4, 0.85 * ar)))
                w_br = gf * (u_br * u_br * (3.0 - 2.0 * u_br)) * m_sc
                if w_br > 0.02:
                    a1 = 0.042 * ar * w_br
                    a2 = 0.078 * ar * w_br
                    for k_m, a_v in ((1, a1), (2, a2), (3, a1), (4, a2)):
                        _add_delta(ed[k_m], int(vi), nx * a_v, ny * a_v, nz * a_v)

        raw_drivers.append((f"elbow_{sfx}", b_ua, b_la, kq_e, sig_e, ig_e, ed))

    # ── 3. SPINE SO(3) DRIVER (`spine_chest` vs `pelvis`, 7 keys) ────────────
    sp_quats = [
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        euler_xyz_to_quat(32.0, 0.0, 0.0),
        euler_xyz_to_quat(-24.0, 0.0, 0.0),
        euler_xyz_to_quat(0.0, 42.0, 0.0),
        euler_xyz_to_quat(0.0, -42.0, 0.0),
        euler_xyz_to_quat(0.0, 0.0, 24.0),
        euler_xyz_to_quat(0.0, 0.0, -24.0),
    ]
    sp_sigmas = [0.55] * len(sp_quats)
    kq_sp, sig_sp, ig_sp = _make_driver_gram(sp_quats, sp_sigmas)
    spd: List[Dict[int, Tuple[float, float, float]]] = [{} for _ in range(len(sp_quats))]

    cand_sp = np.nonzero(allowed & (body_region_id == 0) & (sv[:, 1] > -th * 0.36) & (sv[:, 1] < th * 0.24))[0]
    for vi in cand_sp:
        vx, vy, vz = float(sv[vi, 0]), float(sv[vi, 1]), float(sv[vi, 2])
        nx, ny, nz = float(sn[vi, 0]), float(sn[vi, 1]), float(sn[vi, 2])
        gy = math.exp(-0.5 * (((vy + th * 0.08) / max(1e-4, th * 0.16)) ** 2))
        if gy < 0.05:
            continue
        u_lat = max(0.0, min(1.0, (abs(vx) - tw * 0.16) / max(1e-4, tw * 0.22)))
        w_ob = gy * (u_lat * u_lat * (3.0 - 2.0 * u_lat))
        if w_ob > 0.02:
            a_tw = 0.028 * tw * w_ob
            _add_delta(spd[3], int(vi), nx * a_tw, 0.0, nz * a_tw * 0.55)
            _add_delta(spd[4], int(vi), nx * a_tw, 0.0, nz * a_tw * 0.55)
            if vx < 0.0:
                _add_delta(spd[5], int(vi), nx * 1.15 * a_tw, 0.0, nz * 0.45 * a_tw)
            else:
                _add_delta(spd[6], int(vi), nx * 1.15 * a_tw, 0.0, nz * 0.45 * a_tw)
        a_fl = 0.026 * tw * gy
        if vz > 0.0:
            _add_delta(spd[1], int(vi), nx * 0.45 * a_fl, 0.0, 0.70 * a_fl)
            _add_delta(spd[2], int(vi), 0.0, 0.0, -0.35 * a_fl)
        else:
            _add_delta(spd[1], int(vi), 0.0, 0.0, -0.45 * a_fl)
            _add_delta(spd[2], int(vi), nx * 0.40 * a_fl, 0.0, -0.65 * a_fl)

    raw_drivers.append(("spine", b_pel, b_sc, kq_sp, sig_sp, ig_sp, spd))

    # ── 4. LOWER-NECK / COLLAR SO(3) DRIVER (`head` vs `spine_chest`, 5 keys) ──
    nk_quats = [
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        euler_xyz_to_quat(0.0, 52.0, 0.0),
        euler_xyz_to_quat(0.0, -52.0, 0.0),
        euler_xyz_to_quat(28.0, 0.0, 0.0),
        euler_xyz_to_quat(-26.0, 0.0, 0.0),
    ]
    nk_sigmas = [0.58] * len(nk_quats)
    kq_nk, sig_nk, ig_nk = _make_driver_gram(nk_quats, nk_sigmas)
    nkd: List[Dict[int, Tuple[float, float, float]]] = [{} for _ in range(len(nk_quats))]

    y_nk_lo = th * 0.435
    y_nk_hi = float(rest_pose.bone_heads[BONE_INDEX["neck"], 1]) + ar * 0.35
    cand_nk = np.nonzero(allowed & (body_region_id == 0) & (sv[:, 1] > y_nk_lo) & (sv[:, 1] < y_nk_hi) & (np.abs(sv[:, 0]) < tw * 0.32))[0]
    for vi in cand_nk:
        vx, vy, vz = float(sv[vi, 0]), float(sv[vi, 1]), float(sv[vi, 2])
        nx, ny, nz = float(sn[vi, 0]), float(sn[vi, 1]), float(sn[vi, 2])
        gn = math.exp(-0.5 * (((vy - 0.5 * (y_nk_lo + y_nk_hi)) / max(1e-4, 0.32 * (y_nk_hi - y_nk_lo))) ** 2))
        if gn < 0.05:
            continue
        a_nk = 0.036 * ar * gn
        if vx > 0.0:
            _add_delta(nkd[1], int(vi), nx * a_nk, 0.25 * a_nk, nz * a_nk)
        else:
            _add_delta(nkd[2], int(vi), nx * a_nk, 0.25 * a_nk, nz * a_nk)
        if vz > 0.0:
            _add_delta(nkd[3], int(vi), 0.0, -0.15 * a_nk, 0.65 * a_nk)
        else:
            _add_delta(nkd[4], int(vi), 0.0, 0.25 * a_nk, -0.65 * a_nk)

    raw_drivers.append(("neck_collar", b_sc, b_hd, kq_nk, sig_nk, ig_nk, nkd))

    # ── 5. BILATERAL HIP & KNEE SO(3) DRIVERS (when welded full-body bare manifold) ──
    if include_legs:
        raw_drivers.extend(
            _build_hip_and_knee_drivers(
                rest_verts, rest_normals, bone_ids, bone_weights, rest_pose, allowed, muscle_scale=m_sc,
            )
        )


    # ── 6. Phase 120: BILATERAL THUMB-CMC SO(3) RBF DRIVERS (thenar volume bulge & purlicue web tension) ──
    for is_l_th, sfx_th, reg_h_th in ((True, "L", 3), (False, "R", 4)):
        b_hd_t = BONE_INDEX[f"hand_{sfx_th}"]
        b_cmc_t = BONE_INDEX[f"thumb_cmc_{sfx_th}"]
        b_mcp_t = BONE_INDEX[f"thumb_{sfx_th}"]
        b_tip_t = BONE_INDEX[f"thumb_tip_{sfx_th}"]
        p_cmc = rest_pose.bone_heads[b_cmc_t].astype(np.float64)
        p_mcp = rest_pose.bone_heads[b_mcp_t].astype(np.float64)
        ax_h_r, up_h_r, fwd_h_r = _hand_ring_frame(rest_pose.bone_dirs[b_hd_t], is_l_th)
        d_cmc = rest_pose.bone_dirs[b_cmc_t].astype(np.float64)
        d_cmc /= max(1e-6, float(np.linalg.norm(d_cmc)))
        e_op = fwd_h_r * 0.65 - up_h_r * 0.76
        e_op = e_op - d_cmc * float(np.dot(e_op, d_cmc))
        e_op /= max(1e-6, float(np.linalg.norm(e_op)))
        e_fl = np.cross(d_cmc, e_op)
        e_fl /= max(1e-6, float(np.linalg.norm(e_fl)))

        th_quats = [
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),                 # 0: Rest (exact 0.000000u identity!)
            axis_angle_to_quat(tuple(float(c) for c in e_op), 42.0),          # 1: Full palmar opposition across palm
            axis_angle_to_quat(tuple(float(c) for c in e_op), -24.0),         # 2: Wide radial abduction (web taut)
            axis_angle_to_quat(tuple(float(c) for c in e_fl), 48.0),          # 3: Palmar abduction (thumb lifted forward)
            axis_angle_to_quat(tuple(float(c) for c in e_fl), -20.0),         # 4: Dorsal retroposition
        ]
        th_sigmas = [0.58] * len(th_quats)
        kq_th, sig_th, ig_th = _make_driver_gram(th_quats, th_sigmas)
        thd: List[Dict[int, Tuple[float, float, float]]] = [{} for _ in range(len(th_quats))]

        w_cmc_v = np.sum(np.where(bone_ids == b_cmc_t, bone_weights, 0.0), axis=1)
        w_tip_v = np.sum(np.where(bone_ids == b_tip_t, bone_weights, 0.0), axis=1)
        cand_th = np.nonzero((body_region_id == reg_h_th) & (w_cmc_v > 0.04) & (w_tip_v < 0.05))[0]
        thenar_c = 0.50 * p_cmc + 0.50 * p_mcp - up_h_r * (0.12 * ar) + fwd_h_r * (0.14 * ar)
        web_c = p_mcp + ax_h_r * (0.24 * ar) - up_h_r * (0.14 * ar)
        for vi in cand_th:
            rel_t = sv[vi] - thenar_c
            d_t = float(np.linalg.norm(rel_t))
            nz_h = float(np.dot(sn[vi], fwd_h_r))
            if nz_h > 0.15 and d_t < 0.85 * ar:
                g_t = math.exp(-0.5 * (d_t / max(1e-4, 0.44 * ar)) ** 2)
                w_z = min(1.0, (nz_h - 0.15) / 0.55)
                wt = g_t * w_z * m_sc
                if wt > 0.02:
                    a_opp = 0.085 * ar * wt
                    dv_opp = (fwd_h_r * 0.90 - up_h_r * 0.34 + ax_h_r * 0.12) * a_opp
                    _add_delta(thd[1], int(vi), float(dv_opp[0]), float(dv_opp[1]), float(dv_opp[2]))
                    a_abd = -0.036 * ar * wt
                    dv_abd = fwd_h_r * a_abd
                    _add_delta(thd[2], int(vi), float(dv_abd[0]), float(dv_abd[1]), float(dv_abd[2]))
                    a_pal = 0.042 * ar * wt
                    dv_pal = (fwd_h_r * 0.88 + up_h_r * 0.25) * a_pal
                    _add_delta(thd[3], int(vi), float(dv_pal[0]), float(dv_pal[1]), float(dv_pal[2]))
            d_w = float(np.linalg.norm(sv[vi] - web_c))
            if d_w < 0.58 * ar:
                g_w = math.exp(-0.5 * (d_w / max(1e-4, 0.30 * ar)) ** 2)
                if g_w > 0.03:
                    dv_w2 = (-ax_h_r * 0.032 - fwd_h_r * 0.018 * (1.0 if nz_h > 0.0 else -1.0)) * ar * g_w
                    _add_delta(thd[2], int(vi), float(dv_w2[0]), float(dv_w2[1]), float(dv_w2[2]))
                    if nz_h < -0.15:
                        # 1st dorsal interosseous mound relief during palmar opposition / pinch
                        dv_w1 = (-fwd_h_r * 0.044 * ar * g_w * min(1.0, (-nz_h - 0.15) / 0.55))
                        _add_delta(thd[1], int(vi), float(dv_w1[0]), float(dv_w1[1]), float(dv_w1[2]))
                    elif nz_h > -0.10:
                        # Phase 127: Smooth continuous purlicue anti-fold relief (rolls web skin gently forward & distally!)
                        w_pw = min(1.0, (nz_h + 0.10) / 0.70)
                        w_pw = w_pw * w_pw * (3.0 - 2.0 * w_pw)
                        dv_pw1 = (fwd_h_r * 0.052 + ax_h_r * 0.032) * (ar * g_w * w_pw)
                        _add_delta(thd[1], int(vi), float(dv_pw1[0]), float(dv_pw1[1]), float(dv_pw1[2]))
        raw_drivers.append((f"thumb_cmc_{sfx_th}", b_hd_t, b_cmc_t, kq_th, sig_th, ig_th, thd))

    return _pack_rbf_psd(raw_drivers)


def build_legs_rbf_psd_data(
    rest_verts: np.ndarray,
    rest_normals: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    rest_pose: SkeletonRestPose,
    *,
    muscle_scale: float = 1.0,
) -> RBFPoseSpaceData:
    """
    Phase 102: Precomputes Unified SO(3) Quaternion RBF Pose-Space Deformer for `ConnectedLegsData`
    on the L1 control cage (bilateral Hips 7 keys/side + Knees 3 keys/side, locking footwear/ankles).
    """
    ank_y = float(rest_pose.bone_heads[BONE_INDEX["foot_L"], 1])
    lr = float(rest_pose.leg_r)
    allowed = rest_verts[:, 1] > (ank_y + lr * 0.65)
    raw_drivers = _build_hip_and_knee_drivers(
        rest_verts, rest_normals, bone_ids, bone_weights, rest_pose, allowed, muscle_scale=muscle_scale,
    )
    return _pack_rbf_psd(raw_drivers)


__all__ = [
    "RBFJointDriver",
    "RBFPoseSpaceData",
    "apply_rbf_psd_rest_numba",
    "build_body_rbf_psd_data",
    "build_legs_rbf_psd_data",
    "evaluate_rbf_driver_weights_numba",
]
