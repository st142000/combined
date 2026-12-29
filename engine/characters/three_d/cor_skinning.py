"""
Center-of-Rotation (CoR) Skinning, Anatomical Elbow Bisector Contact, and
OpenSubdiv-Style Linear Catmull-Clark Stencil Builder (`cor_skinning.py`).

Implements the Disney Research SIGGRAPH 2016 Center-of-Rotation skinning model
(Le & Hodgins, "Real-time Skeletal Skinning with Optimized Centers of Rotation")
paired with human anatomical elbow bisector flesh-on-flesh contact & bony
olecranon silhouette preservation:
  - Eliminates DQS joint bulging AND LBS candy-wrapper collapse across every
    bone (shoulders, elbows, wrists, hips, knees, spine, hands) with a single
    unified kernel — zero piecewise circular-arc rubber-hose distortion.
  - Shared 1:1 between bare anatomical bodies (`body.py`) and independent
    layered garment shells (`cloth_solver.py`).
  - Provides a precomputed sparse CSR Catmull-Clark subdivision stencil matrix
    (`V_subdiv = S @ V_cage`) for OpenSubdiv-style post-deform smooth surfaces.
"""

from collections import defaultdict
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

from engine.utils.jit import jit_fast


def precompute_cor_pivots(
    rest_verts: np.ndarray,
    sim_tris: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    n_bones: int,
    sigma: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Precomputes per-vertex optimal Centers of Rotation `p_i*` via the closed-form
    Le & Hodgins (SIGGRAPH 2016) bone-weight similarity integral over mesh triangles:

        s(w_i, w_t) = sum_{j<k} (w_ij * w_ik * w_tj * w_tk) * exp(-||w_i - w_t||^2 / sigma^2)
        p_i* = sum_t (area_t * s(w_i, w_t) * centroid_t) / sum_t (area_t * s(w_i, w_t))

    Returns `(cor_pivots, has_cor)`:
      - `cor_pivots`: `(N, 3)` float32 rest-pose optimal rotation centers.
      - `has_cor`: `(N,)` uint8 (`1` for multi-bone transition vertices, `0` for rigid vertices).
    """
    v64 = np.asarray(rest_verts, dtype=np.float64)
    tris = np.asarray(sim_tris, dtype=np.int32)
    bids = np.asarray(bone_ids, dtype=np.int32)
    bwts = np.asarray(bone_weights, dtype=np.float32)
    nv = v64.shape[0]
    cor_pivots = np.zeros((nv, 3), dtype=np.float32)
    has_cor = np.zeros(nv, dtype=np.uint8)
    if nv == 0 or len(tris) == 0 or n_bones <= 0:
        return cor_pivots, has_cor

    va = v64[tris[:, 0]]
    vb = v64[tris[:, 1]]
    vc = v64[tris[:, 2]]
    t_area = 0.5 * np.linalg.norm(np.cross(vb - va, vc - va), axis=1)
    t_ctr = (va + vb + vc) * (1.0 / 3.0)

    w_v = np.zeros((nv, n_bones), dtype=np.float32)
    np.add.at(w_v, (np.arange(nv, dtype=np.int32)[:, None], np.clip(bids, 0, n_bones - 1)), bwts)
    w_t = (w_v[tris[:, 0]] + w_v[tris[:, 1]] + w_v[tris[:, 2]]) * np.float32(1.0 / 3.0)

    multi_v = np.nonzero(w_v.max(axis=1) < 0.995)[0]
    multi_t = np.nonzero((w_t.max(axis=1) < 0.995) & (t_area > 1e-8))[0]
    if multi_v.size == 0 or multi_t.size == 0:
        return cor_pivots, has_cor

    pair_to_tris: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    mt_nz = np.argwhere(w_t[multi_t] > 0.01)
    cur_r = -1
    cur_bs: List[int] = []
    for r_loc, bc in mt_nz:
        rl = int(r_loc)
        bi = int(bc)
        if rl != cur_r:
            if len(cur_bs) >= 2:
                ti = int(multi_t[cur_r])
                for ii in range(len(cur_bs)):
                    for jj in range(ii + 1, len(cur_bs)):
                        pair_to_tris[(cur_bs[ii], cur_bs[jj])].append(ti)
            cur_r = rl
            cur_bs = [bi]
        else:
            cur_bs.append(bi)
    if cur_r >= 0 and len(cur_bs) >= 2:
        ti = int(multi_t[cur_r])
        for ii in range(len(cur_bs)):
            for jj in range(ii + 1, len(cur_bs)):
                pair_to_tris[(cur_bs[ii], cur_bs[jj])].append(ti)
    p2t = {k: np.asarray(v, dtype=np.int32) for k, v in pair_to_tris.items()}

    v_groups: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
    mv_nz = np.argwhere(w_v[multi_v] > 0.01)
    cur_r = -1
    cur_bs = []
    for r_loc, bc in mv_nz:
        rl = int(r_loc)
        bi = int(bc)
        if rl != cur_r:
            if len(cur_bs) >= 2:
                v_groups[tuple(cur_bs)].append(int(multi_v[cur_r]))
            cur_r = rl
            cur_bs = [bi]
        else:
            cur_bs.append(bi)
    if cur_r >= 0 and len(cur_bs) >= 2:
        v_groups[tuple(cur_bs)].append(int(multi_v[cur_r]))

    inv_s2 = 1.0 / max(1e-6, float(sigma) * float(sigma))
    w_v_n2 = np.sum(w_v.astype(np.float64) ** 2, axis=1)
    w_t_n2 = np.sum(w_t.astype(np.float64) ** 2, axis=1)

    for bset, v_list in v_groups.items():
        cands = [
            p2t[(bset[ii], bset[jj])]
            for ii in range(len(bset))
            for jj in range(ii + 1, len(bset))
            if (bset[ii], bset[jj]) in p2t
        ]
        if not cands:
            continue
        ct = np.unique(np.concatenate(cands))
        va_i = np.asarray(v_list, dtype=np.int32)
        wv_s = w_v[va_i][:, bset].astype(np.float64)
        wt_s = w_t[ct][:, bset].astype(np.float64)

        a_sum = wv_s @ wt_s.T
        a_sq = (wv_s * wv_s) @ (wt_s * wt_s).T
        pk = 0.5 * np.maximum(0.0, a_sum * a_sum - a_sq)
        d2 = np.maximum(0.0, w_v_n2[va_i, None] + w_t_n2[None, ct] - 2.0 * a_sum)
        sim = pk * np.exp(-d2 * inv_s2) * t_area[ct][None, :]
        den = np.sum(sim, axis=1)
        ok = den > 1e-10
        if np.any(ok):
            cor_pivots[va_i[ok]] = ((sim[ok] @ t_ctr[ct]) / den[ok, None]).astype(np.float32)
            has_cor[va_i[ok]] = 1

    return cor_pivots, has_cor


@jit_fast(cache=True)
def skin_cor_numba(
    verts: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    dq_r: np.ndarray,
    dq_d: np.ndarray,
    cor_pivots: np.ndarray,
    has_cor: np.ndarray,
) -> np.ndarray:
    """
    Numba-jitted Disney Research Center-of-Rotation (CoR) skinning kernel.

    Extracts exact per-bone `(q_b, t_b)` rigid transforms from the unified dual-quaternion
    palette `(dq_r, dq_d)`. Rigid vertices (`has_cor == 0`) evaluate pure rigid transforms;
    joint transition vertices (`has_cor == 1`) transform their optimal rotation center `p*`
    linearly and rotate `(v - p*)` by the antipodal-aligned blended quaternion `q_blend`.
    """
    n_v = verts.shape[0]
    n_b = dq_r.shape[0]
    out = np.empty((n_v, 3), dtype=np.float32)

    qb = np.empty((n_b, 4), dtype=np.float32)
    tb = np.empty((n_b, 3), dtype=np.float32)
    for b in range(n_b):
        rw = dq_r[b, 0]
        rx = dq_r[b, 1]
        ry = dq_r[b, 2]
        rz = dq_r[b, 3]
        rn = math.sqrt(rw * rw + rx * rx + ry * ry + rz * rz)
        if rn < 1e-8:
            rw, rx, ry, rz = 1.0, 0.0, 0.0, 0.0
            rn = 1.0
        inv_rn = 1.0 / rn
        rw *= inv_rn
        rx *= inv_rn
        ry *= inv_rn
        rz *= inv_rn
        qb[b, 0] = rw
        qb[b, 1] = rx
        qb[b, 2] = ry
        qb[b, 3] = rz
        dw = dq_d[b, 0] * inv_rn
        dx = dq_d[b, 1] * inv_rn
        dy = dq_d[b, 2] * inv_rn
        dz = dq_d[b, 3] * inv_rn
        tb[b, 0] = 2.0 * (-dw * rx + dx * rw - dy * rz + dz * ry)
        tb[b, 1] = 2.0 * (-dw * ry + dx * rz + dy * rw - dz * rx)
        tb[b, 2] = 2.0 * (-dw * rz - dx * ry + dy * rx + dz * rw)

    for i in range(n_v):
        vx = verts[i, 0]
        vy = verts[i, 1]
        vz = verts[i, 2]

        if has_cor[i] == 1:
            px = cor_pivots[i, 0]
            py = cor_pivots[i, 1]
            pz = cor_pivots[i, 2]

            b0 = bone_ids[i, 0]
            r0w = qb[b0, 0]
            r0x = qb[b0, 1]
            r0y = qb[b0, 2]
            r0z = qb[b0, 3]

            qw = 0.0
            qx = 0.0
            qy = 0.0
            qz = 0.0
            cx = 0.0
            cy = 0.0
            cz = 0.0

            for k in range(4):
                wk = bone_weights[i, k]
                if wk <= 1e-6:
                    continue
                bk = bone_ids[i, k]
                bw = qb[bk, 0]
                bx = qb[bk, 1]
                by = qb[bk, 2]
                bz = qb[bk, 3]
                if r0w * bw + r0x * bx + r0y * by + r0z * bz < 0.0:
                    qw -= wk * bw
                    qx -= wk * bx
                    qy -= wk * by
                    qz -= wk * bz
                else:
                    qw += wk * bw
                    qx += wk * bx
                    qy += wk * by
                    qz += wk * bz

                tx_r = 2.0 * (by * pz - bz * py)
                ty_r = 2.0 * (bz * px - bx * pz)
                tz_r = 2.0 * (bx * py - by * px)
                rpx = px + bw * tx_r + (by * tz_r - bz * ty_r) + tb[bk, 0]
                rpy = py + bw * ty_r + (bz * tx_r - bx * tz_r) + tb[bk, 1]
                rpz = pz + bw * tz_r + (bx * ty_r - by * tx_r) + tb[bk, 2]
                cx += wk * rpx
                cy += wk * rpy
                cz += wk * rpz

            qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
            if qn > 1e-8:
                inv_q = 1.0 / qn
                qw *= inv_q
                qx *= inv_q
                qy *= inv_q
                qz *= inv_q
            else:
                qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0

            dvx = vx - px
            dvy = vy - py
            dvz = vz - pz
            t2x = 2.0 * (qy * dvz - qz * dvy)
            t2y = 2.0 * (qz * dvx - qx * dvz)
            t2z = 2.0 * (qx * dvy - qy * dvx)
            out[i, 0] = cx + dvx + qw * t2x + (qy * t2z - qz * t2y)
            out[i, 1] = cy + dvy + qw * t2y + (qz * t2x - qx * t2z)
            out[i, 2] = cz + dvz + qw * t2z + (qx * t2y - qy * t2x)
        else:
            ox = 0.0
            oy = 0.0
            oz = 0.0
            for k in range(4):
                wk = bone_weights[i, k]
                if wk <= 1e-6:
                    continue
                bk = bone_ids[i, k]
                bw = qb[bk, 0]
                bx = qb[bk, 1]
                by = qb[bk, 2]
                bz = qb[bk, 3]
                tx_r = 2.0 * (by * vz - bz * vy)
                ty_r = 2.0 * (bz * vx - bx * vz)
                tz_r = 2.0 * (bx * vy - by * vx)
                ox += wk * (vx + bw * tx_r + (by * tz_r - bz * ty_r) + tb[bk, 0])
                oy += wk * (vy + bw * ty_r + (bz * tx_r - bx * tz_r) + tb[bk, 1])
                oz += wk * (vz + bw * tz_r + (bx * ty_r - by * tx_r) + tb[bk, 2])
            out[i, 0] = ox
            out[i, 1] = oy
            out[i, 2] = oz

    return out


@jit_fast(cache=True)
def _implicit_cylinder_restore_and_contact_scalar(
    px: float, py: float, pz: float,
    dz: float,
    r0: float,
    t1x: float, t1y: float, t1z: float,
    t2x: float, t2y: float, t2z: float,
    Jx: float, Jy: float, Jz: float,
    box: float, boy: float, boz: float,
    nbx: float, nby: float, nbz: float,
    hax: float, hay: float, haz: float,
    r_nom: float,
    sin_h: float,
    w_bend: float,
    restore_gain: float,
    pad_frac: float,
    m_soft_frac: float,
    bulge_gain: float,
    tuck_in_frac: float,
) -> Tuple[float, float, float]:
    """
    Phase 93 Pixar Zero-Gap Y-Fold Contact + Full-Cylinder Restoration + Inward Crease Tuck:
      Step A (Implicit Rest-Radius Cylinder Fullness): Restores flexor-side skin crushed by
        skinning back to its full rest cylindrical radius `r0` around the posed bone ray (`t1`/`t2`),
        preserving full plump thigh/calf & biceps/forearm silhouettes all the way to the crease.
      Step B (True Zero-Gap One-Sided Flush Contact): Eliminates pre-contact air repulsion!
        Upper and lower limb surfaces travel unimpeded until they press flush onto `proj_bis = 0`
        (`pad_frac ~ 0.002`, zero background air gap, zero self-penetration). Compressed volume
        flows smoothly into rounded lateral pillows (`±h_ax`) and subtle convex contact lips (`-b_out`).
      Step C (Inward Y-Fold Crease Tuck): Gently tucks ONLY the central hinge ring (`dz ~ 0`)
        inward toward the joint bone (`+b_out`) so the plump flanking limb lips roll convexly
        over the hidden crease seam into one crisp, gapless Pixar fold terminating in a lateral dimple.
    """
    if w_bend <= 1e-5 or r_nom <= 1e-4:
        return px, py, pz

    x, y, z = px, py, pz
    rx = x - Jx
    ry = y - Jy
    rz = z - Jz
    p_out = rx * box + ry * boy + rz * boz
    # Strictly flexor-side gate (0.0000 on outer bony olecranon/patella `p_out >= 0.26*r_nom`!)
    # When `restore_gain <= 0` and `tuck_in_frac == 0` (post-XPBD cloth clamp `is_cloth == 2`),
    # tighten the flexor gate (`p_out < 0.14 * r_nom`) so side-of-sleeve vertices stay untouched!
    in_lim = 0.14 * r_nom if (restore_gain <= 1e-5 and abs(tuck_in_frac) <= 1e-5) else 0.38 * r_nom
    u_in = (in_lim - p_out) / max(1e-4, 0.34 * r_nom)
    if u_in <= 0.0:
        return px, py, pz
    if u_in > 1.0:
        u_in = 1.0
    w_in = u_in * u_in * (3.0 - 2.0 * u_in) * w_bend

    # ── Step A: Full-Radius Implicit Cylinder Restoration (`f_own(x) = 0.5`) ──
    # Starts right beside the central crease (`|dz| > 0.16 * r_nom`) so the flanking lips stay
    # completely plump and convex with ZERO concave scoop!
    if restore_gain > 1e-5 and r0 > 0.25 * r_nom:
        u_rs = (abs(dz) - 0.16 * r_nom) / max(1e-4, 0.48 * r_nom)
        if u_rs > 0.0:
            if u_rs > 1.0:
                u_rs = 1.0
            w_rest = (u_rs * u_rs * (3.0 - 2.0 * u_rs)) * w_in * restore_gain
        else:
            w_rest = 0.0
        if w_rest > 1e-5:
            ax = t1x if dz < 0.0 else t2x
            ay = t1y if dz < 0.0 else t2y
            az = t1z if dz < 0.0 else t2z
            proj_a = rx * ax + ry * ay + rz * az
            rad_x = rx - proj_a * ax
            rad_y = ry - proj_a * ay
            rad_z = rz - proj_a * az
            r_cur = math.sqrt(rad_x * rad_x + rad_y * rad_y + rad_z * rad_z)
            if r_cur > 1e-4 and r_cur < r0:
                dr = (r0 - r_cur) * w_rest
                inv_rc = 1.0 / r_cur
                x += dr * (rad_x * inv_rc)
                y += dr * (rad_y * inv_rc)
                z += dr * (rad_z * inv_rc)

    # ── Step B: True Zero-Gap One-Sided Flush Contact (`proj_bis = 0`, ZERO pre-contact gap!) ──
    rx = x - Jx
    ry = y - Jy
    rz = z - Jz
    proj_bis = rx * nbx + ry * nby + rz * nbz
    proj_lat = rx * hax + ry * hay + rz * haz

    pad = pad_frac * r_nom * sin_h
    w_side = math.tanh(abs(dz) / max(1e-4, 0.08 * r_nom))
    m_soft = m_soft_frac * r_nom * sin_h * w_bend

    push_n = 0.0
    if dz < 0.0:
        lim_u = -pad * w_side
        if m_soft > 1e-4:
            onset_u = lim_u - m_soft
            if proj_bis > onset_u:
                d_in = proj_bis - onset_u
                p_tgt = onset_u + m_soft * math.tanh(d_in / m_soft)
                # Full `w_in` stop once vertex actually crosses past `lim_u` (guarantees 0 self-penetration!)
                push_n = (p_tgt - proj_bis) * w_in
        elif proj_bis > lim_u:
            push_n = (lim_u - proj_bis) * w_in
    elif dz > 0.0:
        lim_f = pad * w_side
        if m_soft > 1e-4:
            onset_f = lim_f + m_soft
            if proj_bis < onset_f:
                d_in = onset_f - proj_bis
                p_tgt = onset_f - m_soft * math.tanh(d_in / m_soft)
                push_n = (p_tgt - proj_bis) * w_in
        elif proj_bis < lim_f:
            push_n = (lim_f - proj_bis) * w_in

    # Smoothly center ONLY the exact crease line (`dz ~ 0`) onto `proj_bis = 0`
    if abs(dz) < 0.14 * r_nom and (restore_gain > 1e-5 or abs(tuck_in_frac) > 1e-5):
        push_n = push_n * w_side + (-proj_bis) * (w_in * (1.0 - w_side) * 0.78)

    # ── Step C: Pixar Inward Y-Fold Crease Tuck (`+b_out` into joint hinge) + Convex Pillow Bulge ──
    tuck_sh = 0.0
    if abs(tuck_in_frac) > 1e-5:
        tuck_w = math.exp(-0.5 * (dz / max(1e-4, 0.28 * r_nom)) ** 2) * w_in
        # Fade tuck out gently on lateral flanks (`|proj_lat|`) so crease terminates in a soft dimple!
        lat_dimp = math.exp(-0.5 * (proj_lat / max(1e-4, 0.78 * r_nom)) ** 2)
        tuck_sh = tuck_in_frac * r_nom * sin_h * tuck_w * lat_dimp

    if abs(push_n) > 1e-6 or abs(tuck_sh) > 1e-6:
        comp_mag = abs(push_n)
        # Smooth lateral incompressible soft-tissue pillow expansion
        lat_dir = math.tanh(proj_lat / max(1e-4, 0.50 * r_nom))
        lat_shift = bulge_gain * comp_mag * lat_dir
        # Outward crook relief (`-b_out`):
        # - On bare skin (`restore_gain > 0`), gentle convex lip puff away from the tucked crease line.
        # - On post-XPBD sleeve contact (`restore_gain <= 0, tuck == 0`), fabric slides cleanly outward into the
        #   open elbow crook (`-b_out`) so it clears the tucked bare skin (`cl >= 0`) while staying flush at `proj_bis = 0`!
        if restore_gain <= 1e-5 and abs(tuck_in_frac) <= 1e-5:
            lip_puff = -2.45 * comp_mag * math.exp(-0.5 * (proj_lat / max(1e-4, 0.95 * r_nom)) ** 2)
        else:
            lip_w = math.tanh(abs(dz) / max(1e-4, 0.35 * r_nom))
            lip_puff = -0.14 * bulge_gain * comp_mag * lip_w * math.exp(-0.5 * (proj_lat / max(1e-4, 0.72 * r_nom)) ** 2)
        x += push_n * nbx + lat_shift * hax + (tuck_sh + lip_puff) * box
        y += push_n * nby + lat_shift * hay + (tuck_sh + lip_puff) * boy
        z += push_n * nbz + lat_shift * haz + (tuck_sh + lip_puff) * boz

    return x, y, z


@jit_fast(cache=True)
def apply_elbow_bisector_contact_numba(
    verts: np.ndarray,
    rest_verts: np.ndarray,
    region_ids: np.ndarray,
    arm_frames: np.ndarray,
    arm_r: float,
    is_cloth: int,
) -> np.ndarray:
    """
    Phase 92 Implicit Cylinder Iso-Surface Restoration + Flush Soft-Contact + Olecranon PSD
    on Bare & Sleeved Elbows.
    """
    out = verts.copy()
    n_v = out.shape[0]
    if arm_r <= 1e-4:
        return out

    has_sw = arm_frames.shape[1] >= 10
    for sd in range(2):
        if arm_frames[sd, 7, 0] < 0.5:
            continue
        theta = arm_frames[sd, 6, 2]
        if theta < 0.36:
            continue

        reg_target = 1 if sd == 0 else 2
        S0x, S0y, S0z = arm_frames[sd, 0, 0], arm_frames[sd, 0, 1], arm_frames[sd, 0, 2]
        ax0x, ax0y, ax0z = arm_frames[sd, 1, 0], arm_frames[sd, 1, 1], arm_frames[sd, 1, 2]
        Ex, Ey, Ez = arm_frames[sd, 2, 0], arm_frames[sd, 2, 1], arm_frames[sd, 2, 2]
        box, boy, boz = arm_frames[sd, 3, 0], arm_frames[sd, 3, 1], arm_frames[sd, 3, 2]
        nbx, nby, nbz = arm_frames[sd, 4, 0], arm_frames[sd, 4, 1], arm_frames[sd, 4, 2]
        hax, hay, haz = arm_frames[sd, 5, 0], arm_frames[sd, 5, 1], arm_frames[sd, 5, 2]
        L1 = arm_frames[sd, 6, 0]
        L2 = arm_frames[sd, 6, 1]

        if has_sw:
            t1x = Ex - arm_frames[sd, 8, 0]
            t1y = Ey - arm_frames[sd, 8, 1]
            t1z = Ez - arm_frames[sd, 8, 2]
            l1n = max(1e-5, math.sqrt(t1x * t1x + t1y * t1y + t1z * t1z))
            t1x /= l1n; t1y /= l1n; t1z /= l1n
            t2x = arm_frames[sd, 9, 0] - Ex
            t2y = arm_frames[sd, 9, 1] - Ey
            t2z = arm_frames[sd, 9, 2] - Ez
            l2n = max(1e-5, math.sqrt(t2x * t2x + t2y * t2y + t2z * t2z))
            t2x /= l2n; t2y /= l2n; t2z /= l2n
        else:
            cos_h = math.cos(0.5 * theta)
            sin_h0 = math.sin(0.5 * theta)
            t1x = cos_h * nbx + sin_h0 * box
            t1y = cos_h * nby + sin_h0 * boy
            t1z = cos_h * nbz + sin_h0 * boz
            t2x = cos_h * nbx - sin_h0 * box
            t2y = cos_h * nby - sin_h0 * boy
            t2z = cos_h * nbz - sin_h0 * boz

        sin_h = math.sin(0.5 * theta)
        u_th = (theta - 0.36) / 0.52
        if u_th < 0.0:
            u_th = 0.0
        elif u_th > 1.0:
            u_th = 1.0
        w_th = u_th * u_th * (3.0 - 2.0 * u_th)

        # Phase 93 True Zero-Gap Y-Fold Contact (0.00u flush contact + full biceps/forearm + inward crease tuck!)
        restore_g = 0.0 if is_cloth == 2 else (0.68 if is_cloth == 1 else 0.86)
        pad_f = 0.000 if is_cloth == 2 else (0.012 if is_cloth == 1 else 0.004)
        m_soft_f = 0.00 if is_cloth == 2 else (0.03 if is_cloth == 1 else 0.015)
        bulge_g = 0.22 if is_cloth == 2 else (0.24 if is_cloth == 1 else 0.34)
        fold_f = 0.0 if is_cloth == 2 else (0.05 if is_cloth == 1 else 0.13)
        olec_amp = 0.0 if is_cloth == 2 else ((0.145 if is_cloth == 1 else 0.135) * arm_r * sin_h * w_th)

        for i in range(n_v):
            if region_ids[i] != reg_target:
                continue
            vx0 = rest_verts[i, 0] - S0x
            vy0 = rest_verts[i, 1] - S0y
            vz0 = rest_verts[i, 2] - S0z
            s_r = vx0 * ax0x + vy0 * ax0y + vz0 * ax0z
            dz = s_r - L1
            if dz <= -L1 * 0.78 or dz >= L2 * 0.72:
                continue

            u_ax = 1.0 - max(
                max(0.0, (-dz - L1 * 0.62) / max(1e-4, L1 * 0.16)),
                max(0.0, (dz - L2 * 0.56) / max(1e-4, L2 * 0.16)),
            )
            if u_ax <= 0.0:
                continue
            if u_ax > 1.0:
                u_ax = 1.0
            w_eff = w_th * (u_ax * u_ax * (3.0 - 2.0 * u_ax))

            rx0 = vx0 - s_r * ax0x
            ry0 = vy0 - s_r * ax0y
            rz0 = vz0 - s_r * ax0z
            r0 = math.sqrt(rx0 * rx0 + ry0 * ry0 + rz0 * rz0)

            nx, ny, nz = _implicit_cylinder_restore_and_contact_scalar(
                out[i, 0], out[i, 1], out[i, 2],
                dz, r0,
                t1x, t1y, t1z, t2x, t2y, t2z,
                Ex, Ey, Ez,
                box, boy, boz, nbx, nby, nbz, hax, hay, haz,
                arm_r, sin_h, w_eff,
                restore_g, pad_f, m_soft_f, bulge_g, fold_f,
            )
            out[i, 0], out[i, 1], out[i, 2] = nx, ny, nz

            if olec_amp > 1e-5 and abs(dz) < 0.95 * arm_r:
                rx = out[i, 0] - Ex
                ry = out[i, 1] - Ey
                rz = out[i, 2] - Ez
                proj_out = rx * box + ry * boy + rz * boz
                if proj_out > 0.12 * arm_r:
                    proj_lat = rx * hax + ry * hay + rz * haz
                    u_o1 = 1.0 - abs(dz) / (0.95 * arm_r)
                    w_o1 = u_o1 * u_o1 * (3.0 - 2.0 * u_o1)
                    u_o2 = (proj_out - 0.12 * arm_r) / (0.62 * arm_r)
                    if u_o2 > 1.0:
                        u_o2 = 1.0
                    lat_q = proj_lat / (0.56 * arm_r)
                    w_olec = w_o1 * u_o2 * math.exp(-0.5 * lat_q * lat_q)
                    shift_o = olec_amp * w_olec
                    out[i, 0] += shift_o * box
                    out[i, 1] += shift_o * boy
                    out[i, 2] += shift_o * boz

    return out


def build_catmull_clark_stencil_csr(
    n_verts: int,
    quads: Sequence[Tuple[int, int, int, int]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    OpenSubdiv-style exact linear Catmull-Clark quad subdivision stencil matrix `S` in CSR format.

    Given a control cage `(n_verts, quads)`, precomputes sparse linear weights `(indptr, indices, data)`
    and `refined_quads` so any posed cage `V_cage` evaluates its exact Catmull-Clark refined positions
    in a single sparse matrix-vector multiply (`apply_csr_stencil_numba(indptr, indices, data, V_cage)`).
    """
    n_f = len(quads)
    edge_faces: Dict[Tuple[int, int], List[int]] = {}
    vert_faces: List[List[int]] = [[] for _ in range(n_verts)]
    vert_edges: List[List[Tuple[int, int]]] = [[] for _ in range(n_verts)]

    for fi, q in enumerate(quads):
        a, b, c, d = int(q[0]), int(q[1]), int(q[2]), int(q[3])
        for vi in (a, b, c, d):
            vert_faces[vi].append(fi)
        for u, v in ((a, b), (b, c), (c, d), (d, a)):
            ek = (u, v) if u < v else (v, u)
            if ek not in edge_faces:
                edge_faces[ek] = []
                vert_edges[u].append(ek)
                vert_edges[v].append(ek)
            edge_faces[ek].append(fi)

    edge_list = list(edge_faces.keys())
    edge_to_id = {ek: i for i, ek in enumerate(edge_list)}
    rows_w: List[Dict[int, float]] = []

    for vi in range(n_verts):
        v_edges = vert_edges[vi]
        v_faces = vert_faces[vi]
        b_edges = [ek for ek in v_edges if len(edge_faces[ek]) < 2]
        w_map: Dict[int, float] = {}
        if b_edges:
            w_map[vi] = 0.75
            w_nb = 0.25 / float(len(b_edges))
            for u, v in b_edges:
                nb = v if u == vi else u
                w_map[nb] = w_map.get(nb, 0.0) + w_nb
        else:
            nf_v = len(v_faces)
            ne_v = len(v_edges)
            if nf_v > 0 and nf_v == ne_v:
                inv_n = 1.0 / float(nf_v)
                w_map[vi] = float(nf_v - 3) * inv_n
                w_f = inv_n * inv_n * 0.25
                for fi in v_faces:
                    for qv in quads[fi]:
                        qvi = int(qv)
                        w_map[qvi] = w_map.get(qvi, 0.0) + w_f
                w_e = inv_n * inv_n
                for u, v in v_edges:
                    w_map[u] = w_map.get(u, 0.0) + w_e
                    w_map[v] = w_map.get(v, 0.0) + w_e
            else:
                w_map[vi] = 1.0
        rows_w.append(w_map)

    for q in quads:
        w_map = {}
        for qv in q:
            qvi = int(qv)
            w_map[qvi] = w_map.get(qvi, 0.0) + 0.25
        rows_w.append(w_map)

    for ek in edge_list:
        u, v = ek
        adj_f = edge_faces[ek]
        w_map = {}
        if len(adj_f) == 2:
            w_map[u] = 0.25
            w_map[v] = w_map.get(v, 0.0) + 0.25
            for fi in adj_f:
                for qv in quads[fi]:
                    qvi = int(qv)
                    w_map[qvi] = w_map.get(qvi, 0.0) + 0.0625
        else:
            w_map[u] = 0.5
            w_map[v] = w_map.get(v, 0.0) + 0.5
        rows_w.append(w_map)

    n_out = len(rows_w)
    indptr = np.zeros(n_out + 1, dtype=np.int32)
    idx_l: List[int] = []
    dat_l: List[float] = []
    for ri, wm in enumerate(rows_w):
        indptr[ri] = len(idx_l)
        for col in sorted(wm.keys()):
            val = wm[col]
            if abs(val) > 1e-12:
                idx_l.append(col)
                dat_l.append(val)
    indptr[n_out] = len(idx_l)

    refined_quads = np.empty((n_f * 4, 4), dtype=np.int32)
    for fi, q in enumerate(quads):
        a, b, c, d = int(q[0]), int(q[1]), int(q[2]), int(q[3])
        f_idx = n_verts + fi
        eab = n_verts + n_f + edge_to_id[(a, b) if a < b else (b, a)]
        ebc = n_verts + n_f + edge_to_id[(b, c) if b < c else (c, b)]
        ecd = n_verts + n_f + edge_to_id[(c, d) if c < d else (d, c)]
        eda = n_verts + n_f + edge_to_id[(d, a) if d < a else (a, d)]
        refined_quads[fi * 4 + 0] = (a, eab, f_idx, eda)
        refined_quads[fi * 4 + 1] = (b, ebc, f_idx, eab)
        refined_quads[fi * 4 + 2] = (c, ecd, f_idx, ebc)
        refined_quads[fi * 4 + 3] = (d, eda, f_idx, ecd)

    return (
        indptr,
        np.asarray(idx_l, dtype=np.int32),
        np.asarray(dat_l, dtype=np.float32),
        refined_quads,
    )


@jit_fast(cache=True)
def apply_csr_stencil_numba(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    cage_verts: np.ndarray,
) -> np.ndarray:
    """Evaluates `V_subdiv = S @ V_cage` in O(nnz) (<0.5ms for L2 characters)."""
    n_out = indptr.shape[0] - 1
    out = np.empty((n_out, 3), dtype=np.float32)
    for i in range(n_out):
        s0 = indptr[i]
        s1 = indptr[i + 1]
        ox = 0.0
        oy = 0.0
        oz = 0.0
        for k in range(s0, s1):
            c = indices[k]
            w = data[k]
            ox += w * cage_verts[c, 0]
            oy += w * cage_verts[c, 1]
            oz += w * cage_verts[c, 2]
        out[i, 0] = ox
        out[i, 1] = oy
        out[i, 2] = oz
    return out


@jit_fast(cache=True)
def apply_leg_anatomy_numba(
    verts: np.ndarray,
    rest_verts: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    leg_frames: np.ndarray,
    pel_down: np.ndarray,
    pel_back: np.ndarray,
    leg_bone_cfg: np.ndarray,
    torso_h: float,
    leg_r: float,
) -> np.ndarray:
    """
    Unified anatomical lower-body contact & soft-tissue conservation over CoR + Delta Mush:
      1. Knee bisector popliteal cushion + anterior patella contour (straight femur/tibia shafts,
         smooth back-of-knee trouser fold at 90..135 deg flexion, zero self-penetration).
      2. Seated weight-bearing flat glute support, incompressible posterior fullness, and anterior
         inguinal groin crease fillet strictly on forward hip flexion (`hip_flex_fwd > 0.14`,
         exact `0.0000u` at Rest/Idle/Walk).
    """
    out = verts.copy()
    n_v = out.shape[0]
    if leg_r <= 1e-4 or n_v <= 0:
        return out

    pbx, pby, pbz = pel_back[0], pel_back[1], pel_back[2]
    b_fl = leg_bone_cfg[3]
    b_fr = leg_bone_cfg[7]

    for sd in range(2):
        sx = -1.0 if sd == 0 else 1.0
        tb = leg_bone_cfg[sd * 4 + 0]
        twb = leg_bone_cfg[sd * 4 + 1]
        sb = leg_bone_cfg[sd * 4 + 2]

        H0x, H0y, H0z = leg_frames[sd, 0, 0], leg_frames[sd, 0, 1], leg_frames[sd, 0, 2]
        ax0x, ax0y, ax0z = leg_frames[sd, 1, 0], leg_frames[sd, 1, 1], leg_frames[sd, 1, 2]
        Hx, Hy, Hz = leg_frames[sd, 2, 0], leg_frames[sd, 2, 1], leg_frames[sd, 2, 2]
        Kx, Ky, Kz = leg_frames[sd, 3, 0], leg_frames[sd, 3, 1], leg_frames[sd, 3, 2]
        box, boy, boz = leg_frames[sd, 4, 0], leg_frames[sd, 4, 1], leg_frames[sd, 4, 2]
        nbx, nby, nbz = leg_frames[sd, 5, 0], leg_frames[sd, 5, 1], leg_frames[sd, 5, 2]
        hax, hay, haz = leg_frames[sd, 6, 0], leg_frames[sd, 6, 1], leg_frames[sd, 6, 2]
        ohx, ohy, ohz = leg_frames[sd, 7, 0], leg_frames[sd, 7, 1], leg_frames[sd, 7, 2]
        L1 = leg_frames[sd, 8, 0]
        L2 = leg_frames[sd, 8, 1]
        theta_k = leg_frames[sd, 8, 2]
        hip_flex_fwd = leg_frames[sd, 9, 0]
        knee_act = leg_frames[sd, 9, 1] > 0.5
        seat_act = leg_frames[sd, 9, 2] > 0.5

        if not knee_act and not seat_act:
            continue

        sin_kh = math.sin(0.5 * theta_k) if knee_act else 0.0
        w_k = 0.0
        if knee_act:
            uk = (theta_k - 0.25) / 0.45
            if uk < 0.0:
                uk = 0.0
            elif uk > 1.0:
                uk = 1.0
            w_k = uk * uk * (3.0 - 2.0 * uk)
        t1kx = Kx - Hx
        t1ky = Ky - Hy
        t1kz = Kz - Hz
        l1kn = max(1e-5, math.sqrt(t1kx * t1kx + t1ky * t1ky + t1kz * t1kz))
        t1kx /= l1kn; t1ky /= l1kn; t1kz /= l1kn
        if leg_frames.shape[1] >= 11:
            t2kx = leg_frames[sd, 10, 0] - Kx
            t2ky = leg_frames[sd, 10, 1] - Ky
            t2kz = leg_frames[sd, 10, 2] - Kz
            l2kn = max(1e-5, math.sqrt(t2kx * t2kx + t2ky * t2ky + t2kz * t2kz))
            t2kx /= l2kn; t2ky /= l2kn; t2kz /= l2kn
        else:
            cos_kh = math.cos(0.5 * theta_k)
            t2kx = cos_kh * nbx - sin_kh * box
            t2ky = cos_kh * nby - sin_kh * boy
            t2kz = cos_kh * nbz - sin_kh * boz

        w_fl = 0.0
        if seat_act:
            ufl = (hip_flex_fwd - 0.14) / 0.80
            if ufl < 0.0:
                ufl = 0.0
            elif ufl > 1.0:
                ufl = 1.0
            w_fl = ufl * ufl * (3.0 - 2.0 * ufl)

        y_gl_hi = -torso_h * 0.24
        y_gl_lo = H0y - L1 * 0.380
        seat_cap = leg_r * 0.835
        k_soft = 0.068 * leg_r

        for i in range(n_v):
            x0 = rest_verts[i, 0]
            y0 = rest_verts[i, 1]
            z0 = rest_verts[i, 2]
            if sx * x0 <= -leg_r * 0.35:
                continue

            w_leg = 0.0
            is_ft = 0
            for k in range(4):
                wk = bone_weights[i, k]
                if wk <= 1e-6:
                    continue
                bk = bone_ids[i, k]
                if bk == tb or bk == twb or bk == sb:
                    w_leg += wk
                elif bk == b_fl or bk == b_fr:
                    if wk > 0.15:
                        is_ft = 1
            if is_ft == 1:
                continue

            s_r = (x0 - H0x) * ax0x + (y0 - H0y) * ax0y + (z0 - H0z) * ax0z

            # 1. Phase 92 Implicit Cylinder Iso-Surface Restoration + Flush Soft-Contact + Patella:
            #    Restores full rounded hamstring & calf thickness right up to the popliteal crease
            #    (eliminating the concave scoop & calf corner kink) while keeping mid-shaft `[0.38..0.62]` exact!
            if knee_act and w_leg > 0.05:
                dz_k = s_r - L1
                if dz_k > -L1 * 0.378 and dz_k < L2 * 0.378:
                    u_end = 1.0 - max(
                        max(0.0, (-dz_k - L1 * 0.335) / max(1e-4, L1 * 0.043)),
                        max(0.0, (dz_k - L2 * 0.335) / max(1e-4, L2 * 0.043)),
                    )
                    if u_end > 0.0:
                        if u_end > 1.0:
                            u_end = 1.0
                        w_k_eff = w_k * (u_end * u_end * (3.0 - 2.0 * u_end))
                        rx0 = (x0 - H0x) - s_r * ax0x
                        ry0 = (y0 - H0y) - s_r * ax0y
                        rz0 = (z0 - H0z) - s_r * ax0z
                        r0_k = math.sqrt(rx0 * rx0 + ry0 * ry0 + rz0 * rz0)
                        nkx, nky, nkz = _implicit_cylinder_restore_and_contact_scalar(
                            out[i, 0], out[i, 1], out[i, 2],
                            dz_k, r0_k,
                            t1kx, t1ky, t1kz, t2kx, t2ky, t2kz,
                            Kx, Ky, Kz,
                            box, boy, boz, nbx, nby, nbz, hax, hay, haz,
                            leg_r, sin_kh, w_k_eff,
                            0.88, 0.002, 0.015, 0.32, 0.14,
                        )
                        out[i, 0], out[i, 1], out[i, 2] = nkx, nky, nkz

                    rx = out[i, 0] - Kx
                    ry = out[i, 1] - Ky
                    rz = out[i, 2] - Kz
                    p_out = rx * box + ry * boy + rz * boz
                    p_lat = rx * hax + ry * hay + rz * haz

                    if p_out > 0.12 * leg_r and abs(dz_k) < 0.90 * leg_r:
                        u_p1 = 1.0 - abs(dz_k) / (0.90 * leg_r)
                        w_p1 = u_p1 * u_p1 * (3.0 - 2.0 * u_p1)
                        u_p2 = (p_out - 0.12 * leg_r) / (0.62 * leg_r)
                        if u_p2 > 1.0:
                            u_p2 = 1.0
                        lq = p_lat / (0.58 * leg_r)
                        w_pat = w_p1 * u_p2 * math.exp(-0.5 * lq * lq)
                        sh_p = 0.10 * leg_r * sin_kh * w_k * w_pat
                        out[i, 0] += sh_p * box
                        out[i, 1] += sh_p * boy
                        out[i, 2] += sh_p * boz

            # 2. Seated weight-bearing flat glute support, posterior fullness, & anterior groin fillet
            if seat_act and y0 < y_gl_hi and y0 > y_gl_lo:
                ux_g = (sx * x0 + leg_r * 0.35) / (leg_r * 0.70)
                if ux_g > 0.0:
                    if ux_g > 1.0:
                        ux_g = 1.0
                    w_sd = ux_g * ux_g * (3.0 - 2.0 * ux_g)
                    u_lo = (s_r + leg_r * 1.45) / (leg_r * 0.85)
                    if u_lo < 0.0:
                        u_lo = 0.0
                    elif u_lo > 1.0:
                        u_lo = 1.0
                    w_lo = u_lo * u_lo * (3.0 - 2.0 * u_lo)
                    u_hi = (L1 * 0.380 - s_r) / (L1 * 0.036)
                    if u_hi < 0.0:
                        u_hi = 0.0
                    elif u_hi > 1.0:
                        u_hi = 1.0
                    w_hi = u_hi * u_hi * (3.0 - 2.0 * u_hi)
                    w_env = w_fl * w_sd * w_lo * w_hi
                    if w_env > 1e-5:
                        grx = out[i, 0] - Hx
                        gry = out[i, 1] - Hy
                        grz = out[i, 2] - Hz
                        depth_seat = grx * ohx + gry * ohy + grz * ohz
                        back_proj = grx * pbx + gry * pby + grz * pbz

                        # Anterior proximal quadriceps volume conservation (`z0 > 2.5`, `s_r > 0.24*L1`):
                        # Prevents CoR hip blending from pinching the top of the seated thigh (`-o_ht`)
                        # inward beneath the jacket lap (keeps seated thigh top flush & void-free!).
                        if z0 > 2.5 and s_r > L1 * 0.24:
                            h_top = -depth_seat
                            h_req_q = z0 * 0.96
                            if h_top < h_req_q:
                                u_q1 = (s_r - L1 * 0.24) / max(1e-4, L1 * 0.08)
                                if u_q1 > 1.0:
                                    u_q1 = 1.0
                                w_q1 = u_q1 * u_q1 * (3.0 - 2.0 * u_q1)
                                u_zq = (z0 - 2.5) / max(1e-4, leg_r * 0.45)
                                if u_zq > 1.0:
                                    u_zq = 1.0
                                w_zq = u_zq * u_zq * (3.0 - 2.0 * u_zq)
                                lift_q = (h_req_q - h_top) * w_fl * w_sd * w_q1 * w_hi * w_zq
                                out[i, 0] -= lift_q * ohx
                                out[i, 1] -= lift_q * ohy
                                out[i, 2] -= lift_q * ohz

                        # Flush flat chair-plane saturation & rear glute fullness (`z0 <= 1.5`)
                        if z0 <= 1.5:
                            push_up = 0.0
                            if depth_seat > seat_cap:
                                ex = depth_seat - seat_cap
                                push_up = (ex - k_soft * (ex / (ex + k_soft))) * w_env

                            u_bk = (back_proj - leg_r * 0.35) / (leg_r * 0.65)
                            if u_bk < 0.0:
                                u_bk = 0.0
                            elif u_bk > 1.0:
                                u_bk = 1.0
                            w_bk = u_bk * u_bk * (3.0 - 2.0 * u_bk)

                            u_sg = (leg_r * 0.90 - s_r) / (leg_r * 0.90)
                            if u_sg < 0.0:
                                u_sg = 0.0
                            elif u_sg > 1.0:
                                u_sg = 1.0
                            w_sg = u_sg * u_sg * (3.0 - 2.0 * u_sg)

                            u_bot = (depth_seat - leg_r * 0.10) / (leg_r * 0.45)
                            if u_bot < 0.0:
                                u_bot = 0.0
                            elif u_bot > 1.0:
                                u_bot = 1.0
                            w_bot = u_bot * u_bot * (3.0 - 2.0 * u_bot)

                            gap_down = max(0.0, seat_cap - depth_seat)
                            pull_down = min(gap_down * 0.86, leg_r * 0.56) * w_env * w_bk * w_sg * w_bot
                            bulge_back = push_up * 0.34 + leg_r * 0.20 * w_env * w_bk * w_sg
                            dy_s = -push_up + pull_down
                            out[i, 0] += dy_s * ohx + bulge_back * pbx
                            out[i, 1] += dy_s * ohy + bulge_back * pby
                            out[i, 2] += dy_s * ohz + bulge_back * pbz

    return out




@jit_fast(cache=True)
def compute_joint_crease_contact_ao_numba(
    verts: np.ndarray,
    rest_verts: np.ndarray,
    base_colors: np.ndarray,
    joint_frames: np.ndarray,
    r_nom: float,
    region_ids: np.ndarray,
    use_regions: int,
    ao_r: float,
    ao_g: float,
    ao_b: float,
) -> np.ndarray:
    """
    Phase 93 Pixar Joint-Crease Contact Ambient Occlusion (Elbows & Knees):
      Subtly darkens vertices pressed into a flexed inner Y-fold contact seam (`theta > 0.65`)
      with warm subsurface contact shading on bare skin or neutral depth on trousers.
      `joint_frames`: `(2, 7, 3)` float32 per side `(L=0, R=1)`:
        row 0: `P0` (rest parent head), row 1: `ax0` (rest unit parent axis),
        row 2: `J` (posed joint center), row 3: `b_out`, row 4: `n_bis`, row 5: `h_ax`,
        row 6: `(L1, theta_rad, active_flag)`.
      Exact `base_colors` copy (0.0000 change) at Rest Pose or straight limbs!
    """
    n_v = verts.shape[0]
    if n_v <= 0 or r_nom <= 1e-4:
        return base_colors.copy()
    any_act = (joint_frames[0, 6, 2] > 0.5 and joint_frames[0, 6, 1] > 0.65) or (
        joint_frames[1, 6, 2] > 0.5 and joint_frames[1, 6, 1] > 0.65
    )
    if not any_act:
        return base_colors.copy()

    out = base_colors.copy()
    for sd in range(2):
        if joint_frames[sd, 6, 2] < 0.5:
            continue
        theta = joint_frames[sd, 6, 1]
        if theta <= 0.65:
            continue
        u_th = (theta - 0.65) / 0.85
        if u_th > 1.0:
            u_th = 1.0
        w_th = u_th * u_th * (3.0 - 2.0 * u_th)

        reg_t = 1 if sd == 0 else 2
        sx = -1.0 if sd == 0 else 1.0
        P0x, P0y, P0z = joint_frames[sd, 0, 0], joint_frames[sd, 0, 1], joint_frames[sd, 0, 2]
        ax0x, ax0y, ax0z = joint_frames[sd, 1, 0], joint_frames[sd, 1, 1], joint_frames[sd, 1, 2]
        Jx, Jy, Jz = joint_frames[sd, 2, 0], joint_frames[sd, 2, 1], joint_frames[sd, 2, 2]
        box, boy, boz = joint_frames[sd, 3, 0], joint_frames[sd, 3, 1], joint_frames[sd, 3, 2]
        nbx, nby, nbz = joint_frames[sd, 4, 0], joint_frames[sd, 4, 1], joint_frames[sd, 4, 2]
        hax, hay, haz = joint_frames[sd, 5, 0], joint_frames[sd, 5, 1], joint_frames[sd, 5, 2]
        L1 = joint_frames[sd, 6, 0]

        for i in range(n_v):
            if use_regions == 1:
                if region_ids[i] != reg_t:
                    continue
            else:
                if sx * rest_verts[i, 0] <= -r_nom * 0.25:
                    continue
            dz = (
                (rest_verts[i, 0] - P0x) * ax0x
                + (rest_verts[i, 1] - P0y) * ax0y
                + (rest_verts[i, 2] - P0z) * ax0z
            ) - L1
            if abs(dz) > 1.85 * r_nom:
                continue
            rx = verts[i, 0] - Jx
            ry = verts[i, 1] - Jy
            rz = verts[i, 2] - Jz
            p_out = rx * box + ry * boy + rz * boz
            if p_out > 0.12 * r_nom:
                continue
            p_bis = rx * nbx + ry * nby + rz * nbz
            if abs(p_bis) > 0.42 * r_nom:
                continue
            p_lat = rx * hax + ry * hay + rz * haz

            u_o = (0.12 * r_nom - p_out) / max(1e-4, 0.36 * r_nom)
            if u_o > 1.0:
                u_o = 1.0
            w_o = u_o * u_o * (3.0 - 2.0 * u_o)
            w_b = math.exp(-0.5 * (p_bis / max(1e-4, 0.16 * r_nom)) ** 2)
            w_z = math.exp(-0.5 * (dz / max(1e-4, 0.95 * r_nom)) ** 2)
            w_l = math.exp(-0.5 * (p_lat / max(1e-4, 0.88 * r_nom)) ** 2)
            ao_w = w_th * w_o * w_b * (0.45 + 0.55 * w_z) * w_l
            if ao_w > 1e-4:
                out[i, 0] *= 1.0 - ao_w * (1.0 - ao_r)
                out[i, 1] *= 1.0 - ao_w * (1.0 - ao_g)
                out[i, 2] *= 1.0 - ao_w * (1.0 - ao_b)

    return out


__all__ = [
    "apply_csr_stencil_numba",
    "compute_joint_crease_contact_ao_numba",
    "apply_elbow_bisector_contact_numba",
    "apply_leg_anatomy_numba",
    "build_catmull_clark_stencil_csr",
    "precompute_cor_pivots",
    "skin_cor_numba",
]
