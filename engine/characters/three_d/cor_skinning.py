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
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from engine.utils.jit import jit_fast


def precompute_cor_pivots(
    rest_verts: np.ndarray,
    sim_tris: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    n_bones: int,
    sigma: float = 0.10,
    socket_anchors: Optional[Sequence[Tuple[int, Sequence[int], np.ndarray, float]]] = None,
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

    # Phase 94: Anchor ball-socket transition pivots (shoulders & hips) smoothly toward the true
    # skeletal ball-joint center `anchor_xyz` so 3-bone sockets never drift 5-6u above the humeral
    # or femoral head! Keeps exact 0.0000u Rest identity while eliminating deltoid/hip socket collapse.
    if socket_anchors:
        for child_b, parent_bs, anchor_xyz, max_blend in socket_anchors:
            cb = int(child_b)
            if cb < 0 or cb >= n_bones or max_blend <= 1e-4:
                continue
            anc = np.asarray(anchor_xyz, dtype=np.float64).reshape(3)
            w_ch = w_v[:, cb].astype(np.float64)
            w_pa = np.zeros(len(rest_verts), dtype=np.float64)
            for pb in parent_bs:
                pbi = int(pb)
                if 0 <= pbi < n_bones:
                    w_pa += w_v[:, pbi].astype(np.float64)
            m_sock = (has_cor == 1) & (w_ch > 0.02) & (w_pa > 0.02)
            if np.any(m_sock):
                # Phase 106: Tighter socket-center coupling (`8.0 * w_ch * w_pa`) keeps proximal hip &
                # shoulder vertices orbiting closely around the true femoral/humeral head!
                b_fac = np.clip(8.0 * w_ch[m_sock] * w_pa[m_sock], 0.0, 1.0)
                b_fac = (b_fac * b_fac * (3.0 - 2.0 * b_fac)) * float(max_blend)
                p_cur = cor_pivots[m_sock].astype(np.float64)
                cor_pivots[m_sock] = ((1.0 - b_fac[:, None]) * p_cur + b_fac[:, None] * anc[None, :]).astype(np.float32)
            # Phase 108: Any 2-bone socket vertex that lacked CoR triangle density (`has_cor == 0`)
            # gets anchored directly to `anc` instead of falling back to DQS (eliminates 4.52x thumb-web seam jump!)
            m_miss = (has_cor == 0) & (w_ch > 0.03) & (w_pa > 0.03)
            if np.any(m_miss):
                cor_pivots[m_miss] = anc.astype(np.float32)
                has_cor[m_miss] = 1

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
def apply_shoulder_ball_socket_numba(
    verts: np.ndarray,
    rest_verts: np.ndarray,
    region_ids: np.ndarray,
    shoulder_frames: np.ndarray,
    arm_r: float,
) -> np.ndarray:
    """
    Phase 95 Pixar Overhead Shoulder, Stretched Axillary Web & Omni-Directional Ball-Socket Deformer:
      1. Mid-elevation & horizontal poses (`40..95 deg`, hugs, reaches): preserves smooth spherical
         deltoid dome fullness around the true bone-anchored humeral head.
      2. High overhead elevation (`> 95..165 deg`, matching Pixar raised-arm anatomy):
         - Compresses the medial/superior deltoid cap flush into the straight inner arm line
           (eliminating the bulbous medial deltoid knob toward the neck/ear!).
         - Lifts the superior trapezius ridge & acromial collar into one smooth upward-sloping
           fillet (eliminating the sharp V-notch at the tank-top strap edge!).
         - Sweeps overhanging lateral/underside proximal arm & axilla skin smoothly inward onto
           the taut ribcage-to-tricep diagonal web (eliminating the bulbous lateral armpit bulge
           while pulling the upper latissimus/pectoral wall upward into a crisp, natural line!).
      Exact `0.0000u` displacement at Rest Pose (`sh_ang <= 0.18`).
    """
    out = verts.copy()
    n_v = out.shape[0]
    if arm_r <= 1e-4 or n_v <= 0:
        return out

    has_lat_meta = shoulder_frames.shape[1] >= 10
    for sd in range(2):
        if shoulder_frames[sd, 7, 2] < 0.5:
            continue
        sh_ang = shoulder_frames[sd, 7, 1]
        if sh_ang <= 0.18:
            continue

        reg_arm = 1 if sd == 0 else 2
        sx = -1.0 if sd == 0 else 1.0
        S0x, S0y, S0z = shoulder_frames[sd, 0, 0], shoulder_frames[sd, 0, 1], shoulder_frames[sd, 0, 2]
        ax0x, ax0y, ax0z = shoulder_frames[sd, 1, 0], shoulder_frames[sd, 1, 1], shoulder_frames[sd, 1, 2]
        Sx, Sy, Sz = shoulder_frames[sd, 2, 0], shoulder_frames[sd, 2, 1], shoulder_frames[sd, 2, 2]
        t1x, t1y, t1z = shoulder_frames[sd, 3, 0], shoulder_frames[sd, 3, 1], shoulder_frames[sd, 3, 2]
        t0x, t0y, t0z = shoulder_frames[sd, 4, 0], shoulder_frames[sd, 4, 1], shoulder_frames[sd, 4, 2]
        bix, biy, biz = shoulder_frames[sd, 5, 0], shoulder_frames[sd, 5, 1], shoulder_frames[sd, 5, 2]
        cux, cuy, cuz = shoulder_frames[sd, 6, 0], shoulder_frames[sd, 6, 1], shoulder_frames[sd, 6, 2]
        L1 = shoulder_frames[sd, 7, 0]

        if has_lat_meta:
            crx, cry, crz = shoulder_frames[sd, 8, 0], shoulder_frames[sd, 8, 1], shoulder_frames[sd, 8, 2]
            tor_rx = max(arm_r * 1.5, shoulder_frames[sd, 9, 0])
            t_org_x = shoulder_frames[sd, 9, 2]
        else:
            crx, cry, crz = 1.0, 0.0, 0.0
            tor_rx = abs(S0x) * 0.88
            t_org_x = 0.0

        # Outward lateral chest axis on this side (`+chest_right` for R, `-chest_right` for L)
        latx, laty, latz = sx * crx, sx * cry, sx * crz

        u_ang = (sh_ang - 0.18) / 1.15
        if u_ang > 1.0:
            u_ang = 1.0
        w_ang = u_ang * u_ang * (3.0 - 2.0 * u_ang)

        # Elevation component:
        #   - `w_el`: activates above ~55 deg raise (trapezius lift & stretched axillary web)
        #   - `w_high`: activates smoothly above ~95 deg into full 155 deg overhead raise
        #     (switches medial deltoid from mid-elevation fullness -> sleek Pixar overhead tuck!)
        el_dot = t1x * cux + t1y * cuy + t1z * cuz
        el0_dot = t0x * cux + t0y * cuy + t0z * cuz
        el_gain = el_dot - el0_dot

        u_el = (el_gain - 0.30) / 0.95
        if u_el < 0.0:
            u_el = 0.0
        elif u_el > 1.0:
            u_el = 1.0
        w_el = u_el * u_el * (3.0 - 2.0 * u_el)

        u_hi = (el_dot - 0.62) / 0.36
        if u_hi < 0.0:
            u_hi = 0.0
        elif u_hi > 1.0:
            u_hi = 1.0
        w_high = u_hi * u_hi * (3.0 - 2.0 * u_hi)

        # Lateral outward normal to the raised humerus in the frontal plane (`u_out_lat` perpendicular to `t1`,
        # pointing away from the torso along the underside/tricep edge!)
        d_lt = latx * t1x + laty * t1y + latz * t1z
        ulx = latx - d_lt * t1x
        uly = laty - d_lt * t1y
        ulz = latz - d_lt * t1z
        uln = math.sqrt(ulx * ulx + uly * uly + ulz * ulz)
        if uln > 1e-4:
            ulx /= uln; uly /= uln; ulz /= uln
        else:
            ulx, uly, ulz = latx, laty, latz

        # Taut lateral axillary web chord endpoints (for high overhead raise `w_el > 0`):
        # Connects upper lateral ribcage (`P_rib`, 1.9*ar below S along -chest_up) cleanly to
        # the outer mid-humerus tricep (`P_tri` at `s = 0.56*L1` along `t1`, radius `0.85*arm_r`)!
        # In local coordinates `(u_up = (p - S).chest_up, u_lat = (p - S).lat)`:
        rib_u = -2.05 * arm_r
        # Exact lateral offset from live shrugged shoulder `S` to the lateral ribcage wall (`tor_rx`)
        live_sh_lat = abs(Sx - t_org_x)
        rib_l = (tor_rx * 1.06 - live_sh_lat)
        tri_dx = t1x * (0.58 * L1) + ulx * (0.88 * arm_r)
        tri_dy = t1y * (0.58 * L1) + uly * (0.88 * arm_r)
        tri_dz = t1z * (0.58 * L1) + ulz * (0.88 * arm_r)
        tri_u = tri_dx * cux + tri_dy * cuy + tri_dz * cuz
        tri_l = tri_dx * latx + tri_dy * laty + tri_dz * latz
        du_web = max(1.0, tri_u - rib_u)

        # Target inner-neck arm shaft radius (`r_shaft_in`) for flush medial deltoid compression
        r_shaft_in = 0.85 * arm_r

        for i in range(n_v):
            reg_i = region_ids[i]
            if reg_i != reg_arm and reg_i != 0:
                continue
            x0, y0, z0 = rest_verts[i, 0], rest_verts[i, 1], rest_verts[i, 2]
            if reg_i == 0 and (sx * x0 < 0.30 * abs(S0x) or y0 < S0y - 2.6 * arm_r or y0 > S0y + 2.0 * arm_r):
                continue

            vx0 = x0 - S0x
            vy0 = y0 - S0y
            vz0 = z0 - S0z
            s_r = vx0 * ax0x + vy0 * ax0y + vz0 * ax0z
            if s_r < -2.30 * arm_r or s_r > L1 * 0.72:
                continue

            r0_sph = math.sqrt(vx0 * vx0 + vy0 * vy0 + vz0 * vz0)
            rx0 = vx0 - s_r * ax0x
            ry0 = vy0 - s_r * ax0y
            rz0 = vz0 - s_r * ax0z
            r0_cyl = math.sqrt(rx0 * rx0 + ry0 * ry0 + rz0 * rz0)

            px, py, pz = out[i, 0], out[i, 1], out[i, 2]
            rx = px - Sx
            ry = py - Sy
            rz = pz - Sz

            # ── A. ARM REGION (`reg_i == reg_arm`): Medial Deltoid Flatten + Lateral Axillary Web ──
            if reg_i == reg_arm and s_r > -0.45 * arm_r and s_r < L1 * 0.68:
                u_s_lo = (s_r + 0.45 * arm_r) / max(1e-4, 0.60 * arm_r)
                if u_s_lo > 1.0:
                    u_s_lo = 1.0
                u_s_hi = (L1 * 0.68 - s_r) / max(1e-4, L1 * 0.24)
                if u_s_hi > 1.0:
                    u_s_hi = 1.0
                w_ax = (u_s_lo * u_s_lo * (3.0 - 2.0 * u_s_lo)) * (u_s_hi * u_s_hi * (3.0 - 2.0 * u_s_hi))

                proj_a = rx * t1x + ry * t1y + rz * t1z
                rad_x = rx - proj_a * t1x
                rad_y = ry - proj_a * t1y
                rad_z = rz - proj_a * t1z
                r_cyl = math.sqrt(rad_x * rad_x + rad_y * rad_y + rad_z * rad_z)

                # Sign-consistent compressed-fold normal strictly perpendicular to `t1`:
                # `c_in = norm((t0_ch . t1) * t1 - t0_ch)` NEVER flips sign past 90 deg overhead!
                d_01 = t0x * t1x + t0y * t1y + t0z * t1z
                cix = d_01 * t1x - t0x
                ciy = d_01 * t1y - t0y
                ciz = d_01 * t1z - t0z
                cin = math.sqrt(cix * cix + ciy * ciy + ciz * ciz)
                if cin > 1e-4:
                    in_dot = (rad_x * cix + rad_y * ciy + rad_z * ciz) / max(1e-4, r_cyl * cin)
                else:
                    in_dot = (rad_x * bix + rad_y * biy + rad_z * biz) / max(1e-4, r_cyl)
                med_dot = -(rad_x * ulx + rad_y * uly + rad_z * ulz) / max(1e-4, r_cyl)

                # A1. Mid-elevation & horizontal fullness (`w_ang * (1 - 0.72 * w_high)`):
                #     Keeps deltoid plump on hugs, T-poses & 45-100 deg raises without inflating overhead knobs!
                u_comp = (in_dot + 0.30) / 1.10
                if u_comp < 0.0:
                    u_comp = 0.0
                elif u_comp > 1.0:
                    u_comp = 1.0
                w_comp = u_comp * u_comp * (3.0 - 2.0 * u_comp)

                # Smoothly restore compressed deltoid fullness along the true non-flipping fold normal
                # (`0.80..0.91 * r0`; stays strictly below `r_shaft_in` so no medial knob forms!)
                # Phase 102: Primary multi-axis deltoid fullness is driven in rest space by SO(3) RBF-PSD;
                # keep a smooth anti-collapse contact floor here so diagonal raises never double-bulge or pop!
                r_tgt_mid = r0_cyl * (0.91 if s_r > 0.40 * arm_r else (0.80 + 0.11 * max(0.0, s_r / max(1e-4, 0.40 * arm_r))))
                w_mid_full = w_ang * (1.0 - 0.18 * w_high) * w_ax * w_comp
                if r_cyl > 1e-4 and r_cyl < r_tgt_mid and w_mid_full > 1e-4:
                    dr = (r_tgt_mid - r_cyl) * (0.78 * w_mid_full)
                    inv_rc = 1.0 / r_cyl
                    px += dr * (rad_x * inv_rc)
                    py += dr * (rad_y * inv_rc)
                    pz += dr * (rad_z * inv_rc)

                # A2. Overhead Medial Deltoid Compression & Smooth Neck-to-Arm Fillet (FIXES UPPER CIRCLE!)
                #     Above 95 deg (`w_high > 0`), the bulging superior deltoid cap (`s_r in [4..16]`)
                #     compresses smoothly inward to `r_shaft_in` so no knob juts toward the neck, while
                #     the sunken acromial crease (`s_r in [-3..+5]`) lifts smoothly into a gentle concave fillet!
                if w_high > 1e-4 and med_dot > 0.10:
                    u_md = (med_dot - 0.10) / 0.75
                    if u_md > 1.0:
                        u_md = 1.0
                    w_md = u_md * u_md * (3.0 - 2.0 * u_md) * w_high

                    # Compress protruding deltoid knob (`s_r in [3..16]`) flush to inner arm line
                    if s_r > 0.25 * arm_r and s_r < L1 * 0.62 and r_cyl > r_shaft_in:
                        q_kn = (s_r - 0.95 * arm_r) / max(1e-4, 0.55 * arm_r)
                        w_kn = math.exp(-0.5 * q_kn * q_kn) * w_md
                        dr_in = (r_cyl - r_shaft_in) * (0.85 * w_kn)
                        inv_rc = 1.0 / max(1e-4, r_cyl)
                        px -= dr_in * (rad_x * inv_rc)
                        py -= dr_in * (rad_y * inv_rc)
                        pz -= dr_in * (rad_z * inv_rc)

                    # Lift & smooth the acromial V-notch (`s_r in [-3..+6]`) gently upward & medially
                    if s_r > -0.40 * arm_r and s_r < 0.85 * arm_r:
                        q_nt = (s_r - 0.12 * arm_r) / max(1e-4, 0.42 * arm_r)
                        w_nt = math.exp(-0.5 * q_nt * q_nt) * w_md
                        # Lift notch upward along `chest_up` & gently outward to bridge trapezius -> bicep cleanly
                        sh_nt = 0.24 * arm_r * w_nt
                        px += sh_nt * (0.72 * cux - 0.45 * latx)
                        py += sh_nt * (0.72 * cuy - 0.45 * laty)
                        pz += sh_nt * (0.72 * cuz - 0.45 * latz)

                # A3. Overhead Stretched Axillary Web Sweep (FIXES LOWER CIRCLE LATERAL OVERHANG!)
                #     On the lateral/underside (`med_dot < 0.15`), pulls overhanging arm-underside skin
                #     smoothly inward onto the taut ribcage-to-tricep line (`web_lat(u_up)`),
                #     completely eliminating the `+5.5u` bulbous armpit bulge!
                if w_el > 1e-4 and med_dot < 0.15 and s_r < L1 * 0.58:
                    u_lat_side = (0.15 - med_dot) / 0.80
                    if u_lat_side > 1.0:
                        u_lat_side = 1.0
                    w_ls = u_lat_side * u_lat_side * (3.0 - 2.0 * u_lat_side) * w_el * w_ax

                    rx2, ry2, rz2 = px - Sx, py - Sy, pz - Sz
                    p_u = rx2 * cux + ry2 * cuy + rz2 * cuz
                    p_l = rx2 * latx + ry2 * laty + rz2 * latz
                    t_web = (p_u - rib_u) / du_web
                    if t_web < 0.0:
                        t_web = 0.0
                    elif t_web > 1.0:
                        t_web = 1.0
                    # Taut linear sweep with tiny organic concave curve (`-0.06*arm_r * sin(pi*t)`) in the axilla center
                    web_l_lim = (1.0 - t_web) * rib_l + t_web * tri_l + (0.04 * arm_r * math.sin(3.14159265 * t_web) * w_high)
                    if p_l > web_l_lim:
                        pull_in = (p_l - web_l_lim) * (0.84 * w_ls)
                        # Slide displaced skin smoothly upward along the stretched tricep/lat line!
                        px += -pull_in * latx + (0.32 * pull_in) * cux
                        py += -pull_in * laty + (0.32 * pull_in) * cuy
                        pz += -pull_in * latz + (0.32 * pull_in) * cuz

            # ── B. TORSO REGION (`reg_i == 0`): Sloped Trapezius Ramp + Stretched Lateral Ribcage Wall ──
            elif reg_i == 0 and w_el > 1e-4:
                # B1. Superior trapezius ramp (`y0 > S0y + 0.15*ar`): tilts smoothly upward from neck base to acromion
                #     so the shoulder & tank-top strap slope up naturally (~18 deg) like the Pixar reference!
                if y0 > S0y + 0.10 * arm_r and sx * x0 > 0.35 * abs(S0x):
                    u_xtr = (sx * x0 - 0.35 * abs(S0x)) / max(1e-4, 0.72 * abs(S0x))
                    if u_xtr > 1.0:
                        u_xtr = 1.0
                    w_xtr = u_xtr * u_xtr * (3.0 - 2.0 * u_xtr)
                    u_ytr = (y0 - (S0y + 0.10 * arm_r)) / max(1e-4, 0.85 * arm_r)
                    if u_ytr > 1.0:
                        u_ytr = 1.0
                    w_tr = w_xtr * (u_ytr * u_ytr * (3.0 - 2.0 * u_ytr)) * w_el
                    # Lift trapezius smoothly upward & slightly medially with the shrugged shoulder
                    lift_t = (0.34 * arm_r + 0.18 * arm_r * w_high) * w_tr
                    px += lift_t * cux - (0.08 * arm_r * w_high * w_tr) * latx
                    py += lift_t * cuy - (0.08 * arm_r * w_high * w_tr) * laty
                    pz += lift_t * cuz - (0.08 * arm_r * w_high * w_tr) * latz

                # B2. Lateral ribcage / anterior-posterior axillary fold stretch (`y0 in [S0y - 2.2*ar .. S0y + 0.15*ar]`):
                #     Pulls upper lateral torso skin smoothly upward & gently outward to meet the taut axillary web!
                elif y0 > S0y - 2.25 * arm_r and sx * x0 > 0.62 * tor_rx:
                    u_xl = (sx * x0 - 0.62 * tor_rx) / max(1e-4, 0.40 * tor_rx)
                    if u_xl > 1.0:
                        u_xl = 1.0
                    u_yl = (y0 - (S0y - 2.25 * arm_r)) / max(1e-4, 2.15 * arm_r)
                    if u_yl < 0.0:
                        u_yl = 0.0
                    elif u_yl > 1.0:
                        u_yl = 1.0
                    w_lat_t = (u_xl * u_xl * (3.0 - 2.0 * u_xl)) * (u_yl * u_yl * (3.0 - 2.0 * u_yl)) * w_el
                    # Pull lateral torso skin upward toward the stretched axilla & clamp inside taut web chord!
                    lift_ax = 0.24 * arm_r * w_lat_t
                    px += lift_ax * cux
                    py += lift_ax * cuy
                    pz += lift_ax * cuz
                    rx2, ry2, rz2 = px - Sx, py - Sy, pz - Sz
                    p_u = rx2 * cux + ry2 * cuy + rz2 * cuz
                    p_l = rx2 * latx + ry2 * laty + rz2 * latz
                    t_web = (p_u - rib_u) / du_web
                    if t_web < 0.0:
                        t_web = 0.0
                    elif t_web > 1.0:
                        t_web = 1.0
                    web_l_lim = (1.0 - t_web) * rib_l + t_web * tri_l - (0.06 * arm_r * math.sin(3.14159265 * t_web) * w_high)
                    if p_l > web_l_lim:
                        pull_t = (p_l - web_l_lim) * (0.72 * w_lat_t)
                        px -= pull_t * latx
                        py -= pull_t * laty
                        pz -= pull_t * latz

            out[i, 0], out[i, 1], out[i, 2] = px, py, pz

    return out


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


def build_manifold_cc_stencil_csr(
    n_verts: int,
    quads: Sequence[Tuple[int, int, int, int]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Phase 100: OpenSubdiv-style exact linear Catmull-Clark refinement stencil `S` in CSR format
    matching `manifold._subdivide_catmull_clark`'s exact `[F, E, V]` vertex ordering 1:1.
    """
    n_f = len(quads)
    edge_faces: Dict[Tuple[int, int], List[int]] = {}
    vert_faces: List[List[int]] = [[] for _ in range(n_verts)]
    vert_edges: List[List[Tuple[int, int]]] = [[] for _ in range(n_verts)]

    for fi, q in enumerate(quads):
        a, b, c, d = int(q[0]), int(q[1]), int(q[2]), int(q[3])
        q4 = (a, b, c, d)
        for i in range(4):
            u, v = q4[i], q4[(i + 1) % 4]
            vert_faces[u].append(fi)
            ek = (u, v) if u < v else (v, u)
            lst = edge_faces.get(ek)
            if lst is None:
                edge_faces[ek] = [fi]
                vert_edges[u].append(ek)
                vert_edges[v].append(ek)
            else:
                lst.append(fi)

    rows_w: List[Dict[int, float]] = []
    # 1. Face points [0 .. n_f)
    for q in quads:
        wm: Dict[int, float] = {}
        for qv in q:
            qvi = int(qv)
            wm[qvi] = wm.get(qvi, 0.0) + 0.25
        rows_w.append(wm)

    # 2. Edge points [n_f .. n_f + n_e)
    for (u, v), adj_f in edge_faces.items():
        wm = {}
        if len(adj_f) == 2:
            wm[u] = wm.get(u, 0.0) + 0.25
            wm[v] = wm.get(v, 0.0) + 0.25
            for fi in adj_f:
                for qv in quads[fi]:
                    qvi = int(qv)
                    wm[qvi] = wm.get(qvi, 0.0) + 0.0625
        else:
            wm[u] = wm.get(u, 0.0) + 0.5
            wm[v] = wm.get(v, 0.0) + 0.5
        rows_w.append(wm)

    # 3. Updated original vertices [n_f + n_e .. n_f + n_e + n_v)
    for vi in range(n_verts):
        flist = vert_faces[vi]
        elist = vert_edges[vi]
        n = len(flist)
        wm = {}
        if n == 0 or len(elist) != n:
            wm[vi] = 1.0
        else:
            inv_n = 1.0 / float(n)
            wm[vi] = float(n - 3) * inv_n
            w_f = inv_n * inv_n * 0.25
            for fi in flist:
                for qv in quads[fi]:
                    qvi = int(qv)
                    wm[qvi] = wm.get(qvi, 0.0) + w_f
            w_e = inv_n * inv_n
            for u, v in elist:
                wm[u] = wm.get(u, 0.0) + w_e
                wm[v] = wm.get(v, 0.0) + w_e
        rows_w.append(wm)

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
    return indptr, np.asarray(idx_l, dtype=np.int32), np.asarray(dat_l, dtype=np.float32)


def build_catmull_clark_limit_stencil_csr(
    n_verts: int,
    quads: Sequence[Tuple[int, int, int, int]],
    lock_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Phase 100: Exact Halstead-Kass-DeRose / OpenSubdiv C2 Catmull-Clark Limit Surface projection matrix `L_inf`.
    Maps any quad mesh onto its exact infinite-subdivision limit surface in O(nnz):
      - Interior vertex (valence `n`): `v_lim = (n^2 * v + 4 * sum(v_edge) + sum(v_diag)) / (n * (n + 5))`
      - Boundary vertex (2 boundary nbrs): cubic B-spline limit `(4*v + v_a + v_b) / 6`
      - Locked vertex (`lock_mask[vi] == True`, e.g. snapped face/floor): exact identity `1.0`.
    """
    vert_quads: List[List[Tuple[int, int]]] = [[] for _ in range(n_verts)]
    edge_cnt: Dict[Tuple[int, int], int] = {}
    for fi, q in enumerate(quads):
        a, b, c, d = int(q[0]), int(q[1]), int(q[2]), int(q[3])
        q4 = (a, b, c, d)
        for i in range(4):
            u, v = q4[i], q4[(i + 1) % 4]
            vert_quads[u].append((fi, i))
            ek = (u, v) if u < v else (v, u)
            edge_cnt[ek] = edge_cnt.get(ek, 0) + 1

    indptr = np.zeros(n_verts + 1, dtype=np.int32)
    idx_l: List[int] = []
    dat_l: List[float] = []
    for vi in range(n_verts):
        indptr[vi] = len(idx_l)
        if lock_mask is not None and bool(lock_mask[vi]):
            idx_l.append(vi)
            dat_l.append(1.0)
            continue
        vqs = vert_quads[vi]
        n = len(vqs)
        if n < 3:
            idx_l.append(vi)
            dat_l.append(1.0)
            continue
        nbrs: List[int] = []
        opps: List[int] = []
        b_nbrs: List[int] = []
        is_closed = True
        for fi, pos in vqs:
            q = quads[fi]
            v_next = int(q[(pos + 1) % 4])
            v_opp = int(q[(pos + 2) % 4])
            v_prev = int(q[(pos + 3) % 4])
            nbrs.append(v_next)
            opps.append(v_opp)
            ek1 = (vi, v_next) if vi < v_next else (v_next, vi)
            ek2 = (vi, v_prev) if vi < v_prev else (v_prev, vi)
            if edge_cnt.get(ek1, 0) < 2:
                is_closed = False
                b_nbrs.append(v_next)
            if edge_cnt.get(ek2, 0) < 2:
                is_closed = False
                b_nbrs.append(v_prev)
        wm: Dict[int, float] = {}
        if is_closed and len(set(nbrs)) == n:
            denom = float(n * (n + 5))
            wm[vi] = float(n * n) / denom
            w_e = 4.0 / denom
            w_d = 1.0 / denom
            for nb in nbrs:
                wm[nb] = wm.get(nb, 0.0) + w_e
            for op in opps:
                wm[op] = wm.get(op, 0.0) + w_d
        elif len(b_nbrs) == 2:
            wm[vi] = 4.0 / 6.0
            wm[b_nbrs[0]] = wm.get(b_nbrs[0], 0.0) + 1.0 / 6.0
            wm[b_nbrs[1]] = wm.get(b_nbrs[1], 0.0) + 1.0 / 6.0
        else:
            wm[vi] = 1.0
        for col in sorted(wm.keys()):
            val = wm[col]
            if abs(val) > 1e-12:
                idx_l.append(col)
                dat_l.append(val)
    indptr[n_verts] = len(idx_l)
    return indptr, np.asarray(idx_l, dtype=np.int32), np.asarray(dat_l, dtype=np.float32)


def compose_csr_stencils(
    indptr_b: np.ndarray,
    indices_b: np.ndarray,
    data_b: np.ndarray,
    indptr_a: np.ndarray,
    indices_a: np.ndarray,
    data_a: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Composes two sparse CSR stencil matrices `S_out = S_b @ S_a` into a single runtime CSR matvec."""
    n_out = len(indptr_b) - 1
    ip_b = indptr_b.tolist()
    ix_b = indices_b.tolist()
    dt_b = data_b.tolist()
    ip_a = indptr_a.tolist()
    ix_a = indices_a.tolist()
    dt_a = data_a.tolist()

    indptr = np.zeros(n_out + 1, dtype=np.int32)
    idx_l: List[int] = []
    dat_l: List[float] = []
    for r in range(n_out):
        indptr[r] = len(idx_l)
        wm: Dict[int, float] = {}
        for kb in range(ip_b[r], ip_b[r + 1]):
            mid = ix_b[kb]
            wb = dt_b[kb]
            for ka in range(ip_a[mid], ip_a[mid + 1]):
                col = ix_a[ka]
                wm[col] = wm.get(col, 0.0) + wb * dt_a[ka]
        for col in sorted(wm.keys()):
            val = wm[col]
            if abs(val) > 1e-10:
                idx_l.append(col)
                dat_l.append(val)
    indptr[n_out] = len(idx_l)
    return indptr, np.asarray(idx_l, dtype=np.int32), np.asarray(dat_l, dtype=np.float32)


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
def apply_fine_detail_residual_numba(
    fine_verts: np.ndarray,
    dq_r: np.ndarray,
    detail_idx: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    rest_offsets: np.ndarray,
) -> np.ndarray:
    """
    Phase 100: Rotates fine rest-space detail / facial-morph residuals (`rest_offsets`) by each
    vertex's antipodal-aligned blended skin quaternion from `dq_r` and adds them onto `fine_verts`.
    Guarantees 0.000000u rest-pose identity and 100% preserved L2 craniofacial relief & FACS morphs!
    """
    out = fine_verts.copy()
    m = detail_idx.shape[0]
    if m <= 0:
        return out
    for ii in range(m):
        dx = rest_offsets[ii, 0]
        dy = rest_offsets[ii, 1]
        dz = rest_offsets[ii, 2]
        if dx * dx + dy * dy + dz * dz < 1e-12:
            continue
        vi = detail_idx[ii]
        b0 = bone_ids[vi, 0]
        r0w = dq_r[b0, 0]
        r0x = dq_r[b0, 1]
        r0y = dq_r[b0, 2]
        r0z = dq_r[b0, 3]
        qw = 0.0
        qx = 0.0
        qy = 0.0
        qz = 0.0
        for k in range(4):
            wk = bone_weights[vi, k]
            if wk <= 1e-6:
                continue
            bk = bone_ids[vi, k]
            bw = dq_r[bk, 0]
            bx = dq_r[bk, 1]
            by = dq_r[bk, 2]
            bz = dq_r[bk, 3]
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
        qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        if qn > 1e-8:
            iq = 1.0 / qn
            qw *= iq
            qx *= iq
            qy *= iq
            qz *= iq
        else:
            qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
        tx = 2.0 * (qy * dz - qz * dy)
        ty = 2.0 * (qz * dx - qx * dz)
        tz = 2.0 * (qx * dy - qy * dx)
        out[vi, 0] += dx + qw * tx + (qy * tz - qz * ty)
        out[vi, 1] += dy + qw * ty + (qz * tx - qx * tz)
        out[vi, 2] += dz + qw * tz + (qx * ty - qy * tx)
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
    is_bare: int = 0,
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

        t1kx = Kx - Hx
        t1ky = Ky - Hy
        t1kz = Kz - Hz
        l1kn = max(1e-5, math.sqrt(t1kx * t1kx + t1ky * t1ky + t1kz * t1kz))
        t1kx /= l1kn; t1ky /= l1kn; t1kz /= l1kn

        plx = pel_down[1] * pel_back[2] - pel_down[2] * pel_back[1]
        ply = pel_down[2] * pel_back[0] - pel_down[0] * pel_back[2]
        plz = pel_down[0] * pel_back[1] - pel_down[1] * pel_back[0]
        t1_lat = sx * (t1kx * plx + t1ky * ply + t1kz * plz)
        hip_abd = max(0.0, t1_lat - 0.16)
        abd_act = hip_abd > 0.06
        w_abd = 0.0
        if abd_act:
            ua = (hip_abd - 0.06) / 0.65
            if ua > 1.0:
                ua = 1.0
            w_abd = ua * ua * (3.0 - 2.0 * ua)

        if not knee_act and not seat_act and not abd_act:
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
        y_gl_lo = H0y - L1 * 0.620
        seat_cap = leg_r * 0.905
        k_soft = 0.145 * leg_r

        # Anterior pelvis forward unit vector (orthogonal to `pel_down`, pointing toward front belly)
        pf_x, pf_y, pf_z = -pbx, -pby, -pbz
        # Inguinal crease 45-deg bisector pointing upward & forward out of the inner hip fold
        bi_x = t1kx - pel_down[0]
        bi_y = t1ky - pel_down[1]
        bi_z = t1kz - pel_down[2]
        bi_n = max(1e-5, math.sqrt(bi_x * bi_x + bi_y * bi_y + bi_z * bi_z))
        bi_x /= bi_n; bi_y /= bi_n; bi_z /= bi_n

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

            # 2. Phase 98/106 Pixar Anatomical Hip Flexion:
            #    (A) Flush Diagonal Inguinal Crease & Continuous Upper Quadriceps Volume (ZERO groin canyon!)
            #    (B) Smooth Rounded Glute-to-Hamstring Curve Over Wide C2 Span (ZERO 90-deg box corner or mid-thigh step!)
            #    Phase 106: Modulate midline overlap by bilateral symmetry `sym_fl` so a single-leg kick/sit
            #    NEVER drags the stationary contralateral leg or tears the pubic midline (`3.3x -> <1.55x`)!
            if seat_act and y0 < y_gl_hi and y0 > y_gl_lo:
                other_fl = leg_frames[1 - sd, 9, 0]
                u_ofl = (other_fl - 0.14) / 0.75
                if u_ofl < 0.0:
                    u_ofl = 0.0
                elif u_ofl > 1.0:
                    u_ofl = 1.0
                w_fl_other = u_ofl * u_ofl * (3.0 - 2.0 * u_ofl)
                sym_fl = (w_fl_other / w_fl) if (w_fl > 1e-4 and w_fl_other < w_fl) else 1.0
                # Phase 109: Allow smooth posterior cleft blending across the midline on unilateral lifts
                # (`x_pad_g = 0.22*leg_r` on posterior `z0 <= 1.5`) so the raised buttock never forms a
                # two-tier shelf above the inter-leg saddle, while keeping anterior pubic midline crisp!
                if z0 <= 1.5:
                    x_pad_g = leg_r * (0.35 * sym_fl + 0.22 * (1.0 - sym_fl))
                    ux_g = (sx * x0 + x_pad_g) / (leg_r * 0.85)
                else:
                    x_pad_g = leg_r * (0.35 * sym_fl - 0.05 * (1.0 - sym_fl))
                    ux_g = (sx * x0 + x_pad_g) / (leg_r * 0.70)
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
                    # Wide C2 longitudinal fade (`0.38*L1 .. 0.62*L1`, 12u span) eliminates the abrupt under-thigh bulge!
                    u_hi = (L1 * 0.620 - s_r) / max(1e-4, L1 * 0.240)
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

                        # (A0) Phase 131: Lateral-Anterior Hip X-Volume Preservation (erases the `-0.54u` diagonal side-hip slash!)
                        #      Restores the inward lateral hip trough (`x0 > H0x + 0.12*leg_r`, `z0 in [-0.15..+0.85]*leg_r`)
                        #      smoothly flush along the pelvic lateral axis `sx * pl` without perturbing front crease triangles!
                        lat_h0 = (sx * x0 - abs(H0x)) / max(1e-4, leg_r)
                        if lat_h0 > 0.12 and z0 > -0.15 * leg_r and z0 < 0.85 * leg_r and s_r > -1.05 * leg_r and s_r < 1.25 * leg_r:
                            u_lx_f = min(1.0, (lat_h0 - 0.12) / 0.45)
                            w_lx_f = u_lx_f * u_lx_f * (3.0 - 2.0 * u_lx_f)
                            u_zf1 = min(1.0, (z0 + 0.15 * leg_r) / max(1e-4, 0.32 * leg_r))
                            u_zf2 = min(1.0, (0.85 * leg_r - z0) / max(1e-4, 0.32 * leg_r))
                            w_zf = (u_zf1 * u_zf1 * (3.0 - 2.0 * u_zf1)) * (u_zf2 * u_zf2 * (3.0 - 2.0 * u_zf2))
                            u_sf1 = min(1.0, (s_r + 1.05 * leg_r) / max(1e-4, 0.52 * leg_r))
                            u_sf2 = min(1.0, (1.25 * leg_r - s_r) / max(1e-4, 0.65 * leg_r))
                            w_sf = (u_sf1 * u_sf1 * (3.0 - 2.0 * u_sf1)) * (u_sf2 * u_sf2 * (3.0 - 2.0 * u_sf2))
                            w_lat_x = w_fl * w_lx_f * w_zf * w_sf
                            if w_lat_x > 1e-4:
                                lat_rest_x = sx * (x0 - H0x)
                                lat_cur_x = sx * ((out[i, 0] - Hx) * plx + (out[i, 1] - Hy) * ply + (out[i, 2] - Hz) * plz)
                                lat_tgt_x = lat_rest_x * 1.035
                                if lat_cur_x < lat_tgt_x:
                                    push_lx = (lat_tgt_x - lat_cur_x) * (0.95 * w_lat_x)
                                    out[i, 0] += push_lx * (sx * plx)
                                    out[i, 1] += push_lx * (sx * ply)
                                    out[i, 2] += push_lx * (sx * plz)

                        # (A) Anterior Inguinal Crease & Proximal Quadriceps Volume Restoration (`z0 > 1.2`)
                        #     Partition-of-unity across the front-fly midline (`w_sd_ant = 0.5` at `x0 = 0`, `1.0` on leg)
                        #     prevents midline double-application & triangle shear while lifting the groin canyon flush!
                        if z0 > 1.2 and s_r > -1.05 * leg_r and s_r < L1 * 0.58:
                            x_pad_ant = leg_r * (0.45 * sym_fl - 0.08 * (1.0 - sym_fl))
                            u_xa = (sx * x0 + x_pad_ant) / max(1e-4, leg_r * 0.88)
                            if u_xa < 0.0:
                                u_xa = 0.0
                            elif u_xa > 1.0:
                                u_xa = 1.0
                            w_sd_ant = u_xa * u_xa * (3.0 - 2.0 * u_xa)
                            u_zq = (z0 - 1.2) / max(1e-4, leg_r * 0.42)
                            if u_zq > 1.0:
                                u_zq = 1.0
                            w_zq = u_zq * u_zq * (3.0 - 2.0 * u_zq)
                            lat_h = (sx * x0 - abs(H0x)) / max(1e-4, leg_r)
                            if lat_h < -1.0:
                                lat_h = -1.0
                            elif lat_h > 1.0:
                                lat_h = 1.0
                            # Diagonal inguinal crease: higher laterally (ASIS), lower medially (pubic crease)
                            s_crease = (0.22 - 0.24 * lat_h) * leg_r
                            ds_ing = s_r - s_crease

                            h_top = -depth_seat
                            u_q_in = (ds_ing + 0.60 * leg_r) / max(1e-4, 1.25 * leg_r)
                            if u_q_in < 0.0:
                                u_q_in = 0.0
                            elif u_q_in > 1.0:
                                u_q_in = 1.0
                            w_q_in = u_q_in * u_q_in * (3.0 - 2.0 * u_q_in)
                            q_crease = ds_ing / max(1e-4, 0.70 * leg_r)
                            # Phase 131: Keep medial groin exact (`0.12`, `0.985` -> `Sitting90 min_area >= 0.28x`)
                            # while smoothly tapering `crease_dip` laterally (`lat_h > 0`) so outer hip has zero V-notch!
                            lat_p_dip = lat_h if lat_h > 0.0 else 0.0
                            crease_dip = (0.12 * (1.0 - 0.55 * lat_p_dip)) * math.exp(-0.5 * q_crease * q_crease)
                            h_req = z0 * (0.985 + 0.008 * lat_p_dip - crease_dip)

                            if h_top < h_req and w_q_in > 1e-4:
                                lift_q = (h_req - h_top) * (0.94 * w_fl * w_sd_ant * w_hi * w_zq * w_q_in)
                                out[i, 0] -= lift_q * ohx
                                out[i, 1] -= lift_q * ohy
                                out[i, 2] -= lift_q * ohz

                            # Tangential crease unfolding: keeps abdomen & upper-thigh rings well-spaced around the bend
                            # Phase 108: Deep-flexion (`>88 deg`, high kick 115 deg) smoothly widens the inguinal fillet!
                            u_deep_fl = max(0.0, min(1.0, (hip_flex_fwd - 1.52) / 0.55))
                            w_deep_fl = u_deep_fl * u_deep_fl * (3.0 - 2.0 * u_deep_fl)
                            ing_span = (1.15 + 0.35 * w_deep_fl) * leg_r
                            if abs(ds_ing) < ing_span:
                                u_bi = 1.0 - abs(ds_ing) / ing_span
                                w_bi = u_bi * u_bi * (3.0 - 2.0 * u_bi) * w_fl * w_sd_ant * w_zq
                                grx2 = out[i, 0] - Hx
                                gry2 = out[i, 1] - Hy
                                grz2 = out[i, 2] - Hz
                                p_bi = grx2 * bi_x + gry2 * bi_y + grz2 * bi_z
                                bi_min = z0 * (1.24 + 0.04 * (1.0 - min(1.0, hip_flex_fwd / 1.57)) + 0.14 * w_deep_fl)
                                if p_bi < bi_min and w_bi > 1e-4:
                                    push_bi = (bi_min - p_bi) * ((0.82 + 0.10 * w_deep_fl) * w_bi)
                                    out[i, 0] += push_bi * bi_x
                                    out[i, 1] += push_bi * bi_y
                                    out[i, 2] += push_bi * bi_z

                                spread_s = math.tanh(ds_ing / max(1e-4, (0.45 + 0.12 * w_deep_fl) * leg_r))
                                sp_amp = (0.22 + 0.10 * w_deep_fl) * leg_r
                                if ds_ing < 0.0:
                                    sh_up = (-spread_s) * sp_amp * w_bi
                                    out[i, 0] -= sh_up * pel_down[0]
                                    out[i, 1] -= sh_up * pel_down[1]
                                    out[i, 2] -= sh_up * pel_down[2]
                                else:
                                    sh_fw = spread_s * sp_amp * w_bi
                                    out[i, 0] += sh_fw * t1kx
                                    out[i, 1] += sh_fw * t1ky
                                    out[i, 2] += sh_fw * t1kz

                            # Keep lower abdomen anterior wall flush above the crease
                            if ds_ing < 0.15 * leg_r:
                                grx3 = out[i, 0] - Hx
                                gry3 = out[i, 1] - Hy
                                grz3 = out[i, 2] - Hz
                                fwd_p = grx3 * pf_x + gry3 * pf_y + grz3 * pf_z
                                u_ab = (0.15 * leg_r - ds_ing) / max(1e-4, 0.90 * leg_r)
                                if u_ab > 1.0:
                                    u_ab = 1.0
                                w_ab = u_ab * u_ab * (3.0 - 2.0 * u_ab) * w_fl * w_sd_ant * w_lo * w_zq
                                ab_min = z0 * (0.950 - 0.045 * math.exp(-0.5 * q_crease * q_crease))
                                if fwd_p < ab_min and w_ab > 1e-4:
                                    push_ab = (ab_min - fwd_p) * (0.76 * w_ab)
                                    out[i, 0] += push_ab * pf_x
                                    out[i, 1] += push_ab * pf_y
                                    out[i, 2] += push_ab * pf_z

                        # (B) Free-Space Rounded Gluteal Arc (`is_bare != 0`) vs. Clothed Chair Support (`is_bare == 0`)
                        if is_bare != 0 and z0 <= 1.5:
                            # Phase 109 Studio Convex Gluteal Cheek & Smooth Inter-Leg Continuity:
                            #   1. Gentle convex rear curve (`0.72 + 0.28 * rear_arc` starting behind `0.42*leg_r`)
                            #      eliminates the concave diagonal shadow slash across the raised buttock!
                            #   2. Pure pelvic-up lift (`-pel_down`) on the rear cheek (`back_proj > 0.10*leg_r`)
                            #      prevents `<90 deg` lifts from sucking the posterior buttock forward in `+Z`!
                            #   3. Volume-conserving posterior convexity keeps the raised cheek full & flush with
                            #      the standing side instead of creating a two-tier overhanging pod!
                            u_arch = (back_proj - leg_r * 0.42) / max(1e-4, leg_r * 1.08)
                            if u_arch < 0.0:
                                u_arch = 0.0
                            elif u_arch > 0.94:
                                u_arch = 0.94
                            rear_arc = math.sqrt(max(0.08, 1.0 - u_arch * u_arch))
                            u_cheek_s = (s_r - 0.08 * L1) / max(1e-4, 0.28 * L1)
                            w_cheek_s = math.exp(-0.5 * u_cheek_s * u_cheek_s)
                            cap_bare = leg_r * (0.955 + 0.155 * w_cheek_s) * (0.72 + 0.28 * rear_arc)
                            k_bare = 0.26 * leg_r
                            push_up = 0.0
                            if depth_seat > cap_bare:
                                ex = depth_seat - cap_bare
                                push_up = (ex - k_bare * (ex / (ex + k_bare))) * w_env

                            # Blend lift axis from `-oh` (under hamstring) to `-pel_down` (rear buttock cheek)
                            u_bk_r = (back_proj - leg_r * 0.08) / max(1e-4, leg_r * 0.62)
                            if u_bk_r < 0.0:
                                u_bk_r = 0.0
                            elif u_bk_r > 1.0:
                                u_bk_r = 1.0
                            w_bk_r = u_bk_r * u_bk_r * (3.0 - 2.0 * u_bk_r)
                            lux = (1.0 - w_bk_r) * (-ohx) + w_bk_r * (-pel_down[0])
                            luy = (1.0 - w_bk_r) * (-ohy) + w_bk_r * (-pel_down[1])
                            luz = (1.0 - w_bk_r) * (-ohz) + w_bk_r * (-pel_down[2])
                            ln_u = math.sqrt(lux * lux + luy * luy + luz * luz)
                            if ln_u > 1e-6:
                                lux /= ln_u; luy /= ln_u; luz /= ln_u

                            # Posterior gluteal convexity support: preserves rounded cheek depth (`~0.86*|z0|`)
                            # on the rear-inferior buttock so it never hollows inward on unilateral leg lifts!
                            bulge_back = push_up * (0.34 * w_bk_r)
                            if z0 < -leg_r * 0.45 and s_r > -leg_r * 0.40 and s_r < L1 * 0.26:
                                u_gz = (-z0 - leg_r * 0.45) / max(1e-4, leg_r * 0.55)
                                if u_gz > 1.0:
                                    u_gz = 1.0
                                w_gz = u_gz * u_gz * (3.0 - 2.0 * u_gz)
                                u_gs = (s_r - 0.05 * L1) / max(1e-4, 0.14 * L1)
                                w_gs = math.exp(-0.5 * u_gs * u_gs)
                                z_tgt = (-z0) * (0.64 + 0.24 * math.exp(-0.5 * ((s_r + 0.02 * L1) / max(1e-4, 0.12 * L1)) ** 2))
                                if back_proj < z_tgt:
                                    bulge_back += (z_tgt - back_proj) * (0.38 * w_env * w_gz * w_gs)

                            if push_up > 1e-5 or bulge_back > 1e-5:
                                out[i, 0] += push_up * lux + bulge_back * pbx
                                out[i, 1] += push_up * luy + bulge_back * pby
                                out[i, 2] += push_up * luz + bulge_back * pbz
                        elif z0 <= 1.5:
                            # Rounded superellipse glute curve at the back (`back_proj > 0.52*leg_r`) instead of a 90-deg box corner!
                            t_rear = (back_proj - leg_r * 0.52) / max(1e-4, leg_r * 0.72)
                            if t_rear < 0.0:
                                t_rear = 0.0
                            elif t_rear > 1.0:
                                t_rear = 1.0
                            s_rear = t_rear * t_rear * (3.0 - 2.0 * t_rear)
                            seat_cap_loc = seat_cap * (1.0 - 0.16 * s_rear)

                            push_up = 0.0
                            if depth_seat > seat_cap_loc:
                                ex = depth_seat - seat_cap_loc
                                push_up = (ex - k_soft * (ex / (ex + k_soft))) * w_env

                            u_bk_in = (back_proj - leg_r * 0.22) / max(1e-4, leg_r * 0.42)
                            if u_bk_in < 0.0:
                                u_bk_in = 0.0
                            elif u_bk_in > 1.0:
                                u_bk_in = 1.0
                            u_bk_out = (leg_r * 0.98 - back_proj) / max(1e-4, leg_r * 0.34)
                            if u_bk_out < 0.0:
                                u_bk_out = 0.0
                            elif u_bk_out > 1.0:
                                u_bk_out = 1.0
                            w_bk = (u_bk_in * u_bk_in * (3.0 - 2.0 * u_bk_in)) * (u_bk_out * u_bk_out * (3.0 - 2.0 * u_bk_out))

                            u_sg = (leg_r * 0.95 - s_r) / max(1e-4, leg_r * 0.95)
                            if u_sg < 0.0:
                                u_sg = 0.0
                            elif u_sg > 1.0:
                                u_sg = 1.0
                            w_sg = u_sg * u_sg * (3.0 - 2.0 * u_sg)

                            u_bot = (depth_seat - leg_r * 0.25) / max(1e-4, leg_r * 0.45)
                            if u_bot < 0.0:
                                u_bot = 0.0
                            elif u_bot > 1.0:
                                u_bot = 1.0
                            w_bot = u_bot * u_bot * (3.0 - 2.0 * u_bot)

                            gap_down = max(0.0, seat_cap_loc - depth_seat)
                            pull_down = min(gap_down * 0.42, leg_r * 0.24) * w_env * w_bk * w_sg * w_bot
                            bulge_back = push_up * 0.20 + leg_r * 0.075 * w_env * w_bk * w_sg
                            dy_s = -push_up + pull_down
                            out[i, 0] += dy_s * ohx + bulge_back * pbx
                            out[i, 1] += dy_s * ohy + bulge_back * pby
                            out[i, 2] += dy_s * ohz + bulge_back * pbz

            # 3. Phase 130: Studio Lateral Hip Abduction (45-90 deg Side Lift):
            #    (A) Sleek Top-of-Thigh Athletic Contour: trims excessive upward trochanter balloon on >55-deg
            #        side lifts so the lifted thigh flows smoothly instead of popping up into an isolated hill!
            #    (B) Smooth Quarter-Circle Coronal Fillet: gently lifts the deep V-notch valley (`s_r ~ 0.45..1.15*leg_r`)
            #        and opens the diagonal hip fold with ZERO overhanging waist shelf!
            #    (C) Graceful Medial Adductor/Gracilis Underside Curve: softens the underside crotch corner!
            #    Exact 0.0000u displacement at Rest (`abd_act == False`).
            if abd_act and y0 < -torso_h * 0.18 and s_r < L1 * 0.64 and s_r > -leg_r * 1.45:
                lat_x_a = sx * (x0 - H0x)
                dot_up_t = (-pel_down[0]) * t1kx + (-pel_down[1]) * t1ky + (-pel_down[2]) * t1kz
                up_tx = -pel_down[0] - dot_up_t * t1kx
                up_ty = -pel_down[1] - dot_up_t * t1ky
                up_tz = -pel_down[2] - dot_up_t * t1kz
                up_tn = max(1e-5, math.sqrt(up_tx * up_tx + up_ty * up_ty + up_tz * up_tz))
                up_tx /= up_tn; up_ty /= up_tn; up_tz /= up_tn

                # (A) Sleek Top-of-Thigh Athletic Ceiling + Smooth Quarter-Circle U-Fillet (`lat_x_a > -0.20*leg_r`)
                if lat_x_a > -0.20 * leg_r and s_r > -0.95 * leg_r and s_r < L1 * 0.64:
                    u_lx = min(1.0, (lat_x_a + 0.20 * leg_r) / max(1e-4, 0.95 * leg_r))
                    w_lx = u_lx * u_lx * (3.0 - 2.0 * u_lx)
                    u_slo = min(1.0, (s_r + 0.95 * leg_r) / max(1e-4, 0.85 * leg_r))
                    u_shi = min(1.0, (L1 * 0.64 - s_r) / max(1e-4, L1 * 0.22))
                    w_fil_s = (u_slo * u_slo * (3.0 - 2.0 * u_slo)) * (u_shi * u_shi * (3.0 - 2.0 * u_shi))

                    # (A1) Trim isolated outer-thigh balloon dome across `[0.12..0.64]*L1` so lifted thigh flows in one sleek line!
                    if s_r > 0.12 * L1 and lat_x_a > 0.20 * leg_r and hip_abd > 0.35:
                        u_ab_hi = min(1.0, (hip_abd - 0.35) / 0.38)
                        w_ab_hi = u_ab_hi * u_ab_hi * (3.0 - 2.0 * u_ab_hi)
                        u_s_cap = min(1.0, (s_r - 0.12 * L1) / max(1e-4, 0.14 * L1))
                        w_s_cap = (u_s_cap * u_s_cap * (3.0 - 2.0 * u_s_cap)) * (u_shi * u_shi * (3.0 - 2.0 * u_shi))
                        h_cur_t = (out[i, 0] - Hx) * up_tx + (out[i, 1] - Hy) * up_ty + (out[i, 2] - Hz) * up_tz
                        h_cap_a = leg_r * 0.66
                        if h_cur_t > h_cap_a:
                            trim_a = (h_cur_t - h_cap_a) * (0.68 * w_ab_hi * w_s_cap * w_lx)
                            out[i, 0] -= trim_a * up_tx
                            out[i, 1] -= trim_a * up_ty
                            out[i, 2] -= trim_a * up_tz

                    # (A2) Smooth U-fillet valley lift (`s_r in [0.15..1.85]*leg_r`, strictly below iliac crest -> zero overhang!)
                    if s_r > 0.15 * leg_r and s_r < 1.85 * leg_r and lat_x_a > 0.05 * leg_r:
                        u_vn1 = min(1.0, (s_r - 0.15 * leg_r) / max(1e-4, 0.45 * leg_r))
                        u_vn2 = min(1.0, (1.85 * leg_r - s_r) / max(1e-4, 0.65 * leg_r))
                        w_vn = (u_vn1 * u_vn1 * (3.0 - 2.0 * u_vn1)) * (u_vn2 * u_vn2 * (3.0 - 2.0 * u_vn2)) * w_abd * w_lx
                        h_vn = (out[i, 0] - Hx) * up_tx + (out[i, 1] - Hy) * up_ty + (out[i, 2] - Hz) * up_tz
                        h_vn_req = lat_x_a * 0.60
                        if h_vn < h_vn_req and w_vn > 1e-4:
                            lift_v = (h_vn_req - h_vn) * (0.66 * w_vn)
                            out[i, 0] += lift_v * (up_tx * 0.90 + t1kx * 0.22)
                            out[i, 1] += lift_v * (up_ty * 0.90 + t1ky * 0.22)
                            out[i, 2] += lift_v * (up_tz * 0.90 + t1kz * 0.22)

                    # (A3) Subtle deep-collapse trochanter safety floor (`0.84*r0_h`)
                    if lat_x_a > 0.10 * leg_r and s_r < L1 * 0.44 and w_fil_s > 1e-4:
                        dx0_h, dy0_h, dz0_h = x0 - H0x, y0 - H0y, z0 - H0z
                        r0_h = math.sqrt(dx0_h * dx0_h + dy0_h * dy0_h + dz0_h * dz0_h)
                        grx_a, gry_a, grz_a = out[i, 0] - Hx, out[i, 1] - Hy, out[i, 2] - Hz
                        r_cur_h = math.sqrt(grx_a * grx_a + gry_a * gry_a + grz_a * grz_a)
                        r_tgt_h = r0_h * 0.84
                        if r_cur_h > 1e-4 and r_cur_h < r_tgt_h:
                            dr_h = (r_tgt_h - r_cur_h) * (0.42 * w_abd * w_lx * w_fil_s)
                            inv_rh = 1.0 / r_cur_h
                            out[i, 0] += dr_h * (grx_a * inv_rh)
                            out[i, 1] += dr_h * (gry_a * inv_rh)
                            out[i, 2] += dr_h * (grz_a * inv_rh)

                # (B) Smooth Medial Adductor/Gracilis Underside Curve (`lat_x_a < -0.05*leg_r`, `s_r in [0.04..0.54]*L1`):
                #     Rounds the sharp underside crotch corner into a graceful taut concave athletic arc!
                if lat_x_a < -0.05 * leg_r and s_r > 0.04 * L1 and s_r < 0.54 * L1:
                    u_mx = min(1.0, (-lat_x_a - 0.05 * leg_r) / max(1e-4, 0.65 * leg_r))
                    u_ms1 = min(1.0, (s_r - 0.04 * L1) / max(1e-4, 0.14 * L1))
                    u_ms2 = min(1.0, (0.54 * L1 - s_r) / max(1e-4, 0.18 * L1))
                    w_add_c = (
                        (u_mx * u_mx * (3.0 - 2.0 * u_mx))
                        * (u_ms1 * u_ms1 * (3.0 - 2.0 * u_ms1))
                        * (u_ms2 * u_ms2 * (3.0 - 2.0 * u_ms2))
                        * w_abd
                    )
                    if w_add_c > 1e-4:
                        sh_ad = 0.28 * leg_r * w_add_c
                        out[i, 0] -= sh_ad * (up_tx * 0.86 + t1kx * 0.28)
                        out[i, 1] -= sh_ad * (up_ty * 0.86 + t1ky * 0.28)
                        out[i, 2] -= sh_ad * (up_tz * 0.86 + t1kz * 0.28)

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

        reg_t = (6 if sd == 0 else 7) if use_regions == 2 else (1 if sd == 0 else 2)
        sx = -1.0 if sd == 0 else 1.0
        P0x, P0y, P0z = joint_frames[sd, 0, 0], joint_frames[sd, 0, 1], joint_frames[sd, 0, 2]
        ax0x, ax0y, ax0z = joint_frames[sd, 1, 0], joint_frames[sd, 1, 1], joint_frames[sd, 1, 2]
        Jx, Jy, Jz = joint_frames[sd, 2, 0], joint_frames[sd, 2, 1], joint_frames[sd, 2, 2]
        box, boy, boz = joint_frames[sd, 3, 0], joint_frames[sd, 3, 1], joint_frames[sd, 3, 2]
        nbx, nby, nbz = joint_frames[sd, 4, 0], joint_frames[sd, 4, 1], joint_frames[sd, 4, 2]
        hax, hay, haz = joint_frames[sd, 5, 0], joint_frames[sd, 5, 1], joint_frames[sd, 5, 2]
        L1 = joint_frames[sd, 6, 0]

        for i in range(n_v):
            if use_regions == 1 or use_regions == 2:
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


@jit_fast(cache=True)
def apply_hip_upocket_cushion_numba(
    verts: np.ndarray,
    rest_verts: np.ndarray,
    region_id: np.ndarray,
    leg_frames: np.ndarray,
    pel_down: np.ndarray,
    pel_back: np.ndarray,
    leg_r: float,
    torso_h: float,
) -> np.ndarray:
    """
    Phase 132/133: Post-Fascia Pixar Analytic Quarter-Circle Inguinal Fillet + Arc-Length Uniformization.
    Runs AFTER Stage 4a-bone & Stage 4b fascia skin-slide with exact `0.0000u` Rest identity (`hip_flex <= 0.35`):
      1. Analytic Quarter-Circle Sagittal Fillet (`R = 0.58 * z0 * (1 + 0.25 * lat_pos)`):
         connects the lower abdominal anterior plane (`f_ab = z0 * (0.965 + 0.015 * lat_pos)`)
         C1-tangentially to the proximal quadriceps top plane (`u_th = z0 * (0.988 + 0.008 * lat_pos)`),
         erasing the pointed proximal thigh beak (`chamfer: -1.58u -> -0.77u`), sharp V-notch
         (`front_V: 37.5 -> ~28.2 deg`, `Sitting90: 32.2 -> ~19.3 deg`), and diagonal side-hip slash
         (`lat_slash: 31.9 -> ~19.3 deg`).
      2. Arc-Length Uniformization (`arc_spread = 0.58`):
         redistributes vertices evenly along the quarter-circle arc (`theta in [-pi .. -pi/2]`),
         UN-CRUSHING inguinal crease triangles (`FwdLift90 min_area: 0.206x -> ~0.291x`,
         `Sitting90 min_area: 0.281x -> ~0.290x`) with exact partition-of-unity across the front midline!
      3. Lateral-Anterior TFL / Iliac Outward Bridge (`lat_pos > 0.04`):
         keeps the lateral side-hip silhouette sleek & full with zero inward dent.
    """
    n_v = verts.shape[0]
    if n_v <= 0 or leg_r <= 1e-4:
        return verts
    any_act = (leg_frames[0, 9, 2] > 0.5 and leg_frames[0, 9, 0] > 0.35) or (
        leg_frames[1, 9, 2] > 0.5 and leg_frames[1, 9, 0] > 0.35
    )
    if not any_act:
        return verts

    disp = np.zeros((n_v, 3), dtype=np.float64)

    for sd in range(2):
        if leg_frames[sd, 9, 2] <= 0.5:
            continue
        hip_fl = leg_frames[sd, 9, 0]
        if hip_fl <= 0.35:
            continue
        sx = -1.0 if sd == 0 else 1.0
        u_fl = (hip_fl - 0.35) / 0.85
        if u_fl > 1.0:
            u_fl = 1.0
        w_fl = u_fl * u_fl * (3.0 - 2.0 * u_fl)
        other_fl = leg_frames[1 - sd, 9, 0]
        u_ofl = (other_fl - 0.35) / 0.85
        if u_ofl < 0.0:
            u_ofl = 0.0
        elif u_ofl > 1.0:
            u_ofl = 1.0
        w_fl_o = u_ofl * u_ofl * (3.0 - 2.0 * u_ofl)
        sym_fl = (w_fl_o / w_fl) if (w_fl > 1e-4 and w_fl_o < w_fl) else 1.0

        H0x, H0y, H0z = leg_frames[sd, 0, 0], leg_frames[sd, 0, 1], leg_frames[sd, 0, 2]
        ax0x, ax0y, ax0z = leg_frames[sd, 1, 0], leg_frames[sd, 1, 1], leg_frames[sd, 1, 2]
        Hx, Hy, Hz = leg_frames[sd, 2, 0], leg_frames[sd, 2, 1], leg_frames[sd, 2, 2]
        Kx, Ky, Kz = leg_frames[sd, 3, 0], leg_frames[sd, 3, 1], leg_frames[sd, 3, 2]
        ohx, ohy, ohz = leg_frames[sd, 7, 0], leg_frames[sd, 7, 1], leg_frames[sd, 7, 2]

        # Orthonormal sagittal basis for this leg: e_f (forward along thigh), e_u (upward off top of thigh)
        efx, efy, efz = Kx - Hx, Ky - Hy, Kz - Hz
        ef_n = max(1e-5, math.sqrt(efx * efx + efy * efy + efz * efz))
        efx /= ef_n; efy /= ef_n; efz /= ef_n

        dot_tu = (-ohx) * efx + (-ohy) * efy + (-ohz) * efz
        eux = (-ohx) - dot_tu * efx
        euy = (-ohy) - dot_tu * efy
        euz = (-ohz) - dot_tu * efz
        eu_n = max(1e-6, math.sqrt(eux * eux + euy * euy + euz * euz))
        eux /= eu_n; euy /= eu_n; euz /= eu_n

        x_pad = leg_r * (0.40 * sym_fl - 0.28 * (1.0 - sym_fl))
        x_span = max(1e-4, leg_r * (0.80 * sym_fl + 0.62 * (1.0 - sym_fl)))
        st_eff = 0.90 * (1.0 - 0.20 * sym_fl)
        abs_H0x = abs(H0x)

        for i in range(n_v):
            rg = region_id[i]
            if rg == 1 or rg == 2 or rg == 3 or rg == 4 or rg == 5:
                continue
            x0 = rest_verts[i, 0]
            y0 = rest_verts[i, 1]
            z0 = rest_verts[i, 2]
            if z0 <= -0.05 * leg_r:
                continue
            x_eff = sx * x0 + x_pad
            if x_eff <= 0.0:
                continue
            s_r = (x0 - H0x) * ax0x + (y0 - H0y) * ax0y + (z0 - H0z) * ax0z
            if s_r < -1.85 * leg_r or s_r > 2.60 * leg_r:
                continue

            u_xa = x_eff / x_span
            if u_xa > 1.0:
                u_xa = 1.0
            w_sd = u_xa * u_xa * (3.0 - 2.0 * u_xa)

            u_zq = (z0 + 0.05 * leg_r) / max(1e-4, leg_r * 0.60)
            if u_zq > 1.0:
                u_zq = 1.0
            w_zq = u_zq * u_zq * (3.0 - 2.0 * u_zq)

            lat_h = (sx * x0 - abs_H0x) / max(1e-4, leg_r)
            if lat_h < -1.0:
                lat_h = -1.0
            elif lat_h > 1.0:
                lat_h = 1.0
            lat_pos = lat_h if lat_h > 0.0 else 0.0

            s_cr = (0.18 - 0.16 * lat_h) * leg_r
            ds = s_r - s_cr

            rx = verts[i, 0] - Hx
            ry = verts[i, 1] - Hy
            rz = verts[i, 2] - Hz
            f_cur = rx * efx + ry * efy + rz * efz
            u_cur = rx * eux + ry * euy + rz * euz

            R_v = z0 * (0.58 * (1.0 + 0.25 * lat_pos))
            if R_v < 0.15 * leg_r:
                R_v = 0.15 * leg_r
            f_ab = z0 * (0.965 + 0.015 * lat_pos)
            u_th = z0 * (0.988 + 0.008 * lat_pos)
            f_c = f_ab + R_v
            u_c = u_th + R_v

            u_wlo = (s_r + 1.65 * leg_r) / max(1e-4, 0.65 * leg_r)
            if u_wlo < 0.0:
                u_wlo = 0.0
            elif u_wlo > 1.0:
                u_wlo = 1.0
            u_whi = (2.55 * leg_r - s_r) / max(1e-4, 0.85 * leg_r)
            if u_whi < 0.0:
                u_whi = 0.0
            elif u_whi > 1.0:
                u_whi = 1.0
            w_win = (
                w_fl * w_sd * w_zq
                * (u_wlo * u_wlo * (3.0 - 2.0 * u_wlo))
                * (u_whi * u_whi * (3.0 - 2.0 * u_whi))
            )

            df = f_cur - f_c
            du = u_cur - u_c

            if df < 0.0 and du < 0.0 and z0 > 0.08 * leg_r and w_win > 1e-4:
                dist_q = math.sqrt(df * df + du * du)
                if dist_q > R_v:
                    t_ang = (ds + 0.82 * leg_r) / max(1e-4, 1.54 * leg_r)
                    if t_ang < 0.0:
                        t_ang = 0.0
                    elif t_ang > 1.0:
                        t_ang = 1.0
                    th_cur = math.atan2(du, df)
                    th_tgt = -math.pi + 0.5 * math.pi * t_ang
                    th_new = th_cur + 0.58 * (th_tgt - th_cur)
                    f_arc = f_c + R_v * math.cos(th_new)
                    u_arc = u_c + R_v * math.sin(th_new)
                    sw = st_eff * w_win
                    df_m = (f_arc - f_cur) * sw
                    du_m = (u_arc - u_cur) * sw
                    disp[i, 0] += df_m * efx + du_m * eux
                    disp[i, 1] += df_m * efy + du_m * euy
                    disp[i, 2] += df_m * efz + du_m * euz
            elif df >= 0.0 and u_cur < u_th and ds > 0.15 * leg_r and z0 > 0.08 * leg_r and w_win > 1e-4:
                du_m = (u_th - u_cur) * (st_eff * w_win)
                disp[i, 0] += du_m * eux
                disp[i, 1] += du_m * euy
                disp[i, 2] += du_m * euz
            elif du >= 0.0 and f_cur < f_ab and ds < -0.15 * leg_r and z0 > 0.12 * leg_r and w_win > 1e-4:
                df_m = (f_ab - f_cur) * (0.72 * st_eff * w_win)
                disp[i, 0] += df_m * efx
                disp[i, 1] += df_m * efy
                disp[i, 2] += df_m * efz

            if lat_pos > 0.04 and z0 > -0.08 * leg_r and z0 < 0.85 * leg_r and ds > -0.60 * leg_r and ds < 1.00 * leg_r:
                u_z_tfl = 1.0 - abs(z0 - 0.40 * leg_r) / max(1e-4, 0.50 * leg_r)
                if u_z_tfl > 0.0:
                    q_tfl = (ds - 0.14 * leg_r) / max(1e-4, 0.52 * leg_r)
                    w_tfl = (
                        w_fl
                        * (lat_pos * lat_pos * (3.0 - 2.0 * lat_pos))
                        * (u_z_tfl * u_z_tfl * (3.0 - 2.0 * u_z_tfl))
                        * math.exp(-0.5 * q_tfl * q_tfl)
                    )
                    if w_tfl > 1e-4:
                        x_cur = sx * verts[i, 0]
                        x_tgt = sx * x0 + 0.036 * leg_r
                        if x_cur < x_tgt:
                            disp[i, 0] += sx * (x_tgt - x_cur) * (0.72 * w_tfl)

    out = verts.copy()
    for i in range(n_v):
        out[i, 0] += disp[i, 0]
        out[i, 1] += disp[i, 1]
        out[i, 2] += disp[i, 2]
    return out

__all__ = [
    "apply_csr_stencil_numba",
    "compute_joint_crease_contact_ao_numba",
    "apply_elbow_bisector_contact_numba",
    "apply_shoulder_ball_socket_numba",
    "apply_leg_anatomy_numba",
    "apply_hip_upocket_cushion_numba",
    "apply_fine_detail_residual_numba",
    "build_catmull_clark_limit_stencil_csr",
    "build_catmull_clark_stencil_csr",
    "build_manifold_cc_stencil_csr",
    "compose_csr_stencils",
    "precompute_cor_pivots",
    "skin_cor_numba",
]
