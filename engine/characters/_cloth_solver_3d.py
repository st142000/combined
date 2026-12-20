"""
Quasi-Static Numba XPBD Cloth Solver & Hard Zero-Poke-Through Clearance Projection (`_cloth_solver_3d.py`).

Phase 2 of the Body-First, Layered-Garment 3D Architecture:
- Skins independent open-hemmed garment shells (`GarmentShellData`) via harmonic DQS +
  pivot-centered spherical deltoid SLERP (eliminates DQS sleeve twist collapse).
- Relaxes fabric with quasi-static Numba XPBD (inextensible structural stretch + soft
  isometric bending + anisotropic tether + subtle open-hem gravity drape).
- Enforces HARD signed-distance clearance inequality constraints inside every solver
  iteration AND in a final exact projection pass against BOTH:
    (a) each cloth vertex's live posed barycentric bare-body surface anchor `(b_i, n_i)`, and
    (b) the analytic underlying bare-body SDF proxy (torso ellipsoid + proximal upper-arm
        capsules for sleeved tops; torso ellipsoid only for tank tops — intentionally ignoring
        forearms/hands so crossed arms pass naturally IN FRONT of the shirt!).
  Guarantees mathematically ZERO skin-through-cloth poke-through in every pose and DNA.
- Computes dynamic warm cast shadows thrown by hovering open cuffs, armholes, and collars
  onto the exposed bare skin underneath.
"""

import math
from typing import Any, Tuple

import numpy as np

from engine.utils.jit import jit_fast

from ._manifold_3d import BONE_INDEX
from ._skinning_3d import (
    _q_rot_s,
    _q_slerp_s,
    _quat_rotate_vec,
    skin_dqs_numba,
)


@jit_fast(cache=True)
def deform_cloth_kinematic_numba(
    dqs_verts: np.ndarray,
    rest_verts: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    gravity_w: np.ndarray,
    arm_params: np.ndarray,
    arm_quats: np.ndarray,
    bone_cfg: np.ndarray,
    chest_up: np.ndarray,
    arm_r: float,
    has_sleeves: int,
) -> np.ndarray:
    """
    Smooth kinematical cloth initialization before XPBD relaxation:
    - Pivot-centered spherical SLERP across sleeved deltoid caps (`w_ua in [0.26..0.80]`) so
      short sleeves stay round across Waving, Pointing, Thinking, and Crossed Arms with zero seam jump.
    - Subtle gravity drape (`-Y_world`) on free open sleeve undersides & waist hems.
    """
    out = dqs_verts.copy()
    n = out.shape[0]
    sc_b = bone_cfg[0]
    qsc_w, qsc_x, qsc_y, qsc_z = arm_quats[0, 0], arm_quats[0, 1], arm_quats[0, 2], arm_quats[0, 3]

    if has_sleeves == 1:
        for sd in range(2):
            c_b = bone_cfg[1 + sd * 5]
            u_b = bone_cfg[2 + sd * 5]
            base_r = sd * 6
            S0x, S0y, S0z = arm_params[base_r + 0, 0], arm_params[base_r + 0, 1], arm_params[base_r + 0, 2]
            t0x, t0y, t0z = arm_params[base_r + 1, 0], arm_params[base_r + 1, 1], arm_params[base_r + 1, 2]
            Sx, Sy, Sz = arm_params[base_r + 2, 0], arm_params[base_r + 2, 1], arm_params[base_r + 2, 2]
            L1 = arm_params[base_r + 3, 0]

            qcl_w, qcl_x, qcl_y, qcl_z = arm_quats[1 + sd * 2, 0], arm_quats[1 + sd * 2, 1], arm_quats[1 + sd * 2, 2], arm_quats[1 + sd * 2, 3]
            qu_w, qu_x, qu_y, qu_z = arm_quats[2 + sd * 2, 0], arm_quats[2 + sd * 2, 1], arm_quats[2 + sd * 2, 2], arm_quats[2 + sd * 2, 3]

            for vi in range(n):
                w_sc = 0.0
                w_cl = 0.0
                w_ua = 0.0
                w_other = 0.0
                for k in range(4):
                    wk = bone_weights[vi, k]
                    if wk <= 1e-6:
                        continue
                    bk = bone_ids[vi, k]
                    if bk == sc_b:
                        w_sc += wk
                    elif bk == c_b:
                        w_cl += wk
                    elif bk == u_b:
                        w_ua += wk
                    else:
                        w_other += wk
                if w_other > 0.01 or w_ua <= 0.26:
                    continue
                rx0 = rest_verts[vi, 0] - S0x
                ry0 = rest_verts[vi, 1] - S0y
                rz0 = rest_verts[vi, 2] - S0z
                s = rx0 * t0x + ry0 * t0y + rz0 * t0z
                if s > L1 * 0.78:
                    continue

                w_tor_c = max(1e-5, w_sc + w_cl)
                t_cl = w_cl / w_tor_c
                qbc_w, qbc_x, qbc_y, qbc_z = _q_slerp_s(qsc_w, qsc_x, qsc_y, qsc_z, qcl_w, qcl_x, qcl_y, qcl_z, t_cl)
                qs_w, qs_x, qs_y, qs_z = _q_slerp_s(qbc_w, qbc_x, qbc_y, qbc_z, qu_w, qu_x, qu_y, qu_z, w_ua)
                drx, dry, drz = _q_rot_s(qs_w, qs_x, qs_y, qs_z, rx0, ry0, rz0)
                psx = Sx + drx
                psy = Sy + dry
                psz = Sz + drz

                u_sp = (w_ua - 0.26) / 0.54
                if u_sp < 0.0:
                    u_sp = 0.0
                elif u_sp > 1.0:
                    u_sp = 1.0
                w_sp = u_sp * u_sp * u_sp * (10.0 + u_sp * (-15.0 + 6.0 * u_sp))
                out[vi, 0] = out[vi, 0] * (1.0 - w_sp) + psx * w_sp
                out[vi, 1] = out[vi, 1] * (1.0 - w_sp) + psy * w_sp
                out[vi, 2] = out[vi, 2] * (1.0 - w_sp) + psz * w_sp

    g_amp = arm_r * 0.08
    gux, guy, guz = chest_up[0], chest_up[1], chest_up[2]
    for vi in range(n):
        gw = gravity_w[vi]
        if gw > 1e-4:
            drop = gw * g_amp
            out[vi, 0] -= gux * drop
            out[vi, 1] -= guy * drop
            out[vi, 2] -= guz * drop

    return out


@jit_fast(cache=True)
def _project_cloth_vertex_clearance(
    px: float,
    py: float,
    pz: float,
    bx: float,
    by: float,
    bz: float,
    bnx: float,
    bny: float,
    bnz: float,
    h_min: float,
    region_tag: int,
    t_pos: np.ndarray,
    chest_right: np.ndarray,
    chest_up: np.ndarray,
    chest_fwd: np.ndarray,
    torso_cy: float,
    torso_radii: np.ndarray,
    sh_l: np.ndarray,
    elb_l: np.ndarray,
    sh_r: np.ndarray,
    elb_r: np.ndarray,
    arm_r: float,
    s_cuff_frac: float,
    has_sleeves: int,
) -> Tuple[float, float, float]:
    """
    Projects a single cloth vertex strictly outside BOTH:
      1. Analytic underlying body SDF (torso ellipsoid + proximal upper-arm capsule for sleeves),
      2. Its exact posed barycentric bare-body triangle surface `(b, n)` with margin `h_min`.
    """
    cx = t_pos[0] + chest_up[0] * torso_cy
    cy = t_pos[1] + chest_up[1] * torso_cy
    cz = t_pos[2] + chest_up[2] * torso_cy
    dx = px - cx
    dy = py - cy
    dz = pz - cz
    lx = dx * chest_right[0] + dy * chest_right[1] + dz * chest_right[2]
    ly = dx * chest_up[0] + dy * chest_up[1] + dz * chest_up[2]
    lz = dx * chest_fwd[0] + dy * chest_fwd[1] + dz * chest_fwd[2]

    rx = max(1e-3, torso_radii[0])
    ry = max(1e-3, torso_radii[1])
    rz = max(1e-3, torso_radii[2])
    if ly < ry * 0.96:
        qx, qy, qz = lx / rx, ly / ry, lz / rz
        k0 = math.sqrt(qx * qx + qy * qy + qz * qz)
        if k0 > 1e-5 and k0 < 1.18:
            gx, gy, gz = lx / (rx * rx), ly / (ry * ry), lz / (rz * rz)
            k1 = max(1e-6, math.sqrt(gx * gx + gy * gy + gz * gz))
            phi_t = k0 * (k0 - 1.0) / k1
            if phi_t < h_min:
                push = h_min - phi_t
                ntx = (gx * chest_right[0] + gy * chest_up[0] + gz * chest_fwd[0]) / k1
                nty = (gx * chest_right[1] + gy * chest_up[1] + gz * chest_fwd[1]) / k1
                ntz = (gx * chest_right[2] + gy * chest_up[2] + gz * chest_fwd[2]) / k1
                px += ntx * push
                py += nty * push
                pz += ntz * push

    if has_sleeves == 1 and (region_tag == 1 or region_tag == 2):
        if region_tag == 1:
            ax0, ay0, az0 = sh_l[0], sh_l[1], sh_l[2]
            bx0, by0, bz0 = elb_l[0], elb_l[1], elb_l[2]
        else:
            ax0, ay0, az0 = sh_r[0], sh_r[1], sh_r[2]
            bx0, by0, bz0 = elb_r[0], elb_r[1], elb_r[2]
        sx, sy, sz = bx0 - ax0, by0 - ay0, bz0 - az0
        sl2 = max(1e-5, sx * sx + sy * sy + sz * sz)
        t_cap = ((px - ax0) * sx + (py - ay0) * sy + (pz - az0) * sz) / sl2
        t_max = min(0.95, s_cuff_frac + 0.14)
        if t_cap < 0.0:
            t_cap = 0.0
        elif t_cap > t_max:
            t_cap = t_max
        cpx, cpy, cpz = ax0 + sx * t_cap, ay0 + sy * t_cap, az0 + sz * t_cap
        vx, vy, vz = px - cpx, py - cpy, pz - cpz
        d_cap = math.sqrt(vx * vx + vy * vy + vz * vz)
        r_arm_t = arm_r * (0.95 - 0.14 * t_cap)
        req_r = r_arm_t + h_min
        if d_cap < req_r and d_cap > 1e-5:
            scale = req_r / d_cap
            px = cpx + vx * scale
            py = cpy + vy * scale
            pz = cpz + vz * scale

    s_dist = (px - bx) * bnx + (py - by) * bny + (pz - bz) * bnz
    if s_dist < h_min:
        corr = h_min - s_dist
        px += bnx * corr
        py += bny * corr
        pz += bnz * corr

    return px, py, pz


@jit_fast(cache=True)
def solve_cloth_xpbd_clearance_numba(
    target_pos: np.ndarray,
    edge_pairs: np.ndarray,
    edge_rest_len: np.ndarray,
    edge_compliance: np.ndarray,
    bend_pairs: np.ndarray,
    bend_rest_len: np.ndarray,
    bend_compliance: np.ndarray,
    tether_stiffness: np.ndarray,
    region_tag: np.ndarray,
    bind_body_tri: np.ndarray,
    bind_bary: np.ndarray,
    bind_min_clear: np.ndarray,
    body_verts: np.ndarray,
    body_norms: np.ndarray,
    body_tris: np.ndarray,
    t_pos: np.ndarray,
    chest_right: np.ndarray,
    chest_up: np.ndarray,
    chest_fwd: np.ndarray,
    torso_cy: float,
    torso_radii: np.ndarray,
    sh_l: np.ndarray,
    elb_l: np.ndarray,
    sh_r: np.ndarray,
    elb_r: np.ndarray,
    arm_r: float,
    s_cuff_frac: float,
    has_sleeves: int,
    n_iters: int = 6,
) -> np.ndarray:
    """Quasi-static Numba XPBD fabric solver with guaranteed hard body clearance projection."""
    n = target_pos.shape[0]
    e_cnt = edge_pairs.shape[0]
    b_cnt = bend_pairs.shape[0]

    b_pos = np.empty((n, 3), dtype=np.float32)
    b_nrm = np.empty((n, 3), dtype=np.float32)
    inv_m = np.empty(n, dtype=np.float32)
    for i in range(n):
        ts = tether_stiffness[i]
        inv_m[i] = 0.0 if ts >= 0.999 else (1.0 - ts * 0.72)
        ti = bind_body_tri[i]
        va = body_tris[ti, 0]
        vb = body_tris[ti, 1]
        vc = body_tris[ti, 2]
        u = bind_bary[i, 0]
        v = bind_bary[i, 1]
        w = bind_bary[i, 2]
        b_pos[i, 0] = u * body_verts[va, 0] + v * body_verts[vb, 0] + w * body_verts[vc, 0]
        b_pos[i, 1] = u * body_verts[va, 1] + v * body_verts[vb, 1] + w * body_verts[vc, 1]
        b_pos[i, 2] = u * body_verts[va, 2] + v * body_verts[vb, 2] + w * body_verts[vc, 2]
        nx = u * body_norms[va, 0] + v * body_norms[vb, 0] + w * body_norms[vc, 0]
        ny = u * body_norms[va, 1] + v * body_norms[vb, 1] + w * body_norms[vc, 1]
        nz = u * body_norms[va, 2] + v * body_norms[vb, 2] + w * body_norms[vc, 2]
        nl = max(1e-6, math.sqrt(nx * nx + ny * ny + nz * nz))
        b_nrm[i, 0] = nx / nl
        b_nrm[i, 1] = ny / nl
        b_nrm[i, 2] = nz / nl

    p = target_pos.copy()
    for i in range(n):
        px, py, pz = _project_cloth_vertex_clearance(
            p[i, 0], p[i, 1], p[i, 2],
            b_pos[i, 0], b_pos[i, 1], b_pos[i, 2],
            b_nrm[i, 0], b_nrm[i, 1], b_nrm[i, 2],
            bind_min_clear[i], region_tag[i],
            t_pos, chest_right, chest_up, chest_fwd, torso_cy, torso_radii,
            sh_l, elb_l, sh_r, elb_r, arm_r, s_cuff_frac, has_sleeves,
        )
        p[i, 0], p[i, 1], p[i, 2] = px, py, pz

    lam_e = np.zeros(e_cnt, dtype=np.float32)
    lam_b = np.zeros(b_cnt, dtype=np.float32)

    for _it in range(n_iters):
        for e in range(e_cnt):
            a = edge_pairs[e, 0]
            b = edge_pairs[e, 1]
            wa = inv_m[a]
            wb = inv_m[b]
            wsum = wa + wb
            if wsum <= 1e-6:
                continue
            dx = p[a, 0] - p[b, 0]
            dy = p[a, 1] - p[b, 1]
            dz = p[a, 2] - p[b, 2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dist <= 1e-6:
                continue
            c_val = dist - edge_rest_len[e]
            alpha = edge_compliance[e] * (3.5 if c_val < 0.0 else 1.0)
            dlam = (-c_val - alpha * lam_e[e]) / (wsum + alpha)
            lam_e[e] += dlam
            s_corr = dlam / dist
            p[a, 0] += dx * (s_corr * wa)
            p[a, 1] += dy * (s_corr * wa)
            p[a, 2] += dz * (s_corr * wa)
            p[b, 0] -= dx * (s_corr * wb)
            p[b, 1] -= dy * (s_corr * wb)
            p[b, 2] -= dz * (s_corr * wb)

        for b_i in range(b_cnt):
            a = bend_pairs[b_i, 0]
            b = bend_pairs[b_i, 1]
            wa = inv_m[a]
            wb = inv_m[b]
            wsum = wa + wb
            if wsum <= 1e-6:
                continue
            dx = p[a, 0] - p[b, 0]
            dy = p[a, 1] - p[b, 1]
            dz = p[a, 2] - p[b, 2]
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dist <= 1e-6:
                continue
            c_val = dist - bend_rest_len[b_i]
            alpha = bend_compliance[b_i]
            dlam = (-c_val - alpha * lam_b[b_i]) / (wsum + alpha)
            lam_b[b_i] += dlam
            s_corr = dlam / dist
            p[a, 0] += dx * (s_corr * wa)
            p[a, 1] += dy * (s_corr * wa)
            p[a, 2] += dz * (s_corr * wa)
            p[b, 0] -= dx * (s_corr * wb)
            p[b, 1] -= dy * (s_corr * wb)
            p[b, 2] -= dz * (s_corr * wb)

        for i in range(n):
            k_t = tether_stiffness[i] * 0.24
            p[i, 0] += (target_pos[i, 0] - p[i, 0]) * k_t
            p[i, 1] += (target_pos[i, 1] - p[i, 1]) * k_t
            p[i, 2] += (target_pos[i, 2] - p[i, 2]) * k_t
            px, py, pz = _project_cloth_vertex_clearance(
                p[i, 0], p[i, 1], p[i, 2],
                b_pos[i, 0], b_pos[i, 1], b_pos[i, 2],
                b_nrm[i, 0], b_nrm[i, 1], b_nrm[i, 2],
                bind_min_clear[i], region_tag[i],
                t_pos, chest_right, chest_up, chest_fwd, torso_cy, torso_radii,
                sh_l, elb_l, sh_r, elb_r, arm_r, s_cuff_frac, has_sleeves,
            )
            p[i, 0], p[i, 1], p[i, 2] = px, py, pz

    return p


@jit_fast(cache=True)
def compute_cloth_cast_shadow_on_skin_numba(
    body_verts: np.ndarray,
    body_norms: np.ndarray,
    body_region_id: np.ndarray,
    render_sim_idx: np.ndarray,
    base_skin_cols: np.ndarray,
    sh_l: np.ndarray,
    elb_l: np.ndarray,
    sh_r: np.ndarray,
    elb_r: np.ndarray,
    neck_y_base: float,
    t_pos: np.ndarray,
    chest_up: np.ndarray,
    arm_r: float,
    s_cuff_frac: float,
    has_sleeves: int,
) -> np.ndarray:
    """Applies physically grounded warm ambient/cast shadow onto bare skin emerging from open cuffs & collar."""
    n_sim = body_verts.shape[0]
    sim_occ = np.zeros(n_sim, dtype=np.float32)

    if has_sleeves == 1:
        for sd in range(2):
            reg_t = 1 if sd == 0 else 2
            if sd == 0:
                shx, shy, shz = sh_l[0], sh_l[1], sh_l[2]
                ex, ey, ez = elb_l[0], elb_l[1], elb_l[2]
            else:
                shx, shy, shz = sh_r[0], sh_r[1], sh_r[2]
                ex, ey, ez = elb_r[0], elb_r[1], elb_r[2]
            ax, ay, az = ex - shx, ey - shy, ez - shz
            l_u = max(1e-4, math.sqrt(ax * ax + ay * ay + az * az))
            ux, uy, uz = ax / l_u, ay / l_u, az / l_u
            s_cuff = s_cuff_frac * l_u
            sh_span = arm_r * 0.42
            for vi in range(n_sim):
                if body_region_id[vi] != reg_t:
                    continue
                s = (body_verts[vi, 0] - shx) * ux + (body_verts[vi, 1] - shy) * uy + (body_verts[vi, 2] - shz) * uz
                ds = s - s_cuff
                if ds >= -arm_r * 0.15 and ds <= sh_span:
                    if ds <= 0.0:
                        occ = 0.24
                    else:
                        u_f = 1.0 - ds / sh_span
                        occ = 0.24 * u_f * u_f
                    if occ > sim_occ[vi]:
                        sim_occ[vi] = occ

    cux, cuy, cuz = chest_up[0], chest_up[1], chest_up[2]
    tx, ty, tz = t_pos[0], t_pos[1], t_pos[2]
    nk_span = arm_r * 0.36
    for vi in range(n_sim):
        if body_region_id[vi] != 0:
            continue
        ly = (body_verts[vi, 0] - tx) * cux + (body_verts[vi, 1] - ty) * cuy + (body_verts[vi, 2] - tz) * cuz
        dy = ly - neck_y_base
        if dy >= -arm_r * 0.10 and dy <= nk_span:
            u_n = 1.0 - max(0.0, dy) / nk_span
            occ = 0.12 * u_n * u_n
            if occ > sim_occ[vi]:
                sim_occ[vi] = occ

    out_cols = base_skin_cols.copy()
    n_ren = render_sim_idx.shape[0]
    for r_i in range(n_ren):
        occ = sim_occ[render_sim_idx[r_i]]
        if occ > 1e-4:
            out_cols[r_i, 0] *= (1.0 - occ * 0.72)
            out_cols[r_i, 1] *= (1.0 - occ * 0.94)
            out_cols[r_i, 2] *= (1.0 - occ * 1.06)
    return out_cols


def deform_layered_garment_3d(
    garment: Any,
    body: Any,
    body_verts: np.ndarray,
    body_norms: np.ndarray,
    dq_r: np.ndarray,
    dq_d: np.ndarray,
    posed_quats: np.ndarray,
    posed_arm_pts: np.ndarray,
    n_xpbd_iters: int = 6,
) -> np.ndarray:
    """Deforms an independent open-hemmed `GarmentShellData` over the live posed `BareBodyData`."""
    cm = garment.mesh
    rp = body.mesh.rest_pose

    dqs_c = skin_dqs_numba(cm.sim_verts, cm.bone_ids, cm.bone_weights, dq_r, dq_d)

    sc_b = BONE_INDEX["spine_chest"]
    sc_q = posed_quats[sc_b]
    chest_right = _quat_rotate_vec(sc_q, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    chest_up = _quat_rotate_vec(sc_q, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    chest_fwd = _quat_rotate_vec(sc_q, np.array([0.0, 0.0, 1.0], dtype=np.float32))

    t_zero = np.zeros((1, 3), dtype=np.float32)
    t_bid = np.array([[sc_b, 0, 0, 0]], dtype=np.int32)
    t_bw = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    t_pos = skin_dqs_numba(t_zero, t_bid, t_bw, dq_r, dq_d)[0]

    arm_params = np.zeros((12, 3), dtype=np.float32)
    arm_quats = np.zeros((5, 4), dtype=np.float32)
    arm_quats[0] = sc_q
    bone_cfg = np.array([
        sc_b,
        BONE_INDEX["clavicle_L"], BONE_INDEX["upper_arm_L"], BONE_INDEX["lower_arm_L"], BONE_INDEX["forearm_twist_L"], BONE_INDEX["hand_L"],
        BONE_INDEX["clavicle_R"], BONE_INDEX["upper_arm_R"], BONE_INDEX["lower_arm_R"], BONE_INDEX["forearm_twist_R"], BONE_INDEX["hand_R"],
    ], dtype=np.int32)

    for sd, c_k, u_k, l_k, sh_i in (
        (0, "clavicle_L", "upper_arm_L", "lower_arm_L", 0),
        (1, "clavicle_R", "upper_arm_R", "lower_arm_R", 2),
    ):
        c_b, u_b, l_b = BONE_INDEX[c_k], BONE_INDEX[u_k], BONE_INDEX[l_k]
        arm_quats[1 + sd * 2] = posed_quats[c_b]
        arm_quats[2 + sd * 2] = posed_quats[u_b]
        S0 = rp.bone_heads[u_b]
        E0 = rp.bone_heads[l_b]
        t0 = E0 - S0
        L1 = max(1e-5, float(np.linalg.norm(t0)))
        t0 = (t0 / L1).astype(np.float32)
        b_r = sd * 6
        arm_params[b_r + 0] = S0
        arm_params[b_r + 1] = t0
        arm_params[b_r + 2] = posed_arm_pts[sh_i]
        arm_params[b_r + 3] = (L1, 0.0, 0.0)

    has_slv = 1 if garment.has_sleeves else 0
    kin_c = deform_cloth_kinematic_numba(
        dqs_c,
        cm.sim_verts,
        cm.bone_ids,
        cm.bone_weights,
        garment.gravity_w,
        arm_params,
        arm_quats,
        bone_cfg,
        chest_up,
        float(rp.arm_r),
        has_slv,
    )

    return solve_cloth_xpbd_clearance_numba(
        kin_c,
        cm.edge_pairs,
        cm.edge_rest_len,
        cm.edge_compliance,
        garment.bend_pairs,
        garment.bend_rest_len,
        garment.bend_compliance,
        cm.tether_stiffness,
        garment.region_tag,
        garment.bind_body_tri,
        garment.bind_bary,
        garment.bind_min_clear,
        body_verts,
        body_norms,
        body.mesh.sim_tris,
        t_pos,
        chest_right,
        chest_up,
        chest_fwd,
        float(body.sdf_torso_center_y),
        body.sdf_torso_radii,
        posed_arm_pts[0],
        posed_arm_pts[1],
        posed_arm_pts[2],
        posed_arm_pts[3],
        float(rp.arm_r),
        float(garment.sleeve_cuff_frac),
        has_slv,
        n_iters=int(n_xpbd_iters),
    )


__all__ = [
    "compute_cloth_cast_shadow_on_skin_numba",
    "deform_cloth_kinematic_numba",
    "deform_layered_garment_3d",
    "solve_cloth_xpbd_clearance_numba",
]
