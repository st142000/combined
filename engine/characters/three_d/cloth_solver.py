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

from .manifold import BONE_INDEX
from .body import _eval_single_side_arm_arc_scalar
from .cor_skinning import (
    apply_elbow_bisector_contact_numba,
    precompute_cor_pivots,
    skin_cor_numba,
)
from .skinning import (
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
    region_tag: np.ndarray,
    gravity_w: np.ndarray,
    arm_params: np.ndarray,
    arm_quats: np.ndarray,
    bone_cfg: np.ndarray,
    chest_up: np.ndarray,
    arm_r: float,
    has_sleeves: int,
    is_long_sleeve: int,
) -> np.ndarray:
    """
    Studio-grade kinematical cloth initialization calling `_eval_single_side_arm_arc_scalar`
    in 1:1 mathematical concentric harmony with `deform_bare_body_numba` across ALL sleeved garments!
    """
    out = dqs_verts.copy()
    n = out.shape[0]
    sc_b = bone_cfg[0]
    qsc_w, qsc_x, qsc_y, qsc_z = arm_quats[0, 0], arm_quats[0, 1], arm_quats[0, 2], arm_quats[0, 3]
    has_sl_q = (arm_quats.shape[0] >= 6) and (bone_cfg.shape[0] >= 12)
    sl_b = bone_cfg[11] if has_sl_q else -1
    qsl_w = arm_quats[5, 0] if has_sl_q else qsc_w
    qsl_x = arm_quats[5, 1] if has_sl_q else qsc_x
    qsl_y = arm_quats[5, 2] if has_sl_q else qsc_y
    qsl_z = arm_quats[5, 3] if has_sl_q else qsc_z

    if has_sleeves == 1:
        for sd in range(2):
            sd_tag = 1 if sd == 0 else 2
            c_b = bone_cfg[1 + sd * 5]
            u_b = bone_cfg[2 + sd * 5]
            l_b = bone_cfg[3 + sd * 5]
            tw_b = bone_cfg[4 + sd * 5]

            base_r = sd * 28
            S0x, S0y, S0z = arm_params[base_r + 0, 0], arm_params[base_r + 0, 1], arm_params[base_r + 0, 2]
            t0x, t0y, t0z = arm_params[base_r + 1, 0], arm_params[base_r + 1, 1], arm_params[base_r + 1, 2]
            d_sh = arm_params[base_r + 25, 0]
            qcl_w, qcl_x, qcl_y, qcl_z = arm_quats[1 + sd * 2, 0], arm_quats[1 + sd * 2, 1], arm_quats[1 + sd * 2, 2], arm_quats[1 + sd * 2, 3]

            for vi in range(n):
                rt_v = region_tag[vi]
                if rt_v != sd_tag:
                    if rt_v != 0:
                        continue
                    if (sd == 0 and rest_verts[vi, 0] >= 0.0) or (sd == 1 and rest_verts[vi, 0] <= 0.0):
                        continue
                w_sc = 0.0
                w_sl = 0.0
                w_cl = 0.0
                w_ua = 0.0
                w_la = 0.0
                w_tw = 0.0
                w_other = 0.0
                for k in range(4):
                    wk = bone_weights[vi, k]
                    if wk <= 1e-6:
                        continue
                    bk = bone_ids[vi, k]
                    if bk == sc_b:
                        w_sc += wk
                    elif bk == sl_b:
                        w_sl += wk
                    elif bk == c_b:
                        w_cl += wk
                    elif bk == u_b:
                        w_ua += wk
                    elif bk == l_b:
                        w_la += wk
                    elif bk == tw_b:
                        w_tw += wk
                    else:
                        w_other += wk

                rx0 = rest_verts[vi, 0] - S0x
                ry0 = rest_verts[vi, 1] - S0y
                rz0 = rest_verts[vi, 2] - S0z
                s = rx0 * t0x + ry0 * t0y + rz0 * t0z
                if s <= -d_sh:
                    continue

                w_arm_tot = w_ua + w_la + w_tw
                if w_arm_tot <= 0.015:
                    continue

                w_clean = 1.0
                if w_other > 0.0:
                    uo = w_other / 0.30
                    if uo >= 1.0:
                        continue
                    w_clean = 1.0 - uo * uo * (3.0 - 2.0 * uo)

                u_top = (w_arm_tot - 0.015) / 0.365
                if u_top > 1.0:
                    u_top = 1.0
                w_eff = u_top * u_top * u_top * (10.0 + u_top * (-15.0 + 6.0 * u_top)) * w_clean

                w_sp = max(1e-5, w_sc + w_sl)
                t_sl = w_sl / w_sp
                qsp_w, qsp_x, qsp_y, qsp_z = _q_slerp_s(qsc_w, qsc_x, qsc_y, qsc_z, qsl_w, qsl_x, qsl_y, qsl_z, t_sl)
                w_tor_c = max(1e-5, w_sc + w_sl + w_cl)
                t_cl = w_cl / w_tor_c
                qbc_w, qbc_x, qbc_y, qbc_z = _q_slerp_s(qsp_w, qsp_x, qsp_y, qsp_z, qcl_w, qcl_x, qcl_y, qcl_z, t_cl)
                pax, pay, paz = _eval_single_side_arm_arc_scalar(
                    rx0, ry0, rz0, arm_params, base_r,
                    qbc_w, qbc_x, qbc_y, qbc_z, arm_r, 1, is_long_sleeve,
                )
                out[vi, 0] = out[vi, 0] * (1.0 - w_eff) + pax * w_eff
                out[vi, 1] = out[vi, 1] * (1.0 - w_eff) + pay * w_eff
                out[vi, 2] = out[vi, 2] * (1.0 - w_eff) + paz * w_eff

    g_amp = arm_r * 0.055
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
def _closest_pt_on_tri_scalar(
    px: float, py: float, pz: float,
    ax: float, ay: float, az: float,
    bx: float, by: float, bz: float,
    cx: float, cy: float, cz: float,
) -> Tuple[float, float, float, float, float, float]:
    """Exact Voronoi closest point `(qx, qy, qz)` & barycentric weights `(u, v, w)` on triangle ABC."""
    abx, aby, abz = bx - ax, by - ay, bz - az
    acx, acy, acz = cx - ax, cy - ay, cz - az
    apx, apy, apz = px - ax, py - ay, pz - az
    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    if d1 <= 0.0 and d2 <= 0.0:
        return ax, ay, az, 1.0, 0.0, 0.0

    bpx, bpy, bpz = px - bx, py - by, pz - bz
    d3 = abx * bpx + aby * bpy + abz * bpz
    d4 = acx * bpx + acy * bpy + acz * bpz
    if d3 >= 0.0 and d4 <= d3:
        return bx, by, bz, 0.0, 1.0, 0.0

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / max(1e-12, d1 - d3)
        return ax + v * abx, ay + v * aby, az + v * abz, 1.0 - v, v, 0.0

    cpx, cpy, cpz = px - cx, py - cy, pz - cz
    d5 = abx * cpx + aby * cpy + abz * cpz
    d6 = acx * cpx + acy * cpy + acz * cpz
    if d6 >= 0.0 and d5 <= d6:
        return cx, cy, cz, 0.0, 0.0, 1.0

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / max(1e-12, d2 - d6)
        return ax + w * acx, ay + w * acy, az + w * acz, 1.0 - w, 0.0, w

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / max(1e-12, (d4 - d3) + (d5 - d6))
        return bx + w * (cx - bx), by + w * (cy - by), bz + w * (cz - bz), 0.0, 1.0 - w, w

    denom = 1.0 / max(1e-12, va + vb + vc)
    v = vb * denom
    w = vc * denom
    u = 1.0 - v - w
    return ax + v * abx + w * acx, ay + v * aby + w * acy, az + v * abz + w * acz, u, v, w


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
    is_lining_v: int,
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
    s_cuff_frac: float,
    has_sleeves: int,
    is_long_sleeve: int,
    forearm_cuff_frac: float = 1.0,
    s_rest_arm: float = -1e6,
    uarm_len_r: float = 0.0,
    d_comp_el: float = 0.0,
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
    # 1. Analytic torso ellipsoid clearance strictly on torso shell (`region_tag == 0`) so it never fights sleeve vertices!
    if region_tag == 0 and ly < ry * 0.96:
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

    # 2. Smooth C2 distal upper-arm capsule strictly on OUTER sleeve (calibrated 1:1 to bare-body arm radius!):
    if has_sleeves == 1 and is_lining_v == 0 and (region_tag == 1 or region_tag == 2):
        if region_tag == 1:
            ax0, ay0, az0 = sh_l[0], sh_l[1], sh_l[2]
            bx0, by0, bz0 = elb_l[0], elb_l[1], elb_l[2]
        else:
            ax0, ay0, az0 = sh_r[0], sh_r[1], sh_r[2]
            bx0, by0, bz0 = elb_r[0], elb_r[1], elb_r[2]
        sx, sy, sz = bx0 - ax0, by0 - ay0, bz0 - az0
        sl2 = max(1e-5, sx * sx + sy * sy + sz * sz)
        t_raw = ((px - ax0) * sx + (py - ay0) * sy + (pz - az0) * sz) / sl2
        t_max = 0.72 if is_long_sleeve == 1 else min(0.95, s_cuff_frac + 0.14)
        ua_lim = (uarm_len_r - d_comp_el) if (is_long_sleeve == 1 and d_comp_el > 1e-3) else (uarm_len_r * 0.80)
        allow_ua = (uarm_len_r <= 1e-3) or (s_rest_arm <= ua_lim)
        if allow_ua and t_raw > 0.24 and t_raw <= t_max:
            u_cap = (t_raw - 0.24) / 0.14
            if u_cap > 1.0:
                u_cap = 1.0
            w_cap = u_cap * u_cap * (3.0 - 2.0 * u_cap)
            t_cl = 1.0 if t_raw > 1.0 else t_raw
            cpx, cpy, cpz = ax0 + sx * t_cl, ay0 + sy * t_cl, az0 + sz * t_cl
            vx, vy, vz = px - cpx, py - cpy, pz - cpz
            d_cap = math.sqrt(vx * vx + vy * vy + vz * vz)
            r_arm_t = arm_r * (0.94 - 0.14 * t_cl)
            req_r = r_arm_t + h_min
            if d_cap < req_r and d_cap > 1e-5:
                push_c = (req_r - d_cap) * w_cap
                px += (vx / d_cap) * push_c
                py += (vy / d_cap) * push_c
                pz += (vz / d_cap) * push_c

        # 2b. Forearm capsule clearance for full sleeves (`elb -> wri`, guarantees 0 forearm/elbow poke-through at 135 deg flex!)
        if is_long_sleeve == 1:
            if region_tag == 1:
                fx0, fy0, fz0 = elb_l[0], elb_l[1], elb_l[2]
                wx0, wy0, wz0 = wri_l[0], wri_l[1], wri_l[2]
            else:
                fx0, fy0, fz0 = elb_r[0], elb_r[1], elb_r[2]
                wx0, wy0, wz0 = wri_r[0], wri_r[1], wri_r[2]
            fsx, fsy, fsz = wx0 - fx0, wy0 - fy0, wz0 - fz0
            fl2 = max(1e-5, fsx * fsx + fsy * fsy + fsz * fsz)
            tf = ((px - fx0) * fsx + (py - fy0) * fsy + (pz - fz0) * fsz) / fl2
            # Stop circular forearm capsule cleanly before the oval wrist (`<= 0.84`) or open 3/4/rolled cuff!
            tf_max = 0.84
            if forearm_cuff_frac > 0.0 and forearm_cuff_frac + 0.06 < tf_max:
                tf_max = forearm_cuff_frac + 0.06
            fa_lim = (uarm_len_r + d_comp_el) if (is_long_sleeve == 1 and d_comp_el > 1e-3) else (uarm_len_r + arm_r * 0.65)
            allow_fa = (uarm_len_r <= 1e-3) or (s_rest_arm >= fa_lim)
            if allow_fa and tf >= 0.28 and tf <= tf_max:
                tf_cl = 0.0 if tf < 0.0 else (1.0 if tf > 1.0 else tf)
                cpx, cpy, cpz = fx0 + fsx * tf_cl, fy0 + fsy * tf_cl, fz0 + fsz * tf_cl
                vx, vy, vz = px - cpx, py - cpy, pz - cpz
                d_cap = math.sqrt(vx * vx + vy * vy + vz * vz)
                r_fa_t = arm_r * (0.80 - 0.21 * tf_cl)
                req_r = r_fa_t + h_min
                if d_cap < req_r and d_cap > 1e-5:
                    push_f = req_r - d_cap
                    px += (vx / d_cap) * push_f
                    py += (vy / d_cap) * push_f
                    pz += (vz / d_cap) * push_f

    # 3. Exact posed barycentric bare-body surface plane clearance (hard mathematical zero-poke-through guarantee!)
    s_dist = (px - bx) * bnx + (py - by) * bny + (pz - bz) * bnz
    if s_dist < h_min:
        corr = h_min - s_dist
        px += bnx * corr
        py += bny * corr
        pz += bnz * corr

    return px, py, pz




@jit_fast(cache=True)
def _project_skirt_thigh_capsule_scalar(
    px: float,
    py: float,
    pz: float,
    rx0: float,
    ry0: float,
    rz0: float,
    region_tag_i: int,
    is_lining_v: int,
    h_min: float,
    torso_h: float,
    chest_up: np.ndarray,
    chest_fwd: np.ndarray,
    thigh_pts: np.ndarray,
    leg_r: float,
    flex_l: float,
    flex_r: float,
) -> Tuple[float, float, float]:
    """
    Projects lower-torso garment vertices (`region_tag == 0`, `ry0 < -0.22 * torso_h`) cleanly
    outside posed L/R thigh capsules INSIDE every XPBD iteration so fabric drapes snugly onto
    the thighs without floating air gaps or thigh poke-through.
    """
    if region_tag_i != 0 or leg_r <= 1e-3 or ry0 >= -torso_h * 0.22:
        return px, py, pz
    if flex_l <= 0.06 and flex_r <= 0.06:
        return px, py, pz

    cux, cuy, cuz = chest_up[0], chest_up[1], chest_up[2]
    cfx, cfy, cfz = chest_fwd[0], chest_fwd[1], chest_fwd[2]
    is_front = rz0 >= -leg_r * 0.14

    for sd in range(2):
        fl_sd = flex_l if sd == 0 else flex_r
        if fl_sd <= 0.06:
            continue
        if sd == 0 and rx0 > leg_r * 0.50:
            continue
        if sd == 1 and rx0 < -leg_r * 0.50:
            continue

        hx = thigh_pts[sd * 2, 0]
        hy = thigh_pts[sd * 2, 1]
        hz = thigh_pts[sd * 2, 2]
        kx = thigh_pts[sd * 2 + 1, 0]
        ky = thigh_pts[sd * 2 + 1, 1]
        kz = thigh_pts[sd * 2 + 1, 2]

        ax, ay, az = kx - hx, ky - hy, kz - hz
        al2 = max(1e-5, ax * ax + ay * ay + az * az)
        t_raw = ((px - hx) * ax + (py - hy) * ay + (pz - hz) * az) / al2
        if t_raw < -0.10 or t_raw > 0.85:
            continue
        t_cl = 0.0 if t_raw < 0.0 else (0.85 if t_raw > 0.85 else t_raw)
        cpx = hx + ax * t_cl
        cpy = hy + ay * t_cl
        cpz = hz + az * t_cl

        vx, vy, vz = px - cpx, py - cpy, pz - cpz
        d = math.sqrt(vx * vx + vy * vy + vz * vz)
        r_th = leg_r * (1.03 - 0.14 * t_cl) + h_min + (0.05 if is_lining_v == 1 else 0.42)
        if d < r_th and d > 1e-5:
            u_fl = (fl_sd - 0.06) / 0.24
            w_sd = 1.0 if u_fl >= 1.0 else u_fl * u_fl * (3.0 - 2.0 * u_fl)
            ax_len = math.sqrt(al2)
            th_fwd_sin = (ax * cfx + ay * cfy + az * cfz) / max(1e-5, ax_len)
            if is_front and th_fwd_sin > 0.35:
                v_up = vx * cux + vy * cuy + vz * cuz
                if v_up < r_th * 0.25:
                    nx = cux * (0.78 * th_fwd_sin) + cfx * (1.0 - 0.42 * th_fwd_sin)
                    ny = cuy * (0.78 * th_fwd_sin) + cfy * (1.0 - 0.42 * th_fwd_sin)
                    nz = cuz * (0.78 * th_fwd_sin) + cfz * (1.0 - 0.42 * th_fwd_sin)
                    ndot = (nx * ax + ny * ay + nz * az) / al2
                    nx -= ax * ndot
                    ny -= ay * ndot
                    nz -= az * ndot
                    nl = max(1e-5, math.sqrt(nx * nx + ny * ny + nz * nz))
                    nx /= nl; ny /= nl; nz /= nl
                    cur_p = vx * nx + vy * ny + vz * nz
                    if cur_p < r_th:
                        push = (r_th - cur_p) * w_sd
                        px += nx * push
                        py += ny * push
                        pz += nz * push
                else:
                    push = (r_th - d) * w_sd
                    px += (vx / d) * push
                    py += (vy / d) * push
                    pz += (vz / d) * push
            else:
                push = (r_th - d) * w_sd
                px += (vx / d) * push
                py += (vy / d) * push
                pz += (vz / d) * push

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
    is_lining: np.ndarray,
    bind_body_tri: np.ndarray,
    bind_bary: np.ndarray,
    bind_min_clear: np.ndarray,
    bind_nbr_tris: np.ndarray,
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
    wri_l: np.ndarray,
    sh_r: np.ndarray,
    elb_r: np.ndarray,
    wri_r: np.ndarray,
    arm_r: float,
    s_cuff_frac: float,
    has_sleeves: int,
    is_long_sleeve: int,
    fair_offsets: np.ndarray,
    fair_nbrs: np.ndarray,
    fair_weight: np.ndarray,
    n_iters: int = 6,
    forearm_cuff_frac: float = 1.0,
    rest_verts: np.ndarray = np.zeros((1, 3), dtype=np.float32),
    thigh_pts: np.ndarray = np.zeros((4, 3), dtype=np.float32),
    torso_h: float = 76.0,
    leg_r: float = 0.0,
    flex_l: float = 0.0,
    flex_r: float = 0.0,
    arm_act_l: float = 1.0,
    arm_act_r: float = 1.0,
    arm_rest_info: np.ndarray = np.zeros((5, 3), dtype=np.float32),
) -> np.ndarray:
    """Quasi-static Numba XPBD fabric solver with guaranteed hard body clearance projection."""
    n = target_pos.shape[0]
    e_cnt = edge_pairs.shape[0]
    b_cnt = bend_pairs.shape[0]

    uarm_len_r = float(arm_rest_info[4, 0]) if arm_rest_info.shape[0] >= 5 else 0.0
    d_comp_l = float(arm_rest_info[4, 1]) if arm_rest_info.shape[0] >= 5 else 0.0
    d_comp_r = float(arm_rest_info[4, 2]) if arm_rest_info.shape[0] >= 5 else 0.0
    s_rest_arr = np.full(n, -1e6, dtype=np.float32)
    if uarm_len_r > 1e-3 and rest_verts.shape[0] == n:
        for i in range(n):
            rt_i = region_tag[i]
            if rt_i == 1:
                s_rest_arr[i] = (
                    (rest_verts[i, 0] - arm_rest_info[0, 0]) * arm_rest_info[1, 0]
                    + (rest_verts[i, 1] - arm_rest_info[0, 1]) * arm_rest_info[1, 1]
                    + (rest_verts[i, 2] - arm_rest_info[0, 2]) * arm_rest_info[1, 2]
                )
            elif rt_i == 2:
                s_rest_arr[i] = (
                    (rest_verts[i, 0] - arm_rest_info[2, 0]) * arm_rest_info[3, 0]
                    + (rest_verts[i, 1] - arm_rest_info[2, 1]) * arm_rest_info[3, 1]
                    + (rest_verts[i, 2] - arm_rest_info[2, 2]) * arm_rest_info[3, 2]
                )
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

    use_thigh_col = (leg_r > 1e-3) and (rest_verts.shape[0] == n) and ((flex_l > 0.06) or (flex_r > 0.06))
    p = target_pos.copy()
    for i in range(n):
        is_lin_i = 1 if is_lining[i] else 0
        s_rest_i = float(s_rest_arr[i])
        d_comp_i = d_comp_l if region_tag[i] == 1 else d_comp_r
        px, py, pz = _project_cloth_vertex_clearance(
            p[i, 0], p[i, 1], p[i, 2],
            b_pos[i, 0], b_pos[i, 1], b_pos[i, 2],
            b_nrm[i, 0], b_nrm[i, 1], b_nrm[i, 2],
            bind_min_clear[i], region_tag[i], is_lin_i,
            t_pos, chest_right, chest_up, chest_fwd, torso_cy, torso_radii,
            sh_l, elb_l, wri_l, sh_r, elb_r, wri_r, arm_r, s_cuff_frac, has_sleeves, is_long_sleeve, forearm_cuff_frac, s_rest_i, uarm_len_r, d_comp_i,
        )
        if use_thigh_col:
            px, py, pz = _project_skirt_thigh_capsule_scalar(
                px, py, pz, rest_verts[i, 0], rest_verts[i, 1], rest_verts[i, 2],
                region_tag[i], is_lin_i, bind_min_clear[i], torso_h, chest_up, chest_fwd,
                thigh_pts, leg_r, flex_l, flex_r,
            )
        p[i, 0], p[i, 1], p[i, 2] = px, py, pz

    # Universal Strain-Adaptive Hyperelastic XPBD (Phase 82):
    # Precompute dynamic kinematic rest-length yielding & strain-adaptive compliance from `target_pos`.
    # Within normal woven stretch (<= 1.12x), fabric keeps exact rest length for crisp tailoring;
    # under extreme joint bends (> 1.12x or < 0.72x on ANY body part), edges smoothly yield toward
    # the concentric kinematic surface so cloth NEVER chord-cuts through shoulders, ribs, or limbs!
    e_eff_len = np.empty(e_cnt, dtype=np.float32)
    e_comp_eff = np.empty(e_cnt, dtype=np.float32)
    for e in range(e_cnt):
        a = edge_pairs[e, 0]
        b = edge_pairs[e, 1]
        l0 = edge_rest_len[e]
        dxk = target_pos[a, 0] - target_pos[b, 0]
        dyk = target_pos[a, 1] - target_pos[b, 1]
        dzk = target_pos[a, 2] - target_pos[b, 2]
        dk = math.sqrt(dxk * dxk + dyk * dyk + dzk * dzk)
        ratio = dk / max(1e-5, l0)
        if ratio > 1.12:
            uy = (ratio - 1.12) / 0.55
            if uy > 1.0:
                uy = 1.0
            wy = uy * uy * (3.0 - 2.0 * uy)
            e_eff_len[e] = l0 + 0.92 * wy * (dk - l0)
            ex = ratio - 1.12
            e_comp_eff[e] = edge_compliance[e] * (1.0 + 18.0 * ex * ex)
        elif ratio < 0.72:
            ex_c = 0.72 - ratio
            e_eff_len[e] = l0
            e_comp_eff[e] = edge_compliance[e] * (1.0 + 12.0 * ex_c * ex_c)
        else:
            e_eff_len[e] = l0
            e_comp_eff[e] = edge_compliance[e]

    b_eff_len = np.empty(b_cnt, dtype=np.float32)
    b_comp_eff = np.empty(b_cnt, dtype=np.float32)
    for b_i in range(b_cnt):
        a = bend_pairs[b_i, 0]
        b = bend_pairs[b_i, 1]
        l0 = bend_rest_len[b_i]
        dxk = target_pos[a, 0] - target_pos[b, 0]
        dyk = target_pos[a, 1] - target_pos[b, 1]
        dzk = target_pos[a, 2] - target_pos[b, 2]
        dk = math.sqrt(dxk * dxk + dyk * dyk + dzk * dzk)
        ratio = dk / max(1e-5, l0)
        if ratio > 1.12:
            uy = (ratio - 1.12) / 0.55
            if uy > 1.0:
                uy = 1.0
            wy = uy * uy * (3.0 - 2.0 * uy)
            b_eff_len[b_i] = l0 + 0.92 * wy * (dk - l0)
            ex = ratio - 1.12
            b_comp_eff[b_i] = bend_compliance[b_i] * (1.0 + 22.0 * ex * ex)
        elif ratio < 0.72:
            ex_c = 0.72 - ratio
            b_eff_len[b_i] = l0
            b_comp_eff[b_i] = bend_compliance[b_i] * (1.0 + 16.0 * ex_c * ex_c)
        else:
            b_eff_len[b_i] = l0
            b_comp_eff[b_i] = bend_compliance[b_i]

    # FIZT-Style Multi-Substep XPBD (Phase 86 — Macklin et al. "Small Steps in Physics Simulation"):
    n_substeps = 3 if n_iters >= 3 else max(1, n_iters)
    sub_iters = max(1, (n_iters + n_substeps - 1) // n_substeps)
    sub_comp_mul = float(n_substeps)
    teth_sub_mul = 0.24 / float(n_substeps)
    k_nbr_sub = bind_nbr_tris.shape[1]

    lam_e = np.empty(e_cnt, dtype=np.float32)
    lam_b = np.empty(b_cnt, dtype=np.float32)

    for _ss in range(n_substeps):
        for e in range(e_cnt):
            lam_e[e] = 0.0
        for b_i in range(b_cnt):
            lam_b[b_i] = 0.0

        for _it in range(sub_iters):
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
                c_val = dist - e_eff_len[e]
                alpha = e_comp_eff[e] * sub_comp_mul * (12.0 if c_val < 0.0 else 1.0)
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
                c_val = dist - b_eff_len[b_i]
                alpha = b_comp_eff[b_i] * sub_comp_mul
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
                k_t = tether_stiffness[i] * teth_sub_mul
                p[i, 0] += (target_pos[i, 0] - p[i, 0]) * k_t
                p[i, 1] += (target_pos[i, 1] - p[i, 1]) * k_t
                p[i, 2] += (target_pos[i, 2] - p[i, 2]) * k_t
                is_lin_i = 1 if is_lining[i] else 0
                s_rest_i = float(s_rest_arr[i])
                d_comp_i = d_comp_l if region_tag[i] == 1 else d_comp_r
                px, py, pz = _project_cloth_vertex_clearance(
                    p[i, 0], p[i, 1], p[i, 2],
                    b_pos[i, 0], b_pos[i, 1], b_pos[i, 2],
                    b_nrm[i, 0], b_nrm[i, 1], b_nrm[i, 2],
                    bind_min_clear[i], region_tag[i], is_lin_i,
                    t_pos, chest_right, chest_up, chest_fwd, torso_cy, torso_radii,
                    sh_l, elb_l, wri_l, sh_r, elb_r, wri_r, arm_r, s_cuff_frac, has_sleeves, is_long_sleeve, forearm_cuff_frac, s_rest_i, uarm_len_r, d_comp_i,
                )
                if use_thigh_col:
                    px, py, pz = _project_skirt_thigh_capsule_scalar(
                        px, py, pz, rest_verts[i, 0], rest_verts[i, 1], rest_verts[i, 2],
                        region_tag[i], is_lin_i, bind_min_clear[i], torso_h, chest_up, chest_fwd,
                        thigh_pts, leg_r, flex_l, flex_r,
                    )
                p[i, 0], p[i, 1], p[i, 2] = px, py, pz

        if k_nbr_sub > 0:
            for i in range(n):
                px, py, pz = p[i, 0], p[i, 1], p[i, 2]
                h_req = bind_min_clear[i]
                best_d2 = 1e20
                best_qx, best_qy, best_qz = 0.0, 0.0, 0.0
                best_nx, best_ny, best_nz = 0.0, 0.0, 1.0
                for kk in range(k_nbr_sub):
                    ti = bind_nbr_tris[i, kk]
                    ia = body_tris[ti, 0]
                    ib = body_tris[ti, 1]
                    ic = body_tris[ti, 2]
                    qx, qy, qz, u_b, v_b, w_b = _closest_pt_on_tri_scalar(
                        px, py, pz,
                        body_verts[ia, 0], body_verts[ia, 1], body_verts[ia, 2],
                        body_verts[ib, 0], body_verts[ib, 1], body_verts[ib, 2],
                        body_verts[ic, 0], body_verts[ic, 1], body_verts[ic, 2],
                    )
                    ddx, ddy, ddz = px - qx, py - qy, pz - qz
                    d2 = ddx * ddx + ddy * ddy + ddz * ddz
                    if d2 < best_d2:
                        best_d2 = d2
                        best_qx, best_qy, best_qz = qx, qy, qz
                        nx = u_b * body_norms[ia, 0] + v_b * body_norms[ib, 0] + w_b * body_norms[ic, 0]
                        ny = u_b * body_norms[ia, 1] + v_b * body_norms[ib, 1] + w_b * body_norms[ic, 1]
                        nz = u_b * body_norms[ia, 2] + v_b * body_norms[ib, 2] + w_b * body_norms[ic, 2]
                        nl = max(1e-6, math.sqrt(nx * nx + ny * ny + nz * nz))
                        best_nx, best_ny, best_nz = nx / nl, ny / nl, nz / nl
                sd_s = (px - best_qx) * best_nx + (py - best_qy) * best_ny + (pz - best_qz) * best_nz
                if sd_s < h_req:
                    corr_s = (h_req - sd_s) * 0.90
                    p[i, 0] = px + best_nx * corr_s
                    p[i, 1] = py + best_ny * corr_s
                    p[i, 2] = pz + best_nz * corr_s

    # Volume-preserving Taubin (lambda=+0.44, mu=-0.41) cloth fairing:
    # Kills high-frequency creases while preserving sleeve cylinder radius (ZERO hourglass necking behind cuff!)
    # followed by exact final body clearance projection guaranteeing 0 skin poke-through!
    # Pose-gated, volume-preserving cloth fairing:
    # - Strictly 0.0 fairing when the character is in neutral rest pose (`act_max == 0`) -> 0.000u deltoid dent!
    # - Convex upper shoulders, chest, and sleeve shafts (`fw <= 0.40`) ALWAYS use volume-preserving Taubin (`mu_k = -0.42`).
    # - Smooth C1 blend to concave armpit crease-unfolding (`mu_k -> 0.0`) ONLY inside the lower axilla fold (`fw in [0.40..0.85]`).
    hip_act = max(0.0, min(1.0, (max(flex_l, flex_r) - 0.08) / 0.35))
    torso_act = arm_act_l if arm_act_l > arm_act_r else arm_act_r
    if hip_act > torso_act:
        torso_act = hip_act
    tmp = np.empty_like(p)
    n_fair = ((32 if n >= 3500 else 14) if has_sleeves == 1 else (3 if n >= 3000 else 2)) if torso_act > 1e-4 else 0
    for _fp in range(n_fair):
        for i in range(n):
            reg_i = region_tag[i]
            act_i = arm_act_l if reg_i == 1 else (arm_act_r if reg_i == 2 else torso_act)
            fw = fair_weight[i] * act_i
            s0 = fair_offsets[i]
            s1 = fair_offsets[i + 1]
            deg = s1 - s0
            if fw <= 1e-4 or deg <= 0:
                tmp[i, 0], tmp[i, 1], tmp[i, 2] = p[i, 0], p[i, 1], p[i, 2]
                continue
            ax_m = 0.0
            ay_m = 0.0
            az_m = 0.0
            for j in range(s0, s1):
                nb = fair_nbrs[j]
                ax_m += p[nb, 0]
                ay_m += p[nb, 1]
                az_m += p[nb, 2]
            inv_d = 1.0 / float(deg)
            u_ax = (fair_weight[i] - 0.40) / 0.45
            u_ax = 0.0 if u_ax <= 0.0 else (1.0 if u_ax >= 1.0 else u_ax)
            w_unfold = u_ax * u_ax * (3.0 - 2.0 * u_ax)
            lam = (0.44 + 0.14 * w_unfold) * fw
            tmp[i, 0] = p[i, 0] + lam * (ax_m * inv_d - p[i, 0])
            tmp[i, 1] = p[i, 1] + lam * (ay_m * inv_d - p[i, 1])
            tmp[i, 2] = p[i, 2] + lam * (az_m * inv_d - p[i, 2])
        do_proj = ((_fp + 1) % 4 == 0) or (_fp == n_fair - 1)
        for i in range(n):
            reg_i = region_tag[i]
            act_i = arm_act_l if reg_i == 1 else (arm_act_r if reg_i == 2 else torso_act)
            fw = fair_weight[i] * act_i
            s0 = fair_offsets[i]
            s1 = fair_offsets[i + 1]
            deg = s1 - s0
            if fw <= 1e-4 or deg <= 0:
                px, py, pz = tmp[i, 0], tmp[i, 1], tmp[i, 2]
            else:
                ax_m = 0.0
                ay_m = 0.0
                az_m = 0.0
                for j in range(s0, s1):
                    nb = fair_nbrs[j]
                    ax_m += tmp[nb, 0]
                    ay_m += tmp[nb, 1]
                    az_m += tmp[nb, 2]
                inv_d = 1.0 / float(deg)
                u_ax = (fair_weight[i] - 0.40) / 0.45
                u_ax = 0.0 if u_ax <= 0.0 else (1.0 if u_ax >= 1.0 else u_ax)
                w_unfold = u_ax * u_ax * (3.0 - 2.0 * u_ax)
                mu_k = -0.42 * (1.0 - w_unfold)
                mu = mu_k * fw
                px = tmp[i, 0] + mu * (ax_m * inv_d - tmp[i, 0])
                py = tmp[i, 1] + mu * (ay_m * inv_d - tmp[i, 1])
                pz = tmp[i, 2] + mu * (az_m * inv_d - tmp[i, 2])
            if do_proj:
                is_lin_i = 1 if is_lining[i] else 0
                s_rest_i = float(s_rest_arr[i])
                d_comp_i = d_comp_l if region_tag[i] == 1 else d_comp_r
                px, py, pz = _project_cloth_vertex_clearance(
                    px, py, pz,
                    b_pos[i, 0], b_pos[i, 1], b_pos[i, 2],
                    b_nrm[i, 0], b_nrm[i, 1], b_nrm[i, 2],
                    bind_min_clear[i], region_tag[i], is_lin_i,
                    t_pos, chest_right, chest_up, chest_fwd, torso_cy, torso_radii,
                    sh_l, elb_l, wri_l, sh_r, elb_r, wri_r, arm_r, s_cuff_frac, has_sleeves, is_long_sleeve, forearm_cuff_frac, s_rest_i, uarm_len_r, d_comp_i,
                )
                if use_thigh_col:
                    px, py, pz = _project_skirt_thigh_capsule_scalar(
                        px, py, pz, rest_verts[i, 0], rest_verts[i, 1], rest_verts[i, 2],
                        region_tag[i], is_lin_i, bind_min_clear[i], torso_h, chest_up, chest_fwd,
                        thigh_pts, leg_r, flex_l, flex_r,
                    )
            p[i, 0], p[i, 1], p[i, 2] = px, py, pz

    # Universal Pose-Gated Strain-Equalization Pass (Phase 82):
    # Whenever any joint hits an extreme pose (local edge stretch > 1.32x or crush < 0.50x),
    # smoothly redistributes elongation across 3-4 neighboring quad rings so a single short ring
    # NEVER absorbs 8x localized stretch or pinches into a sharp diagonal crease. Strictly 0 at Rest!
    if torso_act > 1e-4:
        v_str = np.zeros(n, dtype=np.float32)
        for e in range(e_cnt):
            a = edge_pairs[e, 0]
            b = edge_pairs[e, 1]
            dx = p[a, 0] - p[b, 0]
            dy = p[a, 1] - p[b, 1]
            dz = p[a, 2] - p[b, 2]
            r_e = math.sqrt(dx * dx + dy * dy + dz * dz) / max(1e-5, edge_rest_len[e])
            sev = (r_e - 1.32) / 0.65 if r_e > 1.32 else ((0.50 - r_e) / 0.32 if r_e < 0.50 else 0.0)
            if sev > 1.0:
                sev = 1.0
            if sev > v_str[a]:
                v_str[a] = sev
            if sev > v_str[b]:
                v_str[b] = sev
        v_str_tmp = np.empty(n, dtype=np.float32)
        for _dp in range(3):
            for i in range(n):
                s0 = fair_offsets[i]
                s1 = fair_offsets[i + 1]
                deg = s1 - s0
                cur_s = v_str[i]
                if deg > 0:
                    nb_max = cur_s
                    for j in range(s0, s1):
                        ns = v_str[fair_nbrs[j]] * 0.78
                        if ns > nb_max:
                            nb_max = ns
                    cur_s = nb_max
                v_str_tmp[i] = cur_s
            for i in range(n):
                v_str[i] = v_str_tmp[i]
        has_strain = 0
        for i in range(n):
            if v_str[i] > 0.02 and fair_weight[i] > 1e-4 and (not is_lining[i]):
                has_strain = 1
                break
        if has_strain == 1:
            for _ep in range(12):
                for i in range(n):
                    s0 = fair_offsets[i]
                    s1 = fair_offsets[i + 1]
                    deg = s1 - s0
                    w_eq = v_str[i]
                    if w_eq <= 0.02 or fair_weight[i] <= 1e-4 or is_lining[i] or deg <= 0:
                        tmp[i, 0], tmp[i, 1], tmp[i, 2] = p[i, 0], p[i, 1], p[i, 2]
                        continue
                    ax_m = 0.0
                    ay_m = 0.0
                    az_m = 0.0
                    w_tot_e = 0.0
                    use_r_w = (rest_verts.shape[0] == n)
                    for j in range(s0, s1):
                        nb = fair_nbrs[j]
                        if use_r_w:
                            drx = rest_verts[i, 0] - rest_verts[nb, 0]
                            dry = rest_verts[i, 1] - rest_verts[nb, 1]
                            drz = rest_verts[i, 2] - rest_verts[nb, 2]
                            l0_nb = math.sqrt(drx * drx + dry * dry + drz * drz)
                            w_nb = 1.0 / max(0.35, l0_nb)
                        else:
                            w_nb = 1.0
                        ax_m += p[nb, 0] * w_nb
                        ay_m += p[nb, 1] * w_nb
                        az_m += p[nb, 2] * w_nb
                        w_tot_e += w_nb
                    inv_w = 1.0 / max(1e-6, w_tot_e)
                    lam_eq = 0.54 * w_eq
                    tmp[i, 0] = p[i, 0] + lam_eq * (ax_m * inv_w - p[i, 0])
                    tmp[i, 1] = p[i, 1] + lam_eq * (ay_m * inv_w - p[i, 1])
                    tmp[i, 2] = p[i, 2] + lam_eq * (az_m * inv_w - p[i, 2])
                do_ep_proj = ((_ep + 1) % 4 == 0)
                for i in range(n):
                    px, py, pz = tmp[i, 0], tmp[i, 1], tmp[i, 2]
                    if do_ep_proj and v_str[i] > 0.02 and fair_weight[i] > 1e-4 and (not is_lining[i]):
                        is_lin_i = 1 if is_lining[i] else 0
                        s_rest_i = float(s_rest_arr[i])
                        d_comp_i = d_comp_l if region_tag[i] == 1 else d_comp_r
                        px, py, pz = _project_cloth_vertex_clearance(
                            px, py, pz,
                            b_pos[i, 0], b_pos[i, 1], b_pos[i, 2],
                            b_nrm[i, 0], b_nrm[i, 1], b_nrm[i, 2],
                            bind_min_clear[i], region_tag[i], is_lin_i,
                            t_pos, chest_right, chest_up, chest_fwd, torso_cy, torso_radii,
                            sh_l, elb_l, wri_l, sh_r, elb_r, wri_r, arm_r, s_cuff_frac, has_sleeves, is_long_sleeve, forearm_cuff_frac, s_rest_i, uarm_len_r, d_comp_i,
                        )
                        if use_thigh_col:
                            px, py, pz = _project_skirt_thigh_capsule_scalar(
                                px, py, pz, rest_verts[i, 0], rest_verts[i, 1], rest_verts[i, 2],
                                region_tag[i], is_lin_i, bind_min_clear[i], torso_h, chest_up, chest_fwd,
                                thigh_pts, leg_r, flex_l, flex_r,
                            )
                    p[i, 0], p[i, 1], p[i, 2] = px, py, pz

    # Bent-elbow sleeve fold fairing (Phase 85b):
    # On bent long/3q/rolled sleeves (`d_comp_l > 0` or `d_comp_r > 0`), runs 14 light volume-preserving
    # Taubin passes strictly over the elbow bend band (`|s - uarm_len| < 1.15 * d_comp`) so woven cloth
    # bridges smoothly over the inner V-crook with zero tucked-ring normal inversion!
    if is_long_sleeve == 1 and (d_comp_l > 0.1 or d_comp_r > 0.1):
        for _eb in range(14):
            eb_mul = 0.46 if (_eb % 2 == 0) else -0.34
            for i in range(n):
                reg_i = region_tag[i]
                dc_i = d_comp_l if reg_i == 1 else (d_comp_r if reg_i == 2 else 0.0)
                if dc_i <= 0.1 or is_lining[i]:
                    tmp[i, 0], tmp[i, 1], tmp[i, 2] = p[i, 0], p[i, 1], p[i, 2]
                    continue
                d_el_i = abs(float(s_rest_arr[i]) - uarm_len_r)
                if d_el_i >= dc_i * 1.15:
                    tmp[i, 0], tmp[i, 1], tmp[i, 2] = p[i, 0], p[i, 1], p[i, 2]
                    continue
                s0 = fair_offsets[i]
                s1 = fair_offsets[i + 1]
                deg = s1 - s0
                if deg <= 0:
                    tmp[i, 0], tmp[i, 1], tmp[i, 2] = p[i, 0], p[i, 1], p[i, 2]
                    continue
                u_eb = 1.0 - d_el_i / (dc_i * 1.15)
                w_eb = u_eb * u_eb * (3.0 - 2.0 * u_eb)
                ax_m = 0.0
                ay_m = 0.0
                az_m = 0.0
                for j in range(s0, s1):
                    nb = fair_nbrs[j]
                    ax_m += p[nb, 0]
                    ay_m += p[nb, 1]
                    az_m += p[nb, 2]
                inv_d = 1.0 / float(deg)
                k_eb = eb_mul * w_eb
                tmp[i, 0] = p[i, 0] + k_eb * (ax_m * inv_d - p[i, 0])
                tmp[i, 1] = p[i, 1] + k_eb * (ay_m * inv_d - p[i, 1])
                tmp[i, 2] = p[i, 2] + k_eb * (az_m * inv_d - p[i, 2])
            for i in range(n):
                p[i, 0], p[i, 1], p[i, 2] = tmp[i, 0], tmp[i, 1], tmp[i, 2]

    # Final exact K-triangle local neighborhood hard-clearance pass:
    # Projects every cloth vertex strictly outside ALL `K = 12` nearest posed bare-body triangles,
    # with horizontal slit-mouth escape (`±chest_fwd`) when trapped between opposing arm & ribcage walls!
    k_nbr = bind_nbr_tris.shape[1]
    cfx_k, cfy_k, cfz_k = chest_fwd[0], chest_fwd[1], chest_fwd[2]
    for _kp in range(10):
        for i in range(n):
            px, py, pz = p[i, 0], p[i, 1], p[i, 2]
            h_req = bind_min_clear[i]
            best_d2 = 1e20
            best_qx, best_qy, best_qz = 0.0, 0.0, 0.0
            best_nx, best_ny, best_nz = 0.0, 0.0, 1.0
            sec_d2 = 1e20
            sec_nx, sec_ny, sec_nz = 0.0, 0.0, 1.0
            for kk in range(k_nbr):
                ti = bind_nbr_tris[i, kk]
                ia = body_tris[ti, 0]
                ib = body_tris[ti, 1]
                ic = body_tris[ti, 2]
                qx, qy, qz, u_b, v_b, w_b = _closest_pt_on_tri_scalar(
                    px, py, pz,
                    body_verts[ia, 0], body_verts[ia, 1], body_verts[ia, 2],
                    body_verts[ib, 0], body_verts[ib, 1], body_verts[ib, 2],
                    body_verts[ic, 0], body_verts[ic, 1], body_verts[ic, 2],
                )
                ddx, ddy, ddz = px - qx, py - qy, pz - qz
                d2 = ddx * ddx + ddy * ddy + ddz * ddz
                if d2 < best_d2:
                    if best_d2 < 1e19:
                        sec_d2 = best_d2
                        sec_nx, sec_ny, sec_nz = best_nx, best_ny, best_nz
                    best_d2 = d2
                    best_qx, best_qy, best_qz = qx, qy, qz
                    nx = u_b * body_norms[ia, 0] + v_b * body_norms[ib, 0] + w_b * body_norms[ic, 0]
                    ny = u_b * body_norms[ia, 1] + v_b * body_norms[ib, 1] + w_b * body_norms[ic, 1]
                    nz = u_b * body_norms[ia, 2] + v_b * body_norms[ib, 2] + w_b * body_norms[ic, 2]
                    nl = max(1e-6, math.sqrt(nx * nx + ny * ny + nz * nz))
                    best_nx, best_ny, best_nz = nx / nl, ny / nl, nz / nl
                elif d2 < sec_d2:
                    nx2 = u_b * body_norms[ia, 0] + v_b * body_norms[ib, 0] + w_b * body_norms[ic, 0]
                    ny2 = u_b * body_norms[ia, 1] + v_b * body_norms[ib, 1] + w_b * body_norms[ic, 1]
                    nz2 = u_b * body_norms[ia, 2] + v_b * body_norms[ib, 2] + w_b * body_norms[ic, 2]
                    nl2 = max(1e-6, math.sqrt(nx2 * nx2 + ny2 * ny2 + nz2 * nz2))
                    if (nx2 / nl2) * best_nx + (ny2 / nl2) * best_ny + (nz2 / nl2) * best_nz < -0.25:
                        sec_d2 = d2
                        sec_nx, sec_ny, sec_nz = nx2 / nl2, ny2 / nl2, nz2 / nl2
            sd_k = (px - best_qx) * best_nx + (py - best_qy) * best_ny + (pz - best_qz) * best_nz
            if sd_k < h_req:
                corr_k = (h_req - sd_k) * 1.06
                if sec_d2 < (h_req * 4.5) * (h_req * 4.5) and (best_nx * sec_nx + best_ny * sec_ny + best_nz * sec_nz) < -0.25:
                    fwd_sgn = -1.0 if ((px - t_pos[0]) * cfx_k + (py - t_pos[1]) * cfy_k + (pz - t_pos[2]) * cfz_k) < -0.05 else 1.0
                    p[i, 0] = px + best_nx * (corr_k * 0.45) + cfx_k * (fwd_sgn * max(corr_k * 1.65, h_req * 0.85))
                    p[i, 1] = py + best_ny * (corr_k * 0.45) + cfy_k * (fwd_sgn * max(corr_k * 1.65, h_req * 0.85))
                    p[i, 2] = pz + best_nz * (corr_k * 0.45) + cfz_k * (fwd_sgn * max(corr_k * 1.65, h_req * 0.85))
                else:
                    p[i, 0] = px + best_nx * corr_k
                    p[i, 1] = py + best_ny * corr_k
                    p[i, 2] = pz + best_nz * corr_k

    if use_thigh_col:
        for i in range(n):
            is_lin_i = 1 if is_lining[i] else 0
            px, py, pz = _project_skirt_thigh_capsule_scalar(
                p[i, 0], p[i, 1], p[i, 2], rest_verts[i, 0], rest_verts[i, 1], rest_verts[i, 2],
                region_tag[i], is_lin_i, bind_min_clear[i], torso_h, chest_up, chest_fwd,
                thigh_pts, leg_r, flex_l, flex_r,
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
                vx_b = body_verts[vi, 0] - shx
                vy_b = body_verts[vi, 1] - shy
                vz_b = body_verts[vi, 2] - shz
                s = vx_b * ux + vy_b * uy + vz_b * uz
                ds = s - s_cuff
                if ds >= -arm_r * 0.15 and ds <= sh_span:
                    rx_p = vx_b - s * ux
                    ry_p = vy_b - s * uy
                    rz_p = vz_b - s * uz
                    if (rx_p * rx_p + ry_p * ry_p + rz_p * rz_p) > (arm_r * 1.45) * (arm_r * 1.45):
                        continue
                    if ds <= 0.0:
                        occ = 0.24
                    else:
                        u_f = 1.0 - ds / sh_span
                        occ = 0.24 * u_f * u_f
                    if occ > sim_occ[vi]:
                        sim_occ[vi] = occ

    # Studio upper key light comes from above: keep the bare neck-to-torso transition 100% seamless & line-free!

    out_cols = base_skin_cols.copy()
    n_ren = render_sim_idx.shape[0]
    for r_i in range(n_ren):
        occ = sim_occ[render_sim_idx[r_i]]
        if occ > 1e-4:
            out_cols[r_i, 0] *= (1.0 - occ * 0.72)
            out_cols[r_i, 1] *= (1.0 - occ * 0.94)
            out_cols[r_i, 2] *= (1.0 - occ * 1.06)
    return out_cols



@jit_fast(cache=True)
def compute_garment_dynamic_ao_numba(
    cloth_verts: np.ndarray,
    cloth_norms: np.ndarray,
    base_cloth_cols: np.ndarray,
    render_sim_idx: np.ndarray,
    edge_pairs: np.ndarray,
    edge_rest_len: np.ndarray,
    region_tag: np.ndarray,
    is_lining: np.ndarray,
    sh_l: np.ndarray,
    elb_l: np.ndarray,
    wri_l: np.ndarray,
    sh_r: np.ndarray,
    elb_r: np.ndarray,
    wri_r: np.ndarray,
    t_pos: np.ndarray,
    chest_up: np.ndarray,
    chest_fwd: np.ndarray,
    arm_r: float,
    torso_h: float,
    has_sleeves: int,
    light_dir: np.ndarray,
    is_long_sleeve: int = 0,
) -> np.ndarray:
    """
    Computes live studio-grade cloth lighting occlusion & subtle fold shading on `mesh_garment_cloth`:
      1. Soft proximity cast shadow from adjacent upper arms, forearms & hands onto chest/flanks/waist
         (gives `Crossed Arms`, `Thinking`, `Explaining`, `Hands on Hips`, and `Idle` true 3D depth!).
      2. Subtle XPBD fabric compression-fold shading wherever cloth bunches naturally (armpit/waist).
      3. Gentle lower-hem ambient depth + recessed dark inner lining.
    """
    n_sim = cloth_verts.shape[0]
    sim_occ = np.zeros(n_sim, dtype=np.float32)

    # Pure analytic studio cloth contact & directional cast shadows (no noisy per-edge compression blotches!)

    fa_l_x, fa_l_y, fa_l_z = wri_l[0] - elb_l[0], wri_l[1] - elb_l[1], wri_l[2] - elb_l[2]
    fa_l_n = max(1e-4, math.sqrt(fa_l_x * fa_l_x + fa_l_y * fa_l_y + fa_l_z * fa_l_z))
    tip_l_x = wri_l[0] + (fa_l_x / fa_l_n) * (arm_r * 1.35)
    tip_l_y = wri_l[1] + (fa_l_y / fa_l_n) * (arm_r * 1.35)
    tip_l_z = wri_l[2] + (fa_l_z / fa_l_n) * (arm_r * 1.35)

    fa_r_x, fa_r_y, fa_r_z = wri_r[0] - elb_r[0], wri_r[1] - elb_r[1], wri_r[2] - elb_r[2]
    fa_r_n = max(1e-4, math.sqrt(fa_r_x * fa_r_x + fa_r_y * fa_r_y + fa_r_z * fa_r_z))
    tip_r_x = wri_r[0] + (fa_r_x / fa_r_n) * (arm_r * 1.35)
    tip_r_y = wri_r[1] + (fa_r_y / fa_r_n) * (arm_r * 1.35)
    tip_r_z = wri_r[2] + (fa_r_z / fa_r_n) * (arm_r * 1.35)

    u_start_f = 0.42 if has_sleeves == 1 else 0.24
    ua_l0_x = sh_l[0] + (elb_l[0] - sh_l[0]) * u_start_f
    ua_l0_y = sh_l[1] + (elb_l[1] - sh_l[1]) * u_start_f
    ua_l0_z = sh_l[2] + (elb_l[2] - sh_l[2]) * u_start_f
    ua_r0_x = sh_r[0] + (elb_r[0] - sh_r[0]) * u_start_f
    ua_r0_y = sh_r[1] + (elb_r[1] - sh_r[1]) * u_start_f
    ua_r0_z = sh_r[2] + (elb_r[2] - sh_r[2]) * u_start_f

    r_near_ua = arm_r * 0.92
    r_far_ua = arm_r * 2.10
    r_near_fa = arm_r * 0.80
    r_far_fa = arm_r * 2.45

    tx, ty, tz = t_pos[0], t_pos[1], t_pos[2]
    cux, cuy, cuz = chest_up[0], chest_up[1], chest_up[2]

    for vi in range(n_sim):
        if is_lining[vi]:
            # Vertex `ao` in `_garment_3d.py` already encodes clean interior cavity depth; avoid double-darkening!
            sim_occ[vi] = 0.0
            continue
        px, py, pz = cloth_verts[vi, 0], cloth_verts[vi, 1], cloth_verts[vi, 2]
        nx, ny, nz = cloth_norms[vi, 0], cloth_norms[vi, 1], cloth_norms[vi, 2]
        reg = region_tag[vi]

        occ_v = 0.0

        if reg == 0:
            ldx, ldy, ldz = light_dir[0], light_dir[1], light_dir[2]
            for seg_i in range(4):
                if seg_i == 0:
                    ax0, ay0, az0 = ua_l0_x, ua_l0_y, ua_l0_z
                    bx0, by0, bz0 = elb_l[0], elb_l[1], elb_l[2]
                    rn, rf, w_sh, r_cap = r_near_ua, r_far_ua, 0.24, arm_r * 0.90
                elif seg_i == 1:
                    ax0, ay0, az0 = elb_l[0], elb_l[1], elb_l[2]
                    bx0, by0, bz0 = tip_l_x, tip_l_y, tip_l_z
                    rn, rf, w_sh, r_cap = r_near_fa, r_far_fa, 0.34, arm_r * 0.82
                elif seg_i == 2:
                    ax0, ay0, az0 = ua_r0_x, ua_r0_y, ua_r0_z
                    bx0, by0, bz0 = elb_r[0], elb_r[1], elb_r[2]
                    rn, rf, w_sh, r_cap = r_near_ua, r_far_ua, 0.24, arm_r * 0.90
                else:
                    ax0, ay0, az0 = elb_r[0], elb_r[1], elb_r[2]
                    bx0, by0, bz0 = tip_r_x, tip_r_y, tip_r_z
                    rn, rf, w_sh, r_cap = r_near_fa, r_far_fa, 0.34, arm_r * 0.82

                sx, sy, sz = bx0 - ax0, by0 - ay0, bz0 - az0
                sl2 = max(1e-5, sx * sx + sy * sy + sz * sz)
                t_s = ((px - ax0) * sx + (py - ay0) * sy + (pz - az0) * sz) / sl2
                if t_s < 0.0:
                    t_s = 0.0
                elif t_s > 1.0:
                    t_s = 1.0
                dvx = (ax0 + sx * t_s) - px
                dvy = (ay0 + sy * t_s) - py
                dvz = (az0 + sz * t_s) - pz
                dist = math.sqrt(dvx * dvx + dvy * dvy + dvz * dvz)
                if dist < rf and dist > 1e-4:
                    u_p = (rf - dist) / max(1e-4, rf - rn)
                    if u_p > 1.0:
                        u_p = 1.0
                    pr = u_p * u_p * (3.0 - 2.0 * u_p)
                    nd = (nx * dvx + ny * dvy + nz * dvz) / dist
                    if nd > -0.10:
                        nd_w = (nd + 0.10) / 1.10
                        if nd_w > 1.0:
                            nd_w = 1.0
                        c_o = w_sh * pr * (0.34 + 0.66 * nd_w)
                        if c_o > occ_v:
                            occ_v = c_o

                # Soft studio key-light directional ray-to-capsule cast shadow (grounds crossed/thinking arms!)
                pxa, pya, pza = px - ax0, py - ay0, pz - az0
                dot_ls = ldx * sx + ldy * sy + ldz * sz
                dot_lp = ldx * pxa + ldy * pya + ldz * pza
                dot_sp = sx * pxa + sy * pya + sz * pza
                denom_r = sl2 - dot_ls * dot_ls
                if denom_r > 1e-4:
                    k_ray = (dot_ls * dot_sp - sl2 * dot_lp) / denom_r
                    if k_ray > arm_r * 0.25 and k_ray < arm_r * 4.5:
                        t_ray = (dot_sp + k_ray * dot_ls) / sl2
                        if t_ray < 0.0:
                            t_ray = 0.0
                        elif t_ray > 1.0:
                            t_ray = 1.0
                        rx = px + ldx * k_ray - (ax0 + sx * t_ray)
                        ry = py + ldy * k_ray - (ay0 + sy * t_ray)
                        rz = pz + ldz * k_ray - (az0 + sz * t_ray)
                        d_ray = math.sqrt(rx * rx + ry * ry + rz * rz)
                        pen_out = r_cap * 1.55
                        if d_ray < pen_out:
                            u_r = (pen_out - d_ray) / max(1e-4, pen_out - r_cap * 0.55)
                            if u_r > 1.0:
                                u_r = 1.0
                            fade_k = 1.0 - max(0.0, (k_ray - arm_r * 1.2) / (arm_r * 3.3))
                            if fade_k > 0.0:
                                sh_ray = 0.24 * (u_r * u_r * (3.0 - 2.0 * u_r)) * fade_k
                                if sh_ray > occ_v:
                                    occ_v = sh_ray

            ly = (px - tx) * cux + (py - ty) * cuy + (pz - tz) * cuz
            hem_u = (-torso_h * 0.34 - ly) / max(1e-4, torso_h * 0.18)
            if hem_u > 0.0:
                if hem_u > 1.0:
                    hem_u = 1.0
                occ_v = max(occ_v, 0.065 * hem_u * hem_u)

        elif is_long_sleeve == 1 and (reg == 1 or reg == 2):
            # Soft studio inner-elbow cloth fold shading on bent full sleeves (Thinking, Hips, Explaining, Crossed, Waving)
            if reg == 1:
                shx_e, shy_e, shz_e = sh_l[0], sh_l[1], sh_l[2]
                elx_e, ely_e, elz_e = elb_l[0], elb_l[1], elb_l[2]
                wrx_e, wry_e, wrz_e = wri_l[0], wri_l[1], wri_l[2]
            else:
                shx_e, shy_e, shz_e = sh_r[0], sh_r[1], sh_r[2]
                elx_e, ely_e, elz_e = elb_r[0], elb_r[1], elb_r[2]
                wrx_e, wry_e, wrz_e = wri_r[0], wri_r[1], wri_r[2]
            uex, uey, uez = elx_e - shx_e, ely_e - shy_e, elz_e - shz_e
            lex, ley, lez = wrx_e - elx_e, wry_e - ely_e, wrz_e - elz_e
            un = max(1e-4, math.sqrt(uex * uex + uey * uey + uez * uez))
            ln = max(1e-4, math.sqrt(lex * lex + ley * ley + lez * lez))
            uex, uey, uez = uex / un, uey / un, uez / un
            lex, ley, lez = lex / ln, ley / ln, lez / ln
            dot_ul = uex * lex + uey * ley + uez * lez
            if dot_ul > 1.0:
                dot_ul = 1.0
            elif dot_ul < -0.92:
                dot_ul = -0.92
            b_ang = math.acos(dot_ul)
            if b_ang > 0.30:
                dx_e, dy_e, dz_e = px - elx_e, py - ely_e, pz - elz_e
                dist_e = math.sqrt(dx_e * dx_e + dy_e * dy_e + dz_e * dz_e)
                span_e = arm_r * 1.45
                if dist_e < span_e:
                    oex, oey, oez = uex - lex, uey - ley, uez - lez
                    on = math.sqrt(oex * oex + oey * oey + oez * oez)
                    if on > 1e-4:
                        oex, oey, oez = oex / on, oey / on, oez / on
                        in_dot = -(nx * oex + ny * oey + nz * oez)
                        if in_dot > 0.10:
                            u_in = (in_dot - 0.10) / 0.90
                            if u_in > 1.0:
                                u_in = 1.0
                            u_d = 1.0 - dist_e / span_e
                            u_b = (b_ang - 0.30) / 1.35
                            if u_b > 1.0:
                                u_b = 1.0
                            occ_v = max(occ_v, 0.09 * (u_b * u_b * (3.0 - 2.0 * u_b)) * (u_d * u_d) * (u_in * u_in))
            # Inter-arm contact shadow on crossed right forearm sleeve beneath overlapping left forearm
            if reg == 2:
                d_fa_lr = (fa_l_x * fa_r_x + fa_l_y * fa_r_y + fa_l_z * fa_r_z) / (fa_l_n * fa_r_n)
                if d_fa_lr < -0.55 and (wri_l[2] - wri_r[2]) > arm_r * 0.40:
                    sx_c, sy_c, sz_c = tip_l_x - elb_l[0], tip_l_y - elb_l[1], tip_l_z - elb_l[2]
                    sl2_c = max(1e-5, sx_c * sx_c + sy_c * sy_c + sz_c * sz_c)
                    tc_c = ((px - elb_l[0]) * sx_c + (py - elb_l[1]) * sy_c + (pz - elb_l[2]) * sz_c) / sl2_c
                    if tc_c < 0.0:
                        tc_c = 0.0
                    elif tc_c > 1.0:
                        tc_c = 1.0
                    dvx_c = (elb_l[0] + sx_c * tc_c) - px
                    dvy_c = (elb_l[1] + sy_c * tc_c) - py
                    dvz_c = (elb_l[2] + sz_c * tc_c) - pz
                    da_c = math.sqrt(dvx_c * dvx_c + dvy_c * dvy_c + dvz_c * dvz_c)
                    if da_c < arm_r * 2.15 and da_c > 1e-4:
                        up_c = (arm_r * 2.15 - da_c) / max(1e-4, arm_r * 1.43)
                        if up_c > 1.0:
                            up_c = 1.0
                        nd_c = (nx * dvx_c + ny * dvy_c + nz * dvz_c) / da_c
                        if nd_c < 0.0:
                            nd_c = 0.0
                        occ_v = max(occ_v, 0.30 * (up_c * up_c * (3.0 - 2.0 * up_c)) * (0.40 + 0.60 * nd_c))

        if occ_v > 0.36:
            occ_v = 0.36
        sim_occ[vi] = occ_v

    out_cols = base_cloth_cols.copy()
    n_ren = render_sim_idx.shape[0]
    for r_i in range(n_ren):
        occ = sim_occ[render_sim_idx[r_i]]
        if occ > 1e-4:
            # Uniform chroma-preserving shading (never shifts green/teal/red cloth toward muddy grey!)
            shade_k = 1.0 - occ
            out_cols[r_i, 0] *= shade_k
            out_cols[r_i, 1] *= shade_k
            out_cols[r_i, 2] *= shade_k
    return out_cols



@jit_fast(cache=True)
def compute_hem_cast_shadow_on_legs_numba(
    leg_verts: np.ndarray,
    base_leg_cols: np.ndarray,
    t_pos: np.ndarray,
    chest_up: np.ndarray,
    torso_h: float,
    arm_r: float,
    torso_w: float = 0.0,
) -> np.ndarray:
    """Casts a soft, radially-bounded 3D ambient shadow from the overhanging shirt/jacket hem onto upper trousers.

    Uses perpendicular radial falloff around the torso spine axis so forward-extended seated knees/shins
    at the same world elevation as the hem receive strictly zero hem shadow (zero dark knee stripe!).
    """
    out_cols = base_leg_cols.copy()
    n = leg_verts.shape[0]
    tx, ty, tz = t_pos[0], t_pos[1], t_pos[2]
    cux, cuy, cuz = chest_up[0], chest_up[1], chest_up[2]
    y_hem = -torso_h * 0.495
    span = arm_r * 0.95
    top_fade = arm_r * 0.40
    r_hem = torso_w * 0.54 if torso_w > 1e-3 else torso_h * 0.40
    r_in = r_hem * 0.76
    r_out = r_hem * 1.08
    r_span = max(1e-4, r_out - r_in)

    for i in range(n):
        dx = leg_verts[i, 0] - tx
        dy_w = leg_verts[i, 1] - ty
        dz = leg_verts[i, 2] - tz
        ly = dx * cux + dy_w * cuy + dz * cuz
        dy = y_hem - ly
        if dy >= -top_fade and dy <= span:
            rx_p = dx - ly * cux
            ry_p = dy_w - ly * cuy
            rz_p = dz - ly * cuz
            r_perp = math.sqrt(rx_p * rx_p + ry_p * ry_p + rz_p * rz_p)
            if r_perp < r_out:
                if r_perp <= r_in:
                    w_rad = 1.0
                else:
                    ur = (r_perp - r_in) / r_span
                    w_rad = 1.0 - ur * ur * (3.0 - 2.0 * ur)
                if dy <= 0.0:
                    ut = (dy + top_fade) / max(1e-4, top_fade)
                    w_vert = ut * ut * (3.0 - 2.0 * ut)
                else:
                    u = 1.0 - dy / span
                    w_vert = u * u
                occ = 0.16 * w_vert * w_rad
                out_cols[i, 0] *= (1.0 - occ)
                out_cols[i, 1] *= (1.0 - occ)
                out_cols[i, 2] *= (1.0 - occ * 0.94)
    return out_cols


@jit_fast(cache=True)
def smooth_garment_normals_numba(
    normals: np.ndarray,
    fair_offsets: np.ndarray,
    fair_nbrs: np.ndarray,
    fair_weight: np.ndarray,
    n_iters: int = 18,
) -> np.ndarray:
    """
    Studio soft-cotton normal diffusion localized across the armpit/shoulder bend zone (`fair_weight > 0.20`):
    Completely eliminates harsh bright-to-dark shading terminators on BOTH left and right armpits under directional
    key lighting while keeping open cuffs, collars, and hems 100% crisp!
    """
    n = normals.shape[0]
    cur = normals.copy()
    nxt = np.empty_like(cur)
    for _ in range(n_iters):
        for i in range(n):
            fw = fair_weight[i]
            s0 = fair_offsets[i]
            s1 = fair_offsets[i + 1]
            deg = s1 - s0
            if fw <= 0.20 or deg <= 0:
                nxt[i, 0], nxt[i, 1], nxt[i, 2] = cur[i, 0], cur[i, 1], cur[i, 2]
                continue
            sx = 0.0
            sy = 0.0
            sz = 0.0
            for j in range(s0, s1):
                nb = fair_nbrs[j]
                sx += cur[nb, 0]
                sy += cur[nb, 1]
                sz += cur[nb, 2]
            inv_d = 1.0 / float(deg)
            w = min(0.60, 0.56 * fw)
            nx = cur[i, 0] * (1.0 - w) + (sx * inv_d) * w
            ny = cur[i, 1] * (1.0 - w) + (sy * inv_d) * w
            nz = cur[i, 2] * (1.0 - w) + (sz * inv_d) * w
            nl = max(1e-6, math.sqrt(nx * nx + ny * ny + nz * nz))
            nxt[i, 0], nxt[i, 1], nxt[i, 2] = nx / nl, ny / nl, nz / nl
        for i in range(n):
            cur[i, 0], cur[i, 1], cur[i, 2] = nxt[i, 0], nxt[i, 1], nxt[i, 2]
    return cur




@jit_fast(cache=True)
def apply_skirt_helper_bones_numba(
    dqs_verts: np.ndarray,
    rest_verts: np.ndarray,
    region_tag: np.ndarray,
    is_lining: np.ndarray,
    pel_pos: np.ndarray,
    pel_quat: np.ndarray,
    torso_h: float,
    hip_y: float,
    leg_r: float,
    z_front_max: float,
    z_back_min: float,
    flex_l: float,
    flex_r: float,
    ext_l: float,
    ext_r: float,
    abd_l: float,
    abd_r: float,
    pel_rest_y: float,
) -> np.ndarray:
    """
    Studio procedural 4-bone skirt helper rig (`skirt_FL`, `skirt_FR`, `skirt_BL`, `skirt_BR`)
    using exact C1 constant-curvature circular-arc bend kinematics in pelvis space BEFORE XPBD.

    Properties:
      - Exact unit arc-length preservation along the lower jacket/shirt skirt (zero upward teleports).
      - Front waist-to-lap crease radius `R_f = 0.30 * leg_r` starts cleanly above the flexed thigh top
        with a wide circumferential side-seam transition so the skirt glides smoothly OVER the lap in
        Sit/Crouch/Walk/Run with zero thigh clipping, high triangle quality, and zero winding flips.
      - Hem inner facing (`is_lining`) rides on the rotated inward normal of the same arc.
      - Exact identity (`0.000u` delta) in rest pose.
    """
    if (
        flex_l <= 0.02 and flex_r <= 0.02
        and ext_l <= 0.02 and ext_r <= 0.02
        and abd_l <= 0.02 and abd_r <= 0.02
    ):
        return dqs_verts

    out = dqs_verts.copy()
    n = out.shape[0]
    y_hem = -torso_h * 0.494

    # Hinge at the true anatomical hip crease (not navel!) so Walk/Run stays tailored & snug,
    # while Sit/Crouch pre-drapes cleanly onto the thigh top for XPBD capsule contact!
    R_f = max(2.4, leg_r * 0.28)
    max_fl_h = flex_l if flex_l > flex_r else flex_r
    u_sit_h = (max_fl_h - 0.55) / 0.70
    w_sit_h = 0.0 if u_sit_h <= 0.0 else (1.0 if u_sit_h >= 1.0 else u_sit_h * u_sit_h * (3.0 - 2.0 * u_sit_h))
    y_hinge_f = hip_y + leg_r * (0.52 + 0.56 * w_sit_h) + R_f
    R_b = max(2.6, leg_r * 0.34)
    y_hinge_b = hip_y + leg_r * 0.68

    u_fl_p = (flex_l - 0.45) / 0.75
    w_fl_p = 0.0 if u_fl_p <= 0.0 else (1.0 if u_fl_p >= 1.0 else u_fl_p * u_fl_p * (3.0 - 2.0 * u_fl_p))
    u_fr_p = (flex_r - 0.45) / 0.75
    w_fr_p = 0.0 if u_fr_p <= 0.0 else (1.0 if u_fr_p >= 1.0 else u_fr_p * u_fr_p * (3.0 - 2.0 * u_fr_p))
    ang_fl = min(1.48, flex_l * (0.36 + 0.50 * w_fl_p))
    ang_fr = min(1.48, flex_r * (0.36 + 0.50 * w_fr_p))

    both_fl = flex_l if flex_l < flex_r else flex_r
    u_seat_b = (both_fl - 0.35) / 0.75
    w_seat_b = 0.0 if u_seat_b <= 0.0 else (1.0 if u_seat_b >= 1.0 else u_seat_b * u_seat_b * (3.0 - 2.0 * u_seat_b))
    ang_bl = min(0.78, ext_l * 0.68)
    ang_br = min(0.78, ext_r * 0.68)
    seat_hug_b = 0.10 * w_seat_b
    flr_l = -min(0.42, abd_l * 0.65 + flex_l * 0.04)
    flr_r = min(0.42, abd_r * 0.65 + flex_r * 0.04)

    pw, pxq, pyq, pzq = pel_quat[0], pel_quat[1], pel_quat[2], pel_quat[3]
    z_scale_f = max(1.0, abs(z_front_max))
    z_scale_b = max(1.0, abs(z_back_min))
    x_blend = max(1.5, leg_r * 0.45)

    for i in range(n):
        if region_tag[i] != 0:
            continue
        x0 = rest_verts[i, 0]
        y0 = rest_verts[i, 1]
        z0 = rest_verts[i, 2]
        if y0 >= y_hinge_f and y0 >= y_hinge_b:
            continue

        ux = (x0 + x_blend) / (2.0 * x_blend)
        if ux < 0.0:
            ux = 0.0
        elif ux > 1.0:
            ux = 1.0
        w_right = ux * ux * (3.0 - 2.0 * ux)
        w_left = 1.0 - w_right

        uz_f = (z0 / z_scale_f + 0.36) / 0.94
        if uz_f < 0.0:
            uz_f = 0.0
        elif uz_f > 1.0:
            uz_f = 1.0
        w_f = uz_f * uz_f * (3.0 - 2.0 * uz_f)

        uz_b = (-z0 / z_scale_b + 0.14) / 0.72
        if uz_b < 0.0:
            uz_b = 0.0
        elif uz_b > 1.0:
            uz_b = 1.0
        w_b = uz_b * uz_b * (3.0 - 2.0 * uz_b)

        th_f = (w_left * ang_fl + w_right * ang_fr) * w_f
        th_b = (w_left * ang_bl + w_right * ang_br) * w_b
        flr_lr = w_left * flr_l + w_right * flr_r

        dy_f_tot = 0.0
        dz_f_tot = 0.0
        s_f = y_hinge_f - y0
        if s_f > 0.0 and th_f > 1e-4:
            s_arc_f = R_f * th_f
            if s_f <= s_arc_f:
                phi = s_f / R_f
                ny_f = y_hinge_f - R_f * math.sin(phi)
                nz_f = z0 + R_f * (1.0 - math.cos(phi))
                psi = phi
            else:
                rem = s_f - s_arc_f
                ny_f = y_hinge_f - R_f * math.sin(th_f) - rem * math.cos(th_f)
                nz_f = z0 + R_f * (1.0 - math.cos(th_f)) + rem * math.sin(th_f)
                psi = th_f
            if is_lining[i]:
                ny_f -= math.sin(psi) * 0.45
                nz_f -= math.cos(psi) * 0.45
            dy_f_tot = ny_f - y0
            dz_f_tot = nz_f - z0

        dy_b_tot = 0.0
        dz_b_tot = 0.0
        s_b = y_hinge_b - y0
        if s_b > 0.0 and th_b > 1e-4:
            s_arc_b = R_b * th_b
            if s_b <= s_arc_b:
                phi_b = s_b / R_b
                ny_b = y_hinge_b - R_b * math.sin(phi_b)
                nz_b = z0 - R_b * (1.0 - math.cos(phi_b))
                psi_b = phi_b
            else:
                rem_b = s_b - s_arc_b
                ny_b = y_hinge_b - R_b * math.sin(th_b) - rem_b * math.cos(th_b)
                nz_b = z0 - R_b * (1.0 - math.cos(th_b)) - rem_b * math.sin(th_b)
                psi_b = th_b
            if is_lining[i]:
                ny_b -= math.sin(psi_b) * 0.40
                nz_b += math.cos(psi_b) * 0.40
            dy_b_tot = ny_b - y0
            dz_b_tot = nz_b - z0
        elif s_b > 0.0 and seat_hug_b > 1e-4 and w_b > 1e-4:
            # Smoothly contour rear jacket hem inward along seated glute curve (eliminates 5u rear undercut step!)
            u_sb = s_b / max(1e-4, y_hinge_b - y_hem)
            if u_sb > 1.0:
                u_sb = 1.0
            hug_a = seat_hug_b * w_b * (u_sb * u_sb * (3.0 - 2.0 * u_sb))
            dz_b_tot = s_b * math.sin(hug_a) * 0.72
            dy_b_tot = s_b * ((1.0 - math.cos(hug_a)) * 0.35 + 0.22 * w_seat_b * w_b * u_sb)

        dx_tot = 0.0
        if s_f > 0.0 and abs(flr_lr) > 1e-4:
            u_lat = s_f / max(1e-4, y_hinge_f - y_hem)
            if u_lat > 1.0:
                u_lat = 1.0
            dx_tot = math.sin(flr_lr * u_lat) * s_f * (0.45 + 0.55 * w_f)

        dlx = dx_tot
        dly = dy_f_tot + dy_b_tot
        dlz = dz_f_tot + dz_b_tot
        if abs(dlx) > 1e-6 or abs(dly) > 1e-6 or abs(dlz) > 1e-6:
            tx_q = 2.0 * (pyq * dlz - pzq * dly)
            ty_q = 2.0 * (pzq * dlx - pxq * dlz)
            tz_q = 2.0 * (pxq * dly - pyq * dlx)
            wx = dlx + pw * tx_q + (pyq * tz_q - pzq * ty_q)
            wy = dly + pw * ty_q + (pzq * tx_q - pxq * tz_q)
            wz = dlz + pw * tz_q + (pxq * ty_q - pyq * tx_q)
            out[i, 0] += wx
            out[i, 1] += wy
            out[i, 2] += wz

    return out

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

    g_cor_pivots = getattr(garment, "cor_pivots", None)
    g_has_cor = getattr(garment, "has_cor", None)
    if g_cor_pivots is None or g_has_cor is None or len(g_cor_pivots) != len(cm.sim_verts):
        g_cor_pivots, g_has_cor = precompute_cor_pivots(
            cm.sim_verts, cm.sim_tris, cm.bone_ids, cm.bone_weights,
            n_bones=len(rp.bone_heads), sigma=0.10,
        )
        garment.cor_pivots = g_cor_pivots
        garment.has_cor = g_has_cor
    dqs_c = skin_cor_numba(cm.sim_verts, cm.bone_ids, cm.bone_weights, dq_r, dq_d, g_cor_pivots, g_has_cor)

    sc_b = BONE_INDEX["spine_chest"]
    sc_q = posed_quats[sc_b]
    chest_right = _quat_rotate_vec(sc_q, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    chest_up = _quat_rotate_vec(sc_q, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    chest_fwd = _quat_rotate_vec(sc_q, np.array([0.0, 0.0, 1.0], dtype=np.float32))

    t_zero = np.zeros((1, 3), dtype=np.float32)
    t_bid = np.array([[sc_b, 0, 0, 0]], dtype=np.int32)
    t_bw = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    t_pos = skin_dqs_numba(t_zero, t_bid, t_bw, dq_r, dq_d)[0]

    is_long_slv_i = 1 if bool(getattr(garment, "is_long_sleeve", False)) else 0
    arm_params = np.zeros((56, 3), dtype=np.float32)
    arm_act_pair = [0.0, 0.0]
    arm_quats = np.zeros((6, 4), dtype=np.float32)
    arm_quats[0] = sc_q
    arm_quats[5] = posed_quats[BONE_INDEX["spine_lower"]]
    bone_cfg = np.array([
        sc_b,
        BONE_INDEX["clavicle_L"], BONE_INDEX["upper_arm_L"], BONE_INDEX["lower_arm_L"], BONE_INDEX["forearm_twist_L"], BONE_INDEX["hand_L"],
        BONE_INDEX["clavicle_R"], BONE_INDEX["upper_arm_R"], BONE_INDEX["lower_arm_R"], BONE_INDEX["forearm_twist_R"], BONE_INDEX["hand_R"],
        BONE_INDEX["spine_lower"],
    ], dtype=np.int32)
    f0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    for sd, is_l, c_k, u_k, l_k, tw_k, h_k, sh_i, el_i, wr_i in (
        (0, True,  "clavicle_L", "upper_arm_L", "lower_arm_L", "forearm_twist_L", "hand_L", 0, 1, 6),
        (1, False, "clavicle_R", "upper_arm_R", "lower_arm_R", "forearm_twist_R", "hand_R", 2, 3, 7),
    ):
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
            o1 = _quat_rotate_vec(q_u.astype(np.float32), u0.astype(np.float32)).astype(np.float64)
            o1 -= t1 * float(np.dot(o1, t1))
            o1_n = float(np.linalg.norm(o1))
            if o1_n > 1e-6:
                o1 /= o1_n
            else:
                ref_fb = np.array([0.0, 1.0, 0.0], dtype=np.float64) if abs(t1[1]) < 0.9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
                o1 = np.cross(ref_fb, t1); o1 /= max(1e-8, float(np.linalg.norm(o1)))
            o2 = o1.copy()
            h_ax = np.cross(t1, o1); h_ax /= max(1e-8, float(np.linalg.norm(h_ax)))

        q_u_inv = np.array([q_u[0], -q_u[1], -q_u[2], -q_u[3]], dtype=np.float32)
        o0_rest = _quat_rotate_vec(q_u_inv, o1.astype(np.float32)).astype(np.float64)
        o0_rest -= t0 * float(np.dot(o0_rest, t0))
        o0_rest /= max(1e-8, float(np.linalg.norm(o0_rest)))
        h0_rest = np.cross(t0, o0_rest)
        if float(np.dot(_quat_rotate_vec(q_u.astype(np.float32), h0_rest.astype(np.float32)), h_ax)) < 0.0:
            h0_rest = -h0_rest
        h0_rest /= max(1e-8, float(np.linalg.norm(h0_rest)))

        eb2 = np.cross(t2, o2); eb2 /= max(1e-8, float(np.linalg.norm(eb2)))
        o_tw_dist = _quat_rotate_vec(q_tw.astype(np.float32), o0_rest.astype(np.float32)).astype(np.float64)
        o_tw_dist -= t2 * float(np.dot(o_tw_dist, t2))
        o_tw_n = float(np.linalg.norm(o_tw_dist))
        if o_tw_n > 1e-6:
            o_tw_dist /= o_tw_n
            fore_tw = math.atan2(float(np.dot(o_tw_dist, eb2)), float(np.clip(np.dot(o_tw_dist, o2), -1.0, 1.0)))
        else:
            fore_tw = 0.0

        q_cl = posed_quats[c_b].astype(np.float32)
        q_cl_inv = np.array([q_cl[0], -q_cl[1], -q_cl[2], -q_cl[3]], dtype=np.float32)
        t_cl = _quat_rotate_vec(q_cl, t0.astype(np.float32)).astype(np.float64)
        t_cl /= max(1e-8, float(np.linalg.norm(t_cl)))
        cos_sh = float(np.clip(np.dot(t_cl, t1), -0.96, 1.0))
        theta_sh = math.acos(cos_sh)
        hv_sh = np.cross(t_cl, t1)
        hn_sh = float(np.linalg.norm(hv_sh))
        if hn_sh > 1e-4:
            h_sh = hv_sh / hn_sh
            o_sh_c = np.cross(h_sh, t_cl); o_sh_c /= max(1e-8, float(np.linalg.norm(o_sh_c)))
            o_sh_u = np.cross(h_sh, t1); o_sh_u /= max(1e-8, float(np.linalg.norm(o_sh_u)))
            if float(np.dot(o_sh_c, t_cl - t1)) < 0.0:
                h_sh, o_sh_c, o_sh_u = -h_sh, -o_sh_c, -o_sh_u
        else:
            o_sh_c = _quat_rotate_vec(q_cl, u0.astype(np.float32)).astype(np.float64)
            o_sh_c -= t_cl * float(np.dot(o_sh_c, t_cl))
            o_sh_c /= max(1e-8, float(np.linalg.norm(o_sh_c)))
            o_sh_u = o_sh_c - t1 * float(np.dot(o_sh_c, t1))
            o_sh_u /= max(1e-8, float(np.linalg.norm(o_sh_u)))
            h_sh = np.cross(t_cl, o_sh_c); h_sh /= max(1e-8, float(np.linalg.norm(h_sh)))

        o_sh0 = _quat_rotate_vec(q_cl_inv, o_sh_c.astype(np.float32)).astype(np.float64)
        o_sh0 -= t0 * float(np.dot(o_sh0, t0)); o_sh0 /= max(1e-8, float(np.linalg.norm(o_sh0)))
        h_sh0 = _quat_rotate_vec(q_cl_inv, h_sh.astype(np.float32)).astype(np.float64)
        h_sh0 -= t0 * float(np.dot(h_sh0, t0)); h_sh0 /= max(1e-8, float(np.linalg.norm(h_sh0)))

        m_bis_sh = t_cl + t1; m_bis_sh /= max(1e-8, float(np.linalg.norm(m_bis_sh)))
        b_out_sh = o_sh_c + o_sh_u; b_out_sh /= max(1e-8, float(np.linalg.norm(b_out_sh)))

        ar_f = float(rp.arm_r)
        sin_shh = max(1e-4, math.sin(0.5 * theta_sh))
        tan_shh = math.tan(min(1.24, 0.5 * theta_sh))
        d_sh = min(L1 * 0.34, max(ar_f * 0.92, ar_f * (0.90 + 0.16 * tan_shh)))
        R_sh = d_sh / max(1e-4, tan_shh)
        C_sh = S - (d_sh / sin_shh) * b_out_sh

        o_cl = _quat_rotate_vec(q_cl, o0_rest.astype(np.float32)).astype(np.float64)
        o_cl -= t_cl * float(np.dot(o_cl, t_cl)); o_cl /= max(1e-8, float(np.linalg.norm(o_cl)))
        dot_ct = float(np.dot(t_cl, t1))
        if dot_ct > -0.995:
            o_cl_pt = o_cl - (float(np.dot(o_cl, t1)) / max(1e-6, 1.0 + dot_ct)) * (t_cl + t1)
        else:
            o_cl_pt = o_cl.copy()
        o_cl_pt -= t1 * float(np.dot(o_cl_pt, t1))
        o_cl_pt_n = float(np.linalg.norm(o_cl_pt))
        if o_cl_pt_n > 1e-6:
            o_cl_pt /= o_cl_pt_n
            prox_tw = math.atan2(float(np.dot(o_cl_pt, h_ax)), float(np.clip(np.dot(o_cl_pt, o1), -1.0, 1.0)))
        else:
            prox_tw = 0.0

        tw_span_ex = max(1e-4, 0.68 * L1 + d_sh)
        tw_u_ex = max(0.0, min(1.0, (0.68 * L1 - d_sh) / tw_span_ex))
        ang_ptw_ex = prox_tw * (tw_u_ex * tw_u_ex * (3.0 - 2.0 * tw_u_ex))
        co0_s = float(np.dot(o_sh0, o0_rest))
        ch0_s = float(np.dot(o_sh0, h0_rest))
        ct_ex, st_ex = math.cos(ang_ptw_ex), math.sin(ang_ptw_ex)
        o_shaft_ex = (co0_s * ct_ex - ch0_s * st_ex) * o1 + (co0_s * st_ex + ch0_s * ct_ex) * h_ax
        o_shaft_ex /= max(1e-8, float(np.linalg.norm(o_shaft_ex)))
        sh_tw_exit = math.atan2(
            float(np.dot(o_shaft_ex, h_sh)),
            float(np.clip(np.dot(o_shaft_ex, o_sh_u), -1.0, 1.0)),
        )

        m_bis = t1 + t2; m_bis /= max(1e-8, float(np.linalg.norm(m_bis)))
        b_out = o1 + o2; b_out /= max(1e-8, float(np.linalg.norm(b_out)))

        b_r = sd * 28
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
        arm_params[b_r + 16] = (prox_tw, theta_sh, sh_tw_exit)
        arm_params[b_r + 17] = W
        arm_params[b_r + 18] = o_sh_c
        arm_params[b_r + 19] = o_sh_u
        arm_params[b_r + 20] = h_sh
        arm_params[b_r + 21] = o_sh0
        arm_params[b_r + 22] = h_sh0
        arm_params[b_r + 23] = m_bis_sh
        arm_params[b_r + 24] = b_out_sh
        arm_params[b_r + 25] = (d_sh, R_sh, 0.0)
        arm_params[b_r + 26] = C_sh
        arm_params[b_r + 27] = t_cl
        t0_ch = _quat_rotate_vec(sc_q, t0.astype(np.float32)).astype(np.float64)
        t0_ch /= max(1e-8, float(np.linalg.norm(t0_ch)))
        sh_ang = math.acos(float(np.clip(np.dot(t1, t0_ch), -1.0, 1.0)))
        ang_comb = max(sh_ang, float(theta) * 0.65, abs(prox_tw) * 0.85, abs(fore_tw) * 0.50)
        u_act = max(0.0, min(1.0, (ang_comb - 0.05) / 0.35))
        arm_act_pair[sd] = u_act * u_act * (3.0 - 2.0 * u_act)

    # Apply procedural 4-bone skirt helper rig (`skirt_FL/FR/BL/BR`) in pelvis space BEFORE XPBD!
    pel_b = BONE_INDEX["pelvis"]
    tl_b, sl_b = BONE_INDEX["thigh_L"], BONE_INDEX["shin_L"]
    tr_b, sr_b = BONE_INDEX["thigh_R"], BONE_INDEX["shin_R"]
    q_pel = posed_quats[pel_b].astype(np.float32)
    q_pel_inv = np.array([q_pel[0], -q_pel[1], -q_pel[2], -q_pel[3]], dtype=np.float32)
    p_pel = skin_dqs_numba(
        rp.bone_heads[pel_b:pel_b + 1],
        np.array([[pel_b, 0, 0, 0]], dtype=np.int32),
        np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        dq_r, dq_d,
    )[0]
    p_leg_anc = skin_dqs_numba(
        np.array([rp.bone_heads[tl_b], rp.bone_heads[sl_b], rp.bone_heads[tr_b], rp.bone_heads[sr_b]], dtype=np.float32),
        np.array([[tl_b, 0, 0, 0], [sl_b, 0, 0, 0], [tr_b, 0, 0, 0], [sr_b, 0, 0, 0]], dtype=np.int32),
        np.array([[1.0, 0.0, 0.0, 0.0]] * 4, dtype=np.float32),
        dq_r, dq_d,
    )
    def _thigh_pel_angles(h_p, k_p, sx_sign: float):
        d_w = (k_p - h_p).astype(np.float32)
        d_n = float(np.linalg.norm(d_w))
        if d_n < 1e-5:
            return 0.0, 0.0, 0.0
        d_pel = _quat_rotate_vec(q_pel_inv, d_w / d_n)
        pitch = math.atan2(float(d_pel[2]), float(-d_pel[1]))
        abd = math.atan2(float(sx_sign * d_pel[0]), float(-d_pel[1]))
        return max(0.0, pitch), max(0.0, -pitch), max(0.0, abd)

    flex_l, ext_l, abd_l = _thigh_pel_angles(p_leg_anc[0], p_leg_anc[1], -1.0)
    flex_r, ext_r, abd_r = _thigh_pel_angles(p_leg_anc[2], p_leg_anc[3], 1.0)

    r0_m = garment.region_tag == 0
    z_f_max = float(cm.sim_verts[r0_m, 2].max()) if np.any(r0_m) else float(body.sdf_torso_radii[2])
    z_b_min = float(cm.sim_verts[r0_m, 2].min()) if np.any(r0_m) else -float(body.sdf_torso_radii[2])
    dqs_c = apply_skirt_helper_bones_numba(
        dqs_c,
        cm.sim_verts,
        garment.region_tag,
        garment.is_lining,
        p_pel,
        q_pel,
        float(rp.torso_h),
        float(rp.bone_heads[tl_b, 1]),
        float(rp.leg_r),
        z_f_max,
        z_b_min,
        float(flex_l),
        float(flex_r),
        float(ext_l),
        float(ext_r),
        float(abd_l),
        float(abd_r),
        float(rp.bone_heads[pel_b, 1]),
    )

    has_slv = 1 if garment.has_sleeves else 0
    kin_c = dqs_c.copy()
    if is_long_slv_i == 1:
        arm_frames_c = np.zeros((2, 10, 3), dtype=np.float32)
        for sd_c in range(2):
            b_r_c = sd_c * 28
            th_c = float(arm_params[b_r_c + 15, 1])
            if th_c >= 0.48:
                t1_c = arm_params[b_r_c + 6].astype(np.float64)
                t2_c = arm_params[b_r_c + 7].astype(np.float64)
                hv_c = np.cross(t1_c, t2_c)
                hn_c = float(np.linalg.norm(hv_c))
                if hn_c > 1e-4:
                    h_ax_c = hv_c / hn_c
                    bo_c = t1_c - t2_c
                    bo_c /= max(1e-8, float(np.linalg.norm(bo_c)))
                    nb_c = t1_c + t2_c
                    nb_c /= max(1e-8, float(np.linalg.norm(nb_c)))
                    arm_frames_c[sd_c, 0] = arm_params[b_r_c + 0]
                    arm_frames_c[sd_c, 1] = arm_params[b_r_c + 1]
                    arm_frames_c[sd_c, 2] = arm_params[b_r_c + 5]
                    arm_frames_c[sd_c, 3] = bo_c
                    arm_frames_c[sd_c, 4] = nb_c
                    arm_frames_c[sd_c, 5] = h_ax_c
                    arm_frames_c[sd_c, 6] = (arm_params[b_r_c + 14, 0], arm_params[b_r_c + 14, 1], th_c)
                    arm_frames_c[sd_c, 7] = (1.0, 0.0, 0.0)
                    arm_frames_c[sd_c, 8] = arm_params[b_r_c + 4]
                    arm_frames_c[sd_c, 9] = arm_params[b_r_c + 17]
        kin_c = apply_elbow_bisector_contact_numba(
            kin_c, cm.sim_verts, garment.region_tag, arm_frames_c, float(rp.arm_r), 1,
        )
    g_amp_c = float(rp.arm_r) * 0.055
    gw_m = garment.gravity_w > 1e-4
    if np.any(gw_m):
        kin_c[gw_m] -= (garment.gravity_w[gw_m, None] * g_amp_c) * chest_up[None, :]

    # Studio live-body surface tracking on sleeveless vests/tank tops (Phase 84):
    # Upper-chest, shoulder-strap, and open armhole-rim cloth smoothly tracks its exact
    # rest-pose outward offset `(b_pos + b_nrm * clear0)` over the live posed bare body
    # (while leaving the waist/hip hem below `y < 0.08 * torso_h` free to drape over thighs!).
    # Eliminates floating 5.5u armhole gaps when arms swing across the chest or raise overhead!
    if not garment.has_sleeves:
        bt_b = body.mesh.sim_tris
        b_tri = garment.bind_body_tri
        b_bar = garment.bind_bary
        va_b, vb_b, vc_b = bt_b[b_tri, 0], bt_b[b_tri, 1], bt_b[b_tri, 2]
        w0_b, w1_b, w2_b = b_bar[:, 0:1], b_bar[:, 1:2], b_bar[:, 2:3]
        bv0_b = body.mesh.sim_verts
        bn0_b = body.mesh.sim_normals
        bp0 = w0_b * bv0_b[va_b] + w1_b * bv0_b[vb_b] + w2_b * bv0_b[vc_b]
        bn0 = w0_b * bn0_b[va_b] + w1_b * bn0_b[vb_b] + w2_b * bn0_b[vc_b]
        bn0 /= np.maximum(1e-6, np.linalg.norm(bn0, axis=1, keepdims=True))
        d0_vec = cm.sim_verts - bp0
        h0_clear = np.maximum(garment.bind_min_clear[:, None], np.einsum("ij,ij->i", d0_vec, bn0)[:, None])
        bp_live = w0_b * body_verts[va_b] + w1_b * body_verts[vb_b] + w2_b * body_verts[vc_b]
        bn_live = w0_b * body_norms[va_b] + w1_b * body_norms[vb_b] + w2_b * body_norms[vc_b]
        bn_live /= np.maximum(1e-6, np.linalg.norm(bn_live, axis=1, keepdims=True))
        p_hug = bp_live + bn_live * h0_clear
        th_f = max(1e-4, float(rp.torso_h))
        u_hug = np.clip((cm.sim_verts[:, 1] - th_f * 0.04) / (th_f * 0.18), 0.0, 1.0)
        w_hug = (u_hug * u_hug * (3.0 - 2.0 * u_hug) * 0.95)[:, None].astype(np.float32)
        kin_c = (kin_c * (1.0 - w_hug) + p_hug * w_hug).astype(np.float32)

    teth_eff = cm.tether_stiffness
    max_fl_g = max(flex_l, flex_r, ext_l, ext_r)
    if max_fl_g > 0.14:
        hem_m = (garment.region_tag == 0) & (cm.sim_verts[:, 1] < -float(rp.torso_h) * 0.22)
        if np.any(hem_m):
            u_tf = min(1.0, (max_fl_g - 0.14) / 0.95)
            teth_eff = cm.tether_stiffness.copy()
            teth_eff[hem_m] *= np.float32(1.0 - 0.56 * u_tf)
    solved_c = solve_cloth_xpbd_clearance_numba(
        kin_c,
        cm.edge_pairs,
        cm.edge_rest_len,
        cm.edge_compliance,
        garment.bend_pairs,
        garment.bend_rest_len,
        garment.bend_compliance,
        teth_eff,
        garment.region_tag,
        garment.is_lining,
        garment.bind_body_tri,
        garment.bind_bary,
        garment.bind_min_clear,
        garment.bind_nbr_tris,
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
        posed_arm_pts[6],
        posed_arm_pts[2],
        posed_arm_pts[3],
        posed_arm_pts[7],
        float(rp.arm_r),
        float(garment.sleeve_cuff_frac),
        has_slv,
        1 if bool(getattr(garment, "is_long_sleeve", False)) else 0,
        garment.fair_offsets,
        garment.fair_nbrs,
        garment.fair_weight,
        n_iters=int(n_xpbd_iters),
        forearm_cuff_frac=float(getattr(garment, "forearm_cuff_frac", 1.0 if bool(getattr(garment, "is_long_sleeve", False)) else 0.0)),
        rest_verts=cm.sim_verts,
        thigh_pts=p_leg_anc,
        torso_h=float(rp.torso_h),
        leg_r=float(rp.leg_r),
        flex_l=float(flex_l),
        flex_r=float(flex_r),
        arm_act_l=float(arm_act_pair[0]),
        arm_act_r=float(arm_act_pair[1]),
        arm_rest_info=np.array([
            arm_params[0], arm_params[1], arm_params[28], arm_params[29],
            (
                float(rp.uarm_len),
                (float(rp.arm_r) * 1.25) if float(arm_params[15, 1]) > 0.45 else 0.0,
                (float(rp.arm_r) * 1.25) if float(arm_params[28 + 15, 1]) > 0.45 else 0.0,
            ),
        ], dtype=np.float32),
    )
    if has_slv == 1 and is_long_slv_i == 1:
        solved_c = apply_elbow_bisector_contact_numba(
            solved_c, cm.sim_verts, garment.region_tag, arm_frames_c, float(rp.arm_r), 2,
        )
    return solved_c


__all__ = [
    "compute_cloth_cast_shadow_on_skin_numba",
    "compute_garment_dynamic_ao_numba",
    "compute_hem_cast_shadow_on_legs_numba",
    "apply_skirt_helper_bones_numba",
    "deform_cloth_kinematic_numba",
    "deform_layered_garment_3d",
    "smooth_garment_normals_numba",
    "solve_cloth_xpbd_clearance_numba",
]
