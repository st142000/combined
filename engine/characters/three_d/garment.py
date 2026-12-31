"""
Parametric Independent Open-Hemmed 3D Garment Shells (`_garment_3d.py`) — Phase 2 v2 (Studio Tailored Lookdev).

Generates studio-tailored, un-welded cloth shells worn over `BareBodyData`:
- `ShirtStyle.T_SHIRT`: 16-gon tailored cotton torso with V-taper waist, gently curved shirt-tail
  hem overhanging jeans, smooth U-dipped crew-neck with dedicated ribbed collar UV band, and
  independent 12-gon hollow open short sleeves with rounded double-needle cuffs & dark recessed lining.
- `ShirtStyle.TANK_TOP`: 16-gon athletic sleeveless shell with tailored chest-to-waist taper,
  deep smooth U-scoop front & back neckline with matching ribbed collar binding, smooth rounded
  oval armhole curves, and flush-hugging 3D ribbed armhole cuffs (zero sharp shoulder horns!).
- Exact rest-pose barycentric binding to underlying `BareBodyData` triangles, structural +
  bending XPBD constraints, anisotropic tether/gravity weights, and discrete harmonic cloth
  skinning weights (`L W = 0`).
"""

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .body import BareBodyData, _arm_ring_12_angles, _torso_ring_16_coords
from .cor_skinning import precompute_cor_pivots
from .manifold import (
    BONE_INDEX,
    UV_HYB_ARM_L,
    UV_HYB_ARM_R,
    UV_HYB_TORSO_B,
    UV_HYB_TORSO_F,
    WatertightHumanoidData,
    _QuadCageBuilder,
    _arm_ring_frame,
    _forearm_pronation_frame,
    _compile_quad_manifold_data,
    _compute_torso_profile_envelope,
    _resolve_effective_shirt_style,
    _subdivide_catmull_clark,
    _torso_weights_at_y,
    compute_neck_z_center,
    compute_torso_depth_base,
)
from .._anatomy_specs import _get_shoulder_specs, get_neck_specs
from ..types import ShirtStyle

# Dedicated horizontal ribbed collar UV band strictly separated from `UV_HYB_TORSO_F` by 13+ px!
UV_GARMENT_COLLAR = (0.04, 0.002, 0.46, 0.020)


@dataclass
class GarmentShellData:
    """Independent open-hemmed 3D garment shell bound parametrically to a `BareBodyData`."""

    mesh: WatertightHumanoidData
    shirt_style: ShirtStyle
    has_sleeves: bool
    sleeve_cuff_frac: float
    bend_pairs: np.ndarray
    bend_rest_len: np.ndarray
    bend_compliance: np.ndarray
    gravity_w: np.ndarray
    region_tag: np.ndarray
    is_lining: np.ndarray
    bind_body_tri: np.ndarray
    bind_bary: np.ndarray
    bind_min_clear: np.ndarray
    bind_nbr_tris: np.ndarray
    tri_mask_torso: np.ndarray
    fair_offsets: np.ndarray
    fair_nbrs: np.ndarray
    fair_weight: np.ndarray
    is_long_sleeve: bool = False
    sleeve_end_dist: float = 0.0
    tri_mask_larm_low: Optional[np.ndarray] = None
    tri_mask_rarm_low: Optional[np.ndarray] = None
    sleeve_mode: str = "short"
    forearm_cuff_frac: float = 0.0
    cor_pivots: Optional[np.ndarray] = None
    has_cor: Optional[np.ndarray] = None


def _closest_point_on_tri_vec(
    pts: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vectorized Ericson Voronoi closest-point-on-triangle for `M` points `pts (M, 1, 3)` against
    `K` candidate triangles `a, b, c (M, K, 3)`. Returns `(dist2 (M, K), bary (M, K, 3))`.
    """
    ab = b - a
    ac = c - a
    ap = pts - a

    d1 = np.sum(ab * ap, axis=2)
    d2 = np.sum(ac * ap, axis=2)

    bp = pts - b
    d3 = np.sum(ab * bp, axis=2)
    d4 = np.sum(ac * bp, axis=2)

    cp = pts - c
    d5 = np.sum(ab * cp, axis=2)
    d6 = np.sum(ac * cp, axis=2)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    M, K, _ = a.shape
    bary = np.zeros((M, K, 3), dtype=np.float64)

    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    bary[m_a, 0] = 1.0

    m_b = (~m_a) & (d3 >= 0.0) & (d4 <= d3)
    bary[m_b, 1] = 1.0

    m_ab = (~m_a) & (~m_b) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(m_ab):
        v_ab = d1[m_ab] / np.maximum(1e-12, d1[m_ab] - d3[m_ab])
        bary[m_ab, 0] = 1.0 - v_ab
        bary[m_ab, 1] = v_ab

    done = m_a | m_b | m_ab
    m_c = (~done) & (d6 >= 0.0) & (d5 <= d6)
    bary[m_c, 2] = 1.0

    done |= m_c
    m_ac = (~done) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(m_ac):
        w_ac = d2[m_ac] / np.maximum(1e-12, d2[m_ac] - d6[m_ac])
        bary[m_ac, 0] = 1.0 - w_ac
        bary[m_ac, 2] = w_ac

    done |= m_ac
    m_bc = (~done) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(m_bc):
        num = d4[m_bc] - d3[m_bc]
        den = np.maximum(1e-12, num + (d5[m_bc] - d6[m_bc]))
        w_bc = num / den
        bary[m_bc, 1] = 1.0 - w_bc
        bary[m_bc, 2] = w_bc

    done |= m_bc
    m_in = ~done
    if np.any(m_in):
        denom = 1.0 / np.maximum(1e-12, va[m_in] + vb[m_in] + vc[m_in])
        v_in = vb[m_in] * denom
        w_in = vc[m_in] * denom
        bary[m_in, 0] = 1.0 - v_in - w_in
        bary[m_in, 1] = v_in
        bary[m_in, 2] = w_in

    closest = bary[:, :, 0:1] * a + bary[:, :, 1:2] * b + bary[:, :, 2:3] * c
    diff = closest - pts
    dist2 = np.sum(diff * diff, axis=2)
    return dist2, bary


def _bind_cloth_to_body_surface(
    cloth_verts: np.ndarray,
    cloth_region: np.ndarray,
    cloth_is_lining: np.ndarray,
    body: BareBodyData,
    s_cuff_frac: float,
    has_sleeves: bool,
    sleeve_end_dist: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fast vectorized closest rest-pose bare-body triangle & barycentric coordinate binder,
    strictly filtered to the underlying bare-body region (ignores forearms/hands).
    """
    bm = body.mesh
    rp = bm.rest_pose
    ar = float(rp.arm_r)
    ul = float(rp.uarm_len)
    bv = bm.sim_verts.astype(np.float64)
    bt = bm.sim_tris
    breg = body.body_region_id

    ta = bv[bt[:, 0]]
    tb = bv[bt[:, 1]]
    tc = bv[bt[:, 2]]
    t_ctr = (ta + tb + tc) / 3.0
    t_reg = breg[bt[:, 0]]

    sh_l = rp.bone_heads[BONE_INDEX["upper_arm_L"]].astype(np.float64)
    ax_l = rp.bone_dirs[BONE_INDEX["upper_arm_L"]].astype(np.float64)
    sh_r = rp.bone_heads[BONE_INDEX["upper_arm_R"]].astype(np.float64)
    ax_r = rp.bone_dirs[BONE_INDEX["upper_arm_R"]].astype(np.float64)
    s_max = (sleeve_end_dist + ar * 0.45) if sleeve_end_dist > ul * 0.80 else ((s_cuff_frac + 0.14) * ul)

    s_l_all = (t_ctr - sh_l[None, :]) @ ax_l
    s_r_all = (t_ctr - sh_r[None, :]) @ ax_r

    if has_sleeves:
        cand_torso = np.nonzero(
            ((t_reg == 0) & (t_ctr[:, 1] <= body.neck_base_y + ar * 0.28))
            | ((t_reg == 1) & (s_l_all <= ar * 1.45))
            | ((t_reg == 2) & (s_r_all <= ar * 1.45))
        )[0]
    else:
        cand_torso = np.nonzero((t_reg == 0) & (t_ctr[:, 1] <= body.neck_base_y + ar * 0.18))[0]
    if cand_torso.size == 0:
        cand_torso = np.nonzero(t_reg == 0)[0]

    cand_slv_l = np.nonzero(
        ((t_reg == 1) & (s_l_all <= s_max))
        | ((t_reg == 0) & (t_ctr[:, 0] < -float(sh_r[0]) * 0.25) & (t_ctr[:, 1] > -ar * 0.8) & (t_ctr[:, 1] <= body.neck_base_y + ar * 0.30))
    )[0]
    cand_slv_r = np.nonzero(
        ((t_reg == 2) & (s_r_all <= s_max))
        | ((t_reg == 0) & (t_ctr[:, 0] > float(sh_r[0]) * 0.25) & (t_ctr[:, 1] > -ar * 0.8) & (t_ctr[:, 1] <= body.neck_base_y + ar * 0.30))
    )[0]

    n_c = cloth_verts.shape[0]
    k_nbr = 12
    bind_tri = np.zeros(n_c, dtype=np.int32)
    bind_bary = np.zeros((n_c, 3), dtype=np.float32)
    bind_nbr_tris = np.zeros((n_c, k_nbr), dtype=np.int32)
    cv64 = cloth_verts.astype(np.float64)
    k_top = 28
    chunk_sz = 128

    for reg_val, cands in (
        (0, cand_torso),
        (1, cand_slv_l if has_sleeves else cand_torso),
        (2, cand_slv_r if has_sleeves else cand_torso),
    ):
        v_indices = np.nonzero(cloth_region == reg_val)[0]
        if v_indices.size == 0 or cands.size == 0:
            continue
        c_ctrs = t_ctr[cands]
        k_use = min(k_top, cands.size)
        for start in range(0, v_indices.size, chunk_sz):
            v_chunk = v_indices[start:start + chunk_sz]
            pts_c = cv64[v_chunk]
            p2 = np.sum(pts_c * pts_c, axis=1, keepdims=True)
            c2 = np.sum(c_ctrs * c_ctrs, axis=1)[None, :]
            d2_mat = p2 + c2 - 2.0 * (pts_c @ c_ctrs.T)
            if cands.size > k_use:
                top_loc = np.argpartition(d2_mat, k_use, axis=1)[:, :k_use]
            else:
                top_loc = np.broadcast_to(np.arange(cands.size)[None, :], (v_chunk.size, cands.size))
            tri_sub = cands[top_loc]
            d2_exact, bary_sub = _closest_point_on_tri_vec(
                pts_c[:, None, :], ta[tri_sub], tb[tri_sub], tc[tri_sub],
            )
            ord_j = np.argsort(d2_exact, axis=1)
            best_j = ord_j[:, 0]
            rows = np.arange(v_chunk.size)
            bind_tri[v_chunk] = tri_sub[rows, best_j].astype(np.int32)
            bind_bary[v_chunk] = bary_sub[rows, best_j].astype(np.float32)
            k_fill = min(k_nbr, ord_j.shape[1])
            for kk in range(k_nbr):
                bind_nbr_tris[v_chunk, kk] = tri_sub[rows, ord_j[:, min(kk, k_fill - 1)]].astype(np.int32)

    # Generous K-triangle clearance (`0.082*ar` outer / `0.044*ar` trim lining on sleeveless; `0.056*ar` / `0.014*ar` on sleeved;
    # and snug tailored `0.042*ar` strictly on full-wrist cuffs so peeking dress-shirt cuffs hug the oval wrist cleanly!)
    ll = float(rp.larm_len)
    outer_clear = ar * (0.056 if has_sleeves else 0.082)
    lining_clear = ar * (0.014 if has_sleeves else 0.044)
    bind_min_clear = np.where(cloth_is_lining, lining_clear, outer_clear).astype(np.float32)
    if has_sleeves and sleeve_end_dist > ul + ll * 0.80:
        s_cl_l = (cv64 - sh_l[None, :]) @ ax_l
        s_cl_r = (cv64 - sh_r[None, :]) @ ax_r
        in_wri_cuff = (
            ((cloth_region == 1) & (s_cl_l >= sleeve_end_dist - ar * 0.45))
            | ((cloth_region == 2) & (s_cl_r >= sleeve_end_dist - ar * 0.45))
        ) & (~cloth_is_lining)
        bind_min_clear = np.where(in_wri_cuff, ar * 0.042, bind_min_clear).astype(np.float32)
    return bind_tri, bind_bary, bind_min_clear, bind_nbr_tris


def _extract_quad_bending_edges(
    sim_quads: np.ndarray,
    sim_verts: np.ndarray,
    tether_stiffness: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extracts unique isometric bending pairs across opposite vertices of adjacent interior quads."""
    edge_opp: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for a, b, c, d in sim_quads:
        ai, bi, ci, di = int(a), int(b), int(c), int(d)
        for u, v, op1, op2 in (
            (ai, bi, di, ci),
            (bi, ci, ai, di),
            (ci, di, bi, ai),
            (di, ai, ci, bi),
        ):
            key = (u, v) if u < v else (v, u)
            edge_opp.setdefault(key, []).append((op1, op2) if u < v else (op2, op1))

    bend_set: set = set()
    for opp_list in edge_opp.values():
        if len(opp_list) == 2:
            (p0, q0), (p1, q1) = opp_list[0], opp_list[1]
            for x, y in ((p0, p1), (q0, q1)):
                if x != y:
                    bend_set.add((x, y) if x < y else (y, x))

    if not bend_set:
        return (
            np.zeros((0, 2), dtype=np.int32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
        )
    bp = np.asarray(sorted(bend_set), dtype=np.int32)
    d_v = sim_verts[bp[:, 0]] - sim_verts[bp[:, 1]]
    rest_l = np.linalg.norm(d_v, axis=1).astype(np.float32)
    t_min = np.minimum(tether_stiffness[bp[:, 0]], tether_stiffness[bp[:, 1]])
    # Well-conditioned cotton bending compliance (prevents Gauss-Seidel snap-through buckling on high-subdiv sleeves!)
    comp = (0.18 + 0.24 * (1.0 - t_min)).astype(np.float32)
    return bp, rest_l, comp


def _solve_harmonic_cloth_weights(
    sim_verts: np.ndarray,
    sim_quads: np.ndarray,
    bone_ids: np.ndarray,
    bone_weights: np.ndarray,
    region_tag: np.ndarray,
    body: BareBodyData,
    axilla_y_g: float,
    has_sleeves: bool,
    is_long_sleeve: bool = False,
    n_iters: int = 200,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solves discrete harmonic skinning weights (`L W = 0`) directly on the open garment shell."""
    n_v = sim_verts.shape[0]
    rp = body.mesh.rest_pose
    ar = float(rp.arm_r)
    ul = float(rp.uarm_len)
    sh_x = abs(float(rp.bone_heads[BONE_INDEX["upper_arm_R"]][0]))

    adj_sets: List[set] = [set() for _ in range(n_v)]
    for a, b, c, d in sim_quads:
        ai, bi, ci, di = int(a), int(b), int(c), int(d)
        adj_sets[ai].add(bi); adj_sets[ai].add(di)
        adj_sets[bi].add(ai); adj_sets[bi].add(ci)
        adj_sets[ci].add(bi); adj_sets[ci].add(di)
        adj_sets[di].add(ci); adj_sets[di].add(ai)
    nbr_offsets = np.zeros(n_v + 1, dtype=np.int32)
    nbr_flat: List[int] = []
    for vi, s_nb in enumerate(adj_sets):
        nbr_offsets[vi] = len(nbr_flat)
        nbr_flat.extend(sorted(s_nb))
    nbr_offsets[n_v] = len(nbr_flat)
    nbr_indices = np.asarray(nbr_flat, dtype=np.int32)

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
    for k in range(4):
        bk = bone_ids[:, k]
        wk = bone_weights[:, k]
        for b_id, col in b_to_col.items():
            m_b = (bk == b_id) & (wk > 1e-6)
            if np.any(m_b):
                W[m_b, col] += wk[m_b]

    abs_x = np.abs(sim_verts[:, 0])
    vy = sim_verts[:, 1]

    if not has_sleeves:
        W[:, b_to_col[BONE_INDEX["upper_arm_L"]]] = 0.0
        W[:, b_to_col[BONE_INDEX["upper_arm_R"]]] = 0.0
        # Phase 96 Broad-Muscle Sleeveless Harmonic Field: smooth continuous clavicle gradient
        # along the entire strap & armhole (ZERO hard step between strap tip and lower armhole!)
        pinned = (abs_x <= sh_x * 0.40) | (vy <= axilla_y_g - ar * 1.25)
        for sx, c_b in ((-1.0, BONE_INDEX["clavicle_L"]), (1.0, BONE_INDEX["clavicle_R"])):
            x_s = sim_verts[:, 0] * sx
            strap_rim = (x_s >= sh_x * 0.66) & (vy >= axilla_y_g - ar * 0.10)
            if np.any(strap_rim):
                u_y = np.clip((vy[strap_rim] - (axilla_y_g - ar * 0.10)) / max(1e-4, rp.torso_h * 0.46 - (axilla_y_g - ar * 0.10)), 0.0, 1.0)
                w_y = u_y * u_y * (3.0 - 2.0 * u_y)
                u_x = np.clip((x_s[strap_rim] - sh_x * 0.62) / max(1e-4, sh_x * 0.24), 0.0, 1.0)
                w_x = u_x * u_x * (3.0 - 2.0 * u_x)
                c_w = (0.24 + 0.34 * w_y) * (0.60 + 0.40 * w_x)
                W[strap_rim, :] = 0.0
                W[strap_rim, b_to_col[BONE_INDEX["spine_chest"]]] = 1.0 - c_w
                W[strap_rim, b_to_col[c_b]] = c_w
                pinned |= strap_rim
    else:
        # Smooth, front-chest-safe harmonic cloth transition span (keeps front chest < 28 deg & L/R symmetric!)
        pinned = ((abs_x <= sh_x * 0.56) | (vy <= axilla_y_g - ar * 0.46)) & (region_tag == 0)
        s_pin_slv = max(ul * 0.34, ar * 1.18)
        distal_preserve = np.zeros(n_v, dtype=bool)
        for sd_tag, u_b in ((1, BONE_INDEX["upper_arm_L"]), (2, BONE_INDEX["upper_arm_R"])):
            sh_p = rp.bone_heads[u_b]
            ax_v = rp.bone_dirs[u_b]
            s_p = (sim_verts - sh_p[None, :]) @ ax_v
            if is_long_sleeve:
                # Preserve exact elbow/forearm/twist weights distal to `0.72 * ul`; solve harmonic shoulder proximally
                distal_preserve |= (region_tag == sd_tag) & (s_p >= ul * 0.72)
            slv_pin = (region_tag == sd_tag) & (s_p >= s_pin_slv)
            if np.any(slv_pin):
                W[slv_pin, :] = 0.0
                W[slv_pin, b_to_col[u_b]] = 1.0
                pinned |= slv_pin
        for sx, c_b in ((-1.0, BONE_INDEX["clavicle_L"]), (1.0, BONE_INDEX["clavicle_R"])):
            x_s = sim_verts[:, 0] * sx
            clav_top = (~pinned) & (x_s >= sh_x * 0.56) & (x_s <= sh_x * 0.88) & (vy >= rp.torso_h * 0.44) & (np.abs(sim_verts[:, 2]) <= ar * 0.75)
            if np.any(clav_top):
                frac = np.clip((x_s[clav_top] - sh_x * 0.54) / max(1e-4, sh_x * 0.36), 0.0, 1.0)
                c_w = 0.20 + 0.50 * (frac * frac * (3.0 - 2.0 * frac))
                W[clav_top, :] = 0.0
                W[clav_top, b_to_col[BONE_INDEX["spine_chest"]]] = 1.0 - c_w
                W[clav_top, b_to_col[c_b]] = c_w
                pinned |= clav_top

    p_sum = np.sum(W[pinned], axis=1, keepdims=True)
    valid_p = p_sum[:, 0] > 1e-6
    if np.any(valid_p):
        W[np.nonzero(pinned)[0][valid_p]] /= p_sum[valid_p]

    deg = nbr_offsets[1:] - nbr_offsets[:-1]
    rows_all = np.repeat(np.arange(n_v, dtype=np.int32), deg)
    free_idx = np.nonzero(~pinned)[0]
    if free_idx.size > 0:
        free_e = ~pinned[rows_all]
        f_rows = rows_all[free_e]
        f_cols = nbr_indices[free_e]
        ew = 1.0 / np.maximum(1e-3, np.linalg.norm(sim_verts[f_cols] - sim_verts[f_rows], axis=1).astype(np.float64))
        g2f = np.full(n_v, -1, dtype=np.int32)
        g2f[free_idx] = np.arange(free_idx.size, dtype=np.int32)
        f_rows_c = g2f[f_rows]
        w_sum_f = np.zeros(free_idx.size, dtype=np.float64)
        np.add.at(w_sum_f, f_rows_c, ew)
        inv_w = 1.0 / np.maximum(1e-8, w_sum_f)
        acc = np.empty((free_idx.size, n_b), dtype=np.float64)
        for _ in range(n_iters):
            acc.fill(0.0)
            np.add.at(acc, f_rows_c, W[f_cols] * ew[:, None])
            W[free_idx] = 0.15 * W[free_idx] + 0.85 * (acc * inv_w[:, None])

    # Post-harmonic C2 boundary diffusion strictly across the sleeve Dirichlet transition (`s_pin_slv`):
    # Eliminates the C0 derivative kink at `s = s_pin_slv` that caused a 59 deg DQS ring crease in Crossed Arms!
    if has_sleeves:
        s_pin_slv = max(ul * 0.34, ar * 1.18)
        s_cuff_stop = (ul * 0.64) if is_long_sleeve else max(ul * 0.42, ar * 1.45)
        relax_m = np.zeros(n_v, dtype=bool)
        for sd_tag, u_b in ((1, BONE_INDEX["upper_arm_L"]), (2, BONE_INDEX["upper_arm_R"])):
            sh_p = rp.bone_heads[u_b]
            ax_v = rp.bone_dirs[u_b]
            s_p = (sim_verts - sh_p[None, :]) @ ax_v
            relax_m |= (region_tag == sd_tag) & (s_p >= s_pin_slv - ar * 0.55) & (s_p <= s_cuff_stop)
        r_idx = np.nonzero(relax_m)[0]
        if r_idx.size > 0:
            r_e = relax_m[rows_all]
            r_rows = rows_all[r_e]
            r_cols = nbr_indices[r_e]
            r_ew = 1.0 / np.maximum(1e-3, np.linalg.norm(sim_verts[r_cols] - sim_verts[r_rows], axis=1).astype(np.float64))
            g2r = np.full(n_v, -1, dtype=np.int32)
            g2r[r_idx] = np.arange(r_idx.size, dtype=np.int32)
            rr_c = g2r[r_rows]
            rw_sum = np.zeros(r_idx.size, dtype=np.float64)
            np.add.at(rw_sum, rr_c, r_ew)
            inv_rw = 1.0 / np.maximum(1e-8, rw_sum)
            r_acc = np.empty((r_idx.size, n_b), dtype=np.float64)
            n_diff = 14 if n_v >= 3500 else 6
            for _ in range(n_diff):
                r_acc.fill(0.0)
                np.add.at(r_acc, rr_c, W[r_cols] * r_ew[:, None])
                W[r_idx] = 0.50 * W[r_idx] + 0.50 * (r_acc * inv_rw[:, None])

    new_ids = np.zeros((n_v, 4), dtype=np.int32)
    new_wts = np.zeros((n_v, 4), dtype=np.float32)
    for vi in range(n_v):
        row = W[vi]
        top4 = np.argsort(row)[::-1][:4]
        vals = np.maximum(0.0, row[top4])
        s_v = float(np.sum(vals))
        if s_v <= 1e-6:
            new_ids[vi, 0] = BONE_INDEX["spine_chest"]
            new_wts[vi, 0] = 1.0
            continue
        vals /= s_v
        for slot in range(4):
            if vals[slot] > 1e-5:
                new_ids[vi, slot] = solve_bones[int(top4[slot])]
                new_wts[vi, slot] = float(vals[slot])
            else:
                new_ids[vi, slot] = solve_bones[int(top4[0])]
                new_wts[vi, slot] = 0.0
        tot = float(np.sum(new_wts[vi]))
        if tot > 1e-6:
            new_wts[vi] /= tot
    if has_sleeves and is_long_sleeve and np.any(distal_preserve):
        new_ids[distal_preserve] = bone_ids[distal_preserve]
        new_wts[distal_preserve] = bone_weights[distal_preserve]
    return new_ids, new_wts


def _resolve_short_sleeve_frac(config: Any) -> float:
    """Resolves axial short-sleeve termination fraction of `uarm_len` from `sleeve_length` DNA."""
    slv = str(getattr(config, "sleeve_length", "auto") or "auto").strip().lower()
    if slv == "cap":
        return 0.28
    if slv == "short":
        return 0.45
    return 0.44


def _resolve_garment_spec(config: Any) -> Tuple[ShirtStyle, str]:
    """
    Decouples torso tailoring (`ShirtStyle`) from sleeve length (`sleeve_mode`) so any
    sleeve family (`sleeveless`, `cap`, `short`, `three_quarter`, `rolled`, `long`) works
    parametrically on any torso style (`T_SHIRT`, `TANK_TOP`, `SUIT`, `DRESS_SHIRT`, `HOODIE`).
    """
    if config is None:
        return ShirtStyle.T_SHIRT, "short"
    torso_style = (
        config.effective_shirt_style()
        if hasattr(config, "effective_shirt_style")
        else getattr(config, "shirt_style", ShirtStyle.T_SHIRT)
    )
    slv = str(getattr(config, "sleeve_length", "auto") or "auto").strip().lower()
    if slv in ("sleeveless", "cap", "short", "three_quarter", "rolled", "long"):
        sleeve_mode = slv
    else:
        if torso_style == ShirtStyle.TANK_TOP:
            sleeve_mode = "sleeveless"
        elif torso_style == ShirtStyle.T_SHIRT:
            sleeve_mode = "short"
        else:
            sleeve_mode = "long"
    return torso_style, sleeve_mode


def _eval_layered_long_sleeve_radii(
    s_norm: float,
    shirt_style: ShirtStyle,
    *,
    is_full_wrist: bool = True,
) -> Tuple[float, float, float]:
    """
    Strictly monotonic, C2-smooth tailored sleeve radii `(rt, rb, rz)` in `arm_r` units from
    deltoid cap (`s_norm=0`) to full wrist (`s_norm=1`). Guarantees >= +0.13*ar clearance over the
    anatomical bare arm everywhere with ZERO shoulder bumps, ZERO upper-arm dents, and ZERO elbow pinch!
    """
    s = max(0.0, min(1.0, float(s_norm)))
    ss = s * s * (3.0 - 2.0 * s)
    tc = 0.72 * s + 0.28 * ss
    if shirt_style == ShirtStyle.SUIT:
        r_top0, r_bot0, r_z0 = 1.115, 1.068, 1.092
        r_end, z_end = 0.785, 0.730
    elif shirt_style == ShirtStyle.DRESS_SHIRT:
        r_top0, r_bot0, r_z0 = 1.090, 1.050, 1.070
        r_end, z_end = 0.725, 0.665
    elif shirt_style == ShirtStyle.HOODIE:
        r_top0, r_bot0, r_z0 = 1.135, 1.088, 1.112
        r_end, z_end = 0.755, 0.695
    else:  # Long/3-4/rolled T_SHIRT or TANK_TOP override
        r_top0, r_bot0, r_z0 = 1.095, 1.052, 1.072
        r_end, z_end = 0.715, 0.655
    rt = r_top0 - (r_top0 - r_end) * tc
    rb = r_bot0 - (r_bot0 - r_end) * tc
    rz = r_z0 - (r_z0 - z_end) * tc
    if is_full_wrist and shirt_style == ShirtStyle.HOODIE and s > 0.84:
        ug = (s - 0.84) / 0.16
        g_rib = 0.028 * (ug * ug * (3.0 - 2.0 * ug))
        rt -= g_rib
        rb -= g_rib
        rz -= g_rib * 0.92
    return rt, rb, rz


def build_garment_shell(
    body: BareBodyData,
    config: Any,
    subdiv_levels: int = 2,
) -> GarmentShellData:
    """
    Builds an independent, studio-tailored open-hemmed 3D garment shell over `body` for any
    combination of torso style (`T_SHIRT`, `TANK_TOP`, `SUIT`, `DRESS_SHIRT`, `HOODIE`) and
    decoupled sleeve mode (`sleeveless`, `cap`, `short`, `three_quarter`, `rolled`, `long`).
    """
    shirt_style, sleeve_mode = _resolve_garment_spec(config)
    is_tank = (sleeve_mode == "sleeveless")
    has_sleeves = not is_tank
    is_long_sleeve = sleeve_mode in ("three_quarter", "rolled", "long")
    is_full_wrist = (sleeve_mode == "long")
    is_rolled_cuff = (sleeve_mode == "rolled")
    is_suit = (shirt_style == ShirtStyle.SUIT)
    is_hoodie = (shirt_style == ShirtStyle.HOODIE)
    is_dress = (shirt_style == ShirtStyle.DRESS_SHIRT)
    is_tailored_torso = is_suit or is_hoodie or is_dress
    is_tank_neck = (shirt_style == ShirtStyle.TANK_TOP) or (is_tank and not is_tailored_torso)
    has_suit_shirt_cuff = is_suit and is_full_wrist
    s_cuff_frac = (
        _resolve_short_sleeve_frac(config)
        if (has_sleeves and not is_long_sleeve)
        else (1.0 if is_long_sleeve else 0.0)
    )
    if sleeve_mode == "three_quarter":
        forearm_cuff_frac = 0.50
    elif sleeve_mode == "rolled":
        forearm_cuff_frac = 0.56
    elif sleeve_mode == "long":
        forearm_cuff_frac = 0.928 if is_suit else 0.968
    else:
        forearm_cuff_frac = 0.0

    rp = body.mesh.rest_pose
    sf = float(rp.scale_factor)
    tw_2d = float(body.torso_w_2d)
    th = float(body.torso_h_2d)
    ar = float(rp.arm_r)
    ul = float(rp.uarm_len)
    ll = float(rp.larm_len)
    _, _, sh_x_2d, _, _, _, _, _ = _get_shoulder_specs(tw_2d, th, 0.0, config)
    w_nk_mid, _, _, _, _ = get_neck_specs(sf, config)

    sh_x_hyb = abs(float(rp.bone_heads[BONE_INDEX["upper_arm_R"]][0]))
    sh_y_hyb = float(rp.bone_heads[BONE_INDEX["upper_arm_R"]][1])
    td_base_ref = max(min(tw_2d * 0.34, sh_x_2d * 0.85, th * 0.365), th * 0.23)
    td_base = compute_torso_depth_base(tw_2d, sh_x_2d, th, config)

    cc_g = 1.028
    (
        hw_chest, hw_waist, hw_hip, hw_hem, hem_turn,
        waist_td_f, waist_td_b,
        hip_td_f, hip_td_b,
        hem_td_f, hem_td_b,
        chest_td_f,
    ) = _compute_torso_profile_envelope(config, sh_x_2d, td_base, cc_t=cc_g)

    # Tailored fit: structured ease for SUIT/HOODIE, crisp drape for DRESS_SHIRT/T_SHIRT, athletic contour for TANK_TOP
    ease_tor = ar * (0.115 if is_tank else (0.175 if (is_suit or is_hoodie) else (0.155 if is_dress else 0.160)))
    ease_z = ar * (0.115 if is_tank else (0.165 if (is_suit or is_hoodie) else (0.148 if is_dress else 0.150)))
    y_hem = -th * 0.494
    axilla_y_g = max(th * 0.10, sh_y_hyb - ar * (1.28 if is_tank else (1.06 if is_suit else 1.10)))
    y_sh_top_g = min(
        th * (0.460 if is_tank else (0.492 if is_tailored_torso else 0.486)),
        max(th * (0.448 if is_tank else (0.448 if is_tailored_torso else 0.435)), sh_y_hyb + ar * (0.90 if is_tank else (1.07 if is_suit else 1.05))),
    )

    # Match `_legs_3d.py` exact trouser waistband width (`x_hip_straight = hw_hem * 0.945`) + Catmull-Clark clearance
    # so jeans/trousers NEVER poke through the side of the shirt/jacket hem at any yaw angle!
    hw_jeans = hw_hem * 0.945
    hw_chest_g = max(hw_chest * 0.985, float(body.sdf_torso_radii[0]) + ease_tor * 0.78)
    hw_waist_g = max(
        min(hw_chest_g * (0.935 if is_tank else (0.975 if is_hoodie else 0.955)), hw_waist * 0.975),
        hw_jeans * 1.028 + ar * 0.04,
    )
    hw_hip_g = max(hw_waist_g * 1.012, hw_jeans * 1.055 + ar * 0.07)
    hw_hem_g = max(hw_jeans * 1.062 + ar * 0.08, hw_hip_g * 1.004)

    # For TANK_TOP: wide planar-ribbon athletic shoulder straps with valence-4 equal-width buffer loops around BOTH
    # the neck and armhole seams -> ZERO Catmull-Clark drift, ZERO pointy corners, exact 1:1 white trim thickness!
    nk_r_x_pre = min(sh_x_hyb * 0.46, max(tw_2d * 0.135, 0.50 * w_nk_mid * 1.02))
    x_strap_out = max(nk_r_x_pre * 1.98, sh_x_hyb * 0.755 * cc_g)
    ax_hw_g = (max(sh_x_hyb * 0.910 * cc_g + ease_tor * 0.42, float(body.sdf_torso_radii[0]) + ease_tor * 0.86)) if is_tank else (sh_x_hyb * 0.935 * cc_g + ease_tor * 0.50)
    sh_hw_g = (max(nk_r_x_pre * 2.28, sh_x_hyb * 0.885 * cc_g)) if is_tank else (sh_x_hyb * (0.960 if is_suit else 0.950) * cc_g + ease_tor * 0.50)
    top_hw_g = x_strap_out if is_tank else (sh_x_hyb * (0.945 if is_suit else 0.930) * cc_g + ease_tor * 0.42)

    # Neckline drop: anatomical collar-V dip for SUIT/DRESS_SHIRT (opening right at tie-knot `y_meet` while sides/back stand
    # cleanly around the neck!), soft cowl for HOODIE, crew for T_SHIRT, U-scoop for TANK_TOP
    dip_front = th * (0.122 if is_tank_neck else (0.014 if (is_suit or is_dress) else (0.040 if is_hoodie else 0.064)))
    dip_back = th * (0.030 if is_tank_neck else (0.002 if (is_suit or is_dress) else (0.006 if is_hoodie else 0.010)))

    def _neck_scoop_dy(ci: int) -> float:
        """Smooth C2 neckline scoop drop shared uniformly across rings[-1] and all collar rings."""
        c_phi = math.cos(ci * (2.0 * math.pi / 16.0))
        if is_tank_neck:
            # Pure smooth sinusoidal U-curve (`cos^2` front, `cos^2` back) -> zero trapezoidal corner at ci=1..2!
            if c_phi >= 0.0:
                return -dip_front * (c_phi * c_phi)
            return -dip_back * (c_phi * c_phi)
        if c_phi >= 0.0:
            return -dip_front * (c_phi ** 1.65)
        return -dip_back * ((-c_phi) ** 1.65)

    # Garment sagittal spine shift: tailored jackets bridge lumbar hollow gently while tees/tanks contour closely
    z_waist_g = td_base * (0.036 if (is_suit or is_hoodie) else (0.046 if is_dress else 0.058))
    torso_levels = [
        (y_hem,           hw_hem_g,         hem_td_f + ease_z * 0.68,   hem_td_b + ease_z * 0.68,   0.00, 0.00, 0.72, 0.18, -td_base * 0.020),
        (-th * 0.435,     hw_hem_g * 0.994, hem_td_f + ease_z * 0.68,   hem_td_b + ease_z * 0.68,   0.00, 0.06, 0.74, 0.12, -td_base * 0.018),
        (-th * 0.31,      hw_hip_g,         hip_td_f + ease_z * 0.68,   hip_td_b + ease_z * 0.68,   0.00, 0.22, 0.72, 0.08, -td_base * 0.008),
        (-th * 0.13,      hw_waist_g,       waist_td_f + ease_z * 0.70, waist_td_b + ease_z * 0.70, 0.00, 0.44, 0.68, 0.06,  z_waist_g),
        (th * 0.06,       hw_chest_g,       chest_td_f + ease_z * 0.80, td_base * 0.475 + ease_z,   0.30, 0.66, 0.64, 0.05,  td_base * 0.018),
        (axilla_y_g,      ax_hw_g,          td_base * 0.495 + ease_z,   td_base * 0.485 + ease_z,   0.36, 0.80, 0.42, 0.10, -td_base * 0.012),
        (sh_y_hyb,        sh_hw_g,          td_base * 0.460 + ease_z,   td_base * 0.470 + ease_z,   0.20, 0.90, 0.56, 0.05, -td_base * 0.018),
        (y_sh_top_g,      top_hw_g,         td_base * 0.375 + ease_z * 0.82, td_base * 0.395 + ease_z * 0.82, 0.00, 1.00, 0.84, 0.00, -td_base * 0.014),
    ]

    builder = _QuadCageBuilder()
    v_region_l: List[int] = []
    v_lining_l: List[bool] = []
    v_grav_l: List[float] = []

    def _add_gvert(
        pt: Sequence[float],
        w_d: Dict[int, float],
        tether: float,
        ao: float,
        reg: int,
        lining: bool,
        grav: float,
    ) -> int:
        vid = builder.add_vert(pt, w_d, tether=tether, ao=ao)
        v_region_l.append(reg)
        v_lining_l.append(lining)
        v_grav_l.append(grav)
        return vid

    rings: List[List[int]] = []
    skip_set = {(6, 3), (6, 4), (6, 5), (6, 11), (6, 12), (6, 13)}
    top_c_y = th * (0.484 if is_tank_neck else 0.494)
    col_side_y = th * (0.486 if is_tank_neck else 0.492)

    def _hem_curve_dy(ci: int, amp_scale: float = 1.0) -> float:
        """Clean studio-level hem (ultra-gentle 0.15% front drape, zero side-seam saddle notch!)."""
        c2 = math.cos(2.0 * ci * (2.0 * math.pi / 16.0))
        return (-0.0015 * th * c2) * amp_scale

    for r_i, (y_v, hw_x, tdf, tdb, pec, yn, teth_r, grav_r, z_sh) in enumerate(torso_levels):
        coords = _torso_ring_16_coords(y_v, hw_x, tdf, tdb, pec=pec, exp_p=2.12, z_shift=z_sh)
        if r_i in (0, 1):
            sc_h = 1.0 if r_i == 0 else 0.55
            coords = [(px, py + _hem_curve_dy(ci, sc_h), pz) for ci, (px, py, pz) in enumerate(coords)]
        elif r_i == 5:
            z_diag = ar * (0.84 if is_tank else 0.96)
            z_side = ar * (0.52 if is_tank else 0.62)
            new_c = []
            for ci, (px, py, pz) in enumerate(coords):
                dy_sc = -dip_front * 0.24 if (is_tank_neck and ci == 0) else (-dip_front * 0.14 if (is_tank_neck and ci in (1, 15)) else 0.0)
                if ci in (2, 6, 10, 14):
                    pz_n = math.copysign(max(abs(pz), z_diag), pz) if abs(pz) > 1e-4 else pz
                    # Smooth rounded lower-pec oval curve leading cleanly up into the ribbon strap!
                    px_ov = math.copysign(x_strap_out * 0.985, px) if is_tank else px
                    dy_ov = ar * (0.28 if is_tank else 0.03)
                    new_c.append((px_ov, py + dy_ov, pz_n))
                elif ci in (3, 5, 11, 13):
                    pz_n = math.copysign(min(abs(pz), z_side), pz) if abs(pz) > 1e-4 else pz
                    new_c.append((px, py + (ar * 0.05 if is_tank else 0.0), pz_n))
                elif ci in (4, 12):
                    # Exact mirror-symmetric lateral armpit poles (`z = 0.0`; lifted snug into bare armpit on TANK_TOP!)
                    new_c.append((px, py, 0.0))
                else:
                    new_c.append((px, py + dy_sc, pz))
            coords = new_c
        elif r_i == 6:
            z_mid = ar * (0.86 if is_tank else 1.04)
            new_c = []
            for ci, (px, py, pz) in enumerate(coords):
                dy_sc = -dip_front * 0.56 if ci == 0 else (-dip_front * 0.34 if ci in (1, 15) else (-dip_back * 0.35 if ci == 8 else 0.0))
                if ci in (2, 6, 10, 14):
                    pz_n = math.copysign(max(abs(pz), z_mid), pz) if abs(pz) > 1e-4 else pz
                    # Pure smooth parabolic pec-line armhole sweep (`0.945 * x_strap_out`) bridging r5[2] -> r6[2] -> r7[2]!
                    px_sc = math.copysign(x_strap_out * 0.945, px) if is_tank else px
                    new_c.append((px_sc, py, pz_n))
                else:
                    new_c.append((px, py + dy_sc, pz))
            coords = new_c
        elif r_i == 7:
            z_top_d = ar * (0.80 if is_tank else 0.88)
            z_top_s = ar * (0.48 if is_tank else 0.56)
            y_sh_mid = 0.50 * (col_side_y + y_sh_top_g)
            # On TANK_TOP, drop front/back r7 cleanly to fit the equal-width red buffer + thicker white collar trim (`2*w_trim`)!
            y_r7_margin = th * (0.060 if is_tank_neck else 0.026)
            new_c = []
            for ci, (px, py, pz) in enumerate(coords):
                dy_nk = _neck_scoop_dy(ci)
                if ci == 0:
                    new_c.append((px, top_c_y + dy_nk - y_r7_margin, tdf * 1.04))
                elif ci == 8:
                    new_c.append((px, top_c_y + dy_nk - y_r7_margin * 0.65, -tdb * 1.04))
                elif ci in (1, 15):
                    new_c.append((px, col_side_y + dy_nk - y_r7_margin * 0.78, tdf * 0.97))
                elif ci in (7, 9):
                    new_c.append((px, col_side_y + dy_nk - y_r7_margin * 0.45, -tdb * 0.95))
                elif ci in (2, 6, 10, 14):
                    pz_n = math.copysign(min(max(abs(pz), z_top_d), max(tdf, tdb) * 0.96), pz)
                    if is_tank:
                        # Constant-width planar-ribbon shoulder strap (`0.975 -> 0.995 -> 1.000 * x_strap_out`):
                        # Eliminates the abrupt `+5.75u` mushroom-cap flare on top of the shoulder completely!
                        px_r = math.copysign(x_strap_out * 0.975, px)
                        y_diag = 0.82 * py + 0.18 * y_sh_mid + dy_nk * 0.14
                        new_c.append((px_r, y_diag, pz_n))
                    else:
                        new_c.append((px, 0.65 * py + 0.35 * y_sh_mid + dy_nk * 0.50, pz_n))
                elif ci in (3, 5, 11, 13):
                    pz_n = math.copysign(min(abs(pz), z_top_s), pz)
                    if is_tank:
                        px_r = math.copysign(x_strap_out * 0.995, px)
                        new_c.append((px_r, py + th * 0.005, pz_n))
                    else:
                        new_c.append((px, py, pz_n))
                else:
                    if is_tank:
                        px_r = math.copysign(x_strap_out * 1.000, px)
                        new_c.append((px_r, py + th * 0.006, 0.0))
                    else:
                        new_c.append((px, py, 0.0))
            coords = new_c

        w_base = _torso_weights_at_y(yn)
        ring: List[int] = []
        for ci, pt in enumerate(coords):
            if (r_i, ci) in skip_set:
                ring.append(-1)
                continue
            ring.append(_add_gvert(pt, dict(w_base), teth_r, 1.0, 0, False, grav_r))
        rings.append(ring)

    uf0, vf0, uf1, vf1 = UV_HYB_TORSO_F
    ub0, vb0, ub1, vb1 = UV_HYB_TORSO_B
    u_fc, v_fc = 0.5 * (uf0 + uf1), 0.5 * (vf0 + vf1)
    u_bc, v_bc = 0.5 * (ub0 + ub1), 0.5 * (vb0 + vb1)
    tor_uv_span = 0.84
    tor_uv_ref = max(1e-4, max(tw_2d, th))

    def _tor_uv(vid: int, is_front: bool) -> Tuple[float, float]:
        vx, vy, _ = builder.verts[vid]
        vy_c = min(th * 0.494, vy)
        if is_front:
            u_p = u_fc + (vx / tor_uv_ref) * (uf1 - uf0) * tor_uv_span
            v_p = v_fc - (vy_c / tor_uv_ref) * (vf1 - vf0) * tor_uv_span
            return (max(uf0 - 0.02, min(uf1 + 0.02, u_p)), max(vf0 - 0.02, min(vf1 + 0.02, v_p)))
        u_p = u_bc - (vx / tor_uv_ref) * (ub1 - ub0) * tor_uv_span
        v_p = v_bc - (vy_c / tor_uv_ref) * (vb1 - vb0) * tor_uv_span
        return (max(ub0 - 0.02, min(ub1 + 0.02, u_p)), max(vb0 - 0.02, min(vb1 + 0.02, v_p)))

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
                is_skin=False,
            )

    # Open Rolled Waist Hem (recessed inner facing stays strictly tucked behind outer silhouette!)
    w_bot = _torso_weights_at_y(0.0)
    r_hem_lip = [
        _add_gvert((pt[0], pt[1] + _hem_curve_dy(ci, 1.0), pt[2]), dict(w_bot), 0.74, 0.86, 0, False, 0.14)
        for ci, pt in enumerate(_torso_ring_16_coords(
            y_hem + th * 0.006, hw_hem_g * 0.976, (hem_td_f + ease_z * 0.68) * 0.970, (hem_td_b + ease_z * 0.68) * 0.970, exp_p=2.12,
        ))
    ]
    r_hem_in = [
        _add_gvert((pt[0], pt[1] + _hem_curve_dy(ci, 0.85), pt[2]), dict(w_bot), 0.78, 0.56, 0, True, 0.10)
        for ci, pt in enumerate(_torso_ring_16_coords(
            y_hem + th * 0.044, hw_hem_g * 0.942, (hem_td_f + ease_z * 0.68) * 0.935, (hem_td_b + ease_z * 0.68) * 0.935, exp_p=2.12,
        ))
    ]
    for ra, rb in ((rings[0], r_hem_lip), (r_hem_lip, r_hem_in)):
        for i in range(16):
            j = (i + 1) % 16
            is_f = i in (12, 13, 14, 15, 0, 1, 2, 3)
            zn = "hyb_torso_front" if is_f else "hyb_torso_back"
            builder.add_quad(
                ra[j], ra[i], rb[i], rb[j],
                zone=zn,
                uvs=[_tor_uv(v, is_f) for v in (ra[j], ra[i], rb[i], rb[j])],
                is_skin=False,
            )

    # ── Open Uniform-Width Convex Rolled Crew / Scoop Neckline Collar Band (`UV_GARMENT_COLLAR`) ──
    nk_r_x = min(sh_x_hyb * 0.46, max(tw_2d * 0.135, 0.50 * w_nk_mid * 1.02))
    nk_r_z = min(td_base_ref * 0.32, nk_r_x * 0.88)
    if config is not None and bool(getattr(config, "head_3d", False)):
        _cid_nk = str(getattr(config, "character_id", "") or "").lower()
        _bt_nk = str(getattr(getattr(config, "body_type", None), "value", "")).lower()
        _is_ch_nk = (_cid_nk == "child") or (_bt_nk == "child")
        _is_fem_nk = (
            str(getattr(config, "gender", "")).lower() in ("female", "woman", "f")
            or _cid_nk in ("woman_leader", "flavia", "female")
        )
        _is_ath_nk = (_cid_nk == "athlete") or (_bt_nk in ("stocky", "athletic", "muscular"))
        _rx_mul = 0.92 if _is_ch_nk else (1.02 if _is_ath_nk else (0.94 if _is_fem_nk else 0.97))
        _rz_mul = 1.08 if _is_ch_nk else (1.14 if _is_ath_nk else (1.08 if _is_fem_nk else 1.13))
        nk_r_x = min(sh_x_hyb * 0.470, nk_r_x * _rx_mul)
        nk_r_z = min(td_base_ref * 0.355, nk_r_x * 0.94, nk_r_z * _rz_mul)
    top_f_z = float(builder.verts[rings[-1][0]][2])
    top_b_z = abs(float(builder.verts[rings[-1][8]][2]))
    nk_zc = compute_neck_z_center(tw_2d, config) - nk_r_z * 0.38
    col_rx = min(top_hw_g * (0.54 if is_tank else 0.66), max(nk_r_x * 1.12, nk_r_x * (1.20 if is_tank_neck else (1.12 if (is_suit or is_dress) else (1.22 if is_hoodie else 1.28)))))
    # On TANK_TOP, the deep U-scoop sits across the upper pectoral front (`top_f_z * 0.98`), so match front Z cleanly
    # so `r_col_top` and `r_col_roll` NEVER separate during bare-body clearance projection!
    col_rz_f = (
        max(nk_r_z * 1.38, top_f_z * 1.03 - nk_zc)
        if is_tank_neck
        else min(max(nk_r_z * 1.20, top_f_z * 0.88 - nk_zc), nk_r_z * 1.34)
    )
    col_rz_b = (
        max(nk_r_z * 1.22, top_b_z * 0.90 + nk_zc)
        if is_tank_neck
        else min(max(nk_r_z * 1.14, top_b_z * 0.82 + nk_zc), nk_r_z * 1.24)
    )
    w_col = {BONE_INDEX["spine_chest"]: 1.0}

    # Single shared master trim thickness (`w_trim_tank`) used IDENTICALLY for BOTH neck collar & armhole white stripes
    # (bold pro-singlet piping ~13-14 px at 6 px/u, wrapping 360 deg around BOTH neck and armholes!)
    w_trim_tank = max(ar * 0.222, tw_2d * 0.0328)
    c_roll = ar * (0.048 if is_tank else 0.048)
    # Flush rounded crown (`0.018*ar` on TANK_TOP -> plush rounded highlight with zero pointy neck-side ears!)
    crown_lift = ar * (0.018 if is_tank_neck else 0.0)
    w_rib = (w_trim_tank - c_roll * 0.707) if is_tank_neck else (max(ar * 0.135, tw_2d * 0.019) if (is_suit or is_dress) else max(ar * 0.17, tw_2d * 0.024))

    # Collar crest lies on a smooth C-infinity sinusoidal U-curve hugging the bare trapezius flush (zero neck-side horns!)
    raw_col_xz = _torso_ring_16_coords(0.0, col_rx, col_rz_f, col_rz_b, exp_p=2.0, z_shift=nk_zc)
    pts_col_top: List[Tuple[float, float, float]] = []
    for k in range(16):
        p_t = builder.verts[rings[-1][k]]
        if is_tank_neck:
            # Sit neck-side collar crest flush on bare trapezius (`top_c_y - 0.010*th`, zero floating white ears!),
            # while lifting front center `k in (0, 1, 15)` smoothly along the rounded U-scoop!
            y_col_k = top_c_y + _neck_scoop_dy(k) - th * (0.010 if k in (3, 4, 5, 11, 12, 13) else 0.002)
            if k not in (2, 14):
                y_col_k = max(p_t[1] + th * 0.008, min(p_t[1] + th * 0.056, y_col_k))
            if k in (2, 14):
                z_k2 = max(raw_col_xz[k][2], float(builder.verts[rings[-1][1]][2]) * 0.94)
                pts_col_top.append((raw_col_xz[k][0], y_col_k, z_k2))
                continue
        elif is_suit or is_dress:
            # Flush, level tailored suit & dress-shirt collar rim (`y = 0.503*th` across sides & back, dipping smoothly at
            # front-center `k=0` to `0.491*th` right above the tie knot) so suit jacket collar (`|x| > gorge_w`) and white
            # dress-shirt collar (`|x| <= gorge_w`) sit at the EXACT SAME LEVEL with ZERO white ears or dark overhang!
            c_phi_k = math.cos(k * (2.0 * math.pi / 16.0))
            if c_phi_k > 0.0:
                v_dip = (c_phi_k ** 3.0) * (th * 0.012)
                y_col_k = th * 0.503 - v_dip
            else:
                y_col_k = th * 0.504
            y_col_k = max(p_t[1] + th * 0.010, min(p_t[1] + th * 0.056, y_col_k))
        else:
            y_col_k = top_c_y + _neck_scoop_dy(k) + th * 0.016
            y_col_k = max(p_t[1] + th * 0.014, min(p_t[1] + th * 0.048, y_col_k))
        pts_col_top.append((raw_col_xz[k][0], y_col_k, raw_col_xz[k][2]))

    # On TANK_TOP: insert an equal-width RED support buffer ring (`r_col_buf` at `2*w_rib`) outside `r_col_out` (`1*w_rib`)
    # so the red/white UV seam (`r_col_out`) sits between TWO EQUAL-WIDTH strips -> ZERO Catmull-Clark drift (`5px vs 18px` FIXED!)
    r_col_buf: Optional[List[int]] = [] if is_tank_neck else None
    r_col_out: List[int] = []
    pts_col_out: List[Tuple[float, float, float]] = []
    for k in range(16):
        p_t = np.asarray(builder.verts[rings[-1][k]], dtype=np.float64)
        p_c = np.asarray(pts_col_top[k], dtype=np.float64)
        dv = p_t - p_c
        d_len = max(1e-4, float(np.linalg.norm(dv)))
        if is_tank_neck:
            # Foreshortening-compensated physical width so front-center (`k=0`), diagonal, & sides ALL project to exact 1:1 width!
            w_k = w_rib * (1.42 if k == 0 else (1.22 if k in (1, 15) else (0.94 if k in (3, 4, 5, 11, 12, 13) else 1.00)))
            f_out = min(0.49, max(0.08, w_k / d_len))
            f_buf = min(0.92, max(f_out * 1.88, (2.0 * w_k) / d_len))
            pb_c = p_c + dv * f_buf
            po = p_c + dv * f_out
            assert r_col_buf is not None
            r_col_buf.append(_add_gvert((float(pb_c[0]), float(pb_c[1]), float(pb_c[2])), dict(w_col), 0.86, 1.00, 0, False, 0.0))
        elif is_suit or is_dress:
            # Smooth continuous slope from upper shoulders up to the level suit/shirt collar rim (no cliff step!)
            f_out = min(0.68, max(0.12, w_rib / d_len))
            po = p_c + dv * f_out
        else:
            f_out = min(0.72, max(0.08, w_rib / d_len))
            po = p_c + dv * f_out
        pts_col_out.append((float(po[0]), float(po[1]), float(po[2])))
        r_col_out.append(_add_gvert((float(po[0]), float(po[1]), float(po[2])), dict(w_col), 0.88, 1.00, 0, False, 0.0))
    col_frames: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for k in range(16):
        pc_raw = np.asarray(pts_col_top[k], dtype=np.float64)
        po = np.asarray(pts_col_out[k], dtype=np.float64)
        t_in = pc_raw - po
        t_in /= max(1e-4, float(np.linalg.norm(t_in)))
        rad_xz = np.array([pc_raw[0], 0.0, pc_raw[2] - nk_zc], dtype=np.float64)
        rad_xz /= max(1e-4, float(np.linalg.norm(rad_xz)))
        n_out = rad_xz + np.array([0.0, 0.65, 0.0], dtype=np.float64)
        n_out = n_out - float(np.dot(n_out, t_in)) * t_in
        n_len = float(np.linalg.norm(n_out))
        if n_len < 1e-4:
            n_out = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        else:
            n_out /= n_len
        lift_k = (0.0 if (is_tank and k in (3, 4, 5, 11, 12, 13)) else crown_lift)
        pc = pc_raw + n_out * lift_k
        col_frames.append((pc, t_in, -n_out))

    # Keep `r_col_top` contiguous at indices `170..185` (preserving Level-0 ring layout!), then append roll/lip/in
    r_col_top = [
        _add_gvert((float(pc[0]), float(pc[1]), float(pc[2])), dict(w_col), 0.92, 1.00, 0, False, 0.0)
        for (pc, _, _) in col_frames
    ]
    r_col_roll: List[int] = []
    r_col_lip: List[int] = []
    r_col_in: List[int] = []
    for pc, t_in, n_in in col_frames:
        # Circular arc centered at `pc + n_in * c_roll` with radius `c_roll`:
        p_roll = pc + t_in * (c_roll * 0.707) + n_in * (c_roll * 0.293)
        p_lip = pc + t_in * (c_roll * 0.966) + n_in * (c_roll * 1.259)
        p_in = pc + t_in * (c_roll * 0.259) + n_in * (c_roll * 1.966)
        r_col_roll.append(_add_gvert((float(p_roll[0]), float(p_roll[1]), float(p_roll[2])), dict(w_col), 0.92, 0.98, 0, True, 0.0))
        r_col_lip.append(_add_gvert((float(p_lip[0]), float(p_lip[1]), float(p_lip[2])), dict(w_col), 0.92, 0.94, 0, True, 0.0))
        r_col_in.append(_add_gvert((float(p_in[0]), float(p_in[1]), float(p_in[2])), dict(w_col), 0.92, 0.84, 0, True, 0.0))

    red_col_bridges = ((rings[-1], r_col_buf), (r_col_buf, r_col_out)) if r_col_buf is not None else ((rings[-1], r_col_out),)
    for ra_c, rb_c in red_col_bridges:
        for i in range(16):
            j = (i + 1) % 16
            is_f = i in (12, 13, 14, 15, 0, 1, 2, 3)
            zn = "hyb_torso_front" if is_f else "hyb_torso_back"
            builder.add_quad(
                ra_c[i], ra_c[j], rb_c[j], rb_c[i],
                zone=zn,
                uvs=[_tor_uv(v, is_f) for v in (ra_c[i], ra_c[j], rb_c[j], rb_c[i])],
                is_skin=False,
            )

    if is_tailored_torso:
        # Tailored SUIT / DRESS_SHIRT / HOODIE collars map continuously into front/back torso UVs so suit collar
        # (`|x| > gorge_w`) and crisp white dress-shirt collar (`|x| <= gorge_w`) sit at the EXACT SAME LEVEL!
        for ra, rb in ((r_col_out, r_col_top), (r_col_top, r_col_roll), (r_col_roll, r_col_lip), (r_col_lip, r_col_in)):
            for i in range(16):
                j = (i + 1) % 16
                is_f = i in (12, 13, 14, 15, 0, 1, 2, 3)
                zn = "hyb_torso_front" if is_f else "hyb_torso_back"
                builder.add_quad(
                    ra[i], ra[j], rb[j], rb[i],
                    zone=zn,
                    uvs=[_tor_uv(v, is_f) for v in (ra[i], ra[j], rb[j], rb[i])],
                    is_skin=False,
                )
    else:
        cu0, cv0, cu1, cv1 = UV_GARMENT_COLLAR
        v_col_levels = (cv1 - 0.002, cv0 + 0.62 * (cv1 - cv0), cv0 + 0.40 * (cv1 - cv0), cv0 + 0.18 * (cv1 - cv0), cv0 + 0.001)
        for ring_idx, (ra, rb) in enumerate(((r_col_out, r_col_top), (r_col_top, r_col_roll), (r_col_roll, r_col_lip), (r_col_lip, r_col_in))):
            va_uv = v_col_levels[ring_idx]
            vb_uv = v_col_levels[ring_idx + 1]
            for i in range(16):
                j = (i + 1) % 16
                ui_uv = cu0 + (i / 16.0) * (cu1 - cu0)
                uj_uv = cu0 + ((i + 1) / 16.0) * (cu1 - cu0)
                builder.add_quad(
                    ra[i], ra[j], rb[j], rb[i],
                    zone="hyb_collar",
                    uvs=[(ui_uv, va_uv), (uj_uv, va_uv), (uj_uv, vb_uv), (ui_uv, vb_uv)],
                    is_skin=False,
                )

    portal_r = [
        rings[5][2], rings[5][3], rings[5][4], rings[5][5], rings[5][6],
        rings[6][6], rings[7][6], rings[7][5], rings[7][4], rings[7][3], rings[7][2], rings[6][2],
    ]
    portal_l = [
        rings[5][10], rings[5][11], rings[5][12], rings[5][13], rings[5][14],
        rings[6][14], rings[7][14], rings[7][13], rings[7][12], rings[7][11], rings[7][10], rings[6][10],
    ]

    for is_l, portal_ring in ((True, portal_l), (False, portal_r)):
        sd_tag = 1 if is_l else 2
        clav_b = BONE_INDEX["clavicle_L" if is_l else "clavicle_R"]
        uarm_b = BONE_INDEX["upper_arm_L" if is_l else "upper_arm_R"]
        sh_pos = rp.bone_heads[uarm_b].astype(np.float64)
        ax, up_v, fwd_z = _arm_ring_frame(rp.bone_dirs[uarm_b], is_l)
        is_plus_x = (not is_l)
        ang12 = _arm_ring_12_angles(is_plus_x)

        au0, av0, au1, av1 = UV_HYB_ARM_L if is_l else UV_HYB_ARM_R
        if is_long_sleeve:
            s_cuff_len = ul + ll * forearm_cuff_frac
            s_shirt_cuff = (s_cuff_len + ar * 0.22) if has_suit_shirt_cuff else s_cuff_len
        elif has_sleeves:
            s_cuff_len = max(ar * (0.85 if sleeve_mode == "cap" else 0.95), ul * s_cuff_frac)
            s_shirt_cuff = s_cuff_len
        else:
            s_cuff_len = ar * 0.40
            s_shirt_cuff = s_cuff_len
        u_sh = (au1 - (au1 - au0) * 0.08) if is_l else (au0 + (au1 - au0) * 0.08)
        u_span = (au1 - au0) * 0.78
        v_c_arm = 0.5 * (av0 + av1)
        iso_v = (av1 - av0) * 0.34 / max(1e-4, ar * 1.20)

        def _slv_uv(vid: int, u_override: Optional[float] = None) -> Tuple[float, float]:
            pt = np.asarray(builder.verts[vid], dtype=np.float64) - sh_pos
            if u_override is not None:
                u_pt = u_override
            else:
                d_al = max(-ar * 0.25, min(s_cuff_len, float(np.dot(pt, ax))))
                frac = max(0.0, min(1.0, (d_al + ar * 0.25) / max(1e-4, s_cuff_len + ar * 0.25)))
                u_pt = (u_sh - frac * u_span) if is_l else (u_sh + frac * u_span)
            v_up = float(np.dot(pt, up_v))
            v_pt = v_c_arm - v_up * iso_v
            return (
                max(au0 + 0.004, min(au1 - 0.004, float(u_pt))),
                max(av0 + 0.004, min(av1 - 0.004, float(v_pt))),
            )

        if not has_sleeves:
            # ── Pixar-grade Regular Valence-4 Equal-Width Buffer Ring + Rounded Tubular Armhole Binding ──
            # 1. `portal_ring -> r_arm_seam` (RED jersey body, width `w_rib`): isolates the 4 valence-5 corners
            #    away from the red/white UV seam AND balances Catmull-Clark stencil widths 1:1 (ZERO drift, ZERO corners!).
            # 2. `r_arm_seam -> r_arm_bev -> r_arm_roll -> r_arm_lip -> r_arm_in` (WHITE binding, width `w_rib` + `c_roll`):
            #    matches the white neck collar thickness 1:1 around the entire opening!
            p_pts = np.asarray([builder.verts[v] for v in portal_ring], dtype=np.float64)
            sx_o = -1.0 if is_l else 1.0
            out_x = np.array([sx_o, 0.0, 0.0], dtype=np.float64)
            a_roll = c_roll
            w_arm_band = w_rib

            # Step A: Compute smooth analytical outward surface normals & 360-deg opening-directed geodesic binormals!
            # Orienting `t_geo = cross(e_tan, n_loc)` toward the armhole center `sh_pos` makes the white binding wrap:
            #   - UPWARD (+Y) along the torso side wall under the armpit (`idx_p = 1, 2, 3`),
            #   - SMOOTHLY AT 45 deg (+X, +Y) around the lower pec corners (`idx_p = 0, 4`),
            #   - LATERALLY (+X, tangent to chest/shoulder) along front, top shoulder, and back (`idx_p = 5..11`)!
            n_locs: List[np.ndarray] = []
            t_bands_raw: List[np.ndarray] = []
            for idx_p, p_xyz in enumerate(p_pts):
                if idx_p == 8:
                    n_loc = np.array([sx_o * 0.24, 0.97, 0.0], dtype=np.float64)
                elif idx_p in (7, 9):
                    sgn_z = 1.0 if p_xyz[2] >= 0.0 else -1.0
                    n_loc = np.array([sx_o * 0.28, 0.86, sgn_z * 0.42], dtype=np.float64)
                elif idx_p in (6, 10):
                    sgn_z = 1.0 if p_xyz[2] >= 0.0 else -1.0
                    n_loc = np.array([sx_o * 0.34, 0.48, sgn_z * 0.81], dtype=np.float64)
                elif idx_p in (5, 11):
                    sgn_z = 1.0 if p_xyz[2] >= 0.0 else -1.0
                    n_loc = np.array([sx_o * 0.38, 0.04, sgn_z * 0.92], dtype=np.float64)
                elif idx_p in (0, 4):
                    sgn_z = 1.0 if p_xyz[2] >= 0.0 else -1.0
                    n_loc = np.array([sx_o * 0.56, -0.06, sgn_z * 0.82], dtype=np.float64)
                elif idx_p in (1, 3):
                    sgn_z = 1.0 if p_xyz[2] >= 0.0 else -1.0
                    n_loc = np.array([sx_o * 0.86, -0.08, sgn_z * 0.50], dtype=np.float64)
                else:
                    # Pure lateral ribcage wall normal at bottom armpit (`r5[4]`) -> orthogonal to upward `+Y` binding!
                    n_loc = np.array([sx_o * 0.99, -0.08, 0.0], dtype=np.float64)
                n_loc /= max(1e-4, float(np.linalg.norm(n_loc)))
                n_locs.append(n_loc)

                to_open = sh_pos - p_xyz
                e_tan = p_pts[(idx_p + 1) % 12] - p_pts[(idx_p - 1) % 12]
                e_tan /= max(1e-4, float(np.linalg.norm(e_tan)))
                t_geo = np.cross(e_tan, n_loc)
                tg_len = float(np.linalg.norm(t_geo))
                if tg_len > 1e-4:
                    t_geo /= tg_len
                    if float(np.dot(t_geo, to_open)) < 0.0:
                        t_geo = -t_geo
                else:
                    t_geo = to_open / max(1e-4, float(np.linalg.norm(to_open)))
                t_bands_raw.append(t_geo)

            # Step B: Construct the smooth C2 RED/WHITE seam loop `seam_pts` (`w_buf` along `t_bands_raw` from `portal_ring`),
            # then smooth tangentially to eliminate every polygonal corner while preserving exact 360-deg coverage!
            seam_pts = np.empty((12, 3), dtype=np.float64)
            for idx_p in range(12):
                is_underarm = (idx_p in (1, 2, 3))
                w_buf = w_arm_band * (0.46 if is_underarm else 0.88)
                seam_pts[idx_p] = p_pts[idx_p] + t_bands_raw[idx_p] * w_buf
            for _sm in range(2):
                nxt_s = seam_pts.copy()
                for idx_p in range(12):
                    alpha_s = 0.36 if idx_p in (0, 4, 6, 10) else (0.14 if idx_p in (1, 3, 5, 7, 9, 11) else 0.06)
                    avg_s = 0.5 * (seam_pts[(idx_p - 1) % 12] + seam_pts[(idx_p + 1) % 12])
                    d_sm = avg_s - seam_pts[idx_p]
                    d_sm = d_sm - float(np.dot(d_sm, n_locs[idx_p])) * n_locs[idx_p]
                    nxt_s[idx_p] = seam_pts[idx_p] + d_sm * alpha_s
                seam_pts = nxt_s

            r_arm_seam: List[int] = []
            r_arm_bev: List[int] = []
            r_arm_roll: List[int] = []
            r_arm_lip: List[int] = []
            r_arm_in: List[int] = []
            for idx_p in range(12):
                is_top_strap = (idx_p in (6, 7, 8, 9, 10))
                is_underarm = (idx_p in (1, 2, 3))
                w_clav = 0.34 if is_top_strap else (0.24 if is_underarm else 0.16)
                w_v = {BONE_INDEX["spine_chest"]: 1.0 - w_clav, clav_b: w_clav}

                p_s = seam_pts[idx_p]
                n_loc = n_locs[idx_p]
                to_open = sh_pos - p_s
                # Recompute exact geodesic binormal orthogonal to the SMOOTHED `seam_pts` loop & oriented toward `sh_pos`!
                e_tan_s = seam_pts[(idx_p + 1) % 12] - seam_pts[(idx_p - 1) % 12]
                e_tan_s /= max(1e-4, float(np.linalg.norm(e_tan_s)))
                t_geo = np.cross(e_tan_s, n_loc)
                tg_len = float(np.linalg.norm(t_geo))
                if tg_len > 1e-4:
                    t_geo /= tg_len
                    if float(np.dot(t_geo, to_open)) < 0.0:
                        t_geo = -t_geo
                else:
                    t_geo = to_open / max(1e-4, float(np.linalg.norm(to_open)))
                t_band = t_geo
                n_perp = n_loc - float(np.dot(n_loc, t_band)) * t_band
                np_len = float(np.linalg.norm(n_perp))
                n_perp = (n_perp / np_len) if np_len > 1e-4 else n_loc

                # Full 1:1 physical white width `w_arm_band` ALL 360 DEG around armhole (front, shoulder, back, AND underarm!)
                w_loc = w_arm_band * (0.94 if is_underarm else 1.00)
                p_b = p_s + t_band * w_loc + n_perp * crown_lift
                p_r = p_b + t_band * (a_roll * 0.707) - n_perp * (a_roll * 0.293)
                p_l = p_b + t_band * (a_roll * 0.966) - n_perp * (a_roll * 1.259)
                p_i = p_b + t_band * (a_roll * 0.259) - n_perp * (a_roll * 1.966)
                r_arm_seam.append(_add_gvert(p_s, dict(w_v), 0.82, 1.00, 0, False, 0.0))
                r_arm_bev.append(_add_gvert(p_b, dict(w_v), 0.84, 1.00, 0, False, 0.0))
                r_arm_roll.append(_add_gvert(p_r, dict(w_v), 0.86, 0.98, 0, True, 0.0))
                r_arm_lip.append(_add_gvert(p_l, dict(w_v), 0.88, 0.94, 0, True, 0.0))
                r_arm_in.append(_add_gvert(p_i, dict(w_v), 0.90, 0.82, 0, True, 0.0))

            # Bridge `portal_ring -> r_arm_seam` with RED torso UVs (equal-width buffer eliminating all corners & drift!)
            for i in range(12):
                j = (i + 1) % 12
                z_mid = 0.5 * (float(builder.verts[portal_ring[i]][2]) + float(builder.verts[portal_ring[j]][2]))
                is_f_arm = (z_mid >= 0.0)
                zn_arm = "hyb_torso_front" if is_f_arm else "hyb_torso_back"
                builder.add_quad(
                    portal_ring[i], portal_ring[j], r_arm_seam[j], r_arm_seam[i],
                    zone=zn_arm,
                    uvs=[_tor_uv(v, is_f_arm) for v in (portal_ring[i], portal_ring[j], r_arm_seam[j], r_arm_seam[i])],
                    is_skin=False,
                )

            u_trim_se = (au1 - (au1 - au0) * 0.085) if is_l else (au0 + (au1 - au0) * 0.085)
            u_trim_cr = (au1 - (au1 - au0) * 0.060) if is_l else (au0 + (au1 - au0) * 0.060)
            u_trim_rl = (au1 - (au1 - au0) * 0.038) if is_l else (au0 + (au1 - au0) * 0.038)
            u_trim_in = (au1 - (au1 - au0) * 0.015) if is_l else (au0 + (au1 - au0) * 0.015)
            for (ra, rb), (ua_o, ub_o) in zip(
                ((r_arm_seam, r_arm_bev), (r_arm_bev, r_arm_roll), (r_arm_roll, r_arm_lip), (r_arm_lip, r_arm_in)),
                ((u_trim_se, u_trim_cr), (u_trim_cr, u_trim_rl), (u_trim_rl, u_trim_in), (u_trim_in, u_trim_in)),
            ):
                for i in range(12):
                    j = (i + 1) % 12
                    builder.add_quad(
                        ra[i], ra[j], rb[j], rb[i],
                        zone="hyb_arm",
                        uvs=[_slv_uv(ra[i], ua_o), _slv_uv(ra[j], ua_o), _slv_uv(rb[j], ub_o), _slv_uv(rb[i], ub_o)],
                        is_skin=False,
                    )
            continue

        portal_pts = np.asarray([builder.verts[v] for v in portal_ring], dtype=np.float64)
        max_p_proj = max(float(np.dot(pt - sh_pos, ax)) for pt in portal_pts)
        if is_long_sleeve:
            d_s0 = max(ul * 0.22, min(ul * 0.36, max_p_proj + ar * 0.24))
            rt0_u, rb0_u, rz0_u = _eval_layered_long_sleeve_radii(0.0, shirt_style, is_full_wrist=is_full_wrist)
            rt0, rb0, rz0 = ar * rt0_u, ar * rb0_u, ar * rz0_u
        else:
            d_s0 = max(ul * 0.20, min(s_cuff_len * 0.62, max_p_proj + ar * 0.24))
            d_s1 = 0.50 * (d_s0 + s_cuff_len)
            rt0, rb0, rz0 = ar * 1.095, ar * 1.052, ar * 1.072
            rt1, rb1, rz1 = ar * 1.075, ar * 1.040, ar * 1.055
            rtc, rbc, rzc = ar * 1.058, ar * 1.032, ar * 1.044

        c_s0 = sh_pos + ax * d_s0
        s0_pts = [
            c_s0 + up_v * (ku * (rt0 if ku >= 0.0 else rb0)) + fwd_z * (kz * rz0)
            for (ku, kz) in ang12
        ]

        ring_br1: List[int] = []
        ring_br2: List[int] = []
        for idx_p, (p_xyz, t_xyz) in enumerate(zip(portal_pts, s0_pts)):
            chord = t_xyz - p_xyz
            ch_len = max(1e-4, float(np.linalg.norm(chord)))
            ty_m0 = -0.06 if idx_p in (1, 2, 3) else (0.0 if idx_p in (0, 4) else (-0.17 if idx_p in (7, 8, 9) else (-0.09 if idx_p in (6, 10) else 0.0)))
            m0 = np.array([math.copysign(0.65, float(ax[0])), ty_m0, 0.0], dtype=np.float64)
            m0 /= max(1e-5, float(np.linalg.norm(m0)))
            m0 *= ch_len * 0.85
            m1 = ax * (ch_len * 0.90)

            def _herm(u_h: float) -> np.ndarray:
                u2 = u_h * u_h
                u3 = u2 * u_h
                return (2 * u3 - 3 * u2 + 1) * p_xyz + (u3 - 2 * u2 + u_h) * m0 + (-2 * u3 + 3 * u2) * t_xyz + (u3 - u2) * m1

            is_pit = idx_p in (0, 1, 2, 3, 4)
            teth_b1 = 0.26 if is_pit else 0.72
            teth_b2 = 0.34 if is_pit else 0.70
            grav_b = 0.14 if is_pit else 0.04
            ring_br1.append(_add_gvert(_herm(0.36), {BONE_INDEX["spine_chest"]: 0.40, clav_b: 0.34, uarm_b: 0.26}, teth_b1, 1.0, sd_tag, False, grav_b))
            ring_br2.append(_add_gvert(_herm(0.70), {BONE_INDEX["spine_chest"]: 0.14, clav_b: 0.24, uarm_b: 0.62}, teth_b2, 1.0, sd_tag, False, grav_b))

        for ra, rb in ((portal_ring, ring_br1), (ring_br1, ring_br2)):
            for i in range(12):
                j = (i + 1) % 12
                builder.add_quad(
                    ra[i], ra[j], rb[j], rb[i],
                    zone="hyb_arm",
                    uvs=[_slv_uv(v) for v in (ra[i], ra[j], rb[j], rb[i])],
                    is_skin=False,
                )

        larm_b = BONE_INDEX["lower_arm_L" if is_l else "lower_arm_R"]
        twist_b = BONE_INDEX["forearm_twist_L" if is_l else "forearm_twist_R"]
        arm_low_zone = "arm_L_lower" if is_l else "arm_R_lower"

        def _fore_mix_g(s_f: float) -> Dict[int, float]:
            sc = max(0.0, min(1.0, float(s_f)))
            wt = 0.45 * sc + 0.55 * (sc * sc * (3.0 - 2.0 * sc))
            return {larm_b: 1.0 - wt, twist_b: wt}

        if is_long_sleeve:
            # Reserve [0.88..1.00] of `u_span` strictly for the peeking white dress-shirt cuff on full-length SUIT!
            u_jkt_span = u_span * (0.86 if has_suit_shirt_cuff else 1.00)
            u_jkt_edge = (u_sh - u_jkt_span) if is_l else (u_sh + u_jkt_span)
            u_jkt_in = (u_sh - u_jkt_span * 0.94) if is_l else (u_sh + u_jkt_span * 0.94)
            u_sc_base = (u_sh - u_span * 0.90) if is_l else (u_sh + u_span * 0.90)
            u_sc_edge = (u_sh - u_span * 0.985) if is_l else (u_sh + u_span * 0.985)

            def _long_slv_uv(vid: int, u_ov: Optional[float]) -> Tuple[float, float]:
                if u_ov is not None:
                    return _slv_uv(vid, u_override=u_ov)
                pt = np.asarray(builder.verts[vid], dtype=np.float64) - sh_pos
                d_al = max(-ar * 0.25, min(s_cuff_len, float(np.dot(pt, ax))))
                frac = max(0.0, min(1.0, (d_al + ar * 0.25) / max(1e-4, s_cuff_len + ar * 0.25)))
                u_pt = (u_sh - frac * u_jkt_span) if is_l else (u_sh + frac * u_jkt_span)
                return _slv_uv(vid, u_override=float(u_pt))

            # Normalize radial taper against full wrist length so `three_quarter` & `rolled` sleeves keep their
            # exact anatomical mid-forearm diameter (never over-tapering down to wrist width at mid-forearm!)
            s_wrist_ref = (ul + ll * 0.928) if is_suit else (ul + ll * 0.968)
            s_span_ref = max(1e-4, s_wrist_ref - d_s0)

            def _ls_rad(d_pos: float) -> Tuple[float, float, float]:
                rt_u, rb_u, rz_u = _eval_layered_long_sleeve_radii(
                    (d_pos - d_s0) / s_span_ref, shirt_style, is_full_wrist=is_full_wrist,
                )
                return ar * rt_u, ar * rb_u, ar * rz_u

            # Smooth, positive-Jacobian elbow weight spread across `[0.80*ul .. ul+0.24*ll]` so 110 deg elbow bends
            # (`Hips`, `Thinking`, `Crossed`, `Waving`) curve cleanly without inner-elbow cloth self-intersection!
            d_u1 = min(ul * 0.52, max(d_s0 + ul * 0.14, ul * 0.46))
            d_u2 = min(ul * 0.72, max(d_u1 + ul * 0.14, ul * 0.66))
            d_e0 = ul * 0.80
            d_e1 = ul * 0.90
            d_f1 = ul + ll * 0.10
            d_f2 = ul + ll * 0.24
            r_roll = ar * 0.036
            rtc_l, rbc_l, rzc_l = _ls_rad(s_cuff_len)
            if is_rolled_cuff:
                # Subtle double-thickness folded cuff band on rolled sleeves (+0.048*ar outer ease)
                rtc_l += ar * 0.048
                rbc_l += ar * 0.048
                rzc_l += ar * 0.044
            w_cuff = _fore_mix_g(min(1.0, (s_cuff_len - ul) / max(1e-4, ll)))

            long_stations = [
                (c_s0,                        *(_ls_rad(d_s0)),       {uarm_b: 0.88, clav_b: 0.12},                  0.66, 0.04, 1.00, False, None,       False),
                (sh_pos + ax * d_u1,          *(_ls_rad(d_u1)),       {uarm_b: 1.00},                                0.68, 0.05, 1.00, False, None,       False),
                (sh_pos + ax * d_u2,          *(_ls_rad(d_u2)),       {uarm_b: 1.00},                                0.70, 0.05, 1.00, False, None,       False),
                (sh_pos + ax * d_e0,          *(_ls_rad(d_e0)),       {uarm_b: 0.88, larm_b: 0.12},                  0.74, 0.04, 1.00, False, None,       False),
                (sh_pos + ax * d_e1,          *(_ls_rad(d_e1)),       {uarm_b: 0.70, larm_b: 0.30},                  0.76, 0.04, 1.00, False, None,       True),
                (sh_pos + ax * ul,            *(_ls_rad(ul)),         {uarm_b: 0.50, larm_b: 0.50},                  0.78, 0.04, 1.00, False, None,       True),
                (sh_pos + ax * d_f1,          *(_ls_rad(d_f1)),       {uarm_b: 0.28, larm_b: 0.72},                  0.80, 0.04, 1.00, False, None,       True),
                (sh_pos + ax * d_f2,          *(_ls_rad(d_f2)),       {uarm_b: 0.08, larm_b: 0.82, twist_b: 0.10},   0.82, 0.04, 1.00, False, None,       True),
            ]
            if is_full_wrist:
                d_f3 = ul + ll * 0.46
                d_f4 = ul + ll * 0.68
                d_pre_cuff = max(d_f4 + ar * 0.30, s_cuff_len - ar * 0.22)
                long_stations.extend([
                    (sh_pos + ax * d_f3,          *(_ls_rad(d_f3)),       _fore_mix_g(0.46),                             0.84, 0.04, 1.00, False, None,       True),
                    (sh_pos + ax * d_f4,          *(_ls_rad(d_f4)),       _fore_mix_g(0.68),                             0.86, 0.04, 1.00, False, None,       True),
                    (sh_pos + ax * d_pre_cuff,    *(_ls_rad(d_pre_cuff)), _fore_mix_g((d_pre_cuff - ul) / max(1e-4, ll)), 0.88, 0.04, 1.00, False, None,      True),
                ])
            elif is_rolled_cuff:
                d_roll_base = max(d_f2 + ar * 0.22, s_cuff_len - ar * 0.40)
                d_f3 = 0.50 * (d_f2 + d_roll_base)
                d_roll_mid = 0.50 * (d_roll_base + s_cuff_len)
                rm_rt, rm_rb, rm_rz = _ls_rad(d_roll_mid)
                long_stations.extend([
                    (sh_pos + ax * d_f3,          *(_ls_rad(d_f3)),        _fore_mix_g((d_f3 - ul) / max(1e-4, ll)),        0.84, 0.04, 1.00, False, None, True),
                    (sh_pos + ax * d_roll_base,   *(_ls_rad(d_roll_base)), _fore_mix_g((d_roll_base - ul) / max(1e-4, ll)), 0.86, 0.04, 0.96, False, None, True),
                    (sh_pos + ax * d_roll_mid,    rm_rt + ar * 0.046, rm_rb + ar * 0.046, rm_rz + ar * 0.042,
                     _fore_mix_g((d_roll_mid - ul) / max(1e-4, ll)), 0.88, 0.03, 1.00, False, None, True),
                ])
            else:  # three_quarter
                d_pre_cuff = max(d_f2 + ar * 0.24, s_cuff_len - ar * 0.22)
                d_f3 = 0.50 * (d_f2 + d_pre_cuff)
                long_stations.extend([
                    (sh_pos + ax * d_f3,          *(_ls_rad(d_f3)),       _fore_mix_g((d_f3 - ul) / max(1e-4, ll)),       0.84, 0.04, 1.00, False, None, True),
                    (sh_pos + ax * d_pre_cuff,    *(_ls_rad(d_pre_cuff)), _fore_mix_g((d_pre_cuff - ul) / max(1e-4, ll)), 0.88, 0.04, 1.00, False, None, True),
                ])

            long_stations.extend([
                (sh_pos + ax * s_cuff_len,    rtc_l, rbc_l, rzc_l,    w_cuff,                                        0.90, 0.03, 0.99, False, u_jkt_edge, True),
                (sh_pos + ax * (s_cuff_len + r_roll * 0.707), rtc_l - r_roll * 0.293, rbc_l - r_roll * 0.293, rzc_l - r_roll * 0.293, w_cuff, 0.92, 0.02, 0.96, False, u_jkt_edge, True),
                (sh_pos + ax * (s_cuff_len + r_roll * 1.000), rtc_l - r_roll * 1.000, rbc_l - r_roll * 1.000, rzc_l - r_roll * 1.000, w_cuff, 0.94, 0.01, 0.88, True,  u_jkt_in,   True),
                (sh_pos + ax * (s_cuff_len + r_roll * 0.500), rtc_l - r_roll * 1.800, rbc_l - r_roll * 1.800, rzc_l - r_roll * 1.800, w_cuff, 0.95, 0.00, 0.78, True,  u_jkt_in,   True),
            ])
            if has_suit_shirt_cuff:
                # Authentic tailored dress-shirt cuff fitted directly to the oval bare wrist (`0.589*ar x 0.378*ar`)
                # with a crisp tailored ease gap (`0.678*ar x 0.518*ar` — noticeably wider than the wrist yet distinctly
                # narrower than the outer `0.785*ar x 0.730*ar` suit sleeve hem!), emerging from a shadowed jacket interior!
                # Phase 117: Tailored dress-shirt cuff synced to the slender oval bare wrist (`0.505*ar x 0.370*ar`)
                rt_sc = ar * 0.618
                rb_sc = ar * 0.618
                rz_sc = ar * 0.468
                r_sr = ar * 0.022
                w_sc = _fore_mix_g(min(1.0, (s_shirt_cuff - ul) / max(1e-4, ll)))
                long_stations.extend([
                    # Deep dark suit-sleeve inner lining turning radially inward behind the jacket cuff (100% dark navy!)
                    (sh_pos + ax * (s_cuff_len - ar * 0.200),        rtc_l - r_roll * 2.10, rbc_l - r_roll * 2.10, rzc_l - r_roll * 2.10, w_cuff, 0.96, 0.00, 0.56, True,  u_jkt_in,  True),
                    (sh_pos + ax * (s_cuff_len - ar * 0.210),        rt_sc, rb_sc, rz_sc, w_sc, 0.97, 0.00, 0.44, True,  u_jkt_in,  True),
                    # Pure constant-radius straight white dress-shirt cuff emerging cleanly from deep inside the dark suit sleeve
                    # (ZERO radial flange, ZERO extra white ring/circle beneath the suit sleeve hem!)
                    (sh_pos + ax * (s_cuff_len - ar * 0.130),        rt_sc, rb_sc, rz_sc, w_sc, 0.96, 0.00, 0.76, True,  u_sc_base, True),
                    (sh_pos + ax * (s_cuff_len - ar * 0.035),        rt_sc, rb_sc, rz_sc, w_sc, 0.96, 0.00, 0.92, True,  u_sc_base, True),
                    (sh_pos + ax * (s_cuff_len + ar * 0.045),        rt_sc, rb_sc, rz_sc, w_sc, 0.95, 0.00, 0.98, False, u_sc_base, True),
                    (sh_pos + ax * s_shirt_cuff,                     rt_sc, rb_sc, rz_sc, w_sc, 0.95, 0.00, 1.00, False, u_sc_edge, True),
                    (sh_pos + ax * (s_shirt_cuff + r_sr * 0.707),    rt_sc - r_sr * 0.293, rb_sc - r_sr * 0.293, rz_sc - r_sr * 0.293, w_sc, 0.96, 0.00, 0.97, False, u_sc_edge, True),
                    (sh_pos + ax * (s_shirt_cuff + r_sr * 1.000),    rt_sc - r_sr * 1.000, rb_sc - r_sr * 1.000, rz_sc - r_sr * 1.000, w_sc, 0.96, 0.00, 0.88, True,  u_sc_edge, True),
                    (sh_pos + ax * (s_shirt_cuff - ar * 0.105),      rt_sc - r_sr * 1.650, rb_sc - r_sr * 1.650, rz_sc - r_sr * 1.650, w_sc, 0.97, 0.00, 0.74, True,  u_sc_edge, True),
                ])
            else:
                long_stations.append(
                    (sh_pos + ax * (s_cuff_len - ar * 0.145), rtc_l - r_roll * 2.050, rbc_l - r_roll * 2.050, rzc_l - r_roll * 2.050, w_cuff, 0.96, 0.00, 0.68, True, u_jkt_in, True)
                )

            prev_slv = ring_br2
            prev_u_ov: Optional[float] = None
            def _asym_slv_weights(w_base: Dict[int, float], kz_val: float) -> Dict[int, float]:
                if (uarm_b not in w_base) or (larm_b not in w_base):
                    return dict(w_base)
                w_u0 = float(w_base[uarm_b])
                w_l0 = float(w_base[larm_b])
                w_pair = w_u0 + w_l0
                if w_pair <= 1e-5:
                    return dict(w_base)
                frac_l = w_l0 / w_pair
                u_in_e = max(0.0, min(1.0, (kz_val + 0.20) / 0.75))
                t_in_e = u_in_e * u_in_e * (3.0 - 2.0 * u_in_e)
                if frac_l < 0.499:
                    u_k = (0.50 - frac_l) / 0.50
                    frac_in = 0.50 * (max(0.0, 1.0 - min(1.0, u_k * 1.18)) ** 1.12)
                elif frac_l > 0.501:
                    u_k = (frac_l - 0.50) / 0.50
                    frac_in = 1.0 - 0.50 * (max(0.0, 1.0 - min(1.0, u_k * 1.18)) ** 1.12)
                else:
                    frac_in = 0.50
                frac_eff = (1.0 - t_in_e) * frac_l + t_in_e * frac_in
                out_w = {k: v for k, v in w_base.items() if k != uarm_b and k != larm_b}
                if w_pair * (1.0 - frac_eff) > 1e-4:
                    out_w[uarm_b] = w_pair * (1.0 - frac_eff)
                if w_pair * frac_eff > 1e-4:
                    out_w[larm_b] = w_pair * frac_eff
                return out_w

            elb_pt_g = sh_pos + ax * ul
            for c_pt, rt_s, rb_s, rz_s, w_st, teth_s, grav_s, ao_s, is_lin, u_ov, is_low_z in long_stations:
                s_fa_g = float(np.dot(c_pt - elb_pt_g, ax))
                u_pr_g = max(0.0, min(1.0, s_fa_g / max(1e-4, 0.88 * ll)))
                p_pr_g = u_pr_g * u_pr_g * (3.0 - 2.0 * u_pr_g)
                _, up_sg, fwd_sg = _forearm_pronation_frame(ax, is_l, p_pr_g)
                ring_s = [
                    _add_gvert(
                        c_pt + up_sg * (ku * (rt_s if ku >= 0.0 else rb_s)) + fwd_sg * (kz * rz_s),
                        _asym_slv_weights(w_st, kz),
                        teth_s,
                        ao_s,
                        sd_tag,
                        is_lin,
                        grav_s * (1.15 if ku < -0.2 else (0.55 if ku > 0.3 else 0.85)),
                    )
                    for (ku, kz) in ang12
                ]
                zn_s = arm_low_zone if is_low_z else "hyb_arm"
                u_a_ov = u_sc_base if (has_suit_shirt_cuff and u_ov == u_sc_base and prev_u_ov == u_jkt_in) else prev_u_ov
                for i in range(12):
                    j = (i + 1) % 12
                    builder.add_quad(
                        prev_slv[i], prev_slv[j], ring_s[j], ring_s[i],
                        zone=zn_s,
                        uvs=[
                            _long_slv_uv(prev_slv[i], u_a_ov),
                            _long_slv_uv(prev_slv[j], u_a_ov),
                            _long_slv_uv(ring_s[j], u_ov),
                            _long_slv_uv(ring_s[i], u_ov),
                        ],
                        is_skin=False,
                    )
                prev_slv = ring_s
                prev_u_ov = u_ov
        else:
            u_cuff_edge = (u_sh - u_span) if is_l else (u_sh + u_span)
            u_cuff_in = (u_sh - u_span * 0.92) if is_l else (u_sh + u_span * 0.92)

            # True C1-tangent 5-point circular-arc rolled cotton sleeve hem (0 -> 45 -> 90 -> 150 -> 180 deg, r_roll = 0.038*ar):
            # Strictly <= 45 deg per Level-0 step -> <= 22 deg after subdivision (zero sharp cuff edge or normal flip!)
            r_roll = ar * 0.038
            d_s2 = 0.50 * (d_s1 + s_cuff_len)
            rt2, rb2, rz2 = 0.5 * (rt1 + rtc), 0.5 * (rb1 + rbc), 0.5 * (rz1 + rzc)
            sleeve_stations = [
                (c_s0,                                        rt0, rb0, rz0, {uarm_b: 0.88, clav_b: 0.12}, 0.58, 0.08, 1.00, False, None),
                (sh_pos + ax * d_s1,                          rt1, rb1, rz1, {uarm_b: 1.00},               0.56, 0.12, 1.00, False, None),
                (sh_pos + ax * d_s2,                          rt2, rb2, rz2, {uarm_b: 1.00},               0.56, 0.14, 1.00, False, None),
                (sh_pos + ax * s_cuff_len,                    rtc, rbc, rzc, {uarm_b: 1.00},               0.58, 0.14, 0.99, False, u_cuff_edge),
                (sh_pos + ax * (s_cuff_len + r_roll * 0.707), rtc - r_roll * 0.293, rbc - r_roll * 0.293, rzc - r_roll * 0.293, {uarm_b: 1.00}, 0.62, 0.12, 0.96, False, u_cuff_edge),
                (sh_pos + ax * (s_cuff_len + r_roll * 1.000), rtc - r_roll * 1.000, rbc - r_roll * 1.000, rzc - r_roll * 1.000, {uarm_b: 1.00}, 0.66, 0.08, 0.88, True,  u_cuff_in),
                (sh_pos + ax * (s_cuff_len + r_roll * 0.500), rtc - r_roll * 1.866, rbc - r_roll * 1.866, rzc - r_roll * 1.866, {uarm_b: 1.00}, 0.70, 0.06, 0.78, True,  u_cuff_in),
                (sh_pos + ax * (s_cuff_len - ar * 0.155),     rtc - r_roll * 2.050, rbc - r_roll * 2.050, rzc - r_roll * 2.050, {uarm_b: 1.00}, 0.76, 0.04, 0.68, True,  u_cuff_in),
            ]

            prev_slv = ring_br2
            for c_pt, rt_s, rb_s, rz_s, w_st, teth_s, grav_s, ao_s, is_lin, u_ov in sleeve_stations:
                ring_s = [
                    _add_gvert(
                        c_pt + up_v * (ku * (rt_s if ku >= 0.0 else rb_s)) + fwd_z * (kz * rz_s),
                        dict(w_st),
                        teth_s,
                        ao_s,
                        sd_tag,
                        is_lin,
                        grav_s * (1.25 if ku < -0.2 else (0.45 if ku > 0.3 else 0.85)),
                    )
                    for (ku, kz) in ang12
                ]
                for i in range(12):
                    j = (i + 1) % 12
                    builder.add_quad(
                        prev_slv[i], prev_slv[j], ring_s[j], ring_s[i],
                        zone="hyb_arm",
                        uvs=[_slv_uv(v, u_override=u_ov) for v in (prev_slv[i], prev_slv[j], ring_s[j], ring_s[i])],
                        is_skin=False,
                    )
                prev_slv = ring_s

    sub = builder
    cur_reg = list(v_region_l)
    cur_lin = list(v_lining_l)
    cur_grv = list(v_grav_l)

    for _ in range(max(0, min(3, int(subdiv_levels)))):
        n_v_old = len(sub.verts)
        nxt_reg: List[int] = []
        nxt_lin: List[bool] = []
        nxt_grv: List[float] = []
        seen_e: Dict[Tuple[int, int], int] = {}
        edge_order: List[Tuple[int, int]] = []
        for q in sub.quads:
            r_vals = [cur_reg[v] for v in q]
            nxt_reg.append(max(r_vals))
            nxt_lin.append(all(cur_lin[v] for v in q))
            nxt_grv.append(sum(cur_grv[v] for v in q) * 0.25)
            for k in range(4):
                a, b = q[k], q[(k + 1) % 4]
                ek = (a, b) if a < b else (b, a)
                if ek not in seen_e:
                    seen_e[ek] = len(edge_order)
                    edge_order.append(ek)
        for a, b in edge_order:
            nxt_reg.append(max(cur_reg[a], cur_reg[b]))
            nxt_lin.append(cur_lin[a] and cur_lin[b])
            nxt_grv.append(0.5 * (cur_grv[a] + cur_grv[b]))
        for vi in range(n_v_old):
            nxt_reg.append(cur_reg[vi])
            nxt_lin.append(cur_lin[vi])
            nxt_grv.append(cur_grv[vi])

        sub = _subdivide_catmull_clark(sub)
        cur_reg, cur_lin, cur_grv = nxt_reg, nxt_lin, nxt_grv

    for fi, zn in enumerate(sub.quad_zones):
        if zn in ("hyb_torso_front", "hyb_torso_back"):
            is_f_q = (zn == "hyb_torso_front")
            u0_b, v0_b, u1_b, v1_b = (uf0, vf0, uf1, vf1) if is_f_q else (ub0, vb0, ub1, vb1)
            uc_b, vc_b = (u_fc, v_fc) if is_f_q else (u_bc, v_bc)
            sx_b = 1.0 if is_f_q else -1.0
            new_uvs = []
            for sv_i in sub.quads[fi]:
                vx, vy, _ = sub.verts[sv_i]
                vy_uv = min(th * (0.514 if is_tailored_torso else 0.494), vy)
                u_p = max(u0_b - 0.02, min(u1_b + 0.02, uc_b + sx_b * (vx / tor_uv_ref) * (u1_b - u0_b) * tor_uv_span))
                v_p = max(v0_b - 0.02, min(v1_b + 0.02, vc_b - (vy_uv / tor_uv_ref) * (v1_b - v0_b) * tor_uv_span))
                new_uvs.append((float(u_p), float(v_p)))
            sub.quad_uvs[fi] = new_uvs

    # Enforce exact L/R mirror-symmetric quad triangulation across `x = 0`:
    # Rotating vertex order by 1 step `(b, c, d, a)` on the `+X` half mirrors the smooth `-X` split diagonal
    # onto the `+X` (pocket) side 1:1 while preserving exact outward winding and per-corner UVs!
    for fi in range(len(sub.quads)):
        q = sub.quads[fi]
        cx_q = 0.25 * (sub.verts[q[0]][0] + sub.verts[q[1]][0] + sub.verts[q[2]][0] + sub.verts[q[3]][0])
        if cx_q > 1e-4:
            sub.quads[fi] = (q[1], q[2], q[3], q[0])
            uq = sub.quad_uvs[fi]
            sub.quad_uvs[fi] = [uq[1], uq[2], uq[3], uq[0]]

    mesh = _compile_quad_manifold_data(sub, rp, subdiv_levels=0)
    # Scale structural edge compliance smoothly for quasi-static cotton drape (prevents stiff Gauss-Seidel buckling!)
    mesh.edge_compliance = np.maximum(0.08, mesh.edge_compliance * 24.0).astype(np.float32)

    region_tag = np.asarray(cur_reg, dtype=np.int8)
    is_lining = np.asarray(cur_lin, dtype=bool)
    gravity_w = np.asarray(cur_grv, dtype=np.float32)

    sleeve_end_dist = (
        (ul + ll * forearm_cuff_frac + (ar * 0.22 if has_suit_shirt_cuff else 0.0))
        if is_long_sleeve
        else (max(ar * (0.85 if sleeve_mode == "cap" else 0.95), ul * s_cuff_frac) if has_sleeves else 0.0)
    )
    h_ids, h_wts = _solve_harmonic_cloth_weights(
        mesh.sim_verts, mesh.sim_quads, mesh.bone_ids, mesh.bone_weights,
        region_tag, body, axilla_y_g, has_sleeves, is_long_sleeve=is_long_sleeve, n_iters=200,
    )
    mesh.bone_ids = h_ids
    mesh.bone_weights = h_wts

    bind_body_tri, bind_bary, bind_min_clear, bind_nbr_tris = _bind_cloth_to_body_surface(
        mesh.sim_verts, region_tag, is_lining, body, s_cuff_frac, has_sleeves,
        sleeve_end_dist=sleeve_end_dist,
    )

    bv0 = body.mesh.sim_verts
    bn0 = body.mesh.sim_normals
    bt0 = body.mesh.sim_tris
    va0 = bt0[bind_body_tri, 0]
    vb0 = bt0[bind_body_tri, 1]
    vc0 = bt0[bind_body_tri, 2]
    b_p0 = (
        bind_bary[:, 0:1] * bv0[va0]
        + bind_bary[:, 1:2] * bv0[vb0]
        + bind_bary[:, 2:3] * bv0[vc0]
    )
    b_n0 = (
        bind_bary[:, 0:1] * bn0[va0]
        + bind_bary[:, 1:2] * bn0[vb0]
        + bind_bary[:, 2:3] * bn0[vc0]
    )
    b_n0 /= np.maximum(1e-6, np.linalg.norm(b_n0, axis=1, keepdims=True))
    s_d0 = np.einsum("ij,ij->i", mesh.sim_verts - b_p0, b_n0)
    deficit = np.maximum(0.0, bind_min_clear - s_d0)
    # Keep outer collar rib (`r_col_top`) strictly >= 2*c_roll outside bare chest/neck so rolled inner lip never collapses!
    if float(np.max(deficit)) > 1e-5:
        deficit = np.where(is_lining, np.minimum(deficit, ar * 0.015), deficit)
    if float(np.max(deficit)) > 1e-5:
        mesh.sim_verts = (mesh.sim_verts + b_n0 * deficit[:, None]).astype(np.float32)
        d_vec_e = mesh.sim_verts[mesh.edge_pairs[:, 0]] - mesh.sim_verts[mesh.edge_pairs[:, 1]]
        mesh.edge_rest_len = np.linalg.norm(d_vec_e, axis=1).astype(np.float32)

    bend_pairs, bend_rest_len, bend_compliance = _extract_quad_bending_edges(
        mesh.sim_quads, mesh.sim_verts, mesh.tether_stiffness,
    )
    if is_long_sleeve:
        # Inside the full-sleeve circular-arc elbow bend zone (`s in [ul - 1.8*ar .. ul + 1.8*ar]`), inner-crook axial
        # edges naturally compress to ~40% of straight rest length during 90-125 deg bends. Relax XPBD stretch & bending
        # compliance smoothly across the elbow arc (while keeping high kinematic tether) so straight-arm rest lengths
        # NEVER buckle the concentric Bishop-frame circular-arc elbow into an inverted hollow crease!
        sh_lv = rp.bone_heads[BONE_INDEX["upper_arm_L"]]
        ax_lv = rp.bone_dirs[BONE_INDEX["upper_arm_L"]]
        sh_rv = rp.bone_heads[BONE_INDEX["upper_arm_R"]]
        ax_rv = rp.bone_dirs[BONE_INDEX["upper_arm_R"]]
        s_all_v = np.zeros(len(mesh.sim_verts), dtype=np.float32)
        m_reg1 = (region_tag == 1)
        m_reg2 = (region_tag == 2)
        if np.any(m_reg1):
            s_all_v[m_reg1] = ((mesh.sim_verts[m_reg1] - sh_lv[None, :]) @ ax_lv).astype(np.float32)
        if np.any(m_reg2):
            s_all_v[m_reg2] = ((mesh.sim_verts[m_reg2] - sh_rv[None, :]) @ ax_rv).astype(np.float32)
        elb_zone_v = (m_reg1 | m_reg2) & (np.abs(s_all_v - ul) <= ar * 1.90)
        if np.any(elb_zone_v):
            u_ez = np.clip(1.0 - np.abs(s_all_v - ul) / max(1e-4, ar * 1.90), 0.0, 1.0)
            w_ez = (u_ez * u_ez * (3.0 - 2.0 * u_ez)) * (m_reg1 | m_reg2).astype(np.float32)
            # Lift tether smoothly toward 0.96 across the analytical elbow arc so XPBD preserves concentric circular-arc shape
            mesh.tether_stiffness = np.maximum(mesh.tether_stiffness, 0.78 + 0.20 * w_ez).astype(np.float32)
            e_w = np.maximum(w_ez[mesh.edge_pairs[:, 0]], w_ez[mesh.edge_pairs[:, 1]])
            mesh.edge_compliance = (mesh.edge_compliance + 18.0 * (e_w * e_w)).astype(np.float32)
            if len(bend_pairs) > 0:
                b_w = np.maximum(w_ez[bend_pairs[:, 0]], w_ez[bend_pairs[:, 1]])
                bend_compliance = (bend_compliance + 28.0 * (b_w * b_w)).astype(np.float32)

    n_q = len(sub.quad_zones)
    tri_mask_torso = np.zeros(n_q * 2, dtype=bool)
    tri_mask_larm_low = np.zeros(n_q * 2, dtype=bool)
    tri_mask_rarm_low = np.zeros(n_q * 2, dtype=bool)
    for fi, zn in enumerate(sub.quad_zones):
        if zn in ("hyb_torso_front", "hyb_torso_back"):
            tri_mask_torso[fi * 2] = True
            tri_mask_torso[fi * 2 + 1] = True
        elif zn == "arm_L_lower":
            tri_mask_larm_low[fi * 2] = True
            tri_mask_larm_low[fi * 2 + 1] = True
        elif zn == "arm_R_lower":
            tri_mask_rarm_low[fi * 2] = True
            tri_mask_rarm_low[fi * 2 + 1] = True

    # Build interior quad-ring adjacency for post-XPBD armpit/cloth fairing (eliminates front-chest & armpit creases!)
    n_sv = mesh.sim_verts.shape[0]
    f_adj: List[set] = [set() for _ in range(n_sv)]
    e_cnt_q: Dict[Tuple[int, int], int] = {}
    for a, b, c, d in mesh.sim_quads:
        ai, bi, ci, di = int(a), int(b), int(c), int(d)
        for u, v in ((ai, bi), (bi, ci), (ci, di), (di, ai)):
            f_adj[u].add(v)
            f_adj[v].add(u)
            ek = (u, v) if u < v else (v, u)
            e_cnt_q[ek] = e_cnt_q.get(ek, 0) + 1
    is_bnd = np.zeros(n_sv, dtype=bool)
    for (u, v), cnt in e_cnt_q.items():
        if cnt == 1:
            is_bnd[u] = True
            is_bnd[v] = True
    fair_offsets = np.zeros(n_sv + 1, dtype=np.int32)
    fair_flat: List[int] = []
    for vi in range(n_sv):
        fair_offsets[vi] = len(fair_flat)
        fair_flat.extend(sorted(f_adj[vi]))
    fair_offsets[n_sv] = len(fair_flat)
    fair_nbrs = np.asarray(fair_flat, dtype=np.int32)

    # Fairing weights: 0 on lining, open rims, hem, collar, AND distal sleeve cuff (prevents cuff shrinkage/specks!);
    # smooth symmetric 1.0 across the armpit/shoulder bend zone!
    # Smooth C2 quintic fairing weight fading gently to 0 toward the cuff (zero step cliff behind cuff!)
    if is_long_sleeve:
        s_jkt_end = ul + ll * forearm_cuff_frac
        s_cuff_lim = s_jkt_end - ar * 0.24
        s_fade_span = max(1e-4, ar * 0.85)
    elif has_sleeves:
        s_cuff_lim = max(ar * (0.85 if sleeve_mode == "cap" else 0.95), ul * s_cuff_frac) - ar * 0.14
        s_fade_span = max(1e-4, ar * 0.68)
    else:
        s_cuff_lim = 0.0
        s_fade_span = max(1e-4, ar * 0.68)
    sh_l_v = rp.bone_heads[BONE_INDEX["upper_arm_L"]]
    ax_l_v = rp.bone_dirs[BONE_INDEX["upper_arm_L"]]
    sh_r_v = rp.bone_heads[BONE_INDEX["upper_arm_R"]]
    ax_r_v = rp.bone_dirs[BONE_INDEX["upper_arm_R"]]
    def _qstep(val: float) -> float:
        u = 0.0 if val <= 0.0 else (1.0 if val >= 1.0 else val)
        return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))

    fair_weight = np.zeros(n_sv, dtype=np.float32)
    y_hem_lim = y_hem + th * 0.045
    y_top_lim = y_sh_top_g - th * 0.012
    for vi in range(n_sv):
        if is_lining[vi] or is_bnd[vi]:
            continue
        pt_i = mesh.sim_verts[vi]
        vx_i = abs(float(pt_i[0]))
        vy_i = float(pt_i[1])
        if vy_i <= y_hem_lim or vy_i >= y_top_lim:
            continue
        # Smooth C2 top-edge taper toward collar/shoulder ridge (eliminates hard binary weight cliff!)
        top_fade = _qstep((y_top_lim - vy_i) / max(1e-4, ar * 0.42))
        if has_sleeves:
            reg_i = int(region_tag[vi])
            if reg_i == 1 or reg_i == 2:
                s_ax = float(np.dot(pt_i - (sh_l_v if reg_i == 1 else sh_r_v), (ax_l_v if reg_i == 1 else ax_r_v)))
                if s_ax >= s_cuff_lim:
                    continue
                cuff_fade = _qstep((s_cuff_lim - s_ax) / s_fade_span)
            else:
                cuff_fade = 1.0
            # Smooth C2 quintic axilla-fold envelope strictly BELOW the convex top deltoid cap
            # (`y <= sh_y_hyb + 0.46*ar`): unfolds concave armpit/chest adduction creases while
            # leaving the convex upper shoulder & deltoid silhouette 100% free of Laplacian shrinkage!
            w_ax_x_in = _qstep((vx_i - sh_x_hyb * 0.40) / max(1e-4, sh_x_hyb * 0.22))
            w_ax_y_lo = _qstep((vy_i - (axilla_y_g - ar * 1.45)) / max(1e-4, ar * 0.72))
            w_ax_y_hi = _qstep(((sh_y_hyb + ar * 0.46) - vy_i) / max(1e-4, ar * 0.48))
            if is_long_sleeve:
                w_ax_x_out = _qstep(((sh_x_hyb + ar * 1.12) - vx_i) / max(1e-4, ar * 0.62))
                w_ax = w_ax_x_in * w_ax_x_out * w_ax_y_lo * w_ax_y_hi
                base_fw = 0.22 + 0.78 * w_ax
            else:
                w_ax = w_ax_x_in * w_ax_y_lo * w_ax_y_hi
                floor_fw = 0.36 if reg_i != 0 else 0.22
                base_fw = floor_fw + (1.0 - floor_fw) * w_ax
            fair_weight[vi] = float(base_fw * cuff_fade * top_fade)
        else:
            fair_weight[vi] = float(0.20 * top_fade)

    cor_pivots, has_cor = precompute_cor_pivots(
        mesh.sim_verts, mesh.sim_tris, mesh.bone_ids, mesh.bone_weights,
        n_bones=len(rp.bone_heads), sigma=0.10,
    )

    return GarmentShellData(
        mesh=mesh,
        shirt_style=shirt_style,
        has_sleeves=has_sleeves,
        sleeve_cuff_frac=s_cuff_frac,
        bend_pairs=bend_pairs,
        bend_rest_len=bend_rest_len,
        bend_compliance=bend_compliance,
        gravity_w=gravity_w,
        region_tag=region_tag,
        is_lining=is_lining,
        bind_body_tri=bind_body_tri,
        bind_bary=bind_bary,
        bind_min_clear=bind_min_clear,
        bind_nbr_tris=bind_nbr_tris,
        tri_mask_torso=tri_mask_torso,
        fair_offsets=fair_offsets,
        fair_nbrs=fair_nbrs,
        fair_weight=fair_weight,
        is_long_sleeve=is_long_sleeve,
        sleeve_end_dist=sleeve_end_dist,
        tri_mask_larm_low=tri_mask_larm_low,
        tri_mask_rarm_low=tri_mask_rarm_low,
        sleeve_mode=sleeve_mode,
        forearm_cuff_frac=float(forearm_cuff_frac),
        cor_pivots=cor_pivots,
        has_cor=has_cor,
    )




def _ray_cone_body_occlusion_vec(
    pts: np.ndarray,
    nrms: np.ndarray,
    ta: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    ctr: np.ndarray,
    fn: np.ndarray,
    rim_pts: np.ndarray,
    cone_deg: float,
    max_gap: float,
    rim_margin: float,
    neck_y_lim: float,
    neck_x_lim: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    BLAS-accelerated vectorized exact 5-ray cone Möller–Trumbore visibility test (outward body
    normal + 4 tilted guard-cone rays) against outer garment triangles using a zero-3D-allocation
    ray-segment distance prefilter.

    Returns `(enclosed, dist_to_rim)`:
      - `enclosed`: `(N,)` bool — True ONLY when:
          1. Center outward ray hits a front-facing outer garment triangle (`dot(n_v, fn) > 0.05`)
             within `t in [-0.15, max_gap]`.
          2. All 4 tilted guard-cone rays (`+/-cone_deg` around `n_v`) intersect the enclosing
             outer garment shell within `t in [-0.15, max_gap]`.
          3. Center hit point stays strictly clear (`> rim_margin`) of every open garment rim
             (collar neckline, sleeve cuffs, tank-top armholes, hem), and the vertex is outside
             the exposed neck/throat cylinder.
      - `dist_to_rim`: `(N,)` float32 — Euclidean distance from each candidate body vertex to the
        nearest open garment rim vertex (used for deep-interior concave armpit crease sealing).
    """
    n_v = pts.shape[0]
    n_t = ta.shape[0]
    enclosed = np.zeros(n_v, dtype=bool)
    dist_to_rim = np.full(n_v, 1e6, dtype=np.float32)
    if n_v == 0 or n_t == 0:
        return enclosed, dist_to_rim

    pts32 = np.ascontiguousarray(pts, dtype=np.float32)
    nrm32 = np.ascontiguousarray(nrms, dtype=np.float32)
    nlen = np.linalg.norm(nrm32, axis=1, keepdims=True)
    valid_n = nlen[:, 0] > 1e-6
    nrm32 = nrm32 / np.maximum(np.float32(1e-7), nlen)

    ta32 = np.ascontiguousarray(ta, dtype=np.float32)
    e1_32 = np.ascontiguousarray(e1, dtype=np.float32)
    e2_32 = np.ascontiguousarray(e2, dtype=np.float32)
    ctr32 = np.ascontiguousarray(ctr, dtype=np.float32)
    fn32 = np.ascontiguousarray(fn, dtype=np.float32)
    rim32 = np.ascontiguousarray(rim_pts, dtype=np.float32)
    rim2 = np.sum(rim32 * rim32, axis=1)[None, :] if len(rim32) > 0 else None
    ctr2 = np.sum(ctr32 * ctr32, axis=1)[None, :]

    if rim2 is not None:
        for st_r in range(0, n_v, 512):
            sl_r = slice(st_r, st_r + 512)
            pr = pts32[sl_r]
            d2_vr = np.sum(pr * pr, axis=1, keepdims=True) + rim2 - np.float32(2.0) * (pr @ rim32.T)
            dist_to_rim[sl_r] = np.sqrt(np.maximum(np.float32(0.0), np.min(d2_vr, axis=1)))

    in_neck = (pts32[:, 1] > np.float32(neck_y_lim)) & (np.abs(pts32[:, 0]) < np.float32(neck_x_lim))
    active = np.nonzero(valid_n & (~in_neck))[0]
    if active.size == 0:
        return enclosed, dist_to_rim

    p_a = pts32[active]
    n_a = nrm32[active]
    ref_up = np.where(
        np.abs(n_a[:, 1:2]) < np.float32(0.85),
        np.array([0.0, 1.0, 0.0], dtype=np.float32),
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
    )
    u1 = np.cross(ref_up, n_a)
    u1 /= np.maximum(np.float32(1e-7), np.linalg.norm(u1, axis=1, keepdims=True))
    u2 = np.cross(n_a, u1)

    sin_c = np.float32(math.sin(math.radians(cone_deg)))
    cos_c = np.float32(math.cos(math.radians(cone_deg)))
    dirs_5 = np.stack([
        n_a,
        cos_c * n_a + sin_c * u1,
        cos_c * n_a - sin_c * u1,
        cos_c * n_a + sin_c * u2,
        cos_c * n_a - sin_c * u2,
    ], axis=1)

    max_gap_f = np.float32(max_gap)
    rim_m_f = np.float32(rim_margin)
    k_use = min(48, n_t)
    chunk_sz = 256

    def _cast_batch(rd_s, e1_s, e2_s, fn_s, tvec_s, qv_s, e2q_s, require_front: bool):
        pvec = np.cross(rd_s[:, None, :], e2_s)
        det = np.einsum("bki,bki->bk", e1_s, pvec)
        ok = np.abs(det) > np.float32(1e-6)
        if require_front:
            ok &= np.einsum("bi,bki->bk", rd_s, fn_s) > np.float32(0.05)
        inv_det = np.where(ok, np.float32(1.0) / np.where(ok, det, np.float32(1.0)), np.float32(0.0))
        u_b = np.einsum("bki,bki->bk", tvec_s, pvec) * inv_det
        ok &= (u_b >= np.float32(-1e-3)) & (u_b <= np.float32(1.001))
        v_b = np.einsum("bi,bki->bk", rd_s, qv_s) * inv_det
        ok &= (v_b >= np.float32(-1e-3)) & ((u_b + v_b) <= np.float32(1.001))
        t_h = e2q_s * inv_det
        ok &= (t_h >= np.float32(-0.15)) & (t_h <= max_gap_f)
        return ok, t_h

    for st in range(0, active.size, chunk_sz):
        sl = slice(st, st + chunk_sz)
        p_c = p_a[sl]
        n_c = n_a[sl]
        d_c = dirs_5[sl]
        bsz = len(p_c)

        # BLAS SGEMM ray-segment squared distance `||c - (p + t*n)||^2` with zero 3D tensor allocation!
        p2 = np.sum(p_c * p_c, axis=1, keepdims=True)
        pn = np.sum(p_c * n_c, axis=1, keepdims=True)
        d2_pt = p2 + ctr2 - np.float32(2.0) * (p_c @ ctr32.T)
        dot_rn = (n_c @ ctr32.T) - pn
        t_proj = np.clip(dot_rn, np.float32(0.0), max_gap_f)
        d2_seg = d2_pt - np.float32(2.0) * t_proj * dot_rn + t_proj * t_proj

        if n_t > k_use:
            top = np.argpartition(d2_seg, k_use, axis=1)[:, :k_use]
        else:
            top = np.broadcast_to(np.arange(n_t)[None, :], (bsz, n_t))

        ta_k = ta32[top]
        e1_k = e1_32[top]
        e2_k = e2_32[top]
        fn_k = fn32[top]
        tvec = p_c[:, None, :] - ta_k
        qvec = np.cross(tvec, e1_k)
        e2_q = np.einsum("bki,bki->bk", e2_k, qvec)

        ok0, t0_h = _cast_batch(d_c[:, 0, :], e1_k, e2_k, fn_k, tvec, qvec, e2_q, require_front=True)
        hit0 = np.any(ok0, axis=1)
        idx_h = np.nonzero(hit0)[0]
        if idx_h.size == 0:
            continue

        t_m0 = np.where(ok0[idx_h], np.abs(t0_h[idx_h]), np.float32(1e9))
        t_best = t0_h[idx_h, np.argmin(t_m0, axis=1)]
        center_q = p_c[idx_h] + d_c[idx_h, 0, :] * t_best[:, None]

        cone_ok = np.ones(idx_h.size, dtype=bool)
        for ri in range(1, 5):
            okr, _ = _cast_batch(
                d_c[idx_h, ri, :],
                e1_k[idx_h], e2_k[idx_h], fn_k[idx_h],
                tvec[idx_h], qvec[idx_h], e2_q[idx_h],
                require_front=False,
            )
            cone_ok &= np.any(okr, axis=1)

        idx_c = idx_h[cone_ok]
        if idx_c.size == 0:
            continue

        if rim2 is not None:
            hq = center_q[cone_ok]
            d2_r = np.sum(hq * hq, axis=1, keepdims=True) + rim2 - np.float32(2.0) * (hq @ rim32.T)
            d_r = np.sqrt(np.maximum(np.float32(0.0), np.min(d2_r, axis=1)))
            idx_c = idx_c[d_r > rim_m_f]

        if idx_c.size > 0:
            enclosed[active[sl][idx_c]] = True

    return enclosed, dist_to_rim


def compute_body_occlusion_tri_mask(
    body: BareBodyData,
    garment: Optional[GarmentShellData] = None,
    *,
    has_legs: bool = True,
    bare_legs: bool = False,
) -> np.ndarray:
    """
    Returns a boolean mask over `body.mesh.render_tris` identifying bare-body triangles
    permanently enclosed inside opaque clothing (trousers and/or layered upper garment).

    Keeps `body.mesh.sim_verts` 100% intact for XPBD cloth collision and bare-body toggling
    while eliminating BOTH hidden skin poke-through AND open-garment hollow cutouts:
      1. Trousers pelvis-cap occlusion (`has_legs=True`, active even when `garment=None`):
         Masks lower-torso bare triangles (`body_region_id == 0`) strictly below the hip-arc
         entry inside the trouser waistband (`max_v_y < max(hip_y + 0.90 * leg_r, -0.29 * torso_h)`).
      2. Exact 5-ray cone Möller–Trumbore garment occlusion (`garment is not None`):
         Casts each candidate bare-body vertex's outward normal plus a 4-ray tilted guard cone
         against the outer garment shell. Exposed skin inside scoop necks, V-necks, sleeveless
         armholes, and open cuffs shoots into open air (0 false deletions!), while genuinely
         covered torso, clavicle, shoulder, mixed torso/arm seam, and sleeve interiors hit the
         outer garment on all 5 rays and are 100% occluded. A deep-interior topological seal
         (`dist_to_rim > max(4.5, 0.65 * arm_r)`) closes concave armpit crease vertices whose
         outward normal points straight into the enclosed ribcage.
    """
    m_data = body.mesh
    r_tris = m_data.render_tris
    n_t = len(r_tris)
    occluded = np.zeros((n_t,), dtype=bool)
    if n_t == 0 or not hasattr(body, "body_region_id"):
        return occluded

    rp = m_data.rest_pose
    r_sim = m_data.render_sim_idx
    rv = m_data.sim_verts[r_sim].astype(np.float64)
    r_reg = body.body_region_id[r_sim]

    t0_i, t1_i, t2_i = r_tris[:, 0], r_tris[:, 1], r_tris[:, 2]
    all_torso = (r_reg[t0_i] == 0) & (r_reg[t1_i] == 0) & (r_reg[t2_i] == 0)
    tri_ymax = np.maximum(np.maximum(rv[t0_i, 1], rv[t1_i, 1]), rv[t2_i, 1])

    # 1. Pelvis-cap occlusion (prevents bare torso lower cap from protruding behind legs/trousers)
    if has_legs:
        hip_y = float(rp.bone_heads[BONE_INDEX["thigh_R"], 1])
        if bare_legs:
            # In full bare-body mode keep the full lumbar/waist curve intact down into the iliac transition
            y_pelvis_cut = max(hip_y + float(rp.leg_r) * 0.52, -float(rp.torso_h) * 0.36)
        else:
            y_pelvis_cut = max(hip_y + float(rp.leg_r) * 0.90, -float(rp.torso_h) * 0.29)
        occluded |= all_torso & (tri_ymax < y_pelvis_cut)

    # 2. Exact 5-ray cone Möller–Trumbore garment occlusion (Phase 83)
    if garment is not None:
        ar_o = float(rp.arm_r)
        sh_x_o = abs(float(rp.bone_heads[BONE_INDEX["upper_arm_R"], 0]))
        gm_o = garment.mesh
        gv = gm_o.sim_verts.astype(np.float32)
        g_lin_o = garment.is_lining
        gq_o = gm_o.sim_quads
        gt_o = gm_o.sim_tris

        # Identify open garment rim vertices (boundary edges OR outer-to-lining transitions)
        e_cnt_o: Dict[Tuple[int, int], int] = {}
        adj_lin_o = np.zeros(len(gv), dtype=bool)
        for qa, qb, qc, qd in gq_o:
            ai, bi, ci, di = int(qa), int(qb), int(qc), int(qd)
            for u_e, v_e in ((ai, bi), (bi, ci), (ci, di), (di, ai)):
                ek = (u_e, v_e) if u_e < v_e else (v_e, u_e)
                e_cnt_o[ek] = e_cnt_o.get(ek, 0) + 1
                if g_lin_o[u_e] != g_lin_o[v_e]:
                    adj_lin_o[u_e] = True
                    adj_lin_o[v_e] = True
        is_rim_o = adj_lin_o & (~g_lin_o)
        for (u_e, v_e), cnt_e in e_cnt_o.items():
            if cnt_e == 1:
                if not g_lin_o[u_e]:
                    is_rim_o[u_e] = True
                if not g_lin_o[v_e]:
                    is_rim_o[v_e] = True
        rim_pts_o = gv[is_rim_o]

        out_t_o = (~g_lin_o[gt_o[:, 0]]) & (~g_lin_o[gt_o[:, 1]]) & (~g_lin_o[gt_o[:, 2]])
        gt_out_o = gt_o[out_t_o]
        if len(gt_out_o) > 0:
            ta_o = gv[gt_out_o[:, 0]]
            tb_o = gv[gt_out_o[:, 1]]
            tc_o = gv[gt_out_o[:, 2]]
            e1_o = tb_o - ta_o
            e2_o = tc_o - ta_o
            ctr_o = (ta_o + tb_o + tc_o) * np.float32(1.0 / 3.0)
            fn_o = np.cross(e1_o, e2_o)
            fn_o /= np.maximum(np.float32(1e-8), np.linalg.norm(fn_o, axis=1, keepdims=True))

            bv_sim = m_data.sim_verts.astype(np.float32)
            bn_sim = m_data.sim_normals.astype(np.float32)
            breg_sim = body.body_region_id
            allowed_sim = (breg_sim == 0) | (breg_sim == 1) | (breg_sim == 2) if garment.has_sleeves else (breg_sim == 0)
            cand_sim = np.nonzero(allowed_sim)[0]
            if cand_sim.size > 0:
                neck_y_lim = float(body.neck_base_y) - 1.5
                neck_x_lim = float(sh_x_o) * 0.46
                enc_c, d_rim_c = _ray_cone_body_occlusion_vec(
                    bv_sim[cand_sim],
                    bn_sim[cand_sim],
                    ta_o, e1_o, e2_o, ctr_o, fn_o, rim_pts_o,
                    cone_deg=14.0,
                    max_gap=max(7.5, ar_o * 1.45),
                    rim_margin=max(1.35, ar_o * 0.18),
                    neck_y_lim=neck_y_lim,
                    neck_x_lim=neck_x_lim,
                )
                enclosed_sim = np.zeros(len(bv_sim), dtype=bool)
                enclosed_sim[cand_sim] = enc_c

                # Deep-interior topological seal for concave armpit crease vertices whose outward
                # normal points into the enclosed ribcage (`d_rim > max(4.5, 0.65 * ar)` and
                # >= 50% of 1-ring mesh neighbors are already occluded). Never fires near any cutout!
                if garment.has_sleeves and hasattr(body, "nbr_offsets") and len(body.nbr_offsets) == len(bv_sim) + 1:
                    deep_lim = max(4.5, ar_o * 0.65)
                    deep_cands = cand_sim[(~enc_c) & (d_rim_c > deep_lim)]
                    if deep_cands.size > 0:
                        in_nk_d = (bv_sim[deep_cands, 1] > neck_y_lim) & (np.abs(bv_sim[deep_cands, 0]) < neck_x_lim)
                        deep_cands = deep_cands[~in_nk_d]
                        nbr_off = body.nbr_offsets
                        nbr_idx = body.nbr_indices
                        for _pass in range(2):
                            to_fill: List[int] = []
                            for vi_d in deep_cands:
                                vi_i = int(vi_d)
                                if enclosed_sim[vi_i]:
                                    continue
                                s0 = int(nbr_off[vi_i])
                                s1 = int(nbr_off[vi_i + 1])
                                deg = s1 - s0
                                if deg > 0 and int(np.sum(enclosed_sim[nbr_idx[s0:s1]])) * 2 >= deg:
                                    to_fill.append(vi_i)
                            if not to_fill:
                                break
                            enclosed_sim[to_fill] = True

                enc_r = enclosed_sim[r_sim]
                geo_occ = enc_r[t0_i] & enc_r[t1_i] & enc_r[t2_i]
                if not garment.has_sleeves:
                    # Keep the ENTIRE upper chest, ribcage, pectoral, lat, and axilla 100% solid
                    # & watertight inside sleeveless vests/tank tops so looking sideways into an
                    # open armhole NEVER reveals a hollow void or jagged occlusion edge!
                    # Only occlude the closed lower waist/abdomen well below the open armholes.
                    armhole_y_lim = min(float(rp.bone_heads[BONE_INDEX["upper_arm_R"], 1]) - ar_o * 1.45, float(rp.torso_h) * 0.16)
                    geo_occ &= all_torso & (tri_ymax < armhole_y_lim)
                occluded |= geo_occ

    return occluded

__all__ = [
    "GarmentShellData",
    "UV_GARMENT_COLLAR",
    "build_garment_shell",
    "compute_body_occlusion_tri_mask",
]
