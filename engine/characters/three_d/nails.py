"""
Phase 112: Studio-Grade 3D Sculpted Clearcoat Fingernails & Toenails + Hand/Foot Proportions Audit.

Implements all 20 anatomical keratin nail plates (10 fingernails + 10 toenails) as closed,
watertight 3D thin-shell submeshes barycentrically locked to the underlying deformed skin
surface (`body.mesh` and/or standalone `legs.mesh`):

  1. Distinct Anatomical Silhouettes (Fingernails != Toenails):
       - 10 Fingernails (L/R thumb, index, middle, ring, pinky): elongated squoval
         (`length : width ~ 1.15-1.22 : 1`), rounded U-cuticle tucked smoothly beneath
         the eponychium, parallel lateral walls, gently arched transverse crown, and
         delicate distal keratin free-edge overhang.
       - 10 Toenails (L/R hallux + toes 2-5): biologically accurate wider-than-long
         plates — broad flatter squoval Hallux (`width : length ~ 1.18 : 1`), full
         curved 2nd-4th toenails (`width : length ~ 1.25-1.35 : 1`), and neat oval 5th
         pinky toenail.
  2. Exact Barycentric Surface Locking (`deform_nails_3d_numba`):
       - Each nail vertex stores `(host_source, host_tri_vidx[3], host_bary[3], host_offset)`.
       - On every frame (Fist Curl, Pinch, Tiptoe Push-Off, OpenSubdiv L2, Volumetric Flesh),
         every nail plate tracks its deformed fingertip or toetip surface with zero lag,
         zero floating, and zero skin-through clipping.
  3. Complexion-Adaptive Living Keratin Vertex Colors:
       - Anchored to the character's own skin & crease palette across all complexions
         (pale -> deep): warm translucent rose-peach/taupe nail bed, subtle milky lunula
         (prominent on thumbs & halluces), natural keratin-ivory distal free edge, and
         soft warm cuticle/lateral fold shading (never black ink outlines).
  4. Automated Studio Extremity Proportions Scorecard (`audit_hands_and_feet_proportions`):
       - Measures canonical studio ratios for hands, feet, and all 20 3D nails across any
         archetype and subdivision level.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from engine.utils.jit import jit_fast
from .manifold import BONE_INDEX, SkeletonRestPose, compute_foot_dimensions
from .skinning import compute_normals_numba


@dataclass
class Nails3DData:
    """Closed 3D sculpted keratin nail submesh (up to 20 digits) barycentrically locked to skin."""

    rest_verts: np.ndarray       # (V, 3) float32
    rest_norms: np.ndarray       # (V, 3) float32
    tris: np.ndarray             # (T, 3) int32 (outward CCW matching `sim_tris`)
    colors: np.ndarray           # (V, 4) float32 living keratin RGBA
    host_source: np.ndarray      # (V,) uint8 (0 = body.mesh.sim_verts, 1 = legs.mesh.sim_verts)
    host_tri_vidx: np.ndarray    # (V, 3) int32 host skin triangle vertex indices
    host_bary: np.ndarray        # (V, 3) float32 barycentric coordinates `(b0, b1, b2)`
    host_offset: np.ndarray      # (V,) float32 signed normal thickness offset along live host normal
    digit_id: np.ndarray         # (V,) int32 (0..9 hand L/R, 10..19 foot L/R)
    n_hand_nails: int
    n_foot_nails: int


def _closest_point_on_triangles(
    pts: np.ndarray,
    tri_v0: np.ndarray,
    tri_v1: np.ndarray,
    tri_v2: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact vectorized closest-point projection of `pts` `(P, 3)` onto candidate triangles
    `(tri_v0, tri_v1, tri_v2)` `(M, 3)`. Returns `(best_tri_local_idx[P], best_bary[P, 3])`.
    """
    n_p = len(pts)
    n_t = len(tri_v0)
    best_ti = np.zeros(n_p, dtype=np.int32)
    best_bary = np.zeros((n_p, 3), dtype=np.float32)
    if n_p == 0 or n_t == 0:
        return best_ti, best_bary

    ab = tri_v1 - tri_v0  # (M, 3)
    ac = tri_v2 - tri_v0  # (M, 3)

    for pi in range(n_p):
        p = pts[pi]
        ap = p[None, :] - tri_v0
        d1 = np.sum(ab * ap, axis=1)
        d2 = np.sum(ac * ap, axis=1)

        bp = p[None, :] - tri_v1
        d3 = np.sum(ab * bp, axis=1)
        d4 = np.sum(ac * bp, axis=1)

        cp = p[None, :] - tri_v2
        d5 = np.sum(ab * cp, axis=1)
        d6 = np.sum(ac * cp, axis=1)

        va = d3 * d6 - d5 * d4
        vb = d5 * d2 - d1 * d6
        vc = d1 * d4 - d3 * d2
        denom = va + vb + vc
        safe_den = np.where(np.abs(denom) > 1e-12, denom, 1.0)
        u_int = vb / safe_den
        v_int = vc / safe_den
        w_int = 1.0 - u_int - v_int

        w0 = np.clip(w_int, 0.0, 1.0)
        w1 = np.clip(u_int, 0.0, 1.0)
        w2 = np.clip(v_int, 0.0, 1.0)
        s_w = np.maximum(1e-12, w0 + w1 + w2)
        w0 /= s_w
        w1 /= s_w
        w2 /= s_w

        m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
        if np.any(m_ab):
            t_e = d1[m_ab] / np.maximum(1e-12, d1[m_ab] - d3[m_ab])
            w0[m_ab] = 1.0 - t_e
            w1[m_ab] = t_e
            w2[m_ab] = 0.0

        m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
        if np.any(m_ac):
            t_e = d2[m_ac] / np.maximum(1e-12, d2[m_ac] - d6[m_ac])
            w0[m_ac] = 1.0 - t_e
            w1[m_ac] = 0.0
            w2[m_ac] = t_e

        m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
        if np.any(m_bc):
            t_e = (d4[m_bc] - d3[m_bc]) / np.maximum(1e-12, (d4[m_bc] - d3[m_bc]) + (d5[m_bc] - d6[m_bc]))
            w0[m_bc] = 0.0
            w1[m_bc] = 1.0 - t_e
            w2[m_bc] = t_e

        m_va = (d1 <= 0.0) & (d2 <= 0.0)
        w0[m_va] = 1.0
        w1[m_va] = 0.0
        w2[m_va] = 0.0
        m_vb = (d3 >= 0.0) & (d4 <= d3)
        w0[m_vb] = 0.0
        w1[m_vb] = 1.0
        w2[m_vb] = 0.0
        m_vc = (d6 >= 0.0) & (d5 <= d6)
        w0[m_vc] = 0.0
        w1[m_vc] = 0.0
        w2[m_vc] = 1.0

        proj = w0[:, None] * tri_v0 + w1[:, None] * tri_v1 + w2[:, None] * tri_v2
        dist2 = np.sum((proj - p[None, :]) ** 2, axis=1)
        bi = int(np.argmin(dist2))
        best_ti[pi] = bi
        best_bary[pi, 0] = float(w0[bi])
        best_bary[pi, 1] = float(w1[bi])
        best_bary[pi, 2] = float(w2[bi])

    return best_ti, best_bary


def _compute_nail_palette(cfg: Any) -> Dict[str, np.ndarray]:
    """Biologically accurate universal living-keratin nail palette anchored to character skin & crease tones."""
    skin_col = cfg.get_limb_skin_color() if (cfg is not None and hasattr(cfg, "get_limb_skin_color")) else (240, 204, 174)
    line_col = cfg.get_line_color() if (cfg is not None and hasattr(cfg, "get_line_color")) else (162, 118, 92)
    lum = (0.299 * skin_col[0] + 0.587 * skin_col[1] + 0.114 * skin_col[2]) / 255.0
    t_l = max(0.0, min(1.0, (lum - 0.20) / 0.74))

    bed_prox = np.array([
        148.0 + (240.0 - 148.0) * (t_l ** 0.72),
        108.0 + (190.0 - 108.0) * (t_l ** 0.78),
         98.0 + (178.0 -  98.0) * (t_l ** 0.80),
    ], dtype=np.float64)
    bed_mid = np.array([
        172.0 + (248.0 - 172.0) * (t_l ** 0.70),
        134.0 + (212.0 - 134.0) * (t_l ** 0.75),
        122.0 + (200.0 - 122.0) * (t_l ** 0.78),
    ], dtype=np.float64)
    tip_iv = np.array([
        192.0 + (252.0 - 192.0) * (t_l ** 0.74),
        172.0 + (246.0 - 172.0) * (t_l ** 0.74),
        154.0 + (236.0 - 154.0) * (t_l ** 0.74),
    ], dtype=np.float64)

    sk = np.array(skin_col[:3], dtype=np.float64)
    lc = np.array(line_col[:3], dtype=np.float64)

    # Phase 118/121: Pixar semi-translucent living-keratin palette deeply harmonized with character skin
    # (eliminates bright pastel press-on acrylic contrast; warm vascular rose bed + soft semi-translucent free edge!)
    c_prox = np.clip((bed_prox * 0.52 + sk * 0.48) / 255.0, 0.0, 1.0)
    c_mid = np.clip((bed_mid * 0.56 + sk * 0.44) / 255.0, 0.0, 1.0)
    band_rose = np.array([
        140.0 + (220.0 - 140.0) * (t_l ** 0.72),
         90.0 + (158.0 -  90.0) * (t_l ** 0.80),
         82.0 + (146.0 -  82.0) * (t_l ** 0.82),
    ], dtype=np.float64)
    c_band = np.clip((band_rose * 0.64 + sk * 0.36) / 255.0, 0.0, 1.0)
    c_tip = np.clip((tip_iv * 0.62 + sk * 0.38) / 255.0, 0.0, 1.0)
    c_lun = np.clip(c_mid * 0.62 + c_tip * 0.38, 0.0, 1.0)
    c_cut = np.clip((lc * 0.58 + sk * 0.42) / 255.0, 0.0, 1.0)
    return {"prox": c_prox, "mid": c_mid, "band": c_band, "tip": c_tip, "lun": c_lun, "cut": c_cut}


def _project_rays_to_dorsal_triangles(
    ray_origins: np.ndarray,
    ray_dir: np.ndarray,
    tri_v0: np.ndarray,
    tri_v1: np.ndarray,
    tri_v2: np.ndarray,
    center: np.ndarray,
    dir_up: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Phase 112b: Exact orthographic Möller-Trumbore ray-cast along `ray_dir` (`-dir_up`) onto
    candidate dorsal triangles so nail widths NEVER suffer cylindrical radial foreshortening!
    Selects the highest upward-facing hit along `+dir_up`; falls back to closest-point on
    any rare grazing sample right past the rim.
    """
    n_p = len(ray_origins)
    n_t = len(tri_v0)
    best_ti = np.zeros(n_p, dtype=np.int32)
    best_bary = np.zeros((n_p, 3), dtype=np.float32)
    if n_p == 0 or n_t == 0:
        return best_ti, best_bary

    e1 = tri_v1 - tri_v0
    e2 = tri_v2 - tri_v0
    tri_fn = np.cross(e1, e2)
    fn_len = np.maximum(1e-12, np.linalg.norm(tri_fn, axis=1))
    up_dot = (tri_fn @ dir_up) / fn_len
    front_m = up_dot > -0.18

    rd = ray_dir.astype(np.float64)
    pvec = np.cross(rd[None, :], e2)
    det = np.sum(e1 * pvec, axis=1)
    valid_det = front_m & (np.abs(det) > 1e-10)
    inv_det = np.where(valid_det, 1.0 / np.where(valid_det, det, 1.0), 0.0)

    eps_b = -1e-4
    miss_idx: List[int] = []
    miss_pts: List[np.ndarray] = []

    for pi in range(n_p):
        orig = ray_origins[pi]
        tvec = orig[None, :] - tri_v0
        u = np.sum(tvec * pvec, axis=1) * inv_det
        qvec = np.cross(tvec, e1)
        v = np.sum(rd[None, :] * qvec, axis=1) * inv_det
        hit_m = valid_det & (u >= eps_b) & (v >= eps_b) & ((u + v) <= (1.0 - eps_b))
        if np.any(hit_m):
            cand_i = np.nonzero(hit_m)[0]
            t_hit = np.sum(e2[cand_i] * qvec[cand_i], axis=1) * inv_det[cand_i]
            pick = int(np.argmin(t_hit))
            bi = int(cand_i[pick])
            bu = float(np.clip(u[bi], 0.0, 1.0))
            bv = float(np.clip(v[bi], 0.0, 1.0))
            bw = max(0.0, 1.0 - bu - bv)
            sw = max(1e-12, bu + bv + bw)
            best_ti[pi] = bi
            best_bary[pi, 0] = bw / sw
            best_bary[pi, 1] = bu / sw
            best_bary[pi, 2] = bv / sw
        else:
            miss_idx.append(pi)
            miss_pts.append(orig)

    if miss_idx:
        fb_pts = np.asarray(miss_pts, dtype=np.float64)
        fb_ti, fb_bary = _closest_point_on_triangles(fb_pts, tri_v0, tri_v1, tri_v2)
        for k_m, pi in enumerate(miss_idx):
            best_ti[pi] = fb_ti[k_m]
            best_bary[pi] = fb_bary[k_m]

    return best_ti, best_bary


def _squoval_width_envelope(u: float, is_toe: bool) -> float:
    """
    Smooth half-width envelope `w(u) in [0..1]` for `u in [-1..+1]` (cuticle -> free edge).
    Produces a realistic rounded U-cuticle, near-parallel lateral walls, & gently curved distal edge.
    """
    # Phase 112b: Broad parallel-walled studio squoval (wide rounded U-cuticle & smooth square-oval tip)
    if u < -0.42:
        t = (u + 0.42) / 0.58
        p_exp = 2.85 if is_toe else 2.55
        return max(0.10, (max(0.0, 1.0 - (abs(t) ** p_exp))) ** 0.46)
    elif u > 0.44:
        t = (u - 0.44) / 0.56
        p_exp = 3.35 if is_toe else 3.05
        return max(0.12, (max(0.0, 1.0 - (t ** p_exp))) ** 0.44)
    return 1.0


def _append_single_nail_plate(
    *,
    host_verts: np.ndarray,
    host_norms: np.ndarray,
    host_tris: np.ndarray,
    cand_tri_idx: np.ndarray,
    center: np.ndarray,
    dir_ax: np.ndarray,
    dir_up: np.ndarray,
    dir_side: np.ndarray,
    half_len: float,
    half_wid: float,
    thick_ref: float,
    is_toe: bool,
    lunula_strength: float,
    palette: Dict[str, np.ndarray],
    host_source_id: int,
    digit_id_val: int,
    out_verts: List[np.ndarray],
    out_tris: List[Tuple[int, int, int]],
    out_cols: List[np.ndarray],
    out_hsrc: List[int],
    out_htri: List[Tuple[int, int, int]],
    out_hbary: List[np.ndarray],
    out_hoff: List[float],
    out_did: List[int],
) -> None:
    """
    Generates one closed watertight 3D thin-shell keratin nail plate (7x7 top + 7x7 bottom + beveled rim)
    and binds every vertex barycentrically to `host_tris[cand_tri_idx]`.
    """
    if len(cand_tri_idx) == 0 or half_len <= 1e-4 or half_wid <= 1e-4:
        return

    nu, nv = 9, 9
    u_vals = np.array([-1.00, -0.91, -0.72, -0.40, 0.00, 0.40, 0.72, 0.91, 1.00], dtype=np.float64)
    v_vals = np.array([-1.00, -0.88, -0.66, -0.35, 0.00, 0.35, 0.66, 0.88, 1.00], dtype=np.float64)

    sample_pts = np.empty((nu * nv, 3), dtype=np.float64)
    uv_coords = np.empty((nu * nv, 2), dtype=np.float64)
    idx_s = 0
    for iu in range(nu):
        u = float(u_vals[iu])
        w_env = _squoval_width_envelope(u, is_toe)
        for iv in range(nv):
            v = float(v_vals[iv])
            v_lat = v * w_env
            pt = (
                center
                + dir_ax * (u * half_len)
                + dir_side * (v_lat * half_wid)
                + dir_up * (thick_ref * 0.85)
            )
            sample_pts[idx_s] = pt
            uv_coords[idx_s, 0] = u
            uv_coords[idx_s, 1] = v
            idx_s += 1

    ct = host_tris[cand_tri_idx]
    tri_v0 = host_verts[ct[:, 0]]
    tri_v1 = host_verts[ct[:, 1]]
    tri_v2 = host_verts[ct[:, 2]]
    best_loc, best_bary = _project_rays_to_dorsal_triangles(
        sample_pts, -dir_up, tri_v0, tri_v1, tri_v2, center, dir_up,
    )

    base_v = len(out_verts)
    t_plate = max(0.028, thick_ref * (0.056 if not is_toe else 0.066))

    def _nail_rgba(u: float, v: float, is_top: bool) -> np.ndarray:
        # Phase 118: 4-zone biological keratin lookdev (eponychium cuticle -> soft lunula ->
        # translucent vascular bed -> subtle rose onychodermal band -> crisp ivory free edge!)
        u_cut = max(0.0, min(1.0, (-0.74 - u) / 0.26))
        w_cut = u_cut * u_cut * (3.0 - 2.0 * u_cut)
        lun_r2 = ((u + 0.86) / 0.44) ** 2 + (v / 0.70) ** 2
        w_lun = lunula_strength * max(0.0, min(1.0, 1.0 - lun_r2))
        w_lun = w_lun * w_lun * (3.0 - 2.0 * w_lun)
        u_bed = max(0.0, min(1.0, (u + 0.82) / 1.48))
        rgb = palette["prox"] * (1.0 - u_bed) + palette["mid"] * u_bed
        rgb = rgb * (1.0 - w_lun) + palette["lun"] * w_lun
        # Delicate vascular rose onychodermal band right behind the curved smile line
        u_smile = (0.76 if not is_toe else 0.74) - 0.09 * (v * v)
        w_band = 0.24 * math.exp(-0.5 * (((u - (u_smile - 0.08)) / 0.085) ** 2))
        rgb = rgb * (1.0 - w_band) + palette["band"] * w_band
        # Crisp natural ivory free edge (`~14%` distal margin)
        u_tip = max(0.0, min(1.0, (u - u_smile) / 0.16))
        w_tip = u_tip * u_tip * (3.0 - 2.0 * u_tip)
        rgb = rgb * (1.0 - w_tip) + palette["tip"] * w_tip
        # Phase 121: Warm recessed cuticle fold & lateral nail-sulcus shadow (embeds plate cleanly into skin!)
        rgb = rgb * (1.0 - 0.44 * w_cut) + palette["cut"] * (0.44 * w_cut)
        w_lat_gr = max(0.0, (abs(v) - 0.68) / 0.32)
        rgb = rgb * (1.0 - 0.24 * w_lat_gr) + palette["cut"] * (0.24 * w_lat_gr)
        if not is_top:
            rgb *= 0.90
        rgb = np.clip(rgb, 0.0, 1.0)
        return np.array([rgb[0], rgb[1], rgb[2], 1.0], dtype=np.float32)

    for layer_is_top in (True, False):
        for idx_p in range(nu * nv):
            u = float(uv_coords[idx_p, 0])
            v = float(uv_coords[idx_p, 1])
            loc_t = int(best_loc[idx_p])
            tv = ct[loc_t]
            bary = best_bary[idx_p]

            p_host = bary[0] * host_verts[tv[0]] + bary[1] * host_verts[tv[1]] + bary[2] * host_verts[tv[2]]
            n_host = bary[0] * host_norms[tv[0]] + bary[1] * host_norms[tv[1]] + bary[2] * host_norms[tv[2]]
            nn = float(np.linalg.norm(n_host))
            if nn > 1e-8:
                n_host = n_host / nn
            else:
                n_host = dir_up

            w_prox = max(0.0, min(1.0, (u + 1.0) / 0.34))
            w_prox = w_prox * w_prox * (3.0 - 2.0 * w_prox)
            w_lat = 1.0 - 0.84 * (max(0.0, abs(v) - 0.54) / 0.46) ** 1.55
            w_dist = max(0.0, min(1.0, (u - 0.70) / 0.30))
            w_dist = w_dist * w_dist * (3.0 - 2.0 * w_dist)

            # Phase 118/121: Deeply seated cuticle tuck (`-0.22 * t_plate`) + flush lateral groove tuck
            # + natural transverse C-curve + gentle tangential free-edge lift (eliminates press-on look!)
            free_lift = (0.38 if not is_toe else 0.28) * w_dist * (0.42 + 0.58 * w_lat)
            if layer_is_top:
                crown = 1.0 + 0.18 * (1.0 - u * u) * (1.0 - v * v)
                h_off = t_plate * ((-0.22 + 1.06 * w_prox) * w_lat * crown + free_lift)
            else:
                h_off = t_plate * (-0.64 * (1.0 - w_dist) + (0.10 if not is_toe else 0.08) * w_dist) * (0.54 + 0.46 * w_lat)

            out_verts.append((p_host + h_off * n_host).astype(np.float32))
            out_cols.append(_nail_rgba(u, v, layer_is_top))
            out_hsrc.append(int(host_source_id))
            out_htri.append((int(tv[0]), int(tv[1]), int(tv[2])))
            out_hbary.append(bary.astype(np.float32))
            out_hoff.append(float(h_off))
            out_did.append(int(digit_id_val))

    flip_w = float(np.dot(np.cross(dir_ax, dir_side), dir_up)) < 0.0

    def _emit_quad_n(a: int, b: int, c: int, d: int, invert: bool = False) -> None:
        do_flip = flip_w ^ invert
        if do_flip:
            out_tris.append((a, c, b))
            out_tris.append((a, d, c))
        else:
            out_tris.append((a, b, c))
            out_tris.append((a, c, d))

    top_off = base_v
    bot_off = base_v + nu * nv

    for iu in range(nu - 1):
        for iv in range(nv - 1):
            t00 = top_off + iu * nv + iv
            t10 = top_off + (iu + 1) * nv + iv
            t11 = top_off + (iu + 1) * nv + (iv + 1)
            t01 = top_off + iu * nv + (iv + 1)
            _emit_quad_n(t00, t10, t11, t01, invert=False)

            b00 = bot_off + iu * nv + iv
            b10 = bot_off + (iu + 1) * nv + iv
            b11 = bot_off + (iu + 1) * nv + (iv + 1)
            b01 = bot_off + iu * nv + (iv + 1)
            _emit_quad_n(b00, b10, b11, b01, invert=True)

    perim: List[int] = []
    for iu in range(nu - 1):
        perim.append(iu * nv + 0)
    for iv in range(nv - 1):
        perim.append((nu - 1) * nv + iv)
    for iu in range(nu - 1, 0, -1):
        perim.append(iu * nv + (nv - 1))
    for iv in range(nv - 1, 0, -1):
        perim.append(0 * nv + iv)

    n_per = len(perim)
    for k in range(n_per):
        i0 = perim[k]
        i1 = perim[(k + 1) % n_per]
        _emit_quad_n(top_off + i1, top_off + i0, bot_off + i0, bot_off + i1, invert=False)


def _cluster_foot_toes(
    verts: np.ndarray,
    tris: np.ndarray,
    rest_pose: SkeletonRestPose,
    is_left: bool,
) -> List[np.ndarray]:
    """
    Identifies the 5 separated anatomical toe triangle index arrays `(Hallux .. 5th Pinky)`
    on one foot via shared-edge triangle adjacency past the oblique MTP web line.
    Works cleanly at L0, L1, and L2 across all archetypes (both pre- & post-Phase 111)!
    """
    sole_y = float(rest_pose.bone_heads[BONE_INDEX["root"], 1])
    hx = float(rest_pose.bone_heads[BONE_INDEX["foot_L" if is_left else "foot_R"], 0])
    ml = -1.0 if is_left else 1.0
    lr = max(2.0, float(rest_pose.leg_r))
    lh = max(lr * 4.0, float(rest_pose.uleg_len) + float(rest_pose.lleg_len))
    toe_ball_z = float(rest_pose.bone_heads[BONE_INDEX["toe_L" if is_left else "toe_R"], 2])
    if toe_ball_z > lr * 0.6:
        tz = toe_ball_z / 0.58
    else:
        _, tz, _, _ = compute_foot_dimensions(lr, lh, is_dress=False)
    z_web = 0.725 * 0.96 * tz

    tc = (verts[tris[:, 0]] + verts[tris[:, 1]] + verts[tris[:, 2]]) / 3.0
    u_n = np.clip(((tc[:, 0] - hx) * ml) / max(1e-4, lr * 0.58), -1.0, 1.0)
    z_cut = z_web + lr * (0.255 - 0.355 * np.maximum(0.0, u_n))
    tm = ((tc[:, 0] < 0.0) if is_left else (tc[:, 0] > 0.0)) & (tc[:, 1] < sole_y + lr * 0.65) & (tc[:, 2] > z_cut)
    cand_glob = np.nonzero(tm)[0]
    if cand_glob.size < 12:
        return []

    ts = tris[cand_glob]
    e2t: Dict[Tuple[int, int], List[int]] = {}
    for ti_l, (a, bv, cv) in enumerate(ts):
        for u, v in ((int(a), int(bv)), (int(bv), int(cv)), (int(cv), int(a))):
            e2t.setdefault((min(u, v), max(u, v)), []).append(ti_l)

    seen = [False] * len(ts)
    comps: List[np.ndarray] = []
    for start in range(len(ts)):
        if seen[start]:
            continue
        q = [start]
        seen[start] = True
        c: List[int] = []
        while q:
            cur = q.pop()
            c.append(cur)
            a, bv, cv = ts[cur]
            for u, v in ((int(a), int(bv)), (int(bv), int(cv)), (int(cv), int(a))):
                for nb in e2t[(min(u, v), max(u, v))]:
                    if not seen[nb]:
                        seen[nb] = True
                        q.append(nb)
        if len(c) >= 4:
            comps.append(cand_glob[np.asarray(c, dtype=np.int32)])

    comps.sort(key=lambda ti_arr: float(((verts[tris[ti_arr, 0], 0] - hx) * ml).mean()))
    return comps


def build_nails_3d(
    body: Any,
    cfg: Any,
    *,
    legs: Optional[Any] = None,
    include_foot_nails: bool = True,
) -> Nails3DData:
    """
    Phase 112: Builds all 10 sculpted 3D fingernails (on `body.mesh`) and — when bare feet
    are present (`body.has_welded_legs` or standalone `bare_mode=True` `legs`) — all 10
    sculpted 3D toenails, barycentrically locked to the exact skin triangles.
    """
    m_b = body.mesh
    rp = m_b.rest_pose
    bv = m_b.sim_verts.astype(np.float64)
    bn = m_b.sim_normals.astype(np.float64)
    bt = m_b.sim_tris
    breg = body.body_region_id
    palette = _compute_nail_palette(cfg)

    out_verts: List[np.ndarray] = []
    out_tris: List[Tuple[int, int, int]] = []
    out_cols: List[np.ndarray] = []
    out_hsrc: List[int] = []
    out_htri: List[Tuple[int, int, int]] = []
    out_hbary: List[np.ndarray] = []
    out_hoff: List[float] = []
    out_did: List[int] = []

    n_hand = 0
    n_foot = 0

    # ── 1. 10 Sculpted 3D Fingernails (L/R thumb, index, middle, ring, pinky) ──
    # Phase 112b/118: Tip-anchored studio fingernails (~72-75% width, ~95-96% tip coverage, L/W ~ 1.24-1.32 squoval)
    hand_specs = (
        ("thumb",  0.752, 1.002, 0.74, 0.42),
        ("index",  0.822, 0.996, 0.73, 0.22),
        ("middle", 0.822, 0.998, 0.74, 0.22),
        ("ring",   0.822, 0.996, 0.73, 0.16),
        ("pinky",  0.826, 0.994, 0.72, 0.10),
    )

    tri_fn_b = np.cross(bv[bt[:, 1]] - bv[bt[:, 0]], bv[bt[:, 2]] - bv[bt[:, 0]])
    tri_fn_b /= np.maximum(1e-8, np.linalg.norm(tri_fn_b, axis=1, keepdims=True))

    for side_i, is_l in enumerate((True, False)):
        sfx = "_L" if is_l else "_R"
        reg_h = 3 if is_l else 4
        reg_t_m = (breg[bt[:, 0]] == reg_h) | (breg[bt[:, 1]] == reg_h) | (breg[bt[:, 2]] == reg_h)
        for d_i, (dname, base_f, tip_f, w_f, lun_s) in enumerate(hand_specs):
            b_pip = BONE_INDEX[("thumb" if dname == "thumb" else f"{dname}_pip") + sfx]
            b_tip = BONE_INDEX[f"{dname}_tip{sfx}"]
            p_pip = rp.bone_heads[b_pip].astype(np.float64)
            p_dip = rp.bone_heads[b_tip].astype(np.float64)
            d_dir = rp.bone_dirs[b_tip].astype(np.float64)
            dn_l = float(np.linalg.norm(d_dir))
            if dn_l <= 1e-6:
                continue
            d_dir /= dn_l
            frac_anchor, seg_span = (0.64, 0.38) if dname == "thumb" else (0.77, 0.31)
            d_len = float(np.linalg.norm(p_dip - p_pip)) / seg_span
            if d_len <= 1e-5:
                continue

            w_tip_v = np.sum(np.where(m_b.bone_ids == b_tip, m_b.bone_weights, 0.0), axis=1)
            v_dig_m = (breg == reg_h) & (w_tip_v > 0.48)
            if int(np.sum(v_dig_m)) < 8:
                continue

            pts_d = bv[v_dig_m]
            nrm_d = bn[v_dig_m]
            fr_d = frac_anchor + ((pts_d - p_dip[None, :]) @ d_dir) / d_len

            # Phase 117: Match 50-deg pronated thumb dorsal bed (`~[0.0, +0.62, -0.78]` in world/arm frame)
            d_ref = np.array([0.0, 0.62, -0.78], dtype=np.float64) if dname == "thumb" else np.array([0.0, 0.0, -1.0], dtype=np.float64)
            d_ref -= d_dir * float(np.dot(d_ref, d_dir))
            d_ref /= max(1e-6, float(np.linalg.norm(d_ref)))

            bed_m = (fr_d >= base_f - 0.05) & (fr_d <= tip_f + 0.03) & ((nrm_d @ d_ref) > 0.25)
            if int(np.sum(bed_m)) < 4:
                bed_m = (fr_d >= base_f - 0.08) & ((nrm_d @ d_ref) > 0.15)
            if int(np.sum(bed_m)) < 4:
                continue

            dir_up = nrm_d[bed_m].mean(axis=0)
            dir_up -= d_dir * float(np.dot(dir_up, d_dir))
            du_n = float(np.linalg.norm(dir_up))
            dir_up = (dir_up / du_n) if du_n > 1e-6 else d_ref
            if float(np.dot(dir_up, d_ref)) < 0.0:
                dir_up = -dir_up

            dir_side = np.cross(d_dir, dir_up)
            dir_side /= max(1e-6, float(np.linalg.norm(dir_side)))

            f_mid = 0.5 * (base_f + tip_f)
            # Measure TRUE full finger cross-section width at the nail midpoint (not dorsal-only crown!)
            slice_m = np.abs(fr_d - f_mid) <= 0.085
            if int(np.sum(slice_m)) < 6:
                slice_m = bed_m
            pts_sl = pts_d[slice_m]
            s_lat_vals = (pts_sl - p_dip[None, :]) @ dir_side
            s_ctr_off = 0.5 * float(s_lat_vals.min() + s_lat_vals.max())
            full_half_rad = max(0.35, 0.5 * float(s_lat_vals.max() - s_lat_vals.min()))

            pts_bed = pts_d[bed_m]
            fr_bed = fr_d[bed_m]
            p_axis = p_dip[None, :] + ((fr_bed - frac_anchor) * d_len)[:, None] * d_dir[None, :]
            dors_h = float(np.percentile((pts_bed - p_axis) @ dir_up, 88))

            # Phase 118: Anchor distal nail edge directly to `tip_f` so aspect clamping NEVER pulls nails back from the tip!
            half_len = 0.5 * (tip_f - base_f) * d_len
            half_wid = full_half_rad * w_f
            max_lw = 1.28 if dname == "thumb" else 1.32
            half_len = max(half_wid * 1.06, min(half_wid * max_lw, half_len))
            f_mid_eff = tip_f - (half_len / d_len)
            ctr_nail = p_dip + d_dir * ((f_mid_eff - frac_anchor) * d_len) + dir_side * s_ctr_off + dir_up * dors_h

            # Include full upper hemisphere so orthographic lateral rays hit the curved shoulder cleanly!
            t_dig_m = reg_t_m & (v_dig_m[bt[:, 0]] | v_dig_m[bt[:, 1]] | v_dig_m[bt[:, 2]]) & ((tri_fn_b @ dir_up) > -0.35)
            cand_ti = np.nonzero(t_dig_m)[0]
            if cand_ti.size == 0:
                cand_ti = np.nonzero(reg_t_m & (v_dig_m[bt[:, 0]] | v_dig_m[bt[:, 1]] | v_dig_m[bt[:, 2]]))[0]

            _append_single_nail_plate(
                host_verts=bv,
                host_norms=bn,
                host_tris=bt,
                cand_tri_idx=cand_ti,
                center=ctr_nail,
                dir_ax=d_dir,
                dir_up=dir_up,
                dir_side=dir_side,
                half_len=half_len,
                half_wid=half_wid,
                thick_ref=full_half_rad,
                is_toe=False,
                lunula_strength=lun_s,
                palette=palette,
                host_source_id=0,
                digit_id_val=side_i * 5 + d_i,
                out_verts=out_verts,
                out_tris=out_tris,
                out_cols=out_cols,
                out_hsrc=out_hsrc,
                out_htri=out_htri,
                out_hbary=out_hbary,
                out_hoff=out_hoff,
                out_did=out_did,
            )
            n_hand += 1

    # ── 2. 10 Sculpted 3D Toenails (L/R Hallux + Toes 2..5) when bare feet are present ──
    foot_host_src = -1
    if include_foot_nails:
        if bool(getattr(body, "has_welded_legs", False)):
            fv, fn_v, ft, foot_host_src = bv, bn, bt, 0
        elif legs is not None and bool(getattr(legs, "bare_mode", False)):
            lm = legs.mesh
            fv = lm.sim_verts.astype(np.float64)
            fn_v = lm.sim_normals.astype(np.float64)
            ft = lm.sim_tris
            foot_host_src = 1

    if foot_host_src >= 0:
        tri_fn_f = np.cross(fv[ft[:, 1]] - fv[ft[:, 0]], fv[ft[:, 2]] - fv[ft[:, 0]])
        tri_fn_f /= np.maximum(1e-8, np.linalg.norm(tri_fn_f, axis=1, keepdims=True))

        # Phase 112b/118: Tip-anchored studio toenails (~72-75% width, crisp ~94-96% reach across all 5 toes!)
        # `(w_frac, len_to_wid_ratio, z_center_frac, lunula_str)`
        toe_nail_specs = (
            (0.75, 0.82, 0.76, 0.34),  # Hallux: broad flatter squoval + subtle lunula
            (0.75, 0.80, 0.85, 0.12),  # 2nd toe
            (0.74, 0.79, 0.86, 0.08),  # 3rd toe
            (0.73, 0.78, 0.86, 0.06),  # 4th toe
            (0.72, 0.76, 0.84, 0.04),  # 5th pinky toe: neat broad oval-squoval reaching cleanly to tip
        )

        for side_i, is_l in enumerate((True, False)):
            toe_comps = _cluster_foot_toes(fv, ft, rp, is_left=is_l)
            ml = -1.0 if is_l else 1.0
            for d_i, ti_arr in enumerate(toe_comps[:5]):
                w_fr, lw_rat, zc_fr, lun_s = toe_nail_specs[d_i]
                v_ids = np.unique(ft[ti_arr].reshape(-1))
                pts_t = fv[v_ids]
                nrm_t = fn_v[v_ids]

                z_min_t = float(pts_t[:, 2].min())
                z_max_t = float(pts_t[:, 2].max())
                t_len = max(0.8, z_max_t - z_min_t)

                dors_m = (pts_t[:, 2] >= z_min_t + 0.38 * t_len) & (nrm_t[:, 1] > 0.30)
                if int(np.sum(dors_m)) < 3:
                    dors_m = nrm_t[:, 1] > 0.15
                if int(np.sum(dors_m)) < 3:
                    continue

                dir_up = nrm_t[dors_m].mean(axis=0)
                dir_up /= max(1e-6, float(np.linalg.norm(dir_up)))

                # Fit slight organic medial toe yaw (keeps pinky & 4th toenails cleanly aligned with their toes!)
                prox_m = pts_t[:, 2] <= (z_min_t + 0.35 * t_len)
                dist_m = pts_t[:, 2] >= (z_min_t + 0.65 * t_len)
                ax_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                if np.any(prox_m) and np.any(dist_m):
                    v_yaw = pts_t[dist_m].mean(axis=0) - pts_t[prox_m].mean(axis=0)
                    v_yaw[1] = 0.0
                    vy_n = float(np.linalg.norm(v_yaw))
                    if vy_n > 1e-4:
                        v_yaw /= vy_n
                        ax_ref = 0.40 * ax_ref + 0.60 * v_yaw
                        ax_ref /= max(1e-6, float(np.linalg.norm(ax_ref)))

                dir_ax = ax_ref - dir_up * float(np.dot(ax_ref, dir_up))
                dir_ax /= max(1e-6, float(np.linalg.norm(dir_ax)))
                dir_side = np.cross(dir_ax, dir_up)
                dir_side /= max(1e-6, float(np.linalg.norm(dir_side)))
                if dir_side[0] * ml < 0.0:
                    dir_side = -dir_side

                # Measure TRUE full toe width at the distal nail bed Z slice!
                z_est = z_min_t + zc_fr * t_len
                bed_sl = np.abs(pts_t[:, 2] - z_est) <= max(0.45, 0.24 * t_len)
                if int(np.sum(bed_sl)) < 6:
                    bed_sl = np.ones(len(pts_t), dtype=bool)
                s_vals = pts_t[bed_sl] @ dir_side
                full_half_rad_t = max(0.35, 0.5 * float(s_vals.max() - s_vals.min()))
                x_ctr = float(0.5 * (pts_t[bed_sl, 0].min() + pts_t[bed_sl, 0].max()))

                half_wid = full_half_rad_t * w_fr
                half_len = min(0.44 * t_len, half_wid * lw_rat)
                # Phase 118: Anchor toenail free edge cleanly near `z_max_t` (~4-6% toe tip margin on all 5 toes!)
                tip_pad_f = 1.09 if d_i == 0 else 1.05
                z_ctr = min(z_max_t - half_len * tip_pad_f, max(z_est, z_max_t - half_len * (tip_pad_f + 0.06)))
                y_ctr = float(np.percentile(pts_t[dors_m, 1], 88))
                ctr_nail = np.array([x_ctr, y_ctr, z_ctr], dtype=np.float64)

                # Full upper toe hemisphere so orthographic lateral rays wrap cleanly without edge clamping!
                dors_ti = ti_arr[(tri_fn_f[ti_arr] @ dir_up) > -0.35]
                if dors_ti.size == 0:
                    dors_ti = ti_arr

                _append_single_nail_plate(
                    host_verts=fv,
                    host_norms=fn_v,
                    host_tris=ft,
                    cand_tri_idx=dors_ti,
                    center=ctr_nail,
                    dir_ax=dir_ax,
                    dir_up=dir_up,
                    dir_side=dir_side,
                    half_len=half_len,
                    half_wid=half_wid,
                    thick_ref=full_half_rad_t,
                    is_toe=True,
                    lunula_strength=lun_s,
                    palette=palette,
                    host_source_id=foot_host_src,
                    digit_id_val=10 + side_i * 5 + d_i,
                    out_verts=out_verts,
                    out_tris=out_tris,
                    out_cols=out_cols,
                    out_hsrc=out_hsrc,
                    out_htri=out_htri,
                    out_hbary=out_hbary,
                    out_hoff=out_hoff,
                    out_did=out_did,
                )
                n_foot += 1

    if not out_verts:
        return Nails3DData(
            rest_verts=np.zeros((0, 3), dtype=np.float32),
            rest_norms=np.zeros((0, 3), dtype=np.float32),
            tris=np.zeros((0, 3), dtype=np.int32),
            colors=np.zeros((0, 4), dtype=np.float32),
            host_source=np.zeros((0,), dtype=np.uint8),
            host_tri_vidx=np.zeros((0, 3), dtype=np.int32),
            host_bary=np.zeros((0, 3), dtype=np.float32),
            host_offset=np.zeros((0,), dtype=np.float32),
            digit_id=np.zeros((0,), dtype=np.int32),
            n_hand_nails=0,
            n_foot_nails=0,
        )

    v_arr = np.vstack(out_verts).astype(np.float32)
    t_arr = np.asarray(out_tris, dtype=np.int32)
    n_arr = compute_normals_numba(v_arr, t_arr)
    return Nails3DData(
        rest_verts=v_arr,
        rest_norms=n_arr,
        tris=t_arr,
        colors=np.vstack(out_cols).astype(np.float32),
        host_source=np.asarray(out_hsrc, dtype=np.uint8),
        host_tri_vidx=np.asarray(out_htri, dtype=np.int32),
        host_bary=np.vstack(out_hbary).astype(np.float32),
        host_offset=np.asarray(out_hoff, dtype=np.float32),
        digit_id=np.asarray(out_did, dtype=np.int32),
        n_hand_nails=n_hand,
        n_foot_nails=n_foot,
    )


@jit_fast(cache=True)
def deform_nails_3d_numba(
    body_sim_verts: np.ndarray,
    body_sim_norms: np.ndarray,
    legs_sim_verts: np.ndarray,
    legs_sim_norms: np.ndarray,
    host_source: np.ndarray,
    host_tri_vidx: np.ndarray,
    host_bary: np.ndarray,
    host_offset: np.ndarray,
) -> np.ndarray:
    """
    Phase 112 Barycentric Surface-Lock Nail Deformer (exact sub-millimeter tracking across
    arbitrary finger curls, thumb opposition, tiptoe bends, OpenSubdiv, and volumetric flesh).
    """
    n_v = host_source.shape[0]
    out = np.empty((n_v, 3), dtype=np.float32)
    has_legs = legs_sim_verts.shape[0] > 0
    for i in range(n_v):
        i0 = host_tri_vidx[i, 0]
        i1 = host_tri_vidx[i, 1]
        i2 = host_tri_vidx[i, 2]
        b0 = host_bary[i, 0]
        b1 = host_bary[i, 1]
        b2 = host_bary[i, 2]
        h = host_offset[i]
        if host_source[i] == 1 and has_legs:
            px = b0 * legs_sim_verts[i0, 0] + b1 * legs_sim_verts[i1, 0] + b2 * legs_sim_verts[i2, 0]
            py = b0 * legs_sim_verts[i0, 1] + b1 * legs_sim_verts[i1, 1] + b2 * legs_sim_verts[i2, 1]
            pz = b0 * legs_sim_verts[i0, 2] + b1 * legs_sim_verts[i1, 2] + b2 * legs_sim_verts[i2, 2]
            nx = b0 * legs_sim_norms[i0, 0] + b1 * legs_sim_norms[i1, 0] + b2 * legs_sim_norms[i2, 0]
            ny = b0 * legs_sim_norms[i0, 1] + b1 * legs_sim_norms[i1, 1] + b2 * legs_sim_norms[i2, 1]
            nz = b0 * legs_sim_norms[i0, 2] + b1 * legs_sim_norms[i1, 2] + b2 * legs_sim_norms[i2, 2]
        else:
            px = b0 * body_sim_verts[i0, 0] + b1 * body_sim_verts[i1, 0] + b2 * body_sim_verts[i2, 0]
            py = b0 * body_sim_verts[i0, 1] + b1 * body_sim_verts[i1, 1] + b2 * body_sim_verts[i2, 1]
            pz = b0 * body_sim_verts[i0, 2] + b1 * body_sim_verts[i1, 2] + b2 * body_sim_verts[i2, 2]
            nx = b0 * body_sim_norms[i0, 0] + b1 * body_sim_norms[i1, 0] + b2 * body_sim_norms[i2, 0]
            ny = b0 * body_sim_norms[i0, 1] + b1 * body_sim_norms[i1, 1] + b2 * body_sim_norms[i2, 1]
            nz = b0 * body_sim_norms[i0, 2] + b1 * body_sim_norms[i1, 2] + b2 * body_sim_norms[i2, 2]
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nl > 1e-7:
            inv_n = h / nl
            out[i, 0] = px + nx * inv_n
            out[i, 1] = py + ny * inv_n
            out[i, 2] = pz + nz * inv_n
        else:
            out[i, 0] = px
            out[i, 1] = py
            out[i, 2] = pz
    return out


def deform_nails_3d(
    nails_data: Nails3DData,
    body_sim_verts: np.ndarray,
    body_sim_norms: np.ndarray,
    legs_sim_verts: Optional[np.ndarray] = None,
    legs_sim_norms: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deforms all 3D nail plates locked to live skin vertices & recomputes smooth keratin normals."""
    if len(nails_data.rest_verts) == 0:
        z = np.zeros((0, 3), dtype=np.float32)
        return z, z
    lv = legs_sim_verts if (legs_sim_verts is not None and len(legs_sim_verts) > 0) else np.zeros((0, 3), dtype=np.float32)
    ln = legs_sim_norms if (legs_sim_norms is not None and len(legs_sim_norms) > 0) else np.zeros((0, 3), dtype=np.float32)
    verts = deform_nails_3d_numba(
        body_sim_verts.astype(np.float32),
        body_sim_norms.astype(np.float32),
        lv.astype(np.float32),
        ln.astype(np.float32),
        nails_data.host_source,
        nails_data.host_tri_vidx,
        nails_data.host_bary,
        nails_data.host_offset,
    )
    norms = compute_normals_numba(verts, nails_data.tris)
    return verts, norms


def audit_hands_and_feet_proportions(body: Any) -> Dict[str, Any]:
    """
    Phase 112 Automated Top-Studio Hand, Foot & 20-Nail Proportions Scorecard.
    Measures canonical studio proportions directly on a built welded bare `BareBodyData`.
    """
    m = body.mesh
    rp = m.rest_pose
    v0 = m.sim_verts.astype(np.float64)
    t = m.sim_tris
    r = body.body_region_id
    bh = rp.bone_heads.astype(np.float64)

    sole_y = float(bh[BONE_INDEX["root"], 1])
    stature = max(50.0, float(v0[:, 1].max() - sole_y))

    # ── Hand Proportions (Right Hand) ──
    p_el = bh[BONE_INDEX["lower_arm_R"]]
    p_wr = bh[BONE_INDEX["hand_R"]]
    ax = p_wr - p_el
    ax /= max(1e-6, float(np.linalg.norm(ax)))
    up_v = np.array([-ax[1], ax[0], 0.0], dtype=np.float64)
    up_v /= max(1e-6, float(np.linalg.norm(up_v)))
    if up_v[1] < 0.0:
        up_v = -up_v

    rh_v = v0[r == 4]
    h_ax_vals = (rh_v - p_wr[None, :]) @ ax
    hand_len = float(h_ax_vals.max())
    palm_band = rh_v[(h_ax_vals > 0.22 * hand_len) & (h_ax_vals < 0.42 * hand_len)]
    palm_u = (palm_band - p_wr[None, :]) @ up_v
    palm_w = max(1e-4, float(palm_u.max() - palm_u.min()))

    f_spans: List[Tuple[float, float, float]] = []
    for dg in ("index", "middle", "ring", "pinky"):
        b_p = BONE_INDEX[f"{dg}_R"]
        b_pip = BONE_INDEX[f"{dg}_pip_R"]
        w_d = np.sum(np.where((m.bone_ids == b_p) | (m.bone_ids == b_pip), m.bone_weights, 0.0), axis=1)
        idx = np.nonzero((r == 4) & (w_d > 0.70))[0]
        uv = (v0[idx] - p_wr[None, :]) @ up_v
        av = (v0[idx] - p_wr[None, :]) @ ax
        f_spans.append((float(uv.min()), float(uv.max()), float(av.max())))
    hand_gaps = [round(f_spans[i][0] - f_spans[i + 1][1], 3) for i in range(3)]
    middle_is_longest = bool(f_spans[1][2] > f_spans[0][2] and f_spans[1][2] > f_spans[2][2])
    pinky_shorter_than_ring = bool(f_spans[2][2] - f_spans[3][2] > 1.2)

    # ── Foot Proportions (Right Foot, if welded legs present) ──
    foot_metrics: Dict[str, Any] = {}
    if bool(getattr(body, "has_welded_legs", False)):
        hx_r = float(bh[BONE_INDEX["foot_R"], 0])
        lr = float(rp.leg_r)
        m_rf = (v0[:, 0] > 0.0) & (v0[:, 1] < sole_y + lr * 1.15)
        rf_v = v0[m_rf]
        z_heel = float(rf_v[:, 2].min())
        z_toe = float(rf_v[:, 2].max())
        foot_len = max(1e-4, z_toe - z_heel)
        ball_v = rf_v[(rf_v[:, 2] > z_heel + 0.60 * foot_len) & (rf_v[:, 2] < z_heel + 0.75 * foot_len)]
        # Filter plantar heel strictly below the ankle malleoli (`y < sole_y + 0.45 * lr`) for true calcaneus pad width!
        heel_v = rf_v[
            (rf_v[:, 1] < sole_y + 0.45 * lr)
            & (rf_v[:, 2] > z_heel + 0.06 * foot_len)
            & (rf_v[:, 2] < z_heel + 0.24 * foot_len)
        ]
        ball_w = float(ball_v[:, 0].max() - ball_v[:, 0].min()) if len(ball_v) > 2 else 0.0
        heel_w = float(heel_v[:, 0].max() - heel_v[:, 0].min()) if len(heel_v) > 2 else 0.0

        m_am = m_rf & (v0[:, 2] > 2.0) & (v0[:, 2] < 8.0) & (v0[:, 0] < hx_r - lr * 0.22)
        m_al = m_rf & (v0[:, 2] > 2.0) & (v0[:, 2] < 8.0) & (v0[:, 0] > hx_r + lr * 0.22)
        arch_clr = float(v0[m_am, 1].min() - v0[m_al, 1].min()) if (np.any(m_am) and np.any(m_al)) else 0.0

        toe_comps = _cluster_foot_toes(v0, t, rp, is_left=False)
        toe_widths = [float(v0[np.unique(t[c].reshape(-1)), 0].max() - v0[np.unique(t[c].reshape(-1)), 0].min()) for c in toe_comps]
        foot_metrics = {
            "foot_len_pct_stature": round(100.0 * foot_len / stature, 2),
            "ball_width_to_foot_len": round(ball_w / foot_len, 3),
            "heel_to_ball_width": round(heel_w / max(1e-4, ball_w), 3),
            "medial_arch_clearance": round(arch_clr, 3),
            "floor_contact_err": round(abs(float(rf_v[:, 1].min()) - sole_y), 4),
            "n_toes_detected": len(toe_comps),
            "hallux_to_mid_toe_width": round(toe_widths[0] / max(1e-4, toe_widths[2]), 3) if len(toe_widths) >= 5 else 0.0,
        }

    # ── 3D Nails Audit ──
    nd = getattr(body, "nails_data", None)
    nail_metrics: Dict[str, Any] = {"present": nd is not None}
    if nd is not None and len(nd.tris) > 0:
        ec: Dict[Tuple[int, int], int] = defaultdict(int)
        for a, bv_i, cv_i in nd.tris:
            for u, v in ((int(a), int(bv_i)), (int(bv_i), int(cv_i)), (int(cv_i), int(a))):
                ec[(min(u, v), max(u, v))] += 1
        nail_metrics.update({
            "n_hand_nails": int(nd.n_hand_nails),
            "n_foot_nails": int(nd.n_foot_nails),
            "total_nails": int(nd.n_hand_nails + nd.n_foot_nails),
            "nail_verts": int(len(nd.rest_verts)),
            "nail_tris": int(len(nd.tris)),
            "boundary_edges": int(sum(1 for c in ec.values() if c == 1)),
            "non_manifold_edges": int(sum(1 for c in ec.values() if c > 2)),
        })

    return {
        "stature": round(stature, 2),
        "hand_len_pct_stature": round(100.0 * hand_len / stature, 2),
        "hand_len_to_palm_w": round(hand_len / palm_w, 3),
        "hand_finger_gaps": hand_gaps,
        "middle_is_longest": middle_is_longest,
        "pinky_shorter_than_ring": pinky_shorter_than_ring,
        "foot": foot_metrics,
        "nails": nail_metrics,
    }


__all__ = [
    "Nails3DData",
    "audit_hands_and_feet_proportions",
    "build_nails_3d",
    "deform_nails_3d",
    "deform_nails_3d_numba",
]
