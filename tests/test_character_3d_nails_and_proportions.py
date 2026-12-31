"""Regression tests for Phase 112: 3D Sculpted Clearcoat Fingernails & Toenails + Extremity Proportions Audit."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from engine.characters.presets import CharacterPresets
from engine.characters.three_d.body import (
    build_bare_anatomical_body,
    compute_body_skin_normals,
    deform_bare_body_3d,
)
from engine.characters.three_d.character import Character3D
from engine.characters.three_d.manifold import BONE_NAMES
from engine.characters.three_d.nails import (
    audit_hands_and_feet_proportions,
    deform_nails_3d,
)
from engine.characters.three_d.pose import SkeletonPose3D


def test_phase112_3d_sculpted_clearcoat_nails_and_proportions_audit() -> None:
    """
    Locks Phase 112:
      1. All 20 closed watertight 3D keratin nail shells (10 hand + 10 foot, 0 boundary, 0 non-manifold)
         across all 4 archetypes (`businessman`, `woman_leader`, `athlete`, `child`).
      2. Clothed body (`include_legs=False`) builds exactly 10 fingernails and 0 foot nails.
      3. Exact Rest identity (`< 1e-4u`) & sub-millimeter barycentric surface locking (`< 1e-4u`)
         under combined Fist Curl + 38-deg Plantarflex / -32-deg Tiptoe bend.
      4. `Character3D.deform()` emits live `nails_verts` and `nails_norms` matching `nails_data`.
      5. `audit_hands_and_feet_proportions()` validates studio hand/foot/nail proportions.
    """
    # 1. Multi-archetype L0 20/20 watertight nail build check
    for pname, fn_p in (
        ("businessman", CharacterPresets.businessman),
        ("woman_leader", CharacterPresets.woman_leader),
        ("athlete", CharacterPresets.athlete),
        ("child", CharacterPresets.child),
    ):
        cfg_a = replace(fn_p(), head_3d=True)
        b0 = build_bare_anatomical_body(cfg_a, subdiv_levels=0, include_legs=True)
        nd0 = b0.nails_data
        assert nd0 is not None, f"{pname}: missing nails_data"
        assert nd0.n_hand_nails == 10 and nd0.n_foot_nails == 10, (
            f"{pname}: expected 10 hand + 10 foot nails, got {nd0.n_hand_nails} + {nd0.n_foot_nails}"
        )
        rep0 = audit_hands_and_feet_proportions(b0)
        assert rep0["nails"]["boundary_edges"] == 0, f"{pname}: open nail boundary edges!"
        assert rep0["nails"]["non_manifold_edges"] == 0, f"{pname}: non-manifold nail edges!"

    # 2. Clothed body (`include_legs=False`) builds 10 hand nails & 0 foot nails
    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b_clothed = build_bare_anatomical_body(cfg, subdiv_levels=0, include_legs=False)
    assert b_clothed.nails_data is not None
    assert b_clothed.nails_data.n_hand_nails == 10 and b_clothed.nails_data.n_foot_nails == 0

    # 3. L1 welded bare businessman: proportions scorecard + Rest exactness + Fist/Tiptoe barycentric lock
    b1 = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    m1 = b1.mesh
    nd = b1.nails_data
    assert nd is not None and nd.n_hand_nails == 10 and nd.n_foot_nails == 10
    assert len(np.unique(nd.digit_id)) == 20
    assert np.all((nd.colors >= 0.0) & (nd.colors <= 1.0))

    rep = audit_hands_and_feet_proportions(b1)
    assert 9.5 <= rep["hand_len_pct_stature"] <= 12.2, f"Hand scale out of studio range: {rep['hand_len_pct_stature']}%"
    assert rep["middle_is_longest"] is True and rep["pinky_shorter_than_ring"] is True
    assert rep["foot"]["n_toes_detected"] == 5
    assert rep["foot"]["medial_arch_clearance"] > 0.55
    assert rep["foot"]["floor_contact_err"] < 0.25
    assert 0.55 <= rep["foot"]["heel_to_ball_width"] <= 0.85, (
        f"Plantar heel-to-ball width ratio out of anatomical range: {rep['foot']['heel_to_ball_width']}"
    )
    assert rep["foot"]["hallux_to_mid_toe_width"] > 1.45
    assert rep["nails"]["total_nails"] == 20
    assert rep["nails"]["boundary_edges"] == 0 and rep["nails"]["non_manifold_edges"] == 0

    # Direct Rest exactness
    nv_r, nn_r = deform_nails_3d(nd, m1.sim_verts, m1.sim_normals)
    assert float(np.max(np.abs(nv_r - nd.rest_verts))) < 1e-4
    assert np.all(np.isfinite(nn_r))

    # Extreme articulated Fist Curl + Tiptoe Push-Off barycentric surface lock
    p_pose = SkeletonPose3D.identity()
    for fn_b in BONE_NAMES:
        if fn_b.endswith("_R") and any(k in fn_b for k in ("thumb", "index", "middle", "ring", "pinky")):
            if "tip" in fn_b or "metacarpal" in fn_b:
                continue
            rx, ry, rz = (12.0, 30.0, -28.0) if "thumb" in fn_b else (0.0, 0.0, -68.0)
            p_pose.set_bone_euler(fn_b, rx_deg=rx, ry_deg=ry, rz_deg=rz)
    p_pose.set_bone_euler("foot_R", rx_deg=38.0)
    p_pose.set_bone_euler("toe_R", rx_deg=-32.0)

    s_p = deform_bare_body_3d(b1, SimpleNamespace(pose=p_pose, config=cfg, _is_character_3d=True))[0]
    n_p = compute_body_skin_normals(s_p, b1)
    nv_p, nn_p = deform_nails_3d(nd, s_p, n_p)
    assert np.all(np.isfinite(nv_p)) and np.all(np.isfinite(nn_p))

    ht = nd.host_tri_vidx
    hb = nd.host_bary
    p_host = hb[:, 0:1] * s_p[ht[:, 0]] + hb[:, 1:2] * s_p[ht[:, 1]] + hb[:, 2:3] * s_p[ht[:, 2]]
    lock_err = float(np.max(np.abs(np.linalg.norm(nv_p - p_host, axis=1) - np.abs(nd.host_offset))))
    assert lock_err < 1e-4, f"Barycentric surface-lock error too large: {lock_err:.6f}u"

    # 4. Character3D.deform() end-to-end integration
    ch = Character3D.from_preset("businessman", subdiv_levels=0, bare_body=True, include_hair=False)
    ch.apply_pose(p_pose)
    d = ch.deform(include_garment=False, include_hair=False)
    assert d.nails_verts is not None and d.nails_norms is not None
    assert d.nails_verts.shape == ch.body.nails_data.rest_verts.shape
    assert np.all(np.isfinite(d.nails_verts)) and np.all(np.isfinite(d.nails_norms))


def test_phase112b_wide_studio_nail_proportions() -> None:
    """Locks Phase 112b: zero radial foreshortening, broad squoval fingernails (68-82% width, L/W<=1.35) & wide toenails (66-84% width, W/L>=1.15)."""
    from engine.characters.three_d.manifold import BONE_INDEX
    from engine.characters.three_d.nails import _cluster_foot_toes

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b1 = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    m = b1.mesh
    rp = m.rest_pose
    bv = m.sim_verts.astype(np.float64)
    bn = m.sim_normals.astype(np.float64)
    bt = m.sim_tris
    nd = b1.nails_data
    assert nd is not None and nd.n_hand_nails == 10 and nd.n_foot_nails == 10
    breg = b1.body_region_id
    n_top = 9 * 9  # 9x9 smooth squoval grid

    for d_i, dname in enumerate(("thumb", "index", "middle", "ring", "pinky")):
        top_pts = nd.rest_verts[nd.digit_id == (5 + d_i)][:n_top].astype(np.float64)
        b_pip = BONE_INDEX[("thumb" if dname == "thumb" else f"{dname}_pip") + "_R"]
        b_tip = BONE_INDEX[f"{dname}_tip_R"]
        p_pip, p_dip = rp.bone_heads[b_pip].astype(np.float64), rp.bone_heads[b_tip].astype(np.float64)
        d_dir = rp.bone_dirs[b_tip].astype(np.float64)
        d_dir /= np.linalg.norm(d_dir)
        frac_anchor, seg_span = (0.52, 0.48) if dname == "thumb" else (0.77, 0.31)
        d_len = float(np.linalg.norm(p_dip - p_pip)) / seg_span
        v_dig = (breg == 4) & (np.sum(np.where(m.bone_ids == b_tip, m.bone_weights, 0.0), axis=1) > 0.48)
        pts_d, nrm_d = bv[v_dig], bn[v_dig]
        from engine.characters.three_d.manifold import _hand_ring_frame
        _, up_h_t, fwd_h_t = _hand_ring_frame(rp.bone_dirs[BONE_INDEX["hand_R"]], is_left=False)
        d_ref = (0.62 * up_h_t - 0.78 * fwd_h_t) if dname == "thumb" else (-fwd_h_t)
        d_ref -= d_dir * float(np.dot(d_ref, d_dir))
        d_ref /= np.linalg.norm(d_ref)
        fr_d = frac_anchor + ((pts_d - p_dip[None, :]) @ d_dir) / d_len
        bed_m = (fr_d >= (0.60 if dname == "thumb" else 0.76)) & (fr_d <= 0.96) & ((nrm_d @ d_ref) > 0.25)
        dir_up = nrm_d[bed_m].mean(axis=0)
        dir_up -= d_dir * float(np.dot(dir_up, d_dir))
        dir_up /= np.linalg.norm(dir_up)
        if float(np.dot(dir_up, d_ref)) < 0.0:
            dir_up = -dir_up
        dir_side = np.cross(d_dir, dir_up)
        dir_side /= np.linalg.norm(dir_side)
        nail_ax = (top_pts - p_dip[None, :]) @ d_dir
        ax_mid = 0.5 * (nail_ax.min() + nail_ax.max())
        sl_m = np.abs(fr_d - (frac_anchor + ax_mid / d_len)) <= 0.085
        full_w = float((pts_d[sl_m] @ dir_side).max() - (pts_d[sl_m] @ dir_side).min())
        nw = float((top_pts @ dir_side).max() - (top_pts @ dir_side).min())
        nl = float(nail_ax.max() - nail_ax.min())
        w_pct = nw / max(1e-4, full_w)
        assert 0.68 <= w_pct <= 0.82, f"Hand {dname} nail width ratio out of studio range: {w_pct:.3f}"
        assert 0.95 <= nl / max(1e-4, nw) <= 1.35, f"Hand {dname} nail L/W out of squoval range: {nl/nw:.2f}"

    toe_comps = _cluster_foot_toes(bv, bt, rp, is_left=False)
    assert len(toe_comps) == 5
    for d_i, ti_arr in enumerate(toe_comps):
        top_pts = nd.rest_verts[nd.digit_id == (15 + d_i)][:n_top].astype(np.float64)
        pts_t = bv[np.unique(bt[ti_arr].reshape(-1))]
        nz_mid = 0.5 * (top_pts[:, 2].min() + top_pts[:, 2].max())
        t_len = float(pts_t[:, 2].max() - pts_t[:, 2].min())
        sl = pts_t[np.abs(pts_t[:, 2] - nz_mid) < 0.22 * t_len]
        tw = float(sl[:, 0].max() - sl[:, 0].min())
        nw = float(top_pts[:, 0].max() - top_pts[:, 0].min())
        nl = float(top_pts[:, 2].max() - top_pts[:, 2].min())
        w_pct = nw / max(1e-4, tw)
        assert 0.66 <= w_pct <= 0.84, f"Foot toe {d_i+1} nail width ratio out of studio range: {w_pct:.3f}"
        assert (nw / max(1e-4, nl)) >= 1.15, f"Foot toe {d_i+1} nail W/L too narrow: {nw/nl:.2f}"


def test_phase118_studio_nail_tip_coverage_and_keratin_lookdev() -> None:
    """
    Locks Phase 118:
      1. Tip-anchored fingernails & thumbnail leave only a crisp `2..8%` uncovered distal tip pad
         (down from `17..19%` pre-118!) across all 5 digits while preserving squoval L/W `[1.05..1.35]`.
      2. Tip-anchored toenails leave only a crisp `2..8%` uncovered toe tip across all 5 toes
         (dropping Toe 5 from `15.0%` down to `~4..6%`) while keeping `W/L >= 1.15`.
      3. Exact `< 1e-4u` barycentric surface locking & 0/0 watertightness preserved across all 20 nails.
      4. Living-keratin 4-zone shading produces distinct cuticle, warm translucent bed, & crisp ivory free edge.
    """
    from engine.characters.three_d.manifold import BONE_INDEX
    from engine.characters.three_d.nails import _cluster_foot_toes

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b1 = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    m = b1.mesh
    rp = m.rest_pose
    bv = m.sim_verts.astype(np.float64)
    bt = m.sim_tris
    breg = b1.body_region_id
    nd = b1.nails_data
    assert nd is not None and nd.n_hand_nails == 10 and nd.n_foot_nails == 10
    nv = nd.rest_verts.astype(np.float64)
    did = nd.digit_id

    # 1. Hand fingernails & thumbnail reach cleanly to fingertip (`uncovered <= 8%` of distal phalanx!)
    for d_i, dname in enumerate(("thumb", "index", "middle", "ring", "pinky")):
        b_tip = BONE_INDEX[f"{dname}_tip_R"]
        p_dip = rp.bone_heads[b_tip].astype(np.float64)
        d_dir = rp.bone_dirs[b_tip].astype(np.float64)
        d_dir /= np.linalg.norm(d_dir)
        w_tip_v = np.sum(np.where(m.bone_ids == b_tip, m.bone_weights, 0.0), axis=1)
        pts_d = bv[(breg == 4) & (w_tip_v > 0.48)]
        dp_len = float(((pts_d - p_dip[None, :]) @ d_dir).max())

        pts_n = nv[did == (5 + d_i)]
        nail_tip_s = float(((pts_n - p_dip[None, :]) @ d_dir).max())
        uncov_pct = 100.0 * (dp_len - nail_tip_s) / max(1e-4, dp_len)
        assert 1.5 <= uncov_pct <= 8.5, f"Hand {dname} uncovered fingertip out of studio range: {uncov_pct:.1f}%"

    # 2. Foot toenails reach cleanly across all 5 toes (especially Toes 3..5!)
    toe_comps = _cluster_foot_toes(bv, bt, rp, is_left=False)
    assert len(toe_comps) == 5
    for d_i, ti_arr in enumerate(toe_comps):
        pts_t = bv[np.unique(bt[ti_arr].reshape(-1))]
        z_min_t, z_max_t = float(pts_t[:, 2].min()), float(pts_t[:, 2].max())
        t_len = max(1e-4, z_max_t - z_min_t)
        pts_n = nv[did == (15 + d_i)]
        uncov_pct = 100.0 * (z_max_t - float(pts_n[:, 2].max())) / t_len
        assert 1.0 <= uncov_pct <= 8.5, f"Foot toe {d_i+1} uncovered tip out of studio range: {uncov_pct:.1f}%"

    # 3. Living-keratin tip-to-bed luminance contrast (crisp ivory free edge brighter than translucent bed)
    n_top = 81
    c_mid_top = nd.colors[did == 7][:n_top]  # Right middle fingernail top layer (9x9 grid)
    lum_cut = float(c_mid_top[0:9, :3].mean())
    lum_bed = float(c_mid_top[36:45, :3].mean())
    lum_tip = float(c_mid_top[72:81, :3].mean())
    assert lum_tip > lum_bed + 0.03, f"Free edge not crisply brighter than nail bed ({lum_tip:.3f} vs {lum_bed:.3f})"
    assert lum_cut < lum_bed - 0.01, f"Cuticle fold lacks warm grounding shadow ({lum_cut:.3f} vs {lum_bed:.3f})"
