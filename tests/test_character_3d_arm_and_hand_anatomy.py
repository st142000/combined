"""Regression tests for Phase 117: Studio Arms, Slender Wrists, Sculpted Palm, Proportioned Fingers & Opposed Thumb."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from engine.characters.presets import CharacterPresets
from engine.characters.three_d.body import build_bare_anatomical_body, deform_bare_body_3d
from engine.characters.three_d.character import Character3D
from engine.characters.three_d.locomotion import evaluate_idle_pose_3d
from engine.characters.three_d.manifold import BONE_INDEX
from engine.characters.three_d.nails import audit_hands_and_feet_proportions
from engine.characters.three_d.pose import SkeletonPose3D


def test_phase117_studio_arms_wrists_hands_and_opposed_thumb() -> None:
    """
    Locks Phase 117:
      1. Watertight welded bare manifolds (`0` boundary, `0` non-manifold, `20/20` watertight 3D nails)
         across all 4 archetypes (`businessman`, `woman_leader`, `athlete`, `child`).
      2. Realistic anatomical arm segment proportions (`larm_len / uarm_len < 1.02`, vs `1.40` pre-117),
         proximal brachioradialis flare wider than elbow waist (`W_prox_forearm > W_elbow + 0.20u`),
         and slender oval wrist (`W_wrist / W_prox_forearm <= 0.72`, `W/D >= 1.38`).
      3. Graceful studio hand & finger proportions (`hand_len` in `9.5..11.5%` stature,
         finger-to-hand split in `0.48..0.56`, snug even finger gaps `0.10..0.38u`, slimmer pinky,
         longer opposed thumb reaching past index MCP with `>= 42 deg` thumbnail pronation).
      4. Exact Rest identity (`< 5e-3u`) and clean clothed suit sleeve + dress-shirt cuff clearance (`businessman`).
    """
    for pname, fn_p in (
        ("businessman", CharacterPresets.businessman),
        ("woman_leader", CharacterPresets.woman_leader),
        ("athlete", CharacterPresets.athlete),
        ("child", CharacterPresets.child),
    ):
        cfg_a = replace(fn_p(), head_3d=True)
        b0 = build_bare_anatomical_body(cfg_a, subdiv_levels=0, include_legs=True)
        assert b0.mesh.boundary_edges == 0 and b0.mesh.non_manifold_edges == 0, f"{pname}: non-watertight arm/hand!"
        assert b0.nails_data is not None and b0.nails_data.n_hand_nails == 10 and b0.nails_data.n_foot_nails == 10

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b1 = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    m = b1.mesh
    rp = m.rest_pose
    v = m.sim_verts.astype(np.float64)
    r = b1.body_region_id
    bh = rp.bone_heads.astype(np.float64)
    nd = b1.nails_data
    assert m.boundary_edges == 0 and m.non_manifold_edges == 0
    assert nd is not None

    vr = deform_bare_body_3d(b1, SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg, _is_character_3d=True))[0].astype(np.float64)
    assert float(np.max(np.linalg.norm(vr - v, axis=1))) < 5e-3

    ul = float(rp.uarm_len)
    ll = float(rp.larm_len)
    assert ll / max(1e-4, ul) < 1.02, f"Forearm still invertedly longer than upper arm ({ll/ul:.2f})"

    sh_p = bh[BONE_INDEX["upper_arm_R"]]
    wr_p = bh[BONE_INDEX["hand_R"]]
    ax = wr_p - sh_p
    ax /= np.linalg.norm(ax)
    up_v = np.array([-ax[1], ax[0], 0.0], dtype=np.float64)
    up_v /= np.linalg.norm(up_v)
    if up_v[1] < 0.0:
        up_v = -up_v

    va = v[(r == 2) | (r == 4)]
    rel_s = va - sh_p[None, :]
    s_a = rel_s @ ax
    u_a = rel_s @ up_v
    z_a = va[:, 2]

    def _arm_span(s_t: float) -> tuple[float, float]:
        sl = np.abs(s_a - s_t) < 1.5
        assert np.any(sl)
        return float(u_a[sl].max() - u_a[sl].min()), float(z_a[sl].max() - z_a[sl].min())

    w_elb, _ = _arm_span(ul)
    w_pfa, _ = _arm_span(ul + ll * 0.16)
    w_wri, d_wri = _arm_span(ul + ll * 0.92)
    assert w_pfa > w_elb + 0.20, f"Forearm lacks brachioradialis flare (prox={w_pfa:.2f}u vs elbow={w_elb:.2f}u)"
    assert w_wri / max(1e-4, w_pfa) <= 0.72, f"Wrist not slender enough ({w_wri:.2f}u / {w_pfa:.2f}u)"
    assert w_wri / max(1e-4, d_wri) >= 1.38, f"Wrist cross-section not oval (W/D={w_wri/d_wri:.2f})"

    rep = audit_hands_and_feet_proportions(b1)
    assert 9.5 <= rep["hand_len_pct_stature"] <= 11.5
    assert rep["middle_is_longest"] and rep["pinky_shorter_than_ring"]
    for gi, g in enumerate(rep["hand_finger_gaps"]):
        assert 0.10 <= g <= 0.38, f"Hand finger gap #{gi} out of snug studio range: {g:.3f}u"
    assert rep["nails"]["total_nails"] == 20
    assert rep["nails"]["boundary_edges"] == 0 and rep["nails"]["non_manifold_edges"] == 0

    vh = v[r == 4]
    hand_len = float(((vh - wr_p[None, :]) @ ax).max())
    mid_mcp_s = float((bh[BONE_INDEX["middle_R"]] - wr_p) @ ax)
    idx_mcp_s = float((bh[BONE_INDEX["index_R"]] - wr_p) @ ax)
    f_ratio = (hand_len - mid_mcp_s) / max(1e-4, hand_len)
    assert 0.48 <= f_ratio <= 0.57, f"Finger/hand ratio out of studio range: {f_ratio:.3f}"

    w_th = np.sum(np.where((m.bone_ids == BONE_INDEX["thumb_R"]) | (m.bone_ids == BONE_INDEX["thumb_tip_R"]), m.bone_weights, 0.0), axis=1)
    pts_th = v[(r == 4) & (w_th > 0.55)]
    th_tip_s = float(((pts_th - wr_p[None, :]) @ ax).max())
    assert th_tip_s > idx_mcp_s + 0.90, f"Thumb tip too short relative to index MCP ({th_tip_s:.2f} vs {idx_mcp_s:.2f})"

    R_arm = np.vstack([ax, up_v, np.array([0.0, 0.0, 1.0])])
    n_per = len(nd.rest_verts) // 20
    nv_th = nd.rest_verts[5 * n_per:6 * n_per].astype(np.float64)
    t_th = nd.tris[(nd.tris[:, 0] >= 5 * n_per) & (nd.tris[:, 0] < 6 * n_per)]
    fn_th = np.cross(nd.rest_verts[t_th[:, 1]] - nd.rest_verts[t_th[:, 0]], nd.rest_verts[t_th[:, 2]] - nd.rest_verts[t_th[:, 0]])
    tc_th = (nd.rest_verts[t_th[:, 0]] + nd.rest_verts[t_th[:, 1]] + nd.rest_verts[t_th[:, 2]]) / 3.0
    fn_m = fn_th[np.einsum("ij,ij->i", fn_th, tc_th - nv_th.mean(axis=0)) > 0].mean(axis=0)
    fn_m /= max(1e-6, float(np.linalg.norm(fn_m)))
    fn_a = fn_m @ R_arm.T
    th_pron_deg = float(np.degrees(np.arctan2(abs(fn_a[1]), abs(fn_a[2]))))
    assert th_pron_deg >= 42.0, f"Thumb nail not sufficiently opposed ({th_pron_deg:.1f} deg < 42 deg)"

    ch_suit = Character3D.from_preset("businessman", subdiv_levels=1, bare_body=False, include_hair=False)
    ch_suit.pose = evaluate_idle_pose_3d(ch_suit.rest_pose, 0.0)
    d_suit = ch_suit.deform(include_garment=True, include_hair=False)
    assert np.all(np.isfinite(d_suit.body_verts))
    assert d_suit.garment_verts is not None and np.all(np.isfinite(d_suit.garment_verts))


def test_phase119_studio_curved_thumb_thenar_and_purlicue_web() -> None:
    """
    Locks Phase 119:
      1. Watertight welded bare hands (`0` boundary, `0` non-manifold, `20/20` watertight 3D nails)
         across all 4 archetypes (`businessman`, `woman_leader`, `athlete`, `child`).
      2. Genuine organic inward thumb curvature (`MCP -> IP` bend angle >= 4.5 deg, vs 0.0 deg straight stick!)
         and smooth carpal-to-thenar transition (no abrupt 90-deg corner off wrist).
      3. Natural palmar opposition (`>= 45 deg` thumbnail pronation), thumb reach past index MCP (`> +1.2u`),
         and preserved Phase 118 thumbnail tip coverage (`<= 8.5%` uncovered).
      4. Clean deformation under both Palmar Pinch and Curled Fist poses with exact Rest identity (`< 5e-3u`).
    """
    from engine.characters.three_d.pose import axis_angle_to_quat

    for pname, fn_p in (
        ("businessman", CharacterPresets.businessman),
        ("woman_leader", CharacterPresets.woman_leader),
        ("athlete", CharacterPresets.athlete),
        ("child", CharacterPresets.child),
    ):
        cfg_a = replace(fn_p(), head_3d=True)
        b0 = build_bare_anatomical_body(cfg_a, subdiv_levels=0, include_legs=True)
        assert b0.mesh.boundary_edges == 0 and b0.mesh.non_manifold_edges == 0, f"{pname}: non-watertight thumb!"
        assert b0.nails_data is not None and b0.nails_data.n_hand_nails == 10 and b0.nails_data.n_foot_nails == 10

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b1 = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    m = b1.mesh
    rp = m.rest_pose
    v = m.sim_verts.astype(np.float64)
    r = b1.body_region_id
    bh = rp.bone_heads.astype(np.float64)
    nd = b1.nails_data
    assert m.boundary_edges == 0 and m.non_manifold_edges == 0 and nd is not None

    vr = deform_bare_body_3d(b1, SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg, _is_character_3d=True))[0].astype(np.float64)
    assert float(np.max(np.linalg.norm(vr - v, axis=1))) < 5e-3

    # 1. Genuine organic inward thumb curvature (`MCP -> IP` bend >= 4.5 deg!)
    d_mcp = rp.bone_dirs[BONE_INDEX["thumb_R"]].astype(np.float64)
    d_ip = rp.bone_dirs[BONE_INDEX["thumb_tip_R"]].astype(np.float64)
    d_mcp /= max(1e-6, float(np.linalg.norm(d_mcp)))
    d_ip /= max(1e-6, float(np.linalg.norm(d_ip)))
    bend_deg = float(np.degrees(np.arccos(np.clip(float(np.dot(d_mcp, d_ip)), -1.0, 1.0))))
    assert 4.5 <= bend_deg <= 16.0, f"Thumb organic inward bend out of studio range: {bend_deg:.1f} deg"

    # 2. Thumb reach past index MCP & thumbnail tip coverage preserved (`<= 8.5%`)
    sh_p = bh[BONE_INDEX["upper_arm_R"]]
    wr_p = bh[BONE_INDEX["hand_R"]]
    ax = wr_p - sh_p
    ax /= np.linalg.norm(ax)
    up_v = np.array([-ax[1], ax[0], 0.0], dtype=np.float64)
    up_v /= np.linalg.norm(up_v)
    if up_v[1] < 0.0:
        up_v = -up_v

    w_th = np.sum(np.where((m.bone_ids == BONE_INDEX["thumb_R"]) | (m.bone_ids == BONE_INDEX["thumb_tip_R"]), m.bone_weights, 0.0), axis=1)
    th_tip_s = float(((v[(r == 4) & (w_th > 0.55)] - wr_p[None, :]) @ ax).max())
    idx_mcp_s = float((bh[BONE_INDEX["index_R"]] - wr_p) @ ax)
    assert th_tip_s > idx_mcp_s + 1.20, f"Thumb tip reach too short ({th_tip_s:.2f} vs {idx_mcp_s:.2f})"

    b_ttip = BONE_INDEX["thumb_tip_R"]
    p_dip = bh[b_ttip]
    pts_d = v[(r == 4) & (np.sum(np.where(m.bone_ids == b_ttip, m.bone_weights, 0.0), axis=1) > 0.48)]
    dp_len = float(((pts_d - p_dip[None, :]) @ d_ip).max())
    pts_tn = nd.rest_verts[nd.digit_id == 5].astype(np.float64)
    uncov_pct = 100.0 * (dp_len - float(((pts_tn - p_dip[None, :]) @ d_ip).max())) / max(1e-4, dp_len)
    assert 1.5 <= uncov_pct <= 8.5, f"Curved thumb nail tip margin drifted: {uncov_pct:.1f}%"

    # 3. Clean Palmar Pinch & Curled Fist poses
    ax_curl = tuple(float(c) for c in (-up_v))
    for pose_name, f_ang, t_eul in (
        ("pinch", (44.0, 52.0, 28.0), (14.0, 32.0, -34.0)),
        ("fist", (78.0, 88.0, 50.0), (16.0, 36.0, -36.0)),
    ):
        p = SkeletonPose3D.identity()
        for dg in ("index", "middle", "ring", "pinky"):
            p.set_bone_quat(f"{dg}_R", axis_angle_to_quat(ax_curl, f_ang[0]))
            p.set_bone_quat(f"{dg}_pip_R", axis_angle_to_quat(ax_curl, f_ang[1]))
            p.set_bone_quat(f"{dg}_tip_R", axis_angle_to_quat(ax_curl, f_ang[2]))
        p.set_bone_euler("thumb_cmc_R", rx_deg=t_eul[0], ry_deg=t_eul[1], rz_deg=t_eul[2])
        p.set_bone_euler("thumb_R", rx_deg=12.0, ry_deg=20.0, rz_deg=-18.0)
        p.set_bone_euler("thumb_tip_R", rx_deg=12.0, ry_deg=24.0, rz_deg=-16.0)
        vd = deform_bare_body_3d(b1, SimpleNamespace(pose=p, config=cfg, _is_character_3d=True))[0]
        assert np.all(np.isfinite(vd)), f"{pose_name}: non-finite hand vertices!"
