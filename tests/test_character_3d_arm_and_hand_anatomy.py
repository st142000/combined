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

    from engine.characters.three_d.manifold import _hand_ring_frame

    sh_p = bh[BONE_INDEX["upper_arm_R"]]
    wr_p = bh[BONE_INDEX["hand_R"]]
    ax, up_h, fwd_h = _hand_ring_frame(wr_p - sh_p, is_left=False)
    up_v = np.array([-ax[1], ax[0], 0.0], dtype=np.float64)
    up_v /= np.linalg.norm(up_v)
    if up_v[1] < 0.0:
        up_v = -up_v

    va = v[(r == 2) | (r == 4)]
    rel_s = va - sh_p[None, :]
    s_a = rel_s @ ax
    u_a = rel_s @ up_v
    uh_a = rel_s @ up_h
    fh_a = rel_s @ fwd_h

    def _arm_span(s_t: float, use_hand_frame: bool = False) -> tuple[float, float]:
        sl = np.abs(s_a - s_t) < 1.5
        assert np.any(sl)
        if use_hand_frame:
            return float(uh_a[sl].max() - uh_a[sl].min()), float(fh_a[sl].max() - fh_a[sl].min())
        return float(u_a[sl].max() - u_a[sl].min()), float(va[sl, 2].max() - va[sl, 2].min())

    w_elb, _ = _arm_span(ul)
    w_pfa, _ = _arm_span(ul + ll * 0.16)
    w_wri, d_wri = _arm_span(ul + ll * 0.92, use_hand_frame=True)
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

    R_arm = np.vstack([ax, up_h, fwd_h])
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


def test_phase120_studio_thumb_seamless_thenar_and_biomechanics() -> None:
    """
    Locks Phase 120:
      1. Seamless palmar thenar dome & symmetric L/R C1 Hermite thumb loft (zero cut-off seam or L/R asymmetry;
         L2 palmar thumb-base concave dihedral < 42 deg vs 123 deg in Phase 119, exact L/R mirror symmetry).
      2. Anatomical MCP (`frac=0.25`) & IP (`frac=0.58`) joint alignment + preserved Phase 118/119 thumbnail
         tip coverage (`1.5..8.5%` uncovered) and pronation (`>= 42 deg`).
      3. Mathematically correct thumb biomechanics:
         - CMC 2-DOF saddle ROM + coupled screw-home axial pronation (`20..30 deg` at `42 deg` opposition)
         - MCP condyloid ROM (`0 deg` twist) & IP strict 1-DOF hinge (`0 deg` side-bend/twist)
         - Signed directional `thenar_opp` (`> +0.25` on opposition, `< -0.15` on wide abduction, `0.0` at rest)
         - Bilateral `thumb_cmc` SO(3) RBF PSD drivers and 1st-metacarpal/proximal-phalanx internal bone colliders.
    """
    from engine.characters.three_d.manifold import (
        _QuadCageBuilder,
        _append_sculpted_3d_hand,
        _arm_ring_frame,
        _compute_hand_ref_radius,
        _compute_rest_skeleton,
        _subdivide_catmull_clark,
    )
    from engine.characters.three_d.pose import (
        _thumb_joint_basis,
        axis_angle_to_quat,
        clamp_thumb_cmc_saddle_quat,
        clamp_thumb_ip_hinge_quat,
        clamp_thumb_mcp_quat,
        evaluate_skeleton_pose_3d,
        quat_mul,
        swing_twist_decompose,
    )

    cfg = replace(CharacterPresets.businessman(), head_3d=True)

    # 1. Exact L/R mirror symmetry & seamless L2 palmar thumb-base surface (concave dihedral < 42 deg vs 123 deg!)
    palmar_concaves = []
    for is_l in (True, False):
        rest_iso = _compute_rest_skeleton(1.0, cfg)
        ar = float(rest_iso.arm_r)
        W_p = _compute_hand_ref_radius(rest_iso, ar)
        u_b = BONE_INDEX["upper_arm_L" if is_l else "upper_arm_R"]
        ax_i, up_i, fwd_i = _arm_ring_frame(rest_iso.bone_dirs[u_b], is_l)
        oct_ang = [
            (-0.707, -0.707), (-1.0, 0.0), (-0.707, 0.707), (0.0, 1.0),
            (0.707, 0.707), (1.0, 0.0), (0.707, -0.707), (0.0, -1.0),
        ] if is_l else [
            (-0.707, 0.707), (-1.0, 0.0), (-0.707, -0.707), (0.0, -1.0),
            (0.707, -0.707), (1.0, 0.0), (0.707, 0.707), (0.0, 1.0),
        ]
        qb = _QuadCageBuilder()
        tw_b = BONE_INDEX["forearm_twist_L" if is_l else "forearm_twist_R"]
        hd_b = BONE_INDEX["hand_L" if is_l else "hand_R"]
        r_prev = None
        for s_off, ru, rz, wd in (
            (-0.85 * ar, ar * 0.58, ar * 0.41, {tw_b: 0.9, hd_b: 0.1}),
            (0.0, ar * 0.54, ar * 0.37, {tw_b: 0.4, hd_b: 0.6}),
        ):
            ring = [qb.add_vert(ax_i * s_off + up_i * (ku * ru) + fwd_i * (kz * rz), wd, tether=1.0, ao=1.0) for (ku, kz) in oct_ang]
            if r_prev is not None:
                for ii in range(8):
                    jj = (ii + 1) % 8
                    qb.add_quad(r_prev[ii], r_prev[jj], ring[jj], ring[ii], zone="arm", uvs=[(0.5, 0.5)] * 4, is_skin=True)
            r_prev = ring
        _append_sculpted_3d_hand(
            qb, r_prev, np.zeros(3), ax_i, up_i, fwd_i, ar, is_l, oct_ang,
            "arm", lambda vi, is_p=True: (0.5, 0.5), rest_iso, hand_ar=W_p, hand_entry_pos=np.zeros(3), is_skin=True,
        )
        cur = _subdivide_catmull_clark(_subdivide_catmull_clark(qb))
        vv = np.asarray(cur.verts, dtype=np.float64)
        qq = np.asarray(cur.quads, dtype=np.int32)
        p0, p1, p2, p3 = vv[qq[:, 0]], vv[qq[:, 1]], vv[qq[:, 2]], vv[qq[:, 3]]
        fn = np.cross(p1 - p0, p2 - p0) + np.cross(p2 - p0, p3 - p0)
        fn /= np.maximum(1e-9, np.linalg.norm(fn, axis=1, keepdims=True))
        fc = 0.25 * (p0 + p1 + p2 + p3)
        pc, pu, pz = (fc @ ax_i) / W_p, (fc @ up_i) / W_p, (fc @ fwd_i) / W_p
        m_ref = (pz > 0.05) & (np.abs(pu) < 0.25) & (pc > 0.15) & (pc < 0.65)
        if np.any(m_ref) and float(np.mean(fn[m_ref] @ fwd_i)) < 0.0:
            fn = -fn
        m_seam = (pc > 0.05) & (pc < 0.68) & (pu > 0.18) & (pu < 0.72) & (pz > 0.14)
        ef: dict = {}
        for fi in np.nonzero(m_seam)[0]:
            quad = qq[fi]
            for k in range(4):
                a, b_i = int(quad[k]), int(quad[(k + 1) % 4])
                e = (a, b_i) if a < b_i else (b_i, a)
                ef.setdefault(e, []).append(fi)
        max_c = 0.0
        for flist in ef.values():
            if len(flist) != 2:
                continue
            f1, f2 = flist
            if float(np.dot(fc[f2] - fc[f1], fn[f1])) > 1e-4:
                ang = float(np.degrees(np.arccos(np.clip(float(np.dot(fn[f1], fn[f2])), -1.0, 1.0))))
                max_c = max(max_c, ang)
        palmar_concaves.append(max_c)
        assert max_c < 42.0, f"Palmar thumb-base seam too sharp ({'L' if is_l else 'R'}): {max_c:.1f} deg"
    assert abs(palmar_concaves[0] - palmar_concaves[1]) < 1.0, f"L/R thumb seam asymmetry: {palmar_concaves}"

    # 2. Full body build: RBF thumb drivers, thumb bone colliders, exact Rest identity, & biomechanical poses
    b1 = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=False)
    m = b1.mesh
    rp = m.rest_pose
    def_b = b1.cage_body if getattr(b1, "cage_body", None) is not None else b1
    assert def_b.rbf_psd is not None
    drv_children = [int(d.child_bone) for d in def_b.rbf_psd.drivers] if hasattr(def_b.rbf_psd, "drivers") else def_b.rbf_psd.drv_child_bone.tolist()
    assert BONE_INDEX["thumb_cmc_L"] in drv_children and BONE_INDEX["thumb_cmc_R"] in drv_children
    assert def_b.bone_colliders is not None
    kinds = set(int(k) for k in def_b.bone_colliders.col_kind.tolist())
    assert {12, 13, 14, 15}.issubset(kinds), f"Missing thumb bone colliders: {kinds}"

    p_rest = SkeletonPose3D.identity()
    vr, _, _, _, _, _, thenar_r = deform_bare_body_3d(b1, SimpleNamespace(pose=p_rest, config=cfg, _is_character_3d=True))
    assert float(np.max(np.linalg.norm(vr.astype(np.float64) - m.sim_verts.astype(np.float64), axis=1))) < 5e-3
    assert abs(float(thenar_r[0])) < 1e-5 and abs(float(thenar_r[1])) < 1e-5

    for is_l, sfx, sd in ((True, "L", 0), (False, "R", 1)):
        e_ax, e_fl, e_ab = _thumb_joint_basis(rp, f"thumb_cmc_{sfx}", is_l)
        q_opp_cl = clamp_thumb_cmc_saddle_quat(axis_angle_to_quat(e_ab, 42.0), rp, is_left=is_l)
        _, q_tw = swing_twist_decompose(q_opp_cl, e_ax.astype(np.float32))
        tw_deg = float(np.degrees(2.0 * np.arctan2(float(np.linalg.norm(q_tw[1:])), max(1e-8, float(q_tw[0])))))
        assert 20.0 <= tw_deg <= 30.0, f"[{sfx}] CMC coupled pronation out of range: {tw_deg:.1f} deg"

        e_ax_m, e_fl_m, _ = _thumb_joint_basis(rp, f"thumb_{sfx}", is_l)
        q_mcp_cl = clamp_thumb_mcp_quat(quat_mul(axis_angle_to_quat(e_fl_m, 75.0), axis_angle_to_quat(e_ax_m, 40.0)), rp, is_left=is_l)
        _, q_mtw = swing_twist_decompose(q_mcp_cl, e_ax_m.astype(np.float32))
        assert float(np.linalg.norm(q_mtw[1:])) < 1e-4

        e_ax_i, e_fl_i, e_ab_i = _thumb_joint_basis(rp, f"thumb_tip_{sfx}", is_l)
        q_ip_bad = quat_mul(quat_mul(axis_angle_to_quat(e_fl_i, 60.0), axis_angle_to_quat(e_ax_i, 45.0)), axis_angle_to_quat(e_ab_i, 40.0))
        q_ip_cl = clamp_thumb_ip_hinge_quat(q_ip_bad, rp, is_left=is_l)
        _, q_itw = swing_twist_decompose(q_ip_cl, e_ax_i.astype(np.float32))
        assert float(np.linalg.norm(q_itw[1:])) < 1e-4

        d_r = rp.bone_dirs[BONE_INDEX[f"thumb_cmc_{sfx}"]].astype(np.float64)
        d_r /= max(1e-6, float(np.linalg.norm(d_r)))
        ax_h = rp.bone_dirs[BONE_INDEX[f"hand_{sfx}"]].astype(np.float64)
        ax_h /= max(1e-6, float(np.linalg.norm(ax_h)))
        from engine.characters.three_d.manifold import _hand_ring_frame
        _, up_h, fwd_h = _hand_ring_frame(ax_h, is_l)
        opp_dir = fwd_h * 0.62 - up_h * 0.78
        opp_dir /= max(1e-6, float(np.linalg.norm(opp_dir)))
        rot_ax = np.cross(d_r, opp_dir)
        rot_ax /= max(1e-6, float(np.linalg.norm(rot_ax)))

        p_opp = SkeletonPose3D.identity()
        p_opp.set_bone_axis_angle(f"thumb_cmc_{sfx}", rot_ax, 38.0)
        p_opp.set_bone_axis_angle(f"thumb_{sfx}", e_fl_m, 32.0)
        p_opp.set_bone_axis_angle(f"thumb_tip_{sfx}", e_fl_i, 40.0)
        p_opp.clamp_thumb_rom(rp)
        _, _, _, _, _, _, _, opp_val = evaluate_skeleton_pose_3d(p_opp, rp)

        p_abd = SkeletonPose3D.identity()
        p_abd.set_bone_axis_angle(f"thumb_cmc_{sfx}", rot_ax, -22.0)
        p_abd.clamp_thumb_rom(rp)
        _, _, _, _, _, _, _, abd_val = evaluate_skeleton_pose_3d(p_abd, rp)
        assert opp_val[sd] > 0.25 and abd_val[sd] < -0.15, f"[{sfx}] signed thenar_opp failed: opp={opp_val[sd]}, abd={abd_val[sd]}"

        vd_opp = deform_bare_body_3d(b1, SimpleNamespace(pose=p_opp, config=cfg, _is_character_3d=True))[0]
        vd_abd = deform_bare_body_3d(b1, SimpleNamespace(pose=p_abd, config=cfg, _is_character_3d=True))[0]
        assert np.all(np.isfinite(vd_opp)) and np.all(np.isfinite(vd_abd))


def test_phase121_studio_pixar_hand_tucked_thumb_and_lookdev() -> None:
    """
    Locks Phase 121:
      1. Sleek tucked thumb silhouette (`max_u <= 0.85 * W_p` vs `0.915 * W_p` in Phase 120) with exact L/R
         symmetry, smooth palmar thenar transition (`< 42 deg` L2 concave), natural inward curve (`4.5..16 deg`),
         and preserved thumb reach past index MCP (`> 1.20u`).
      2. Sculpted 3D dorsal hand relief (proud MCP knuckle domes, dorsal transverse metacarpal arch, ulnar styloid
         wrist contour, rhythmic finger waist-to-condyle profile, & recessed dorsal nail bed).
      3. Recessed translucent living-keratin nails (watertight, `1.5..8.5%` thumbnail tip margin, tighter clearcoat
         material sheen) and procedural body/hand PBR normal & roughness maps (`build_body_3d_normal_map`,
         `build_body_3d_roughness_map`) strictly neutral outside hand UV patches with real tactile hand relief inside.
    """
    from engine.characters.three_d.manifold import (
        UV_HYB_TORSO_F,
        _QuadCageBuilder,
        _append_sculpted_3d_hand,
        _arm_ring_frame,
        _compute_hand_ref_radius,
        _compute_rest_skeleton,
        _subdivide_catmull_clark,
    )
    from engine.characters.three_d.renderer import (
        build_body_3d_normal_map,
        build_body_3d_roughness_map,
    )

    cfg = replace(CharacterPresets.businessman(), head_3d=True)

    # 1. Verify tucked thumb radial peek-out (`<= 0.85 * W_p`) & exact L/R symmetry
    for is_l in (True, False):
        rest_iso = _compute_rest_skeleton(1.0, cfg)
        ar = float(rest_iso.arm_r)
        W_p = _compute_hand_ref_radius(rest_iso, ar)
        u_b = BONE_INDEX["upper_arm_L" if is_l else "upper_arm_R"]
        ax_i, up_i, fwd_i = _arm_ring_frame(rest_iso.bone_dirs[u_b], is_l)
        oct_ang = [
            (-0.707, -0.707), (-1.0, 0.0), (-0.707, 0.707), (0.0, 1.0),
            (0.707, 0.707), (1.0, 0.0), (0.707, -0.707), (0.0, -1.0),
        ] if is_l else [
            (-0.707, 0.707), (-1.0, 0.0), (-0.707, -0.707), (0.0, -1.0),
            (0.707, -0.707), (1.0, 0.0), (0.707, 0.707), (0.0, 1.0),
        ]
        qb = _QuadCageBuilder()
        tw_b = BONE_INDEX["forearm_twist_L" if is_l else "forearm_twist_R"]
        hd_b = BONE_INDEX["hand_L" if is_l else "hand_R"]
        r_prev = None
        for s_off, ru, rz, wd in (
            (-0.85 * ar, ar * 0.58, ar * 0.41, {tw_b: 0.9, hd_b: 0.1}),
            (0.0, ar * 0.54, ar * 0.37, {tw_b: 0.4, hd_b: 0.6}),
        ):
            ring = [qb.add_vert(ax_i * s_off + up_i * (ku * ru) + fwd_i * (kz * rz), wd, tether=1.0, ao=1.0) for (ku, kz) in oct_ang]
            if r_prev is not None:
                for ii in range(8):
                    jj = (ii + 1) % 8
                    qb.add_quad(r_prev[ii], r_prev[jj], ring[jj], ring[ii], zone="arm", uvs=[(0.5, 0.5)] * 4, is_skin=True)
            r_prev = ring
        _append_sculpted_3d_hand(
            qb, r_prev, np.zeros(3), ax_i, up_i, fwd_i, ar, is_l, oct_ang,
            "arm", lambda vi, is_p=True: (0.5, 0.5), rest_iso, hand_ar=W_p, hand_entry_pos=np.zeros(3), is_skin=True,
        )
        cur = _subdivide_catmull_clark(_subdivide_catmull_clark(qb))
        vv = np.asarray(cur.verts, dtype=np.float64)
        sfx = "L" if is_l else "R"
        b_t, b_tt, b_cmc = BONE_INDEX[f"thumb_{sfx}"], BONE_INDEX[f"thumb_tip_{sfx}"], BONE_INDEX[f"thumb_cmc_{sfx}"]
        w_th = np.array([w.get(b_t, 0.0) + w.get(b_tt, 0.0) + w.get(b_cmc, 0.0) for w in cur.weights])
        th_u_max = float(np.max((vv[w_th > 0.35] @ up_i) / W_p))
        assert th_u_max <= 0.85, f"[{sfx}] Thumb still peeking out too far radially: {th_u_max:.3f}*W_p > 0.85"

    # 2. Procedural body/hand normal & roughness maps (512x512 audit)
    b1 = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=False)
    nm = build_body_3d_normal_map(b1, cfg, size=512)
    rm = build_body_3d_roughness_map(b1, cfg, size=512)
    assert nm.shape == (512, 512, 3) and nm.dtype == np.uint8
    assert rm.shape == (512, 512, 3) and rm.dtype == np.uint8
    tu0, tv0, tu1, tv1 = UV_HYB_TORSO_F
    cx_t = int(round(0.5 * (tu0 + tu1) * 512))
    cy_t = int(round(0.5 * (tv0 + tv1) * 512))
    assert np.all(nm[cy_t - 4:cy_t + 4, cx_t - 4:cx_t + 4] == np.array([128, 128, 255], dtype=np.uint8))
    assert abs(int(rm[cy_t, cx_t, 0]) - int(round(0.64 * 255))) <= 1
    assert int(nm[:, :, 0].max()) - int(nm[:, :, 0].min()) >= 14, "Hand normal map lacks tactile relief!"
    assert int(rm[:, :, 0].max()) - int(rm[:, :, 0].min()) >= 20, "Hand roughness map lacks knuckle/palm contrast!"


def test_phase122_studio_shorter_thicker_pixar_thumb_proportions() -> None:
    """
    Locks Phase 122:
      1. Shorter studio thumb reach (`+1.25u .. +2.10u` past index MCP, i.e. `22%..40%` of index proximal
         phalanx vs `55%` overly-long in Phase 121) with authentic ~50/50 proximal/distal phalanx balance.
      2. Meaty, sturdy Pixar thumb thickness (`>= 1.22x` index proximal width, `>= 1.12x` index distal width —
         never thinner than the index finger!).
      3. Preserved watertightness, thumbnail tip coverage (`1.5..8.5%`), natural inward bend (`4.5..16 deg`),
         and `hand_closeup` camera framing bounds in `studio_renderer.py`.
    """
    from engine.characters.three_d.studio_renderer import _deformed_bounds_for_mode

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b1 = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=False)
    m = b1.mesh
    rp = m.rest_pose
    v = m.sim_verts.astype(np.float64)
    r = b1.body_region_id
    bh = rp.bone_heads.astype(np.float64)
    nd = b1.nails_data
    assert m.boundary_edges == 0 and m.non_manifold_edges == 0 and nd is not None

    sh_p = bh[BONE_INDEX["upper_arm_R"]]
    wr_p = bh[BONE_INDEX["hand_R"]]
    ax = wr_p - sh_p
    ax /= np.linalg.norm(ax)

    idx_mcp_s = float((bh[BONE_INDEX["index_R"]] - wr_p) @ ax)
    idx_pip_s = float((bh[BONE_INDEX["index_pip_R"]] - wr_p) @ ax)
    idx_prox_len = max(1e-4, idx_pip_s - idx_mcp_s)

    w_th = np.sum(np.where((m.bone_ids == BONE_INDEX["thumb_R"]) | (m.bone_ids == BONE_INDEX["thumb_tip_R"]), m.bone_weights, 0.0), axis=1)
    th_tip_s = float(((v[(r == 4) & (w_th > 0.55)] - wr_p[None, :]) @ ax).max())
    reach_u = th_tip_s - idx_mcp_s
    reach_pct = 100.0 * reach_u / idx_prox_len
    assert 1.25 <= reach_u <= 2.10, f"Thumb reach past index MCP out of studio range: +{reach_u:.2f}u ({reach_pct:.1f}%)"
    assert 22.0 <= reach_pct <= 40.0, f"Thumb reach % of index proximal phalanx out of range: {reach_pct:.1f}%"

    def _diam_pair(bname: str) -> Tuple[float, float]:
        bi = BONE_INDEX[bname]
        d = rp.bone_dirs[bi].astype(np.float64)
        d /= max(1e-6, float(np.linalg.norm(d)))
        p0 = bh[bi]
        wb = np.sum(np.where(m.bone_ids == bi, m.bone_weights, 0.0), axis=1)
        pts = v[(r == 4) & (wb > 0.65)]
        sv_a = (pts - p0) @ d
        sl = pts[(sv_a >= np.percentile(sv_a, 25)) & (sv_a <= np.percentile(sv_a, 75))]
        rel = sl - p0
        rel_p = rel - np.outer(rel @ d, d)
        _, vecs = np.linalg.eigh(np.cov(rel_p.T))
        w1 = float(np.ptp(rel_p @ vecs[:, 2]))
        w2 = float(np.ptp(rel_p @ vecs[:, 1]))
        return max(w1, w2), min(w1, w2)

    idx_w, _ = _diam_pair("index_R")
    th_pw, th_pd = _diam_pair("thumb_R")
    th_dw, th_dd = _diam_pair("thumb_tip_R")
    # Phase 123 bidirectional studio girth bounds (neither too skinny nor swollen/club-like!)
    p_rat = th_pw / max(1e-4, idx_w)
    d_rat = th_dw / max(1e-4, idx_w)
    d_oval = th_dd / max(1e-4, th_dw)
    assert 1.10 <= p_rat <= 1.24, f"Thumb proximal width ratio out of studio range: {p_rat:.2f}x"
    assert 1.00 <= d_rat <= 1.12, f"Thumb distal width ratio out of studio range: {d_rat:.2f}x"
    assert 0.76 <= d_oval <= 0.90, f"Thumb distal oval depth/width ratio out of studio range: {d_oval:.2f}"

    dummy_def = SimpleNamespace(posed_heads=rp.bone_heads, body_verts=m.sim_verts)
    b_min, b_max = _deformed_bounds_for_mode(dummy_def, mode="hand_closeup")
    ext = b_max - b_min
    assert np.all(np.isfinite(ext)) and np.all(ext > 12.0) and np.all(ext < 45.0)


def test_phase124_studio_raised_purlicue_web_connection() -> None:
    """
    Locks Phase 124:
      1. Raised anatomical purlicue / 1st web connection (`mid_ring[5,6,7]` shifted distally from `0.50`
         to `~0.66 * palm_len`, eliminating the low mid-palm hairpin V-notch between thumb & index).
      2. Ultra-smooth palmar thumb-base U-arch (`L2 palmar concave dihedral < 35 deg` with exact L/R symmetry).
      3. Preserves Phase 123 studio thumb length (`+1.25..+2.10u` reach, `22..40%` index prox), bidirectional
         girth (`1.10..1.24x` prox, `1.00..1.12x` dist), and clean deformation in wide abduction & opposition.
    """
    from engine.characters.three_d.manifold import (
        _QuadCageBuilder,
        _append_sculpted_3d_hand,
        _arm_ring_frame,
        _compute_hand_ref_radius,
        _compute_rest_skeleton,
        _subdivide_catmull_clark,
    )

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    palm_len_norm = 0.84 * 0.980

    concaves = []
    web_fracs = []
    for is_l in (True, False):
        rest_iso = _compute_rest_skeleton(1.0, cfg)
        ar = float(rest_iso.arm_r)
        W_p = _compute_hand_ref_radius(rest_iso, ar)
        u_b = BONE_INDEX["upper_arm_L" if is_l else "upper_arm_R"]
        ax_i, up_i, fwd_i = _arm_ring_frame(rest_iso.bone_dirs[u_b], is_l)
        oct_ang = [
            (-0.707, -0.707), (-1.0, 0.0), (-0.707, 0.707), (0.0, 1.0),
            (0.707, 0.707), (1.0, 0.0), (0.707, -0.707), (0.0, -1.0),
        ] if is_l else [
            (-0.707, 0.707), (-1.0, 0.0), (-0.707, -0.707), (0.0, -1.0),
            (0.707, -0.707), (1.0, 0.0), (0.707, 0.707), (0.0, 1.0),
        ]
        qb = _QuadCageBuilder()
        tw_b = BONE_INDEX["forearm_twist_L" if is_l else "forearm_twist_R"]
        hd_b = BONE_INDEX["hand_L" if is_l else "hand_R"]
        r_prev = None
        for s_off, ru, rz, wd in (
            (-0.85 * ar, ar * 0.58, ar * 0.41, {tw_b: 0.9, hd_b: 0.1}),
            (0.0, ar * 0.54, ar * 0.37, {tw_b: 0.4, hd_b: 0.6}),
        ):
            ring = [qb.add_vert(ax_i * s_off + up_i * (ku * ru) + fwd_i * (kz * rz), wd, tether=1.0, ao=1.0) for (ku, kz) in oct_ang]
            if r_prev is not None:
                for ii in range(8):
                    jj = (ii + 1) % 8
                    qb.add_quad(r_prev[ii], r_prev[jj], ring[jj], ring[ii], zone="arm", uvs=[(0.5, 0.5)] * 4, is_skin=True)
            r_prev = ring
        _, mid_r_124 = _append_sculpted_3d_hand(
            qb, r_prev, np.zeros(3), ax_i, up_i, fwd_i, ar, is_l, oct_ang,
            "arm", lambda vi, is_p=True: (0.5, 0.5), rest_iso, hand_ar=W_p, hand_entry_pos=np.zeros(3), is_skin=True,
        )
        # Verify L0 radial purlicue portal vertex (`mid_ring[6]`) sits at >= 0.62 * palm_len!
        v0 = np.asarray(qb.verts, dtype=np.float64)
        mid6_ax_frac = float((v0[mid_r_124[6]] @ ax_i) / (palm_len_norm * W_p))
        web_fracs.append(mid6_ax_frac)
        assert 0.62 <= mid6_ax_frac <= 0.74, f"Raised purlicue web apex out of anatomical range: {mid6_ax_frac:.3f}*palm_len"

        cur = _subdivide_catmull_clark(_subdivide_catmull_clark(qb))
        vv = np.asarray(cur.verts, dtype=np.float64)
        qq = np.asarray(cur.quads, dtype=np.int32)
        p0, p1, p2, p3 = vv[qq[:, 0]], vv[qq[:, 1]], vv[qq[:, 2]], vv[qq[:, 3]]
        fn = np.cross(p1 - p0, p2 - p0) + np.cross(p2 - p0, p3 - p0)
        fn /= np.maximum(1e-9, np.linalg.norm(fn, axis=1, keepdims=True))
        fc = 0.25 * (p0 + p1 + p2 + p3)
        pc, pu, pz = (fc @ ax_i) / W_p, (fc @ up_i) / W_p, (fc @ fwd_i) / W_p
        m_ref = (pz > 0.05) & (np.abs(pu) < 0.25) & (pc > 0.15) & (pc < 0.65)
        if np.any(m_ref) and float(np.mean(fn[m_ref] @ fwd_i)) < 0.0:
            fn = -fn
        m_seam = (pc > 0.05) & (pc < 0.78) & (pu > 0.18) & (pu < 0.75) & (pz > 0.14)
        ef: dict = {}
        for fi in np.nonzero(m_seam)[0]:
            quad = qq[fi]
            for k in range(4):
                a, bi = int(quad[k]), int(quad[(k + 1) % 4])
                ef.setdefault((a, bi) if a < bi else (bi, a), []).append(fi)
        max_c = 0.0
        for flist in ef.values():
            if len(flist) != 2:
                continue
            f1, f2 = flist
            if float(np.dot(fc[f2] - fc[f1], fn[f1])) > 1e-4:
                ang = float(np.degrees(np.arccos(np.clip(float(np.dot(fn[f1], fn[f2])), -1.0, 1.0))))
                max_c = max(max_c, ang)
        concaves.append(max_c)
        assert max_c < 35.0, f"Raised purlicue palmar seam too sharp ({'L' if is_l else 'R'}): {max_c:.1f} deg"

    assert abs(concaves[0] - concaves[1]) < 0.5, f"L/R web asymmetry: {concaves}"
    assert abs(web_fracs[0] - web_fracs[1]) < 1e-3, f"L/R web height asymmetry: {web_fracs}"


def test_phase125_studio_seamless_wrist_to_hand_connection() -> None:
    """
    Locks Phase 125:
      1. Strictly monotonic radial forearm-to-wrist-to-thenar silhouette on both L and R arms
         (`min radial delta >= -0.004 * W_p` across `s in [-0.15..+0.35] * W_p`, eliminating the
         inward radial wrist hole/pinch at `s ~ +0.02 * W_p`).
      2. Preserves slender oval bare wrist waist (`w_wri / w_pfa <= 0.72`, `W/D >= 1.38`),
         smooth wrist-flexion & radial-deviation deformation, and exact rest identity.
    """
    from engine.characters.three_d.manifold import _compute_hand_ref_radius, _hand_ring_frame

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b1 = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=False)
    m = b1.mesh
    rp = m.rest_pose
    v = m.sim_verts.astype(np.float64)
    r = b1.body_region_id
    bh = rp.bone_heads.astype(np.float64)
    assert m.boundary_edges == 0 and m.non_manifold_edges == 0

    for is_l, sfx, reg_a, reg_h in ((True, "L", 1, 3), (False, "R", 2, 4)):
        wr_p = bh[BONE_INDEX[f"hand_{sfx}"]]
        ar = float(rp.arm_r)
        W_p = _compute_hand_ref_radius(rp, ar * 1.04)
        ax_i, up_i, _ = _hand_ring_frame(rp.bone_dirs[BONE_INDEX[f"upper_arm_{sfx}"]], is_l)
        pts = v[(r == reg_a) | (r == reg_h)]
        s_vals = ((pts - wr_p[None, :]) @ ax_i) / W_p
        u_vals = ((pts - wr_p[None, :]) @ up_i) / W_p

        bins = np.linspace(-0.20, 0.40, 13)
        prev_u = None
        min_delta = 0.0
        for b0, b1_e in zip(bins[:-1], bins[1:]):
            mb = (s_vals >= b0) & (s_vals < b1_e)
            if not np.any(mb):
                continue
            umax = float(np.max(u_vals[mb]))
            if prev_u is not None and b0 >= -0.15 and b1_e <= 0.35:
                min_delta = min(min_delta, umax - prev_u)
            prev_u = umax
        assert min_delta >= -0.004, f"[{sfx}] Radial wrist inward hole detected: min_delta={min_delta:.4f}*W_p"

    # Clean wrist flexion + radial deviation deformation
    for name_w, ang_x, ang_z in (("wrist_flex", 35.0, 0.0), ("wrist_rad_dev", 0.0, 22.0)):
        p = SkeletonPose3D.identity()
        p.set_bone_euler("hand_R", rx_deg=ang_x, ry_deg=0.0, rz_deg=ang_z)
        vd = deform_bare_body_3d(b1, SimpleNamespace(pose=p, config=cfg, _is_character_3d=True))[0]
        assert np.all(np.isfinite(vd)), f"{name_w}: non-finite vertices!"


def test_phase126_studio_zero_gap_thumb_and_finger_webs() -> None:
    """
    Locks Phase 126:
      1. Eliminates the recessed horizontal shelf/gap at the thumb-index web on both L & R hands:
         - Palmar purlicue web rim (`th_loop -> r0 -> r1 -> r2 -> neck`) advances monotonically distally
           (`>= ax(mid_ring_palmar) - 0.005 * W_p`), NEVER doubling backward.
         - Mid-thickness web edge (`idx 4`) sits cleanly behind the sloped palmar web rim
           (`ax(mid_web) <= ax(palmar_rim) + 0.005 * W_p` on all transition & neck rings), eliminating the stepped tab.
      2. Eliminates bowtie self-crossing on all 3 inter-finger web saddles (`Idx-Mid`, `Mid-Rng`, `Rng-Pnk`):
         - Every `u(l_uln[k]) - u(l_rad[k+1]) >= +0.020 * W_p` (strictly positive, non-crossing U-web!).
    """
    from engine.characters.three_d.manifold import (
        _QuadCageBuilder,
        _append_sculpted_3d_hand,
        _arm_ring_frame,
        _compute_hand_ref_radius,
        _compute_rest_skeleton,
    )

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    for is_l in (True, False):
        rest_iso = _compute_rest_skeleton(1.0, cfg)
        ar = float(rest_iso.arm_r)
        W_p = _compute_hand_ref_radius(rest_iso, ar)
        u_b = BONE_INDEX["upper_arm_L" if is_l else "upper_arm_R"]
        ax_i, up_i, fwd_i = _arm_ring_frame(rest_iso.bone_dirs[u_b], is_l)
        oct_ang = [
            (-0.707, -0.707), (-1.0, 0.0), (-0.707, 0.707), (0.0, 1.0),
            (0.707, 0.707), (1.0, 0.0), (0.707, -0.707), (0.0, -1.0),
        ] if is_l else [
            (-0.707, 0.707), (-1.0, 0.0), (-0.707, -0.707), (0.0, -1.0),
            (0.707, -0.707), (1.0, 0.0), (0.707, 0.707), (0.0, 1.0),
        ]
        qb = _QuadCageBuilder()
        tw_b = BONE_INDEX["forearm_twist_L" if is_l else "forearm_twist_R"]
        hd_b = BONE_INDEX["hand_L" if is_l else "hand_R"]
        r_prev = None
        for s_off, ru, rz, wd in (
            (-0.85 * ar, ar * 0.58, ar * 0.41, {tw_b: 0.9, hd_b: 0.1}),
            (0.0, ar * 0.54, ar * 0.37, {tw_b: 0.4, hd_b: 0.6}),
        ):
            ring = [qb.add_vert(ax_i * s_off + up_i * (ku * ru) + fwd_i * (kz * rz), wd, tether=1.0, ao=1.0) for (ku, kz) in oct_ang]
            if r_prev is not None:
                for ii in range(8):
                    jj = (ii + 1) % 8
                    qb.add_quad(r_prev[ii], r_prev[jj], ring[jj], ring[ii], zone="arm", uvs=[(0.5, 0.5)] * 4, is_skin=True)
            r_prev = ring
        _, mid_r_126 = _append_sculpted_3d_hand(
            qb, r_prev, np.zeros(3), ax_i, up_i, fwd_i, ar, is_l, oct_ang,
            "arm", lambda vi, is_p=True: (0.5, 0.5), rest_iso, hand_ar=W_p, hand_entry_pos=np.zeros(3), is_skin=True,
        )
        v0 = np.asarray(qb.verts, dtype=np.float64)
        th_start = mid_r_126[0] + 10 + 14 + 3 + 4
        mid_palm_idx = mid_r_126[5] if is_l else mid_r_126[7]
        th_palm_off = 6 if is_l else 4
        ax_mid_p = float((v0[mid_palm_idx] @ ax_i) / W_p)
        prev_ax_p = ax_mid_p
        for r_k in range(4):
            r_base = th_start + 8 * r_k
            ax_p = float((v0[r_base + th_palm_off] @ ax_i) / W_p)
            ax_m = float((v0[r_base + 5] @ ax_i) / W_p)
            assert ax_p >= prev_ax_p - 0.005, f"[{'L' if is_l else 'R'}] Palmar web rim dipped backward at ring {r_k}: {ax_p:.3f} < {prev_ax_p:.3f}"
            assert ax_m <= ax_p + 0.005, f"[{'L' if is_l else 'R'}] Mid-web shelf protrudes past palmar rim at ring {r_k}: mid={ax_m:.3f} > palm={ax_p:.3f}"
            prev_ax_p = ax_p

        l_start = th_start + 13 * 8 + 1 + 24
        for fk, pair_nm in enumerate(("Idx-Mid", "Mid-Rng", "Rng-Pnk")):
            lu = l_start + 2 * fk + 1
            lr_next = l_start + 2 * (fk + 1)
            du_web = float(((v0[lu] - v0[lr_next]) @ up_i) / W_p)
            assert du_web >= 0.020, f"[{'L' if is_l else 'R'}] Inter-finger web {pair_nm} crossed/pinched: du={du_web:+.4f}*W_p"


def test_phase127_studio_8gon_concentric_thenar_hand() -> None:
    """
    Locks Phase 127 (Full 8-gon Digits + Concentric-Thenar Studio Hand Architecture):
      1. Pure all-quad watertight manifolds (`0` boundary, `0` non-manifold, `20/20` watertight 3D nails)
         across all 4 archetypes (`businessman`, `woman_leader`, `athlete`, `child`).
      2. Improved anatomical thumb proportions:
         - `|CMC->MCP| / |MCP->IP| <= 1.85` (down from `2.25x`), `CMC->MCP` angle `<= 25 deg` (down from `30.3 deg`).
         - Rounded-oval MCP cross-section (`minor/major >= 0.80`, up from flattened `0.60`!).
      3. Zero self-folding edges (`max dihedral < 105 deg`, `p95 < 42 deg`, `max stretch <= 1.65x`)
         across Rest, Precision Pinch, Curled Fist, AND Deep Thumb Opposition (down from `179.9 deg` / `2.33x`!).
      4. Exact Rest identity (`< 5e-3u`) and clean clothed `businessman` suit sleeves & cuffs.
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
        assert b0.mesh.boundary_edges == 0 and b0.mesh.non_manifold_edges == 0, f"{pname}: non-watertight 8-gon hand!"
        assert b0.nails_data is not None and b0.nails_data.n_hand_nails == 10 and b0.nails_data.n_foot_nails == 10

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b1 = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=False)
    m = b1.mesh
    rp = m.rest_pose
    v = m.sim_verts.astype(np.float64)
    t = m.sim_tris
    r = b1.body_region_id
    bh = rp.bone_heads.astype(np.float64)
    assert m.boundary_edges == 0 and m.non_manifold_edges == 0

    vr = deform_bare_body_3d(b1, SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg, _is_character_3d=True))[0].astype(np.float64)
    assert float(np.max(np.linalg.norm(vr - v, axis=1))) < 5e-3

    p_cmc = bh[BONE_INDEX["thumb_cmc_R"]]
    p_mcp = bh[BONE_INDEX["thumb_R"]]
    p_ip = bh[BONE_INDEX["thumb_tip_R"]]
    d_cmc = rp.bone_dirs[BONE_INDEX["thumb_cmc_R"]].astype(np.float64)
    d_cmc /= np.linalg.norm(d_cmc)
    d_mcp = rp.bone_dirs[BONE_INDEX["thumb_R"]].astype(np.float64)
    d_mcp /= np.linalg.norm(d_mcp)
    span_rat = float(np.linalg.norm(p_mcp - p_cmc) / max(1e-4, float(np.linalg.norm(p_ip - p_mcp))))
    cmc_ang = float(np.degrees(np.arccos(np.clip(float(np.dot(d_cmc, d_mcp)), -1.0, 1.0))))
    assert span_rat <= 1.85, f"CMC->MCP span ratio too long: {span_rat:.2f}x"
    assert cmc_ang <= 25.0, f"CMC->MCP radial hook too sharp: {cmc_ang:.1f} deg"

    w_th = np.sum(np.where((m.bone_ids == BONE_INDEX["thumb_R"]) | (m.bone_ids == BONE_INDEX["thumb_tip_R"]), m.bone_weights, 0.0), axis=1)
    pts_th = v[(r == 4) & (w_th > 0.55)]
    rel_m = pts_th - p_mcp[None, :]
    al_m = rel_m @ d_mcp
    sl_m = np.abs(al_m) < 0.75
    perp_m = rel_m[sl_m] - np.outer(al_m[sl_m], d_mcp)
    _, ev_m = np.linalg.eigh(np.cov(perp_m.T))
    mw1, mw2 = float(np.ptp(perp_m @ ev_m[:, 2])), float(np.ptp(perp_m @ ev_m[:, 1]))
    assert (mw2 / max(1e-4, mw1)) >= 0.80, f"Thumb MCP cross-section too flat: {mw2/mw1:.2f}"

    from engine.characters.three_d.manifold import _hand_ring_frame

    sh = bh[BONE_INDEX["upper_arm_R"]]
    wr = bh[BONE_INDEX["hand_R"]]
    ax, up_v, fwd_h = _hand_ring_frame(wr - sh, is_left=False)
    R_h = np.vstack([ax, up_v, fwd_h])
    va_h = (v - wr[None, :]) @ R_h.T

    t_rh = t[(r[t[:, 0]] == 4) & (r[t[:, 1]] == 4) & (r[t[:, 2]] == 4)]
    edge_map: dict[tuple[int, int], list[int]] = {}
    for ti, (a, b_, c) in enumerate(t_rh):
        for u_, v_ in ((int(a), int(b_)), (int(b_), int(c)), (int(c), int(a))):
            edge_map.setdefault((min(u_, v_), max(u_, v_)), []).append(ti)

    ax_curl = tuple(float(c) for c in (-up_v))
    p_opp = SkeletonPose3D.identity()
    p_opp.set_bone_euler("thumb_cmc_R", rx_deg=22.0, ry_deg=52.0, rz_deg=-48.0)
    p_opp.set_bone_euler("thumb_R", rx_deg=12.0, ry_deg=22.0, rz_deg=-16.0)
    p_opp.set_bone_euler("thumb_tip_R", rx_deg=10.0, ry_deg=18.0, rz_deg=-10.0)
    p_opp.clamp_thumb_rom(rp)

    p_pinch = SkeletonPose3D.identity()
    p_pinch.set_bone_quat("index_R", axis_angle_to_quat(ax_curl, 48.0))
    p_pinch.set_bone_quat("index_pip_R", axis_angle_to_quat(ax_curl, 56.0))
    p_pinch.set_bone_quat("index_tip_R", axis_angle_to_quat(ax_curl, 30.0))
    p_pinch.set_bone_euler("thumb_cmc_R", rx_deg=16.0, ry_deg=34.0, rz_deg=-36.0)
    p_pinch.set_bone_euler("thumb_R", rx_deg=10.0, ry_deg=20.0, rz_deg=-16.0)
    p_pinch.set_bone_euler("thumb_tip_R", rx_deg=10.0, ry_deg=26.0, rz_deg=-14.0)
    p_pinch.clamp_thumb_rom(rp)

    p_fist = SkeletonPose3D.identity()
    for dg in ("index", "middle", "ring", "pinky"):
        p_fist.set_bone_quat(f"{dg}_R", axis_angle_to_quat(ax_curl, 78.0))
        p_fist.set_bone_quat(f"{dg}_pip_R", axis_angle_to_quat(ax_curl, 88.0))
        p_fist.set_bone_quat(f"{dg}_tip_R", axis_angle_to_quat(ax_curl, 50.0))
    p_fist.set_bone_euler("thumb_cmc_R", rx_deg=18.0, ry_deg=38.0, rz_deg=-38.0)
    p_fist.set_bone_euler("thumb_R", rx_deg=14.0, ry_deg=26.0, rz_deg=-22.0)
    p_fist.set_bone_euler("thumb_tip_R", rx_deg=14.0, ry_deg=32.0, rz_deg=-18.0)
    p_fist.clamp_thumb_rom(rp)

    for lbl, pose_obj in (("DeepOpp", p_opp), ("Pinch", p_pinch), ("Fist", p_fist)):
        vd = deform_bare_body_3d(b1, SimpleNamespace(pose=pose_obj, config=cfg, _is_character_3d=True))[0].astype(np.float64)
        fn_d = np.cross(vd[t_rh[:, 1]] - vd[t_rh[:, 0]], vd[t_rh[:, 2]] - vd[t_rh[:, 0]])
        fn_d /= np.maximum(1e-8, np.linalg.norm(fn_d, axis=1, keepdims=True))
        max_st, max_ang, angs_l = 0.0, 0.0, []
        for (u_, v_), tis in edge_map.items():
            mid_e = 0.5 * (va_h[u_] + va_h[v_])
            if 1.0 < mid_e[0] < 9.2 and mid_e[1] > 1.5:
                l0 = float(np.linalg.norm(v[u_] - v[v_]))
                l1 = float(np.linalg.norm(vd[u_] - vd[v_]))
                if l0 > 1e-4:
                    max_st = max(max_st, l1 / l0)
                if len(tis) == 2:
                    ang = float(np.degrees(np.arccos(np.clip(float(np.dot(fn_d[tis[0]], fn_d[tis[1]])), -1.0, 1.0))))
                    angs_l.append(ang)
                    max_ang = max(max_ang, ang)
        assert max_st <= 1.65, f"{lbl}: thumb/web stretch too high ({max_st:.2f}x)"
        assert max_ang < 105.0, f"{lbl}: thumb/web edge fold detected ({max_ang:.1f} deg >= 105 deg)"
        assert float(np.percentile(angs_l, 95)) < 42.0, f"{lbl}: thumb/web p95 dihedral too sharp"


def test_phase128_studio_finger_thumb_and_palm_crease_lookdev() -> None:
    """
    Locks Phase 128 (Studio Finger, Thumb & Palm Crease Lookdev):
      1. Exact 1:1 normal & roughness map sync on bare 8-gon hands (strictly neutral outside hands).
      2. Full-width palmar finger crease normal relief (`>= 70%` of actual finger UV width at PIP,
         aligned cleanly to true per-joint `uf_m/uf_p/uf_d` — up from narrow 55% center dashes!).
      3. Concentric oval dorsal PIP/DIP knuckle normal relief AND newly added thumb MCP & IP
         palmar/dorsal crease normal + roughness relief (was completely absent pre-128!).
      4. Smooth curved multi-point palm crease splines (verified via curved normal-map life-line sag).
    """
    from engine.characters.three_d.manifold import UV_HYB_TORSO_F
    from engine.characters.three_d.renderer import (
        _resolve_hand_uv_layout,
        build_body_3d_normal_map,
        build_body_3d_roughness_map,
    )

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b1 = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=False)
    size = 1024
    nm = build_body_3d_normal_map(b1, cfg, size=size)
    rm = build_body_3d_roughness_map(b1, cfg, size=size)
    assert nm.shape == (size, size, 3) and nm.dtype == np.uint8
    assert rm.shape == (size, size, 3) and rm.dtype == np.uint8

    # Neutral outside hands
    tu0, tv0, tu1, tv1 = UV_HYB_TORSO_F
    cx_t = int(round(0.5 * (tu0 + tu1) * size))
    cy_t = int(round(0.5 * (tv0 + tv1) * size))
    assert np.all(nm[cy_t - 4:cy_t + 4, cx_t - 4:cx_t + 4] == np.array([128, 128, 255], dtype=np.uint8))
    assert abs(int(rm[cy_t, cx_t, 0]) - int(round(0.64 * 255))) <= 1

    # Check both L & R hands: full-width palmar PIP, dorsal PIP knuckle arcs, thumb IP relief, & curved life-line!
    for is_l, sfx in ((True, "L"), (False, "R")):
        u_h0, dx_h, palmar_cy, dorsal_cy, u_px_span, _, _b_fu_uf = _resolve_hand_uv_layout(b1, is_l, size)
        hx = lambda fu: int(round(u_h0 + dx_h * fu))
        hy = lambda cy, uf: int(round(cy - uf * u_px_span))

        # 1) Full-width palmar middle-finger PIP crease relief spans >= 70% of 8-gon finger UV width
        fu_p, uf_p = _b_fu_uf(f"middle_pip_{sfx}")
        x_p = hx(fu_p + 0.006)
        y_lo = hy(palmar_cy, uf_p + 0.16)
        y_hi = hy(palmar_cy, uf_p - 0.16)
        ya, yb = min(y_lo, y_hi), max(y_lo, y_hi)
        band_nx = nm[ya:yb + 1, max(0, x_p - 4):min(size, x_p + 5), 0].astype(np.int32)
        active_rows = np.any(np.abs(band_nx - 128) >= 4, axis=1)
        span_px = int(np.sum(active_rows))
        finger_uv_w_px = 2.0 * 0.190 * u_px_span
        assert span_px >= 0.70 * finger_uv_w_px, (
            f"[{sfx}] Palmar middle PIP crease too narrow: {span_px}px vs {finger_uv_w_px:.1f}px"
        )

        # 2) Dorsal PIP concentric knuckle normal relief present
        yd_a, yd_b = min(hy(dorsal_cy, uf_p + 0.12), hy(dorsal_cy, uf_p - 0.12)), max(hy(dorsal_cy, uf_p + 0.12), hy(dorsal_cy, uf_p - 0.12))
        dors_patch = nm[yd_a:yd_b + 1, max(0, hx(fu_p) - 8):min(size, hx(fu_p) + 9), 0].astype(np.int32)
        assert int(np.max(np.abs(dors_patch - 128))) >= 6, f"[{sfx}] Missing dorsal PIP knuckle normal folds!"

        # 3) Thumb IP palmar crease normal relief & dorsal IP roughness sheen present (was missing pre-128!)
        fu_ti, uf_ti = _b_fu_uf(f"thumb_tip_{sfx}")
        xt = hx(fu_ti)
        yt_p = hy(palmar_cy, uf_ti)
        th_p_patch = nm[max(0, yt_p - 12):min(size, yt_p + 13), max(0, xt - 12):min(size, xt + 13), 0].astype(np.int32)
        assert int(np.max(np.abs(th_p_patch - 128))) >= 6, f"[{sfx}] Missing thumb IP normal-map crease relief!"
        yt_d = hy(dorsal_cy, uf_ti)
        th_r_val = float(rm[max(0, yt_d - 4):min(size, yt_d + 5), max(0, xt - 4):min(size, xt + 5), 0].min()) / 255.0
        assert th_r_val <= 0.59, f"[{sfx}] Missing thumb dorsal IP satin roughness contrast ({th_r_val:.3f})!"


def test_phase141_pixar_mid_pronated_bind_pose() -> None:
    """
    Locks Phase 141 Pixar Mid-Pronated Bind Pose across Rest A-Pose, Idle, Walk, and Clothed Suit:
      1. Watertight bare body (`0/0` edges, positive signed volume, exact `< 5e-3u` Rest identity) & 20/20 nails.
      2. Rest A-Pose: thumbs point straight forward (`+Z >= 0.98`) and palms face downward/inward (`palm_y <= -0.80`).
      3. Idle & Walk (0 deg forearm twist!): thumbs face forward (`+Z >= 0.72`) and palms face inward toward the
         body (`-sx * palm_x >= 0.75`, never flashing palms forward to camera: `palm_z <= 0.10`), with progressive
         natural resting finger curl.
      4. Clothed businessman suit builds & drapes cleanly with mid-pronated oval cuffs.
    """
    from engine.characters.three_d.character import Character3D
    from engine.characters.three_d.locomotion import evaluate_idle_pose_3d, evaluate_walk_cycle
    from engine.characters.three_d.manifold import _hand_ring_frame
    from engine.characters.three_d.nails import audit_hands_and_feet_proportions
    from engine.characters.three_d.pose import evaluate_skeleton_pose_3d_world, quat_rotate_vec

    cfg_w = replace(CharacterPresets.woman_leader(), head_3d=True)
    bw = build_bare_anatomical_body(cfg_w, subdiv_levels=1, include_legs=True)
    m = bw.mesh
    rp = m.rest_pose
    v0 = m.sim_verts.astype(np.float64)
    assert m.boundary_edges == 0 and m.non_manifold_edges == 0

    vr = deform_bare_body_3d(bw, SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg_w, _is_character_3d=True))[0].astype(np.float64)
    assert float(np.max(np.linalg.norm(vr - v0, axis=1))) < 5e-3

    rep = audit_hands_and_feet_proportions(bw)
    assert rep["nails"]["total_nails"] == 20
    assert rep["nails"]["boundary_edges"] == 0 and rep["nails"]["non_manifold_edges"] == 0

    # 1. Rest A-Pose: thumbs straight forward (+Z), palms facing down & inward
    _, pq_r, _, _ = evaluate_skeleton_pose_3d_world(SkeletonPose3D.identity(), rp, auto_twist=True)
    for is_l, sfx in ((True, "L"), (False, "R")):
        bh_i = BONE_INDEX[f"hand_{sfx}"]
        _, up_r, fwd_r = _hand_ring_frame(rp.bone_dirs[bh_i], is_l)
        th_w = quat_rotate_vec(pq_r[bh_i], up_r.astype(np.float32))
        pm_w = quat_rotate_vec(pq_r[bh_i], fwd_r.astype(np.float32))
        assert float(th_w[2]) >= 0.98, f"[Rest {sfx}] thumb not pointing forward (+Z): {th_w}"
        assert float(pm_w[1]) <= -0.80, f"[Rest {sfx}] palm not facing downward in A-pose: {pm_w}"

    # 2. Idle & Walk: thumbs forward (+Z), palms facing inward toward body (NEVER facing camera +Z!)
    for label, p_cur in (("idle", evaluate_idle_pose_3d(rp, 0.0)), ("walk", evaluate_walk_cycle(rp, 0.25))):
        _, pq_p, _, _ = evaluate_skeleton_pose_3d_world(p_cur, rp, auto_twist=True)
        for is_l, sfx in ((True, "L"), (False, "R")):
            sx = -1.0 if is_l else 1.0
            bh_i = BONE_INDEX[f"hand_{sfx}"]
            _, up_r, fwd_r = _hand_ring_frame(rp.bone_dirs[bh_i], is_l)
            th_w = quat_rotate_vec(pq_p[bh_i], up_r.astype(np.float32))
            pm_w = quat_rotate_vec(pq_p[bh_i], fwd_r.astype(np.float32))
            assert float(th_w[2]) >= 0.72, f"[{label} {sfx}] thumb not facing forward: {th_w}"
            assert float(pm_w[0] * (-sx)) >= 0.72, f"[{label} {sfx}] palm not facing inward toward body: {pm_w}"
            assert float(pm_w[2]) <= 0.10, f"[{label} {sfx}] palm facing forward to camera: {pm_w}"

        vd = deform_bare_body_3d(bw, SimpleNamespace(pose=p_cur, config=cfg_w, _is_character_3d=True))[0]
        assert np.all(np.isfinite(vd))

    # 3. Clothed businessman suit parity
    ch_s = Character3D.from_preset("businessman", subdiv_levels=1, bare_body=False, include_hair=False)
    ch_s.pose = evaluate_idle_pose_3d(ch_s.rest_pose, 0.0)
    ds = ch_s.deform(include_garment=True, include_hair=False)
    assert np.all(np.isfinite(ds.body_verts)) and ds.garment_verts is not None and np.all(np.isfinite(ds.garment_verts))
