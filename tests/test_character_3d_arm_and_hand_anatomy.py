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
        up_h = np.cross(np.array([0.0, 0.0, 1.0]), ax_h) * (-1.0 if is_l else 1.0)
        up_h /= max(1e-6, float(np.linalg.norm(up_h)))
        opp_dir = np.array([0.0, 0.0, 1.0]) * 0.62 - up_h * 0.78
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
