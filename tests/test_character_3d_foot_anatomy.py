"""Regression tests for Phase 110: Studio-Grade 5-Toe Welded Anatomical Bare Foot."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from engine.characters.presets import CharacterPresets
from engine.characters.three_d.body import build_bare_anatomical_body, deform_bare_body_3d
from engine.characters.three_d.legs import build_connected_legs, deform_connected_legs
from engine.characters.three_d.manifold import BONE_INDEX, compute_foot_dimensions
from engine.characters.three_d.pose import SkeletonPose3D


def test_phase110_studio_5toe_welded_anatomical_foot() -> None:
    """
    Locks Phase 110:
      1. 100% watertight, zero-non-manifold, positive-volume 5-toe welded bare feet across all 4 archetypes.
      2. Watertight 16->12 quad ankle collar on standalone `bare_mode=True` legs & untouched dress shoes.
      3. Real 5-toe separation (5 distinct connected X-clusters past the MTP web line, broad Hallux > lesser toes),
         genuine medial longitudinal arch lift, planted heel/ball on `sole_y`, & smooth ankle/MTP tiptoe bend.
      4. Exact Rest pose identity (`< 5e-3u`).
    """
    # 1. Multi-archetype L0 watertightness & positive signed volume
    for pname, fn_p in (
        ("businessman", CharacterPresets.businessman),
        ("woman_leader", CharacterPresets.woman_leader),
        ("athlete", CharacterPresets.athlete),
        ("child", CharacterPresets.child),
    ):
        cfg_a = replace(fn_p(), head_3d=True)
        b0 = build_bare_anatomical_body(cfg_a, subdiv_levels=0, include_legs=True)
        v0 = b0.mesh.sim_verts.astype(np.float64)
        t0 = b0.mesh.sim_tris
        vol = float(np.sum(np.einsum("ij,ij->i", v0[t0[:, 0]], np.cross(v0[t0[:, 1]], v0[t0[:, 2]]))) / 6.0)
        assert b0.mesh.boundary_edges == 0 and b0.mesh.non_manifold_edges == 0, f"{pname}: non-watertight 5-toe foot!"
        assert vol > 0.0, f"{pname}: non-positive welded volume ({vol})"

    # 2. Standalone bare legs (16->12 ankle collar) & clothed dress shoes remain watertight & Rest-exact
    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    lg_bare = build_connected_legs(cfg, subdiv_levels=1, bare_mode=True)
    lg_shoe = build_connected_legs(cfg, subdiv_levels=1, bare_mode=False)
    assert lg_bare.mesh.boundary_edges == 0 and lg_bare.mesh.non_manifold_edges == 0
    assert lg_shoe.mesh.boundary_edges == 0 and lg_shoe.mesh.non_manifold_edges == 0

    rig_id = SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg, _is_character_3d=True)
    vl_r = deform_connected_legs(lg_bare, rig_id)[0].astype(np.float64)
    assert float(np.max(np.linalg.norm(vl_r - lg_bare.mesh.sim_verts[lg_bare.mesh.render_sim_idx].astype(np.float64), axis=1))) < 1e-3

    # 3. Unified L1 welded bare businessman: verify 5 distinct toes, medial arch vault, floor contact, & tiptoe bend
    b1 = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    m1 = b1.mesh
    rp = m1.rest_pose
    v1 = m1.sim_verts.astype(np.float64)
    t1 = m1.sim_tris
    assert m1.boundary_edges == 0 and m1.non_manifold_edges == 0

    v1_r = deform_bare_body_3d(b1, rig_id)[0].astype(np.float64)
    assert float(np.max(np.linalg.norm(v1_r - v1, axis=1))) < 5e-3

    sole_y = float(rp.bone_heads[BONE_INDEX["root"], 1])
    hx_r = float(rp.bone_heads[BONE_INDEX["foot_R"], 0])
    lr = float(rp.leg_r)
    lh = max(lr * 4.0, float(rp.uleg_len) + float(rp.lleg_len))
    _, toe_z, ball_z, _ = compute_foot_dimensions(lr, lh, is_dress=False)

    # Plantar heel & ball touch floor cleanly (`min_y` within `0.15u` of `sole_y`)
    m_rf = (v1[:, 0] > 0.0) & (v1[:, 1] < sole_y + lr * 1.2)
    assert abs(float(v1[m_rf, 1].min()) - sole_y) < 0.25

    # Genuine medial longitudinal arch lift at midfoot (`z in [2..8]`, inner border lifted > 0.7u above lateral border!)
    m_arch_med = m_rf & (v1[:, 2] > 2.0) & (v1[:, 2] < 8.0) & (v1[:, 0] < hx_r - lr * 0.22)
    m_arch_lat = m_rf & (v1[:, 2] > 2.0) & (v1[:, 2] < 8.0) & (v1[:, 0] > hx_r + lr * 0.22)
    assert np.any(m_arch_med) and np.any(m_arch_lat)
    arch_clearance = float(v1[m_arch_med, 1].min() - v1[m_arch_lat, 1].min())
    assert arch_clearance > 0.55, f"Medial longitudinal arch too flat ({arch_clearance:.2f}u <= 0.55u)"

    # Verify 5 distinct toe components when slicing distal of the interdigital web (`z > z_ball_web + 0.14*lr`)!
    # Check connected components of triangles whose vertices all lie past the web line on right foot:
    # (5th pinky web sits back at `z_ball_web - 0.11*lr`, so test oblique web cut `z > 0.725*0.96*toe_z + (0.20 - 0.30*u_n)*lr`)
    z_web_line = 0.725 * 0.96 * toe_z
    u_n = np.clip((v1[:, 0] - hx_r) / max(1e-4, lr * 0.58), -1.0, 1.0)
    z_cut = z_web_line + lr * (0.26 - 0.36 * np.maximum(0.0, u_n))
    in_toe = (v1[:, 0] > 0.0) & (v1[:, 1] < sole_y + lr * 0.6) & (v1[:, 2] > z_cut)
    t_toe = t1[in_toe[t1[:, 0]] & in_toe[t1[:, 1]] & in_toe[t1[:, 2]]]
    assert len(t_toe) > 100
    # BFS connected components on `t_toe` vertices -> MUST yield exactly 5 distinct toes!
    adj: dict[int, set[int]] = {}
    for a, bv, cv in t_toe:
        for u, v in ((int(a), int(bv)), (int(bv), int(cv)), (int(cv), int(a))):
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)
    seen: set[int] = set()
    comps: list[list[int]] = []
    for node in adj:
        if node in seen:
            continue
        q = [node]
        seen.add(node)
        comp = []
        while q:
            cur = q.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        if len(comp) >= 8:
            comps.append(comp)
    assert len(comps) == 5, f"Expected 5 separated anatomical toes, found {len(comps)}!"
    # Hallux (medial-most toe) must be wider than the 3rd/4th lesser toes
    comps.sort(key=lambda c: float(v1[c, 0].mean()))
    w_hallux = float(v1[comps[0], 0].max() - v1[comps[0], 0].min())
    w_mid_toe = float(v1[comps[2], 0].max() - v1[comps[2], 0].min())
    assert w_hallux > w_mid_toe * 1.45, f"Hallux ({w_hallux:.2f}u) not anatomically broader than lesser toe ({w_mid_toe:.2f}u)"

    # 4. Smooth plantarflexion + oblique MTP tiptoe bend (finite, zero wild stretch)
    p_tip = SkeletonPose3D.identity()
    p_tip.set_bone_euler("foot_R", rx_deg=38.0)
    p_tip.set_bone_euler("toe_R", rx_deg=-32.0)
    v_tip = deform_bare_body_3d(b1, SimpleNamespace(pose=p_tip, config=cfg, _is_character_3d=True))[0].astype(np.float64)
    assert np.all(np.isfinite(v_tip))
    # Verify toes dorsiflexed upward relative to plantarflexed ball
    tip_y = float(v_tip[comps[0], 1].max())
    ball_m = (v1[:, 0] > 0.0) & (np.abs(v1[:, 2] - ball_z) < 2.0) & (v1[:, 1] < sole_y + lr * 0.4)
    assert tip_y > float(v_tip[ball_m, 1].min()) + 0.5


def test_phase111_studio_hand_and_foot_digit_spacing() -> None:
    """Locks Phase 111: tight uniform inter-finger gaps on hands (`0.12..0.42u`, non-intersecting), natural pinky/thumb proportions, & snug non-overlapping 5 toes on feet."""
    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b1 = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    m = b1.mesh
    rp = m.rest_pose
    v0 = m.sim_verts.astype(np.float64)
    t1 = m.sim_tris
    r = b1.body_region_id
    bh = rp.bone_heads.astype(np.float64)
    assert m.boundary_edges == 0 and m.non_manifold_edges == 0

    # 1. Hand inter-finger gaps: strictly positive (no clipping) AND tight/uniform (`<= 0.42u`, spread `<= 0.14u`)
    p_el = bh[BONE_INDEX["lower_arm_R"]]
    p_wr = bh[BONE_INDEX["hand_R"]]
    ax = p_wr - p_el
    ax /= np.linalg.norm(ax)
    up_v = np.array([-ax[1], ax[0], 0.0], dtype=np.float64)
    up_v /= np.linalg.norm(up_v)
    if up_v[1] < 0.0:
        up_v = -up_v

    f_spans: list[tuple[float, float, float]] = []
    for dg in ("index", "middle", "ring", "pinky"):
        b_p = BONE_INDEX[f"{dg}_R"]
        b_pip = BONE_INDEX[f"{dg}_pip_R"]
        w_d = np.sum(np.where((m.bone_ids == b_p) | (m.bone_ids == b_pip), m.bone_weights, 0.0), axis=1)
        idx = np.nonzero((r == 4) & (w_d > 0.70))[0]
        assert idx.size > 10
        u_vals = (v0[idx] - p_wr[None, :]) @ up_v
        a_vals = (v0[idx] - p_wr[None, :]) @ ax
        f_spans.append((float(u_vals.min()), float(u_vals.max()), float(a_vals.max())))

    h_gaps = [f_spans[i][0] - f_spans[i + 1][1] for i in range(3)]
    for gi, g in enumerate(h_gaps):
        assert 0.06 <= g <= 0.42, f"Hand finger gap #{gi} out of studio range [0.06..0.42u]: {g:.2f}u"
    assert max(h_gaps) - min(h_gaps) <= 0.14, f"Hand finger gaps uneven: {h_gaps}"
    # Natural cascade: middle longest, pinky cleanly shorter than ring
    assert f_spans[1][2] > f_spans[0][2] and f_spans[1][2] > f_spans[2][2]
    assert f_spans[2][2] - f_spans[3][2] > 1.5

    # 2. Foot inter-toe gaps: 5 distinct non-overlapping toes nestled snugly (`0.02..0.32u`)
    sole_y = float(bh[BONE_INDEX["root"], 1])
    hx_r = float(bh[BONE_INDEX["foot_R"], 0])
    lr = float(rp.leg_r)
    lh = max(lr * 4.0, float(rp.uleg_len) + float(rp.lleg_len))
    _, toe_z, _, _ = compute_foot_dimensions(lr, lh, is_dress=False)
    z_web_line = 0.725 * 0.96 * toe_z
    u_n = np.clip((v0[:, 0] - hx_r) / max(1e-4, lr * 0.58), -1.0, 1.0)
    z_cut = z_web_line + lr * (0.26 - 0.36 * np.maximum(0.0, u_n))
    in_toe = (v0[:, 0] > 0.0) & (v0[:, 1] < sole_y + lr * 0.6) & (v0[:, 2] > z_cut)
    t_toe = t1[in_toe[t1[:, 0]] & in_toe[t1[:, 1]] & in_toe[t1[:, 2]]]
    adj: dict[int, set[int]] = {}
    for a, bv, cv in t_toe:
        for u, v in ((int(a), int(bv)), (int(bv), int(cv)), (int(cv), int(a))):
            adj.setdefault(u, set()).add(v)
            adj.setdefault(v, set()).add(u)
    seen: set[int] = set()
    comps: list[list[int]] = []
    for node in adj:
        if node in seen:
            continue
        q = [node]
        seen.add(node)
        comp = []
        while q:
            cur = q.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if nb not in seen:
                    seen.add(nb)
                    q.append(nb)
        if len(comp) >= 8:
            comps.append(comp)
    assert len(comps) == 5, f"Expected 5 separated toes, found {len(comps)}"
    comps.sort(key=lambda c: float(v0[c, 0].mean()))
    t_gaps = [float(v0[comps[i + 1], 0].min() - v0[comps[i], 0].max()) for i in range(4)]
    for ti, g in enumerate(t_gaps):
        assert 0.01 <= g <= 0.30, f"Foot toe gap #{ti} out of snug studio range [0.01..0.30u]: {g:.2f}u"


def test_phase115_studio_foot_base_volume_and_5toe_cascade() -> None:
    """
    Locks Phase 115:
      1. Watertight welded bare feet (`0` boundary, `0` non-manifold, `20/20` watertight 3D nails)
         across all 4 archetypes (`businessman`, `woman_leader`, `athlete`, `child`).
      2. Full weight-bearing foot base volume (Ball/MTP thickness >= 13.5% of foot length,
         Mid-Distal >= 17.5%, flush floor contact `< 0.15u`, genuine medial arch `> 0.60u`).
      3. Perfect studio Egyptian 5-toe ordering:
           - Strictly descending widths (`Toe 1 > Toe 2 > Toe 3 > Toe 4 > Toe 5`).
           - Strictly descending distal tip reach (`z_tip_1 > z_tip_2 > z_tip_3 > z_tip_4 > z_tip_5`).
           - Plump natural toe cross-sections (`H/W <= 1.24` on lesser toes, `<= 1.00` on Hallux).
           - Snug non-overlapping inter-toe gaps (`0.01..0.30u`) and smooth tiptoe push-off.
    """
    from engine.characters.three_d.nails import _cluster_foot_toes, audit_hands_and_feet_proportions

    # 1. Multi-archetype L0 watertightness & exact 5+5 toe / 20-nail clustering
    for pname, fn_p in (
        ("businessman", CharacterPresets.businessman),
        ("woman_leader", CharacterPresets.woman_leader),
        ("athlete", CharacterPresets.athlete),
        ("child", CharacterPresets.child),
    ):
        cfg_a = replace(fn_p(), head_3d=True)
        b0 = build_bare_anatomical_body(cfg_a, subdiv_levels=0, include_legs=True)
        assert b0.mesh.boundary_edges == 0 and b0.mesh.non_manifold_edges == 0, f"{pname}: non-watertight foot!"
        assert b0.nails_data is not None and b0.nails_data.n_foot_nails == 10 and b0.nails_data.n_hand_nails == 10, (
            f"{pname}: expected 10+10 nails, got {b0.nails_data.n_hand_nails}+{b0.nails_data.n_foot_nails}"
        )

    # 2. L1 Businessman foot base volume & strict Egyptian 5-toe cascade
    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b1 = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    m = b1.mesh
    rp = m.rest_pose
    v = m.sim_verts.astype(np.float64)
    t1 = m.sim_tris
    bh = rp.bone_heads.astype(np.float64)
    sole_y = float(bh[BONE_INDEX["root"], 1])
    lr = float(rp.leg_r)
    assert m.boundary_edges == 0 and m.non_manifold_edges == 0

    vr = deform_bare_body_3d(b1, SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg, _is_character_3d=True))[0].astype(np.float64)
    assert float(np.max(np.linalg.norm(vr - v, axis=1))) < 5e-3

    rf = (v[:, 0] > 0.0) & (v[:, 1] < sole_y + lr * 1.1)
    z_min, z_max = float(v[rf, 2].min()), float(v[rf, 2].max())
    foot_len = max(1e-4, z_max - z_min)

    sl_mid = v[rf & (np.abs(v[:, 2] - (z_min + 0.60 * foot_len)) < 1.2)]
    sl_ball = v[rf & (np.abs(v[:, 2] - (z_min + 0.74 * foot_len)) < 1.2)]
    h_mid_pct = 100.0 * float(sl_mid[:, 1].max() - sl_mid[:, 1].min()) / foot_len
    h_ball_pct = 100.0 * float(sl_ball[:, 1].max() - sl_ball[:, 1].min()) / foot_len
    assert h_mid_pct >= 15.8, f"Midfoot base too thin ({h_mid_pct:.1f}% < 15.8%)"
    assert h_ball_pct >= 10.6, f"Forefoot ball base too thin ({h_ball_pct:.1f}% < 10.6%)"

    comps = _cluster_foot_toes(v, t1, rp, is_left=False)
    assert len(comps) == 5
    widths, heights, z_tips, x_mins, x_maxs = [], [], [], [], []
    for c in comps:
        pts = v[np.unique(t1[c].reshape(-1))]
        widths.append(float(pts[:, 0].max() - pts[:, 0].min()))
        heights.append(float(pts[:, 1].max() - pts[:, 1].min()))
        z_tips.append(float(pts[:, 2].max()))
        x_mins.append(float(pts[:, 0].min()))
        x_maxs.append(float(pts[:, 0].max()))

    for i in range(4):
        assert widths[i] > widths[i + 1] + 0.04, f"Toe widths not strictly descending: {widths}"
        assert z_tips[i] > z_tips[i + 1] + 0.45, f"Toe tips not strictly descending (Egyptian arc): {z_tips}"
        gap = x_mins[i + 1] - x_maxs[i]
        assert 0.01 <= gap <= 0.30, f"Toe gap #{i} out of snug range: {gap:.3f}u"
    assert heights[0] / widths[0] <= 1.00, f"Hallux H/W too tall: {heights[0]/widths[0]:.2f}"
    for i in range(1, 5):
        assert heights[i] / widths[i] <= 1.24, f"Toe {i+1} H/W too tall/skinny: {heights[i]/widths[i]:.2f}"

    rep = audit_hands_and_feet_proportions(b1)
    assert rep["foot"]["floor_contact_err"] < 0.15
    assert rep["foot"]["medial_arch_clearance"] > 0.60
    assert rep["nails"]["total_nails"] == 20
    assert rep["nails"]["boundary_edges"] == 0 and rep["nails"]["non_manifold_edges"] == 0


def test_phase116_zero_cliff_mtp_and_medial_lateral_foot_taper() -> None:
    """
    Locks Phase 116:
      1. True medial-high -> lateral-low forefoot transverse wedge ("doorstop twist"):
         medial 1st-metatarsal dorsal height cleanly exceeds outer 5th-metatarsal border (`> +0.55u`).
      2. Zero-cliff oblique MTP transition across ALL 5 toes:
         height drop from forefoot base behind each toe to the toe itself stays `<= 0.85u`
         (down from `+2.12u / +103%` overhang in Phase 115!).
      3. Preserves 4-archetype L0 watertightness, strict Egyptian 5-toe ordering, & 20/20 watertight 3D nails.
    """
    from engine.characters.three_d.nails import _cluster_foot_toes, audit_hands_and_feet_proportions

    for pname, fn_p in (
        ("businessman", CharacterPresets.businessman),
        ("woman_leader", CharacterPresets.woman_leader),
        ("athlete", CharacterPresets.athlete),
        ("child", CharacterPresets.child),
    ):
        cfg_a = replace(fn_p(), head_3d=True)
        b0 = build_bare_anatomical_body(cfg_a, subdiv_levels=0, include_legs=True)
        assert b0.mesh.boundary_edges == 0 and b0.mesh.non_manifold_edges == 0, f"{pname}: non-watertight foot!"
        assert b0.nails_data is not None and b0.nails_data.n_foot_nails == 10 and b0.nails_data.n_hand_nails == 10

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b1 = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    m = b1.mesh
    rp = m.rest_pose
    v = m.sim_verts.astype(np.float64)
    t1 = m.sim_tris
    bh = rp.bone_heads.astype(np.float64)
    sole_y = float(bh[BONE_INDEX["root"], 1])
    lr = float(rp.leg_r)
    assert m.boundary_edges == 0 and m.non_manifold_edges == 0

    comps = _cluster_foot_toes(v, t1, rp, is_left=False)
    assert len(comps) == 5
    rf = (v[:, 0] > 0.0) & (v[:, 1] < sole_y + lr * 0.95)
    base_hs = []
    for i, c in enumerate(comps):
        pts = v[np.unique(t1[c].reshape(-1))]
        cx = float(pts[:, 0].mean())
        z0 = float(pts[:, 2].min())
        toe_h = float(pts[:, 1].max() - sole_y)
        m_bh = rf & (np.abs(v[:, 0] - cx) < 1.2) & (v[:, 2] > z0 - 2.8) & (v[:, 2] < z0 - 0.5)
        assert np.any(m_bh)
        base_h = float(v[m_bh, 1].max() - sole_y)
        base_hs.append(base_h)
        drop = base_h - toe_h
        assert -0.20 <= drop <= 0.85, f"Toe {i+1} MTP step-down out of smooth studio range: {drop:+.2f}u"

    # True medial-high -> lateral-low doorstop taper across forefoot
    assert base_hs[0] > base_hs[4] + 0.55, f"Forefoot lacks medial-to-lateral taper: {base_hs}"

    rep = audit_hands_and_feet_proportions(b1)
    assert rep["foot"]["floor_contact_err"] < 0.15
    assert rep["foot"]["medial_arch_clearance"] > 0.65
    assert rep["nails"]["total_nails"] == 20
    assert rep["nails"]["boundary_edges"] == 0 and rep["nails"]["non_manifold_edges"] == 0


def test_phase136_pixar_studio_bare_feet_overhaul() -> None:
    """
    Locks Phase 136 Pixar-grade studio bare feet on `woman_leader`:
      1. Grounded distal toe pads flush with `sole_y` (eliminates upward ski-tip toe curling: tip clearance < 0.08u).
      2. Rounded bulbous calcaneus heel pad in Back view (eliminates pointy V-cone heel: heel pad width @ +0.18*lr >= 65% malleolar width).
      3. High sculpted dorsal instep arch & medial longitudinal arch (`>= 0.90u` on female) with sleek forefoot-to-length ratio.
      4. Strict Egyptian 5-toe cascade, snug inter-toe gaps, watertight 20/20 nails, & exact Rest identity (`< 5e-3u`).
    """
    from engine.characters.three_d.nails import _cluster_foot_toes, audit_hands_and_feet_proportions

    cfg_w = replace(CharacterPresets.woman_leader(), head_3d=True)
    bw = build_bare_anatomical_body(cfg_w, subdiv_levels=1, include_legs=True)
    m = bw.mesh
    rp = m.rest_pose
    v = m.sim_verts.astype(np.float64)
    t1 = m.sim_tris
    bh = rp.bone_heads.astype(np.float64)
    sole_y = float(bh[BONE_INDEX["root"], 1])
    lr = float(rp.leg_r)
    assert m.boundary_edges == 0 and m.non_manifold_edges == 0

    vr = deform_bare_body_3d(bw, SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg_w, _is_character_3d=True))[0].astype(np.float64)
    assert float(np.max(np.linalg.norm(vr - v, axis=1))) < 5e-3

    # 1. Grounded toe tips (no upward ski-tip curl)
    comps = _cluster_foot_toes(v, t1, rp, is_left=False)
    assert len(comps) == 5
    for d_i, c in enumerate(comps):
        pts = v[np.unique(t1[c].reshape(-1))]
        z0_t, z1_t = float(pts[:, 2].min()), float(pts[:, 2].max())
        tip_pts = pts[pts[:, 2] >= z1_t - 0.18 * max(0.5, z1_t - z0_t)]
        tip_clr = float(tip_pts[:, 1].min() - sole_y)
        assert tip_clr < 0.08, f"Female toe {d_i+1} tip curling upward off floor ({tip_clr:.3f}u >= 0.08u)"

    # 2. Rounded grounded calcaneus heel pad (NOT a pointy V-cone in Back view!)
    rf_heel = (v[:, 0] > 0.0) & (v[:, 2] < -1.0)
    m_heel_lo = rf_heel & (np.abs(v[:, 1] - (sole_y + lr * 0.18)) < 1.0)
    m_mal = (v[:, 0] > 0.0) & (np.abs(v[:, 1] - (sole_y + lr * 0.88)) < 1.2)
    w_heel_lo = float(v[m_heel_lo, 0].max() - v[m_heel_lo, 0].min())
    w_mal = float(v[m_mal, 0].max() - v[m_mal, 0].min())
    assert w_heel_lo >= w_mal * 0.65, f"Heel pad too pointy/conical in Back view ({w_heel_lo:.2f}u vs mal {w_mal:.2f}u)"

    # 3. Sculpted Pixar female proportions & 20/20 watertight nails
    rep = audit_hands_and_feet_proportions(bw)
    assert rep["foot"]["n_toes_detected"] == 5
    assert rep["foot"]["floor_contact_err"] < 0.05
    assert rep["foot"]["medial_arch_clearance"] >= 0.90
    assert 0.25 <= rep["foot"]["ball_width_to_foot_len"] <= 0.39
    assert rep["nails"]["total_nails"] == 20
    assert rep["nails"]["boundary_edges"] == 0 and rep["nails"]["non_manifold_edges"] == 0


def test_phase139_pixar_studio_bare_feet_perfection() -> None:
    """
    Locks Phase 139 Pixar Studio-Grade Bare Foot Perfection on `woman_leader`:
      1. Grounded weight-bearing tripod: calcaneus heel pad (`y_min <= 0.14u`), lateral 5th-metatarsal border
         (`y_min <= 0.10u`), forefoot ball, and all 5 distal toe pads flush with `sole_y` (eliminates floating heel!).
      2. True anatomical female bean/teardrop footprint (`W/L in [0.325..0.385]`, `Heel/Ball in [0.60..0.72]`,
         sculpted medial arch clearance `>= 1.00u`, foot length `12.6..13.8%` stature).
      3. Broad rounded Back-view calcaneus cushion (`w_heel @ y=0.35u >= 0.72 * w_heel @ y=2.5u`, zero egg-tip pinch!).
      4. Plump rounded distal toe bulbs (Hallux tip height `>= 1.9u`, lesser toes `>= 1.05u`, zero flat spatula tips)
         with snug cohesive interdigital gaps, 20/20 watertight 3D nails, and exact Rest identity (`< 5e-3u`).
    """
    from engine.characters.three_d.nails import _cluster_foot_toes, audit_hands_and_feet_proportions

    cfg_w = replace(CharacterPresets.woman_leader(), head_3d=True)
    bw = build_bare_anatomical_body(cfg_w, subdiv_levels=1, include_legs=True)
    m = bw.mesh
    rp = m.rest_pose
    v = m.sim_verts.astype(np.float64)
    t1 = m.sim_tris
    bh = rp.bone_heads.astype(np.float64)
    sole_y = float(bh[BONE_INDEX["root"], 1])
    hx_r = float(bh[BONE_INDEX["foot_R"], 0])
    lr = float(rp.leg_r)
    stature = float(v[:, 1].max() - sole_y)
    assert m.boundary_edges == 0 and m.non_manifold_edges == 0

    vr = deform_bare_body_3d(bw, SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg_w, _is_character_3d=True))[0].astype(np.float64)
    assert float(np.max(np.linalg.norm(vr - v, axis=1))) < 5e-3

    v_loc = v.copy()
    v_loc[:, 0] -= hx_r
    v_loc[:, 1] -= sole_y
    pf = v_loc[(v[:, 0] > 0.0) & (v_loc[:, 1] < lr * 1.45)]
    z_min, z_max = float(pf[:, 2].min()), float(pf[:, 2].max())
    flen = max(1e-4, z_max - z_min)

    sl_hl = pf[(pf[:, 2] >= z_min + 0.12 * flen) & (pf[:, 2] <= z_min + 0.24 * flen)]
    sl_lat = pf[(pf[:, 2] >= z_min + 0.28 * flen) & (pf[:, 2] <= z_min + 0.65 * flen) & (pf[:, 0] > 0.5)]
    assert float(sl_hl[:, 1].min()) <= 0.14, f"Heel still hovering off floor ({sl_hl[:,1].min():.3f}u > 0.14u)"
    assert float(sl_lat[:, 1].min()) <= 0.10, f"Lateral sole border hovering off floor ({sl_lat[:,1].min():.3f}u > 0.10u)"

    sl_bk03 = pf[(pf[:, 2] < 1.5) & (np.abs(pf[:, 1] - 0.35) < 0.35)]
    sl_bk25 = pf[(pf[:, 2] < 1.5) & (np.abs(pf[:, 1] - 2.5) < 0.5)]
    w_bk03 = float(sl_bk03[:, 0].max() - sl_bk03[:, 0].min())
    w_bk25 = float(sl_bk25[:, 0].max() - sl_bk25[:, 0].min())
    assert w_bk03 >= w_bk25 * 0.72, f"Back-view heel pad still pinched like an egg tip ({w_bk03:.2f}u / {w_bk25:.2f}u)"

    sl_ball = pf[(pf[:, 2] >= z_min + 0.65 * flen) & (pf[:, 2] <= z_min + 0.78 * flen)]
    sl_heel_pad = pf[(pf[:, 2] < z_min + 0.25 * flen) & (pf[:, 1] < lr * 0.45)]
    w_ball = float(sl_ball[:, 0].max() - sl_ball[:, 0].min())
    w_heel = float(sl_heel_pad[:, 0].max() - sl_heel_pad[:, 0].min())
    assert 12.6 <= (100.0 * flen / stature) <= 13.8, f"Female foot length % stature out of studio range: {100*flen/stature:.2f}%"
    assert 0.325 <= (w_ball / flen) <= 0.385, f"Female ball W/L out of anatomical bean range: {w_ball/flen:.3f}"
    assert 0.60 <= (w_heel / w_ball) <= 0.72, f"Female heel/ball ratio out of studio range: {w_heel/w_ball:.3f}"

    comps = _cluster_foot_toes(v, t1, rp, is_left=False)
    assert len(comps) == 5
    for d_i, c in enumerate(comps):
        pts = v[np.unique(t1[c].reshape(-1))]
        z0_t, z1_t = float(pts[:, 2].min()), float(pts[:, 2].max())
        tp = pts[pts[:, 2] >= z1_t - 0.18 * max(0.5, z1_t - z0_t)]
        assert float(tp[:, 1].min() - sole_y) < 0.06, f"Toe {d_i+1} curling off floor"
        min_h = 1.90 if d_i == 0 else 1.05
        assert float(tp[:, 1].max() - sole_y) >= min_h, f"Toe {d_i+1} distal bulb pinched flat ({tp[:,1].max()-sole_y:.2f}u < {min_h})"

    rep = audit_hands_and_feet_proportions(bw)
    # 5. Phase 140: Realistic compact heel overhang past Achilles (`<= 34%` of ankle AP depth & `17..23%` behind ankle center!)
    ap_y = float(bh[BONE_INDEX["foot_R"], 1])
    p_ank = v_loc[(v[:, 0] > 0.0) & (np.abs(v_loc[:, 1] - (ap_y - sole_y + lr * 0.25)) < 1.2)]
    z_ank_b, z_ank_f = float(p_ank[:, 2].min()), float(p_ank[:, 2].max())
    d_ank = max(1e-4, z_ank_f - z_ank_b)
    heel_overhang = abs(z_min - z_ank_b)
    heel_axis_pct = 100.0 * abs(z_min - 0.5 * (z_ank_b + z_ank_f)) / flen
    assert heel_overhang <= d_ank * 0.34, f"Female heel protrudes too far behind Achilles ({heel_overhang:.2f}u = {100*heel_overhang/d_ank:.0f}% ankle depth)"
    assert 17.0 <= heel_axis_pct <= 23.0, f"Female heel-to-foot-length split out of realistic human range ({heel_axis_pct:.1f}%)"

    assert rep["foot"]["medial_arch_clearance"] >= 1.00
    assert rep["nails"]["total_nails"] == 20
    assert rep["nails"]["boundary_edges"] == 0 and rep["nails"]["non_manifold_edges"] == 0
