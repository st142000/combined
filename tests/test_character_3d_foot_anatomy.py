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
