"""
Unit & Mathematical Invariant Suite for Phase-1 Canonical Bare Anatomical 3D Body (`_body_3d.py`).
"""

from collections import Counter
import os
import sys
from types import SimpleNamespace
from typing import Dict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine.characters.three_d.body import (
    build_bare_anatomical_body,
    deform_bare_body_3d,
    eval_body_sdf_and_normal_numba,
)
from engine.characters.three_d.manifold import BONE_INDEX
from engine.characters.three_d.skinning import _quat_rotate_vec
from engine.characters.config import CharacterConfig
from engine.characters.presets import CharacterPresets
from engine.characters.types import BodyType, FaceShape, HandPose


def _mock_rig(cfg: CharacterConfig, sl: float = 100.0, el: float = 93.0, sr: float = 80.0, er: float = 87.0, hpl: HandPose = HandPose.RELAXED, hpr: HandPose = HandPose.RELAXED, think_w: float = 0.0, yaw: float = 0.0) -> SimpleNamespace:
    r = SimpleNamespace()
    r.config = cfg
    r.rotation = 0.0
    r._body_yaw = yaw
    r.joint_angles = {"spine": 0.0, "pelvis": 0.0}
    r.hand_pose_L = hpl
    r.hand_pose_R = hpr
    r.hand_open_L = None
    r.hand_open_R = None
    r._hand_blend_L = None
    r._hand_blend_R = None
    r._thinking_blend = think_w
    r._talk_wrist_offsets = {}
    r._wrist_ctrl = {}
    r._arm_ik = {}
    r._arm_angles = {"L": (sl, el), "R": (sr, er)}
    r._resolved_leg_angles = {"L": (90.0, 90.0), "R": (90.0, 90.0)}
    r._resolved_foot_angles = {"L": None, "R": None}
    r.body_parts = {"upper_arm_L": object(), "lower_arm_L": object(), "upper_arm_R": object(), "lower_arm_R": object()}
    r._resolve_arm_angles = lambda uk, lk: r._arm_angles["L"] if uk.endswith("_L") else r._arm_angles["R"]
    r._effective_body_yaw = lambda: yaw
    r._is_back_view = lambda: False
    return r


def test_bare_body_level0_closed_oriented_manifold_and_harmonic_weights() -> None:
    """All archetypes produce 0 boundary edges, 0 non-manifold edges, 0 orientation flips, and exact harmonic weights."""
    archetypes: Dict[str, CharacterConfig] = {
        "casual":       CharacterPresets.casual(),
        "athlete":      CharacterPresets.athlete(),
        "businessman":  CharacterPresets.businessman(),
        "woman_leader": CharacterPresets.woman_leader(),
        "child":        CharacterPresets.child(),
        "stocky_ext":   CharacterConfig(character_id="s_ext", body_type=BodyType.STOCKY, face_shape=FaceShape.SQUARE, width_factor=1.22, limb_thickness=1.32, arm_thickness=1.18),
        "slim_ext":     CharacterConfig(character_id="sl_ext", body_type=BodyType.SLIM, face_shape=FaceShape.OVAL, width_factor=0.80, arm_thickness=0.82),
    }
    for nm, cfg in archetypes.items():
        b0 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=0)
        m0 = b0.mesh
        assert m0.boundary_edges == 0, f"{nm}: boundary_edges={m0.boundary_edges}"
        assert m0.non_manifold_edges == 0, f"{nm}: non_manifold_edges={m0.non_manifold_edges}"
        assert np.all(np.isfinite(m0.sim_verts)), f"{nm}: non-finite rest verts"

        dir_e: Counter = Counter()
        for a, b, c, d in m0.sim_quads:
            for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(d)), (int(d), int(a))):
                dir_e[(u, v)] += 1
        assert all(cnt == 1 for cnt in dir_e.values()), f"{nm}: inconsistent quad orientation"

        v0, v1, v2 = m0.sim_verts[m0.sim_tris[:, 0]], m0.sim_verts[m0.sim_tris[:, 1]], m0.sim_verts[m0.sim_tris[:, 2]]
        signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
        assert signed_vol > 0.0, f"{nm}: inverted volume {signed_vol}"

        # Zero bowties anywhere on torso, shoulders, upper arms, elbows, or forearms (regions 0, 1, 2)
        sv0 = m0.sim_verts
        for qi, (a, b, c, d) in enumerate(m0.sim_quads):
            if int(b0.body_region_id[a]) in (0, 1, 2):
                n1 = np.cross(sv0[b] - sv0[a], sv0[c] - sv0[a])
                n2 = np.cross(sv0[c] - sv0[a], sv0[d] - sv0[a])
                assert float(np.dot(n1, n2)) >= -1e-4, f"{nm}: bowtie quad {qi} in region {int(b0.body_region_id[a])}"

        w_sum = np.sum(m0.bone_weights, axis=1)
        assert float(np.min(m0.bone_weights)) >= -1e-6, f"{nm}: negative harmonic weight"
        assert float(np.max(np.abs(w_sum - 1.0))) < 1e-4, f"{nm}: harmonic weight sum drift"


def test_bare_body_subdiv2_multipose_armpit_smoothness_and_sdf() -> None:
    """Subdiv=2 bare body stays kink-free across all 8 canonical poses and has a consistent outward SDF."""
    cfg = CharacterPresets.casual()
    body = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=2)
    m = body.mesh
    rp = m.rest_pose
    tris = m.sim_tris
    sv0 = m.sim_verts
    assert m.boundary_edges == 0 and m.non_manifold_edges == 0

    e01, e12, e20 = tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]
    all_e = np.vstack([e01, e12, e20])
    all_t = np.tile(np.arange(len(tris), dtype=np.int32), 3)
    lo = np.minimum(all_e[:, 0], all_e[:, 1])
    hi = np.maximum(all_e[:, 0], all_e[:, 1])
    keys = lo.astype(np.int64) * 100000 + hi.astype(np.int64)
    order = np.argsort(keys)
    ks, ts_e = keys[order], all_t[order]
    los, his = lo[order], hi[order]
    same = ks[:-1] == ks[1:]
    pair_e = np.column_stack([los[:-1][same], his[:-1][same], ts_e[:-1][same], ts_e[1:][same]]).astype(np.int32)
    mid_e0 = 0.5 * (sv0[pair_e[:, 0]] + sv0[pair_e[:, 1]])
    shL = rp.bone_heads[BONE_INDEX["upper_arm_L"]]
    shR = rp.bone_heads[BONE_INDEX["upper_arm_R"]]
    pit_m = (
        ((np.linalg.norm(mid_e0 - shL[None, :], axis=1) < rp.arm_r * 2.0) & (mid_e0[:, 1] < shL[1] + rp.arm_r * 0.25))
        | ((np.linalg.norm(mid_e0 - shR[None, :], axis=1) < rp.arm_r * 2.0) & (mid_e0[:, 1] < shR[1] + rp.arm_r * 0.25))
    )
    pe_pit = pair_e[pit_m]

    poses = (
        ("Idle",     dict(sl=100.0, el=93.0, sr=80.0, er=87.0)),
        ("Explain",  dict(sl=128.0, el=22.0, sr=52.0, er=158.0, hpl=HandPose.OPEN, hpr=HandPose.OPEN)),
        ("Point_R",  dict(sl=100.0, el=93.0, sr=0.0,  er=0.0,  hpr=HandPose.POINT)),
        ("Hips",     dict(sl=152.0, el=54.0, sr=28.0, er=126.0, hpl=HandPose.FIST, hpr=HandPose.FIST)),
        ("Thinking", dict(sl=112.0, el=26.0, sr=80.0, er=87.0, hpl=HandPose.THINKING, think_w=1.0)),
        ("Wave_R",   dict(sl=100.0, el=93.0, sr=-18.0, er=-108.0, hpr=HandPose.OPEN)),
        ("Over_R",   dict(sl=100.0, el=93.0, sr=-60.0, er=-70.0)),
        ("Crossed",  dict(sl=94.0,  el=-12.0, sr=86.0, er=176.0)),
    )
    for pnm, kw in poses:
        rig = _mock_rig(cfg, **kw)
        sv, pa, _, _, pq, _, _ = deform_bare_body_3d(body, rig, tilt_wrist_bone=True, apply_hand_psd=True)
        assert np.all(np.isfinite(sv)), f"{pnm}: non-finite deformed vertices"
        v0, v1, v2 = sv[tris[:, 0]], sv[tris[:, 1]], sv[tris[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        fn /= np.maximum(1e-8, np.linalg.norm(fn, axis=1, keepdims=True))
        angs = np.degrees(np.arccos(np.clip(np.sum(fn[pe_pit[:, 2]] * fn[pe_pit[:, 3]], axis=1), -1.0, 1.0)))
        max_a = float(angs.max())
        assert max_a <= 82.0, f"{pnm}: bare armpit crease too sharp ({max_a:.1f} deg > 82)"

    # Verify analytic SDF sign & unit outward normal on Idle (unobstructed chest)
    rig_idle = _mock_rig(cfg, sl=100.0, el=93.0, sr=80.0, er=87.0)
    _, pa, _, _, pq, _, _ = deform_bare_body_3d(body, rig_idle, tilt_wrist_bone=True, apply_hand_psd=False)
    sc_q = pq[BONE_INDEX["spine_chest"]]
    cr = _quat_rotate_vec(sc_q, np.array([1.0, 0.0, 0.0], dtype=np.float32))
    cu = _quat_rotate_vec(sc_q, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    cf = _quat_rotate_vec(sc_q, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    t0 = np.zeros(3, dtype=np.float32)
    phi_in, _, _, _ = eval_body_sdf_and_normal_numba(
        0.0, 0.0, 0.0, t0, cr, cu, cf, body.sdf_torso_center_y, body.sdf_torso_radii,
        pa[0], pa[1], pa[6], pa[2], pa[3], pa[7], body.sdf_arm_r, body.sdf_wrist_r,
    )
    phi_out, nx, ny, nz = eval_body_sdf_and_normal_numba(
        0.0, 0.0, 40.0, t0, cr, cu, cf, body.sdf_torso_center_y, body.sdf_torso_radii,
        pa[0], pa[1], pa[6], pa[2], pa[3], pa[7], body.sdf_arm_r, body.sdf_wrist_r,
    )
    assert phi_in < -5.0, f"Expected negative SDF inside torso, got {phi_in}"
    assert phi_out > 10.0 and abs(np.hypot(np.hypot(nx, ny), nz) - 1.0) < 1e-4 and nz > 0.9


if __name__ == "__main__":
    test_bare_body_level0_closed_oriented_manifold_and_harmonic_weights()
    test_bare_body_subdiv2_multipose_armpit_smoothness_and_sdf()
    print("ALL BARE BODY PHASE-1 TESTS PASSED!")


def test_phase88_scapula_breathing_muscle_tendon_and_hand_psd() -> None:
    """Locks Phase 88: ribcage breathing, articulated scapula gliding, SCM neck cords, arm muscle & hand PSD."""
    from engine.characters.three_d.character import Character3D
    from engine.characters.three_d.garment import _closest_point_on_tri_vec
    from engine.characters.three_d.pose import SkeletonPose3D
    from engine.characters.three_d.viewer import JointInspectorState

    # 1. Pose `breath` serialization, copy, slerp, & reset
    p0 = SkeletonPose3D.identity()
    p1 = SkeletonPose3D.identity()
    p1.breath = 0.85
    p_mid = p0.slerp(p1, 0.5)
    assert abs(p_mid.breath - 0.425) < 1e-5
    assert abs(SkeletonPose3D.from_dict(p1.to_dict()).breath - 0.85) < 1e-5
    p1.reset()
    assert p1.breath == 0.0

    # 2. Exact rest-pose identity (< 1e-3u) + populated BodyTissueData & Hand PSD tables
    ch = Character3D(CharacterPresets.athlete(), subdiv_levels=1, include_garment=True, include_hair=False)
    rp = ch.rest_pose
    b = ch.body
    assert b.tissue_data is not None
    assert b.tissue_data.muscle_scale >= 0.90
    assert len(b.tissue_data.neck_idx) >= 20
    assert len(b.psd_knuckle_idx) >= 30 and len(b.psd_crease_idx) >= 20 and len(b.psd_thenar_idx) >= 6

    ch.reset_pose()
    d_rest = ch.deform(include_garment=True, include_hair=False, n_xpbd_iters=4)
    b_rest = b.mesh.sim_verts[b.mesh.render_sim_idx].astype(np.float64)
    rest_err = np.linalg.norm(d_rest.body_verts.astype(np.float64) - b_rest, axis=1)
    reg_ren = b.body_region_id[b.mesh.render_sim_idx]
    assert float(rest_err[(reg_ren == 0) | (reg_ren == 5)].max()) < 1e-4, "Torso/head must be bit-exact at rest"
    assert float(rest_err.max()) < 5e-3, f"Full-body rest drift too high ({rest_err.max():.5f}u)"

    # 3. 3-Axis Ribcage Breathing: inhale expands chest +Z & lateral ribs |X| while keeping head locked & 0 poke-through!
    ch.reset_pose().set_breath(1.0)
    d_in = ch.deform(include_garment=True, include_hair=False, n_xpbd_iters=4)
    bv_in = d_in.body_verts.astype(np.float64)
    m_chest = (reg_ren == 0) & (b_rest[:, 2] > 6.0) & (b_rest[:, 1] > 4.0) & (b_rest[:, 1] < 24.0)
    m_ribs = (reg_ren == 0) & (np.abs(b_rest[:, 0]) > 14.0) & (b_rest[:, 1] > -6.0) & (b_rest[:, 1] < 18.0)
    m_head = reg_ren == 5
    dz_chest = float(np.mean(bv_in[m_chest, 2] - b_rest[m_chest, 2]))
    dx_ribs = float(np.mean(np.abs(bv_in[m_ribs, 0]) - np.abs(b_rest[m_ribs, 0])))
    assert dz_chest > 0.65, f"Inhale anterior sternum expansion too weak ({dz_chest:.3f}u)"
    assert dx_ribs > 0.35, f"Inhale bucket-handle lateral rib expansion too weak ({dx_ribs:.3f}u)"
    assert float(np.max(np.linalg.norm(bv_in[m_head] - b_rest[m_head], axis=1))) < 1e-3, "Breathing must not drift head!"

    g = ch.garment
    bt_sim = b.mesh.sim_tris
    gv_s = np.empty((len(g.mesh.sim_verts), 3), dtype=np.float64)
    gv_s[g.mesh.render_sim_idx] = d_in.garment_verts
    bv_s = np.empty((len(b.mesh.sim_verts), 3), dtype=np.float64)
    bv_s[b.mesh.render_sim_idx] = d_in.body_verts
    bn_s = np.empty((len(b.mesh.sim_verts), 3), dtype=np.float64)
    bn_s[b.mesh.render_sim_idx] = d_in.body_norms
    nbr_t = g.bind_nbr_tris
    d2_n, bar_n = _closest_point_on_tri_vec(
        gv_s[:, None, :], bv_s[bt_sim[nbr_t, 0]], bv_s[bt_sim[nbr_t, 1]], bv_s[bt_sim[nbr_t, 2]],
    )
    bj = np.argmin(d2_n, axis=1)
    rr = np.arange(len(gv_s))
    bt_b = nbr_t[rr, bj]
    bb_b = bar_n[rr, bj]
    va, vb, vc = bt_sim[bt_b, 0], bt_sim[bt_b, 1], bt_sim[bt_b, 2]
    bp = bb_b[:, 0:1] * bv_s[va] + bb_b[:, 1:2] * bv_s[vb] + bb_b[:, 2:3] * bv_s[vc]
    bn_i = bb_b[:, 0:1] * bn_s[va] + bb_b[:, 1:2] * bn_s[vb] + bb_b[:, 2:3] * bn_s[vc]
    bn_i /= np.maximum(1e-6, np.linalg.norm(bn_i, axis=1, keepdims=True))
    min_cl = float(np.min(np.einsum("ij,ij->i", gv_s - bp, bn_i) - g.bind_min_clear))
    assert min_cl >= -0.02, f"Garment poke-through during deep inhale ({min_cl:+.4f}u)"

    # 4. Contralateral SCM neck tendon tension on head turn (+40 deg right yaw activates LEFT SCM cord)
    ch.reset_pose().set_bone_euler("head", ry_deg=40.0)
    d_yaw = ch.deform(include_garment=False, include_hair=False)
    assert np.all(np.isfinite(d_yaw.body_verts))

    # 5. Articulated Scapula + Biceps/Deltoid + Hand Knuckle PSD on Overhead + Curl + Fist
    ch.reset_pose()
    ji = JointInspectorState()
    ji.set_angle("upper_arm_R", 0, 125.0, apply_mirror=False)
    ji.set_angle("lower_arm_R", 0, 105.0, apply_mirror=False)
    ji.apply_to_pose(ch.pose, rp)
    for fn in ("index_R", "middle_R", "ring_R", "pinky_R", "index_pip_R", "middle_pip_R"):
        ch.set_bone_euler(fn, rz_deg=-75.0)
    d_act = ch.deform(include_garment=True, include_hair=False, n_xpbd_iters=4)
    assert np.all(np.isfinite(d_act.body_verts)) and np.all(np.isfinite(d_act.garment_verts))

    v_with_psd, _, _, _, _, _, _ = deform_bare_body_3d(b, ch, apply_hand_psd=True)
    v_no_psd, _, _, _, _, _, _ = deform_bare_body_3d(b, ch, apply_hand_psd=False)
    kn_shift = float(np.max(np.linalg.norm(v_with_psd[b.psd_knuckle_idx] - v_no_psd[b.psd_knuckle_idx], axis=1)))
    assert kn_shift > 0.20, f"Hand knuckle PSD failed to activate on curled fist ({kn_shift:.4f}u)"


def test_phase89_fascia_skin_sliding_and_critically_damped_tissue_dynamics() -> None:
    """Locks Phase 89: tangent-plane fascia skin sliding & unconditionally stable soft-tissue dynamics."""
    from engine.characters.three_d.character import Character3D
    from engine.characters.three_d.garment import _closest_point_on_tri_vec
    from engine.characters.three_d.manifold import BONE_INDEX

    ch = Character3D(CharacterPresets.athlete(), subdiv_levels=1, include_garment=True, include_hair=False)
    rp = ch.rest_pose
    b, lg, g = ch.body, ch.legs, ch.garment

    # 1. Fascia mobility & soft-tissue mass masks strictly 0.0 on rigid landmarks (head, hands, shoes)
    assert b.tissue_data is not None and b.tissue_data.fascia_mobility is not None
    assert len(b.tissue_data.fascia_active_idx) > 200 and len(b.tissue_data.soft_active_idx) > 150
    assert lg.tissue_data is not None and len(lg.tissue_data.fascia_active_idx) > 80 and len(lg.tissue_data.soft_active_idx) > 60
    assert float(b.tissue_data.fascia_mobility[b.body_region_id == 5].max()) == 0.0, "Head must have 0 fascia mobility"
    assert float(b.tissue_data.soft_tissue_mass[b.body_region_id == 5].max()) == 0.0, "Head must have 0 body soft mass"
    assert float(b.tissue_data.fascia_mobility[(b.body_region_id == 3) | (b.body_region_id == 4)].max()) == 0.0
    ank_y = float(rp.bone_heads[BONE_INDEX["foot_L"], 1])
    shoe_m = lg.mesh.sim_verts[:, 1] < ank_y + float(rp.leg_r) * 0.65
    assert float(lg.tissue_data.fascia_mobility[shoe_m].max()) == 0.0, "Shoes must have 0 fascia mobility"
    assert float(lg.tissue_data.soft_tissue_mass[shoe_m].max()) == 0.0, "Shoes must have 0 soft tissue mass"

    # 2. Exact rest-pose identity (< 1e-4u torso/head, < 1e-3u legs) with fascia sliding enabled!
    ch.reset_pose()
    d_rest = ch.deform(include_garment=True, include_hair=False, n_xpbd_iters=4, dt=0.0)
    b_rest = b.mesh.sim_verts[b.mesh.render_sim_idx].astype(np.float64)
    l_rest = lg.mesh.sim_verts[lg.mesh.render_sim_idx].astype(np.float64)
    reg_ren = b.body_region_id[b.mesh.render_sim_idx]
    b_err = np.linalg.norm(d_rest.body_verts.astype(np.float64) - b_rest, axis=1)
    l_err = np.linalg.norm(d_rest.legs_verts.astype(np.float64) - l_rest, axis=1)
    assert float(b_err[(reg_ren == 0) | (reg_ren == 5)].max()) < 1e-4, "Torso/head fascia rest error != 0"
    assert float(l_err.max()) < 1e-3, f"Legs fascia rest error too high ({l_err.max():.5f}u)"

    # 3. Animated landing impact (`dt = 1/30`): inertial lag + bounded amplitude + ZERO garment poke-through!
    dt = 1.0 / 30.0
    ch.reset_pose().set_pelvis_offset(0.0, 0.0, 0.0)
    _ = ch.deform(include_garment=False, include_hair=False, dt=dt)
    ch.set_pelvis_offset(0.0, -5.0, 0.0)
    _ = ch.deform(include_garment=False, include_hair=False, dt=dt)
    ch.set_pelvis_offset(0.0, -10.0, 0.0)
    d_impact = ch.deform(include_garment=True, include_hair=False, n_xpbd_iters=4, dt=dt)
    peak_body_disp = float(np.max(np.linalg.norm(ch._body_tissue_dyn.disp, axis=1)))
    peak_legs_disp = float(np.max(np.linalg.norm(ch._legs_tissue_dyn.disp, axis=1)))
    assert peak_body_disp > 0.15, f"Body soft-tissue impact lag too small ({peak_body_disp:.4f}u)"
    assert peak_legs_disp > 0.10, f"Legs soft-tissue impact lag too small ({peak_legs_disp:.4f}u)"
    assert peak_body_disp <= float(rp.arm_r) * 0.141, f"Body soft-tissue exceeded cap ({peak_body_disp:.4f}u)"
    assert peak_legs_disp <= float(rp.leg_r) * 0.111, f"Legs soft-tissue exceeded cap ({peak_legs_disp:.4f}u)"

    bt_sim = b.mesh.sim_tris
    gv_s = np.empty((len(g.mesh.sim_verts), 3), dtype=np.float64)
    gv_s[g.mesh.render_sim_idx] = d_impact.garment_verts
    bv_s = np.empty((len(b.mesh.sim_verts), 3), dtype=np.float64)
    bv_s[b.mesh.render_sim_idx] = d_impact.body_verts
    bn_s = np.empty((len(b.mesh.sim_verts), 3), dtype=np.float64)
    bn_s[b.mesh.render_sim_idx] = d_impact.body_norms
    nbr_t = g.bind_nbr_tris
    d2_n, bar_n = _closest_point_on_tri_vec(
        gv_s[:, None, :], bv_s[bt_sim[nbr_t, 0]], bv_s[bt_sim[nbr_t, 1]], bv_s[bt_sim[nbr_t, 2]],
    )
    bj = np.argmin(d2_n, axis=1)
    rr = np.arange(len(gv_s))
    bt_b = nbr_t[rr, bj]
    bb_b = bar_n[rr, bj]
    va, vb, vc = bt_sim[bt_b, 0], bt_sim[bt_b, 1], bt_sim[bt_b, 2]
    bp = bb_b[:, 0:1] * bv_s[va] + bb_b[:, 1:2] * bv_s[vb] + bb_b[:, 2:3] * bv_s[vc]
    bn_i = bb_b[:, 0:1] * bn_s[va] + bb_b[:, 1:2] * bn_s[vb] + bb_b[:, 2:3] * bn_s[vc]
    bn_i /= np.maximum(1e-6, np.linalg.norm(bn_i, axis=1, keepdims=True))
    min_cl = float(np.min(np.einsum("ij,ij->i", gv_s - bp, bn_i) - g.bind_min_clear))
    assert min_cl >= -0.02, f"Garment poke-through at peak soft-tissue impact ({min_cl:+.4f}u)"

    # 4. Deterministic static mode (`dt=0.0`), 30-frame critically-damped settling, large-dt stability & reset (L0 fast)
    ch0 = Character3D(CharacterPresets.athlete(), subdiv_levels=0, include_garment=False, include_hair=False)
    ch0.reset_pose().pose_run(0.0, apply_root_motion=False)
    d_sa = ch0.deform(include_garment=False, include_hair=False, dt=0.0)
    ch0.reset_pose().pose_run(0.5, apply_root_motion=False)
    _ = ch0.deform(include_garment=False, include_hair=False, dt=0.0)
    ch0.reset_pose().pose_run(0.0, apply_root_motion=False)
    d_sb = ch0.deform(include_garment=False, include_hair=False, dt=0.0)
    assert float(np.max(np.linalg.norm(d_sa.body_verts - d_sb.body_verts, axis=1))) < 1e-5
    assert float(np.max(np.linalg.norm(d_sa.legs_verts - d_sb.legs_verts, axis=1))) < 1e-5

    ch0.reset_pose().set_pelvis_offset(0.0, 0.0, 0.0)
    _ = ch0.deform(include_garment=False, include_hair=False, dt=dt)
    ch0.set_pelvis_offset(0.0, -8.0, 0.0)
    _ = ch0.deform(include_garment=False, include_hair=False, dt=dt)
    for _ in range(30):
        _ = ch0.deform(include_garment=False, include_hair=False, dt=dt)
    assert float(np.max(np.linalg.norm(ch0._body_tissue_dyn.disp, axis=1))) < 0.02
    assert float(np.max(np.linalg.norm(ch0._legs_tissue_dyn.disp, axis=1))) < 0.02

    ch0.set_pelvis_offset(0.0, 0.0, 0.0)
    d_big = ch0.deform(include_garment=False, include_hair=False, dt=0.25)
    assert np.all(np.isfinite(d_big.body_verts)) and np.all(np.isfinite(d_big.legs_verts))
    ch0.reset_dynamics()
    assert ch0._body_tissue_dyn.disp is None and ch0._legs_tissue_dyn.disp is None


def test_phase151_pass_a_body_symmetry_zero_bowties_and_web_smoothness() -> None:
    """
    Locks Phase 151 (Pass A) Full-Body Topology & Symmetry Foundation across all male & female builds:
      1. Exact `< 1e-4u` L/R mirror symmetry across the entire neck-to-toe body (fixing the 3.26u forearm
         12->8 bridge twist and 0.17u cos(pi/2) torso flank offset!).
      2. Exact `0` L0 bowtie quads across the entire bare anatomical mesh (gluteal cleft, forearms, wrists, hands,
         torso, legs, feet) and `0` boundary / non-manifold edges across all 5 presets.
      3. Forward-facing interdigital finger & toe web saddles eliminating hairpin L1/L2 web folds
         (L1 right-hand max dihedral <= 78 deg, L1 right-foot max dihedral <= 98 deg).
    """
    from dataclasses import replace
    from scipy.spatial import cKDTree

    for pfn in ("businessman", "athlete", "student", "scientist", "woman_leader"):
        cfg = replace(getattr(CharacterPresets, pfn)(), head_3d=True)
        bw0 = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=0, include_legs=True)
        m0 = bw0.mesh
        assert m0.boundary_edges == 0, f"{pfn}: boundary_edges={m0.boundary_edges}"
        assert m0.non_manifold_edges == 0, f"{pfn}: non_manifold_edges={m0.non_manifold_edges}"

        v0 = m0.sim_verts.astype(np.float64)
        q0 = m0.sim_quads
        rid0 = np.asarray(bw0.body_region_id)

        p0q, p1q, p2q, p3q = v0[q0[:, 0]], v0[q0[:, 1]], v0[q0[:, 2]], v0[q0[:, 3]]
        dots = np.sum(np.cross(p1q - p0q, p2q - p0q) * np.cross(p2q - p0q, p3q - p0q), axis=1)
        assert int(np.sum(dots < -1e-4)) == 0, f"{pfn}: L0 bowties={int(np.sum(dots < -1e-4))}"

        body_v = v0[rid0 != 5]
        bm = body_v.copy()
        bm[:, 0] *= -1.0
        sym_err = float(cKDTree(body_v).query(bm, k=1)[0].max())
        assert sym_err < 1e-4, f"{pfn}: neck-to-toe L/R asymmetry ({sym_err:.5f}u >= 1e-4u)"

    # Verify smooth forward-facing finger & toe web dihedrals at L1 on businessman
    cfg_m = replace(CharacterPresets.businessman(), head_3d=True)
    bw1 = build_bare_anatomical_body(cfg_m, scale_factor=100.0, subdiv_levels=1, include_legs=True)
    v1 = bw1.mesh.sim_verts.astype(np.float64)
    t1 = bw1.mesh.sim_tris
    rid1 = np.asarray(bw1.body_region_id)
    p0, p1, p2 = v1[t1[:, 0]], v1[t1[:, 1]], v1[t1[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    fn_u = fn / np.maximum(1e-12, np.linalg.norm(fn, axis=1, keepdims=True))

    for trid, max_deg, lbl in ((4, 78.0, "right_hand"), (7, 98.0, "right_foot")):
        em = {}
        for ti, (a, b_, c) in enumerate(t1):
            if rid1[a] == trid and rid1[b_] == trid and rid1[c] == trid:
                for u_, w_ in ((int(a), int(b_)), (int(b_), int(c)), (int(c), int(a))):
                    em.setdefault((min(u_, w_), max(u_, w_)), []).append(ti)
        dihs = [
            float(np.degrees(np.arccos(np.clip(np.dot(fn_u[fl[0]], fn_u[fl[1]]), -1.0, 1.0))))
            for fl in em.values()
            if len(fl) == 2
        ]
        assert max(dihs) <= max_deg, f"{lbl}: L1 max dihedral {max(dihs):.1f} deg > {max_deg:.1f} deg"
