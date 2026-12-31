"""
Phase 69 Invariant Suite: Mathematically Realistic 3D Sagittal Body, Plumb-Line & Shoe Proportions.

Locks down:
  1. Unified `compute_torso_depth_base`, `compute_neck_z_center`, and `compute_foot_dimensions`
     shared across `manifold.py`, `body.py`, `garment.py`, `legs.py`, `head.py`, and `ik.py`.
  2. Realistic sagittal chest thickness relative to cranial depth (zero flat cardboard torso).
  3. Plumb-aligned head/ear/neck posture over the thoracic spine (zero forward-head jut).
  4. True sagittal spinal S-curve (lumbar hollow forward of posterior thoracic/pelvic contour).
  5. Anatomical sagittal leg taper (quad sweep -> gastrocnemius calf -> tapered ankle cuff).
  6. Grounded 3D shoe last proportions (~14-17% stature, ~25/75 heel-toe split, rounded toe box).
"""

import numpy as np

from engine.characters import Character3D, CharacterPresets
from engine.characters.three_d import (
    BONE_INDEX,
    compute_foot_contact_metrics,
    compute_foot_dimensions,
    compute_neck_z_center,
    compute_torso_depth_base,
)


def test_sagittal_torso_plumb_line_and_s_curve() -> None:
    """Verifies anatomical chest depth, ear plumb-line alignment, and lumbar S-curve across presets."""
    for pname in ("businessman", "woman_leader", "athlete", "child", "casual"):
        cfg = CharacterPresets.get(pname)
        ch = Character3D(cfg, subdiv_levels=1)
        d = ch.deform(n_xpbd_iters=2)
        sp = ch.head.specs
        bv = d.body_verts
        gv = d.garment_verts
        assert gv is not None

        head_z = bv[ch.body.body_region_id[ch.body.mesh.render_sim_idx] == 5, 2]
        skull_d = float(head_z.max() - head_z.min())

        chest_m = (bv[:, 1] > 0.0) & (bv[:, 1] < 20.0) & (np.abs(bv[:, 0]) < 15.0)
        gchest_m = (gv[:, 1] > 0.0) & (gv[:, 1] < 20.0) & (np.abs(gv[:, 0]) < 15.0)
        gwaist_m = (gv[:, 1] > -16.0) & (gv[:, 1] < -4.0) & (np.abs(gv[:, 0]) < 15.0)

        bare_chest_d = float(bv[chest_m, 2].max() - bv[chest_m, 2].min())
        grm_chest_d = float(gv[gchest_m, 2].max() - gv[gchest_m, 2].min())
        assert grm_chest_d >= skull_d * 0.64, f"{pname}: garment chest too thin ({grm_chest_d:.1f} vs skull {skull_d:.1f})"
        assert bare_chest_d >= 20.0, f"{pname}: bare chest too thin ({bare_chest_d:.1f})"

        # Ear canal sits near the torso vertical plumb line (never shoved far in front of chest)
        assert -1.0 <= float(sp.ear_z) <= 4.0, f"{pname}: ear plumb drifted (ear_z={sp.ear_z:+.2f})"

        # Lumbar back contour curves inward (+Z) compared to posterior thoracic chest
        chest_back_z = float(gv[gchest_m, 2].min())
        waist_back_z = float(gv[gwaist_m, 2].min())
        assert waist_back_z > chest_back_z + 0.8, (
            f"{pname}: flat back silhouette (waist_back_z={waist_back_z:+.2f} vs chest_back_z={chest_back_z:+.2f})"
        )


def test_sagittal_leg_taper_and_3d_shoe_last() -> None:
    """Verifies sagittal leg contour (thigh/calf/ankle) and realistic 3D shoe last proportions."""
    for pname in ("businessman", "casual", "woman_leader", "athlete"):
        cfg = CharacterPresets.get(pname)
        ch = Character3D(cfg, subdiv_levels=1, include_garment=False, include_hair=False)
        d = ch.deform(include_garment=False, include_hair=False)
        lv = d.legs_verts
        rp = ch.rest_pose
        is_dress = ch._is_dress_shoe()
        fm = compute_foot_contact_metrics(rp, is_dress=is_dress)

        stature = float(d.body_verts[:, 1].max() - lv[:, 1].min())
        shoe_m = lv[:, 1] < float(rp.bone_heads[BONE_INDEX["foot_L"], 1]) + 2.0
        shoe_v = lv[shoe_m]
        shoe_len = float(shoe_v[:, 2].max() - shoe_v[:, 2].min())
        len_ratio = shoe_len / max(1.0, stature)
        assert 0.135 <= len_ratio <= 0.180, f"{pname}: shoe length ratio {len_ratio:.3f} out of [0.135, 0.180]"

        # Heel accounts for ~24-28% of total shoe length behind the ankle axis
        heel_frac = abs(fm.heel_z) / max(1e-4, fm.toe_z - fm.heel_z)
        assert 0.22 <= heel_frac <= 0.30, f"{pname}: heel split {heel_frac:.3f} out of [0.22, 0.30]"

        # Toe-box front (z >= 0.85 * toe_z) has real vertical thickness above outsole (no knife-edge blade)
        sole_y = float(shoe_v[:, 1].min())
        toe_m = shoe_v[:, 2] >= fm.toe_z * 0.85
        toe_box_h = float(shoe_v[toe_m, 1].max() - sole_y)
        assert toe_box_h >= float(rp.leg_r) * 0.42, f"{pname}: flattened toe box ({toe_box_h:.2f}u)"

        # Sagittal ankle depth is noticeably trimmer than upper thigh depth (no uniform stovepipe)
        hip_y = float(rp.bone_heads[BONE_INDEX["thigh_L"], 1])
        ank_y = float(rp.bone_heads[BONE_INDEX["foot_L"], 1])
        thigh_m = (lv[:, 0] < 0.0) & (np.abs(lv[:, 1] - (hip_y - float(rp.uleg_len) * 0.35)) < 4.0)
        ank_m = (lv[:, 0] < 0.0) & (np.abs(lv[:, 1] - (ank_y + float(rp.leg_r) * 0.5)) < 3.0)
        thigh_d = float(lv[thigh_m, 2].max() - lv[thigh_m, 2].min())
        ank_d = float(lv[ank_m, 2].max() - lv[ank_m, 2].min())
        assert ank_d < thigh_d * 0.72, f"{pname}: leg lacks sagittal taper (ank={ank_d:.1f} vs thigh={thigh_d:.1f})"


def test_shared_sagittal_helpers_consistency() -> None:
    """Verifies exported shared helpers return finite, monotonic anatomical values."""
    td_slim = compute_torso_depth_base(54.0, 27.0, 76.0, CharacterPresets.woman_leader())
    td_avg = compute_torso_depth_base(58.0, 29.0, 76.0, CharacterPresets.businessman())
    td_ath = compute_torso_depth_base(70.0, 35.0, 76.0, CharacterPresets.athlete())
    assert 22.0 < td_slim < td_avg < td_ath < 40.0
    assert 0.5 < compute_neck_z_center(58.0) < 2.5
    ank_h, toe_z, ball_z, heel_z = compute_foot_dimensions(9.8, 98.0, is_dress=True)
    assert ank_h > 8.5 and heel_z < -8.0 and 0.0 < ball_z < toe_z < 30.0


def test_phase70_anatomical_waist_glutes_knee_and_plumb_shin() -> None:
    """Locks Phase 70 anatomical lower-body sculpting: waist start, bilateral glutes, 3-ring knee, plumb shin & calf."""
    from engine.characters.three_d.legs import build_connected_legs

    for pname in ("businessman", "casual", "woman_leader", "athlete", "child"):
        cfg = CharacterPresets.get(pname)
        lg0 = build_connected_legs(cfg, scale_factor=100.0, subdiv_levels=0)
        m0 = lg0.mesh
        assert m0.boundary_edges == 0 and m0.non_manifold_edges == 0, f"{pname}: non-manifold L0 legs"
        v0 = m0.sim_verts.astype(np.float64)
        for qi, (a, b, c, d) in enumerate(m0.sim_quads):
            n1 = np.cross(v0[b] - v0[a], v0[c] - v0[a])
            n2 = np.cross(v0[c] - v0[a], v0[d] - v0[a])
            assert float(np.dot(n1, n2)) >= -1e-4, f"{pname}: L0 legs bowtie quad {qi}"

        lg1 = build_connected_legs(cfg, scale_factor=100.0, subdiv_levels=1)
        lv = lg1.mesh.sim_verts
        rp = lg1.mesh.rest_pose
        th = float(rp.torso_h)
        kp_y = float(rp.bone_heads[BONE_INDEX["shin_L"], 1])
        ll = float(rp.lleg_len)

        # 1. Trouser waist starts at the anatomical waist (`-0.21*th .. -0.17*th`), never truncated at hip level
        y_top = float(lv[:, 1].max())
        assert -th * 0.21 <= y_top <= -th * 0.17, f"{pname}: trouser waist start off ({y_top:.1f} vs -0.19*th={-th*0.19:.1f})"

        # 2. Bilateral gluteal lobes project cleanly behind central intergluteal valley
        gl_m = (np.abs(lv[:, 1] - (-th * 0.542)) < 2.0) & (lv[:, 2] < -2.0)
        gl_ctr = gl_m & (np.abs(lv[:, 0]) < 2.2)
        gl_lobe = gl_m & (np.abs(lv[:, 0]) > 3.8) & (np.abs(lv[:, 0]) < 12.5)
        assert float(lv[gl_ctr, 2].min()) > float(lv[gl_lobe, 2].min()) + 0.10, (
            f"{pname}: flat posterior pelvis lacks bilateral gluteal contour"
        )

        # 3. Popliteal hollow behind knee sits forward of both posterior glute/thigh AND posterior gastrocnemius calf
        def _z_minmax(y_tgt: float, dy: float = 2.2):
            m = (lv[:, 0] < -1.0) & (np.abs(lv[:, 1] - y_tgt) < dy)
            return float(lv[m, 2].min()), float(lv[m, 2].max())

        hip_y = float(rp.bone_heads[BONE_INDEX["thigh_L"], 1])
        ul = float(rp.uleg_len)
        tb_z, _ = _z_minmax(hip_y - ul * 0.44)
        kb_z, kf_z = _z_minmax(kp_y)
        cb_z, cf_z = _z_minmax(kp_y - ll * 0.29)
        ab_z, af_z = _z_minmax(kp_y - ll * 0.84)
        assert cb_z < kb_z - 0.9, f"{pname}: calf fails to swell rearward behind popliteal hollow (calf={cb_z:.1f} vs knee={kb_z:.1f})"
        assert cb_z > tb_z + 0.15, f"{pname}: calf protrudes behind posterior thigh (calf={cb_z:.1f} vs thigh={tb_z:.1f})"
        assert ab_z > cb_z + 1.5, f"{pname}: Achilles fails to taper forward below calf (ank={ab_z:.1f} vs calf={cb_z:.1f})"

        # 4. Plumb anterior shin crest: front calf never bows backward behind the front ankle line!
        assert cf_z >= af_z + 0.4, f"{pname}: anterior shin bows backward (calf_f={cf_z:.1f} vs ank_f={af_z:.1f})"
        assert kf_z > cf_z + 0.4, f"{pname}: patella/knee lacks forward contour over shin (knee_f={kf_z:.1f} vs calf_f={cf_z:.1f})"

    # 5. Deep 90-deg sitting knee rotation smoothness guard (zero sharp popliteal pinch >= 90 deg!)
    ch_sit = Character3D(CharacterPresets.businessman(), subdiv_levels=1, include_garment=False, include_hair=False)
    ch_sit.reset_pose().pose_sit(progress=1.0)
    d_sit = ch_sit.deform(include_garment=False, include_hair=False)
    v_s = d_sit.legs_verts.astype(np.float64)
    t_s = ch_sit.legs.mesh.render_tris
    all_e = np.vstack([t_s[:, [0, 1]], t_s[:, [1, 2]], t_s[:, [2, 0]]])
    all_t = np.tile(np.arange(len(t_s), dtype=np.int32), 3)
    lo, hi = np.minimum(all_e[:, 0], all_e[:, 1]), np.maximum(all_e[:, 0], all_e[:, 1])
    keys = lo.astype(np.int64) * 1000000 + hi.astype(np.int64)
    order = np.argsort(keys)
    ks, ts_e, los, his = keys[order], all_t[order], lo[order], hi[order]
    same = ks[:-1] == ks[1:]
    pe = np.column_stack([los[:-1][same], his[:-1][same], ts_e[:-1][same], ts_e[1:][same]]).astype(np.int32)
    fn_s = np.cross(v_s[t_s[:, 1]] - v_s[t_s[:, 0]], v_s[t_s[:, 2]] - v_s[t_s[:, 0]])
    fn_s /= np.maximum(1e-8, np.linalg.norm(fn_s, axis=1, keepdims=True))
    ang_s = np.degrees(np.arccos(np.clip(np.sum(fn_s[pe[:, 2]] * fn_s[pe[:, 3]], axis=1), -1.0, 1.0)))
    mid_s = 0.5 * (v_s[pe[:, 0]] + v_s[pe[:, 1]])
    km_s = np.linalg.norm(mid_s - d_sit.posed_heads[BONE_INDEX["shin_L"]][None, :], axis=1) < 14.0
    assert float(ang_s[km_s].max()) < 90.0, f"Deep sit knee fold pinched ({ang_s[km_s].max():.1f} deg >= 90 deg)"


def test_phase71_analytical_leg_rotation_shaft_volume_and_rom() -> None:
    """Locks Phase 71 arm-parity leg rotation: exact shaft volume, smooth 0..135 deg knee arc & ROM clamps."""
    from engine.characters.three_d import (
        clamp_ankle_rom_quat,
        clamp_hip_rom_quat,
        clamp_knee_hinge_quat,
        euler_xyz_to_quat,
        swing_twist_decompose,
    )

    q_bad_knee = euler_xyz_to_quat(rx_deg=175.0, ry_deg=45.0, rz_deg=-30.0)
    q_fix_knee = clamp_knee_hinge_quat(q_bad_knee)
    _, q_tw_y = swing_twist_decompose(q_fix_knee, np.array([0.0, -1.0, 0.0], dtype=np.float32))
    knee_deg = 2.0 * np.degrees(np.arctan2(float(q_fix_knee[1]), float(q_fix_knee[0])))
    assert abs(knee_deg - 145.0) < 0.05 and abs(float(q_fix_knee[2])) < 1e-5 and abs(float(q_fix_knee[3])) < 1e-5
    assert abs(float(clamp_knee_hinge_quat(euler_xyz_to_quat(rx_deg=-30.0))[0]) - 1.0) < 1e-5
    assert abs(float(np.linalg.norm(clamp_hip_rom_quat(euler_xyz_to_quat(rx_deg=-170.0, ry_deg=80.0, rz_deg=-90.0), True))) - 1.0) < 1e-5
    assert abs(float(np.linalg.norm(clamp_ankle_rom_quat(euler_xyz_to_quat(rx_deg=90.0, ry_deg=60.0, rz_deg=-55.0)))) - 1.0) < 1e-5

    ch = Character3D(CharacterPresets.businessman(), subdiv_levels=1, include_garment=False, include_hair=False)
    rp = ch.rest_pose
    rest_lv = ch.legs.mesh.sim_verts[ch.legs.mesh.render_sim_idx].astype(np.float64)
    t_tris = ch.legs.mesh.render_tris
    all_e = np.vstack([t_tris[:, [0, 1]], t_tris[:, [1, 2]], t_tris[:, [2, 0]]])
    all_t = np.tile(np.arange(len(t_tris), dtype=np.int32), 3)
    lo, hi = np.minimum(all_e[:, 0], all_e[:, 1]), np.maximum(all_e[:, 0], all_e[:, 1])
    keys = lo.astype(np.int64) * 1000000 + hi.astype(np.int64)
    order = np.argsort(keys)
    ks, ts_e, los, his = keys[order], all_t[order], lo[order], hi[order]
    same = ks[:-1] == ks[1:]
    pe = np.column_stack([los[:-1][same], his[:-1][same], ts_e[:-1][same], ts_e[1:][same]]).astype(np.int32)

    H0 = rp.bone_heads[BONE_INDEX["thigh_L"]].astype(np.float64)
    K0 = rp.bone_heads[BONE_INDEX["shin_L"]].astype(np.float64)
    A0 = rp.bone_heads[BONE_INDEX["foot_L"]].astype(np.float64)
    ax_t0 = K0 - H0; l2_t0 = float(np.dot(ax_t0, ax_t0))
    ax_s0 = A0 - K0; l2_s0 = float(np.dot(ax_s0, ax_s0))
    b0_ren = ch.legs.mesh.bone_ids[ch.legs.mesh.render_sim_idx, 0]
    ts_t0 = ((rest_lv - H0) @ ax_t0) / l2_t0
    ts_s0 = ((rest_lv - K0) @ ax_s0) / l2_s0
    m_tm = (b0_ren == BONE_INDEX["thigh_L"]) & (ts_t0 > 0.38) & (ts_t0 < 0.62)
    m_sm = (b0_ren == BONE_INDEX["shin_L"]) & (ts_s0 > 0.38) & (ts_s0 < 0.65)
    r_t0 = np.linalg.norm(rest_lv[m_tm] - (H0 + np.outer(ts_t0[m_tm], ax_t0)), axis=1)
    r_s0 = np.linalg.norm(rest_lv[m_sm] - (K0 + np.outer(ts_s0[m_sm], ax_s0)), axis=1)

    for lbl, fn, max_knee_deg in (
        ("idle",      lambda c: c.pose_idle_3d(), 25.0),
        ("walk_0.25", lambda c: c.pose_walk(0.25), 35.0),
        ("sit_90",    lambda c: c.pose_sit(progress=1.0), 48.0),
        ("crouch",    lambda c: c.pose_crouch(depth=0.60), 48.0),
        ("bend_135",  lambda c: (c.set_bone_euler("thigh_L", rx_deg=-105.0), c.set_bone_euler("shin_L", rx_deg=135.0)), 65.0),
    ):
        ch.reset_pose()
        fn(ch)
        d = ch.deform(include_garment=False, include_hair=False)
        v = d.legs_verts.astype(np.float64)
        assert np.all(np.isfinite(v)), f"{lbl}: non-finite leg vertices"
        ph = d.posed_heads.astype(np.float64)
        Hp, Kp, Ap = ph[BONE_INDEX["thigh_L"]], ph[BONE_INDEX["shin_L"]], ph[BONE_INDEX["foot_L"]]
        ax_tp = Kp - Hp; l2_tp = max(1e-6, float(np.dot(ax_tp, ax_tp)))
        ax_sp = Ap - Kp; l2_sp = max(1e-6, float(np.dot(ax_sp, ax_sp)))
        r_tp = np.linalg.norm(v[m_tm] - (Hp + np.outer(((v[m_tm] - Hp) @ ax_tp) / l2_tp, ax_tp)), axis=1)
        r_sp = np.linalg.norm(v[m_sm] - (Kp + np.outer(((v[m_sm] - Kp) @ ax_sp) / l2_sp, ax_sp)), axis=1)
        dr_t = float(np.max(np.abs(r_tp - r_t0) / np.maximum(1.0, r_t0)))
        dr_s = float(np.max(np.abs(r_sp - r_s0) / np.maximum(1.0, r_s0)))
        assert dr_t < 0.015 and dr_s < 0.015, f"{lbl}: shaft radius drift too large (T={dr_t:.3%}, S={dr_s:.3%})"

        fn_v = np.cross(v[t_tris[:, 1]] - v[t_tris[:, 0]], v[t_tris[:, 2]] - v[t_tris[:, 0]])
        fn_v /= np.maximum(1e-8, np.linalg.norm(fn_v, axis=1, keepdims=True))
        ang = np.degrees(np.arccos(np.clip(np.sum(fn_v[pe[:, 2]] * fn_v[pe[:, 3]], axis=1), -1.0, 1.0)))
        mid = 0.5 * (v[pe[:, 0]] + v[pe[:, 1]])
        t1_k = ax_tp / max(1e-6, float(np.linalg.norm(ax_tp)))
        t2_k = ax_sp / max(1e-6, float(np.linalg.norm(ax_sp)))
        bo_k = t1_k - t2_k
        bo_kn = float(np.linalg.norm(bo_k))
        if bo_kn > 1e-4:
            bo_k /= bo_kn
            # Measure outer patella & visible lateral flanks (hidden flush interior Y-fold seam folds face-to-face!)
            km = (np.linalg.norm(mid - Kp[None, :], axis=1) < 14.0) & (((mid - Kp[None, :]) @ bo_k) > -0.10 * float(rp.leg_r))
        else:
            km = np.linalg.norm(mid - Kp[None, :], axis=1) < 14.0
        assert float(ang[km].max()) < max_knee_deg, f"{lbl}: outer/flank knee crease ({ang[km].max():.1f} deg >= {max_knee_deg})"


def test_phase73_skirt_helpers_psd_zero_flips_and_radial_shadow() -> None:
    """Locks Phase 73 studio rig: zero seated-knee shadow, zero flipped skirt tris, thigh drape & rest-space hip PSD."""
    from engine.characters.three_d.cloth_solver import compute_hem_cast_shadow_on_legs_numba
    from engine.characters.three_d.locomotion import WalkCycleConfig
    from engine.characters.three_d.pose import quat_rotate_vec
    from engine.characters.three_d.skinning import skin_dqs_numba

    ch = Character3D(CharacterPresets.businessman(), subdiv_levels=1, include_garment=True, include_hair=False)
    rp = ch.rest_pose
    th = float(rp.torso_h)
    sc_b = BONE_INDEX["spine_chest"]
    hip_x = float(rp.bone_heads[BONE_INDEX["thigh_R"], 0])

    g_rest = ch.garment.mesh.sim_verts[ch.garment.mesh.render_sim_idx].astype(np.float64)
    g_lin = ch.garment.is_lining[ch.garment.mesh.render_sim_idx]
    g_reg = ch.garment.region_tag[ch.garment.mesh.render_sim_idx]
    gt = ch.garment.mesh.render_tris
    g_ctr_r = (g_rest[gt[:, 0]] + g_rest[gt[:, 1]] + g_rest[gt[:, 2]]) / 3.0
    g_fn_r = -np.cross(g_rest[gt[:, 1]] - g_rest[gt[:, 0]], g_rest[gt[:, 2]] - g_rest[gt[:, 0]])
    g_area_r = 0.5 * np.linalg.norm(g_fn_r, axis=1)
    g_fn_r /= np.maximum(1e-8, np.linalg.norm(g_fn_r, axis=1, keepdims=True))
    g_outer_sk = (g_reg[gt[:, 0]] == 0) & (~np.any(g_lin[gt], axis=1)) & (g_ctr_r[:, 1] < -th * 0.20)
    g_front_outer = g_outer_sk & (g_ctr_r[:, 2] > 5.0) & (g_fn_r[:, 2] > 0.30)
    g_hem_out = (g_reg == 0) & (~g_lin) & (g_rest[:, 1] < -th * 0.44)

    l_rest = ch.legs.mesh.sim_verts[ch.legs.mesh.render_sim_idx].astype(np.float64)
    lt = ch.legs.mesh.render_tris
    l_ctr_r = (l_rest[lt[:, 0]] + l_rest[lt[:, 1]] + l_rest[lt[:, 2]]) / 3.0
    l_area_r = 0.5 * np.linalg.norm(np.cross(l_rest[lt[:, 1]] - l_rest[lt[:, 0]], l_rest[lt[:, 2]] - l_rest[lt[:, 0]]), axis=1)
    l_hip_t = (l_ctr_r[:, 1] > -65.0) & (l_ctr_r[:, 1] < -25.0)

    # 1. Exact rest-pose identity on legs (0.00000u PSD drift at rest!)
    ch.reset_pose()
    d_rest = ch.deform(include_garment=True, include_hair=False, n_xpbd_iters=4)
    assert float(np.max(np.linalg.norm(d_rest.legs_verts.astype(np.float64) - l_rest, axis=1))) < 1e-3

    # 2. Zero flipped outer front skirt triangles, positive area ratios, & thigh clearance across locomotion/sit poses!
    for lbl, fn in (
        ("Idle",     lambda c: c.pose_idle_3d()),
        ("Walk 0.0", lambda c: c.pose_walk(0.0, WalkCycleConfig(apply_root_motion=False))),
        ("Run 0.15", lambda c: c.pose_run(0.15, apply_root_motion=False)),
        ("Sit 1.0",  lambda c: c.pose_sit(progress=1.0)),
        ("Crouch",   lambda c: c.pose_crouch(depth=0.42)),
    ):
        ch.reset_pose()
        fn(ch)
        d = ch.deform(include_garment=True, include_hair=False, n_xpbd_iters=4)
        gv = d.garment_verts.astype(np.float64)
        lv = d.legs_verts.astype(np.float64)
        ph = d.posed_heads.astype(np.float64)

        g_fn = -np.cross(gv[gt[:, 1]] - gv[gt[:, 0]], gv[gt[:, 2]] - gv[gt[:, 0]])
        g_area = 0.5 * np.linalg.norm(g_fn, axis=1)
        g_ratio = g_area[g_outer_sk] / np.maximum(1e-6, g_area_r[g_outer_sk])
        assert float(g_ratio.min()) >= 0.25, f"{lbl}: collapsed skirt triangle (min area ratio={g_ratio.min():.2f})"

        g_fn /= np.maximum(1e-8, np.linalg.norm(g_fn, axis=1, keepdims=True))
        q_pel = d.posed_quats[BONE_INDEX["pelvis"]]
        p_up = quat_rotate_vec(q_pel, np.array([0.0, 1.0, 0.0], dtype=np.float32)).astype(np.float64)
        p_fw = quat_rotate_vec(q_pel, np.array([0.0, 0.0, 1.0], dtype=np.float32)).astype(np.float64)
        nf = g_fn[g_front_outer]
        n_inv = int(np.sum((nf @ p_fw < -0.10) & (nf @ p_up < 0.10)))
        assert n_inv == 0, f"{lbl}: {n_inv} inverted outer front skirt triangles (backface-culled hole!)"

        l_area = 0.5 * np.linalg.norm(np.cross(lv[lt[:, 1]] - lv[lt[:, 0]], lv[lt[:, 2]] - lv[lt[:, 0]]), axis=1)
        l_ratio = l_area[l_hip_t] / np.maximum(1e-6, l_area_r[l_hip_t])
        assert float(l_ratio.min()) >= 0.25, f"{lbl}: collapsed hip triangle (min area ratio={l_ratio.min():.2f})"

        g_pts = gv[g_hem_out]
        for tb, sb in ((BONE_INDEX["thigh_L"], BONE_INDEX["shin_L"]), (BONE_INDEX["thigh_R"], BONE_INDEX["shin_R"])):
            H, K = ph[tb], ph[sb]
            ax = K - H; al2 = max(1e-6, float(np.dot(ax, ax)))
            t_raw = ((g_pts - H) @ ax) / al2
            in_z = (t_raw >= 0.02) & (t_raw <= 0.80)
            if np.any(in_z):
                cp = H + np.outer(np.clip(t_raw[in_z], 0.0, 0.85), ax)
                min_d = float(np.linalg.norm(g_pts[in_z] - cp, axis=1).min())
                assert min_d >= float(rp.leg_r) * 1.02, f"{lbl}: jacket hem clipped into flexed thigh ({min_d:.2f}u)"

        if lbl == "Sit 1.0":
            c_up = quat_rotate_vec(d.posed_quats[sc_b], np.array([0.0, 1.0, 0.0], dtype=np.float32))
            t_pos = skin_dqs_numba(
                np.zeros((1, 3), dtype=np.float32),
                np.array([[sc_b, 0, 0, 0]], dtype=np.int32),
                np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
                d.dq_r, d.dq_d,
            )[0]
            base_cols = ch.legs.mesh.render_colors
            dyn_cols = compute_hem_cast_shadow_on_legs_numba(
                d.legs_verts, base_cols, t_pos, c_up, th, float(rp.arm_r), float(rp.torso_w),
            )
            m_knee = np.linalg.norm(l_rest - rp.bone_heads[BONE_INDEX["shin_R"]][None, :], axis=1) < 15.0
            assert float(np.max(np.abs(dyn_cols[m_knee, :3] - base_cols[m_knee, :3]))) < 1e-5

            m_butt = (np.abs(l_rest[:, 0] - hip_x) < 2.0) & (l_rest[:, 2] < -3.0) & (l_rest[:, 1] > -52.0) & (l_rest[:, 1] < -34.0)
            m_th_b = (np.abs(l_rest[:, 0] - hip_x) < 2.0) & (l_rest[:, 2] < -3.0) & (l_rest[:, 1] > -66.0) & (l_rest[:, 1] < -54.0)
            butt_hang = float(lv[m_th_b, 1].min() - lv[m_butt, 1].min())
            assert butt_hang <= 3.1, f"Seated glute hangs too far below thigh underside ({butt_hang:+.2f}u)"


def test_phase74_xpbd_thigh_contact_pelvic_rhythm_and_c2_spine() -> None:
    """Locks Phase 74 Stage A: C2 spine weights, seated posterior pelvic tilt, & contact-driven XPBD jacket skirt."""
    from engine.characters.three_d.locomotion import WalkCycleConfig
    from engine.characters.three_d.manifold import _torso_weights_at_y

    # 1. Exact C2 quintic partition-of-unity spine weights across [0, 1]
    for i in range(21):
        u = i / 20.0
        w = _torso_weights_at_y(u)
        assert abs(sum(w.values()) - 1.0) < 1e-6 and all(v >= -1e-6 for v in w.values())
    assert _torso_weights_at_y(0.0)[BONE_INDEX["pelvis"]] > 0.999
    assert _torso_weights_at_y(1.0)[BONE_INDEX["spine_chest"]] > 0.999

    ch = Character3D(CharacterPresets.businessman(), subdiv_levels=1, include_garment=True, include_hair=False)
    rp = ch.rest_pose
    th = float(rp.torso_h)
    hip_x = float(rp.bone_heads[BONE_INDEX["thigh_R"], 0])

    g_rest = ch.garment.mesh.sim_verts[ch.garment.mesh.render_sim_idx].astype(np.float64)
    g_lin = ch.garment.is_lining[ch.garment.mesh.render_sim_idx]
    g_reg = ch.garment.region_tag[ch.garment.mesh.render_sim_idx]
    gt = ch.garment.mesh.render_tris
    g_ctr_r = (g_rest[gt[:, 0]] + g_rest[gt[:, 1]] + g_rest[gt[:, 2]]) / 3.0
    g_area_r = 0.5 * np.linalg.norm(np.cross(g_rest[gt[:, 1]] - g_rest[gt[:, 0]], g_rest[gt[:, 2]] - g_rest[gt[:, 0]]), axis=1)
    g_outer_sk = (g_reg[gt[:, 0]] == 0) & (~np.any(g_lin[gt], axis=1)) & (g_ctr_r[:, 1] < -th * 0.20)
    l_rest = ch.legs.mesh.sim_verts[ch.legs.mesh.render_sim_idx].astype(np.float64)

    # 2. Seated pelvic-femoral rhythm: posterior pelvic tilt (< -10 deg), flush glute underside (<= 2.2u),
    #    & tailored front jacket hem resting snugly on top of the seated thigh (zero floating shelf / zero poke-through)
    ch.reset_pose().pose_sit(progress=1.0)
    q_pel = ch.pose.local_quats[BONE_INDEX["pelvis"]]
    pel_rx_deg = 2.0 * np.degrees(np.arctan2(float(q_pel[1]), float(q_pel[0])))
    assert -20.0 <= pel_rx_deg <= -10.0, f"Sit pose missing posterior pelvic tilt (pel_rx={pel_rx_deg:+.1f} deg)"

    d_sit = ch.deform(include_garment=True, include_hair=False, n_xpbd_iters=4)
    gv = d_sit.garment_verts.astype(np.float64)
    lv = d_sit.legs_verts.astype(np.float64)

    g_area = 0.5 * np.linalg.norm(np.cross(gv[gt[:, 1]] - gv[gt[:, 0]], gv[gt[:, 2]] - gv[gt[:, 0]]), axis=1)
    g_ratio = g_area[g_outer_sk] / np.maximum(1e-6, g_area_r[g_outer_sk])
    assert float(g_ratio.min()) >= 0.45, f"Sit skirt triangle quality regressed (min ratio={g_ratio.min():.2f})"

    m_butt = (np.abs(l_rest[:, 0] - hip_x) < 2.0) & (l_rest[:, 2] < -3.0) & (l_rest[:, 1] > -52.0) & (l_rest[:, 1] < -34.0)
    m_th_b = (np.abs(l_rest[:, 0] - hip_x) < 2.0) & (l_rest[:, 2] < -3.0) & (l_rest[:, 1] > -66.0) & (l_rest[:, 1] < -54.0)
    butt_hang = float(lv[m_th_b, 1].min() - lv[m_butt, 1].min())
    assert butt_hang <= 2.2, f"Seated glute underside not flush ({butt_hang:+.2f}u)"

    m_gf_hem = (g_reg == 0) & (~g_lin) & (np.abs(g_rest[:, 0] - hip_x) < 3.0) & (g_rest[:, 2] > 4.0) & (g_rest[:, 1] < -th * 0.46)
    m_th_top = (np.abs(l_rest[:, 0] - hip_x) < 2.5) & (l_rest[:, 2] > 3.0) & (l_rest[:, 1] > -62.0) & (l_rest[:, 1] < -50.0)
    lap_gap = float(gv[m_gf_hem, 1].mean() - lv[m_th_top, 1].max())
    assert 0.2 <= lap_gap <= 3.0, f"Seated front jacket hem not resting cleanly on lap (gap={lap_gap:+.2f}u)"

    # 3. Walk 0.0: zero floating front diving board (front hem stays tailored near thigh!)
    ch.reset_pose().pose_walk(0.0, WalkCycleConfig(apply_root_motion=False))
    d_w = ch.deform(include_garment=True, include_hair=False, n_xpbd_iters=4)
    gv_w = d_w.garment_verts.astype(np.float64)
    lv_w = d_w.legs_verts.astype(np.float64)
    m_gfl = (g_reg == 0) & (~g_lin) & (np.abs(g_rest[:, 0] + hip_x) < 3.0) & (g_rest[:, 2] > 4.0) & (g_rest[:, 1] < -th * 0.44)
    m_lfl = (np.abs(l_rest[:, 0] + hip_x) < 2.5) & (l_rest[:, 2] > 3.0) & (l_rest[:, 1] > -62.0) & (l_rest[:, 1] < -32.0)
    assert float(gv_w[m_gfl, 2].max() - lv_w[m_lfl, 2].max()) <= 3.2, (
        f"Walk 0.0 jacket front protrudes too far ahead of thigh ({gv_w[m_gfl,2].max():.1f} vs {lv_w[m_lfl,2].max():.1f})"
    )


def test_phase75_realistic_seated_butt_contour_and_clean_hip_shading() -> None:
    """Locks Phase 75: flat seated weight-bearing underside, full rounded rear glute cheek, and zero dark hip stripe."""
    from engine.characters.three_d.cloth_solver import compute_hem_cast_shadow_on_legs_numba
    from engine.characters.three_d.pose import quat_rotate_vec
    from engine.characters.three_d.skinning import skin_dqs_numba

    ch = Character3D(CharacterPresets.businessman(), subdiv_levels=1, include_garment=True, include_hair=False)
    rp = ch.rest_pose
    th = float(rp.torso_h)
    hip_x = float(rp.bone_heads[BONE_INDEX["thigh_R"], 0])
    l_rest = ch.legs.mesh.sim_verts[ch.legs.mesh.render_sim_idx].astype(np.float64)

    ch.reset_pose().pose_sit(progress=1.0)
    d = ch.deform(include_garment=True, include_hair=False, n_xpbd_iters=4)
    lv = d.legs_verts.astype(np.float64)

    m_side = (l_rest[:, 0] > 2.0) & (l_rest[:, 1] > -75.0) & (l_rest[:, 1] < -25.0)
    sz = lv[m_side, 2]
    sy = lv[m_side, 1]
    y_thigh_bot = float(sy[(sz >= -26.0) & (sz <= -14.0)].min())
    y_butt_mid = float(sy[(sz >= -44.0) & (sz <= -36.0)].min())
    y_butt_rear = float(sy[(sz >= -50.0) & (sz <= -44.0)].min())
    assert abs(y_butt_mid - y_thigh_bot) <= 1.8, f"Mid-butt step vs thigh bottom too large ({y_butt_mid:.2f} vs {y_thigh_bot:.2f})"
    assert y_butt_rear <= y_thigh_bot + 1.6, f"Rear butt scooped upward into diagonal wedge ({y_butt_rear:.2f} vs {y_thigh_bot:.2f})"

    m_rear_g = (np.abs(l_rest[:, 0] - hip_x) < 4.0) & (l_rest[:, 2] < -4.0) & (l_rest[:, 1] > -46.0) & (l_rest[:, 1] < -32.0)
    assert float(lv[m_rear_g, 2].min()) <= -49.8, f"Seated rear buttock lacks rounded fullness (min Z={lv[m_rear_g, 2].min():.2f})"

    pel_b = BONE_INDEX["pelvis"]
    p_up = quat_rotate_vec(d.posed_quats[pel_b], np.array([0.0, 1.0, 0.0], dtype=np.float32))
    p_org = skin_dqs_numba(
        np.zeros((1, 3), dtype=np.float32),
        np.array([[pel_b, 0, 0, 0]], dtype=np.int32),
        np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        d.dq_r, d.dq_d,
    )[0]
    bc = ch.legs.mesh.render_colors
    dc = compute_hem_cast_shadow_on_legs_numba(d.legs_verts, bc, p_org, p_up, th, float(rp.arm_r), float(rp.torso_w))
    m_lat_hip = (l_rest[:, 0] > 18.0) & (np.abs(l_rest[:, 2]) < 2.5) & (l_rest[:, 1] > -52.0) & (l_rest[:, 1] < -38.0)
    assert float(np.max(bc[m_lat_hip, 0] - dc[m_lat_hip, 0])) <= 0.17, "Dark stripe across seated lateral hip!"
    m_knee = np.linalg.norm(l_rest - rp.bone_heads[BONE_INDEX["shin_R"]][None, :], axis=1) < 15.0
    assert float(np.max(np.abs(dc[m_knee, :3] - bc[m_knee, :3]))) < 1e-3


def test_phase76_unified_circular_arc_hip_zero_void_and_convex_seat() -> None:
    """Locks Phase 76: zero seated side-view void under jacket hem, flush convex butt underside, & C2 hip ROM."""
    from engine.characters.three_d.locomotion import WalkCycleConfig

    ch = Character3D(CharacterPresets.businessman(), subdiv_levels=1, include_garment=True, include_hair=False)
    rp = ch.rest_pose
    l_rest = ch.legs.mesh.sim_verts[ch.legs.mesh.render_sim_idx].astype(np.float64)
    lt = ch.legs.mesh.render_tris
    l_ctr_r = (l_rest[lt[:, 0]] + l_rest[lt[:, 1]] + l_rest[lt[:, 2]]) / 3.0
    l_area_r = 0.5 * np.linalg.norm(np.cross(l_rest[lt[:, 1]] - l_rest[lt[:, 0]], l_rest[lt[:, 2]] - l_rest[lt[:, 0]]), axis=1)
    l_hip_t = (l_ctr_r[:, 1] > -65.0) & (l_ctr_r[:, 1] < -25.0)
    gt = ch.garment.mesh.render_tris
    g_lin = ch.garment.is_lining[ch.garment.mesh.render_sim_idx]
    g_reg = ch.garment.region_tag[ch.garment.mesh.render_sim_idx]

    # 1. Exact rest-pose identity (0.000u drift)
    ch.reset_pose()
    d_rest = ch.deform(include_garment=False, include_hair=False)
    assert float(np.max(np.linalg.norm(d_rest.legs_verts.astype(np.float64) - l_rest, axis=1))) < 1e-3

    # 2. Sit 1.0 solid side-view silhouette: ZERO enclosed empty voids under jacket hem + flush butt underside
    ch.reset_pose().pose_sit(progress=1.0)
    d_sit = ch.deform(include_garment=True, include_hair=False, n_xpbd_iters=4)
    lv = d_sit.legs_verts.astype(np.float64)
    gv = d_sit.garment_verts.astype(np.float64)

    w_g, h_g = 64, 34
    z_min, z_max, y_min, y_max = -58.0, -10.0, -98.0, -68.0
    zz = np.linspace(z_min + 0.5 * (z_max - z_min) / w_g, z_max - 0.5 * (z_max - z_min) / w_g, w_g)
    yy = np.linspace(y_max - 0.5 * (y_max - y_min) / h_g, y_min + 0.5 * (y_max - y_min) / h_g, h_g)
    zg, yg = np.meshgrid(zz, yy)

    def _raster(verts: np.ndarray, tris: np.ndarray, mask_v=None) -> np.ndarray:
        cov = np.zeros((h_g, w_g), dtype=bool)
        v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
        if mask_v is not None:
            kp = mask_v[tris[:, 0]] | mask_v[tris[:, 1]] | mask_v[tris[:, 2]]
            v0, v1, v2 = v0[kp], v1[kp], v2[kp]
        kx = (v0[:, 0] > -1.0) | (v1[:, 0] > -1.0) | (v2[:, 0] > -1.0)
        for a, b, c in zip(v0[kx], v1[kx], v2[kx]):
            az, ay, bz, by, cz, cy = a[2], a[1], b[2], b[1], c[2], c[1]
            z0, z1 = min(az, bz, cz), max(az, bz, cz)
            y0, y1 = min(ay, by, cy), max(ay, by, cy)
            if z1 < z_min or z0 > z_max or y1 < y_min or y0 > y_max:
                continue
            c0 = max(0, int((z0 - z_min) / (z_max - z_min) * w_g))
            c1 = min(w_g - 1, int((z1 - z_min) / (z_max - z_min) * w_g) + 1)
            r0 = max(0, int((y_max - y1) / (y_max - y_min) * h_g))
            r1 = min(h_g - 1, int((y_max - y0) / (y_max - y_min) * h_g) + 1)
            pz, py = zg[r0:r1 + 1, c0:c1 + 1], yg[r0:r1 + 1, c0:c1 + 1]
            e0 = (bz - az) * (py - ay) - (by - ay) * (pz - az)
            e1 = (cz - bz) * (py - by) - (cy - by) * (pz - bz)
            e2 = (az - cz) * (py - cy) - (ay - cy) * (pz - cz)
            cov[r0:r1 + 1, c0:c1 + 1] |= (
                ((e0 >= -1e-6) & (e1 >= -1e-6) & (e2 >= -1e-6))
                | ((e0 <= 1e-6) & (e1 <= 1e-6) & (e2 <= 1e-6))
            )
        return cov

    comb = _raster(lv, lt) | _raster(gv, gt, (g_reg == 0) & (~g_lin))
    voids = 0
    for r in range(1, h_g - 1):
        y_val = y_max - (r + 0.5) / h_g * (y_max - y_min)
        if y_val <= -74.5:
            xs = np.nonzero(comb[r])[0]
            if xs.size >= 2:
                voids += int(np.sum(~comb[r, xs[0]:xs[-1] + 1]))
    assert voids == 0, f"Seated side-view silhouette has {voids} enclosed void pixels under jacket hem"

    hip_x = float(rp.bone_heads[BONE_INDEX["thigh_R"], 0])
    m_butt = (np.abs(l_rest[:, 0] - hip_x) < 2.0) & (l_rest[:, 2] < -3.0) & (l_rest[:, 1] > -52.0) & (l_rest[:, 1] < -34.0)
    m_th_b = (np.abs(l_rest[:, 0] - hip_x) < 2.0) & (l_rest[:, 2] < -3.0) & (l_rest[:, 1] > -66.0) & (l_rest[:, 1] < -54.0)
    butt_hang = float(lv[m_th_b, 1].min() - lv[m_butt, 1].min())
    assert butt_hang <= 2.1, f"Seated butt hangs too far below thigh underside ({butt_hang:+.2f}u)"

    # 3. C2 hip Jacobian quality across Walk, Run, Crouch, Sit, & 42-deg Split (zero collapsed hip triangles)
    for lbl, min_r, fn in (
        ("Walk 0.0", 0.50, lambda c: c.pose_walk(0.0, WalkCycleConfig(apply_root_motion=False))),
        ("Run 0.15", 0.45, lambda c: c.pose_run(0.15, apply_root_motion=False)),
        ("Crouch",   0.40, lambda c: c.pose_crouch(depth=0.42)),
        ("Sit 1.0",  0.25, lambda c: c.pose_sit(progress=1.0)),
        ("Split 42", 0.35, lambda c: (c.set_bone_euler("thigh_L", rz_deg=-42.0), c.set_bone_euler("thigh_R", rz_deg=42.0))),
    ):
        ch.reset_pose()
        fn(ch)
        dp = ch.deform(include_garment=False, include_hair=False)
        lvp = dp.legs_verts.astype(np.float64)
        la = 0.5 * np.linalg.norm(np.cross(lvp[lt[:, 1]] - lvp[lt[:, 0]], lvp[lt[:, 2]] - lvp[lt[:, 0]]), axis=1)
        r_min = float((la[l_hip_t] / np.maximum(1e-6, l_area_r[l_hip_t])).min())
        assert r_min >= min_r, f"{lbl}: hip triangle area ratio {r_min:.3f} < {min_r}"


def test_phase77_garment_body_occlusion_mask_zero_skin_leak() -> None:
    """Locks Phase 77: zero bare-pelvis or covered torso/arm skin leakage across all shirt styles & seated/crouched poses."""
    from engine.characters.three_d.garment import compute_body_occlusion_tri_mask

    for nm, cfg in (
        ("businessman",  CharacterPresets.businessman()),
        ("casual",       CharacterPresets.casual()),
        ("athlete",      CharacterPresets.athlete()),
        ("woman_leader", CharacterPresets.woman_leader()),
    ):
        ch = Character3D(cfg, subdiv_levels=1, include_garment=True, include_hair=False)
        body = ch.body
        garm = ch.garment
        rp = ch.rest_pose
        r_tris = body.mesh.render_tris
        r_sim = body.mesh.render_sim_idx
        rv0 = body.mesh.sim_verts[r_sim].astype(np.float64)
        r_reg = body.body_region_id[r_sim]
        base_mask = body.tri_mask_base | body.tri_mask_larm_low | body.tri_mask_rarm_low

        # 1a. With garment active: zero visible bare-body torso triangles below waist, & zero head/hand masking!
        occ_g = compute_body_occlusion_tri_mask(body, garment=garm, has_legs=True)
        vis_g = base_mask & (~occ_g)
        vis_v = np.unique(r_tris[vis_g])
        vis_torso_y = rv0[vis_v[r_reg[vis_v] == 0], 1]
        assert vis_torso_y.size > 0, f"{nm}: neck/throat skin completely vanished"
        assert float(vis_torso_y.min()) > 5.0, f"{nm}: lower torso/pelvis skin still unmasked under garment ({vis_torso_y.min():+.1f}u)"

        # Hands (region 3/4) & head (region 5) must NEVER be occluded
        hand_or_head_t = np.isin(r_reg[r_tris[:, 0]], (3, 4, 5))
        assert not np.any(occ_g & hand_or_head_t), f"{nm}: head or hand triangle erroneously occluded"

        # Tank top keeps arms completely unmasked; long-sleeve suit masks covered arms cleanly
        if not garm.has_sleeves:
            assert not np.any(occ_g & np.isin(r_reg[r_tris[:, 0]], (1, 2))), f"{nm}: tank top must not occlude arms"
        elif garm.is_long_sleeve:
            arm_t = np.isin(r_reg[r_tris[:, 0]], (1, 2))
            assert int(np.sum(occ_g & arm_t)) > int(0.60 * np.sum(arm_t)), f"{nm}: long sleeve did not mask covered arm"

        # 1b. Bare torso + trousers (`garment=None, has_legs=True`): upper bare chest/waist stays visible,
        #     while redundant pelvis cap inside hip-bend zone is masked -> ZERO peach protrusion behind seated/crouched butt!
        occ_bare = compute_body_occlusion_tri_mask(body, garment=None, has_legs=True)
        vis_bare = base_mask & (~occ_bare)
        vis_bv = np.unique(r_tris[vis_bare])
        vis_bt_y = rv0[vis_bv[r_reg[vis_bv] == 0], 1]
        assert float(vis_bt_y.min()) > float(rp.bone_heads[BONE_INDEX["thigh_R"], 1]) + float(rp.leg_r) * 0.45

        if nm == "businessman":
            for lbl, fn in (
                ("Sit 1.0",    lambda c: c.pose_sit(progress=1.0)),
                ("Crouch",     lambda c: c.pose_crouch(depth=0.50)),
                ("DeepCrouch", lambda c: c.pose_crouch(depth=0.78)),
                ("PelvisTilt", lambda c: (c.set_bone_euler("pelvis", rx_deg=-20.0), c.set_bone_euler("thigh_L", rx_deg=-90.0), c.set_bone_euler("thigh_R", rx_deg=-90.0))),
            ):
                ch.reset_pose()
                fn(ch)
                d = ch.deform(include_garment=True, include_hair=False, n_xpbd_iters=4)
                bv = d.body_verts.astype(np.float64)
                gv = d.garment_verts.astype(np.float64)
                g_bk = (garm.region_tag[garm.mesh.render_sim_idx] == 0) & (~garm.is_lining[garm.mesh.render_sim_idx]) & (garm.mesh.sim_verts[garm.mesh.render_sim_idx, 2] < -2.0)
                hem_y = float(gv[g_bk, 1].min())
                vis_t_idx = vis_v[r_reg[vis_v] == 0]
                assert not np.any(bv[vis_t_idx, 1] < hem_y + 5.0), f"{lbl}: bare torso skin exposed near/below jacket hem"


def test_phase78_anatomical_seated_glute_flat_support_and_smoothness() -> None:
    """Locks Phase 78: flat seated butt-to-thigh support plane, full rear glute under jacket hem, & smooth glute shading."""
    from collections import defaultdict

    ch = Character3D(CharacterPresets.businessman(), subdiv_levels=1, include_garment=True, include_hair=False)
    rp = ch.rest_pose
    l_rest = ch.legs.mesh.sim_verts[ch.legs.mesh.render_sim_idx].astype(np.float64)
    lt = ch.legs.mesh.render_tris
    l_ctr_r = (l_rest[lt[:, 0]] + l_rest[lt[:, 1]] + l_rest[lt[:, 2]]) / 3.0

    # 1. Rest pose exact identity (0.000u drift)
    ch.reset_pose()
    d_rest = ch.deform(include_garment=False, include_hair=False)
    assert float(np.max(np.linalg.norm(d_rest.legs_verts.astype(np.float64) - l_rest, axis=1))) < 1e-3

    # 2. Sit 1.0: flat seated butt-to-thigh support line (`|Y_butt - Y_thigh| <= 0.8u`, no rear scoop or under-thigh droop!)
    ch.reset_pose().pose_sit(progress=1.0)
    d = ch.deform(include_garment=True, include_hair=False, n_xpbd_iters=4)
    lv = d.legs_verts.astype(np.float64)
    m_l = l_rest[:, 0] < -0.5

    y_rear_butt = float(lv[m_l & (lv[:, 2] >= -48.0) & (lv[:, 2] < -40.0), 1].min())
    y_mid_seat = float(lv[m_l & (lv[:, 2] >= -40.0) & (lv[:, 2] < -30.0), 1].min())
    y_thigh_bot = float(lv[m_l & (lv[:, 2] >= -28.0) & (lv[:, 2] < -20.0), 1].min())
    assert abs(y_rear_butt - y_thigh_bot) <= 0.85, (
        f"Seated rear butt scooped above thigh underside (rear={y_rear_butt:+.2f}, thigh={y_thigh_bot:+.2f})"
    )
    assert abs(y_mid_seat - y_thigh_bot) <= 0.85, (
        f"Seated mid-butt/prox-thigh uneven (mid={y_mid_seat:+.2f}, thigh={y_thigh_bot:+.2f})"
    )

    # Full rear butt depth directly below rear jacket hem (Z in [-52..-48] must already reach within <= 1.4u of seat plane!)
    y_back_corner = float(lv[m_l & (lv[:, 2] >= -52.0) & (lv[:, 2] < -48.0), 1].min())
    assert y_back_corner - y_thigh_bot <= 1.45, (
        f"Rear butt corner chamfered too high under jacket hem (Z[-52..-48] Y={y_back_corner:+.2f} vs seat {y_thigh_bot:+.2f})"
    )

    # 3. Smooth outer lateral/posterior seated glute shading (95th-percentile dihedral < 25 deg on L1)
    e2t = defaultdict(list)
    for ti, (a, b, c) in enumerate(lt):
        for u, v in ((a, b), (b, c), (c, a)):
            e2t[(min(u, v), max(u, v))].append(ti)
    fn = np.cross(lv[lt[:, 1]] - lv[lt[:, 0]], lv[lt[:, 2]] - lv[lt[:, 0]])
    fn /= np.maximum(1e-8, np.linalg.norm(fn, axis=1, keepdims=True))
    outer_dih = [
        float(np.degrees(np.arccos(np.clip(np.dot(fn[ts[0]], fn[ts[1]]), -1.0, 1.0))))
        for ts in e2t.values()
        if len(ts) == 2 and l_ctr_r[ts[0], 0] < -4.0 and -56.0 < l_ctr_r[ts[0], 1] < -22.0 and l_ctr_r[ts[0], 2] < 2.0
    ]
    assert float(np.percentile(outer_dih, 95)) < 25.0, (
        f"Seated outer butt shading too rough (p95 dihedral={np.percentile(outer_dih, 95):.1f} deg)"
    )


def test_phase81_studio_upper_body_arms_shoulders_elbows_and_twist() -> None:
    """Locks Phase 81: zero straight-arm pancake collapse, scapulohumeral clavicle rhythm, smooth twist, & deep elbows."""
    from collections import defaultdict
    from engine.characters.three_d.garment import _closest_point_on_tri_vec
    from engine.characters.three_d.pose import evaluate_skeleton_pose_3d_world
    from engine.characters.three_d.viewer import JointInspectorState

    ch = Character3D(CharacterPresets.businessman(), subdiv_levels=1, include_garment=True, include_hair=False)
    rp = ch.rest_pose
    gt, bt = ch.garment.mesh.render_tris, ch.body.mesh.render_tris
    bt_sim = ch.body.mesh.sim_tris
    g_rest = ch.garment.mesh.sim_verts[ch.garment.mesh.render_sim_idx].astype(np.float64)
    b_rest = ch.body.mesh.sim_verts[ch.body.mesh.render_sim_idx].astype(np.float64)
    g_reg = ch.garment.region_tag[ch.garment.mesh.render_sim_idx]
    g_lin = ch.garment.is_lining[ch.garment.mesh.render_sim_idx]
    b_reg = ch.body.body_region_id[ch.body.mesh.render_sim_idx]
    sh0 = rp.bone_heads[BONE_INDEX["upper_arm_R"]].astype(np.float64)
    ax0 = rp.bone_dirs[BONE_INDEX["upper_arm_R"]].astype(np.float64)
    ul, ll = float(rp.uarm_len), float(rp.larm_len)

    s_g = (g_rest - sh0[None, :]) @ ax0
    s_b = (b_rest - sh0[None, :]) @ ax0
    m_ua_g = (~g_lin) & (g_reg == 2) & (s_g >= ul * 0.30) & (s_g <= ul * 0.50)
    m_fa_g = (~g_lin) & (g_reg == 2) & (s_g >= ul + ll * 0.42) & (s_g <= ul + ll * 0.72)
    m_ua_b = (b_reg == 2) & (s_b >= ul * 0.30) & (s_b <= ul * 0.50)
    m_fa_b = (b_reg == 2) & (s_b >= ul + ll * 0.42) & (s_b <= ul + ll * 0.72)
    r_ua_g0 = np.linalg.norm((g_rest[m_ua_g] - sh0) - np.outer(s_g[m_ua_g], ax0), axis=1)
    r_fa_g0 = np.linalg.norm((g_rest[m_fa_g] - sh0) - np.outer(s_g[m_fa_g], ax0), axis=1)
    r_ua_b0 = np.linalg.norm((b_rest[m_ua_b] - sh0) - np.outer(s_b[m_ua_b], ax0), axis=1)
    r_fa_b0 = np.linalg.norm((b_rest[m_fa_b] - sh0) - np.outer(s_b[m_fa_b], ax0), axis=1)

    def _build_ep(tris, rest, keep_v, s_lo, s_hi):
        keep = keep_v[tris[:, 0]] & keep_v[tris[:, 1]] & keep_v[tris[:, 2]]
        ts_sub = tris[keep]
        e2t = defaultdict(list)
        for ti, (a, b, c) in enumerate(ts_sub):
            for u, v in ((a, b), (b, c), (c, a)):
                e2t[(min(u, v), max(u, v))].append(ti)
        ep = [
            (t_l[0], t_l[1])
            for (u, v), t_l in e2t.items()
            if len(t_l) == 2 and s_lo <= float((0.5 * (rest[u] + rest[v]) - sh0) @ ax0) <= s_hi and 0.5 * (rest[u, 0] + rest[v, 0]) > 8.0
        ]
        return ts_sub, np.array([p[0] for p in ep], dtype=np.int32), np.array([p[1] for p in ep], dtype=np.int32)

    g_el_ep = _build_ep(gt, g_rest, (~g_lin) & (g_reg == 2), 16.0, 46.0)
    b_el_ep = _build_ep(bt, b_rest, b_reg == 2, 16.0, 46.0)

    def _dih(verts, pack):
        ts_sub, a, b = pack
        fn = np.cross(verts[ts_sub[:, 1]] - verts[ts_sub[:, 0]], verts[ts_sub[:, 2]] - verts[ts_sub[:, 0]])
        fn /= np.maximum(1e-8, np.linalg.norm(fn, axis=1, keepdims=True))
        angs = np.degrees(np.arccos(np.clip(np.sum(fn[a] * fn[b], axis=1), -1.0, 1.0)))
        return float(angs.max()), float(np.percentile(angs, 95))

    # 1. Scapulohumeral clavicle rhythm elevates clavicle while keeping arm world direction exact!
    ch.reset_pose()
    ji_r = JointInspectorState()
    ji_r.set_angle("upper_arm_R", 0, 110.0, apply_mirror=False)
    ji_r.apply_to_pose(ch.pose, rp)
    ph_auto, pq_auto, _, _ = evaluate_skeleton_pose_3d_world(ch.pose, rp, auto_twist=True)
    ph_raw, _, _, _ = evaluate_skeleton_pose_3d_world(ch.pose, rp, auto_twist=False)
    assert abs(float(pq_auto[BONE_INDEX["clavicle_R"], 0])) < 0.995, "Clavicle failed to elevate on 110-deg raise"
    d_auto = ph_auto[BONE_INDEX["lower_arm_R"]] - ph_auto[BONE_INDEX["upper_arm_R"]]
    d_raw = ph_raw[BONE_INDEX["lower_arm_R"]] - ph_raw[BONE_INDEX["upper_arm_R"]]
    d_auto /= np.linalg.norm(d_auto); d_raw /= np.linalg.norm(d_raw)
    assert float(np.dot(d_auto, d_raw)) > 0.999, "Clavicle compensation altered humerus world direction"

    # 2. Zero straight-arm pancake collapse & smooth deep-elbow / pronation / roll / spine-twist deformation!
    for lbl, bends, max_g_el, min_r_ua, min_r_fa in (
        ("Shldr Swing +90", [("upper_arm_R", 1, 90.0)],                             30.0, 0.76, 0.95),
        ("Shldr Roll +90",  [("upper_arm_R", 2, 90.0)],                             35.0, 0.88, 0.95),
        ("Spine Twist +40", [("spine_lower", 1, 20.0), ("spine_chest", 1, 20.0)],   30.0, 0.88, 0.95),
        ("Elbow Pron +85",  [("lower_arm_R", 1, 85.0)],                             45.0, 0.88, 0.92),
        ("Elbow Flex 110",  [("lower_arm_R", 0, 110.0)],                            45.0, 0.85, 0.92),
        ("Swing90+Elb110",  [("upper_arm_R", 1, 90.0), ("lower_arm_R", 0, 110.0)],  55.0, 0.76, 0.92),
        ("Elbow Flex 135",  [("lower_arm_R", 0, 135.0)],                           105.0, 0.44, 0.90),
    ):
        ch.reset_pose()
        ji = JointInspectorState()
        for bk, ai, deg in bends:
            ji.set_angle(bk, ai, deg, apply_mirror=False)
        ji.apply_to_pose(ch.pose, rp)
        d = ch.deform(include_garment=True, include_hair=False, n_xpbd_iters=2)
        bv, gv, ph = d.body_verts.astype(np.float64), d.garment_verts.astype(np.float64), d.posed_heads.astype(np.float64)

        S, E, W = ph[BONE_INDEX["upper_arm_R"]], ph[BONE_INDEX["lower_arm_R"]], ph[BONE_INDEX["hand_R"]]
        t1 = (E - S) / max(1e-6, float(np.linalg.norm(E - S)))
        t2 = (W - E) / max(1e-6, float(np.linalg.norm(W - E)))
        for tag, pts, m_v, orig, ax_p, r0, lim in (
            ("B_UA", bv, m_ua_b, S, t1, r_ua_b0, min_r_ua),
            ("B_FA", bv, m_fa_b, E, t2, r_fa_b0, min_r_fa),
            ("G_UA", gv, m_ua_g, S, t1, r_ua_g0, min_r_ua),
            ("G_FA", gv, m_fa_g, E, t2, r_fa_g0, min_r_fa),
        ):
            rel = pts[m_v] - orig
            r1 = np.linalg.norm(rel - np.outer(rel @ ax_p, ax_p), axis=1)
            r_ratio = float(np.min(r1 / r0))
            assert r_ratio >= lim, f"{lbl} {tag}: radial collapse {r_ratio:.2f} < {lim}"

        bo_el = t1 - t2
        bo_n = float(np.linalg.norm(bo_el))
        if bo_n > 1e-4:
            bo_el = bo_el / bo_n
            for nm_el, pts_el, pack_el, lim_el in (("bare", bv, b_el_ep, 50.0), ("garment", gv, g_el_ep, max_g_el)):
                ts_s, ea, eb = pack_el
                fn_s = np.cross(pts_el[ts_s[:, 1]] - pts_el[ts_s[:, 0]], pts_el[ts_s[:, 2]] - pts_el[ts_s[:, 0]])
                fn_s /= np.maximum(1e-8, np.linalg.norm(fn_s, axis=1, keepdims=True))
                a_s = np.degrees(np.arccos(np.clip(np.sum(fn_s[ea] * fn_s[eb], axis=1), -1.0, 1.0)))
                tc_s = 0.5 * (pts_el[ts_s[ea]].mean(axis=1) + pts_el[ts_s[eb]].mean(axis=1))
                m_o = ((tc_s - E) @ bo_el) > 0.0
                if np.any(m_o):
                    assert float(a_s[m_o].max()) < lim_el, f"{lbl}: {nm_el} outer elbow crease max={a_s[m_o].max():.1f} >= {lim_el}"
        else:
            be_m, be_p = _dih(bv, b_el_ep)
            ge_m, ge_p = _dih(gv, g_el_ep)
            assert be_m < 60.0 and be_p < 24.0, f"{lbl}: bare straight elbow crease max={be_m:.1f}, p95={be_p:.1f}"
            assert ge_m < max_g_el, f"{lbl}: garment straight elbow crease max={ge_m:.1f} >= {max_g_el} (p95={ge_p:.1f})"

        # Verify K=6 zero skin-through-sleeve clearance on elbow bend poses
        if lbl in ("Swing90+Elb110", "Elbow Flex 135"):
            g_sim_idx = ch.garment.mesh.render_sim_idx
            m_el_r = (~g_lin) & (g_reg == 2) & (s_g >= 16.0) & (s_g <= 46.0)
            sim_el = g_sim_idx[m_el_r]
            pts_c = gv[m_el_r]
            nbr_t = ch.garment.bind_nbr_tris[sim_el]
            bv_s = bv[np.argsort(ch.body.mesh.render_sim_idx)]
            # Compare against actual render-mapped body sim verts
            b_sim_v = np.empty((len(ch.body.mesh.sim_verts), 3), dtype=np.float64)
            b_sim_v[ch.body.mesh.render_sim_idx] = bv
            b_sim_n = np.empty((len(ch.body.mesh.sim_verts), 3), dtype=np.float64)
            b_sim_n[ch.body.mesh.render_sim_idx] = d.body_norms.astype(np.float64)
            d2_n, bary_n = _closest_point_on_tri_vec(
                pts_c[:, None, :],
                b_sim_v[bt_sim[nbr_t, 0]], b_sim_v[bt_sim[nbr_t, 1]], b_sim_v[bt_sim[nbr_t, 2]],
            )
            bj = np.argmin(d2_n, axis=1)
            rr = np.arange(len(sim_el))
            bt_b = nbr_t[rr, bj]; bb_b = bary_n[rr, bj]
            va, vb, vc = bt_sim[bt_b, 0], bt_sim[bt_b, 1], bt_sim[bt_b, 2]
            bp = bb_b[:, 0:1]*b_sim_v[va] + bb_b[:, 1:2]*b_sim_v[vb] + bb_b[:, 2:3]*b_sim_v[vc]
            bn_i = bb_b[:, 0:1]*b_sim_n[va] + bb_b[:, 1:2]*b_sim_n[vb] + bb_b[:, 2:3]*b_sim_n[vc]
            bn_i /= np.maximum(1e-6, np.linalg.norm(bn_i, axis=1, keepdims=True))
            min_m = float(np.min(np.einsum("ij,ij->i", pts_c - bp, bn_i) - ch.garment.bind_min_clear[sim_el]))
            assert min_m >= -0.02, f"{lbl}: sleeve skin poke-through ({min_m:+.4f}u)"


def test_phase82_universal_extreme_stretch_and_border_occlusion() -> None:
    """Locks Phase 82: border-aware shoulder/seam occlusion (zero skin tears) + inverse-rest-length strain equalization."""
    from engine.characters.three_d.garment import compute_body_occlusion_tri_mask, _closest_point_on_tri_vec
    from engine.characters.three_d.viewer import JointInspectorState

    ch = Character3D(CharacterPresets.businessman(), subdiv_levels=1, include_garment=True, include_hair=False)
    rp = ch.rest_pose
    b, g = ch.body, ch.garment
    assert g.bind_nbr_tris.shape[1] == 12, f"Expected K=12 cross-region binding, got K={g.bind_nbr_tris.shape[1]}"

    # 1. Border-aware occlusion covers clavicle, pectoral, and mixed torso/arm seam triangles under suit
    occ = compute_body_occlusion_tri_mask(b, garment=g, has_legs=True)
    bt = b.mesh.render_tris
    rv = b.mesh.sim_verts[b.mesh.render_sim_idx].astype(np.float64)
    r_reg = b.body_region_id[b.mesh.render_sim_idx]
    vis_body = (b.tri_mask_base | b.tri_mask_larm_low | b.tri_mask_rarm_low) & (~occ)
    tri_c = (rv[bt[:, 0]] + rv[bt[:, 1]] + rv[bt[:, 2]]) / 3.0
    m_sh_cov = vis_body & (tri_c[:, 1] > 12.0) & (tri_c[:, 1] < 36.5) & (np.abs(tri_c[:, 0]) > 11.0)
    assert int(m_sh_cov.sum()) == 0, f"Covered shoulder/clavicle/seam tris still unoccluded: {int(m_sh_cov.sum())}"

    # 2. Extreme shoulder + elbow bends keep strain equalized and zero covered-shoulder skin poke-through!
    ep = g.mesh.edge_pairs
    el0 = g.mesh.edge_rest_len
    em_r = 0.5 * (g.mesh.sim_verts[ep[:, 0]] + g.mesh.sim_verts[ep[:, 1]])
    m_e_sh = (em_r[:, 0] > 8.0) & (em_r[:, 1] > 10.0) & (~g.is_lining[ep[:, 0]]) & (~g.is_lining[ep[:, 1]])
    gv_r0 = g.mesh.sim_verts[g.mesh.render_sim_idx].astype(np.float64)
    g_lin_r = g.is_lining[g.mesh.render_sim_idx]
    gt_r = g.mesh.render_tris
    g_out_t = ~np.any(g_lin_r[gt_r], axis=1)
    gc_r0 = (gv_r0[gt_r[:, 0]] + gv_r0[gt_r[:, 1]] + gv_r0[gt_r[:, 2]]) / 3.0
    gt_sub = gt_r[g_out_t & (gc_r0[:, 0] > 4.0) & (gc_r0[:, 1] > 5.0) & (gc_r0[:, 1] < 44.0)]

    vis_v_mask = np.zeros(len(rv), dtype=bool)
    vis_v_mask[bt[vis_body].ravel()] = True
    m_bv_sh = vis_v_mask & (rv[:, 0] > 11.5) & (rv[:, 1] > 10.0) & (rv[:, 1] < 36.5) & (r_reg != 5)
    assert int(m_bv_sh.sum()) == 0, f"Visible covered shoulder verts remain ({int(m_bv_sh.sum())})"

    for lbl, bends, max_st, max_p99 in (
        ("Shldr Swing +95",       [("upper_arm_R", 1, 95.0)],                                                      2.35, 1.85),
        ("Swing85+Raise45+Elb90", [("upper_arm_R", 1, 85.0), ("upper_arm_R", 0, 45.0), ("lower_arm_R", 0, 90.0)],  2.55, 1.95),
        ("Elbow Flex 135",        [("lower_arm_R", 0, 135.0)],                                                     1.80, 1.55),
    ):
        ch.reset_pose()
        ji = JointInspectorState()
        for bk, ai, deg in bends:
            ji.set_angle(bk, ai, deg, apply_mirror=False)
        ji.apply_to_pose(ch.pose, rp)
        d = ch.deform(include_garment=True, include_hair=False, n_xpbd_iters=4)
        gv = d.garment_verts.astype(np.float64)
        assert np.all(np.isfinite(gv)), f"{lbl}: non-finite garment verts"
        g_sim = np.empty((len(g.mesh.sim_verts), 3), dtype=np.float64)
        g_sim[g.mesh.render_sim_idx] = gv
        st = np.linalg.norm(g_sim[ep[:, 0]] - g_sim[ep[:, 1]], axis=1) / np.maximum(1e-5, el0)
        st_max = float(st[m_e_sh].max())
        st_p99 = float(np.percentile(st[m_e_sh], 99))
        assert st_max <= max_st, f"{lbl}: localized stretch {st_max:.2f}x > {max_st:.2f}x"
        assert st_p99 <= max_p99, f"{lbl}: p99 stretch {st_p99:.2f}x > {max_p99:.2f}x"


def test_phase83_exact_cone_raycast_zero_hollow_cutouts_all_styles() -> None:
    """Locks Phase 83: exact 5-ray cone occlusion eliminates open-garment hollow holes while masking 100% of covered suit shoulders."""
    from engine.characters.three_d.garment import compute_body_occlusion_tri_mask

    for nm, cfg in (
        ("athlete",      CharacterPresets.athlete()),
        ("casual",       CharacterPresets.casual()),
        ("businessman",  CharacterPresets.businessman()),
        ("woman_leader", CharacterPresets.woman_leader()),
        ("scientist",    CharacterPresets.scientist()),
        ("swe_hoodie",   CharacterPresets.software_engineer()),
        ("child",        CharacterPresets.child()),
    ):
        ch = Character3D(cfg, subdiv_levels=1, include_garment=True, include_hair=False)
        b, g = ch.body, ch.garment
        rp = ch.rest_pose
        occ = compute_body_occlusion_tri_mask(b, garment=g, has_legs=True)

        bt = b.mesh.render_tris
        r_sim = b.mesh.render_sim_idx
        rv = b.mesh.sim_verts[r_sim].astype(np.float64)
        rn = b.mesh.sim_normals[r_sim].astype(np.float64)
        r_reg = b.body_region_id[r_sim]
        base_mask = b.tri_mask_base | b.tri_mask_larm_low | b.tri_mask_rarm_low
        vis = base_mask & (~occ)

        tri_c = (rv[bt[:, 0]] + rv[bt[:, 1]] + rv[bt[:, 2]]) / 3.0
        tri_n = rn[bt[:, 0]] + rn[bt[:, 1]] + rn[bt[:, 2]]
        tri_n /= np.maximum(1e-8, np.linalg.norm(tri_n, axis=1, keepdims=True))

        # 1. Zero exposed-skin hollow holes: every occluded triangle above the trouser line
        #    (outside deep enclosed sleeved armpit creases) MUST intersect the outer garment shell along +n!
        gv = g.mesh.sim_verts.astype(np.float64)
        gt = g.mesh.sim_tris
        out_t = (~g.is_lining[gt[:, 0]]) & (~g.is_lining[gt[:, 1]]) & (~g.is_lining[gt[:, 2]])
        gt_out = gt[out_t]
        ta, tb, tc = gv[gt_out[:, 0]], gv[gt_out[:, 1]], gv[gt_out[:, 2]]
        e1, e2 = tb - ta, tc - ta
        sh_pos = rp.bone_heads[BONE_INDEX["upper_arm_R"]].astype(np.float64)
        ar_f = float(rp.arm_r)
        ax_y = float(sh_pos[1]) - ar_f * 0.90

        occ_up = np.nonzero(occ & (tri_c[:, 1] > -float(rp.torso_h) * 0.16))[0]
        false_holes = 0
        for ti_b in occ_up:
            o = tri_c[ti_b]
            d = tri_n[ti_b]
            if g.has_sleeves and abs(o[1] - ax_y) <= ar_f * 0.45 and abs(abs(o[0]) - float(sh_pos[0])) <= ar_f * 0.50:
                continue
            pvec = np.cross(d[None, :], e2)
            det = np.einsum("ij,ij->i", e1, pvec)
            ok = np.abs(det) > 1e-7
            inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
            tv = o[None, :] - ta
            u = np.einsum("ij,ij->i", tv, pvec) * inv
            ok &= (u >= -1e-4) & (u <= 1.0 + 1e-4)
            qv = np.cross(tv, e1)
            v = np.einsum("j,ij->i", d, qv) * inv
            ok &= (v >= -1e-4) & ((u + v) <= 1.0 + 1e-4)
            th_v = np.einsum("ij,ij->i", e2, qv) * inv
            ok &= (th_v >= -0.15) & (th_v <= max(10.0, ar_f * 1.65))
            if not np.any(ok):
                false_holes += 1
        assert false_holes == 0, f"{nm}: {false_holes} exposed skin triangles falsely occluded (hollow cutout!)"

        # 2. Tank top keeps bare deltoids & scoop-neck chest skin completely visible
        if not g.has_sleeves:
            scoop_vis = vis & (r_reg[bt[:, 0]] == 0) & (tri_c[:, 1] > float(rp.torso_h) * 0.40) & (np.abs(tri_c[:, 0]) < 10.0) & (tri_c[:, 2] > 0.0)
            assert int(scoop_vis.sum()) >= 12, f"{nm}: tank-top scoop-neck chest skin missing"
            shldr_vis = vis & (r_reg[bt[:, 0]] == 0) & (tri_c[:, 1] > float(rp.torso_h) * 0.36) & (np.abs(tri_c[:, 0]) > 24.0)
            assert int(shldr_vis.sum()) >= 8, f"{nm}: tank-top bare outer shoulder skin missing"

        # 3. Long-sleeve tailored garments mask 100% of covered shoulder/clavicle/armpit interiors
        if g.is_long_sleeve:
            m_sh_cov = vis & (tri_c[:, 1] > 12.0) & (tri_c[:, 1] < 36.5) & (np.abs(tri_c[:, 0]) > 11.0)
            assert int(m_sh_cov.sum()) == 0, f"{nm}: {int(m_sh_cov.sum())} covered shoulder tris unoccluded"


def test_phase84_seamless_axilla_and_solid_sleeveless_garment() -> None:
    """Locks Phase 84: zero boxy axilla w_other cliff, 100% solid upper torso inside tank top, & snug live armhole tracking."""
    from engine.characters.three_d.garment import compute_body_occlusion_tri_mask
    from engine.characters.three_d.viewer import JointInspectorState

    ch = Character3D(CharacterPresets.athlete(), subdiv_levels=1, include_garment=True, include_hair=False)
    rp = ch.rest_pose
    b, g = ch.body, ch.garment
    bt = b.mesh.render_tris
    r_sim = b.mesh.render_sim_idx
    rv = b.mesh.sim_verts[r_sim].astype(np.float64)
    tri_c = (rv[bt[:, 0]] + rv[bt[:, 1]] + rv[bt[:, 2]]) / 3.0

    # 1. Entire upper chest, ribcage, and axilla (`y > 14`) stays 100% solid & unoccluded inside sleeveless vest!
    occ = compute_body_occlusion_tri_mask(b, garment=g, has_legs=True)
    assert int(np.sum(occ & (tri_c[:, 1] > 14.0))) == 0, "Sleeveless vest erroneously occluded upper-torso/armhole skin"

    # 2. Extreme cross-chest raised arm pose: smooth axilla (no 9.8u binary cliff!) & snug armhole rim (< 2.5u gap!)
    ch.reset_pose()
    ch.pose_sit(progress=1.0)
    ji = JointInspectorState()
    ji.set_angle("upper_arm_R", 0, 75.0, apply_mirror=False)
    ji.set_angle("upper_arm_R", 1, 75.0, apply_mirror=False)
    ji.set_angle("lower_arm_R", 0, 95.0, apply_mirror=False)
    ji.apply_to_pose(ch.pose, rp)
    d = ch.deform(include_garment=True, include_hair=False, n_xpbd_iters=4)

    b0 = b.mesh.sim_verts.astype(np.float64)
    bv_s = np.empty_like(b0); bv_s[r_sim] = d.body_verts.astype(np.float64)
    gv0 = g.mesh.sim_verts.astype(np.float64)
    gv_s = np.empty_like(gv0); gv_s[g.mesh.render_sim_idx] = d.garment_verts.astype(np.float64)

    # Verify zero giant axilla edge tear (no ring snapping > 2.2x rest length across right axilla)
    bt_sim = b.mesh.sim_tris
    m_pit = (b0[:, 0] > 18.0) & (b0[:, 0] < 36.0) & (b0[:, 1] > 14.0) & (b0[:, 1] < 26.0)
    max_ax_stretch = 0.0
    for a_i, b_i, c_i in bt_sim:
        if not (m_pit[a_i] or m_pit[b_i] or m_pit[c_i]):
            continue
        for u, v in ((a_i, b_i), (b_i, c_i), (c_i, a_i)):
            l0 = float(np.linalg.norm(b0[u] - b0[v]))
            if l0 > 0.5:
                st = float(np.linalg.norm(bv_s[u] - bv_s[v])) / l0
                if st > max_ax_stretch:
                    max_ax_stretch = st
    assert max_ax_stretch < 2.20, f"Bare axilla shear/cliff stretch too high ({max_ax_stretch:.2f}x)"

    # Verify right armhole rim hugs live posed bare body (< 2.5u max gap, was 5.57u!)
    g_lin = g.is_lining
    adj_lin = np.zeros(len(gv0), dtype=bool)
    for qa, qb, qc, qd in g.mesh.sim_quads:
        for u, v in ((qa, qb), (qb, qc), (qc, qd), (qd, qa)):
            if g_lin[u] != g_lin[v]:
                adj_lin[u] = True; adj_lin[v] = True
    rim_r = adj_lin & (~g_lin) & (gv0[:, 0] > 14.0) & (gv0[:, 1] > 10.0)
    gaps = []
    for vi in np.nonzero(rim_r)[0]:
        ti = int(g.bind_body_tri[vi])
        va, vb, vc = bt_sim[ti]
        bp = g.bind_bary[vi, 0]*bv_s[va] + g.bind_bary[vi, 1]*bv_s[vb] + g.bind_bary[vi, 2]*bv_s[vc]
        gaps.append(float(np.linalg.norm(gv_s[vi] - bp)))
    assert max(gaps) < 2.50, f"Tank-top armhole rim floating too far off shoulder ({max(gaps):.2f}u)"


def test_phase85_pixar_cor_delta_mush_and_human_elbow() -> None:
    """Locks Phase 85: CoR Skinning, Tangent-Space Delta Mush, OpenSubdiv CSR Stencil, & human elbow anatomy (zero rubber hose)."""
    from collections import defaultdict
    from engine.characters.three_d.cor_skinning import apply_csr_stencil_numba, build_catmull_clark_stencil_csr
    from engine.characters.three_d.manifold import _QuadCageBuilder, _subdivide_catmull_clark
    from engine.characters.three_d.viewer import JointInspectorState

    # 1. OpenSubdiv-style Catmull-Clark linear CSR stencil exact parity against _subdivide_catmull_clark
    cube = _QuadCageBuilder()
    for x in (-1.0, 1.0):
        for y in (-1.0, 1.0):
            for z in (-1.0, 1.0):
                cube.add_vert((x, y, z), {0: 1.0}, 1.0)
    for q in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
        cube.add_quad(q[0], q[1], q[2], q[3], "test", [(0, 0), (1, 0), (1, 1), (0, 1)])
    sub_ref = _subdivide_catmull_clark(cube)
    indptr, indices, data, ref_q = build_catmull_clark_stencil_csr(len(cube.verts), cube.quads)
    v_csr = apply_csr_stencil_numba(indptr, indices, data, np.asarray(cube.verts, dtype=np.float32))
    v_ref = np.asarray(sub_ref.verts, dtype=np.float32)
    assert len(ref_q) == len(sub_ref.quads)
    assert float(np.min(np.linalg.norm(v_csr[:, None, :] - v_ref[None, :, :], axis=2), axis=1).max()) < 1e-4

    # 2. Rest-pose identity error & human elbow anatomy at 125 deg flexion (businessman + suit)
    ch = Character3D(CharacterPresets.businessman(), subdiv_levels=1, include_garment=True, include_hair=False)
    rp = ch.rest_pose
    b, g = ch.body, ch.garment
    assert b.cor_pivots is not None and b.has_cor is not None and b.delta_mush is not None
    assert g.cor_pivots is not None and g.has_cor is not None

    ch.reset_pose()
    d_rest = ch.deform(include_garment=True, include_hair=False, n_xpbd_iters=2)
    b_rest = b.mesh.sim_verts[b.mesh.render_sim_idx].astype(np.float64)
    b_reg = b.body_region_id[b.mesh.render_sim_idx]
    body_arm_err = float(np.linalg.norm(d_rest.body_verts.astype(np.float64)[b_reg <= 2] - b_rest[b_reg <= 2], axis=1).max())
    rest_err = float(np.linalg.norm(d_rest.body_verts.astype(np.float64) - b_rest, axis=1).max())
    assert body_arm_err < 1e-3, f"CoR + Delta Mush torso/arm rest identity error ({body_arm_err:.6f}u)"
    assert rest_err < 5e-3, f"Full rest-pose identity error too large ({rest_err:.5f}u)"

    # Deep 125-deg elbow flexion: bony olecranon protrudes cleanly outside joint E (NOT retracted rubber hose!),
    # straight mid-bicep centerline, smooth outer elbow silhouette (< 45 deg), zero self-penetration, & concentric suit sleeve!
    ji = JointInspectorState()
    ji.set_angle("lower_arm_R", 0, 125.0, apply_mirror=False)
    ji.apply_to_pose(ch.pose, rp)
    d125 = ch.deform(include_garment=True, include_hair=False, n_xpbd_iters=2)
    bv = d125.body_verts.astype(np.float64)
    gv = d125.garment_verts.astype(np.float64)
    ph = d125.posed_heads.astype(np.float64)
    S, E, W = ph[BONE_INDEX["upper_arm_R"]], ph[BONE_INDEX["lower_arm_R"]], ph[BONE_INDEX["hand_R"]]
    t1 = (E - S) / np.linalg.norm(E - S)
    t2 = (W - E) / np.linalg.norm(W - E)
    b_out = (t1 - t2) / np.linalg.norm(t1 - t2)
    n_bis = (t1 + t2) / np.linalg.norm(t1 + t2)

    g_reg = g.region_tag[g.mesh.render_sim_idx]
    g_lin = g.is_lining[g.mesh.render_sim_idx]
    sh0 = rp.bone_heads[BONE_INDEX["upper_arm_R"]].astype(np.float64)
    ax0 = rp.bone_dirs[BONE_INDEX["upper_arm_R"]].astype(np.float64)
    ul = float(rp.uarm_len)
    s_b = (b_rest - sh0) @ ax0

    b_tip = float(((bv[b_reg == 2] - E) @ b_out).max())
    g_tip = float(((gv[(~g_lin) & (g_reg == 2)] - E) @ b_out).max())
    assert b_tip > float(rp.arm_r) * 0.45, f"Bare elbow retracted like rubber hose (tip={b_tip:+.2f}u)"
    assert g_tip > b_tip + 0.35, f"Suit sleeve elbow not concentric outside bare olecranon (g={g_tip:+.2f} vs b={b_tip:+.2f})"

    m_bicep = (b_reg == 2) & (np.abs(s_b - ul * 0.62) < 1.5)
    ctr_b = bv[m_bicep].mean(axis=0)
    bow = float(np.linalg.norm((ctr_b - S) - ((ctr_b - S) @ t1) * t1))
    assert bow < 0.85, f"Mid-bicep centerline bowed excessively ({bow:.2f}u)"

    xp_u = (bv[(b_reg == 2) & (s_b < ul - 2.0)] - E) @ n_bis
    yp_u = (bv[(b_reg == 2) & (s_b < ul - 2.0)] - E) @ b_out
    xp_f = (bv[(b_reg == 2) & (s_b > ul + 2.0)] - E) @ n_bis
    yp_f = (bv[(b_reg == 2) & (s_b > ul + 2.0)] - E) @ b_out
    n_pen = int((xp_u[yp_u < 1.5] > 0.15).sum()) + int((xp_f[yp_f < 1.5] < -0.15).sum())
    assert n_pen == 0, f"Bare elbow bisector self-penetration ({n_pen} verts)"

    bt = b.mesh.render_tris
    keep_b = (b_reg[bt[:, 0]] == 2) & (b_reg[bt[:, 1]] == 2) & (b_reg[bt[:, 2]] == 2)
    ts_b = bt[keep_b]
    e2t = defaultdict(list)
    for ti, (a, c1, c2) in enumerate(ts_b):
        for u, v in ((a, c1), (c1, c2), (c2, a)):
            e2t[(min(u, v), max(u, v))].append(ti)
    fn_b = np.cross(bv[ts_b[:, 1]] - bv[ts_b[:, 0]], bv[ts_b[:, 2]] - bv[ts_b[:, 0]])
    fn_b /= np.maximum(1e-8, np.linalg.norm(fn_b, axis=1, keepdims=True))
    out_angs = []
    for (u, v), tl in e2t.items():
        if len(tl) == 2 and 16.0 <= float((0.5 * (b_rest[u] + b_rest[v]) - sh0) @ ax0) <= 46.0:
            if float((0.5 * (bv[u] + bv[v]) - E) @ b_out) > 0.0:
                out_angs.append(float(np.degrees(np.arccos(np.clip(np.dot(fn_b[tl[0]], fn_b[tl[1]]), -1.0, 1.0)))))
    assert out_angs and max(out_angs) < 45.0, f"Outer bare elbow faceted (max={max(out_angs):.1f} deg)"


def test_phase86_unified_lower_body_cor_delta_mush_and_substep_cloth() -> None:
    """Locks Phase 86: unified lower-body CoR + Compression-Aware Delta Mush + multi-substep XPBD cloth."""
    from engine.characters.three_d.garment import _closest_point_on_tri_vec
    from engine.characters.three_d.viewer import JointInspectorState

    ch = Character3D(CharacterPresets.businessman(), subdiv_levels=1, include_garment=True, include_hair=False)
    rp = ch.rest_pose
    lg, g, b = ch.legs, ch.garment, ch.body
    assert lg.cor_pivots is not None and lg.has_cor is not None and lg.delta_mush is not None

    # 1. Exact rest-pose identity (< 1e-3u) and zero Delta Mush weight on footwear & rigid shafts
    ch.reset_pose()
    d_rest = ch.deform(include_garment=True, include_hair=False, n_xpbd_iters=4)
    l_rest = lg.mesh.sim_verts[lg.mesh.render_sim_idx].astype(np.float64)
    assert float(np.max(np.linalg.norm(d_rest.legs_verts.astype(np.float64) - l_rest, axis=1))) < 1e-3
    ank_y = float(rp.bone_heads[BONE_INDEX["foot_L"], 1])
    shoe_m = lg.mesh.sim_verts[:, 1] < ank_y + float(rp.leg_r) * 0.50
    assert float(lg.delta_mush.weights[shoe_m].max()) == 0.0, "Shoe vertices must have 0.0 Delta Mush weight"

    # 2. Multi-substep XPBD cloth clearance on combined Sit + Cross-Chest Arm Raise (zero poke-through!)
    ch.reset_pose().pose_sit(progress=1.0)
    ji = JointInspectorState()
    ji.set_angle("upper_arm_R", 0, 55.0, apply_mirror=False)
    ji.set_angle("upper_arm_R", 1, 70.0, apply_mirror=False)
    ji.set_angle("lower_arm_R", 0, 105.0, apply_mirror=False)
    ji.apply_to_pose(ch.pose, rp)
    d_pose = ch.deform(include_garment=True, include_hair=False, n_xpbd_iters=6)
    assert np.all(np.isfinite(d_pose.legs_verts)) and np.all(np.isfinite(d_pose.garment_verts))

    bt_sim = b.mesh.sim_tris
    gv_s = np.empty((len(g.mesh.sim_verts), 3), dtype=np.float64)
    gv_s[g.mesh.render_sim_idx] = d_pose.garment_verts
    bv_s = np.empty((len(b.mesh.sim_verts), 3), dtype=np.float64)
    bv_s[b.mesh.render_sim_idx] = d_pose.body_verts
    bn_s = np.empty((len(b.mesh.sim_verts), 3), dtype=np.float64)
    bn_s[b.mesh.render_sim_idx] = d_pose.body_norms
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
    assert min_cl >= -0.02, f"Multi-substep XPBD cloth poke-through on Sit+Raise+Elbow ({min_cl:+.4f}u)"


def test_phase90_flush_zero_gap_elbow_sleeve_and_knee_contact() -> None:
    """Locks Phase 90: zero see-through air gap & zero self-penetration when elbows & knees flex tightly."""
    from engine.characters.three_d.viewer import JointInspectorState

    ch = Character3D(CharacterPresets.businessman(), subdiv_levels=1, include_garment=True, include_hair=False)
    rp = ch.rest_pose
    b, g, lg = ch.body, ch.garment, ch.legs

    # 1. Bent bare elbow & suit sleeve at 125 deg: opposing flesh & cloth press flush (`gap <= 0.35u`, `n_pen == 0`!)
    ch.reset_pose()
    ji = JointInspectorState()
    ji.set_angle("upper_arm_R", 0, 15.0, apply_mirror=False)
    ji.set_angle("lower_arm_R", 0, 125.0, apply_mirror=False)
    ji.apply_to_pose(ch.pose, rp)
    d = ch.deform(include_garment=True, include_hair=False, n_xpbd_iters=4)

    S = d.posed_heads[BONE_INDEX["upper_arm_R"]].astype(np.float64)
    E = d.posed_heads[BONE_INDEX["lower_arm_R"]].astype(np.float64)
    W = d.posed_heads[BONE_INDEX["hand_R"]].astype(np.float64)
    t1 = (E - S) / np.linalg.norm(E - S)
    t2 = (W - E) / np.linalg.norm(W - E)
    b_out = (t1 - t2) / np.linalg.norm(t1 - t2)
    n_bis = (t1 + t2) / np.linalg.norm(t1 + t2)

    S0 = rp.bone_heads[BONE_INDEX["upper_arm_R"]].astype(np.float64)
    E0 = rp.bone_heads[BONE_INDEX["lower_arm_R"]].astype(np.float64)
    ax0 = E0 - S0
    L1 = float(np.linalg.norm(ax0))
    ax0 /= L1

    b_r0 = b.mesh.sim_verts[b.mesh.render_sim_idx].astype(np.float64)
    b_reg = b.body_region_id[b.mesh.render_sim_idx]
    m_br = b_reg == 2
    dz_b = ((b_r0[m_br] - S0) @ ax0) - L1
    rel_b = d.body_verts.astype(np.float64)[m_br] - E
    pb_b, po_b = rel_b @ n_bis, rel_b @ b_out
    mu_b = (dz_b < -1.5) & (po_b >= -10.0) & (po_b < -2.0)
    ml_b = (dz_b > +1.5) & (po_b >= -10.0) & (po_b < -2.0)
    bare_gap = float(pb_b[ml_b].min() - pb_b[mu_b].max())
    bare_pen = int((pb_b[(dz_b < -2.0) & (po_b < 1.5)] > 0.15).sum()) + int((pb_b[(dz_b > 2.0) & (po_b < 1.5)] < -0.15).sum())
    assert bare_gap <= 0.25, f"Bare elbow 125 deg still has visible air gap ({bare_gap:+.2f}u)"
    assert bare_pen == 0, f"Bare elbow 125 deg self-penetrated ({bare_pen} verts)"

    g_r0 = g.mesh.sim_verts[g.mesh.render_sim_idx].astype(np.float64)
    m_gr = (g.region_tag[g.mesh.render_sim_idx] == 2) & (~g.is_lining[g.mesh.render_sim_idx])
    dz_g = ((g_r0[m_gr] - S0) @ ax0) - L1
    rel_g = d.garment_verts.astype(np.float64)[m_gr] - E
    pb_g, po_g = rel_g @ n_bis, rel_g @ b_out
    mu_g = (dz_g < -1.5) & (po_g >= -10.0) & (po_g < -2.0)
    ml_g = (dz_g > +1.5) & (po_g >= -10.0) & (po_g < -2.0)
    slv_gap = float(pb_g[ml_g].min() - pb_g[mu_g].max())
    slv_pen = int((pb_g[(dz_g < -2.0) & (po_g < 1.5)] > 0.25).sum()) + int((pb_g[(dz_g > 2.0) & (po_g < 1.5)] < -0.25).sum())
    assert slv_gap <= 0.55, f"Suit sleeve 125 deg still has visible air gap ({slv_gap:+.2f}u)"
    assert slv_pen == 0, f"Suit sleeve 125 deg self-penetrated ({slv_pen} verts)"

    # 2. Bent knee at 135 deg: flush hamstring-to-calf press (`gap <= 0.55u`, no +2.0u air gap!)
    ch.reset_pose()
    ch.set_bone_euler("thigh_L", rx_deg=-105.0)
    ch.set_bone_euler("shin_L", rx_deg=135.0)
    dk = ch.deform(include_garment=False, include_hair=False)
    H = dk.posed_heads[BONE_INDEX["thigh_L"]].astype(np.float64)
    K = dk.posed_heads[BONE_INDEX["shin_L"]].astype(np.float64)
    A = dk.posed_heads[BONE_INDEX["foot_L"]].astype(np.float64)
    tk1 = (K - H) / np.linalg.norm(K - H)
    tk2 = (A - K) / np.linalg.norm(A - K)
    bk_out = (tk1 - tk2) / np.linalg.norm(tk1 - tk2)
    nk_bis = (tk1 + tk2) / np.linalg.norm(tk1 + tk2)
    H0 = rp.bone_heads[BONE_INDEX["thigh_L"]].astype(np.float64)
    K0 = rp.bone_heads[BONE_INDEX["shin_L"]].astype(np.float64)
    ax_k = K0 - H0
    L1_k = float(np.linalg.norm(ax_k))
    ax_k /= L1_k
    l_r0 = lg.mesh.sim_verts[lg.mesh.render_sim_idx].astype(np.float64)
    m_ll = l_r0[:, 0] < -1.0
    dz_l = ((l_r0[m_ll] - H0) @ ax_k) - L1_k
    rel_l = dk.legs_verts.astype(np.float64)[m_ll] - K
    pb_l, po_l = rel_l @ nk_bis, rel_l @ bk_out
    mu_l = (dz_l < -1.5) & (po_l >= -14.0) & (po_l < -4.0)
    ml_l = (dz_l > +1.5) & (po_l >= -14.0) & (po_l < -4.0)
    knee_gap = float(pb_l[ml_l].min() - pb_l[mu_l].max())
    assert knee_gap <= 0.55, f"Knee 135 deg still has visible air gap ({knee_gap:+.2f}u)"


def test_phase91_pixar_smooth_joint_compression_and_monotonic_creases() -> None:
    """Locks Phase 91: C-inf smooth bare elbow pillows (<75 deg inner crease) & strictly monotonic 5-ring knee (zero slot)."""
    from collections import defaultdict
    from engine.characters.three_d.viewer import JointInspectorState

    ch = Character3D(CharacterPresets.athlete(), subdiv_levels=1, include_garment=False, include_hair=False)
    rp = ch.rest_pose
    b, lg = ch.body, ch.legs
    m, lm = b.mesh, lg.mesh

    # 1. Exact rest-pose identity (< 1e-3u)
    ch.reset_pose()
    d_rest = ch.deform(include_garment=False, include_hair=False)
    b_r0 = m.sim_verts[m.render_sim_idx].astype(np.float64)
    l_r0 = lm.sim_verts[lm.render_sim_idx].astype(np.float64)
    b_reg = b.body_region_id[m.render_sim_idx]
    assert float(np.linalg.norm(d_rest.body_verts.astype(np.float64)[b_reg <= 2] - b_r0[b_reg <= 2], axis=1).max()) < 1e-3
    assert float(np.linalg.norm(d_rest.legs_verts.astype(np.float64) - l_r0, axis=1).max()) < 1e-3

    # 2. Athlete bare elbow at 120 deg: smooth inner crease (<75 deg, down from 156 deg!), smooth outer (<45 deg)
    ji = JointInspectorState()
    ji.set_angle("upper_arm_R", 0, 5.0, apply_mirror=False)
    ji.set_angle("lower_arm_R", 0, 120.0, apply_mirror=False)
    ji.apply_to_pose(ch.pose, rp)
    d120 = ch.deform(include_garment=False, include_hair=False)
    bv = d120.body_verts.astype(np.float64)
    S = d120.posed_heads[BONE_INDEX["upper_arm_R"]].astype(np.float64)
    E = d120.posed_heads[BONE_INDEX["lower_arm_R"]].astype(np.float64)
    W = d120.posed_heads[BONE_INDEX["hand_R"]].astype(np.float64)
    t1 = (E - S) / np.linalg.norm(E - S)
    t2 = (W - E) / np.linalg.norm(W - E)
    b_out = (t1 - t2) / np.linalg.norm(t1 - t2)

    bt = m.render_tris
    ts = bt[(b_reg[bt[:, 0]] == 2) & (b_reg[bt[:, 1]] == 2) & (b_reg[bt[:, 2]] == 2)]
    fn = np.cross(bv[ts[:, 1]] - bv[ts[:, 0]], bv[ts[:, 2]] - bv[ts[:, 0]])
    fn /= np.maximum(1e-8, np.linalg.norm(fn, axis=1, keepdims=True))
    e2t = defaultdict(list)
    for ti, (a, c1, c2) in enumerate(ts):
        for u, v in ((a, c1), (c1, c2), (c2, a)):
            e2t[(min(u, v), max(u, v))].append(ti)
    flank_max, out_max = 0.0, 0.0
    n_bis_e = (t1 + t2) / max(1e-8, float(np.linalg.norm(t1 + t2)))
    h_ax_e = np.cross(t1, t2)
    h_ax_e /= max(1e-8, float(np.linalg.norm(h_ax_e)))
    for (u, v), tl in e2t.items():
        if len(tl) == 2:
            pm = 0.5 * (bv[u] + bv[v]) - E
            if np.linalg.norm(pm) < 20.0:
                ang = float(np.degrees(np.arccos(np.clip(np.dot(fn[tl[0]], fn[tl[1]]), -1.0, 1.0))))
                po_m = float(pm @ b_out)
                pb_m = abs(float(pm @ n_bis_e))
                pl_m = abs(float(pm @ h_ax_e))
                if po_m >= 0.0:
                    out_max = max(out_max, ang)
                elif pl_m > 0.52 * float(rp.arm_r) and (pb_m > 0.15 or po_m > -0.20 * float(rp.arm_r)):
                    flank_max = max(flank_max, ang)
    assert flank_max < 75.0, f"Bare elbow 120 deg lateral dimple flank pinched ({flank_max:.1f} deg >= 75.0)"
    assert out_max < 45.0, f"Bare elbow 120 deg outer olecranon faceted ({out_max:.1f} deg >= 45.0)"

    # 3. Bent knee at 115 deg: strictly monotonic centerline contact (ZERO horizontal trouser slot!)
    ch.reset_pose()
    ch.set_bone_euler("thigh_L", rx_deg=-90.0)
    ch.set_bone_euler("shin_L", rx_deg=115.0)
    dk = ch.deform(include_garment=False, include_hair=False)
    lv = dk.legs_verts.astype(np.float64)
    H = dk.posed_heads[BONE_INDEX["thigh_L"]].astype(np.float64)
    K = dk.posed_heads[BONE_INDEX["shin_L"]].astype(np.float64)
    A = dk.posed_heads[BONE_INDEX["foot_L"]].astype(np.float64)
    tk1 = (K - H) / np.linalg.norm(K - H)
    tk2 = (A - K) / np.linalg.norm(A - K)
    bk_out = (tk1 - tk2) / np.linalg.norm(tk1 - tk2)
    nk_bis = (tk1 + tk2) / np.linalg.norm(tk1 + tk2)
    hk_ax = np.cross(tk1, tk2)
    hk_ax /= np.linalg.norm(hk_ax)
    H0 = rp.bone_heads[BONE_INDEX["thigh_L"]].astype(np.float64)
    K0 = rp.bone_heads[BONE_INDEX["shin_L"]].astype(np.float64)
    ax_k = K0 - H0
    L1_k = float(np.linalg.norm(ax_k))
    ax_k /= L1_k
    m_ll = l_r0[:, 0] < -1.0
    dz_l = ((l_r0[m_ll] - H0) @ ax_k) - L1_k
    rel_l = lv[m_ll] - K
    pb_l, po_l, pl_l = rel_l @ nk_bis, rel_l @ bk_out, rel_l @ hk_ax
    m_ctr = (np.abs(pl_l) < 1.8) & (po_l < -4.0) & (np.abs(dz_l) < 11.5)
    dz_c = dz_l[m_ctr]
    pb_c = pb_l[m_ctr]
    ring_bins = np.round(dz_c / 1.5) * 1.5
    ring_pbs = [float(pb_c[np.abs(dz_c - rb) < 0.75].mean()) for rb in sorted(np.unique(ring_bins))]
    for a_p, b_p in zip(ring_pbs[:-1], ring_pbs[1:]):
        assert b_p >= a_p - 0.04, f"Non-monotonic knee pocket detected in centerline profile: {ring_pbs}"


def test_phase92_asymmetric_weights_and_implicit_cylinder_joint_pillows() -> None:
    """Locks Phase 92: asymmetric inner/outer joint weights + implicit rest-radius cylinder pillows (zero calf kink/scoop)."""
    from engine.characters.three_d.viewer import JointInspectorState

    ch = Character3D(CharacterPresets.athlete(), subdiv_levels=1, include_garment=False, include_hair=False)
    rp = ch.rest_pose
    b, lg = ch.body, ch.legs
    m, lm = b.mesh, lg.mesh

    # 1. Verify asymmetric knee weights: posterior inner crease is strictly tighter than anterior patella!
    l_r0 = lm.sim_verts[lm.render_sim_idx].astype(np.float64)
    K0 = rp.bone_heads[BONE_INDEX["shin_L"]].astype(np.float64)
    b_t, b_s = BONE_INDEX["thigh_L"], BONE_INDEX["shin_L"]
    w_s_all = np.sum(np.where(lm.bone_ids[lm.render_sim_idx] == b_s, lm.bone_weights[lm.render_sim_idx], 0.0), axis=1)
    m_ring = (l_r0[:, 0] < -1.0) & (np.abs(l_r0[:, 1] - (K0[1] + float(rp.uleg_len) * 0.062)) < 1.2)
    w_ant = float(w_s_all[m_ring & (l_r0[:, 2] > 3.0)].mean())
    w_post = float(w_s_all[m_ring & (l_r0[:, 2] < -3.0)].mean())
    assert w_post < w_ant - 0.04, f"Knee weights not asymmetric (ant={w_ant:.3f}, post={w_post:.3f})"

    # 2. Bent knee at 115 deg: smooth rounded calf silhouette (max polyline turn < 40 deg, zero corner kink!) & flush contact
    ch.reset_pose()
    ch.set_bone_euler("shin_L", rx_deg=115.0)
    dk = ch.deform(include_garment=False, include_hair=False)
    lv = dk.legs_verts.astype(np.float64)
    m_calf_sag = (
        (l_r0[:, 0] < -1.0)
        & (np.abs(l_r0[:, 0] - K0[0]) < 1.4)
        & (l_r0[:, 2] < -2.0)
        & (l_r0[:, 1] < K0[1] - 3.5)
        & (l_r0[:, 1] > K0[1] - 26.0)
    )
    ci = np.nonzero(m_calf_sag)[0]
    pts_c = np.asarray([
        lv[ci[np.abs(l_r0[ci, 1] - yb) < 0.75]].mean(axis=0)
        for yb in sorted(np.unique(np.round(l_r0[ci, 1] / 1.5) * 1.5), reverse=True)
        if np.any(np.abs(l_r0[ci, 1] - yb) < 0.75)
    ])
    d1 = pts_c[1:-1] - pts_c[:-2]
    d1 /= np.maximum(1e-6, np.linalg.norm(d1, axis=1, keepdims=True))
    d2 = pts_c[2:] - pts_c[1:-1]
    d2 /= np.maximum(1e-6, np.linalg.norm(d2, axis=1, keepdims=True))
    max_turn = float(np.degrees(np.arccos(np.clip(np.sum(d1 * d2, axis=1), -1.0, 1.0))).max())
    assert max_turn < 40.0, f"Posterior calf silhouette has sharp kink ({max_turn:.1f} deg >= 40.0)"

    # 3. Athlete bare elbow at 120 deg: restored full biceps volume (`r_bicep > 5.0u`) & zero self-penetration!
    ch.reset_pose()
    ji = JointInspectorState()
    ji.set_angle("upper_arm_R", 0, 5.0, apply_mirror=False)
    ji.set_angle("lower_arm_R", 0, 120.0, apply_mirror=False)
    ji.apply_to_pose(ch.pose, rp)
    d120 = ch.deform(include_garment=False, include_hair=False)
    bv = d120.body_verts.astype(np.float64)
    S = d120.posed_heads[BONE_INDEX["upper_arm_R"]].astype(np.float64)
    E = d120.posed_heads[BONE_INDEX["lower_arm_R"]].astype(np.float64)
    t1 = (E - S) / np.linalg.norm(E - S)
    S0 = rp.bone_heads[BONE_INDEX["upper_arm_R"]].astype(np.float64)
    E0 = rp.bone_heads[BONE_INDEX["lower_arm_R"]].astype(np.float64)
    ax0 = E0 - S0
    L1 = float(np.linalg.norm(ax0))
    ax0 /= L1
    b_r0 = m.sim_verts[m.render_sim_idx].astype(np.float64)
    b_reg = b.body_region_id[m.render_sim_idx]
    m_bic = (b_reg == 2) & (b_r0[:, 2] > 5.0) & (np.abs(((b_r0 - S0) @ ax0) - (L1 - 5.5)) < 1.5)
    r_bic = float(np.mean(np.linalg.norm((bv[m_bic] - E) - ((bv[m_bic] - E) @ t1)[:, None] * t1[None, :], axis=1)))
    assert r_bic > 5.0, f"Inner biceps volume collapsed at 120 deg elbow bend ({r_bic:.2f}u <= 5.0u)"


def test_phase93_pixar_zero_gap_yfold_contact_and_crease_ao() -> None:
    """Locks Phase 93: true zero-gap Pixar Y-fold knee/elbow curl, inward crease tuck, full thigh & warm crease AO."""
    from engine.characters.three_d.cor_skinning import compute_joint_crease_contact_ao_numba
    from engine.characters.three_d.studio_renderer import _build_joint_crease_ao_frames
    from engine.characters.three_d.viewer import JointInspectorState

    ch = Character3D(CharacterPresets.athlete(), subdiv_levels=1, include_garment=False, include_hair=False)
    rp = ch.rest_pose
    b, lg = ch.body, ch.legs
    m, lm = b.mesh, lg.mesh
    l_r0 = lm.sim_verts[lm.render_sim_idx].astype(np.float64)
    b_r0 = m.sim_verts[m.render_sim_idx].astype(np.float64)
    b_reg = b.body_region_id[m.render_sim_idx]

    # 1. Neutral rest pose: zero joint AO darkening & bit-exact rest geometry
    ch.reset_pose()
    d_rest = ch.deform(include_garment=False, include_hair=False)
    ao_f0 = _build_joint_crease_ao_frames(rp, d_rest.posed_heads, is_legs=True)
    assert ao_f0[0, 6, 2] == 0.0 and ao_f0[1, 6, 2] == 0.0

    # 2. Flexed knee (105 deg & 115 deg): TRUE ZERO-GAP flush contact (`gap <= 0.08u`), inward Y-fold crease tuck,
    #    preserved posterior thigh fullness (`thigh_z < -8.8u` at 105 deg), and live knee crease contact AO!
    H0 = rp.bone_heads[BONE_INDEX["thigh_L"]].astype(np.float64)
    K0 = rp.bone_heads[BONE_INDEX["shin_L"]].astype(np.float64)
    ax_k = K0 - H0
    L1_k = float(np.linalg.norm(ax_k))
    ax_k /= L1_k

    for kb in (105.0, 115.0):
        ch.reset_pose()
        ch.set_bone_euler("shin_L", rx_deg=kb)
        dk = ch.deform(include_garment=False, include_hair=False)
        lv = dk.legs_verts.astype(np.float64)
        Hp = dk.posed_heads[BONE_INDEX["thigh_L"]].astype(np.float64)
        Kp = dk.posed_heads[BONE_INDEX["shin_L"]].astype(np.float64)
        Ap = dk.posed_heads[BONE_INDEX["foot_L"]].astype(np.float64)
        t1 = (Kp - Hp) / np.linalg.norm(Kp - Hp)
        t2 = (Ap - Kp) / np.linalg.norm(Ap - Kp)
        bo = (t1 - t2) / np.linalg.norm(t1 - t2)
        nb = (t1 + t2) / np.linalg.norm(t1 + t2)
        m_ll = l_r0[:, 0] < -1.0
        dz = ((l_r0[m_ll] - H0) @ ax_k) - L1_k
        rel = lv[m_ll] - Kp
        pb, po = rel @ nb, rel @ bo
        mu = (dz < -1.5) & (po >= -16.0) & (po < -4.0)
        ml = (dz > +1.5) & (po >= -16.0) & (po < -4.0)
        gap = float(pb[ml].min() - pb[mu].max())
        assert gap <= 0.08, f"Knee {kb:.0f} deg has visible air gap ({gap:+.2f}u > 0.08u)"
        # Inward Y-fold tuck: central crease ring `dz ~ 0` sits strictly closer to K (`po_0 > po_4 + 0.5u`)!
        po_0 = float(po[np.abs(dz) < 1.2].min())
        po_4 = float(po[(np.abs(dz) > 3.0) & (np.abs(dz) < 5.0)].min())
        assert po_0 > po_4 + 0.5, f"Knee {kb:.0f} deg crease not tucked inward (po_0={po_0:+.2f}, po_4={po_4:+.2f})"
        if kb == 105.0:
            ms_th = m_ll & (np.abs(l_r0[:, 0] - K0[0]) < 1.5) & (l_r0[:, 2] < -2.0) & (((l_r0 - H0) @ ax_k - L1_k) > -14) & (((l_r0 - H0) @ ax_k - L1_k) < -8)
            assert float(lv[ms_th, 2].mean()) < -8.8, "Posterior thigh deflated at 105 deg bend"
            ao_fk = _build_joint_crease_ao_frames(rp, dk.posed_heads, is_legs=True)
            ao_ck = compute_joint_crease_contact_ao_numba(
                dk.legs_verts, lm.sim_verts[lm.render_sim_idx], lm.render_colors,
                ao_fk, float(rp.leg_r), np.zeros(len(dk.legs_verts), dtype=np.int32), 0,
                0.76, 0.76, 0.79,
            )
            ratio_k = ao_ck[:, 0] / np.maximum(1e-4, lm.render_colors[:, 0])
            assert float(ratio_k.min()) < 0.88, "Flexed knee missing crease contact AO darkening"

    # 3. Flexed bare elbow (120 deg): true zero-gap contact (`gap <= 0.08u`, `n_pen == 0`) & warm skin contact AO!
    ch.reset_pose()
    ji = JointInspectorState()
    ji.set_angle("upper_arm_R", 0, 5.0, apply_mirror=False)
    ji.set_angle("lower_arm_R", 0, 120.0, apply_mirror=False)
    ji.apply_to_pose(ch.pose, rp)
    d120 = ch.deform(include_garment=False, include_hair=False)
    bv = d120.body_verts.astype(np.float64)
    S = d120.posed_heads[BONE_INDEX["upper_arm_R"]].astype(np.float64)
    E = d120.posed_heads[BONE_INDEX["lower_arm_R"]].astype(np.float64)
    W = d120.posed_heads[BONE_INDEX["hand_R"]].astype(np.float64)
    t1e = (E - S) / np.linalg.norm(E - S)
    t2e = (W - E) / np.linalg.norm(W - E)
    boe = (t1e - t2e) / np.linalg.norm(t1e - t2e)
    nbe = (t1e + t2e) / np.linalg.norm(t1e + t2e)
    S0 = rp.bone_heads[BONE_INDEX["upper_arm_R"]].astype(np.float64)
    E0 = rp.bone_heads[BONE_INDEX["lower_arm_R"]].astype(np.float64)
    ax0 = E0 - S0
    L1e = float(np.linalg.norm(ax0))
    ax0 /= L1e
    m_r = b_reg == 2
    dze = ((b_r0[m_r] - S0) @ ax0) - L1e
    rele = bv[m_r] - E
    pbe, poe = rele @ nbe, rele @ boe
    mue = (dze < -1.5) & (poe >= -12.0) & (poe < -3.0)
    mle = (dze > +1.5) & (poe >= -12.0) & (poe < -3.0)
    egap = float(pbe[mle].min() - pbe[mue].max())
    epen = int((pbe[(dze < -2.0) & (poe < 1.5)] > 0.15).sum()) + int((pbe[(dze > 2.0) & (poe < 1.5)] < -0.15).sum())
    assert egap <= 0.08, f"Bare elbow 120 deg still has visible air gap ({egap:+.2f}u)"
    assert epen == 0, f"Bare elbow 120 deg self-penetrated ({epen} verts)"
    ao_fe = _build_joint_crease_ao_frames(rp, d120.posed_heads, is_legs=False)
    ao_ce = compute_joint_crease_contact_ao_numba(
        d120.body_verts, m.sim_verts[m.render_sim_idx], m.render_colors,
        ao_fe, float(rp.arm_r), b_reg, 1, 0.84, 0.75, 0.70,
    )
    # Warm skin contact shadow: red stays warmer than blue inside elbow crease!
    r_rat = float((ao_ce[m_r, 0] / np.maximum(1e-4, m.render_colors[m_r, 0])).min())
    b_rat = float((ao_ce[m_r, 2] / np.maximum(1e-4, m.render_colors[m_r, 2])).min())
    assert b_rat < 0.85 and r_rat > b_rat + 0.04, f"Elbow skin crease AO not warm ({r_rat:.3f} vs {b_rat:.3f})"


def test_phase94_studio_ball_joints_shoulder_twist_and_hip() -> None:
    """Locks Phase 94: bone-anchored CoR ball sockets, active upper_arm/thigh twist bones, smooth raised deltoid & hip."""
    import math
    from engine.characters.three_d.cor_skinning import compute_joint_crease_contact_ao_numba
    from engine.characters.three_d.garment import _closest_point_on_tri_vec
    from engine.characters.three_d.studio_renderer import _build_ball_socket_crease_ao_frames
    from engine.characters.three_d.viewer import JointInspectorState

    ch = Character3D(CharacterPresets.athlete(), subdiv_levels=1, include_garment=True, include_hair=False)
    rp = ch.rest_pose
    b, lg, g = ch.body, ch.legs, ch.garment
    m, lm = b.mesh, lg.mesh
    b_r0 = m.sim_verts[m.render_sim_idx].astype(np.float64)
    b_reg = b.body_region_id[m.render_sim_idx]
    l_r0 = lm.sim_verts[lm.render_sim_idx].astype(np.float64)

    # 1. Active proximal twist bones (`upper_arm_twist_L/R` & expanded `thigh_twist_L/R`)
    w_utw = np.sum(np.where(m.bone_ids == BONE_INDEX["upper_arm_twist_R"], m.bone_weights, 0.0), axis=1)
    w_ttw = np.sum(np.where(lm.bone_ids == BONE_INDEX["thigh_twist_L"], lm.bone_weights, 0.0), axis=1)
    assert int(np.sum(w_utw > 0.05)) >= 40 and float(w_utw.max()) >= 0.50, "upper_arm_twist_R missing active weights"
    assert int(np.sum(w_ttw > 0.05)) >= 120 and float(w_ttw.max()) >= 0.36, "thigh_twist_L missing expanded weights"

    # 2. Bone-anchored CoR shoulder pivots sit near the true humeral head (`avg dist < 2.2u`, down from ~6.8u!)
    S0 = rp.bone_heads[BONE_INDEX["upper_arm_R"]].astype(np.float64)
    E0 = rp.bone_heads[BONE_INDEX["lower_arm_R"]].astype(np.float64)
    ax0 = E0 - S0
    L1 = float(np.linalg.norm(ax0))
    ax0 /= L1
    s_all = (b_r0 - S0) @ ax0
    m_sock = (b_reg == 2) & (s_all > -1.0) & (s_all < 7.0) & (b.has_cor[m.render_sim_idx] == 1)
    piv_dist = float(np.linalg.norm(b.cor_pivots[m.render_sim_idx][m_sock] - S0[None, :], axis=1).mean())
    assert piv_dist < 2.2, f"Shoulder CoR pivots drifted too far from humeral head ({piv_dist:.2f}u)"

    # 3. Exact Rest Identity (< 1e-3u on torso/arms & legs)
    ch.reset_pose()
    d0 = ch.deform(include_garment=False, include_hair=False)
    assert float(np.linalg.norm(d0.body_verts.astype(np.float64)[b_reg <= 2] - b_r0[b_reg <= 2], axis=1).max()) < 1e-3
    assert float(np.linalg.norm(d0.legs_verts.astype(np.float64) - l_r0, axis=1).max()) < 1e-3

    # 4. Raised Shoulder 125 deg: restored superior deltoid fullness (no 0.54x notch!), progressive clavicle (>28 deg),
    #    warm shoulder crease AO, and ZERO sleeveless tank-top poke-through!
    ji = JointInspectorState()
    ji.set_angle("upper_arm_R", 0, 125.0, apply_mirror=False)
    ji.apply_to_pose(ch.pose, rp)
    d125 = ch.deform(include_garment=True, include_hair=False, n_xpbd_iters=4)
    bv = d125.body_verts.astype(np.float64)
    S = d125.posed_heads[BONE_INDEX["upper_arm_R"]].astype(np.float64)
    E = d125.posed_heads[BONE_INDEX["lower_arm_R"]].astype(np.float64)
    t1 = (E - S) / np.linalg.norm(E - S)

    for s_bin, min_ratio in ((3.0, 0.66), (6.0, 0.78), (9.0, 0.82)):
        sel = (b_reg == 2) & (np.abs(b_r0[:, 2]) < 2.5) & (np.abs(s_all - s_bin) < 2.0) & (b_r0[:, 1] > (S0[1] + s_all * ax0[1] + 4.0))
        assert np.any(sel), f"Missing superior deltoid vertices at s={s_bin}u"
        rel = bv[sel] - S
        r_p = float(np.linalg.norm(rel - np.outer(rel @ t1, t1), axis=1).mean())
        rel0 = b_r0[sel] - S0
        r_0 = float(np.linalg.norm(rel0 - np.outer(rel0 @ ax0, ax0), axis=1).mean())
        assert (r_p / r_0) >= min_ratio, f"Superior deltoid crushed at s={s_bin}u ({r_p/r_0:.2f}x < {min_ratio:.2f}x)"

    ch.reset_pose()
    ji2 = JointInspectorState()
    ji2.set_angle("upper_arm_R", 0, 145.0, apply_mirror=False)
    ji2.apply_to_pose(ch.pose, rp)
    d145 = ch.deform(include_garment=False, include_hair=False)
    cl_deg = 2.0 * math.degrees(math.acos(min(1.0, abs(float(np.dot(
        d145.posed_quats[BONE_INDEX["spine_chest"]],
        d145.posed_quats[BONE_INDEX["clavicle_R"]],
    ))))))
    assert cl_deg > 28.0, f"Progressive clavicle elevation did not engage ({cl_deg:.1f} deg <= 28.0)"

    bt_sim = b.mesh.sim_tris
    gv_s = np.empty((len(g.mesh.sim_verts), 3), dtype=np.float64)
    gv_s[g.mesh.render_sim_idx] = d125.garment_verts
    bv_s = np.empty((len(b.mesh.sim_verts), 3), dtype=np.float64)
    bv_s[b.mesh.render_sim_idx] = d125.body_verts
    bn_s = np.empty((len(b.mesh.sim_verts), 3), dtype=np.float64)
    bn_s[b.mesh.render_sim_idx] = d125.body_norms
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
    assert min_cl >= -0.02, f"Sleeveless tank-top poke-through on 125 deg raise ({min_cl:+.4f}u)"

    # 5. Ball-socket shoulder & hip crease contact AO activates cleanly on overhead raise & high kick
    sh_ao = _build_ball_socket_crease_ao_frames(rp, d125.posed_heads, d125.posed_quats, is_hip=False)
    assert sh_ao[1, 6, 2] > 0.5
    sh_col = compute_joint_crease_contact_ao_numba(
        d125.body_verts, m.sim_verts[m.render_sim_idx], m.render_colors,
        sh_ao, float(rp.arm_r), b_reg, 1, 0.89, 0.82, 0.78,
    )
    assert float((sh_col[b_reg == 2, 2] / np.maximum(1e-4, m.render_colors[b_reg == 2, 2])).min()) < 0.94

    # 6. Hip High Kick 115 deg & Side Split 60 deg remain finite & well-conditioned with hip AO
    ch.reset_pose().set_bone_euler("thigh_L", rx_deg=-115.0)
    dk = ch.deform(include_garment=False, include_hair=False)
    assert np.all(np.isfinite(dk.legs_verts))
    hip_ao = _build_ball_socket_crease_ao_frames(rp, dk.posed_heads, dk.posed_quats, is_hip=True)
    assert hip_ao[0, 6, 2] > 0.5
    ch.reset_pose().set_bone_euler("thigh_L", rz_deg=-60.0)
    ds = ch.deform(include_garment=False, include_hair=False)
    assert np.all(np.isfinite(ds.legs_verts))


def test_phase95_pixar_overhead_shoulder_axillary_web_and_strap() -> None:
    """Locks Phase 95: Pixar overhead shoulder (no lateral overhang bulge, no medial knob, sloped strap & medial shrug)."""
    from engine.characters.three_d.garment import _closest_point_on_tri_vec
    from engine.characters.three_d.viewer import JointInspectorState

    ch = Character3D(CharacterPresets.athlete(), subdiv_levels=1, include_garment=True, include_hair=False)
    rp = ch.rest_pose
    b, g = ch.body, ch.garment
    m = b.mesh
    b_r0 = m.sim_verts[m.render_sim_idx].astype(np.float64)
    b_reg = b.body_region_id[m.render_sim_idx]
    g_r0 = g.mesh.sim_verts[g.mesh.render_sim_idx].astype(np.float64)

    # 1. Exact Rest Identity (< 1e-3u)
    ch.reset_pose()
    d0 = ch.deform(include_garment=False, include_hair=False)
    assert float(np.linalg.norm(d0.body_verts.astype(np.float64)[b_reg <= 2] - b_r0[b_reg <= 2], axis=1).max()) < 1e-3

    # 2. Full vertical overhead raise (146 deg):
    #    - Medial shoulder shrug pulls S inward (`S.x < S0.x - 2.0u`)
    #    - Lateral armpit overhang eliminated (`body_lateral_x` at `y in [32..44]` <= `tricep_x + 1.0u`, down from 35.4u!)
    #    - Tank-top shoulder strap lifts organically (`lift >= 3.8u` vs idle side) with ZERO poke-through!
    ji = JointInspectorState()
    ji.set_angle("upper_arm_R", 0, 146.0, apply_mirror=False)
    ji.apply_to_pose(ch.pose, rp)
    d146 = ch.deform(include_garment=True, include_hair=False, n_xpbd_iters=4)
    bv = d146.body_verts.astype(np.float64)
    gv = d146.garment_verts.astype(np.float64)

    S0 = rp.bone_heads[BONE_INDEX["upper_arm_R"]].astype(np.float64)
    S = d146.posed_heads[BONE_INDEX["upper_arm_R"]].astype(np.float64)
    assert S[0] < S0[0] - 2.0, f"Overhead medial shoulder shrug did not engage (S.x={S[0]:.2f} vs S0.x={S0[0]:.2f})"

    lat_ax = float(bv[(bv[:, 0] > 14.0) & (bv[:, 1] > 32.0) & (bv[:, 1] < 44.0), 0].max())
    lat_tri = float(bv[(bv[:, 0] > 14.0) & (bv[:, 1] > 50.0) & (bv[:, 1] < 58.0), 0].max())
    assert lat_ax <= lat_tri + 1.2, f"Lateral armpit overhang bulge returned ({lat_ax:.2f}u vs tricep {lat_tri:.2f}u)"

    # Tank-top strap tilts naturally upward on raised side
    m_sl = (g_r0[:, 0] < -14.0) & (g_r0[:, 1] > 32.0)
    m_sr = (g_r0[:, 0] > +14.0) & (g_r0[:, 1] > 32.0)
    strap_lift = float(gv[m_sr, 1].max() - gv[m_sl, 1].max())
    assert strap_lift >= 3.8, f"Tank-top shoulder strap remained flat on overhead raise ({strap_lift:+.2f}u < 3.8u)"

    # Zero tank-top poke-through at full 146 deg overhead raise
    bt_sim = b.mesh.sim_tris
    gv_s = np.empty((len(g.mesh.sim_verts), 3), dtype=np.float64)
    gv_s[g.mesh.render_sim_idx] = d146.garment_verts
    bv_s = np.empty((len(b.mesh.sim_verts), 3), dtype=np.float64)
    bv_s[b.mesh.render_sim_idx] = d146.body_verts
    bn_s = np.empty((len(b.mesh.sim_verts), 3), dtype=np.float64)
    bn_s[b.mesh.render_sim_idx] = d146.body_norms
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
    assert min_cl >= -0.02, f"Tank-top poke-through on 146 deg overhead raise ({min_cl:+.4f}u)"


def test_phase96_broad_muscle_harmonic_shoulder_spread_and_monotonic_weights() -> None:
    """Locks Phase 96: broad-muscle shoulder weight spread (>=2.6*arm_r), strictly monotonic armhole transition & zero twist freeze."""
    from engine.characters.three_d.viewer import JointInspectorState

    ch = Character3D(CharacterPresets.athlete(), subdiv_levels=1, include_garment=True, include_hair=False)
    rp = ch.rest_pose
    b, g = ch.body, ch.garment
    m = b.mesh
    sv0 = m.sim_verts.astype(np.float64)

    b_sc = BONE_INDEX["spine_chest"]
    b_ua = BONE_INDEX["upper_arm_R"]
    b_ut = BONE_INDEX["upper_arm_twist_R"]
    b_utp = BONE_INDEX["upper_arm_twist_prox_R"]
    b_utd = BONE_INDEX["upper_arm_twist_dist_R"]
    S0 = rp.bone_heads[b_ua].astype(np.float64)
    E0 = rp.bone_heads[BONE_INDEX["lower_arm_R"]].astype(np.float64)
    ax0 = E0 - S0
    L1 = float(np.linalg.norm(ax0))
    ax0 /= L1
    s_all = (sv0 - S0) @ ax0

    w_arm = np.sum(
        np.where(
            (m.bone_ids == b_ua) | (m.bone_ids == b_ut) | (m.bone_ids == b_utp) | (m.bone_ids == b_utd),
            m.bone_weights, 0.0,
        ),
        axis=1,
    )
    w_sc = np.sum(np.where(m.bone_ids == b_sc, m.bone_weights, 0.0), axis=1)

    # 1. Broad muscular harmonic blend span (`>= 2.6 * arm_r`, up from frozen 1.71 * arm_r!)
    m_bl = (sv0[:, 0] > 10.0) & (w_arm > 0.05) & (w_arm < 0.95) & (s_all < L1 * 0.72)
    span_sr = float(s_all[m_bl].max() - s_all[m_bl].min())
    assert span_sr >= float(rp.arm_r) * 2.6, f"Shoulder blend span too narrow ({span_sr/float(rp.arm_r):.2f}*arm_r < 2.6)"

    # 2. Strictly monotonic superior shoulder weights (ZERO 0.17 -> 0.71 spine_chest spike at armhole seam!)
    m_top = (
        ((b.body_region_id == 0) | (b.body_region_id == 2))
        & (sv0[:, 0] > 22.0)
        & (sv0[:, 0] < 48.0)
        & (np.abs(sv0[:, 2]) < 2.2)
        & (sv0[:, 1] > (S0[1] + s_all * ax0[1] + 4.0))
    )
    idx_t = np.nonzero(m_top)[0]
    bins_x = np.round(sv0[idx_t, 0] / 3.0) * 3.0
    sc_prof = [float(w_sc[idx_t[np.abs(sv0[idx_t, 0] - xb) < 1.5]].mean()) for xb in sorted(np.unique(bins_x))]
    arm_prof = [float(w_arm[idx_t[np.abs(sv0[idx_t, 0] - xb) < 1.5]].mean()) for xb in sorted(np.unique(bins_x))]
    for a_sc, b_sc_v in zip(sc_prof[:-1], sc_prof[1:]):
        assert b_sc_v <= a_sc + 0.05, f"Non-monotonic spine_chest spike across shoulder seam: {sc_prof}"
    for a_ar, b_ar in zip(arm_prof[:-1], arm_prof[1:]):
        assert b_ar >= a_ar - 0.05, f"Non-monotonic arm weight across shoulder seam: {arm_prof}"

    # 3. Diagonal 82 deg raise stays smooth & finite with broad tank-top armhole blend
    ch.reset_pose()
    ji = JointInspectorState()
    ji.set_angle("upper_arm_R", 0, 82.0, apply_mirror=False)
    ji.apply_to_pose(ch.pose, rp)
    d82 = ch.deform(include_garment=True, include_hair=False, n_xpbd_iters=4)
    assert np.all(np.isfinite(d82.body_verts)) and np.all(np.isfinite(d82.garment_verts))


def test_phase98_pixar_anatomical_hip_inguinal_and_rounded_glute() -> None:
    """Locks Phase 98: flush diagonal inguinal fold (no groin crater), rounded seated glute, zero under-thigh step, & >=0.30 hip tri ratio."""
    from collections import defaultdict
    from types import SimpleNamespace
    from engine.characters.three_d.legs import build_connected_legs, deform_connected_legs
    from engine.characters.three_d.locomotion import evaluate_crouch_pose, evaluate_sit_pose
    from engine.characters.three_d.pose import SkeletonPose3D

    cfg = CharacterPresets.businessman()
    for is_bare in (True, False):
        legs = build_connected_legs(cfg, subdiv_levels=1, bare_mode=is_bare)
        rp = legs.mesh.rest_pose
        lr_v = legs.mesh.sim_verts[legs.mesh.render_sim_idx].astype(np.float64)
        lt = legs.mesh.render_tris
        l_ctr_r = (lr_v[lt[:, 0]] + lr_v[lt[:, 1]] + lr_v[lt[:, 2]]) / 3.0
        l_hip_t = (l_ctr_r[:, 1] > -65.0) & (l_ctr_r[:, 1] < -25.0)
        a_rest = 0.5 * np.linalg.norm(np.cross(lr_v[lt[:, 1]] - lr_v[lt[:, 0]], lr_v[lt[:, 2]] - lr_v[lt[:, 0]]), axis=1)

        # 1. Exact Rest identity (0.000u drift)
        lv_rest, _ = deform_connected_legs(legs, SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg, _is_character_3d=True))
        assert float(np.max(np.linalg.norm(lv_rest.astype(np.float64) - lr_v, axis=1))) < 1e-3

        # 2. Seated 90-deg hip flexion: no collapsed groin canyon, smooth under-thigh curve, and healthy triangle areas
        p_sit = evaluate_sit_pose(rp, progress=1.0, is_dress=(not is_bare))
        lv_sit, _ = deform_connected_legs(legs, SimpleNamespace(pose=p_sit, config=cfg, _is_character_3d=True))
        lv = lv_sit.astype(np.float64)

        a_cur = 0.5 * np.linalg.norm(np.cross(lv[lt[:, 1]] - lv[lt[:, 0]], lv[lt[:, 2]] - lv[lt[:, 0]]), axis=1)
        min_r = float((a_cur[l_hip_t] / np.maximum(1e-6, a_rest[l_hip_t])).min())
        assert min_r >= 0.30, f"bare={is_bare}: collapsed seated hip triangle (min_area_ratio={min_r:.3f} < 0.30)"

        hip_x = float(rp.bone_heads[BONE_INDEX["thigh_R"], 0])
        H0 = rp.bone_heads[BONE_INDEX["thigh_R"]]
        m_gr = (np.abs(lr_v[:, 0] - hip_x) < 2.2) & (lr_v[:, 2] > 4.0) & (lr_v[:, 1] > H0[1] - 12.0) & (lr_v[:, 1] < H0[1] + 2.0)
        m_qt = (np.abs(lr_v[:, 0] - hip_x) < 2.2) & (lr_v[:, 2] > 4.0) & (lr_v[:, 1] > H0[1] - 26.0) & (lr_v[:, 1] < H0[1] - 16.0)
        canyon_depth = float(lv[m_qt, 1].max() - lv[m_gr, 1].min())
        assert canyon_depth <= 4.0, f"bare={is_bare}: seated anterior groin canyon too deep ({canyon_depth:.2f}u > 4.0u)"

        # Smooth rear glute -> under-thigh continuity (flat chair on clothed, rounded free-space cheek on bare)
        m_l = lr_v[:, 0] < -0.5
        y_rear = float(lv[m_l & (lv[:, 2] >= -48.0) & (lv[:, 2] < -40.0), 1].min())
        y_mid = float(lv[m_l & (lv[:, 2] >= -40.0) & (lv[:, 2] < -30.0), 1].min())
        y_thigh = float(lv[m_l & (lv[:, 2] >= -28.0) & (lv[:, 2] < -20.0), 1].min())
        tol_gl = 2.4 if is_bare else 0.85
        assert abs(y_rear - y_thigh) <= tol_gl and abs(y_mid - y_thigh) <= tol_gl

        # Outer glute shading smoothness (p95 dihedral < 25 deg)
        e2t = defaultdict(list)
        for ti, (a, b, c) in enumerate(lt):
            for u, v in ((a, b), (b, c), (c, a)):
                e2t[(min(u, v), max(u, v))].append(ti)
        fn = np.cross(lv[lt[:, 1]] - lv[lt[:, 0]], lv[lt[:, 2]] - lv[lt[:, 0]])
        fn /= np.maximum(1e-8, np.linalg.norm(fn, axis=1, keepdims=True))
        outer_dih = [
            float(np.degrees(np.arccos(np.clip(np.dot(fn[ts[0]], fn[ts[1]]), -1.0, 1.0))))
            for ts in e2t.values()
            if len(ts) == 2 and l_ctr_r[ts[0], 0] < -4.0 and -56.0 < l_ctr_r[ts[0], 1] < -22.0 and l_ctr_r[ts[0], 2] < 2.0
        ]
        assert float(np.percentile(outer_dih, 95)) < 25.0

        # 3. Deep Crouch stays finite & non-collapsed
        p_cr = evaluate_crouch_pose(rp, depth=0.78, is_dress=(not is_bare))
        lv_cr, _ = deform_connected_legs(legs, SimpleNamespace(pose=p_cr, config=cfg, _is_character_3d=True))
        assert np.all(np.isfinite(lv_cr))


def test_phase99_unified_welded_bare_full_body_manifold() -> None:
    """Locks Phase 99: single watertight welded bare body (head->torso->pelvis->legs->feet), rounded free-space glutes & seamless waist."""
    from collections import defaultdict

    # 1. Watertightness, positive signed volume, & full semantic regions across archetypes (subdiv=0)
    for pname in ("businessman", "woman_leader", "athlete", "child"):
        ch0 = Character3D.from_preset(pname, subdiv_levels=0, bare_body=True, include_hair=False)
        ch0.build_assets()
        b0 = ch0.body
        assert b0.has_welded_legs is True
        assert b0.mesh.boundary_edges == 0 and b0.mesh.non_manifold_edges == 0
        v0 = b0.mesh.sim_verts.astype(np.float64)
        t0_m = b0.mesh.sim_tris
        vol = float(np.sum(np.einsum("ij,ij->i", v0[t0_m[:, 0]], np.cross(v0[t0_m[:, 1]], v0[t0_m[:, 2]]))) / 6.0)
        assert vol > 0.0, f"{pname}: non-positive welded full-body volume ({vol})"
        assert {0, 1, 2, 6, 7}.issubset(set(int(r) for r in np.unique(b0.body_region_id)))
        d0 = ch0.deform(include_garment=False, include_hair=False)
        assert len(d0.legs_verts) == 0 and np.all(np.isfinite(d0.body_verts))

    # 2. Subdiv=1 deformation quality on seated businessman: exact rest identity, rounded free-space glute, smooth groin & shading
    ch = Character3D.from_preset("businessman", subdiv_levels=1, bare_body=True, include_hair=False)
    ch.build_assets()
    b = ch.body
    rp = b.mesh.rest_pose
    rv = b.mesh.sim_verts[b.mesh.render_sim_idx].astype(np.float64)
    reg_r = b.body_region_id[b.mesh.render_sim_idx]
    rt = b.mesh.render_tris
    assert b.mesh.boundary_edges == 0 and b.mesh.non_manifold_edges == 0

    ch.reset_pose()
    d_rest = ch.deform(include_garment=False, include_hair=False)
    assert float(np.max(np.linalg.norm(d_rest.body_verts.astype(np.float64) - rv, axis=1))) < 5e-3

    ch.reset_pose().pose_sit(progress=1.0)
    d_sit = ch.deform(include_garment=False, include_hair=False)
    sv = d_sit.body_verts.astype(np.float64)
    hip_x = float(rp.bone_heads[BONE_INDEX["thigh_R"], 0])
    H0 = rp.bone_heads[BONE_INDEX["thigh_R"]]

    # Continuous rounded rear buttock -> hamstring curve (peaks ~1.0..2.2u below hamstring, never flat box & never 6u sag!)
    m_r_side = (rv[:, 0] > 0.0) & (np.abs(rv[:, 0] - hip_x) < 2.8) & (rv[:, 2] < -2.5) & (reg_r != 5)
    y_glute_peak = float(sv[m_r_side & (rv[:, 1] > -46.0) & (rv[:, 1] < -39.0), 1].min())
    y_ham_mid = float(sv[m_r_side & (rv[:, 1] > -58.0) & (rv[:, 1] < -52.0), 1].min())
    glute_roundness = y_ham_mid - y_glute_peak
    assert 0.5 <= glute_roundness <= 2.6, f"Bare seated glute roundness out of anatomical bounds ({glute_roundness:.2f}u)"

    # Smooth anterior inguinal fold (no 7u groin canyon!)
    m_ant = (rv[:, 0] > 0.0) & (np.abs(rv[:, 0] - hip_x) < 2.8) & (rv[:, 2] > 2.5) & (reg_r != 5)
    y_ing_min = float(sv[m_ant & (rv[:, 1] > H0[1] - 12.0) & (rv[:, 1] < H0[1] + 2.0), 1].min())
    y_quad_top = float(sv[m_ant & (rv[:, 1] > H0[1] - 26.0) & (rv[:, 1] < H0[1] - 16.0), 1].max())
    assert (y_quad_top - y_ing_min) <= 4.2, f"Bare seated inguinal crease dipped too deep ({y_quad_top - y_ing_min:.2f}u)"

    # Smooth outer glute shading (p95 dihedral < 25 deg)
    ctr_r = (rv[rt[:, 0]] + rv[rt[:, 1]] + rv[rt[:, 2]]) / 3.0
    hip_t = ((reg_r[rt[:, 0]] == 0) | (reg_r[rt[:, 0]] == 6) | (reg_r[rt[:, 0]] == 7)) & (ctr_r[:, 1] > -65.0) & (ctr_r[:, 1] < -18.0)
    e2t = defaultdict(list)
    for ti, (a, b_v, c_v) in enumerate(rt):
        if hip_t[ti]:
            for u, v in ((a, b_v), (b_v, c_v), (c_v, a)):
                e2t[(min(u, v), max(u, v))].append(ti)
    fn = np.cross(sv[rt[:, 1]] - sv[rt[:, 0]], sv[rt[:, 2]] - sv[rt[:, 0]])
    fn /= np.maximum(1e-8, np.linalg.norm(fn, axis=1, keepdims=True))
    outer_dih = [
        float(np.degrees(np.arccos(np.clip(np.dot(fn[ts[0]], fn[ts[1]]), -1.0, 1.0))))
        for ts in e2t.values()
        if len(ts) == 2 and ctr_r[ts[0], 0] < -4.0 and -56.0 < ctr_r[ts[0], 1] < -22.0 and ctr_r[ts[0], 2] < 2.0
    ]
    assert float(np.percentile(outer_dih, 95)) < 25.0


def test_phase100_pixar_cage_deform_and_opensubdiv_limit_surface() -> None:
    """Locks Phase 100: OpenSubdiv CSR refinement & C2 limit stencils, L1 cage-deform -> L2 limit evaluation, exact rest identity, & L2 facial morph preservation."""
    from dataclasses import replace
    from types import SimpleNamespace
    from engine.characters.three_d.body import build_bare_anatomical_body, deform_bare_body_3d
    from engine.characters.three_d.cor_skinning import (
        apply_csr_stencil_numba,
        build_catmull_clark_limit_stencil_csr,
        build_manifold_cc_stencil_csr,
        compose_csr_stencils,
    )
    from engine.characters.three_d.legs import build_connected_legs, deform_connected_legs
    from engine.characters.three_d.locomotion import evaluate_sit_pose
    from engine.characters.three_d.manifold import _QuadCageBuilder, _subdivide_catmull_clark
    from engine.characters.three_d.pose import SkeletonPose3D

    # 1. Mathematical exactness of `build_manifold_cc_stencil_csr` & `build_catmull_clark_limit_stencil_csr`
    cube = _QuadCageBuilder()
    for x in (-1.0, 1.0):
        for y in (-1.0, 1.0):
            for z in (-1.0, 1.0):
                cube.add_vert((x, y, z), {0: 1.0})
    for q in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
        cube.add_quad(*q, zone="t", uvs=[(0.0, 0.0)] * 4)
    sub1 = _subdivide_catmull_clark(cube)
    ip1, ix1, dt1 = build_manifold_cc_stencil_csr(len(cube.verts), cube.quads)
    v_csr1 = apply_csr_stencil_numba(ip1, ix1, dt1, np.asarray(cube.verts, dtype=np.float32))
    v_ref1 = np.asarray(sub1.verts, dtype=np.float32)
    assert float(np.max(np.abs(v_csr1 - v_ref1))) < 1e-6

    ip_lim, ix_lim, dt_lim = build_catmull_clark_limit_stencil_csr(len(sub1.verts), sub1.quads)
    ip_comp, ix_comp, dt_comp = compose_csr_stencils(ip_lim, ix_lim, dt_lim, ip1, ix1, dt1)
    v_lim_a = apply_csr_stencil_numba(ip_lim, ix_lim, dt_lim, v_csr1)
    v_lim_b = apply_csr_stencil_numba(ip_comp, ix_comp, dt_comp, np.asarray(cube.verts, dtype=np.float32))
    assert float(np.max(np.abs(v_lim_a - v_lim_b))) < 1e-5

    # 2. L2 welded bare body: L1 osd_cage -> single CSR limit evaluation, exact rest identity, & L2 FACS preservation
    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b2 = build_bare_anatomical_body(cfg, subdiv_levels=2, include_legs=True)
    assert b2.osd_cage is not None and b2.osd_indptr is not None
    assert len(b2.mesh.sim_verts) > len(b2.osd_cage.mesh.sim_verts) * 3
    assert b2.mesh.boundary_edges == 0 and b2.mesh.non_manifold_edges == 0

    rig_rest = SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg, _is_character_3d=True)
    v_rest, *_ = deform_bare_body_3d(b2, rig_rest)
    assert float(np.max(np.linalg.norm(v_rest.astype(np.float64) - b2.mesh.sim_verts.astype(np.float64), axis=1))) < 5e-3

    p_sit = evaluate_sit_pose(b2.mesh.rest_pose, progress=1.0, is_dress=False)
    p_sit.set_bone_euler("upper_arm_R", rz_deg=110.0, rx_deg=-15.0)
    p_sit.set_bone_euler("lower_arm_R", rx_deg=-95.0)
    v_sit, *_ = deform_bare_body_3d(b2, SimpleNamespace(pose=p_sit, config=cfg, _is_character_3d=True))
    assert np.all(np.isfinite(v_sit))

    # Live L2 facial blendshapes deform welded head (`reg == 5`) with 0.000u body leak
    p_fac = p_sit.copy()
    p_fac.blendshapes["blink_L"] = 1.0
    p_fac.blendshapes["blink_R"] = 1.0
    p_fac.blendshapes["mouth_smile_L"] = 0.85
    p_fac.blendshapes["mouth_smile_R"] = 0.85
    v_fac, *_ = deform_bare_body_3d(b2, SimpleNamespace(pose=p_fac, config=cfg, _is_character_3d=True))
    hd_m = b2.body_region_id == 5
    assert float(np.max(np.linalg.norm(v_fac[hd_m] - v_sit[hd_m], axis=1))) > 0.35
    assert float(np.max(np.linalg.norm(v_fac[~hd_m] - v_sit[~hd_m], axis=1))) < 1e-4

    # 3. L2 clothed connected legs: L1 osd_cage -> single CSR limit evaluation & exact rest identity
    lg2 = build_connected_legs(cfg, subdiv_levels=2, bare_mode=False)
    assert lg2.osd_cage is not None and lg2.osd_indptr is not None
    lv_r, _ = deform_connected_legs(lg2, rig_rest)
    rest_lv = lg2.mesh.sim_verts[lg2.mesh.render_sim_idx]
    assert float(np.max(np.linalg.norm(lv_r.astype(np.float64) - rest_lv.astype(np.float64), axis=1))) < 1e-3
    p_sit_c = evaluate_sit_pose(lg2.mesh.rest_pose, progress=1.0, is_dress=True)
    lv_s, _ = deform_connected_legs(lg2, SimpleNamespace(pose=p_sit_c, config=cfg, _is_character_3d=True))
    assert np.all(np.isfinite(lv_s))


def test_phase101_spline_spine_neck_3seg_twists_and_helper_joints() -> None:
    """Locks Phase 101: 88-bone studio rig with spline spine/neck, 3-segment limb twist ramps, and half-angle volume helper joints."""
    from dataclasses import replace
    from types import SimpleNamespace
    from engine.characters.three_d.body import build_bare_anatomical_body, deform_bare_body_3d
    from engine.characters.three_d.legs import build_connected_legs, deform_connected_legs
    from engine.characters.three_d.manifold import BONE_INDEX, NUM_BONES
    from engine.characters.three_d.pose import SkeletonPose3D, evaluate_skeleton_pose_3d_world

    assert NUM_BONES == 88
    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    lg = build_connected_legs(cfg, subdiv_levels=1, bare_mode=False)
    rp = b.mesh.rest_pose

    # 1. All 3 new bone families carry active skinning weights on the welded bare manifold
    for bname in (
        "spine_lumbar_low", "spine_thoracic_mid", "neck_lower", "neck_upper",
        "upper_arm_twist_prox_R", "upper_arm_twist_R", "upper_arm_twist_dist_R",
        "forearm_twist_prox_R", "forearm_twist_R", "forearm_twist_dist_R",
        "thigh_twist_prox_L", "thigh_twist_L", "thigh_twist_dist_L",
        "deltoid_helper_R", "pec_helper_R", "elbow_helper_R",
        "glute_helper_L", "hip_flesh_helper_L", "knee_helper_L",
    ):
        bi = BONE_INDEX[bname]
        w_b = np.sum(np.where(b.mesh.bone_ids == bi, b.mesh.bone_weights, 0.0), axis=1)
        assert int(np.sum(w_b > 0.05)) >= 10 and float(w_b.max()) >= 0.12, f"Missing active weights for {bname}"

    # 2. Exact Rest pose identity (`< 5e-3u` bare, `< 1e-3u` clothed legs)
    rig_r = SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg, _is_character_3d=True)
    vb_r, *_ = deform_bare_body_3d(b, rig_r)
    vl_r, _ = deform_connected_legs(lg, rig_r)
    assert float(np.max(np.linalg.norm(vb_r.astype(np.float64) - b.mesh.sim_verts.astype(np.float64), axis=1))) < 5e-3
    assert float(np.max(np.linalg.norm(vl_r.astype(np.float64) - lg.mesh.sim_verts[lg.mesh.render_sim_idx].astype(np.float64), axis=1))) < 1e-3

    # 3. Monotonic 3-segment twist ramps, cubic-Hermite spline spine/neck, and exact half-angle helpers
    p = SkeletonPose3D.identity()
    p.set_bone_euler("spine_lower", ry_deg=25.0, rx_deg=15.0)
    p.set_bone_euler("spine_chest", ry_deg=25.0, rx_deg=15.0)
    p.set_bone_euler("neck", ry_deg=24.0)
    p.set_bone_euler("head", ry_deg=32.0)
    p.set_bone_euler("hand_R", rx_deg=140.0)
    p.set_bone_euler("upper_arm_R", rx_deg=80.0, rz_deg=95.0)
    p.set_bone_euler("lower_arm_R", ry_deg=110.0)
    p.set_bone_euler("thigh_L", rx_deg=-90.0, ry_deg=60.0)
    p.set_bone_euler("shin_L", rx_deg=105.0)

    ph, pq, dqr, dqd = evaluate_skeleton_pose_3d_world(p, rp, auto_twist=True)
    assert np.all(np.isfinite(ph)) and np.all(np.isfinite(pq)) and np.all(np.isfinite(dqr)) and np.all(np.isfinite(dqd))

    def _ang(qa: np.ndarray, qb: np.ndarray) -> float:
        d = float(np.clip(abs(np.dot(qa.astype(np.float64), qb.astype(np.float64))), 0.0, 1.0))
        return float(np.degrees(2.0 * np.arccos(d)))

    # Forearm 20%/50%/80% ramp
    q_la = pq[BONE_INDEX["lower_arm_R"]]
    assert 0.5 < _ang(q_la, pq[BONE_INDEX["forearm_twist_prox_R"]]) < _ang(q_la, pq[BONE_INDEX["forearm_twist_R"]]) < _ang(q_la, pq[BONE_INDEX["forearm_twist_dist_R"]])
    # Thigh 80%/50%/20% unwind ramp
    q_th = pq[BONE_INDEX["thigh_L"]]
    assert 0.5 < _ang(q_th, pq[BONE_INDEX["thigh_twist_dist_L"]]) < _ang(q_th, pq[BONE_INDEX["thigh_twist_L"]]) < _ang(q_th, pq[BONE_INDEX["thigh_twist_prox_L"]])
    # Spline spine & neck midpoint orientation
    a_sp1, a_sp2 = _ang(pq[BONE_INDEX["pelvis"]], pq[BONE_INDEX["spine_lumbar_low"]]), _ang(pq[BONE_INDEX["pelvis"]], pq[BONE_INDEX["spine_lower"]])
    a_nk1, a_nk2 = _ang(pq[BONE_INDEX["neck"]], pq[BONE_INDEX["neck_upper"]]), _ang(pq[BONE_INDEX["neck"]], pq[BONE_INDEX["head"]])
    assert 0.35 * a_sp2 < a_sp1 < 0.65 * a_sp2 and 0.35 * a_nk2 < a_nk1 < 0.65 * a_nk2
    # Exact 50% half-angle elbow & knee helpers
    assert abs(_ang(pq[BONE_INDEX["upper_arm_R"]], pq[BONE_INDEX["elbow_helper_R"]]) - 0.5 * _ang(pq[BONE_INDEX["upper_arm_R"]], pq[BONE_INDEX["lower_arm_R"]])) < 1.5
    assert abs(_ang(pq[BONE_INDEX["thigh_L"]], pq[BONE_INDEX["knee_helper_L"]]) - 0.5 * _ang(pq[BONE_INDEX["thigh_L"]], pq[BONE_INDEX["shin_L"]])) < 1.5

    # Combined extreme pose deforms cleanly on both bare and clothed meshes
    vb_p, *_ = deform_bare_body_3d(b, SimpleNamespace(pose=p, config=cfg, _is_character_3d=True))
    vl_p, _ = deform_connected_legs(lg, SimpleNamespace(pose=p, config=cfg, _is_character_3d=True))
    assert np.all(np.isfinite(vb_p)) and np.all(np.isfinite(vl_p))


def test_phase102_unified_quaternion_rbf_psd() -> None:
    """Locks Phase 102: Unified SO(3) Quaternion RBF-PSD exact key interpolation, C-infinity diagonal sweep, head/hand/sole isolation, & rest identity."""
    from dataclasses import replace
    from types import SimpleNamespace
    from engine.characters.three_d.body import build_bare_anatomical_body, deform_bare_body_3d
    from engine.characters.three_d.legs import build_connected_legs, deform_connected_legs
    from engine.characters.three_d.manifold import BONE_INDEX, NUM_BONES
    from engine.characters.three_d.pose import SkeletonPose3D, evaluate_skeleton_pose_3d_world
    from engine.characters.three_d.rbf_psd import apply_rbf_psd_rest_numba, evaluate_rbf_driver_weights_numba

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    lg = build_connected_legs(cfg, subdiv_levels=1, bare_mode=False)
    rp = b.mesh.rest_pose

    rbf_b = b.rbf_psd
    rbf_l = lg.rbf_psd
    assert rbf_b is not None and rbf_l is not None
    assert len(rbf_b.drivers) == 10 and len(rbf_b.delta_vidx) > 2000
    assert len(rbf_l.drivers) == 4 and len(rbf_l.delta_vidx) > 1000

    # 1. Strict isolation: zero RBF deltas on welded head/face (`reg == 5`), hands (`3, 4`), or bare plantar soles
    touched_regs = b.body_region_id[rbf_b.delta_vidx]
    assert not np.any((touched_regs == 5) | (touched_regs == 3) | (touched_regs == 4))
    sole_y = float(rp.bone_heads[BONE_INDEX["root"], 1])
    assert float(b.mesh.sim_verts[rbf_b.delta_vidx, 1].min()) > sole_y + 0.5

    # 2. Exact Rest zero weights & exact 1.0 canonical key interpolation across all 10 SO(3) drivers
    ident_q = np.zeros((NUM_BONES, 4), dtype=np.float32)
    ident_q[:, 0] = 1.0
    w_rest = evaluate_rbf_driver_weights_numba(
        ident_q, rbf_b.drv_parent, rbf_b.drv_child, rbf_b.drv_key_off,
        rbf_b.drv_gram_off, rbf_b.all_key_quats, rbf_b.all_sigmas, rbf_b.all_inv_gram,
    )
    assert float(np.max(np.abs(w_rest))) == 0.0

    max_key_err = 0.0
    for drv in rbf_b.drivers:
        for ki in range(1, drv.n_keys):
            q_t = ident_q.copy()
            q_t[drv.child_bone] = drv.key_quats[ki]
            w_k = evaluate_rbf_driver_weights_numba(
                q_t, rbf_b.drv_parent, rbf_b.drv_child, rbf_b.drv_key_off,
                rbf_b.drv_gram_off, rbf_b.all_key_quats, rbf_b.all_sigmas, rbf_b.all_inv_gram,
            )
            err_s = abs(float(w_k[drv.key_start + ki]) - 1.0)
            others = [abs(float(w_k[drv.key_start + kj])) for kj in range(1, drv.n_keys) if kj != ki]
            max_key_err = max(max_key_err, err_s, max(others) if others else 0.0)
    assert max_key_err < 0.002, f"SO(3) RBF key interpolation error too large ({max_key_err:.5f})"

    # 3. C-infinity continuous 0->120 deg diagonal multi-axis sweep (zero threshold popping!)
    base_v = b.osd_cage_rest if b.osd_cage_rest is not None else b.mesh.sim_verts
    prev_v = None
    max_step = 0.0
    max_disp = 0.0
    for deg in range(0, 122, 4):
        p_sw = SkeletonPose3D.identity()
        p_sw.set_bone_euler("upper_arm_R", rz_deg=float(deg), ry_deg=-0.45 * float(deg), rx_deg=0.30 * float(deg))
        p_sw.set_bone_euler("thigh_L", rx_deg=-0.85 * float(deg), rz_deg=-0.30 * float(deg))
        _, pq_sw, _, _ = evaluate_skeleton_pose_3d_world(p_sw, rp, auto_twist=True)
        v_sw = apply_rbf_psd_rest_numba(
            base_v, pq_sw, rbf_b.drv_parent, rbf_b.drv_child, rbf_b.drv_key_off,
            rbf_b.drv_gram_off, rbf_b.all_key_quats, rbf_b.all_sigmas, rbf_b.all_inv_gram,
            rbf_b.delta_offsets, rbf_b.delta_vidx, rbf_b.delta_vecs,
        )
        max_disp = max(max_disp, float(np.max(np.linalg.norm(v_sw - base_v, axis=1))))
        if prev_v is not None:
            max_step = max(max_step, float(np.max(np.linalg.norm(v_sw - prev_v, axis=1))))
        prev_v = v_sw
    assert max_disp > 0.35 and max_step < 0.20, f"Sweep continuity failed: disp={max_disp:.3f}, step={max_step:.4f}"

    # 4. Exact Rest identity and finite multi-axis deformation on both welded bare body & clothed legs
    rig_r = SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg, _is_character_3d=True)
    vb_r, *_ = deform_bare_body_3d(b, rig_r)
    vl_r, _ = deform_connected_legs(lg, rig_r)
    assert float(np.max(np.linalg.norm(vb_r.astype(np.float64) - b.mesh.sim_verts.astype(np.float64), axis=1))) < 5e-3
    assert float(np.max(np.linalg.norm(vl_r.astype(np.float64) - lg.mesh.sim_verts[lg.mesh.render_sim_idx].astype(np.float64), axis=1))) < 1e-3

    p_diag = SkeletonPose3D.identity()
    p_diag.set_bone_euler("spine_lower", ry_deg=22.0, rx_deg=14.0)
    p_diag.set_bone_euler("upper_arm_R", rz_deg=78.0, ry_deg=-42.0, rx_deg=28.0)
    p_diag.set_bone_euler("lower_arm_R", ry_deg=-105.0)
    p_diag.set_bone_euler("thigh_L", rx_deg=-82.0, rz_deg=-32.0)
    p_diag.set_bone_euler("shin_L", rx_deg=96.0)
    vb_d, *_ = deform_bare_body_3d(b, SimpleNamespace(pose=p_diag, config=cfg, _is_character_3d=True))
    vl_d, _ = deform_connected_legs(lg, SimpleNamespace(pose=p_diag, config=cfg, _is_character_3d=True))
    assert np.all(np.isfinite(vb_d)) and np.all(np.isfinite(vl_d))


def test_phase103a_bone_collider_sliding_and_xpbd_skin_shell() -> None:
    """Locks Phase 103A: internal 12-bone anatomical colliders, exact 0.000000u rest calibration, penetration recovery, & tangential XPBD elastic skin shell."""
    from dataclasses import replace
    from types import SimpleNamespace
    from engine.characters.three_d.body import build_bare_anatomical_body, deform_bare_body_3d
    from engine.characters.three_d.bone_colliders import (
        apply_bone_collider_sliding_and_xpbd_skin_numba,
        evaluate_live_bone_colliders,
    )
    from engine.characters.three_d.legs import build_connected_legs, deform_connected_legs
    from engine.characters.three_d.manifold import BONE_INDEX
    from engine.characters.three_d.pose import SkeletonPose3D, evaluate_skeleton_pose_3d_world
    from engine.characters.three_d.skinning import compute_normals_numba

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    lg = build_connected_legs(cfg, subdiv_levels=1, bare_mode=False)
    rp = b.mesh.rest_pose

    bc_b = b.bone_colliders
    bc_l = lg.bone_colliders
    assert bc_b is not None and bc_l is not None
    assert bc_b.n_colliders == 12 and len(bc_b.pair_vidx) > 400 and len(bc_b.xpbd_edge_u) > 2000
    assert bc_l.n_colliders == 3 and len(bc_l.pair_vidx) > 200 and len(bc_l.xpbd_edge_u) > 1000

    # 1. Strict head/hand/sole isolation on colliders & XPBD skin shell
    assert not np.any((b.body_region_id[bc_b.pair_vidx] == 5) | (b.body_region_id[bc_b.pair_vidx] == 3) | (b.body_region_id[bc_b.pair_vidx] == 4))
    assert float(bc_b.xpbd_inv_mass[(b.body_region_id == 5) | (b.body_region_id == 3) | (b.body_region_id == 4)].max()) == 0.0
    sole_y = float(rp.bone_heads[BONE_INDEX["root"], 1])
    assert float(bc_b.xpbd_inv_mass[b.mesh.sim_verts[:, 1] <= sole_y + 0.65].max()) == 0.0

    # 2. Exact 0.000000u Rest Pose calibration on direct collider + XPBD kernel
    p_id = SkeletonPose3D.identity()
    ph0, pq0, dqr0, dqd0 = evaluate_skeleton_pose_3d_world(p_id, rp, auto_twist=True)
    lc0, la0 = evaluate_live_bone_colliders(bc_b, ph0, pq0, rp)
    base_v = b.osd_cage_rest if b.osd_cage_rest is not None else b.mesh.sim_verts
    n0 = compute_normals_numba(base_v, b.mesh.sim_tris)
    v_bc0 = apply_bone_collider_sliding_and_xpbd_skin_numba(
        base_v, n0, lc0, la0, bc_b.col_radii,
        bc_b.pair_vidx, bc_b.pair_cidx, bc_b.pair_min_rho, bc_b.pair_stiff,
        bc_b.xpbd_active_idx, bc_b.xpbd_inv_mass, bc_b.xpbd_edge_u, bc_b.xpbd_edge_v, bc_b.xpbd_rest_len,
        3, 0.08,
    )
    assert float(np.max(np.abs(v_bc0 - base_v))) == 0.0

    # 3. Penetration recovery: pushing a skin vertex inside the ribcage ellipsoid slides it cleanly back out
    v_pen = base_v.copy()
    rib_pairs = np.nonzero(bc_b.pair_cidx == 0)[0]
    sample_vi = int(bc_b.pair_vidx[rib_pairs[0]])
    v_pen[sample_vi] = lc0[0] + np.array([1.0, 0.5, 0.5], dtype=np.float32)
    v_fix = apply_bone_collider_sliding_and_xpbd_skin_numba(
        v_pen, n0, lc0, la0, bc_b.col_radii,
        bc_b.pair_vidx, bc_b.pair_cidx, bc_b.pair_min_rho, bc_b.pair_stiff,
        bc_b.xpbd_active_idx, bc_b.xpbd_inv_mass, bc_b.xpbd_edge_u, bc_b.xpbd_edge_v, bc_b.xpbd_rest_len,
        3, 0.08,
    )
    assert float(np.linalg.norm(v_fix[sample_vi] - v_pen[sample_vi])) > 4.0

    # 4. Full pipeline Rest identity & live dq_r/dq_d parity under extreme multi-axis pose
    rig_r = SimpleNamespace(pose=p_id, config=cfg, _is_character_3d=True)
    vb_r, *_ = deform_bare_body_3d(b, rig_r)
    vl_r, _ = deform_connected_legs(lg, rig_r)
    assert float(np.max(np.linalg.norm(vb_r.astype(np.float64) - b.mesh.sim_verts.astype(np.float64), axis=1))) < 5e-3
    assert float(np.max(np.linalg.norm(vl_r.astype(np.float64) - lg.mesh.sim_verts[lg.mesh.render_sim_idx].astype(np.float64), axis=1))) < 1e-3

    p_ext = SkeletonPose3D.identity()
    p_ext.set_bone_euler("spine_lower", ry_deg=24.0, rx_deg=18.0)
    p_ext.set_bone_euler("upper_arm_R", rz_deg=118.0, ry_deg=-35.0)
    p_ext.set_bone_euler("lower_arm_R", ry_deg=-115.0)
    p_ext.set_bone_euler("thigh_L", rx_deg=-92.0, rz_deg=-24.0)
    p_ext.set_bone_euler("shin_L", rx_deg=105.0)
    ph1, pq1, dqr1, dqd1 = evaluate_skeleton_pose_3d_world(p_ext, rp, auto_twist=True)
    lc1_a, _ = evaluate_live_bone_colliders(bc_b, ph1, pq1, rp)
    lc1_b, _ = evaluate_live_bone_colliders(bc_b, None, pq1, rp, dq_r=dqr1, dq_d=dqd1)
    assert float(np.max(np.abs(lc1_a - lc1_b))) < 1e-4

    vb_e, *_ = deform_bare_body_3d(b, SimpleNamespace(pose=p_ext, config=cfg, _is_character_3d=True))
    vl_e, _ = deform_connected_legs(lg, SimpleNamespace(pose=p_ext, config=cfg, _is_character_3d=True))
    assert np.all(np.isfinite(vb_e)) and np.all(np.isfinite(vl_e))


def test_phase103b_anatomical_joint_flow_cage_loops() -> None:
    """Locks Phase 103B: raglan shoulder loops, asymmetric elbow/knee fan loops, diagonal inguinal/gluteal pelvis loops, & watertightness across archetypes."""
    from dataclasses import replace
    from types import SimpleNamespace
    from engine.characters.three_d.body import build_bare_anatomical_body, deform_bare_body_3d
    from engine.characters.three_d.legs import build_connected_legs, deform_connected_legs
    from engine.characters.three_d.manifold import BONE_INDEX
    from engine.characters.three_d.pose import SkeletonPose3D

    # 1. Watertightness, positive signed volume, and non-degenerate faces across all archetypes
    for pname in ("businessman", "woman_leader", "athlete", "child"):
        cfg_a = replace(getattr(CharacterPresets, pname)(), head_3d=True)
        b0 = build_bare_anatomical_body(cfg_a, subdiv_levels=0, include_legs=True)
        lg0 = build_connected_legs(cfg_a, subdiv_levels=0, bare_mode=False)
        for m in (b0.mesh, lg0.mesh):
            assert m.boundary_edges == 0 and m.non_manifold_edges == 0
            v = m.sim_verts.astype(np.float64)
            t = m.sim_tris
            vol = float(np.sum(np.einsum("ij,ij->i", v[t[:, 0]], np.cross(v[t[:, 1]], v[t[:, 2]]))) / 6.0)
            assert vol > 0.0
            areas = 0.5 * np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1)
            assert float(areas.min()) > 1e-4

    # 2. Geometric joint-flow verification on L0 businessman welded bare cage
    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b0 = build_bare_anatomical_body(cfg, subdiv_levels=0, include_legs=True)
    v0 = b0.mesh.sim_verts.astype(np.float64)
    rp = b0.mesh.rest_pose
    th = float(rp.torso_h)

    # 2a. Diagonal inguinal slant: anterior pelvis loop rises laterally (ASIS) relative to medial pubis
    m_ant_pel = (v0[:, 2] > 4.0) & (v0[:, 1] < -th * 0.46) & (v0[:, 1] > -th * 0.60)
    y_med = float(v0[m_ant_pel & (np.abs(v0[:, 0]) < 3.5), 1].min())
    y_lat = float(v0[m_ant_pel & (np.abs(v0[:, 0]) > 10.0), 1].min())
    assert y_lat > y_med + 1.0, f"Inguinal loop slant too flat ({y_lat - y_med:.2f}u)"

    # 2b. Asymmetric elbow fan: posterior olecranon stretch span wider than anterior antecubital crease
    S0 = rp.bone_heads[BONE_INDEX["upper_arm_R"]].astype(np.float64)
    E0 = rp.bone_heads[BONE_INDEX["lower_arm_R"]].astype(np.float64)
    ax = (E0 - S0) / np.linalg.norm(E0 - S0)
    ul = float(rp.uarm_len)
    s_e = (v0 - S0[None, :]) @ ax - ul
    m_elb = (b0.body_region_id == 2) & (np.abs(s_e) > 0.2) & (np.abs(s_e) < 6.2)
    s_post_span = float(s_e[m_elb & (v0[:, 2] < -2.0)].max() - s_e[m_elb & (v0[:, 2] < -2.0)].min())
    s_ant_span = float(s_e[m_elb & (v0[:, 2] > 2.0)].max() - s_e[m_elb & (v0[:, 2] > 2.0)].min())
    assert s_post_span > s_ant_span + 1.0, f"Elbow fan asymmetry missing (post={s_post_span:.2f}, ant={s_ant_span:.2f})"

    # 2c. Asymmetric knee fan: anterior patella stretch span wider than posterior popliteal crease
    kp_y = float(rp.bone_heads[BONE_INDEX["shin_R"], 1])
    dy_k = v0[:, 1] - kp_y
    m_kn = (b0.body_region_id == 7) & (np.abs(dy_k) > 0.5) & (np.abs(dy_k) < 8.5)
    k_ant_span = float(dy_k[m_kn & (v0[:, 2] > 3.5)].max() - dy_k[m_kn & (v0[:, 2] > 3.5)].min())
    k_post_span = float(dy_k[m_kn & (v0[:, 2] < -3.5)].max() - dy_k[m_kn & (v0[:, 2] < -3.5)].min())
    assert k_ant_span > k_post_span + 0.5, f"Knee fan asymmetry missing (ant={k_ant_span:.2f}, post={k_post_span:.2f})"

    # 3. L1 exact Rest identity & clean deep flexion
    b1 = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    lg1 = build_connected_legs(cfg, subdiv_levels=1, bare_mode=False)
    rig_r = SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg, _is_character_3d=True)
    vb_r, *_ = deform_bare_body_3d(b1, rig_r)
    vl_r, _ = deform_connected_legs(lg1, rig_r)
    assert float(np.max(np.linalg.norm(vb_r.astype(np.float64) - b1.mesh.sim_verts.astype(np.float64), axis=1))) < 5e-3
    assert float(np.max(np.linalg.norm(vl_r.astype(np.float64) - lg1.mesh.sim_verts[lg1.mesh.render_sim_idx].astype(np.float64), axis=1))) < 1e-3


def test_phase104_studio_glute_crotch_axilla_and_foot_polish() -> None:
    """Locks Phase 104: 4-ring D-shaped studio gluteus maximus, smooth U-arch perineal leg junction, rounded axilla fillet, & bare forefoot bevel."""
    from collections import defaultdict
    from dataclasses import replace
    from types import SimpleNamespace
    from engine.characters.three_d.body import build_bare_anatomical_body, deform_bare_body_3d
    from engine.characters.three_d.manifold import BONE_INDEX
    from engine.characters.three_d.pose import SkeletonPose3D

    # 1. Watertightness, positive signed volume, and non-degenerate faces across all archetypes
    for pname in ("businessman", "woman_leader", "athlete", "child", "casual"):
        cfg_a = replace(getattr(CharacterPresets, pname)(), head_3d=True)
        b0 = build_bare_anatomical_body(cfg_a, subdiv_levels=0, include_legs=True)
        m0 = b0.mesh
        assert m0.boundary_edges == 0 and m0.non_manifold_edges == 0
        v0 = m0.sim_verts.astype(np.float64)
        t0 = m0.sim_tris
        vol = float(np.sum(np.einsum("ij,ij->i", v0[t0[:, 0]], np.cross(v0[t0[:, 1]], v0[t0[:, 2]]))) / 6.0)
        assert vol > 0.0
        areas = 0.5 * np.linalg.norm(np.cross(v0[t0[:, 1]] - v0[t0[:, 0]], v0[t0[:, 2]] - v0[t0[:, 0]]), axis=1)
        assert float(areas.min()) > 1e-4

    # 2. L1 D-shaped buttock fullness & smooth step-free transition into posterior hamstring
    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b1 = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    v1 = b1.mesh.sim_verts.astype(np.float64)
    r1 = b1.body_region_id
    t1 = b1.mesh.sim_tris
    rp = b1.mesh.rest_pose
    hip_x = float(rp.bone_heads[BONE_INDEX["thigh_R"], 0])
    body_only = (r1 == 0) | (r1 == 6) | (r1 == 7)

    # Sample posterior buttock dome at y = -39, -42, -45, -48 (must form a broad rounded D-dome, NOT a 4.4u cliff!)
    z_prof = []
    for yb in (-39.0, -42.0, -45.0, -48.0):
        m = body_only & (np.abs(v1[:, 0] - hip_x) < 2.2) & (v1[:, 2] < -1.0) & (np.abs(v1[:, 1] - yb) <= 1.6)
        z_prof.append(float(v1[m, 2].min()))
    # Broad D-shaped plateau across mid-to-lower glute (`|z(-39) - z(-42)| < 0.6u`) and smooth under-glute drop (`<= 1.8u` per 3u)
    assert abs(z_prof[0] - z_prof[1]) < 0.65, f"Glute profile still pointy instead of D-shaped: {z_prof}"
    for za, zb in zip(z_prof[:-1], z_prof[1:]):
        assert (zb - za) < 1.85, f"Abrupt under-glute cliff detected: {z_prof}"

    # 3. Whole-body standing dihedral bounds on pelvis/crotch (`< 37 deg`), axilla (`< 60 deg`), & bare foot (`< 72 deg`)
    fn = np.cross(v1[t1[:, 1]] - v1[t1[:, 0]], v1[t1[:, 2]] - v1[t1[:, 0]])
    fn /= np.maximum(1e-8, np.linalg.norm(fn, axis=1, keepdims=True))
    e2t = defaultdict(list)
    for ti, (a, bv, cv) in enumerate(t1):
        for u, v in ((a, bv), (bv, cv), (cv, a)):
            e2t[(min(u, v), max(u, v))].append(ti)

    ap_y = float(rp.bone_heads[BONE_INDEX["foot_R"], 1])
    max_pel, max_ax, max_ft = 0.0, 0.0, 0.0
    for (u, v), ts in e2t.items():
        if len(ts) != 2:
            continue
        if r1[u] in (3, 4, 5) or r1[v] in (3, 4, 5):
            continue
        deg = float(np.degrees(np.arccos(np.clip(np.dot(fn[ts[0]], fn[ts[1]]), -1.0, 1.0))))
        mid = 0.5 * (v1[u] + v1[v])
        if mid[1] < ap_y + 2.0:
            max_ft = max(max_ft, deg)
        elif mid[1] > 14.0 and abs(mid[0]) > 14.0:
            max_ax = max(max_ax, deg)
        elif -52.0 < mid[1] <= -24.0:
            max_pel = max(max_pel, deg)
    assert max_pel < 37.5, f"Pelvis/crotch max dihedral too sharp ({max_pel:.1f} deg)"
    assert max_ax < 60.0, f"Axilla max dihedral too sharp ({max_ax:.1f} deg)"
    assert max_ft < 72.0, f"Bare foot max dihedral too sharp ({max_ft:.1f} deg)"

    # 4. Exact Rest identity & clean seated hip flexion
    vb_r, *_ = deform_bare_body_3d(b1, SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg, _is_character_3d=True))
    assert float(np.max(np.linalg.norm(vb_r.astype(np.float64) - v1, axis=1))) < 5e-3
    p_sit = SkeletonPose3D.identity()
    p_sit.set_bone_euler("thigh_L", rx_deg=-90.0)
    p_sit.set_bone_euler("thigh_R", rx_deg=-90.0)
    p_sit.set_bone_euler("shin_L", rx_deg=90.0)
    p_sit.set_bone_euler("shin_R", rx_deg=90.0)
    vb_s, *_ = deform_bare_body_3d(b1, SimpleNamespace(pose=p_sit, config=cfg, _is_character_3d=True))
    assert np.all(np.isfinite(vb_s))


def test_phase105_unified_c2_anatomical_profile_and_silhouette_gate() -> None:
    """Locks Phase 105: Unified PCHIP C2 Anatomical Profile Spline & automated monotonicity/D-dome silhouette gate across all 5 archetypes (ZERO sacrum/glute inward dent!)."""
    from dataclasses import replace
    from types import SimpleNamespace
    from engine.characters.three_d.anatomy_profile import build_anatomical_profile_spline
    from engine.characters.three_d.body import build_bare_anatomical_body, deform_bare_body_3d
    from engine.characters.three_d.pose import SkeletonPose3D

    def _exact_silhouette(v: np.ndarray, tris: np.ndarray, r: np.ndarray, y_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        bm = (r == 0) | (r == 6) | (r == 7)
        tm = bm[tris[:, 0]] & bm[tris[:, 1]] & bm[tris[:, 2]]
        t_sub = tris[tm]
        edges = np.vstack([t_sub[:, [0, 1]], t_sub[:, [1, 2]], t_sub[:, [2, 0]]])
        ya, yb = v[edges[:, 0], 1], v[edges[:, 1], 1]
        za, zb = v[edges[:, 0], 2], v[edges[:, 1], 2]
        z_mins, z_maxs = [], []
        for y0 in y_vals:
            cross = ((ya <= y0) & (yb >= y0)) | ((yb <= y0) & (ya >= y0))
            dy = yb[cross] - ya[cross]
            nz = np.abs(dy) > 1e-8
            t_p = np.where(nz, (y0 - ya[cross]) / np.where(nz, dy, 1.0), 0.5)
            z_int = za[cross] + t_p * (zb[cross] - za[cross])
            z_mins.append(float(z_int.min()))
            z_maxs.append(float(z_int.max()))
        return np.asarray(z_mins), np.asarray(z_maxs)

    # Verify strict anatomical monotonicity, broad D-dome span, and watertightness across all 5 archetypes!
    for pname in ("businessman", "woman_leader", "athlete", "child", "casual"):
        cfg = replace(getattr(CharacterPresets, pname)(), head_3d=True)
        b1 = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
        assert b1.mesh.boundary_edges == 0 and b1.mesh.non_manifold_edges == 0
        v1 = b1.mesh.sim_verts.astype(np.float64)
        th = float(b1.mesh.rest_pose.torso_h)

        ys = np.linspace(-0.14 * th, -0.66 * th, 53)
        zb, zf = _exact_silhouette(v1, b1.mesh.sim_tris, b1.body_region_id, ys)
        i_peak = int(np.argmin(zb))
        assert 8 <= i_peak <= len(ys) - 8, f"{pname}: glute apex out of anatomical range ({ys[i_peak]/th:.3f}*th)"

        # 1. ZERO inward concave dent anywhere from lumbar hollow (`-0.14*th`) down to glute apex!
        max_inward_dent = float(np.diff(zb[:i_peak + 1]).max())
        assert max_inward_dent <= 0.02, f"{pname}: inward dent detected between waist and buttock (+{max_inward_dent:.4f}u)"

        # 2. ZERO outward bulge/shelf anywhere below glute apex down to upper hamstring (`-0.66*th`)!
        max_below_bump = float((-np.diff(zb[i_peak:])).max())
        assert max_below_bump <= 0.02, f"{pname}: bump detected below glute apex (+{max_below_bump:.4f}u)"

        # 3. Broad rounded D-shaped glute dome (vertical span within 0.45u of peak >= 5.0u!)
        dome_y = ys[zb <= (zb[i_peak] + 0.45)]
        dome_span = float(dome_y.max() - dome_y.min())
        assert dome_span >= 5.0, f"{pname}: glute dome too pointy/narrow ({dome_span:.2f}u < 5.0u)"

        # 4. Smooth anterior abdomen-to-thigh silhouette (max single-step jump < 0.45u!)
        max_front_step = float(np.max(np.abs(np.diff(zf))))
        assert max_front_step < 0.45, f"{pname}: front waist-to-thigh ledge detected ({max_front_step:.3f}u)"

    # 5. Exact Rest identity on welded businessman bare body
    cfg_bm = replace(CharacterPresets.businessman(), head_3d=True)
    b_bm = build_bare_anatomical_body(cfg_bm, subdiv_levels=1, include_legs=True)
    vb_r, *_ = deform_bare_body_3d(b_bm, SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg_bm, _is_character_3d=True))
    assert float(np.max(np.linalg.norm(vb_r.astype(np.float64) - b_bm.mesh.sim_verts.astype(np.float64), axis=1))) < 5e-3


def test_phase106_biharmonic_hip_waist_weights_and_geodesic_strain_limiter() -> None:
    """Locks Phase 106: Global C2 biharmonic hip/waist/midline weights, femoral-head CoR anchoring (<2.0u), asymmetric single-leg midline guard, & geodesic strain limiter."""
    from dataclasses import replace
    from types import SimpleNamespace
    from engine.characters.three_d.body import build_bare_anatomical_body, deform_bare_body_3d
    from engine.characters.three_d.manifold import BONE_INDEX
    from engine.characters.three_d.pose import SkeletonPose3D

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    m = b.mesh
    rp = m.rest_pose
    v0 = (b.osd_cage_rest if b.osd_cage_rest is not None else m.sim_verts).astype(np.float64)
    t = m.sim_tris
    r = b.body_region_id

    # 1. Tight femoral-head CoR anchoring (`mean < 2.0u`, `max < 4.5u` on lateral/socket hip verts)
    H0 = rp.bone_heads[BONE_INDEX["thigh_R"]].astype(np.float64)
    w_pel = np.sum(np.where(m.bone_ids == BONE_INDEX["pelvis"], m.bone_weights, 0.0), axis=1)
    w_tr = np.sum(
        np.where(
            np.isin(
                m.bone_ids,
                [BONE_INDEX[k] for k in ("thigh_R", "thigh_twist_prox_R", "thigh_twist_R", "thigh_twist_dist_R")],
            ),
            m.bone_weights, 0.0,
        ),
        axis=1,
    )
    m_hip = (w_pel > 0.10) & (w_tr > 0.10) & (b.has_cor == 1) & (v0[:, 0] > 2.0)
    hip_piv_d = np.linalg.norm(b.cor_pivots[m_hip] - H0[None, :], axis=1)
    assert float(hip_piv_d.mean()) < 2.0 and float(hip_piv_d.max()) < 4.5, (
        f"Hip CoR pivot drifted from femoral head: mean={hip_piv_d.mean():.2f}u, max={hip_piv_d.max():.2f}u"
    )

    # 2. Smooth midline blending: `x = 0` crotch/pubic vertices are no longer frozen to pelvis=1.0
    m_mid_sad = (np.abs(v0[:, 0]) < 0.25) & (v0[:, 1] < -rp.torso_h * 0.54) & (v0[:, 1] > -rp.torso_h * 0.62)
    assert np.any(m_mid_sad) and float(w_pel[m_mid_sad].min()) < 0.96, "Midline crotch vertices still hard-pinned to pelvis=1.0"

    # 3. Exact Rest pose identity
    vr = deform_bare_body_3d(b, SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg, _is_character_3d=True))[0].astype(np.float64)
    assert float(np.max(np.linalg.norm(vr - m.sim_verts.astype(np.float64), axis=1))) < 5e-3

    # 4. Tear-free deformation bounds across single-leg sit, symmetric sit, side split, and diagonal flex+abduct
    e_pairs = np.unique(np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1), axis=0)
    e_mid_y = 0.5 * (v0[e_pairs[:, 0], 1] + v0[e_pairs[:, 1], 1])
    hip_e = e_pairs[(e_mid_y > -68.0) & (e_mid_y < -18.0) & (r[e_pairs[:, 0]] != 5) & (r[e_pairs[:, 1]] != 5)]
    l0_hip = np.linalg.norm(v0[hip_e[:, 1]] - v0[hip_e[:, 0]], axis=1)
    areas0 = 0.5 * np.linalg.norm(np.cross(v0[t[:, 1]] - v0[t[:, 0]], v0[t[:, 2]] - v0[t[:, 0]]), axis=1)
    tri_y0 = v0[t, 1].mean(axis=1)
    hm_t = (tri_y0 > -68.0) & (tri_y0 < -18.0) & (r[t[:, 0]] != 5)

    for label, eulers, max_st_bound, min_area_bound in (
        ("single_sit_90", {"thigh_R": (-90, 0, 0), "shin_R": (90, 0, 0)}, 2.40, 0.22),
        ("sym_sit_90", {"thigh_L": (-90, 0, 0), "shin_L": (90, 0, 0), "thigh_R": (-90, 0, 0), "shin_R": (90, 0, 0)}, 1.95, 0.28),
        ("side_split_55", {"thigh_R": (0, 0, 55)}, 2.25, 0.45),
        ("diag_flex_abd", {"thigh_R": (-85, 0, 35), "shin_R": (75, 0, 0)}, 2.40, 0.28),
    ):
        p = SkeletonPose3D.identity()
        for bk, (rx, ry, rz) in eulers.items():
            p.set_bone_euler(bk, rx_deg=rx, ry_deg=ry, rz_deg=rz)
        vd = deform_bare_body_3d(b, SimpleNamespace(pose=p, config=cfg, _is_character_3d=True))[0].astype(np.float64)
        assert np.all(np.isfinite(vd))
        ratios = np.linalg.norm(vd[hip_e[:, 1]] - vd[hip_e[:, 0]], axis=1) / np.maximum(1e-5, l0_hip)
        areas = 0.5 * np.linalg.norm(np.cross(vd[t[:, 1]] - vd[t[:, 0]], vd[t[:, 2]] - vd[t[:, 0]]), axis=1)
        ar_min = float((areas[hm_t] / np.maximum(1e-6, areas0[hm_t])).min())
        assert float(ratios.max()) <= max_st_bound, f"{label}: hip stretch {ratios.max():.2f}x > {max_st_bound:.2f}x"
        assert ar_min >= min_area_bound, f"{label}: hip min area ratio {ar_min:.2f}x < {min_area_bound:.2f}x"


def test_phase107a_neck_wrist_ankle_and_elbow_overhead_polish() -> None:
    """Locks Phase 107A: C7 neck_lower pivot + B-spline cervical weights + neck Delta Mush, radiocarpal wrist/ankle CoR + harmonic carpal collar, & overhead/elbow fairing."""
    from collections import defaultdict
    from dataclasses import replace
    from types import SimpleNamespace
    from engine.characters.three_d.body import build_bare_anatomical_body, deform_bare_body_3d
    from engine.characters.three_d.manifold import BONE_INDEX
    from engine.characters.three_d.pose import SkeletonPose3D

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    m = b.mesh
    rp = m.rest_pose
    v0 = m.sim_verts.astype(np.float64)
    t = m.sim_tris
    r = b.body_region_id
    bh = rp.bone_heads.astype(np.float64)

    # 1. `neck_lower` sits at C7 cervicothoracic base (within 6u of `neck`, NOT mid-sternum 18u down!)
    d_c7 = float(np.linalg.norm(bh[BONE_INDEX["neck"]] - bh[BONE_INDEX["neck_lower"]]))
    assert d_c7 < 6.0, f"neck_lower too far below neck ({d_c7:.2f}u)"

    # 2. Neck shaft gets active Delta Mush while rigid skull/face (`w_head >= 0.92`) stays strictly locked at 0.0
    w_hd = np.sum(np.where(m.bone_ids == BONE_INDEX["head"], m.bone_weights, 0.0), axis=1)
    w_nk = np.sum(
        np.where(
            (m.bone_ids == BONE_INDEX["neck_lower"]) | (m.bone_ids == BONE_INDEX["neck"]) | (m.bone_ids == BONE_INDEX["neck_upper"]),
            m.bone_weights, 0.0,
        ),
        axis=1,
    )
    assert float(b.delta_mush.weights[(r == 5) & (w_nk > 0.35) & (w_hd < 0.50)].max()) >= 0.50
    assert float(b.delta_mush.weights[(r == 5) & (w_hd >= 0.92)].max()) == 0.0

    # 3. Tight radiocarpal wrist CoR pivot anchoring (`mean < 1.25u` from `hand_R`)
    wr_p = bh[BONE_INDEX["hand_R"]]
    w_hr = np.sum(np.where(m.bone_ids == BONE_INDEX["hand_R"], m.bone_weights, 0.0), axis=1)
    w_fr = np.sum(
        np.where(
            (m.bone_ids == BONE_INDEX["forearm_twist_dist_R"]) | (m.bone_ids == BONE_INDEX["forearm_twist_R"]) | (m.bone_ids == BONE_INDEX["lower_arm_R"]),
            m.bone_weights, 0.0,
        ),
        axis=1,
    )
    m_wr_sock = (w_hr > 0.15) & (w_fr > 0.15) & (b.has_cor == 1)
    assert np.any(m_wr_sock)
    wr_piv_d = float(np.linalg.norm(b.cor_pivots[m_wr_sock] - wr_p[None, :], axis=1).mean())
    assert wr_piv_d < 1.25, f"Wrist CoR pivots drifted from radiocarpal center ({wr_piv_d:.2f}u)"

    # 4. Exact Rest pose identity
    vr = deform_bare_body_3d(b, SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg, _is_character_3d=True))[0].astype(np.float64)
    assert float(np.max(np.linalg.norm(vr - v0, axis=1))) < 5e-3

    # 5. Clean Neck Yaw+Pitch, Neck Pitch, Wrist Flex/Ext deformation bounds
    e_to_t = defaultdict(list)
    for ti, (a, bv, cv) in enumerate(t):
        for u, v in ((a, bv), (bv, cv), (cv, a)):
            e_to_t[(min(u, v), max(u, v))].append(ti)
    edges_all = np.array(list(e_to_t.keys()), dtype=np.int32)
    l0_all = np.linalg.norm(v0[edges_all[:, 1]] - v0[edges_all[:, 0]], axis=1)
    e_mid = 0.5 * (v0[edges_all[:, 0]] + v0[edges_all[:, 1]])
    e_adj0 = np.array([e_to_t[(u, v)][0] if len(e_to_t[(u, v)]) == 2 else -1 for u, v in edges_all], dtype=np.int32)
    e_adj1 = np.array([e_to_t[(u, v)][1] if len(e_to_t[(u, v)]) == 2 else -1 for u, v in edges_all], dtype=np.int32)
    fn0 = np.cross(v0[t[:, 1]] - v0[t[:, 0]], v0[t[:, 2]] - v0[t[:, 0]])
    fn0 /= np.maximum(1e-8, np.linalg.norm(fn0, axis=1, keepdims=True))
    dih0 = np.degrees(np.arccos(np.clip(np.sum(fn0[e_adj0] * fn0[e_adj1], axis=1), -1.0, 1.0)))

    th = float(rp.torso_h)
    nk_y = float(bh[BONE_INDEX["neck"], 1])
    em_nk = (e_mid[:, 1] > th * 0.42) & (e_mid[:, 1] < nk_y + 10.0) & (np.abs(e_mid[:, 0]) < 14.0) & (e_adj0 >= 0)
    em_wr = ((r[edges_all[:, 0]] == 2) | (r[edges_all[:, 0]] == 4)) & (np.linalg.norm(e_mid - wr_p, axis=1) < 24.0) & (e_adj0 >= 0)

    def _eval_zone(eulers: dict[str, tuple[float, float, float]], em: np.ndarray) -> tuple[float, int]:
        p = SkeletonPose3D.identity()
        for bk, (rx, ry, rz) in eulers.items():
            p.set_bone_euler(bk, rx_deg=rx, ry_deg=ry, rz_deg=rz)
        vd = deform_bare_body_3d(b, SimpleNamespace(pose=p, config=cfg, _is_character_3d=True))[0].astype(np.float64)
        assert np.all(np.isfinite(vd))
        rat = np.linalg.norm(vd[edges_all[em, 1]] - vd[edges_all[em, 0]], axis=1) / np.maximum(1e-5, l0_all[em])
        fn = np.cross(vd[t[:, 1]] - vd[t[:, 0]], vd[t[:, 2]] - vd[t[:, 0]])
        fn /= np.maximum(1e-8, np.linalg.norm(fn, axis=1, keepdims=True))
        dih = np.degrees(np.arccos(np.clip(np.sum(fn[e_adj0[em]] * fn[e_adj1[em]], axis=1), -1.0, 1.0)))
        new_sharp = int(np.sum((dih > 55.0) & (dih > dih0[em] + 18.0)))
        return float(rat.max()), new_sharp

    st_ny, sh_ny = _eval_zone({"neck": (12, 30, 0), "head": (13, 30, 0)}, em_nk)
    assert st_ny < 2.35 and sh_ny < 60, f"Neck yaw+pitch degraded: stretch={st_ny:.2f}x, sharp={sh_ny}"
    st_np, sh_np = _eval_zone({"neck": (18, 0, 0), "head": (17, 0, 0)}, em_nk)
    assert st_np < 1.60 and sh_np <= 12, f"Neck pitch degraded: stretch={st_np:.2f}x, sharp={sh_np}"
    st_wf, sh_wf = _eval_zone({"hand_R": (0, 0, -65)}, em_wr)
    assert sh_wf <= 5, f"Wrist flex hinge crease regressed: sharp={sh_wf}"
    st_we, sh_we = _eval_zone({"hand_R": (0, 0, 65)}, em_wr)
    assert st_we < 2.10, f"Wrist ext stretch regressed: stretch={st_we:.2f}x"


def test_phase107b_volumetric_tetrahedral_flesh_and_self_collision() -> None:
    """Locks Phase 107B: volumetric skin-to-bone-core tetrahedral flesh (det(F)=1), rest-calibrated skin-on-skin self-collision, head/hand/sole isolation, & exact Rest identity."""
    from dataclasses import replace
    from types import SimpleNamespace
    from engine.characters.three_d.body import build_bare_anatomical_body, deform_bare_body_3d
    from engine.characters.three_d.legs import build_connected_legs, deform_connected_legs
    from engine.characters.three_d.manifold import BONE_INDEX
    from engine.characters.three_d.pose import SkeletonPose3D, evaluate_skeleton_pose_3d_world
    from engine.characters.three_d.volumetric_flesh import (
        apply_volumetric_flesh_and_self_collision_numba,
        evaluate_live_volumetric_flesh_anchors,
    )

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    lg = build_connected_legs(cfg, subdiv_levels=1, bare_mode=False)
    rp = b.mesh.rest_pose
    vf_b, vf_l = b.volumetric_flesh, lg.volumetric_flesh
    assert vf_b is not None and vf_l is not None
    assert len(vf_b.tet_tris) > 3000 and len(vf_b.sc_vidx) > 800
    assert len(vf_l.tet_tris) > 1200 and len(vf_l.sc_vidx) > 300
    assert float(vf_b.tet_rest_vol.min()) > 0.0 and float(vf_l.tet_rest_vol.min()) > 0.0

    # 1. Strict head/hand/sole isolation
    touched_v = np.unique(np.concatenate([vf_b.tet_tris.reshape(-1), vf_b.sc_vidx]))
    assert not np.any((b.body_region_id[touched_v] == 5) | (b.body_region_id[touched_v] == 3) | (b.body_region_id[touched_v] == 4))
    assert float(vf_b.vert_inv_mass[(b.body_region_id == 5) | (b.body_region_id == 3) | (b.body_region_id == 4)].max()) == 0.0
    sole_y = float(rp.bone_heads[BONE_INDEX["root"], 1])
    assert float(vf_b.vert_inv_mass[b.mesh.sim_verts[:, 1] <= sole_y + 1.0].max()) == 0.0

    # 2. Direct kernel exact 0.000000u Rest identity
    p_id = SkeletonPose3D.identity()
    _, pq0, dqr0, dqd0 = evaluate_skeleton_pose_3d_world(p_id, rp, auto_twist=True)
    base_v = b.osd_cage_rest if b.osd_cage_rest is not None else b.mesh.sim_verts
    vf_h0, vf_c0, vf_c1 = evaluate_live_volumetric_flesh_anchors(vf_b, pq0, rp, dqr0, dqd0)
    v_dir0 = apply_volumetric_flesh_and_self_collision_numba(
        base_v, vf_h0, pq0,
        vf_b.tet_tris, vf_b.tet_bone, vf_b.tet_core_local, vf_b.tet_rest_vol, vf_b.tet_rest_area, vf_b.tet_stiff,
        vf_b.vert_inv_mass, vf_c0, vf_c1, vf_b.cap_rad_a, vf_b.cap_rad_b,
        vf_b.sc_vidx, vf_b.sc_cidx, vf_b.sc_min_scale, vf_b.sc_stiff, 4, 0.25,
    )
    assert float(np.max(np.abs(v_dir0 - base_v))) == 0.0

    # 3. Volumetric det(F)=1 recovery: crushing a mid-thigh ring inward by 35% produces >1.0u hydrostatic outward recovery
    v_crush = base_v.copy()
    hip_y = float(rp.bone_heads[BONE_INDEX["thigh_R"], 1])
    H0 = rp.bone_heads[BONE_INDEX["thigh_R"]].astype(np.float64)
    idx_cr = np.nonzero((b.body_region_id == 7) & (base_v[:, 1] < hip_y - 12.0) & (base_v[:, 1] > hip_y - 22.0))[0]
    for vi in idx_cr:
        v_crush[vi, 0] = H0[0] + 0.65 * (base_v[vi, 0] - H0[0])
        v_crush[vi, 2] = H0[2] + 0.65 * (base_v[vi, 2] - H0[2])
    r_before = float(np.hypot(v_crush[idx_cr, 0] - H0[0], v_crush[idx_cr, 2] - H0[2]).mean())
    v_rec = apply_volumetric_flesh_and_self_collision_numba(
        v_crush, vf_h0, pq0,
        vf_b.tet_tris, vf_b.tet_bone, vf_b.tet_core_local, vf_b.tet_rest_vol, vf_b.tet_rest_area, vf_b.tet_stiff,
        vf_b.vert_inv_mass, vf_c0, vf_c1, vf_b.cap_rad_a, vf_b.cap_rad_b,
        vf_b.sc_vidx, vf_b.sc_cidx, vf_b.sc_min_scale, vf_b.sc_stiff, 6, 0.25,
    )
    r_after = float(np.hypot(v_rec[idx_cr, 0] - H0[0], v_rec[idx_cr, 2] - H0[2]).mean())
    assert r_after > r_before + 1.0, f"Volumetric thigh recovery too weak ({r_after - r_before:.2f}u <= 1.0u)"

    # 4. Full pipeline Rest identity & whole-body volume conservation (`|dVol| < 1.5%`) under deep extreme poses
    rig_r = SimpleNamespace(pose=p_id, config=cfg, _is_character_3d=True)
    vb_r = deform_bare_body_3d(b, rig_r)[0].astype(np.float64)
    vl_r = deform_connected_legs(lg, rig_r)[0].astype(np.float64)
    assert float(np.max(np.linalg.norm(vb_r - b.mesh.sim_verts.astype(np.float64), axis=1))) < 5e-3
    assert float(np.max(np.linalg.norm(vl_r - lg.mesh.sim_verts[lg.mesh.render_sim_idx].astype(np.float64), axis=1))) < 1e-3

    t = b.mesh.sim_tris
    v0 = b.mesh.sim_verts.astype(np.float64)
    vol0 = float(np.sum(np.einsum("ij,ij->i", v0[t[:, 0]], np.cross(v0[t[:, 1]], v0[t[:, 2]]))) / 6.0)
    for eulers in (
        {"thigh_R": (-115, 0, 0)},
        {"thigh_R": (-105, 0, 0), "shin_R": (130, 0, 0)},
        {"lower_arm_R": (0, -130, 0)},
        {"thigh_R": (-20, 0, -22), "thigh_L": (0, 0, 6)},
    ):
        p = SkeletonPose3D.identity()
        for bk, (rx, ry, rz) in eulers.items():
            p.set_bone_euler(bk, rx_deg=rx, ry_deg=ry, rz_deg=rz)
        vd = deform_bare_body_3d(b, SimpleNamespace(pose=p, config=cfg, _is_character_3d=True))[0].astype(np.float64)
        assert np.all(np.isfinite(vd))
        vol1 = float(np.sum(np.einsum("ij,ij->i", vd[t[:, 0]], np.cross(vd[t[:, 1]], vd[t[:, 2]]))) / 6.0)
        assert abs(vol1 / vol0 - 1.0) < 0.015, f"Whole-body volume drift too large: {(vol1/vol0-1)*100:+.2f}%"


def test_phase108_hand_elbow_knee_neck_and_high_kick_perfection() -> None:
    """Locks Phase 108: thumb-CMC/finger CoR anchoring + web diffusion + strain limiting, elbow/knee volumetric hinge harmonization, neck-shaft strain limiting, & deep high-kick fillet."""
    from collections import defaultdict
    from dataclasses import replace
    from types import SimpleNamespace
    from engine.characters.three_d.body import build_bare_anatomical_body, deform_bare_body_3d
    from engine.characters.three_d.manifold import BONE_INDEX, BONE_NAMES
    from engine.characters.three_d.pose import SkeletonPose3D

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    m = b.mesh
    rp = m.rest_pose
    v0 = m.sim_verts.astype(np.float64)
    t = m.sim_tris
    r = b.body_region_id
    bh = rp.bone_heads.astype(np.float64)

    # 1. Zero unanchored `has_cor == 0` gaps across thumb-CMC web (`hand_R` + `thumb_cmc_R`)
    w_hr = np.sum(np.where(m.bone_ids == BONE_INDEX["hand_R"], m.bone_weights, 0.0), axis=1)
    w_cmc = np.sum(np.where(m.bone_ids == BONE_INDEX["thumb_cmc_R"], m.bone_weights, 0.0), axis=1)
    m_tw = (w_hr > 0.05) & (w_cmc > 0.05)
    assert np.any(m_tw) and int(np.sum(b.has_cor[m_tw] == 0)) == 0, "Missing CoR pivots on thumb-CMC web!"

    # 2. Exact Rest pose identity
    vr = deform_bare_body_3d(b, SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg, _is_character_3d=True))[0].astype(np.float64)
    assert float(np.max(np.linalg.norm(vr - v0, axis=1))) < 5e-3

    # 3. Precompute edges/dihedrals for targeted studio gates
    e_to_t = defaultdict(list)
    for ti, (a, bv, cv) in enumerate(t):
        for u, v in ((a, bv), (bv, cv), (cv, a)):
            e_to_t[(min(u, v), max(u, v))].append(ti)
    edges_all = np.array(list(e_to_t.keys()), dtype=np.int32)
    l0_all = np.linalg.norm(v0[edges_all[:, 1]] - v0[edges_all[:, 0]], axis=1)
    e_mid = 0.5 * (v0[edges_all[:, 0]] + v0[edges_all[:, 1]])
    e_adj0 = np.array([e_to_t[(u, v)][0] if len(e_to_t[(u, v)]) == 2 else -1 for u, v in edges_all], dtype=np.int32)
    e_adj1 = np.array([e_to_t[(u, v)][1] if len(e_to_t[(u, v)]) == 2 else -1 for u, v in edges_all], dtype=np.int32)

    th = float(rp.torso_h)
    nk_y = float(bh[BONE_INDEX["neck"], 1])
    el_p = bh[BONE_INDEX["lower_arm_R"]]
    wr_p = bh[BONE_INDEX["hand_R"]]
    kn_p = bh[BONE_INDEX["shin_R"]]

    def _eval(eulers: dict[str, tuple[float, float, float]], em: np.ndarray) -> tuple[float, float]:
        p = SkeletonPose3D.identity()
        for bk, (rx, ry, rz) in eulers.items():
            if bk in BONE_INDEX:
                p.set_bone_euler(bk, rx_deg=rx, ry_deg=ry, rz_deg=rz)
        vd = deform_bare_body_3d(b, SimpleNamespace(pose=p, config=cfg, _is_character_3d=True))[0].astype(np.float64)
        assert np.all(np.isfinite(vd))
        rat = np.linalg.norm(vd[edges_all[em, 1]] - vd[edges_all[em, 0]], axis=1) / np.maximum(1e-5, l0_all[em])
        fn = np.cross(vd[t[:, 1]] - vd[t[:, 0]], vd[t[:, 2]] - vd[t[:, 0]])
        fn /= np.maximum(1e-8, np.linalg.norm(fn, axis=1, keepdims=True))
        dih = np.degrees(np.arccos(np.clip(np.sum(fn[e_adj0[em]] * fn[e_adj1[em]], axis=1), -1.0, 1.0)))
        return float(rat.max()), float(np.percentile(dih, 95))

    # (a) Neck Yaw 60 + Pitch 25 stretch stays <= 1.95x (was 2.09x / 2.92x!)
    em_nk = (e_mid[:, 1] > th * 0.42) & (e_mid[:, 1] < nk_y + 10.0) & (np.abs(e_mid[:, 0]) < 14.0) & (e_adj0 >= 0)
    st_nk, _ = _eval({"neck": (12, 30, 0), "head": (13, 30, 0)}, em_nk)
    assert st_nk <= 1.95, f"Neck Yaw+Pitch stretch regressed: {st_nk:.2f}x"

    # (b) Elbow Deep Flex 130 harmonized: p95 dihedral <= 48 deg (was 66.5 deg!)
    em_el = (r[edges_all[:, 0]] == 2) & (np.linalg.norm(e_mid - el_p, axis=1) < 16.0) & (e_adj0 >= 0)
    _, p95_el = _eval({"lower_arm_R": (0, -130, 0)}, em_el)
    assert p95_el <= 48.0, f"Elbow 130 deg p95 dihedral regressed: {p95_el:.1f} deg"

    # (c) Knee Deep Crouch 130 harmonized: p95 dihedral <= 33 deg (was 39.1 deg!)
    em_kn = (r[edges_all[:, 0]] == 7) & (np.abs(e_mid[:, 1] - kn_p[1]) < 18.0) & (e_adj0 >= 0)
    _, p95_kn = _eval({"thigh_R": (-105, 0, 0), "shin_R": (130, 0, 0)}, em_kn)
    assert p95_kn <= 33.0, f"Knee 130 deg p95 dihedral regressed: {p95_kn:.1f} deg"

    # (d) Fist Curl thumb-CMC web stretch cleanly strain-limited (`<= 2.65x`, down from `4.52x`!)
    fist = {}
    for fn_b in BONE_NAMES:
        if fn_b.endswith("_R") and any(k in fn_b for k in ("thumb", "index", "middle", "ring", "pinky")):
            if "tip" in fn_b or "metacarpal" in fn_b:
                continue
            fist[fn_b] = (15, 35, -35) if "thumb" in fn_b else (0, 0, -75)
    em_fg = (r[edges_all[:, 0]] == 4) & (e_mid[:, 0] > wr_p[0] + 3.0) & (e_adj0 >= 0)
    st_fg, _ = _eval(fist, em_fg)
    assert st_fg <= 2.65, f"Fist curl thumb-web stretch too high: {st_fg:.2f}x"


def test_phase109_buttock_gluteal_fold_and_interleg_saddle() -> None:
    """Locks Phase 109: convex raised buttock cheek on unilateral leg lifts (no diagonal slash or double-lobe shelf), smooth inter-leg perineal saddle, & exact Rest identity."""
    from collections import defaultdict
    from dataclasses import replace
    from types import SimpleNamespace
    from engine.characters.three_d.body import build_bare_anatomical_body, deform_bare_body_3d
    from engine.characters.three_d.pose import SkeletonPose3D

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    m = b.mesh
    v0 = m.sim_verts.astype(np.float64)
    t = m.sim_tris

    # 1. Exact Rest identity
    vr = deform_bare_body_3d(b, SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg, _is_character_3d=True))[0].astype(np.float64)
    assert float(np.max(np.linalg.norm(vr - v0, axis=1))) < 5e-3

    # 2. Unilateral right-leg 78-deg forward lift: convex mid-glute fullness, zero two-tier medial shelf, smooth inter-leg saddle
    p_lift = SkeletonPose3D.identity()
    p_lift.set_bone_euler("thigh_R", rx_deg=-78.0)
    vd = deform_bare_body_3d(b, SimpleNamespace(pose=p_lift, config=cfg, _is_character_3d=True))[0].astype(np.float64)
    assert np.all(np.isfinite(vd))

    # Convex posterior fullness on raised mid-glute cheek (`z <= -7.4`, vs collapsed `-6.5` pre-109)
    m_mg = (v0[:, 0] > 6.0) & (v0[:, 0] < 12.0) & (v0[:, 1] > -41.0) & (v0[:, 1] < -37.0) & (v0[:, 2] < -10.0)
    assert np.any(m_mg)
    mid_gl_z = float(vd[m_mg, 2].mean())
    assert mid_gl_z <= -7.4, f"Raised mid-glute cheek collapsed forward ({mid_gl_z:.2f} > -7.4)"

    # Smooth medial-cleft height continuity (`|y_med - y_mid| < 1.15u`, down from `+1.80u` double-lobe shelf!)
    i_med = int(np.argmin(np.linalg.norm(v0 - np.array([5.7, -41.0, -13.1]), axis=1)))
    i_mid = int(np.argmin(np.linalg.norm(v0 - np.array([1.2, -42.1, -12.0]), axis=1)))
    shelf_dy = abs(float(vd[i_med, 1] - vd[i_mid, 1]))
    assert shelf_dy < 1.15, f"Two-tier medial buttock shelf too steep ({shelf_dy:.2f}u >= 1.15u)"

    # Posterior buttock & inter-leg perineal crease smoothness (`p95 <= 23.0 deg`, `max <= 42.0 deg`, stretch `< 2.10x`)
    e_to_t = defaultdict(list)
    for ti, (a, bv, cv) in enumerate(t):
        for u, v in ((a, bv), (bv, cv), (cv, a)):
            e_to_t[(min(u, v), max(u, v))].append(ti)
    edges_all = np.array(list(e_to_t.keys()), dtype=np.int32)
    e_adj0 = np.array([e_to_t[(u, v)][0] if len(e_to_t[(u, v)]) == 2 else -1 for u, v in edges_all], dtype=np.int32)
    e_adj1 = np.array([e_to_t[(u, v)][1] if len(e_to_t[(u, v)]) == 2 else -1 for u, v in edges_all], dtype=np.int32)
    e_mid = 0.5 * (v0[edges_all[:, 0]] + v0[edges_all[:, 1]])
    gl_m = (e_mid[:, 1] > -64.0) & (e_mid[:, 1] < -26.0) & (e_mid[:, 2] < 2.0) & (e_adj0 >= 0)
    l0 = np.linalg.norm(v0[edges_all[gl_m, 1]] - v0[edges_all[gl_m, 0]], axis=1)
    rat = np.linalg.norm(vd[edges_all[gl_m, 1]] - vd[edges_all[gl_m, 0]], axis=1) / np.maximum(1e-5, l0)
    fn = np.cross(vd[t[:, 1]] - vd[t[:, 0]], vd[t[:, 2]] - vd[t[:, 0]])
    fn /= np.maximum(1e-8, np.linalg.norm(fn, axis=1, keepdims=True))
    dih = np.degrees(np.arccos(np.clip(np.sum(fn[e_adj0[gl_m]] * fn[e_adj1[gl_m]], axis=1), -1.0, 1.0)))
    assert float(rat.max()) < 2.10, f"Posterior buttock/crotch edge stretch too high ({rat.max():.2f}x)"
    assert float(np.percentile(dih, 95)) <= 23.0, f"Buttock/crotch p95 dihedral too steep ({np.percentile(dih, 95):.1f} deg)"
    assert float(dih.max()) <= 42.0, f"Buttock/crotch max dihedral too sharp ({dih.max():.1f} deg)"


def test_phase129_studio_hip_waist_and_side_lift_deformation() -> None:
    """
    Locks Phase 129 (Permanent Studio Hip, Waist & Upper-Leg Deformation):
      1. Trochanter-anchored `hip_flesh_helper_L/R` + smooth high-waist anterior barrier:
         eliminates anterolateral waist reverse-lever bleed while keeping femoral-head CoR
         tight (`mean < 2.0u`, `max < 4.5u`) and exact Rest pose identity (`< 5e-3u`).
      2. Lateral 75-deg Side Lift (`SideSplit75` 8th Hip SO(3) RBF key + lateral trochanter
         volumetric-tet collar harmonization + multi-axis `max_hip_bend` Taubin/tangential fairing):
         slashes the lateral flank concave notch from `123.9 deg` down to `< 55 deg` with
         `min_area >= 0.35x` and `stretch <= 2.35x`!
      3. Forward Lift 90 deg & Sitting 90 deg keep smooth anterior hip/waist contours
         (`front_belly_dz > -0.65u`, `Sitting 90 max_conc < 60 deg`, `min_area >= 0.27x`).
    """
    from dataclasses import replace
    from types import SimpleNamespace
    from engine.characters.three_d.body import build_bare_anatomical_body, deform_bare_body_3d
    from engine.characters.three_d.manifold import BONE_INDEX
    from engine.characters.three_d.pose import SkeletonPose3D

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    m = b.mesh
    rp = m.rest_pose
    v0 = m.sim_verts.astype(np.float64)
    t = m.sim_tris
    r = b.body_region_id
    assert m.boundary_edges == 0 and m.non_manifold_edges == 0

    # 1. Exact Rest identity
    vr = deform_bare_body_3d(b, SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg, _is_character_3d=True))[0].astype(np.float64)
    assert float(np.max(np.linalg.norm(vr - v0, axis=1))) < 5e-3

    # 2. Zero anterolateral waist `hip_flesh_helper_R` bleed above the iliac line (`y > hip_y + 0.85*lr`)
    hip_y = float(rp.bone_heads[BONE_INDEX["thigh_R"], 1])
    lr = float(rp.leg_r)
    w_hf_r = np.sum(np.where(m.bone_ids == BONE_INDEX["hip_flesh_helper_R"], m.bone_weights, 0.0), axis=1)
    m_hi_waist = (r == 0) & (v0[:, 1] > hip_y + lr * 0.92) & (v0[:, 2] > lr * 0.15)
    assert float(w_hf_r[m_hi_waist].max()) < 1e-4, f"hip_flesh_helper leaked onto upper waist: {w_hf_r[m_hi_waist].max():.3f}"

    # 3. Verify 75-deg Side Lift, 90-deg Forward Lift, & 90-deg Sitting concave smoothness & area retention
    tc0 = (v0[t[:, 0]] + v0[t[:, 1]] + v0[t[:, 2]]) / 3.0
    mt = (np.abs(tc0[:, 0]) < 24.0) & (tc0[:, 1] >= -50.0) & (tc0[:, 1] <= -5.0) & (~np.isin(r[t[:, 0]], [1, 2, 3, 4, 5]))
    ts = t[mt]
    em: dict[tuple[int, int], list[int]] = {}
    for li, (a, b_, c) in enumerate(ts):
        for u_, v_ in ((int(a), int(b_)), (int(b_), int(c)), (int(c), int(a))):
            em.setdefault((min(u_, v_), max(u_, v_)), []).append(li)
    m_fbel = (np.abs(v0[:, 0]) < 14.5) & (v0[:, 0] > 1.0) & (v0[:, 1] >= -31.5) & (v0[:, 1] <= -8.0) & (v0[:, 2] > 5.0) & (r == 0)
    areas0 = 0.5 * np.linalg.norm(np.cross(v0[t[:, 1]] - v0[t[:, 0]], v0[t[:, 2]] - v0[t[:, 0]]), axis=1)
    tri_y0 = v0[t, 1].mean(axis=1)
    hm_t = (tri_y0 > -68.0) & (tri_y0 < -18.0) & (r[t[:, 0]] != 5)

    for lbl, eulers, max_conc_lim, min_area_lim, min_dz_lim in (
        ("SideLift75", {"thigh_R": (0, 0, 75)}, 55.0, 0.35, -0.25),
        ("FwdLift90", {"thigh_R": (-90, 0, 0), "shin_R": (15, 0, 0)}, 78.0, 0.21, -0.65),
        ("Sitting90", {"thigh_L": (-90, 0, 0), "shin_L": (90, 0, 0), "thigh_R": (-90, 0, 0), "shin_R": (90, 0, 0)}, 60.0, 0.27, -0.65),
    ):
        p = SkeletonPose3D.identity()
        for bk, (rx, ry, rz) in eulers.items():
            p.set_bone_euler(bk, rx_deg=rx, ry_deg=ry, rz_deg=rz)
        vd = deform_bare_body_3d(b, SimpleNamespace(pose=p, config=cfg, _is_character_3d=True))[0].astype(np.float64)
        assert np.all(np.isfinite(vd)), f"{lbl}: non-finite vertices"
        fn = np.cross(vd[ts[:, 1]] - vd[ts[:, 0]], vd[ts[:, 2]] - vd[ts[:, 0]])
        fn /= np.maximum(1e-8, np.linalg.norm(fn, axis=1, keepdims=True))
        tc = (vd[ts[:, 0]] + vd[ts[:, 1]] + vd[ts[:, 2]]) / 3.0
        max_c = 0.0
        for lis in em.values():
            if len(lis) == 2:
                f0, f1 = lis
                if float(np.dot(tc[f1] - tc[f0], fn[f0])) > 1e-3:
                    ang = float(np.degrees(np.arccos(np.clip(float(np.dot(fn[f0], fn[f1])), -1.0, 1.0))))
                    if ang > max_c:
                        max_c = ang
        dz_min = float((vd[m_fbel, 2] - v0[m_fbel, 2]).min())
        areas = 0.5 * np.linalg.norm(np.cross(vd[t[:, 1]] - vd[t[:, 0]], vd[t[:, 2]] - vd[t[:, 0]]), axis=1)
        ar_min = float((areas[hm_t] / np.maximum(1e-6, areas0[hm_t])).min())
        assert max_c <= max_conc_lim, f"{lbl}: sharp hip/flank concave dent {max_c:.1f} deg > {max_conc_lim:.1f} deg"
        assert ar_min >= min_area_lim, f"{lbl}: crushed hip triangle area {ar_min:.2f}x < {min_area_lim:.2f}x"
        assert dz_min >= min_dz_lim, f"{lbl}: anterior waist belly dent {dz_min:+.2f}u < {min_dz_lim:+.2f}u"


def test_phase130_studio_side_lift_fillet_and_crease_opener() -> None:
    """
    Locks Phase 130 (Studio High Side-Lift Coronal U-Fillet, Sleek Outer Thigh & Hip Crease Opener):
      1. Includes upper-thigh hip collar (`region 6/7`) in `delta_mush.crease_edges` and runs
         post-leg dihedral crease opening (`relax_sharp_joint_creases_numba`) on deep hip bends
         (`max_hip_bend > 0.45`, strictly `0.0000u` at Rest!).
      2. Eliminates the tight V-notch (`63.6 deg -> <= 52 deg` on 88-deg lateral lift) and isolated
         outer-thigh balloon dome (`excess bump <= +0.95u` vs `+1.32u` in Phase 129), while improving
         triangle area retention (`>= 0.28x` on 88-deg, `>= 0.44x` on 75-deg side lifts).
      3. Preserves exact Rest pose identity (`< 5e-3u`) and all Phase 106/129 Sitting & Forward-Lift bounds.
    """
    from dataclasses import replace
    from types import SimpleNamespace
    from engine.characters.three_d.body import build_bare_anatomical_body, deform_bare_body_3d
    from engine.characters.three_d.pose import SkeletonPose3D

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    m = b.mesh
    v0 = m.sim_verts.astype(np.float64)
    t = m.sim_tris
    r = b.body_region_id
    assert m.boundary_edges == 0 and m.non_manifold_edges == 0
    assert b.delta_mush is not None and len(b.delta_mush.crease_edges) > 0

    # Verify hip/upper-thigh edges are included in `delta_mush.crease_edges`
    ce = b.delta_mush.crease_edges
    has_leg_ce = bool(np.any((r[ce[:, 0]] == 6) | (r[ce[:, 0]] == 7) | (r[ce[:, 1]] == 6) | (r[ce[:, 1]] == 7)))
    assert has_leg_ce, "Upper-thigh hip collar missing from delta_mush.crease_edges!"

    # Exact Rest identity
    vr = deform_bare_body_3d(b, SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg, _is_character_3d=True))[0].astype(np.float64)
    assert float(np.max(np.linalg.norm(vr - v0, axis=1))) < 5e-3

    tc0 = (v0[t[:, 0]] + v0[t[:, 1]] + v0[t[:, 2]]) / 3.0
    mt = (np.abs(tc0[:, 0]) < 24.0) & (tc0[:, 1] >= -54.0) & (tc0[:, 1] <= -5.0) & (~np.isin(r[t[:, 0]], [1, 2, 3, 4, 5]))
    ts = t[mt]
    em: dict[tuple[int, int], list[int]] = {}
    for li, (a, b_, c) in enumerate(ts):
        for u_, v_ in ((int(a), int(b_)), (int(b_), int(c)), (int(c), int(a))):
            em.setdefault((min(u_, v_), max(u_, v_)), []).append(li)
    areas0 = 0.5 * np.linalg.norm(np.cross(v0[t[:, 1]] - v0[t[:, 0]], v0[t[:, 2]] - v0[t[:, 0]]), axis=1)
    tri_y0 = v0[t, 1].mean(axis=1)
    hm_t = (tri_y0 > -68.0) & (tri_y0 < -18.0) & (r[t[:, 0]] != 5)

    p88 = SkeletonPose3D.identity()
    p88.set_bone_euler("thigh_R", rz_deg=88.0)
    v88 = deform_bare_body_3d(b, SimpleNamespace(pose=p88, config=cfg, _is_character_3d=True))[0].astype(np.float64)
    assert np.all(np.isfinite(v88))

    fn = np.cross(v88[ts[:, 1]] - v88[ts[:, 0]], v88[ts[:, 2]] - v88[ts[:, 0]])
    fn /= np.maximum(1e-8, np.linalg.norm(fn, axis=1, keepdims=True))
    tc = (v88[ts[:, 0]] + v88[ts[:, 1]] + v88[ts[:, 2]]) / 3.0
    max_c88 = 0.0
    for lis in em.values():
        if len(lis) == 2:
            f0, f1 = lis
            if float(np.dot(tc[f1] - tc[f0], fn[f0])) > 1e-3:
                ang = float(np.degrees(np.arccos(np.clip(float(np.dot(fn[f0], fn[f1])), -1.0, 1.0))))
                if ang > max_c88:
                    max_c88 = ang
    areas88 = 0.5 * np.linalg.norm(np.cross(v88[t[:, 1]] - v88[t[:, 0]], v88[t[:, 2]] - v88[t[:, 0]]), axis=1)
    ar_min88 = float((areas88[hm_t] / np.maximum(1e-6, areas0[hm_t])).min())

    m_bump = (v88[:, 0] > 23.0) & (v88[:, 0] < 44.0) & (r == 7)
    m_shft = (v88[:, 0] > 48.0) & (v88[:, 0] < 65.0) & (r == 7)
    bump_ex = float(v88[m_bump, 1].max()) - float(v88[m_shft, 1].max())
    assert max_c88 <= 52.0, f"SideLift 88 V-notch pinch too sharp: {max_c88:.1f} deg > 52.0 deg"
    assert bump_ex <= 0.95, f"SideLift 88 outer-thigh balloon too high: +{bump_ex:.2f}u > +0.95u"
    assert ar_min88 >= 0.28, f"SideLift 88 hip triangle area too crushed: {ar_min88:.2f}x < 0.28x"


def test_phase131_pixar_anterior_lateral_hip_polish() -> None:
    """
    Locks Phase 131 (Pixar Anterior-Lateral Hip & Inguinal Fold Polish):
      1. Lateral-Anterior Hip X-Volume Preservation (`cor_skinning.py`) + pure-outward lateral
         TFL/gluteus medius RBF cushion (`rbf_psd.py`) slash the `-0.54u` inward lateral side-hip
         dent down to `>= -0.22u` on straight 90-deg forward leg lifts and sitting poses.
      2. Winding-invariant concave-only crease opener (`relax_concave_joint_creases_numba` in
         `delta_mush.py`) + C1-feathered lateral-anterior Taubin polish (`body.py`) soften the
         diagonal side-hip slash (`<= 35.5 deg` on FwdLift 90 deg, `<= 33.5 deg` on Sitting 90 deg)
         while preserving `Sitting 90 min_area >= 0.28x` and exact Rest pose identity (`< 5e-3u`).
    """
    from dataclasses import replace
    from types import SimpleNamespace
    from engine.characters.three_d.body import build_bare_anatomical_body, deform_bare_body_3d
    from engine.characters.three_d.pose import SkeletonPose3D

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    m = b.mesh
    v0 = m.sim_verts.astype(np.float64)
    t = m.sim_tris
    r = b.body_region_id
    assert m.boundary_edges == 0 and m.non_manifold_edges == 0

    # 1. Exact Rest pose identity
    vr = deform_bare_body_3d(b, SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg, _is_character_3d=True))[0].astype(np.float64)
    assert float(np.max(np.linalg.norm(vr - v0, axis=1))) < 5e-3

    tc0 = (v0[t[:, 0]] + v0[t[:, 1]] + v0[t[:, 2]]) / 3.0
    mt = (tc0[:, 0] > 0.0) & (tc0[:, 0] < 24.0) & (tc0[:, 1] >= -52.0) & (tc0[:, 1] <= -10.0) & (~np.isin(r[t[:, 0]], [1, 2, 3, 4, 5]))
    ts = t[mt]
    em: dict[tuple[int, int], list[int]] = {}
    for li, (a, b_, c) in enumerate(ts):
        for u_, v_ in ((int(a), int(b_)), (int(b_), int(c)), (int(c), int(a))):
            em.setdefault((min(u_, v_), max(u_, v_)), []).append(li)
    m_lx = (v0[:, 0] > 16.5) & (v0[:, 2] >= 1.5) & (v0[:, 2] <= 6.5) & (v0[:, 1] >= -36.5) & (v0[:, 1] <= -29.5) & (~np.isin(r, [1, 2, 3, 4, 5]))
    areas0 = 0.5 * np.linalg.norm(np.cross(v0[t[:, 1]] - v0[t[:, 0]], v0[t[:, 2]] - v0[t[:, 0]]), axis=1)
    tri_y0 = v0[t, 1].mean(axis=1)
    hm_t = (tri_y0 > -68.0) & (tri_y0 < -18.0) & (r[t[:, 0]] != 5)

    for lbl, eulers, max_lat_slash, min_dx_lim, min_area_lim in (
        ("FwdLift90", {"thigh_R": (-90, 0, 0)}, 35.5, -0.22, 0.21),
        ("Sitting90", {"thigh_L": (-90, 0, 0), "shin_L": (90, 0, 0), "thigh_R": (-90, 0, 0), "shin_R": (90, 0, 0)}, 33.5, -0.22, 0.28),
    ):
        p = SkeletonPose3D.identity()
        for bk, (rx, ry, rz) in eulers.items():
            p.set_bone_euler(bk, rx_deg=rx, ry_deg=ry, rz_deg=rz)
        vd = deform_bare_body_3d(b, SimpleNamespace(pose=p, config=cfg, _is_character_3d=True))[0].astype(np.float64)
        assert np.all(np.isfinite(vd)), f"{lbl}: non-finite vertices"
        fn = np.cross(vd[ts[:, 1]] - vd[ts[:, 0]], vd[ts[:, 2]] - vd[ts[:, 0]])
        fn /= np.maximum(1e-8, np.linalg.norm(fn, axis=1, keepdims=True))
        tc = (vd[ts[:, 0]] + vd[ts[:, 1]] + vd[ts[:, 2]]) / 3.0
        lat_max = 0.0
        for (u_, v_), lis in em.items():
            if len(lis) == 2:
                f0, f1 = lis
                if float(np.dot(tc[f1] - tc[f0], fn[f0])) > 1e-3:
                    pr = 0.5 * (v0[u_] + v0[v_])
                    if pr[0] > 12.5 and -4.0 <= pr[2] <= 8.5:
                        ang = float(np.degrees(np.arccos(np.clip(float(np.dot(fn[f0], fn[f1])), -1.0, 1.0))))
                        if ang > lat_max:
                            lat_max = ang
        min_dx = float((vd[m_lx, 0] - v0[m_lx, 0]).min())
        areas = 0.5 * np.linalg.norm(np.cross(vd[t[:, 1]] - vd[t[:, 0]], vd[t[:, 2]] - vd[t[:, 0]]), axis=1)
        ar_min = float((areas[hm_t] / np.maximum(1e-6, areas0[hm_t])).min())
        assert lat_max <= max_lat_slash, f"{lbl}: lateral side-hip slash too sharp ({lat_max:.1f} deg > {max_lat_slash:.1f} deg)"
        assert min_dx >= min_dx_lim, f"{lbl}: lateral side-hip inward dent too deep ({min_dx:+.2f}u < {min_dx_lim:+.2f}u)"
        assert ar_min >= min_area_lim, f"{lbl}: hip min area too crushed ({ar_min:.2f}x < {min_area_lim:.2f}x)"


def test_phase132_pixar_hip_upocket_cushion() -> None:
    """
    Locks Phase 132 (Post-Fascia Pixar Soft U-Pocket Proximal Thigh & Abdominal-Lip Cushion):
      1. Restores proximal quadriceps fullness right into the 90-deg forward lift bend
         (chamfer drop-off improved from `-2.62u -> >= -2.25u`) while keeping exact Rest identity (`< 5e-3u`).
      2. Softens BOTH the front V-notch (`41.5 deg -> <= 39.0 deg` on FwdLift 90 deg;
         `36.7 deg -> <= 34.5 deg` on Sitting 90 deg) AND the lateral side-hip slash
         (`<= 32.5 deg`), with gentle lower-abdominal lip cushion and zero inner-groin crush
         (`Sitting 90 min_area >= 0.28x`, `FwdLift 90 min_area >= 0.20x`).
    """
    from dataclasses import replace
    from types import SimpleNamespace
    from engine.characters.three_d.body import build_bare_anatomical_body, deform_bare_body_3d
    from engine.characters.three_d.manifold import BONE_INDEX
    from engine.characters.three_d.pose import SkeletonPose3D

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    m = b.mesh
    rp = m.rest_pose
    v0 = m.sim_verts.astype(np.float64)
    t = m.sim_tris
    r = b.body_region_id
    assert m.boundary_edges == 0 and m.non_manifold_edges == 0

    vr = deform_bare_body_3d(b, SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg, _is_character_3d=True))[0].astype(np.float64)
    assert float(np.max(np.linalg.norm(vr - v0, axis=1))) < 5e-3

    tc0 = (v0[t[:, 0]] + v0[t[:, 1]] + v0[t[:, 2]]) / 3.0
    mt = (tc0[:, 0] > 0.0) & (tc0[:, 0] < 24.0) & (tc0[:, 1] >= -52.0) & (tc0[:, 1] <= -10.0) & (~np.isin(r[t[:, 0]], [1, 2, 3, 4, 5]))
    ts = t[mt]
    em: dict[tuple[int, int], list[int]] = {}
    for li, (a, b_, c) in enumerate(ts):
        for u_, v_ in ((int(a), int(b_)), (int(b_), int(c)), (int(c), int(a))):
            em.setdefault((min(u_, v_), max(u_, v_)), []).append(li)
    areas0 = 0.5 * np.linalg.norm(np.cross(v0[t[:, 1]] - v0[t[:, 0]], v0[t[:, 2]] - v0[t[:, 0]]), axis=1)
    tri_y0 = v0[t, 1].mean(axis=1)
    hm_t = (tri_y0 > -68.0) & (tri_y0 < -18.0) & (r[t[:, 0]] != 5)
    hip_y = float(rp.bone_heads[BONE_INDEX["thigh_R"], 1])
    lr = float(rp.leg_r)
    m_slope = (v0[:, 0] > 7.5) & (v0[:, 0] < 13.0) & (v0[:, 2] > 7.8) & (v0[:, 1] > hip_y - 1.05 * lr) & (v0[:, 1] < hip_y - 0.80 * lr) & (r == 7)
    m_topth = (v0[:, 0] > 7.5) & (v0[:, 0] < 13.0) & (v0[:, 2] > 7.8) & (v0[:, 1] > hip_y - 1.90 * lr) & (v0[:, 1] < hip_y - 1.60 * lr) & (r == 7)

    for lbl, eulers, max_lat, max_front, min_chamfer, min_area in (
        ("FwdLift90", {"thigh_R": (-90, 0, 0)}, 32.5, 39.0, -2.25, 0.20),
        ("Sitting90", {"thigh_L": (-90, 0, 0), "shin_L": (90, 0, 0), "thigh_R": (-90, 0, 0), "shin_R": (90, 0, 0)}, 32.5, 34.5, -1.35, 0.28),
    ):
        p = SkeletonPose3D.identity()
        for bk, (rx, ry, rz) in eulers.items():
            p.set_bone_euler(bk, rx_deg=rx, ry_deg=ry, rz_deg=rz)
        vd = deform_bare_body_3d(b, SimpleNamespace(pose=p, config=cfg, _is_character_3d=True))[0].astype(np.float64)
        assert np.all(np.isfinite(vd)), f"{lbl}: non-finite vertices"
        fn = np.cross(vd[ts[:, 1]] - vd[ts[:, 0]], vd[ts[:, 2]] - vd[ts[:, 0]])
        fn /= np.maximum(1e-8, np.linalg.norm(fn, axis=1, keepdims=True))
        tc = (vd[ts[:, 0]] + vd[ts[:, 1]] + vd[ts[:, 2]]) / 3.0
        lat_max, front_max = 0.0, 0.0
        for (u_, v_), lis in em.items():
            if len(lis) == 2:
                f0, f1 = lis
                if float(np.dot(tc[f1] - tc[f0], fn[f0])) > 1e-3:
                    pr = 0.5 * (v0[u_] + v0[v_])
                    ang = float(np.degrees(np.arccos(np.clip(float(np.dot(fn[f0], fn[f1])), -1.0, 1.0))))
                    if pr[0] > 12.5 and -4.0 <= pr[2] <= 8.5 and ang > lat_max:
                        lat_max = ang
                    if 5.0 <= pr[0] <= 17.0 and pr[2] > 4.0 and ang > front_max:
                        front_max = ang
        areas = 0.5 * np.linalg.norm(np.cross(vd[t[:, 1]] - vd[t[:, 0]], vd[t[:, 2]] - vd[t[:, 0]]), axis=1)
        ar_min = float((areas[hm_t] / np.maximum(1e-6, areas0[hm_t])).min())
        chamfer = float(vd[m_slope, 1].max() - vd[m_topth, 1].max())
        assert lat_max <= max_lat, f"{lbl}: lateral hip slash {lat_max:.1f} deg > {max_lat:.1f} deg"
        assert front_max <= max_front, f"{lbl}: front V-notch {front_max:.1f} deg > {max_front:.1f} deg"
        assert chamfer >= min_chamfer, f"{lbl}: proximal quad chamfer {chamfer:+.2f}u < {min_chamfer:+.2f}u"
        assert ar_min >= min_area, f"{lbl}: min triangle area {ar_min:.2f}x < {min_area:.2f}x"


def test_phase133_pixar_analytic_hip_fillet() -> None:
    """
    Locks Phase 133 (Pixar Analytic Quarter-Circle Inguinal Fillet + Arc-Length Uniformization):
      1. Eliminates the pointed proximal-thigh beak (`chamfer: -1.58u -> >= -1.05u` on FwdLift 90 deg;
         `-1.20u -> >= -0.80u` on Sitting 90 deg) and lifts the collapsed V-canyon into a soft circular
         U-pocket (`fold_y >= +7.2u` above hip center vs `+5.37u` in Phase 132).
      2. Slashes BOTH the diagonal side-hip shadow slash (`31.9 -> <= 22.0 deg` on FwdLift 90 deg;
         `31.7 -> <= 23.0 deg` on Sitting 90 deg) AND the front inguinal V-notch (`37.5 -> <= 31.5 deg`
         on FwdLift 90 deg; `32.2 -> <= 24.0 deg` on Sitting 90 deg).
      3. Arc-length uniformization simultaneously IMPROVES hip crease triangle area retention
         (`FwdLift 90 min_area >= 0.25x` vs `0.206x`; `Sitting 90 min_area >= 0.28x`) while preserving
         exact Rest pose identity (`< 5e-3u`) and leaving lateral side lifts untouched.
    """
    from dataclasses import replace
    from types import SimpleNamespace
    from engine.characters.three_d.body import build_bare_anatomical_body, deform_bare_body_3d
    from engine.characters.three_d.manifold import BONE_INDEX
    from engine.characters.three_d.pose import SkeletonPose3D

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    m = b.mesh
    rp = m.rest_pose
    v0 = m.sim_verts.astype(np.float64)
    t = m.sim_tris
    r = b.body_region_id
    assert m.boundary_edges == 0 and m.non_manifold_edges == 0

    vr = deform_bare_body_3d(b, SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg, _is_character_3d=True))[0].astype(np.float64)
    assert float(np.max(np.linalg.norm(vr - v0, axis=1))) < 5e-3

    tc0 = (v0[t[:, 0]] + v0[t[:, 1]] + v0[t[:, 2]]) / 3.0
    mt = (tc0[:, 0] > 0.0) & (tc0[:, 0] < 24.0) & (tc0[:, 1] >= -52.0) & (tc0[:, 1] <= -10.0) & (~np.isin(r[t[:, 0]], [1, 2, 3, 4, 5]))
    ts = t[mt]
    em: dict[tuple[int, int], list[int]] = {}
    for li, (a, b_, c) in enumerate(ts):
        for u_, v_ in ((int(a), int(b_)), (int(b_), int(c)), (int(c), int(a))):
            em.setdefault((min(u_, v_), max(u_, v_)), []).append(li)
    areas0 = 0.5 * np.linalg.norm(np.cross(v0[t[:, 1]] - v0[t[:, 0]], v0[t[:, 2]] - v0[t[:, 0]]), axis=1)
    tri_y0 = v0[t, 1].mean(axis=1)
    hm_t = (tri_y0 > -68.0) & (tri_y0 < -18.0) & (r[t[:, 0]] != 5)
    hip_y = float(rp.bone_heads[BONE_INDEX["thigh_R"], 1])
    hx = float(rp.bone_heads[BONE_INDEX["thigh_R"], 0])
    lr = float(rp.leg_r)
    m_slope = (v0[:, 0] > 7.5) & (v0[:, 0] < 13.0) & (v0[:, 2] > 7.8) & (v0[:, 1] > hip_y - 1.05 * lr) & (v0[:, 1] < hip_y - 0.80 * lr) & (r == 7)
    m_topth = (v0[:, 0] > 7.5) & (v0[:, 0] < 13.0) & (v0[:, 2] > 7.8) & (v0[:, 1] > hip_y - 1.90 * lr) & (v0[:, 1] < hip_y - 1.60 * lr) & (r == 7)
    m_col = (~np.isin(r, (1, 2, 3, 4, 5))) & (np.abs(v0[:, 0] - hx) < 0.25 * lr) & (v0[:, 2] > 0.70 * lr) & ((hip_y - v0[:, 1]) > 0.05 * lr) & ((hip_y - v0[:, 1]) < 1.35 * lr)

    for lbl, eulers, max_lat, max_front, min_chamf, min_fold_y, min_area in (
        ("FwdLift90", {"thigh_R": (-90, 0, 0)}, 22.0, 31.5, -1.05, 7.20, 0.25),
        ("Sitting90", {"thigh_L": (-90, 0, 0), "shin_L": (90, 0, 0), "thigh_R": (-90, 0, 0), "shin_R": (90, 0, 0)}, 23.0, 24.0, -0.80, 7.00, 0.28),
    ):
        p = SkeletonPose3D.identity()
        for bk, (rx, ry, rz) in eulers.items():
            p.set_bone_euler(bk, rx_deg=rx, ry_deg=ry, rz_deg=rz)
        vd = deform_bare_body_3d(b, SimpleNamespace(pose=p, config=cfg, _is_character_3d=True))[0].astype(np.float64)
        assert np.all(np.isfinite(vd)), f"{lbl}: non-finite vertices"
        fn = np.cross(vd[ts[:, 1]] - vd[ts[:, 0]], vd[ts[:, 2]] - vd[ts[:, 0]])
        fn /= np.maximum(1e-8, np.linalg.norm(fn, axis=1, keepdims=True))
        tc = (vd[ts[:, 0]] + vd[ts[:, 1]] + vd[ts[:, 2]]) / 3.0
        lat_max, front_max = 0.0, 0.0
        for (u_, v_), lis in em.items():
            if len(lis) == 2:
                f0, f1 = lis
                if float(np.dot(tc[f1] - tc[f0], fn[f0])) > 1e-3:
                    pr = 0.5 * (v0[u_] + v0[v_])
                    ang = float(np.degrees(np.arccos(np.clip(float(np.dot(fn[f0], fn[f1])), -1.0, 1.0))))
                    if pr[0] > 12.5 and -4.0 <= pr[2] <= 8.5 and ang > lat_max:
                        lat_max = ang
                    if 5.0 <= pr[0] <= 17.0 and pr[2] > 4.0 and ang > front_max:
                        front_max = ang
        areas = 0.5 * np.linalg.norm(np.cross(vd[t[:, 1]] - vd[t[:, 0]], vd[t[:, 2]] - vd[t[:, 0]]), axis=1)
        ar_min = float((areas[hm_t] / np.maximum(1e-6, areas0[hm_t])).min())
        chamfer = float(vd[m_slope, 1].max() - vd[m_topth, 1].max())
        fold_y = float((vd[m_col, 1] - hip_y).min())
        assert lat_max <= max_lat, f"{lbl}: lateral hip slash {lat_max:.1f} deg > {max_lat:.1f} deg"
        assert front_max <= max_front, f"{lbl}: front V-notch {front_max:.1f} deg > {max_front:.1f} deg"
        assert chamfer >= min_chamf, f"{lbl}: proximal quad chamfer {chamfer:+.2f}u < {min_chamf:+.2f}u"
        assert fold_y >= min_fold_y, f"{lbl}: hip fold valley too deep {fold_y:+.2f}u < {min_fold_y:+.2f}u"
        assert ar_min >= min_area, f"{lbl}: min triangle area {ar_min:.3f}x < {min_area:.2f}x"
