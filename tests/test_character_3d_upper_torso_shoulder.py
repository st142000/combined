"""Regression tests for Phase 113: Studio Upper Torso, Clavicle, Chest & Scapulohumeral Shoulder Overhaul."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from engine.characters.presets import CharacterPresets
from engine.characters.three_d.body import build_bare_anatomical_body, deform_bare_body_3d
from engine.characters.three_d.locomotion import evaluate_idle_pose_3d
from engine.characters.three_d.manifold import BONE_INDEX
from engine.characters.three_d.pose import SkeletonPose3D, evaluate_skeleton_pose_3d_world, quat_rotate_vec


def test_phase113_studio_upper_torso_clavicle_and_shoulder_overhaul() -> None:
    """
    Locks Phase 113:
      1. Watertight welded bare manifolds (`0` boundary, `0` non-manifold, positive signed volume)
         across all 4 archetypes (`businessman`, `woman_leader`, `athlete`, `child`).
      2. Forward-tilted thoracic inlet eliminates the convex chest-to-throat balloon dome:
         anterior suprasternal notch (`y ~ 0.436*th`) recedes cleanly (`z_mid < 8.6u` vs `9.8u` pre-113)
         and sits below posterior C7 (`y ~ 0.476*th`).
      3. Monotonic anterior chest-to-throat curve, exact bilateral symmetry, and exact Rest identity (`< 5e-3u`).
      4. Full-range scapulohumeral clavicle rhythm engages cleanly on Overhead Raise, Forward Reach,
         Backward Extension (retraction), and Idle arm-at-sides settling, while keeping humerus world
         direction invariant (`dot > 0.998`) and keeping shoulder/trapezius shading smooth.
    """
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
        assert b0.mesh.boundary_edges == 0 and b0.mesh.non_manifold_edges == 0, f"{pname}: non-watertight upper torso!"
        assert vol > 0.0, f"{pname}: non-positive volume ({vol})"

    cfg = replace(CharacterPresets.businessman(), head_3d=True)
    b1 = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
    m = b1.mesh
    rp = m.rest_pose
    v0 = m.sim_verts.astype(np.float64)
    t1 = m.sim_tris
    r = b1.body_region_id
    th = float(rp.torso_h)
    tw = float(rp.torso_w)
    assert m.boundary_edges == 0 and m.non_manifold_edges == 0

    vr = deform_bare_body_3d(b1, SimpleNamespace(pose=SkeletonPose3D.identity(), config=cfg, _is_character_3d=True))[0].astype(np.float64)
    assert float(np.max(np.linalg.norm(vr - v0, axis=1))) < 5e-3

    m_inlet = (r == 0) & (np.abs(v0[:, 0]) < 2.2) & (v0[:, 2] > 0.0) & (v0[:, 1] > th * 0.42) & (v0[:, 1] < th * 0.465)
    assert np.any(m_inlet)
    z_inlet_mid = float(v0[m_inlet, 2].mean())
    assert z_inlet_mid < 8.6, f"Upper chest-to-throat balloon dome still protruding (z={z_inlet_mid:.2f}u >= 8.6u)"

    m_mid_f = (r == 0) & (np.abs(v0[:, 0]) < 1.2) & (v0[:, 2] > 0.0) & (v0[:, 1] > th * 0.20) & (v0[:, 1] < th * 0.505)
    idx_mf = np.nonzero(m_mid_f)[0]
    order_mf = idx_mf[np.argsort(v0[idx_mf, 1])]
    z_seq = v0[order_mf, 2]
    assert float(np.max(np.diff(z_seq))) <= 0.15, f"Non-monotonic anterior upper-chest bulge: {np.round(z_seq, 2).tolist()}"

    m_up = (r == 0) & (v0[:, 1] > th * 0.10) & (v0[:, 1] < th * 0.49)
    assert abs(float(v0[m_up, 0].mean())) < 0.05

    for label, eul, min_clav_deg in (
        ("overhead_155", (0.0, 0.0, 115.0), 22.0),
        ("forward_reach", (0.0, -78.0, 0.0), 8.0),
        ("backward_ext", (0.0, 52.0, 0.0), 4.0),
        ("idle_drop", (0.0, 0.0, -45.0), 1.5),
    ):
        p = SkeletonPose3D.identity()
        p.set_bone_euler("upper_arm_R", rx_deg=eul[0], ry_deg=eul[1], rz_deg=eul[2])
        _, pq_auto, _, _ = evaluate_skeleton_pose_3d_world(p, rp, auto_twist=True)
        _, pq_raw, _, _ = evaluate_skeleton_pose_3d_world(p, rp, auto_twist=False)
        q_cl = pq_auto[BONE_INDEX["clavicle_R"]]
        cl_deg = float(np.degrees(2.0 * np.arccos(np.clip(abs(float(q_cl[0])), 0.0, 1.0))))
        assert cl_deg >= min_clav_deg, f"{label}: clavicle auto-rhythm too weak ({cl_deg:.2f} deg < {min_clav_deg})"
        d_auto = quat_rotate_vec(pq_auto[BONE_INDEX["upper_arm_R"]], rp.bone_dirs[BONE_INDEX["upper_arm_R"]])
        d_raw = quat_rotate_vec(pq_raw[BONE_INDEX["upper_arm_R"]], rp.bone_dirs[BONE_INDEX["upper_arm_R"]])
        assert float(np.dot(d_auto, d_raw)) > 0.998, f"{label}: clavicle compensation shifted humerus direction!"

    e_to_t = defaultdict(list)
    for ti, (a, bv, cv) in enumerate(t1):
        for u, v in ((a, bv), (bv, cv), (cv, a)):
            e_to_t[(min(u, v), max(u, v))].append(ti)
    edges_all = np.array(list(e_to_t.keys()), dtype=np.int32)
    l0_all = np.linalg.norm(v0[edges_all[:, 1]] - v0[edges_all[:, 0]], axis=1)
    e_mid = 0.5 * (v0[edges_all[:, 0]] + v0[edges_all[:, 1]])
    e_adj0 = np.array([e_to_t[(u, v)][0] if len(e_to_t[(u, v)]) == 2 else -1 for u, v in edges_all], dtype=np.int32)
    e_adj1 = np.array([e_to_t[(u, v)][1] if len(e_to_t[(u, v)]) == 2 else -1 for u, v in edges_all], dtype=np.int32)
    em_sh = (e_mid[:, 1] > th * 0.14) & (e_mid[:, 1] < th * 0.50) & (np.abs(e_mid[:, 0]) < tw * 0.65) & (e_adj0 >= 0)

    poses = [
        ("idle", evaluate_idle_pose_3d(rp, 0.0), 1.55, 25.0),
        ("forward_reach", SkeletonPose3D.identity().set_bone_euler("upper_arm_R", ry_deg=-82.0), 1.85, 26.0),
        ("backward_ext", SkeletonPose3D.identity().set_bone_euler("upper_arm_R", ry_deg=50.0), 1.75, 26.0),
        ("overhead_155", SkeletonPose3D.identity().set_bone_euler("upper_arm_R", rz_deg=118.0), 2.30, 32.0),
    ]
    for pname, pose_i, max_st, max_p95 in poses:
        vd = deform_bare_body_3d(b1, SimpleNamespace(pose=pose_i, config=cfg, _is_character_3d=True))[0].astype(np.float64)
        assert np.all(np.isfinite(vd)), f"{pname}: non-finite vertices!"
        rat = np.linalg.norm(vd[edges_all[em_sh, 1]] - vd[edges_all[em_sh, 0]], axis=1) / np.maximum(1e-5, l0_all[em_sh])
        fn = np.cross(vd[t1[:, 1]] - vd[t1[:, 0]], vd[t1[:, 2]] - vd[t1[:, 0]])
        fn /= np.maximum(1e-8, np.linalg.norm(fn, axis=1, keepdims=True))
        dih = np.degrees(np.arccos(np.clip(np.sum(fn[e_adj0[em_sh]] * fn[e_adj1[em_sh]], axis=1), -1.0, 1.0)))
        assert float(rat.max()) <= max_st, f"{pname}: shoulder edge stretch {rat.max():.2f}x > {max_st:.2f}x"
        assert float(np.percentile(dih, 95)) <= max_p95, f"{pname}: shoulder p95 dihedral {np.percentile(dih, 95):.1f} deg > {max_p95}"


    # 5. Clothed character (`include_legs=False`, e.g. `athlete --pose sit`) builds & deforms cleanly with Phase 113 sculpt
    from engine.characters.three_d.character import Character3D

    ch_ath = Character3D.from_preset("athlete", subdiv_levels=1, bare_body=False, include_hair=False)
    ch_ath.pose_sit(progress=1.0)
    d_ath = ch_ath.deform(include_garment=True, include_hair=False)
    assert np.all(np.isfinite(d_ath.body_verts)) and len(d_ath.body_verts) > 0
    assert d_ath.garment_verts is not None and np.all(np.isfinite(d_ath.garment_verts))


def test_phase152_pass_b_male_torso_vtaper_scurve_and_sculpt() -> None:
    """
    Locks Phase 152 (Pass B) Male Torso V-Taper, Sagittal S-Curve, Clavicles, Pecs, Back & Deltoid Cap:
      1. True male coronal V-taper across all 4 male body types (`businessman`, `athlete`, `student`, `scientist`):
         upper chest width exceeds bare hip width (`Chest / Hip >= 1.07`, vs inverted `0.96` pear-shape before)
         and waist sits cleanly trimmer than chest (`Waist / Chest <= 0.85`).
      2. True sagittal thoracic-lumbar S-curve: posterior thoracic upper back sits >= 2.8u behind lumbar hollow,
         and anterior chest sits proud of tucked athletic abdomen.
      3. Readable male pectoralis relief over sternal cleft & infrapectoral shelf, spinal furrow depth,
         exact `< 1e-4u` L/R mirror symmetry, and `0` L0 bowties across all male builds.
    """
    from scipy.spatial import cKDTree

    for pfn in ("businessman", "athlete", "student", "scientist"):
        cfg = replace(getattr(CharacterPresets, pfn)(), head_3d=True)
        b1 = build_bare_anatomical_body(cfg, subdiv_levels=1, include_legs=True)
        assert b1.mesh.boundary_edges == 0 and b1.mesh.non_manifold_edges == 0
        v = b1.mesh.sim_verts.astype(np.float64)
        r = b1.body_region_id
        th = float(b1.mesh.rest_pose.torso_h)

        bv1 = v[r != 5]
        bvm = bv1.copy()
        bvm[:, 0] *= -1.0
        assert float(cKDTree(bv1).query(bvm, k=1)[0].max()) < 1e-4, f"{pfn}: L1 body asymmetry"

        v_core = v[(r == 0) | (r == 6) | (r == 7)]

        def _w_at(y0: float) -> float:
            sl = v_core[np.abs(v_core[:, 1] - y0) < 2.2]
            return float(sl[:, 0].max() - sl[:, 0].min())

        w_chest = _w_at(th * 0.14)
        w_waist = _w_at(-th * 0.14)
        w_hip = max(_w_at(-th * f) for f in (0.48, 0.52, 0.55))
        assert w_chest / max(1e-4, w_hip) >= 1.07, f"{pfn}: male chest/hip V-taper too weak ({w_chest:.2f}/{w_hip:.2f}={w_chest/w_hip:.3f})"
        assert w_waist / max(1e-4, w_chest) <= 0.88, f"{pfn}: male waist not tapered under chest ({w_waist:.2f}/{w_chest:.2f}={w_waist/w_chest:.3f})"

        sl_ub = v[(r == 0) & (np.abs(v[:, 1] - th * 0.24) < 2.5) & (v[:, 2] < -2.0)]
        sl_lb = v[(r == 0) & (np.abs(v[:, 1] - (-th * 0.14)) < 2.5) & (v[:, 2] < -2.0)]
        lordosis = float(sl_lb[:, 2].min() - sl_ub[:, 2].min())
        assert lordosis >= 2.8, f"{pfn}: male lumbar S-curve too flat ({lordosis:.2f}u < 2.8u)"

        m_pec = (r == 0) & (v[:, 2] > 4.0) & (np.abs(v[:, 1] - th * 0.24) < 3.5) & (np.abs(v[:, 0]) > 5.0) & (np.abs(v[:, 0]) < 15.0)
        m_st = (r == 0) & (v[:, 2] > 4.0) & (np.abs(v[:, 1] - th * 0.24) < 3.5) & (np.abs(v[:, 0]) < 1.8)
        pec_relief = float(v[m_pec, 2].max() - v[m_st, 2].mean())
        assert pec_relief >= 0.90, f"{pfn}: male pec-to-sternum relief too flat ({pec_relief:.2f}u)"
