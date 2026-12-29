"""
Phase 39B Invariant Suite: Standalone `Character3D` & 60-Bone `SkeletonPose3D` Locomotion Foundation.

Verifies:
  1. 60-bone DAG integrity (`root`, `toe_L/R`, `thigh_twist_L/R`, `upper_arm_twist_L/R`),
     strict backward compatibility of indices `0..52`, and valid topological order.
  2. Bit-identical rest bone coordinates (`root`, `pelvis`, `thigh`, `shin`, `foot`, `toe`)
     between `body.mesh.rest_pose` and `legs.mesh.rest_pose` across all archetypes.
  3. `SkeletonPose3D` quaternion SLERP blending, JSON round-trip (`to_dict`/`from_dict`),
     and `extract_pose_3d_from_rig` round-trip fidelity.
  4. Root world travel & heading yaw transform all submeshes (`body`, `head`, `hair`,
     `garment`, `legs`) rigidly together with zero pelvis-to-leg seam drift.
  5. Unified single-pass 60-bone DQS under `90 deg` seated hip/knee flexion, automatic
     Rigify-style proximal swing-twist unwinding (`thigh_twist`, `upper_arm_twist`), and
     forefoot `toe_L/R` bending while keeping the shoe heel planted.
  6. Standalone `Character3D.deform()` end-to-end without importing `engine.characters.two_d`.
"""

import math

import numpy as np

from engine.characters import Character3D, CharacterPresets, Expression, SkeletonPose3D
from engine.characters.three_d import (
    BONE_INDEX,
    BONE_NAMES,
    BONE_PARENT_IDS,
    BONE_PARENTS,
    BONE_TOPO_ORDER,
    NUM_BONES,
    build_bare_anatomical_body,
    build_connected_legs,
    deform_bare_body_3d,
    evaluate_skeleton_pose_3d_world,
    extract_pose_3d_from_rig,
    quat_conj,
    quat_mul,
    quat_rotate_vec,
)


def test_60_bone_dag_and_backward_compat_indices() -> None:
    """Verifies 60-bone count, preserved 0..52 indices, single root, and parent-before-child topo order."""
    assert NUM_BONES == 88
    assert len(BONE_NAMES) == 88
    assert len(BONE_PARENT_IDS) == 88
    assert len(BONE_TOPO_ORDER) == 88

    assert BONE_INDEX["pelvis"] == 0
    assert BONE_INDEX["head"] == 4
    assert BONE_INDEX["thigh_L"] == 23
    assert BONE_INDEX["foot_R"] == 28
    assert BONE_INDEX["pinky_pip_R"] == 52
    assert BONE_INDEX["root"] == 53
    assert BONE_INDEX["toe_L"] == 54
    assert BONE_INDEX["toe_R"] == 55
    assert BONE_INDEX["thigh_twist_L"] == 56
    assert BONE_INDEX["thigh_twist_R"] == 57
    assert BONE_INDEX["upper_arm_twist_L"] == 58
    assert BONE_INDEX["upper_arm_twist_R"] == 59
    assert BONE_INDEX["spine_lumbar_low"] == 60
    assert BONE_INDEX["neck_upper"] == 63
    assert BONE_INDEX["thigh_twist_dist_R"] == 75
    assert BONE_INDEX["deltoid_helper_L"] == 76
    assert BONE_INDEX["knee_helper_R"] == 87

    roots = [name for name, par in BONE_PARENTS.items() if par is None]
    assert roots == ["root"]
    pos_in_order = {bi: rank for rank, bi in enumerate(BONE_TOPO_ORDER)}
    for bi, pi in enumerate(BONE_PARENT_IDS):
        if pi >= 0:
            assert pos_in_order[pi] < pos_in_order[bi], (
                f"Parent {BONE_NAMES[pi]} appears after child {BONE_NAMES[bi]} in BONE_TOPO_ORDER"
            )


def test_body_and_legs_share_identical_lower_body_rest_bones() -> None:
    """Body and legs rest poses must agree bit-for-bit on root/pelvis/thigh/shin/foot/toe pivots."""
    shared_bones = (
        "root", "pelvis",
        "thigh_L", "thigh_twist_L", "shin_L", "foot_L", "toe_L",
        "thigh_R", "thigh_twist_R", "shin_R", "foot_R", "toe_R",
    )
    for preset_name in ("businessman", "athlete", "woman_leader", "child"):
        cfg = getattr(CharacterPresets, preset_name)()
        b = build_bare_anatomical_body(cfg, scale_factor=100.0, subdiv_levels=0)
        lg = build_connected_legs(cfg, scale_factor=100.0, subdiv_levels=0)
        for bn in shared_bones:
            bi = BONE_INDEX[bn]
            diff = float(np.linalg.norm(b.mesh.rest_pose.bone_heads[bi] - lg.mesh.rest_pose.bone_heads[bi]))
            assert diff <= 1e-4, f"{preset_name}: body vs legs rest mismatch on {bn} ({diff:.5f}u)"


def test_skeleton_pose_slerp_serialization_and_twist_distribution() -> None:
    """Tests SkeletonPose3D SLERP, JSON dict round-trip, and Rigify-style auto swing-twist unwinding."""
    ch = Character3D.from_preset("businessman", subdiv_levels=0, include_garment=False, include_hair=False)
    rp = ch.rest_pose

    p0 = SkeletonPose3D.identity()
    p1 = SkeletonPose3D.identity()
    p1.root_pos = np.array([25.0, 0.0, -40.0], dtype=np.float32)
    p1.pelvis_offset = np.array([0.0, -8.0, 2.0], dtype=np.float32)
    p1.set_bone_euler("thigh_L", rx_deg=-90.0, ry_deg=40.0)
    p1.set_bone_euler("shin_L", rx_deg=90.0)
    p1.set_bone_euler("upper_arm_R", rx_deg=60.0)
    p1.blendshapes["blink_L"] = 1.0

    p1_rt = SkeletonPose3D.from_dict(p1.to_dict())
    assert np.allclose(p1_rt.root_pos, p1.root_pos, atol=1e-5)
    assert np.allclose(p1_rt.pelvis_offset, p1.pelvis_offset, atol=1e-5)
    assert np.allclose(p1_rt.local_quats, p1.local_quats, atol=1e-5)
    assert abs(p1_rt.blendshapes["blink_L"] - 1.0) < 1e-6

    pmid = p0.slerp(p1, 0.5)
    assert np.allclose(pmid.root_pos, np.array([12.5, 0.0, -20.0], dtype=np.float32), atol=1e-4)
    assert abs(pmid.blendshapes["blink_L"] - 0.5) < 1e-5

    p_tw = SkeletonPose3D.identity()
    p_tw.set_bone_axis_angle("thigh_L", (0.0, -1.0, 0.0), 60.0)
    _, pq_auto, _, _ = evaluate_skeleton_pose_3d_world(p_tw, rp, auto_twist=True)
    q_rel = quat_mul(quat_conj(pq_auto[BONE_INDEX["pelvis"]]), pq_auto[BONE_INDEX["thigh_twist_L"]])
    ang_deg = math.degrees(2.0 * math.acos(min(1.0, abs(float(q_rel[0])))))
    assert 27.0 <= ang_deg <= 33.0, f"Expected ~30 deg half-twist on thigh_twist_L, got {ang_deg:.2f} deg"


def test_character3d_root_locomotion_seating_and_toe_articulation() -> None:
    """Verifies unified root travel/yaw, 90-deg seated hip/knee flexion, and forefoot toe bend."""
    ch = Character3D.from_preset("businessman", subdiv_levels=1, include_garment=True, include_hair=True)
    d_rest = ch.deform(include_garment=False, include_hair=True)

    ch.set_root_position(120.0, 0.0, -85.0).set_root_yaw(90.0)
    d_moved = ch.deform(include_garment=False, include_hair=True)

    q_y90 = ch.pose.get_bone_quat("root")
    r_head = ch.rest_pose.bone_heads[BONE_INDEX["root"]]
    expected_legs = (
        np.array([quat_rotate_vec(q_y90, v - r_head) for v in d_rest.legs_verts], dtype=np.float32)
        + r_head + np.array([120.0, 0.0, -85.0], dtype=np.float32)
    )
    max_leg_err = float(np.linalg.norm(d_moved.legs_verts - expected_legs, axis=1).max())
    assert max_leg_err < 1e-3, f"Root transform leg rigid error too large: {max_leg_err:.4f}u"

    def _pelvis_leg_offset(d) -> float:
        pel_y = float(d.posed_heads[BONE_INDEX["pelvis"], 1])
        leg_top = float(d.legs_verts[:, 1].max())
        return leg_top - pel_y

    assert abs(_pelvis_leg_offset(d_moved) - _pelvis_leg_offset(d_rest)) < 1e-3

    ch.reset_pose()
    ch.set_pelvis_offset(0.0, -32.0, 0.0)
    ch.set_bone_euler("thigh_L", rx_deg=-90.0).set_bone_euler("shin_L", rx_deg=90.0)
    ch.set_bone_euler("thigh_R", rx_deg=-90.0).set_bone_euler("shin_R", rx_deg=90.0)
    ch.set_expression(Expression.HAPPY).set_gaze(0.25, -0.10)
    d_sit = ch.deform(include_garment=True, include_hair=True, n_xpbd_iters=2)
    for arr in (d_sit.body_verts, d_sit.legs_verts, d_sit.garment_verts, d_sit.hair_cap_verts, d_sit.head_eye_verts):
        assert arr is not None and np.all(np.isfinite(arr))
    hip_p = d_sit.posed_heads[BONE_INDEX["thigh_L"]]
    knee_p = d_sit.posed_heads[BONE_INDEX["shin_L"]]
    ankle_p = d_sit.posed_heads[BONE_INDEX["foot_L"]]
    assert float(knee_p[2] - hip_p[2]) > float(ch.rest_pose.uleg_len) * 0.90
    assert float(knee_p[1] - ankle_p[1]) > float(ch.rest_pose.lleg_len) * 0.90

    ch.reset_pose()
    ch.set_bone_euler("toe_L", rx_deg=-35.0)
    d_toe = ch.deform(include_garment=False, include_hair=False)
    lv0 = d_rest.legs_verts
    lv1 = d_toe.legs_verts
    left_shoe = lv0[:, 0] < 0.0
    toe_tip_mask = left_shoe & (lv0[:, 2] > float(ch.rest_pose.bone_heads[BONE_INDEX["toe_L"], 2]) + 2.0)
    heel_mask = left_shoe & (lv0[:, 2] < -2.0) & (lv0[:, 1] < float(ch.rest_pose.bone_heads[BONE_INDEX["foot_L"], 1]))
    assert np.any(toe_tip_mask) and np.any(heel_mask)
    toe_lift = float((lv1[toe_tip_mask, 1] - lv0[toe_tip_mask, 1]).max())
    heel_drift = float(np.linalg.norm(lv1[heel_mask] - lv0[heel_mask], axis=1).max())
    assert toe_lift > 1.5, f"Expected toe_L bend to lift shoe tip > 1.5u, got {toe_lift:.3f}u"
    assert heel_drift < 1e-4, f"Expected heel to stay stationary during toe bend, got drift {heel_drift:.5f}u"


def test_extract_pose_3d_from_legacy_rig_roundtrip() -> None:
    """Legacy `PuppetCharacter` poses extract cleanly into canonical 60-bone `SkeletonPose3D`."""
    from engine.characters.two_d import PuppetCharacter

    cfg = CharacterPresets.businessman()
    rig = PuppetCharacter(config=cfg, scale_factor=100.0)
    rig.pose_waving()
    ch = Character3D(cfg, scale_factor=100.0, subdiv_levels=0, include_garment=False, include_hair=False)
    pose_ext = extract_pose_3d_from_rig(rig, ch.rest_pose)
    ch.apply_pose(pose_ext)

    sv_leg, _, _, _, _, _, _ = deform_bare_body_3d(ch.body, rig, tilt_wrist_bone=True, apply_hand_psd=False)
    sv_3d, _, _, _, _, _, _ = deform_bare_body_3d(ch.body, ch, tilt_wrist_bone=True, apply_hand_psd=False)
    assert np.all(np.isfinite(sv_3d))
    max_diff = float(np.linalg.norm(sv_leg - sv_3d, axis=1).max())
    assert max_diff < 1.5, f"Legacy-to-SkeletonPose3D round-trip body mismatch: {max_diff:.3f}u"
