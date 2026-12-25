"""
Phase 41 Invariant Suite: Rigify / Mixamo / BVH `MotionClip3D` Importer, Retargeter & Player.

Verifies:
  1. Bone-name mapping across Rigify (`DEF-*`), Mixamo (`mixamorig:*`), and canonical 60-bone names.
  2. Procedural walk bake -> `MotionClip3D` -> JSON & NPZ disk round-trip (`< 1e-5` error)
     + smooth SLERP midpoint sampling.
  3. Cross-archetype retargeting (`businessman` walk clip replayed onto `child`, `athlete`,
     and `woman_leader`): exact leg-length-proportional root travel AND floor-locked IK
     (`abs(min_y - sole_y) < 0.45u` with zero floating or floor sinking).
  4. Pure-Python BVH parser (`parse_bvh`, `load_bvh`) on a Mixamo T-pose humanoid BVH
     (`mixamorig:` names, `ZXY` rotation order):
       - Automatic physical `+X`/`-X` side reconciliation.
       - Exact T-pose -> canonical 28-deg A-pose arm rest-offset compensation (a T-pose arm
         lowered `-75 deg` lands cleanly at `-75 deg` below horizontal on our A-pose rig!).
       - Root travel & vertical pelvis bob extraction.
  5. Blender Rigify `DEF-*` offline baker (`tools/export_rigify_clip.py` ->
     `MotionClip3D.from_rigify_dict`): exact proper `SO(3)` Z-up -> Y-up conversion for
     forward walking root motion, heading yaw, and facial blendshapes.
  6. `LocomotionController.play_clip` smooth SLERP crossfade (`idle -> clip`) and
     `Character3D.play_clip(...).deform()` end-to-end.
"""

import json
import math
from pathlib import Path
import tempfile

import numpy as np

from engine.characters import (
    Character3D,
    LocomotionController,
    MotionClip3D,
    WalkCycleConfig,
)
from engine.characters.three_d import (
    BONE_INDEX,
    compute_foot_contact_metrics,
    evaluate_skeleton_pose_3d_world,
    evaluate_walk_cycle,
    load_bvh,
    quat_rotate_vec,
    resolve_canonical_bone_name,
)
from tools.export_rigify_clip import build_rigify_bake_payload, rotmat_3x3_to_quat_wxyz


def test_bone_name_resolution_rigify_and_mixamo() -> None:
    """Verifies canonical, Rigify `DEF-*`, and Mixamo `mixamorig:*` bone mapping + L/R swap."""
    assert resolve_canonical_bone_name("DEF-spine") == "pelvis"
    assert resolve_canonical_bone_name("DEF-spine.003") == "spine_chest"
    assert resolve_canonical_bone_name("DEF-spine.006") == "head"
    assert resolve_canonical_bone_name("DEF-upper_arm.L") == "upper_arm_L"
    assert resolve_canonical_bone_name("DEF-upper_arm.L", swap_lr=True) == "upper_arm_R"
    assert resolve_canonical_bone_name("DEF-thigh.R.001", swap_lr=True) == "thigh_twist_L"
    assert resolve_canonical_bone_name("DEF-f_index.02.L") == "index_pip_L"
    assert resolve_canonical_bone_name("mixamorig:Hips") == "pelvis"
    assert resolve_canonical_bone_name("mixamorig:LeftUpLeg", swap_lr=True) == "thigh_R"
    assert resolve_canonical_bone_name("mixamorig:RightToeBase", swap_lr=True) == "toe_L"
    assert resolve_canonical_bone_name("mixamorig:LeftHandThumb1") == "thumb_cmc_L"


def test_bake_save_load_json_and_npz_roundtrip() -> None:
    """Bakes a procedural walk cycle into MotionClip3D and verifies JSON & NPZ exact round-trip."""
    ch = Character3D.from_preset("businessman", subdiv_levels=0, include_garment=False, include_hair=False)
    rp = ch.rest_pose
    cfg = WalkCycleConfig(gait="walk", apply_root_motion=True)

    clip = ch.bake_clip(
        lambda t: evaluate_walk_cycle(rp, t * 1.0, cfg, is_dress=True),
        duration_s=1.0,
        fps=20.0,
        name="walk_test",
    )
    assert clip.num_frames == 21
    assert abs(clip.duration_s - 1.0) < 1e-5
    assert clip.foot_contacts is not None and clip.foot_contacts.shape == (21, 2)
    assert float(clip.foot_contacts.max()) > 0.8

    with tempfile.TemporaryDirectory() as tmp:
        p_json = Path(tmp) / "walk.json"
        p_npz = Path(tmp) / "walk.npz"
        clip.save(p_json)
        clip.save(p_npz)

        c_json = MotionClip3D.load(p_json)
        c_npz = MotionClip3D.load(p_npz)
        for c_rt in (c_json, c_npz):
            assert c_rt.num_frames == clip.num_frames
            assert abs(c_rt.fps - clip.fps) < 1e-5
            assert np.allclose(c_rt.local_quats, clip.local_quats, atol=1e-5)
            assert np.allclose(c_rt.root_positions, clip.root_positions, atol=1e-5)
            assert np.allclose(c_rt.pelvis_offsets, clip.pelvis_offsets, atol=1e-5)
            assert c_rt.foot_contacts is not None
            assert np.allclose(c_rt.foot_contacts, clip.foot_contacts, atol=1e-5)

    p_mid = clip.sample(0.225, loop=True)
    assert np.all(np.isfinite(p_mid.local_quats))
    assert float(p_mid.root_pos[2]) > 5.0


def test_cross_archetype_retargeting_scales_travel_and_locks_floor() -> None:
    """Walk clip authored on adult businessman replays cleanly onto child, athlete, and woman_leader."""
    src_ch = Character3D.from_preset("businessman", subdiv_levels=0, include_garment=False, include_hair=False)
    src_leg = float(src_ch.rest_pose.uleg_len + src_ch.rest_pose.lleg_len)
    cfg = WalkCycleConfig(gait="walk", apply_root_motion=True)
    clip = src_ch.bake_clip(
        lambda t: evaluate_walk_cycle(src_ch.rest_pose, t, cfg, is_dress=True),
        duration_s=1.0,
        fps=20.0,
        name="adult_walk",
    )
    src_travel_z = float(clip.root_positions[-1, 2])
    assert src_travel_z > 40.0

    for preset_name in ("child", "athlete", "woman_leader"):
        tgt = Character3D.from_preset(preset_name, subdiv_levels=0, include_garment=False, include_hair=False)
        tgt_leg = float(tgt.rest_pose.uleg_len + tgt.rest_pose.lleg_len)
        fm = compute_foot_contact_metrics(tgt.rest_pose, is_dress=tgt._is_dress_shoe())

        p_end = clip.sample_retargeted(1.0, tgt.rest_pose, lock_feet_to_floor=False)
        expected_z = src_travel_z * (tgt_leg / src_leg)
        assert abs(float(p_end.root_pos[2]) - expected_z) < 1e-2, (
            f"{preset_name}: retargeted travel {p_end.root_pos[2]:.2f} != {expected_z:.2f}"
        )

        for t_s in (0.0, 0.25, 0.50, 0.75):
            tgt.play_clip(clip, t_s, loop=True, retarget=True, lock_feet_to_floor=True)
            d = tgt.deform(include_garment=False, include_hair=False)
            assert np.all(np.isfinite(d.body_verts)) and np.all(np.isfinite(d.legs_verts))
            min_y = float(d.legs_verts[:, 1].min())
            assert abs(min_y - fm.sole_y) < 0.45, (
                f"{preset_name}@{t_s}: retargeted floor mismatch min_y={min_y:.2f} vs sole_y={fm.sole_y:.2f}"
            )


def _make_synthetic_mixamo_tpose_bvh() -> str:
    """Builds a valid multi-joint Mixamo T-pose BVH (Y-up, +Z forward, Left at +X, Right at -X)."""
    return """HIERARCHY
ROOT mixamorig:Hips
{
    OFFSET 0.0 95.0 0.0
    CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
    JOINT mixamorig:Spine
    {
        OFFSET 0.0 15.0 0.0
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT mixamorig:Spine2
        {
            OFFSET 0.0 25.0 0.0
            CHANNELS 3 Zrotation Xrotation Yrotation
            JOINT mixamorig:Neck
            {
                OFFSET 0.0 18.0 0.0
                CHANNELS 3 Zrotation Xrotation Yrotation
                JOINT mixamorig:Head
                {
                    OFFSET 0.0 10.0 0.0
                    CHANNELS 3 Zrotation Xrotation Yrotation
                    End Site
                    {
                        OFFSET 0.0 20.0 0.0
                    }
                }
            }
            JOINT mixamorig:LeftArm
            {
                OFFSET 18.0 12.0 0.0
                CHANNELS 3 Zrotation Xrotation Yrotation
                JOINT mixamorig:LeftForeArm
                {
                    OFFSET 28.0 0.0 0.0
                    CHANNELS 3 Zrotation Xrotation Yrotation
                    JOINT mixamorig:LeftHand
                    {
                        OFFSET 26.0 0.0 0.0
                        CHANNELS 3 Zrotation Xrotation Yrotation
                        End Site
                        {
                            OFFSET 12.0 0.0 0.0
                        }
                    }
                }
            }
            JOINT mixamorig:RightArm
            {
                OFFSET -18.0 12.0 0.0
                CHANNELS 3 Zrotation Xrotation Yrotation
                JOINT mixamorig:RightForeArm
                {
                    OFFSET -28.0 0.0 0.0
                    CHANNELS 3 Zrotation Xrotation Yrotation
                    JOINT mixamorig:RightHand
                    {
                        OFFSET -26.0 0.0 0.0
                        CHANNELS 3 Zrotation Xrotation Yrotation
                        End Site
                        {
                            OFFSET -12.0 0.0 0.0
                        }
                    }
                }
            }
        }
    }
    JOINT mixamorig:LeftUpLeg
    {
        OFFSET 10.0 -5.0 0.0
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT mixamorig:LeftLeg
        {
            OFFSET 0.0 -45.0 0.0
            CHANNELS 3 Zrotation Xrotation Yrotation
            JOINT mixamorig:LeftFoot
            {
                OFFSET 0.0 -45.0 0.0
                CHANNELS 3 Zrotation Xrotation Yrotation
                End Site
                {
                    OFFSET 0.0 0.0 16.0
                }
            }
        }
    }
    JOINT mixamorig:RightUpLeg
    {
        OFFSET -10.0 -5.0 0.0
        CHANNELS 3 Zrotation Xrotation Yrotation
        JOINT mixamorig:RightLeg
        {
            OFFSET 0.0 -45.0 0.0
            CHANNELS 3 Zrotation Xrotation Yrotation
            JOINT mixamorig:RightFoot
            {
                OFFSET 0.0 -45.0 0.0
                CHANNELS 3 Zrotation Xrotation Yrotation
                End Site
                {
                    OFFSET 0.0 0.0 16.0
                }
            }
        }
    }
}
MOTION
Frames: 3
Frame Time: 0.0333333
0 95 0  0 0 0  0 0 0  0 0 0  0 0 0  0 0 0   0 0 0  0 0 0  0 0 0   0 0 0  0 0 0  0 0 0   0 0 0  0 0 0  0 0 0   0 0 0  0 0 0  0 0 0
0 95 10 0 0 0  0 0 0  0 0 0  0 0 0  0 0 0 -75 0 0  0 0 0  0 0 0   0 0 0  0 0 0  0 0 0   0 -45 0 0 0 0 0 0 0   0 0 0  0 0 0  0 0 0
0 91 20 0 0 0  0 0 0  0 0 0  0 0 0  0 0 0 -75 0 0  0 0 0  0 0 0   0 0 0  0 0 0  0 0 0   0 -45 0 0 0 0 0 0 0   0 0 0  0 0 0  0 0 0
"""


def test_bvh_mixamo_parser_and_tpose_to_apose_compensation() -> None:
    """Verifies BVH parsing, physical +X side auto-mapping, and T-pose -> A-pose arm compensation."""
    ch = Character3D.from_preset("businessman", subdiv_levels=0, include_garment=False, include_hair=False)
    rp = ch.rest_pose
    bvh_str = _make_synthetic_mixamo_tpose_bvh()

    with tempfile.TemporaryDirectory() as tmp:
        p_bvh = Path(tmp) / "mixamo_test.bvh"
        p_bvh.write_text(bvh_str, encoding="utf-8")
        clip = load_bvh(p_bvh, target_rest=rp)

    assert clip.num_frames == 3
    assert abs(clip.fps - 30.0) < 0.1
    assert abs(clip.source_leg_length - 90.0) < 1e-3

    # Frame 0 (T-pose in BVH): our 28-deg A-pose +X arm (`upper_arm_R`) levels to horizontal (+X, y~0)!
    p0 = clip.sample(0.0)
    ph0, _, _, _ = evaluate_skeleton_pose_3d_world(p0, rp)
    arm_r_dir0 = ph0[BONE_INDEX["lower_arm_R"]] - ph0[BONE_INDEX["upper_arm_R"]]
    arm_r_dir0 /= max(1e-6, float(np.linalg.norm(arm_r_dir0)))
    assert float(arm_r_dir0[0]) > 0.99 and abs(float(arm_r_dir0[1])) < 0.05, (
        f"T-pose frame 0 failed to level A-pose arm: dir={arm_r_dir0}"
    )

    # Frame 1: Mixamo LeftArm (+X) lowered 75 deg below horizontal -> canonical upper_arm_R aims at exact -75 deg!
    p1 = clip.sample(1.0 / clip.fps)
    ph1, _, _, _ = evaluate_skeleton_pose_3d_world(p1, rp)
    arm_r_dir1 = ph1[BONE_INDEX["lower_arm_R"]] - ph1[BONE_INDEX["upper_arm_R"]]
    arm_r_dir1 /= max(1e-6, float(np.linalg.norm(arm_r_dir1)))
    ang_below_horiz = math.degrees(math.atan2(-float(arm_r_dir1[1]), float(arm_r_dir1[0])))
    assert 73.0 <= ang_below_horiz <= 77.0, (
        f"Expected -75 deg arm elevation after T->A compensation, got -{ang_below_horiz:.2f} deg"
    )

    # Mixamo LeftUpLeg (+X) flexed -45 deg forward -> canonical thigh_R (+X) knee swings forward (+Z)!
    knee_r = ph1[BONE_INDEX["shin_R"]]
    hip_r = ph1[BONE_INDEX["thigh_R"]]
    thigh_dir = knee_r - hip_r
    thigh_dir /= max(1e-6, float(np.linalg.norm(thigh_dir)))
    assert float(thigh_dir[2]) > 0.68, f"Expected +X thigh forward flexion (~sin 45=0.707), got {thigh_dir}"

    # Frame 2 root travel (+20 Z) & pelvis vertical bob (-4 Y)
    p2 = clip.sample(2.0 / clip.fps)
    assert abs(float(p2.root_pos[2]) - 20.0) < 1e-3
    assert abs(float(p2.pelvis_offset[1]) + 4.0) < 1e-3


def test_rigify_blender_zup_bake_and_locomotion_controller_blend() -> None:
    """Verifies Blender Z-up Rigify DEF-* bake -> MotionClip3D + LocomotionController crossfade."""
    ch = Character3D.from_preset("woman_leader", subdiv_levels=0, include_garment=False, include_hair=False)
    rp = ch.rest_pose

    ang = math.radians(30.0)
    rz30 = np.array([[math.cos(ang), -math.sin(ang), 0.0], [math.sin(ang), math.cos(ang), 0.0], [0.0, 0.0, 1.0]])
    q_id = [1.0, 0.0, 0.0, 0.0]
    q_rz30 = rotmat_3x3_to_quat_wxyz(rz30)

    payload = build_rigify_bake_payload(
        name="rigify_demo",
        fps=30.0,
        rest_heads={
            "root": [0.0, 0.0, 0.0],
            "DEF-spine": [0.0, 0.0, 0.95],
            "DEF-spine.006": [0.0, 0.0, 1.60],
            "DEF-thigh.L": [0.10, 0.0, 0.90],
            "DEF-shin.L": [0.10, 0.0, 0.45],
            "DEF-foot.L": [0.10, 0.0, 0.05],
        },
        rest_world_quats={"root": q_id, "DEF-spine": q_id, "DEF-spine.006": q_id},
        frames_world_quats={
            "root": [q_id, q_id, q_id],
            "DEF-spine": [q_id, q_id, q_id],
            "DEF-spine.006": [q_id, q_rz30, q_rz30],
        },
        root_positions=[[0.0, 0.0, 0.0], [0.0, -0.25, 0.0], [0.0, -0.50, 0.0]],
        blendshapes={"blink_L": [0.0, 1.0, 0.0]},
        coordinate_system="blender_z_up",
    )

    with tempfile.TemporaryDirectory() as tmp:
        p_j = Path(tmp) / "rigify.json"
        p_j.write_text(json.dumps(payload), encoding="utf-8")
        clip = MotionClip3D.load(p_j)

    assert clip.source_rig == "rigify"
    assert abs(clip.source_leg_length - 0.85) < 1e-4
    assert abs(float(clip.root_positions[2, 2]) - 0.50) < 1e-5
    p_ret = clip.sample_retargeted(2.0 / 30.0, rp, lock_feet_to_floor=False)
    assert float(p_ret.root_pos[2]) > 50.0
    assert abs(p_ret.blendshapes["blink_L"] - 0.0) < 1e-5

    _, pq_h, _, _ = evaluate_skeleton_pose_3d_world(p_ret, rp)
    h_fwd = quat_rotate_vec(pq_h[BONE_INDEX["head"]], np.array([0.0, 0.0, 1.0], dtype=np.float32))
    assert abs(float(h_fwd[0]) - 0.5) < 0.03 and abs(float(h_fwd[2]) - 0.866) < 0.03

    ctrl = LocomotionController(rp, is_dress=ch._is_dress_shoe())
    ctrl.play_clip(clip, current_time_s=0.1, blend_duration=0.2, loop=True, lock_feet_to_floor=True)
    p_blend = ctrl.sample(0.2)
    ch.apply_pose(p_blend)
    d = ch.deform(include_garment=False, include_hair=False)
    assert np.all(np.isfinite(d.body_verts)) and np.all(np.isfinite(d.legs_verts))
