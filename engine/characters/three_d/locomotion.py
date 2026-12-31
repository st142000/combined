"""
Procedural 3D Full-Body Locomotion Controllers (`locomotion.py`).

Floor-locked bipedal locomotion generators built purely on top of the 60-bone
`SkeletonPose3D` and 3D Reverse-Foot IK (`ik.py`) with zero imports from `two_d`:
  - `evaluate_idle_pose_3d`: natural relaxed standing pose with subtle breathing.
  - `evaluate_walk_cycle`: physically grounded walk & run cycles with mathematically
    zero world-space foot sliding during stance, C1 Hermite swing trajectories,
    Rigify-style heel->flat->ball->toe reverse-foot roll, pelvis bob/sway/obliquity,
    counter-rotating spine/chest, and opposing 3D IK arm swing.
  - `evaluate_sit_pose`: smooth stand-to-sit transition (`progress in [0, 1]`) with
    mid-transfer forward anticipation lean, floor-locked feet, and lap-resting hands.
  - `evaluate_crouch_pose`: balanced athletic floor-locked crouch.
  - `evaluate_turn_in_place`: two-step pivot turn (lead foot step -> body turn -> close).
  - `LocomotionController`: smooth SLERP state-blending locomotion driver.
"""

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence, Tuple

import numpy as np

from .ik import (
    ReverseFootTarget,
    compute_foot_contact_metrics,
    solve_arm_ik_3d,
    solve_reverse_foot_ik,
)
from .manifold import BONE_INDEX, SkeletonRestPose, _hand_ring_frame
from .pose import (
    SkeletonPose3D,
    axis_angle_to_quat,
    euler_xyz_to_quat,
    evaluate_skeleton_pose_3d_world,
    quat_rotate_vec,
)


def _smoothstep(t: float) -> float:
    x = max(0.0, min(1.0, float(t)))
    return x * x * (3.0 - 2.0 * x)


def _smootherstep(t: float) -> float:
    x = max(0.0, min(1.0, float(t)))
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))


def _place_relaxed_arms_ik(
    pose: SkeletonPose3D,
    rest: SkeletonRestPose,
    *,
    swing_l_z: float = 0.0,
    swing_r_z: float = 0.0,
    bend_l: float = 0.03,
    bend_r: float = 0.03,
    lat_out_frac: float = 0.08,
    lift_l_y: float = 0.0,
    lift_r_y: float = 0.0,
) -> None:
    """Places both arms naturally at the sides with anatomically bounded opposing gait swing."""
    posed_heads, posed_quats, _, _ = evaluate_skeleton_pose_3d_world(pose, rest, auto_twist=False)
    q_chest = posed_quats[BONE_INDEX["spine_chest"]]
    arm_len = float(rest.uarm_len + rest.larm_len)
    ar = float(rest.arm_r)

    for is_l, sfx, sw_z, bend, lift_y in (
        (True, "L", swing_l_z, bend_l, lift_l_y),
        (False, "R", swing_r_z, bend_r, lift_r_y),
    ):
        sx = -1.0 if is_l else 1.0
        sh_w = posed_heads[BONE_INDEX[f"upper_arm_{sfx}"]]
        sw_clamped = max(-arm_len * 0.22, min(arm_len * 0.34, float(sw_z)))
        drop_y = arm_len * max(0.58, 0.975 - 0.34 * bend) - float(lift_y)
        lat_x = sx * (ar * 0.55 + arm_len * lat_out_frac * (0.75 + 0.25 * abs(sw_clamped) / max(1e-3, arm_len)))
        fwd_z = sw_clamped + arm_len * (0.015 + 0.24 * bend)
        off_local = np.array([lat_x, -drop_y, fwd_z], dtype=np.float32)
        wrist_w = sh_w + quat_rotate_vec(q_chest, off_local)

        pole_local = np.array([sx * arm_len * 0.48, -arm_len * 0.50, -arm_len * 0.72], dtype=np.float32)
        pole_w = sh_w + quat_rotate_vec(q_chest, pole_local)
        solve_arm_ik_3d(pose, rest, sfx, wrist_w, pole_world=pole_w, soft_ratio=0.996)

        # Phase 141: In mid-pronated bind pose, neutral wrist already aims thumb forward (+Z) & palm inward!
        # Add subtle natural resting finger cascade (index->pinky progressive curl) so hands look alive.
        _, up_h_r, _ = _hand_ring_frame(rest.bone_dirs[BONE_INDEX[f"hand_{sfx}"]], is_l)
        curl_ax = tuple(float(c) for c in up_h_r)
        pose.set_bone_axis_angle(f"hand_{sfx}", curl_ax, -sx * 4.0)
        for dname, mcp_d, pip_d, dip_d in (
            ("index",  10.0, 14.0, 8.0),
            ("middle", 14.0, 20.0, 12.0),
            ("ring",   19.0, 26.0, 16.0),
            ("pinky",  24.0, 32.0, 20.0),
        ):
            pose.set_bone_axis_angle(f"{dname}_{sfx}", curl_ax, -sx * mcp_d)
            pose.set_bone_axis_angle(f"{dname}_pip_{sfx}", curl_ax, -sx * pip_d)
            pose.set_bone_axis_angle(f"{dname}_tip_{sfx}", curl_ax, -sx * dip_d)


@dataclass
class WalkCycleConfig:
    """Parametric bipedal walk / run cycle configuration (all ratios scale with character leg length)."""

    gait: str = "walk"  # "walk" or "run"
    stride_length_ratio: Optional[float] = None
    step_height_ratio: Optional[float] = None
    stance_duty: Optional[float] = None
    pelvis_bob_ratio: Optional[float] = None
    pelvis_sway_ratio: Optional[float] = None
    arm_swing_ratio: Optional[float] = None
    forward_lean_deg: Optional[float] = None
    apply_root_motion: bool = True
    heading_deg: float = 0.0
    start_pos: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    floor_y: Optional[float] = None
    stance_width_scale: float = 1.0

    def resolved(self, rest: SkeletonRestPose) -> Tuple[float, float, float, float, float, float, float]:
        """Returns `(stride_len, step_h, duty, bob_amp, sway_amp, arm_amp, lean_deg)` in world units."""
        leg_len = float(rest.uleg_len + rest.lleg_len)
        is_run = str(self.gait).strip().lower() == "run"
        stride_r = (1.18 if is_run else 0.86) if self.stride_length_ratio is None else float(self.stride_length_ratio)
        step_h_r = (0.20 if is_run else 0.11) if self.step_height_ratio is None else float(self.step_height_ratio)
        duty = (0.40 if is_run else 0.56) if self.stance_duty is None else max(0.25, min(0.75, float(self.stance_duty)))
        bob_r = (0.034 if is_run else 0.014) if self.pelvis_bob_ratio is None else float(self.pelvis_bob_ratio)
        sway_r = (0.016 if is_run else 0.026) if self.pelvis_sway_ratio is None else float(self.pelvis_sway_ratio)
        arm_r = (0.28 if is_run else 0.20) if self.arm_swing_ratio is None else float(self.arm_swing_ratio)
        lean = (9.5 if is_run else 2.5) if self.forward_lean_deg is None else float(self.forward_lean_deg)
        return (
            leg_len * stride_r,
            leg_len * step_h_r,
            duty,
            leg_len * bob_r,
            leg_len * sway_r,
            float(rest.uarm_len + rest.larm_len) * arm_r,
            lean,
        )


def evaluate_idle_pose_3d(
    rest: SkeletonRestPose,
    phase: float = 0.0,
    *,
    floor_y: Optional[float] = None,
    start_pos: Sequence[float] = (0.0, 0.0, 0.0),
    heading_deg: float = 0.0,
    is_dress: bool = False,
) -> SkeletonPose3D:
    """Evaluates a grounded, breathing standing idle pose with both feet flat-locked on `floor_y`."""
    metrics = compute_foot_contact_metrics(rest, is_dress=is_dress)
    fy = metrics.sole_y if floor_y is None else float(floor_y)
    sp = np.asarray(start_pos, dtype=np.float32).reshape(3)
    pose = SkeletonPose3D.identity()
    pose.root_pos = np.array([sp[0], fy - metrics.sole_y, sp[2]], dtype=np.float32)
    pose.set_bone_axis_angle("root", (0.0, 1.0, 0.0), float(heading_deg))

    breath = math.sin(2.0 * math.pi * float(phase))
    pose.breath = float(0.65 * breath)
    # Subtle soft-knee standing drop so legs never lock stiffly
    leg_len = float(rest.uleg_len + rest.lleg_len)
    pose.pelvis_offset = np.array([0.0, -leg_len * 0.002 + breath * leg_len * 0.001, 0.0], dtype=np.float32)
    pose.set_bone_euler("spine_lower", rx_deg=0.8 - 0.4 * breath)
    pose.set_bone_euler("spine_chest", rx_deg=-1.2 - 0.6 * breath)
    pose.set_bone_euler("neck", rx_deg=0.4)

    q_head = axis_angle_to_quat((0.0, 1.0, 0.0), float(heading_deg))
    root_origin = np.array([sp[0], fy, sp[2]], dtype=np.float32)
    for is_l, sfx, splay in ((True, "L", -5.0), (False, "R", 5.0)):
        hx = float(rest.bone_heads[BONE_INDEX[f"thigh_{sfx}"], 0])
        f_loc = np.array([hx * 1.04, 0.0, 0.0], dtype=np.float32)
        f_world = root_origin + quat_rotate_vec(q_head, f_loc)
        solve_reverse_foot_ik(
            pose, rest, sfx,
            ReverseFootTarget(floor_pos=f_world, yaw_deg=float(heading_deg) + splay, roll_deg=0.0),
            is_dress=is_dress,
        )

    _place_relaxed_arms_ik(pose, rest, bend_l=0.025, bend_r=0.025, lat_out_frac=0.07)
    return pose


def _eval_foot_gait_local(
    s_leg: float,
    stride_len: float,
    step_h: float,
    duty: float,
    is_run: bool,
) -> Tuple[float, float, float, float]:
    """
    Evaluates `(z_local, y_lift, roll_deg, toe_extra_deg)` for a single leg at cycle phase `s_leg in [0, 1)`.

    Guarantees:
      - Exact constant backward local velocity `-stride_len` throughout `s_leg in [0, duty]`
        (so world Z is strictly constant = ZERO foot sliding during stance!).
      - Exact C1-continuous cubic Hermite swing phase on `s_leg in (duty, 1.0)`.
    """
    s = float(s_leg) % 1.0
    half_stance = 0.5 * duty * stride_len
    heel_deg = -14.0 if is_run else -18.0
    push_deg = 36.0 if is_run else 28.0

    if s <= duty:
        # Stance phase: exact linear progression in root-local Z cancels constant forward root velocity!
        z_loc = (0.5 * duty - s) * stride_len
        y_lift = 0.0
        u_st = s / max(1e-5, duty)
        if u_st < 0.16:
            roll = heel_deg * (1.0 - _smoothstep(u_st / 0.16))
        elif u_st <= 0.64:
            roll = 0.0
        else:
            roll = push_deg * _smoothstep((u_st - 0.64) / 0.36)
        return float(z_loc), float(y_lift), float(roll), 0.0

    # Swing phase: C1 Hermite matching both position and velocity at toe-off (u=0) and heel-strike (u=1)
    u = (s - duty) / max(1e-5, 1.0 - duty)
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    m_vel = -(1.0 - duty) * stride_len
    z_loc = h00 * (-half_stance) + h01 * (+half_stance) + (h10 + h11) * m_vel
    y_lift = step_h * (math.sin(math.pi * u) ** 1.4)

    # Smoothly transition foot pitch from push-off (+push_deg) -> neutral mid-swing -> heel-strike (heel_deg)
    if u < 0.45:
        roll = push_deg * (1.0 - _smoothstep(u / 0.45))
    else:
        roll = heel_deg * _smoothstep((u - 0.45) / 0.55)
    toe_extra = -4.0 * math.sin(math.pi * u)  # gentle toe-up swing clearance
    return float(z_loc), float(y_lift), float(roll), float(toe_extra)


def evaluate_walk_cycle(
    rest: SkeletonRestPose,
    phase: float,
    config: Optional[WalkCycleConfig] = None,
    *,
    is_dress: bool = False,
) -> SkeletonPose3D:
    """
    Evaluates a floor-locked bipedal walk or run pose at continuous cycle coordinate `phase`
    (`phase = time_s * cycles_per_sec`; full cycle = 2 steps, L + R).
    """
    cfg = config if config is not None else WalkCycleConfig()
    is_run = str(cfg.gait).strip().lower() == "run"
    stride_len, step_h, duty, bob_amp, sway_amp, arm_amp, lean_deg = cfg.resolved(rest)
    metrics = compute_foot_contact_metrics(rest, is_dress=is_dress)
    fy = metrics.sole_y if cfg.floor_y is None else float(cfg.floor_y)
    leg_len = float(rest.uleg_len + rest.lleg_len)

    heading = float(cfg.heading_deg)
    q_head = axis_angle_to_quat((0.0, 1.0, 0.0), heading)
    fwd_w = quat_rotate_vec(q_head, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    sp = np.asarray(cfg.start_pos, dtype=np.float32).reshape(3)

    # World root travel along heading direction
    travel = (float(phase) * stride_len) if cfg.apply_root_motion else 0.0
    root_xz = np.array([sp[0], 0.0, sp[2]], dtype=np.float32) + fwd_w * travel

    pose = SkeletonPose3D.identity()
    pose.root_pos = np.array([root_xz[0], fy - metrics.sole_y, root_xz[2]], dtype=np.float32)
    pose.set_bone_axis_angle("root", (0.0, 1.0, 0.0), heading)

    # Periodic gait harmonics (phase=0 -> Left heel-strike, phase=0.5 -> Right heel-strike)
    p_mod = float(phase) % 1.0
    ang1 = 2.0 * math.pi * p_mod
    ang2 = 4.0 * math.pi * p_mod

    # Exact geometric reach drop so front heel-strike leg stays naturally extended (~8-12 deg knee flexion, zero crouch-walk!)
    half_str = 0.5 * duty * stride_len
    reach_drop = leg_len - math.sqrt(max(1e-4, leg_len * leg_len - half_str * half_str))
    base_drop = max(leg_len * (0.042 if is_run else 0.020), reach_drop * 0.92 + leg_len * 0.006)

    # Double-frequency vertical bob (lowest at double-support phase=0/0.5, highest at mid-stance phase=0.25/0.75)
    pel_y = -base_drop - bob_amp * math.cos(ang2)
    # Lateral weight transfer toward stance leg (L is at -X during phase~0.25, R is at +X during phase~0.75)
    pel_x = -sway_amp * math.sin(ang1)
    pose.pelvis_offset = np.array([pel_x, pel_y, 0.0], dtype=np.float32)
    pose.breath = float((0.70 if is_run else 0.35) * math.sin(ang1))

    # Pelvic yaw (advances forward leg hip) + subtle Trendelenburg pelvic obliquity
    pel_yaw = (6.5 if is_run else 5.0) * math.cos(ang1)
    pel_roll = (3.0 if is_run else 2.2) * math.sin(ang1)
    # Distribute running/walking forward lean cleanly from pelvis through lumbar & thoracic spine (no C-hunch!)
    pel_pitch = lean_deg * (0.40 if is_run else 0.32)
    sl_pitch = lean_deg * (0.36 if is_run else 0.40)
    sc_pitch = lean_deg * (0.24 if is_run else 0.28)
    pose.set_bone_euler("pelvis", rx_deg=pel_pitch, ry_deg=pel_yaw, rz_deg=pel_roll)

    # Counter-rotating spine & chest keep head/gaze steady while shoulders oppose hips
    pose.set_bone_euler("spine_lower", rx_deg=sl_pitch, ry_deg=-pel_yaw * 0.85, rz_deg=-pel_roll * 0.50)
    pose.set_bone_euler("spine_chest", rx_deg=sc_pitch, ry_deg=-pel_yaw * 0.95, rz_deg=-pel_roll * 0.50)
    pose.set_bone_euler("neck", rx_deg=-lean_deg * 0.48, ry_deg=pel_yaw * 0.45)
    pose.set_bone_euler("head", rx_deg=-lean_deg * 0.48, ry_deg=pel_yaw * 0.35)

    # Solve both legs via Reverse-Foot IK!
    root_origin = np.array([root_xz[0], fy, root_xz[2]], dtype=np.float32)
    for is_l, sfx, ph_off, splay in ((True, "L", 0.0, -2.5), (False, "R", 0.5, 2.5)):
        z_loc, y_lift, roll_deg, toe_extra = _eval_foot_gait_local(
            p_mod + ph_off, stride_len, step_h, duty, is_run,
        )
        hx = float(rest.bone_heads[BONE_INDEX[f"thigh_{sfx}"], 0]) * float(cfg.stance_width_scale)
        foot_loc = np.array([hx, y_lift, z_loc], dtype=np.float32)
        foot_world = root_origin + quat_rotate_vec(q_head, foot_loc)
        solve_reverse_foot_ik(
            pose, rest, sfx,
            ReverseFootTarget(
                floor_pos=foot_world,
                yaw_deg=heading + splay,
                roll_deg=roll_deg,
                toe_extra_deg=toe_extra,
            ),
            is_dress=is_dress,
            soft_ratio=0.996,
        )

    # Natural opposing arm swing: at phase=0 Left leg is forward (+Z), so Right arm swings forward (+Z) & Left back (-Z)!
    sw_l = -arm_amp * math.cos(ang1)
    sw_r = +arm_amp * math.cos(ang1)
    if is_run:
        _place_relaxed_arms_ik(
            pose, rest,
            swing_l_z=sw_l, swing_r_z=sw_r,
            bend_l=0.46, bend_r=0.46,
            lat_out_frac=0.11,
            lift_l_y=max(0.0, sw_l) * 0.22,
            lift_r_y=max(0.0, sw_r) * 0.22,
        )
    else:
        _place_relaxed_arms_ik(
            pose, rest,
            swing_l_z=sw_l, swing_r_z=sw_r,
            bend_l=0.06 + 0.08 * max(0.0, sw_l / max(1e-4, arm_amp)),
            bend_r=0.06 + 0.08 * max(0.0, sw_r / max(1e-4, arm_amp)),
            lat_out_frac=0.09,
            lift_l_y=max(0.0, sw_l) * 0.08,
            lift_r_y=max(0.0, sw_r) * 0.08,
        )
    return pose


def evaluate_sit_pose(
    rest: SkeletonRestPose,
    seat_height: Optional[float] = None,
    progress: float = 1.0,
    *,
    floor_y: Optional[float] = None,
    start_pos: Sequence[float] = (0.0, 0.0, 0.0),
    heading_deg: float = 0.0,
    hands_on_lap: bool = True,
    is_dress: bool = False,
) -> SkeletonPose3D:
    """
    Evaluates a floor-locked stand-to-sit / sit-to-stand pose (`progress in [0, 1]`).
      - `progress = 0.0`: standing ready in front of seat
      - `progress = 0.5`: mid-transfer with natural forward torso lean balancing CoM over feet
      - `progress = 1.0`: seated upright at `seat_height` with both feet pinned flat to `floor_y`
    """
    p = _smootherstep(progress)
    metrics = compute_foot_contact_metrics(rest, is_dress=is_dress)
    fy = metrics.sole_y if floor_y is None else float(floor_y)
    leg_len = float(rest.uleg_len + rest.lleg_len)
    stand_hip_h = float(rest.bone_heads[BONE_INDEX["thigh_L"], 1]) - metrics.sole_y
    # Default ergonomic chair height (~48% of leg height + ankle height -> ~90 deg knee flexion!)
    tgt_seat_h = (float(rest.lleg_len) + metrics.ankle_height) if seat_height is None else float(seat_height)
    tgt_seat_h = max(metrics.ankle_height + float(rest.leg_r) * 1.6, min(stand_hip_h - 2.0, tgt_seat_h))

    drop_full = stand_hip_h - tgt_seat_h
    back_shift_full = float(rest.uleg_len) * 0.88

    sp = np.asarray(start_pos, dtype=np.float32).reshape(3)
    pose = SkeletonPose3D.identity()
    pose.root_pos = np.array([sp[0], fy - metrics.sole_y, sp[2]], dtype=np.float32)
    pose.set_bone_axis_angle("root", (0.0, 1.0, 0.0), float(heading_deg))

    # Pelvis descends and shifts cleanly back onto chair while keeping feet pinned forward
    pel_drop = -drop_full * p - leg_len * 0.012 * (1.0 - p)
    pel_back = -back_shift_full * p
    pose.pelvis_offset = np.array([0.0, pel_drop, pel_back], dtype=np.float32)

    # Anatomical pelvic-femoral rhythm: CoM leans forward at mid-transfer (`sin(pi * p)`), while settling
    # into the seat introduces natural posterior pelvic tilt (`-14 deg`) compensated smoothly by lumbar/chest
    # flexion so the ribcage stays poised upright and ischial glutes tuck cleanly underneath the seat!
    mid_lean = 20.0 * math.sin(math.pi * p)
    p_s = p * p * (3.0 - 2.0 * p)
    post_tilt = -10.2 * p_s
    pel_rx = mid_lean * 0.28 + post_tilt
    sl_rx = mid_lean * 0.42 - post_tilt * 0.74 + 1.5 * p_s
    sc_rx = mid_lean * 0.30 - post_tilt * 0.26 + 1.0 * p_s
    tot_chest = pel_rx + sl_rx + sc_rx
    pose.set_bone_euler("pelvis", rx_deg=pel_rx)
    pose.set_bone_euler("spine_lower", rx_deg=sl_rx)
    pose.set_bone_euler("spine_chest", rx_deg=sc_rx)
    pose.set_bone_euler("neck", rx_deg=-tot_chest * 0.48)
    pose.set_bone_euler("head", rx_deg=-tot_chest * 0.48)

    q_head = axis_angle_to_quat((0.0, 1.0, 0.0), float(heading_deg))
    root_origin = np.array([sp[0], fy, sp[2]], dtype=np.float32)
    # Feet stay firmly planted flat on `floor_y` ahead of the seated hips!
    for is_l, sfx, splay in ((True, "L", -5.0), (False, "R", 5.0)):
        hx = float(rest.bone_heads[BONE_INDEX[f"thigh_{sfx}"], 0]) * (1.04 + 0.08 * p)
        f_world = root_origin + quat_rotate_vec(q_head, np.array([hx, 0.0, 0.0], dtype=np.float32))
        solve_reverse_foot_ik(
            pose, rest, sfx,
            ReverseFootTarget(floor_pos=f_world, yaw_deg=float(heading_deg) + splay, roll_deg=0.0),
            is_dress=is_dress,
            soft_ratio=0.996,
        )

    if hands_on_lap and p > 0.05:
        posed_heads, posed_quats, _, _ = evaluate_skeleton_pose_3d_world(pose, rest, auto_twist=False)
        q_chest = posed_quats[BONE_INDEX["spine_chest"]]
        arm_len = float(rest.uarm_len + rest.larm_len)
        for is_l, sfx in ((True, "L"), (False, "R")):
            sx = -1.0 if is_l else 1.0
            sh_w = posed_heads[BONE_INDEX[f"upper_arm_{sfx}"]]
            hip_w = posed_heads[BONE_INDEX[f"thigh_{sfx}"]]
            knee_w = posed_heads[BONE_INDEX[f"shin_{sfx}"]]
            # Rest hands comfortably above mid-thighs
            lap_w = (
                hip_w * 0.42 + knee_w * 0.58
                + np.array([0.0, float(rest.leg_r) * 1.35, 0.0], dtype=np.float32)
            )
            stand_w = sh_w + quat_rotate_vec(
                q_chest, np.array([sx * float(rest.arm_r) * 1.2, -arm_len * 0.90, arm_len * 0.05], dtype=np.float32),
            )
            tgt_w = stand_w * (1.0 - p) + lap_w * p
            pole_w = sh_w + quat_rotate_vec(
                q_chest, np.array([sx * arm_len * 0.45, -arm_len * 0.40, -arm_len * 0.85], dtype=np.float32),
            )
            solve_arm_ik_3d(pose, rest, sfx, tgt_w, pole_world=pole_w, soft_ratio=0.992)
    else:
        _place_relaxed_arms_ik(pose, rest, bend_l=0.14, bend_r=0.14)

    return pose


def evaluate_crouch_pose(
    rest: SkeletonRestPose,
    depth: float = 0.45,
    *,
    floor_y: Optional[float] = None,
    start_pos: Sequence[float] = (0.0, 0.0, 0.0),
    heading_deg: float = 0.0,
    is_dress: bool = False,
) -> SkeletonPose3D:
    """Evaluates a balanced athletic crouch (`depth in [0, 1]`) with both feet floor-locked."""
    d = max(0.0, min(1.0, float(depth)))
    metrics = compute_foot_contact_metrics(rest, is_dress=is_dress)
    fy = metrics.sole_y if floor_y is None else float(floor_y)
    leg_len = float(rest.uleg_len + rest.lleg_len)
    sp = np.asarray(start_pos, dtype=np.float32).reshape(3)

    pose = SkeletonPose3D.identity()
    pose.root_pos = np.array([sp[0], fy - metrics.sole_y, sp[2]], dtype=np.float32)
    pose.set_bone_axis_angle("root", (0.0, 1.0, 0.0), float(heading_deg))

    pose.pelvis_offset = np.array([0.0, -leg_len * (0.012 + 0.42 * d), -leg_len * 0.14 * d], dtype=np.float32)
    lean = 24.0 * d
    pose.set_bone_euler("pelvis", rx_deg=lean * 0.42)
    pose.set_bone_euler("spine_lower", rx_deg=lean * 0.34)
    pose.set_bone_euler("spine_chest", rx_deg=lean * 0.24)
    pose.set_bone_euler("neck", rx_deg=-lean * 0.45)
    pose.set_bone_euler("head", rx_deg=-lean * 0.45)

    q_head = axis_angle_to_quat((0.0, 1.0, 0.0), float(heading_deg))
    root_origin = np.array([sp[0], fy, sp[2]], dtype=np.float32)
    for is_l, sfx, splay in ((True, "L", -8.0), (False, "R", 8.0)):
        hx = float(rest.bone_heads[BONE_INDEX[f"thigh_{sfx}"], 0]) * (1.08 + 0.22 * d)
        f_world = root_origin + quat_rotate_vec(q_head, np.array([hx, 0.0, 0.0], dtype=np.float32))
        solve_reverse_foot_ik(
            pose, rest, sfx,
            ReverseFootTarget(floor_pos=f_world, yaw_deg=float(heading_deg) + splay, roll_deg=0.0),
            is_dress=is_dress,
        )

    _place_relaxed_arms_ik(
        pose, rest,
        swing_l_z=leg_len * 0.14 * d,
        swing_r_z=leg_len * 0.14 * d,
        bend_l=0.14 + 0.38 * d,
        bend_r=0.14 + 0.38 * d,
        lat_out_frac=0.18,
    )
    return pose


def evaluate_turn_in_place(
    rest: SkeletonRestPose,
    progress: float,
    angle_deg: float = 90.0,
    *,
    floor_y: Optional[float] = None,
    start_pos: Sequence[float] = (0.0, 0.0, 0.0),
    start_heading_deg: float = 0.0,
    is_dress: bool = False,
) -> SkeletonPose3D:
    """
    Evaluates a natural two-step pivot turn in place (`progress in [0, 1]`):
      - `[0.0, 0.5]`: lead foot lifts, rotates to `start_heading + angle_deg`, and plants.
      - `[0.5, 1.0]`: trailing foot lifts and closes cleanly beside the lead foot.
    """
    p = max(0.0, min(1.0, float(progress)))
    metrics = compute_foot_contact_metrics(rest, is_dress=is_dress)
    fy = metrics.sole_y if floor_y is None else float(floor_y)
    leg_len = float(rest.uleg_len + rest.lleg_len)
    sp = np.asarray(start_pos, dtype=np.float32).reshape(3)
    h0 = float(start_heading_deg)
    h1 = h0 + float(angle_deg)
    h_cur = h0 + float(angle_deg) * _smootherstep(p)

    # Positive angle turns character toward +X (R side leads); negative turns toward -X (L side leads)
    lead_sfx = "R" if float(angle_deg) >= 0.0 else "L"
    trail_sfx = "L" if lead_sfx == "R" else "R"

    pose = SkeletonPose3D.identity()
    pose.root_pos = np.array([sp[0], fy - metrics.sole_y, sp[2]], dtype=np.float32)
    pose.set_bone_axis_angle("root", (0.0, 1.0, 0.0), h_cur)
    pose.pelvis_offset = np.array([0.0, -leg_len * (0.025 + 0.015 * math.sin(2.0 * math.pi * p)), 0.0], dtype=np.float32)

    # Head anticipates turn slightly ahead of pelvis
    head_lead = float(angle_deg) * 0.16 * math.sin(math.pi * p)
    pose.set_bone_euler("spine_chest", ry_deg=head_lead * 0.35)
    pose.set_bone_euler("neck", ry_deg=head_lead * 0.30)
    pose.set_bone_euler("head", ry_deg=head_lead * 0.35)

    root_origin = np.array([sp[0], fy, sp[2]], dtype=np.float32)
    step_lift = leg_len * 0.095
    for sfx, splay in (("L", -3.0), ("R", 3.0)):
        hx = float(rest.bone_heads[BONE_INDEX[f"thigh_{sfx}"], 0]) * 1.05
        if sfx == lead_sfx:
            u = min(1.0, p / 0.5)
            f_yaw = h0 + float(angle_deg) * _smoothstep(u)
            y_lift = step_lift * math.sin(math.pi * u) if p < 0.5 else 0.0
        else:
            u = max(0.0, (p - 0.5) / 0.5)
            f_yaw = h0 + float(angle_deg) * _smoothstep(u)
            y_lift = step_lift * math.sin(math.pi * u) if p > 0.5 else 0.0

        q_f = axis_angle_to_quat((0.0, 1.0, 0.0), f_yaw)
        f_world = root_origin + quat_rotate_vec(q_f, np.array([hx, y_lift, 0.0], dtype=np.float32))
        solve_reverse_foot_ik(
            pose, rest, sfx,
            ReverseFootTarget(floor_pos=f_world, yaw_deg=f_yaw + splay, roll_deg=0.0),
            is_dress=is_dress,
        )

    _place_relaxed_arms_ik(pose, rest, bend_l=0.12, bend_r=0.12)
    return pose


class LocomotionController:
    """
    High-level 3D locomotion state controller with smooth quaternion SLERP crossfades
    between `"idle"`, `"walk"`, `"run"`, `"sit"`, `"crouch"`, and `"turn"`.
    """

    def __init__(
        self,
        rest: SkeletonRestPose,
        *,
        is_dress: bool = False,
        cycle_hz: float = 1.0,
        heading_deg: float = 0.0,
        start_pos: Sequence[float] = (0.0, 0.0, 0.0),
        floor_y: Optional[float] = None,
    ) -> None:
        self.rest = rest
        self.is_dress = bool(is_dress)
        self.cycle_hz = float(cycle_hz)
        self.heading_deg = float(heading_deg)
        self.start_pos = tuple(float(v) for v in np.asarray(start_pos, dtype=np.float32).reshape(3))
        self.floor_y = floor_y

        self.state: str = "idle"
        self.seat_height: Optional[float] = None
        self.crouch_depth: float = 0.45
        self.turn_angle_deg: float = 90.0
        self.turn_duration_s: float = 0.8
        self.apply_root_motion: bool = True

        self._prev_pose: Optional[SkeletonPose3D] = None
        self._blend_start_t: float = 0.0
        self._blend_duration: float = 0.0
        self._state_start_t: float = 0.0
        self._active_clip: Optional[Any] = None
        self._clip_loop: bool = True
        self._clip_speed: float = 1.0
        self._clip_lock_feet: bool = False

    def transition_to(
        self,
        state: str,
        current_time_s: float,
        *,
        blend_duration: float = 0.25,
        seat_height: Optional[float] = None,
        crouch_depth: Optional[float] = None,
        turn_angle_deg: Optional[float] = None,
        cycle_hz: Optional[float] = None,
    ) -> "LocomotionController":
        """Transitions smoothly from the current pose to `state` over `blend_duration` seconds."""
        self._prev_pose = self.sample(current_time_s)
        self.state = str(state).strip().lower()
        self._state_start_t = float(current_time_s)
        self._blend_start_t = float(current_time_s)
        self._blend_duration = max(0.0, float(blend_duration))
        if seat_height is not None:
            self.seat_height = float(seat_height)
        if crouch_depth is not None:
            self.crouch_depth = float(crouch_depth)
        if turn_angle_deg is not None:
            self.turn_angle_deg = float(turn_angle_deg)
        if cycle_hz is not None:
            self.cycle_hz = float(cycle_hz)
        return self

    def play_clip(
        self,
        clip: Any,
        current_time_s: float,
        *,
        blend_duration: float = 0.25,
        loop: bool = True,
        speed: float = 1.0,
        lock_feet_to_floor: bool = True,
    ) -> "LocomotionController":
        """Crossfades smoothly from the current procedural or clip state into a `MotionClip3D`."""
        self._prev_pose = self.sample(current_time_s)
        self.state = "clip"
        self._active_clip = clip
        self._clip_loop = bool(loop)
        self._clip_speed = float(speed)
        self._clip_lock_feet = bool(lock_feet_to_floor)
        self._state_start_t = float(current_time_s)
        self._blend_start_t = float(current_time_s)
        self._blend_duration = max(0.0, float(blend_duration))
        return self

    def _sample_state_raw(self, time_s: float) -> SkeletonPose3D:
        dt = max(0.0, float(time_s) - self._state_start_t)
        st = self.state
        if st == "clip" and self._active_clip is not None:
            return self._active_clip.sample_retargeted(
                dt,
                self.rest,
                loop=self._clip_loop,
                speed=self._clip_speed,
                lock_feet_to_floor=self._clip_lock_feet,
                floor_y=self.floor_y,
                is_dress=self.is_dress,
            )
        if st in ("walk", "run"):
            cfg = WalkCycleConfig(
                gait=st,
                apply_root_motion=self.apply_root_motion,
                heading_deg=self.heading_deg,
                start_pos=self.start_pos,
                floor_y=self.floor_y,
            )
            return evaluate_walk_cycle(self.rest, dt * self.cycle_hz, cfg, is_dress=self.is_dress)
        if st == "sit":
            return evaluate_sit_pose(
                self.rest,
                seat_height=self.seat_height,
                progress=1.0,
                floor_y=self.floor_y,
                start_pos=self.start_pos,
                heading_deg=self.heading_deg,
                is_dress=self.is_dress,
            )
        if st == "crouch":
            return evaluate_crouch_pose(
                self.rest,
                depth=self.crouch_depth,
                floor_y=self.floor_y,
                start_pos=self.start_pos,
                heading_deg=self.heading_deg,
                is_dress=self.is_dress,
            )
        if st == "turn":
            prog = min(1.0, dt / max(1e-3, self.turn_duration_s))
            return evaluate_turn_in_place(
                self.rest,
                progress=prog,
                angle_deg=self.turn_angle_deg,
                floor_y=self.floor_y,
                start_pos=self.start_pos,
                start_heading_deg=self.heading_deg,
                is_dress=self.is_dress,
            )
        return evaluate_idle_pose_3d(
            self.rest,
            phase=dt * 0.25,
            floor_y=self.floor_y,
            start_pos=self.start_pos,
            heading_deg=self.heading_deg,
            is_dress=self.is_dress,
        )

    def sample(self, time_s: float) -> SkeletonPose3D:
        """Samples the active (or crossfading) 60-bone `SkeletonPose3D` at `time_s`."""
        cur = self._sample_state_raw(time_s)
        if self._prev_pose is not None and self._blend_duration > 1e-5:
            u = (float(time_s) - self._blend_start_t) / self._blend_duration
            if u < 1.0:
                return self._prev_pose.slerp(cur, _smoothstep(u))
            self._prev_pose = None
        return cur


__all__ = [
    "LocomotionController",
    "WalkCycleConfig",
    "evaluate_crouch_pose",
    "evaluate_idle_pose_3d",
    "evaluate_sit_pose",
    "evaluate_turn_in_place",
    "evaluate_walk_cycle",
]
