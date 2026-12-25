"""
3D Analytic Two-Bone Pole-Vector IK, Reverse-Foot Roll & Head Aim Solvers (`ik.py`).

Pure NumPy 3D kinematic control layer for the 60-bone `SkeletonPose3D` rig
(zero imports from `engine.characters.two_d`):
  - `solve_two_bone_ik_3d`: exact analytic 3D two-bone IK with pole-vector bend
    plane, zero-twist pure-hinge relative rotations, and C1 soft-IK reach damping.
  - `ReverseFootTarget` / `solve_reverse_foot_ik`: Rigify-style `heel -> ball ->
    toe -> bank` floor-locked foot-roll solver keeping planted soles flush on `floor_y`.
  - `solve_leg_ik_3d` / `solve_arm_ik_3d`: ergonomic limb wrappers.
  - `solve_head_aim_3d`: natural 3D look-at distributed across `spine_chest`,
    `neck`, and `head` with anatomical pitch/yaw clamps.
"""

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple

import numpy as np

from .manifold import BONE_INDEX, BONE_PARENT_IDS, SkeletonRestPose
from .pose import (
    SkeletonPose3D,
    axis_angle_to_quat,
    evaluate_skeleton_pose_3d_world,
    normalize_quat,
    quat_conj,
    quat_mul,
    quat_rotate_vec,
    slerp_quat,
)


@dataclass(frozen=True)
class FootContactMetrics:
    """Exact rest-pose shoe sole & pivot dimensions matching `legs.py` 1:1."""

    sole_y: float
    ankle_height: float
    heel_z: float
    ball_z: float
    toe_z: float
    foot_half_w: float


@dataclass
class ReverseFootTarget:
    """Rigify-style reverse-foot IK floor target in world space."""

    floor_pos: np.ndarray
    yaw_deg: float = 0.0
    roll_deg: float = 0.0
    toe_break_deg: float = 32.0
    bank_deg: float = 0.0
    toe_extra_deg: float = 0.0
    pole_world: Optional[np.ndarray] = None
    weight: float = 1.0


def compute_foot_contact_metrics(
    rest: SkeletonRestPose,
    *,
    is_dress: bool = False,
) -> FootContactMetrics:
    """Computes exact outsole plane & heel/ball/toe pivot distances from `SkeletonRestPose`."""
    lr = float(rest.leg_r)
    ul = float(rest.uleg_len)
    ll = float(rest.lleg_len)
    ap_y = float(rest.bone_heads[BONE_INDEX["foot_L"], 1])
    sole_y = float(rest.bone_heads[BONE_INDEX["root"], 1])
    ankle_h = max(1e-3, ap_y - sole_y)
    leg_h = max(lr * 4.0, ul + ll)
    toe_z = max(lr * (3.45 if is_dress else 3.25), leg_h * (0.375 if is_dress else 0.355))
    ball_z = float(rest.bone_heads[BONE_INDEX["toe_L"], 2])
    if ball_z <= 1e-3:
        ball_z = toe_z * 0.56
    heel_z = -max(lr * 0.82, leg_h * 0.088)
    foot_half_w = lr * 0.65
    return FootContactMetrics(
        sole_y=sole_y,
        ankle_height=ankle_h,
        heel_z=heel_z,
        ball_z=ball_z,
        toe_z=toe_z,
        foot_half_w=foot_half_w,
    )


def _rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Converts a 3x3 proper rotation matrix `R` into unit `(w, x, y, z)` float32 quaternion."""
    m = np.asarray(R, dtype=np.float64)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + m[0, 0] - m[1, 1] - m[2, 2])) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(max(1e-12, 1.0 + m[1, 1] - m[0, 0] - m[2, 2])) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(max(1e-12, 1.0 + m[2, 2] - m[0, 0] - m[1, 1])) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return normalize_quat(np.array([w, x, y, z], dtype=np.float32))


def _orthonormal_basis_from_dir_pole(
    bone_dir: np.ndarray,
    pole_hint: np.ndarray,
) -> np.ndarray:
    """Builds right-handed 3x3 column basis `[e_a, e_b, e_c]` with `e_a=bone_dir`, `e_b` along pole."""
    ea = np.asarray(bone_dir, dtype=np.float64)
    ea /= max(1e-9, float(np.linalg.norm(ea)))
    p = np.asarray(pole_hint, dtype=np.float64)
    eb = p - float(np.dot(p, ea)) * ea
    eb_n = float(np.linalg.norm(eb))
    if eb_n < 1e-6:
        fallback = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(ea, fallback))) > 0.92:
            fallback = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        eb = fallback - float(np.dot(fallback, ea)) * ea
        eb_n = max(1e-9, float(np.linalg.norm(eb)))
    eb /= eb_n
    ec = np.cross(ea, eb)
    ec /= max(1e-9, float(np.linalg.norm(ec)))
    return np.column_stack((ea, eb, ec))


def _soft_clamp_reach(d_raw: float, l1: float, l2: float, soft_ratio: float) -> float:
    """Clamps reach smoothly between `|l1-l2| + eps` and `l1 + l2` with C1 soft-IK near full extension."""
    l_min = max(1e-3, abs(l1 - l2) + 1e-3)
    l_max = max(l_min + 1e-3, (l1 + l2) - 1e-4)
    d = max(l_min, float(d_raw))
    sr = max(0.80, min(1.0, float(soft_ratio)))
    if sr >= 0.9999:
        return min(l_max, d)
    d_soft = sr * (l1 + l2)
    if d <= d_soft:
        return d
    span = max(1e-4, l_max - d_soft)
    excess = d - d_soft
    return min(l_max, d_soft + span * (1.0 - math.exp(-excess / span)))


def solve_two_bone_ik_3d(
    pose: SkeletonPose3D,
    rest: SkeletonRestPose,
    upper_bone: str,
    lower_bone: str,
    end_bone: str,
    target_world: Sequence[float],
    *,
    pole_world: Optional[Sequence[float]] = None,
    rest_pole_dir: Sequence[float] = (0.0, 0.0, 1.0),
    soft_ratio: float = 0.996,
    weight: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Solves exact 3D analytic two-bone IK with a pole-vector bend plane and writes local
    quaternions for `upper_bone` and `lower_bone` directly into `pose`.

    Returns `(mid_world, end_world)` achieved world positions of `lower_bone` and `end_bone`.
    """
    w = max(0.0, min(1.0, float(weight)))
    bu = BONE_INDEX[upper_bone]
    bl = BONE_INDEX[lower_bone]
    be = BONE_INDEX[end_bone]
    b_par = BONE_PARENT_IDS[bu]

    posed_heads, posed_quats, _, _ = evaluate_skeleton_pose_3d_world(pose, rest, auto_twist=False)
    p_u = posed_heads[bu].astype(np.float64)
    q_par = posed_quats[b_par] if b_par >= 0 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    v1_rest = (rest.bone_heads[bl] - rest.bone_heads[bu]).astype(np.float64)
    v2_rest = (rest.bone_heads[be] - rest.bone_heads[bl]).astype(np.float64)
    l1 = max(1e-4, float(np.linalg.norm(v1_rest)))
    l2 = max(1e-4, float(np.linalg.norm(v2_rest)))
    u1_rest = v1_rest / l1
    u2_rest = v2_rest / l2

    tgt = np.asarray(target_world, dtype=np.float64).reshape(3)
    d_vec = tgt - p_u
    d_raw = float(np.linalg.norm(d_vec))
    if d_raw < 1e-6:
        t_hat = quat_rotate_vec(q_par, u1_rest.astype(np.float32)).astype(np.float64)
        t_hat /= max(1e-9, float(np.linalg.norm(t_hat)))
    else:
        t_hat = d_vec / d_raw
    d_eff = _soft_clamp_reach(d_raw, l1, l2, soft_ratio)

    # Resolve pole direction orthogonal to target axis `t_hat`
    rest_pole = np.asarray(rest_pole_dir, dtype=np.float64).reshape(3)
    default_pole_dir = quat_rotate_vec(q_par, rest_pole.astype(np.float32)).astype(np.float64)
    if pole_world is not None:
        pole_dir = np.asarray(pole_world, dtype=np.float64).reshape(3) - p_u
    else:
        pole_dir = default_pole_dir

    p_perp = pole_dir - float(np.dot(pole_dir, t_hat)) * t_hat
    p_n = float(np.linalg.norm(p_perp))
    if p_n < 1e-5:
        p_perp = default_pole_dir - float(np.dot(default_pole_dir, t_hat)) * t_hat
        p_n = float(np.linalg.norm(p_perp))
    if p_n < 1e-5:
        alt = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(alt, t_hat))) > 0.9:
            alt = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        p_perp = alt - float(np.dot(alt, t_hat)) * t_hat
        p_n = max(1e-9, float(np.linalg.norm(p_perp)))
    p_hat = p_perp / p_n

    # Law of cosines in the `(t_hat, p_hat)` bend plane
    cos_a = max(-1.0, min(1.0, (l1 * l1 + d_eff * d_eff - l2 * l2) / (2.0 * l1 * d_eff)))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    dir1 = cos_a * t_hat + sin_a * p_hat
    dir1 /= max(1e-9, float(np.linalg.norm(dir1)))

    p_mid = p_u + l1 * dir1
    p_end = p_u + d_eff * t_hat
    dir2 = p_end - p_mid
    dir2 /= max(1e-9, float(np.linalg.norm(dir2)))

    # Shared hinge axis `w_c = cross(t_hat, p_hat)` gives exact zero-twist hinge kinematics
    w_c = np.cross(t_hat, p_hat)
    w_c /= max(1e-9, float(np.linalg.norm(w_c)))

    w_b1 = np.cross(w_c, dir1)
    w_b1 /= max(1e-9, float(np.linalg.norm(w_b1)))
    w_b2 = np.cross(w_c, dir2)
    w_b2 /= max(1e-9, float(np.linalg.norm(w_b2)))

    r_rest_1 = _orthonormal_basis_from_dir_pole(u1_rest, rest_pole)
    r_rest_2 = _orthonormal_basis_from_dir_pole(u2_rest, rest_pole)
    r_w_1 = np.column_stack((dir1, w_b1, w_c))
    r_w_2 = np.column_stack((dir2, w_b2, w_c))

    q_u_world = _rotmat_to_quat(r_w_1 @ r_rest_1.T)
    q_l_world = _rotmat_to_quat(r_w_2 @ r_rest_2.T)

    q_u_loc_new = normalize_quat(quat_mul(quat_conj(q_par), q_u_world))
    q_l_loc_new = normalize_quat(quat_mul(quat_conj(q_u_world), q_l_world))

    if w < 0.9999:
        q_u_loc_new = slerp_quat(pose.local_quats[bu], q_u_loc_new, w)
        q_l_loc_new = slerp_quat(pose.local_quats[bl], q_l_loc_new, w)

    pose.local_quats[bu] = q_u_loc_new
    pose.local_quats[bl] = q_l_loc_new
    return p_mid.astype(np.float32), p_end.astype(np.float32)


def solve_leg_ik_3d(
    pose: SkeletonPose3D,
    rest: SkeletonRestPose,
    side: str,
    ankle_world: Sequence[float],
    *,
    pole_world: Optional[Sequence[float]] = None,
    soft_ratio: float = 0.996,
    weight: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solves 3D two-bone leg IK (`thigh -> shin -> foot`) for `side in ('L', 'R')`."""
    sfx = "L" if str(side).upper().startswith("L") else "R"
    return solve_two_bone_ik_3d(
        pose,
        rest,
        f"thigh_{sfx}",
        f"shin_{sfx}",
        f"foot_{sfx}",
        ankle_world,
        pole_world=pole_world,
        rest_pole_dir=(0.0, 0.0, 1.0),
        soft_ratio=soft_ratio,
        weight=weight,
    )


def solve_arm_ik_3d(
    pose: SkeletonPose3D,
    rest: SkeletonRestPose,
    side: str,
    wrist_world: Sequence[float],
    *,
    pole_world: Optional[Sequence[float]] = None,
    soft_ratio: float = 0.994,
    weight: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solves 3D two-bone arm IK (`upper_arm -> lower_arm -> hand`) for `side in ('L', 'R')`."""
    sfx = "L" if str(side).upper().startswith("L") else "R"
    return solve_two_bone_ik_3d(
        pose,
        rest,
        f"upper_arm_{sfx}",
        f"lower_arm_{sfx}",
        f"hand_{sfx}",
        wrist_world,
        pole_world=pole_world,
        rest_pole_dir=(0.0, 0.0, -1.0),
        soft_ratio=soft_ratio,
        weight=weight,
    )


def _rotate_point_about_pivot(
    pt: np.ndarray,
    pivot: np.ndarray,
    q_rot: np.ndarray,
) -> np.ndarray:
    return pivot + quat_rotate_vec(q_rot, (pt - pivot).astype(np.float32))


def solve_reverse_foot_ik(
    pose: SkeletonPose3D,
    rest: SkeletonRestPose,
    side: str,
    target: ReverseFootTarget,
    *,
    is_dress: bool = False,
    soft_ratio: float = 0.996,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Rigify-style 3D Reverse-Foot Roll solver (`heel -> ball -> toe -> bank`) with floor lock.

    Given `target.floor_pos` (point on `y = floor_y` directly beneath the rest ankle):
      - `roll_deg < 0`: pivots back on heel `(0, 0, heel_z)`, lifting forefoot cleanly.
      - `0 <= roll_deg <= toe_break_deg`: pivots heel up around ball `(0, 0, ball_z)` while
        counter-rotating `toe_L/R` by `-roll_deg` so the toe box stays flat on the floor!
      - `roll_deg > toe_break_deg`: adds tip-toe pivot around `(0, 0, toe_z)`.
      - `bank_deg != 0`: rolls around lateral/medial outsole edge `(±foot_half_w, 0, 0)`.

    Updates `thigh`, `shin`, `foot`, and `toe` local quaternions in `pose` and returns
    `(achieved_ankle_world, foot_world_quat)`.
    """
    sfx = "L" if str(side).upper().startswith("L") else "R"
    is_l = (sfx == "L")
    w = max(0.0, min(1.0, float(target.weight)))
    metrics = compute_foot_contact_metrics(rest, is_dress=is_dress)

    # Local floor-space coordinates (origin = sole point directly below ankle)
    p_ankle = np.array([0.0, metrics.ankle_height, 0.0], dtype=np.float32)
    p_heel = np.array([0.0, 0.0, metrics.heel_z], dtype=np.float32)
    p_ball = np.array([0.0, 0.0, metrics.ball_z], dtype=np.float32)
    p_toe = np.array([0.0, 0.0, metrics.toe_z * 0.965], dtype=np.float32)
    q_foot_loc = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    q_toe_loc = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    # 1. Lateral/medial banking around outsole edge
    bank = float(target.bank_deg)
    if abs(bank) > 1e-4:
        edge_x = (-metrics.foot_half_w if bank > 0.0 else metrics.foot_half_w)
        p_bank = np.array([edge_x, 0.0, 0.0], dtype=np.float32)
        q_bank = axis_angle_to_quat((0.0, 0.0, 1.0), bank)
        p_ankle = _rotate_point_about_pivot(p_ankle, p_bank, q_bank)
        p_heel = _rotate_point_about_pivot(p_heel, p_bank, q_bank)
        p_ball = _rotate_point_about_pivot(p_ball, p_bank, q_bank)
        p_toe = _rotate_point_about_pivot(p_toe, p_bank, q_bank)
        q_foot_loc = normalize_quat(quat_mul(q_bank, q_foot_loc))

    # 2. Rigify heel -> ball -> toe-tip roll chain
    roll = float(target.roll_deg)
    t_break = max(5.0, float(target.toe_break_deg))
    x_ax = (1.0, 0.0, 0.0)
    if roll < -1e-4:
        # Heel-strike: pitch backward around rear heel contact edge
        q_heel = axis_angle_to_quat(x_ax, roll)
        p_ankle = _rotate_point_about_pivot(p_ankle, p_heel, q_heel)
        q_foot_loc = normalize_quat(quat_mul(q_heel, q_foot_loc))
    elif roll > 1e-4:
        ball_roll = min(roll, t_break)
        tip_roll = max(0.0, roll - t_break)
        # Pivot around the exact ball-crease outsole contact point, accounting for `toe_L/R` bone height above outsole
        toe_piv_y = max(0.0, float(rest.bone_heads[BONE_INDEX[f"toe_{sfx}"], 1]) - metrics.sole_y)
        p_ball_hinge = np.array([0.0, toe_piv_y, metrics.ball_z], dtype=np.float32)
        q_ball = axis_angle_to_quat(x_ax, ball_roll)
        p_ankle = _rotate_point_about_pivot(p_ankle, p_ball_hinge, q_ball)
        q_foot_loc = normalize_quat(quat_mul(q_ball, q_foot_loc))
        # Keep forefoot toe box strictly flat on the ground during ball-roll!
        q_toe_loc = axis_angle_to_quat(x_ax, -ball_roll)
        if tip_roll > 1e-4:
            q_tip = axis_angle_to_quat(x_ax, tip_roll)
            p_ankle = _rotate_point_about_pivot(p_ankle, p_toe, q_tip)
            q_foot_loc = normalize_quat(quat_mul(q_tip, q_foot_loc))

    # Optional extra toe dorsiflexion/plantarflexion (e.g., swing clearance)
    if abs(float(target.toe_extra_deg)) > 1e-4:
        q_toe_loc = normalize_quat(quat_mul(q_toe_loc, axis_angle_to_quat(x_ax, float(target.toe_extra_deg))))

    # 3. Transform local reverse-foot ankle & orientation into world space via heading yaw
    q_yaw = axis_angle_to_quat((0.0, 1.0, 0.0), float(target.yaw_deg))
    floor_pos = np.asarray(target.floor_pos, dtype=np.float32).reshape(3)
    ankle_world = floor_pos + quat_rotate_vec(q_yaw, p_ankle)
    foot_world_quat = normalize_quat(quat_mul(q_yaw, q_foot_loc))

    # 4. Natural knee pole vector: forward along foot heading with slight anatomical outward splay
    if target.pole_world is not None:
        pole_w = np.asarray(target.pole_world, dtype=np.float32).reshape(3)
    else:
        lat_splay = -0.10 if is_l else 0.10
        fwd_local = np.array([lat_splay, 0.12, 1.0], dtype=np.float32)
        fwd_local /= max(1e-6, float(np.linalg.norm(fwd_local)))
        pole_dir_w = quat_rotate_vec(q_yaw, fwd_local)
        posed_heads_pre, _, _, _ = evaluate_skeleton_pose_3d_world(pose, rest, auto_twist=False)
        hip_w = posed_heads_pre[BONE_INDEX[f"thigh_{sfx}"]]
        pole_w = 0.5 * (hip_w + ankle_world) + pole_dir_w * float(rest.uleg_len)

    # 5. Solve 2-bone leg IK to hit `ankle_world`
    _, achieved_ankle = solve_leg_ik_3d(
        pose, rest, sfx, ankle_world, pole_world=pole_w, soft_ratio=soft_ratio, weight=w,
    )

    # 6. Write exact world-locked `foot_L/R` & `toe_L/R` local quaternions
    _, posed_quats_post, _, _ = evaluate_skeleton_pose_3d_world(pose, rest, auto_twist=False)
    b_shin = BONE_INDEX[f"shin_{sfx}"]
    b_foot = BONE_INDEX[f"foot_{sfx}"]
    b_toe = BONE_INDEX[f"toe_{sfx}"]
    q_foot_local_new = normalize_quat(quat_mul(quat_conj(posed_quats_post[b_shin]), foot_world_quat))
    if w < 0.9999:
        q_foot_local_new = slerp_quat(pose.local_quats[b_foot], q_foot_local_new, w)
        q_toe_loc = slerp_quat(pose.local_quats[b_toe], q_toe_loc, w)

    pose.local_quats[b_foot] = q_foot_local_new
    pose.local_quats[b_toe] = q_toe_loc
    return achieved_ankle, foot_world_quat


def solve_head_aim_3d(
    pose: SkeletonPose3D,
    rest: SkeletonRestPose,
    target_world: Sequence[float],
    *,
    chest_share: float = 0.15,
    neck_share: float = 0.35,
    head_share: float = 0.50,
    max_yaw_deg: float = 65.0,
    max_pitch_deg: float = 35.0,
    weight: float = 1.0,
) -> Tuple[float, float]:
    """
    Orients `spine_chest`, `neck`, and `head` naturally toward a 3D world target point
    with anatomical yaw/pitch clamps. Returns applied `(yaw_deg, pitch_deg)`.
    """
    w = max(0.0, min(1.0, float(weight)))
    posed_heads, posed_quats, _, _ = evaluate_skeleton_pose_3d_world(pose, rest, auto_twist=False)
    b_sl = BONE_INDEX["spine_lower"]
    b_sc = BONE_INDEX["spine_chest"]
    b_nk = BONE_INDEX["neck"]
    b_hd = BONE_INDEX["head"]

    head_pos = posed_heads[b_hd]
    tgt = np.asarray(target_world, dtype=np.float32).reshape(3)
    delta_w = tgt - head_pos
    if float(np.linalg.norm(delta_w)) < 1e-4:
        return 0.0, 0.0

    # Express aim direction in `spine_lower` local frame (where rest forward is `+Z`, up is `+Y`)
    d_loc = quat_rotate_vec(quat_conj(posed_quats[b_sl]), delta_w)
    d_loc_n = float(np.linalg.norm(d_loc))
    if d_loc_n < 1e-5:
        return 0.0, 0.0
    d_loc /= d_loc_n

    yaw_deg = math.degrees(math.atan2(float(d_loc[0]), float(d_loc[2])))
    horiz = math.hypot(float(d_loc[0]), float(d_loc[2]))
    # Negative X rotation pitches head UP (`+Y` from `+Z`), positive X pitches head DOWN
    pitch_deg = -math.degrees(math.atan2(float(d_loc[1]), max(1e-5, horiz)))

    yaw_c = max(-abs(max_yaw_deg), min(abs(max_yaw_deg), yaw_deg))
    pitch_c = max(-abs(max_pitch_deg), min(abs(max_pitch_deg), pitch_deg))

    tot = max(1e-5, float(chest_share + neck_share + head_share))
    shares = (
        (b_sc, float(chest_share) / tot),
        (b_nk, float(neck_share) / tot),
        (b_hd, float(head_share) / tot),
    )
    for bi, frac in shares:
        if frac <= 1e-5:
            continue
        q_y = axis_angle_to_quat((0.0, 1.0, 0.0), yaw_c * frac)
        q_p = axis_angle_to_quat((1.0, 0.0, 0.0), pitch_c * frac)
        q_aim = normalize_quat(quat_mul(q_y, q_p))
        if w < 0.9999:
            q_aim = slerp_quat(pose.local_quats[bi], q_aim, w)
        pose.local_quats[bi] = q_aim

    return float(yaw_c), float(pitch_c)


__all__ = [
    "FootContactMetrics",
    "ReverseFootTarget",
    "compute_foot_contact_metrics",
    "solve_arm_ik_3d",
    "solve_head_aim_3d",
    "solve_leg_ik_3d",
    "solve_reverse_foot_ik",
    "solve_two_bone_ik_3d",
]
