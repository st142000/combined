"""
Rigify-inspired 2.5D skeletal meta-rig definitions, spine spline evaluator, and Soft-IK solver.
"""

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class RigBone:
    """Declarative hierarchical bone descriptor with anatomical ROM and follow constraints."""

    name: str
    parent: Optional[str]
    rom_min: float = -180.0
    rom_max: float = 180.0
    inherit_rotation: float = 1.0
    bend_sign: float = 1.0


DEFAULT_META_RIG_BONES: Dict[str, RigBone] = {
    "root": RigBone("root", None, -180.0, 180.0, inherit_rotation=0.0),
    "pelvis": RigBone("pelvis", "root", -25.0, 25.0, inherit_rotation=1.0),
    "spine_lower": RigBone("spine_lower", "pelvis", -20.0, 20.0, inherit_rotation=1.0),
    "spine_chest": RigBone("spine_chest", "spine_lower", -22.0, 22.0, inherit_rotation=1.0),
    "neck": RigBone("neck", "spine_chest", -35.0, 35.0, inherit_rotation=0.65),
    "head": RigBone("head", "neck", -48.0, 48.0, inherit_rotation=0.35),
    "clavicle_L": RigBone("clavicle_L", "spine_chest", -24.0, 12.0, inherit_rotation=1.0),
    "upper_arm_L": RigBone("upper_arm_L", "clavicle_L", -180.0, 180.0, inherit_rotation=1.0, bend_sign=-1.0),
    "forearm_L": RigBone("forearm_L", "upper_arm_L", -168.0, 168.0, inherit_rotation=1.0, bend_sign=-1.0),
    "hand_L": RigBone("hand_L", "forearm_L", -75.0, 75.0, inherit_rotation=1.0),
    "clavicle_R": RigBone("clavicle_R", "spine_chest", -12.0, 24.0, inherit_rotation=1.0),
    "upper_arm_R": RigBone("upper_arm_R", "clavicle_R", -180.0, 180.0, inherit_rotation=1.0, bend_sign=1.0),
    "forearm_R": RigBone("forearm_R", "upper_arm_R", -168.0, 168.0, inherit_rotation=1.0, bend_sign=1.0),
    "hand_R": RigBone("hand_R", "forearm_R", -75.0, 75.0, inherit_rotation=1.0),
    "thigh_L": RigBone("thigh_L", "pelvis", -125.0, 145.0, inherit_rotation=0.35, bend_sign=-1.0),
    "shin_L": RigBone("shin_L", "thigh_L", -145.0, 145.0, inherit_rotation=1.0, bend_sign=-1.0),
    "foot_L": RigBone("foot_L", "shin_L", -55.0, 65.0, inherit_rotation=0.0),
    "thigh_R": RigBone("thigh_R", "pelvis", -125.0, 145.0, inherit_rotation=0.35, bend_sign=1.0),
    "shin_R": RigBone("shin_R", "thigh_R", -145.0, 145.0, inherit_rotation=1.0, bend_sign=1.0),
    "foot_R": RigBone("foot_R", "shin_R", -55.0, 65.0, inherit_rotation=0.0),
}


def clamp_bone_angle(bone_name: str, angle_deg: float) -> float:
    """Clamps a joint angle in degrees inside its anatomical meta-rig ROM limits."""
    bone = DEFAULT_META_RIG_BONES.get(bone_name)
    if bone is None:
        return float(angle_deg)
    wrapped = ((float(angle_deg) + 180.0) % 360.0) - 180.0
    return max(bone.rom_min, min(bone.rom_max, wrapped))


def solve_two_bone_soft_ik(
    root_xy: Tuple[float, float],
    target_xy: Tuple[float, float],
    len1: float,
    len2: float,
    bend_sign: float = 1.0,
    soft_ratio: float = 0.90,
) -> Tuple[float, float, float]:
    """Solves 2-bone analytical IK with C1 soft deceleration near max extension (no joint snap).

    Returns ``(upper_deg, lower_deg, effective_dist)`` in world degrees.
    """
    l1 = max(1e-4, float(len1))
    l2 = max(1e-4, float(len2))
    dx = float(target_xy[0]) - float(root_xy[0])
    dy = float(target_xy[1]) - float(root_xy[1])
    raw_dist = math.hypot(dx, dy)
    base_ang = math.atan2(dy, dx) if raw_dist > 1e-6 else (math.pi * 0.5)

    min_reach = abs(l1 - l2) + max(0.05, 0.01 * (l1 + l2))
    max_reach = max(min_reach + 0.05, (l1 + l2) * 0.996)

    # Soft-IK hyperbolic easing prevents knees and elbows from popping locked at 180 deg
    s_ratio = max(0.65, min(0.98, float(soft_ratio)))
    soft_start = max(min_reach + 0.01, max_reach * s_ratio)
    if raw_dist <= min_reach:
        eff_dist = min_reach
    elif raw_dist > soft_start:
        soft_span = max(1e-4, max_reach - soft_start)
        overshoot = (raw_dist - soft_start) / soft_span
        eff_dist = soft_start + soft_span * math.tanh(overshoot)
        eff_dist = min(max_reach, eff_dist)
    else:
        eff_dist = raw_dist

    cos_a = max(-1.0, min(1.0, (l1 * l1 + eff_dist * eff_dist - l2 * l2) / (2.0 * l1 * eff_dist)))
    ang_up = base_ang + (1.0 if bend_sign >= 0.0 else -1.0) * math.acos(cos_a)

    ex = float(root_xy[0]) + l1 * math.cos(ang_up)
    ey = float(root_xy[1]) + l1 * math.sin(ang_up)
    # Aim lower segment along target direction scaled smoothly from elbow
    tx = float(root_xy[0]) + eff_dist * math.cos(base_ang)
    ty = float(root_xy[1]) + eff_dist * math.sin(base_ang)
    ang_low = math.atan2(ty - ey, tx - ex)
    return math.degrees(ang_up), math.degrees(ang_low), eff_dist


def evaluate_spine_spline(
    hips_dx: float,
    hips_dy: float,
    pelvis_tilt_deg: float,
    chest_tilt_deg: float,
    torso_w: float,
) -> Tuple[float, float, float]:
    """Computes `(spine_bend_norm, eff_torso_rot_offset, leg_hip_shift_y)` for torso spline curvature."""
    tw = max(1.0, float(torso_w))
    bend_norm = max(-0.22, min(0.22, float(hips_dx) / tw * 0.65 - math.sin(math.radians(float(pelvis_tilt_deg) - float(chest_tilt_deg))) * 0.14))
    chest_rot = float(chest_tilt_deg)
    pelvis_y_shift = float(hips_dy)
    return bend_norm, chest_rot, pelvis_y_shift


__all__ = [
    "DEFAULT_META_RIG_BONES",
    "RigBone",
    "clamp_bone_angle",
    "evaluate_spine_spline",
    "solve_two_bone_soft_ik",
]
