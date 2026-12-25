"""
Idle breathing animation, thinking-pose two-bone IK, and blend curves for PuppetCharacter.
"""

import math
from typing import Dict, Optional, Tuple

from ._rig_ik import solve_two_bone_soft_ik
from ..types import BodyType, Expression, FaceShape, HairStyle, HandPose, ShirtStyle


_THINKING_ID_OFFSETS: Dict[str, Tuple[float, float]] = {
    "child": (-0.010, 0.0),
    "athlete": (-0.014, 0.0),
    "punk": (-0.009, 0.0),
    "gentleman": (-0.014, 0.0),
    "businessman": (-0.015, 0.0),
    "software_engineer": (-0.012, 0.0),
    "dev": (-0.012, 0.0),
    "scientist": (-0.012, 0.0),
    "aviator": (-0.012, 0.0),
    "woman": (-0.012, 0.0),
    "woman_leader": (-0.012, 0.0),
    "student": (-0.012, 0.0),
    "man": (-0.013, 0.0),
    "classic_man": (-0.013, 0.0),
    "casual": (-0.012, 0.0),
}

_BODY_THINKING_3D_DROP: Dict[BodyType, float] = {
    BodyType.TALL: 0.0410,
    BodyType.SLIM: 0.0400,
    BodyType.AVERAGE: 0.0360,
    BodyType.STOCKY: 0.0242,
    BodyType.CHILD: 0.0205,
}

_SHIRT_THINKING_TIP_SCALE: Dict[ShirtStyle, float] = {
    ShirtStyle.T_SHIRT: 0.085,
    ShirtStyle.TANK_TOP: 0.085,
    ShirtStyle.SUIT: 0.112,
    ShirtStyle.DRESS_SHIRT: 0.120,
    ShirtStyle.HOODIE: 0.146,
}

_FACE_THINKING_FALLBACK: Dict[FaceShape, Tuple[float, float]] = {
    FaceShape.SQUARE: (-0.014, 0.0),
    FaceShape.DIAMOND: (-0.010, 0.0),
    FaceShape.HEART: (-0.013, 0.0),
    FaceShape.ROUND: (-0.012, 0.0),
}


def _smoothstep(x: float) -> float:
    """Cubic Hermite ease-in-out curve on [0, 1]."""
    return x * x * (3.0 - 2.0 * x)


class _RigIdleMixin:
    """Mixin implementing breathing idle loops and smooth thinking/pointing arm blending."""

    def _get_thinking_pose_offsets(self) -> Tuple[float, float]:
        """Returns archetype-calibrated (dx_ratio, gap_adj_logical) for chin hand resting."""
        cfg = self.config
        body, face, shirt, hair = cfg.body_type, cfg.face_shape, cfg.shirt_style, cfg.hair_style
        cid = getattr(cfg, "character_id", "")

        if cid in _THINKING_ID_OFFSETS:
            return _THINKING_ID_OFFSETS[cid]
        if body == BodyType.CHILD:
            return (-0.010, 0.0)
        if body == BodyType.STOCKY:
            return (-0.014, 0.0)
        if face == FaceShape.DIAMOND or hair == HairStyle.MOHAWK:
            return (-0.009, -0.2)
        if cfg.hat or (cfg.bowtie and cfg.pants_color == (20, 35, 55)):
            return (-0.014, 0.0)
        if (cfg.bowtie or getattr(cfg, "tie", False)) and cfg.glasses_style == "square":
            return (-0.015, 0.0)
        if (shirt == ShirtStyle.HOODIE and cfg.glasses_style == "rounded_square") or hair == HairStyle.BUN:
            return (-0.012, -0.7)
        if cfg.glasses_style == "aviator":
            return (-0.012, 0.0)
        if type(self).__name__ == "WomanCharacter" or (body == BodyType.SLIM and hair == HairStyle.LONG):
            return (-0.012, 0.0)
        if type(self).__name__ == "ManCharacter" or (face == FaceShape.SQUARE and shirt == ShirtStyle.T_SHIRT):
            return (-0.013, 0.0)
        return _FACE_THINKING_FALLBACK.get(face, (-0.012, 0.0))

    def _advance_thinking_weight(
        self,
        thinking_weight: Optional[float],
        is_first_call: bool,
        time_jump: float,
        dt: float,
        backward_seek: bool,
    ) -> float:
        """Updates and returns the smoothed thinking-pose weight in [0, 1]."""
        overrides = getattr(self, "_pose_override_joints", set())
        if getattr(self, "_thinking_arm_disabled", False) or "shoulder_L" in overrides or "elbow_L" in overrides:
            target_tw = 0.0
        else:
            target_tw = 1.0 if getattr(self, "expression", None) == Expression.THINKING else 0.0

        if thinking_weight is not None:
            tw = max(0.0, min(1.0, float(thinking_weight)))
            self._thinking_weight = tw
            return tw
        tw = getattr(self, "_thinking_weight", target_tw)
        if is_first_call or time_jump > 0.5 or backward_seek:
            tw = target_tw if not is_first_call else tw
            self._thinking_weight = tw
            return tw
        if tw < target_tw:
            tw = min(1.0, tw + dt * 2.5)
        elif tw > target_tw:
            tw = max(0.0, tw - dt * 1.66)
        self._thinking_weight = tw
        return tw

    def _advance_pointing_weight(self, is_first_call: bool, time_jump: float, dt: float, backward_seek: bool) -> float:
        """Updates automatic pointing blend weight and dynamic target tracking."""
        pw = getattr(self, "_pointing_weight", 0.0)
        if not getattr(self, "_pointing_weight_manual", False):
            target_pw = 1.0 if getattr(self, "_pointing_active", False) else 0.0
            if is_first_call or time_jump > 0.5 or backward_seek:
                pw = target_pw if getattr(self, "_pointing_active", False) else pw
            elif pw < target_pw:
                pw = min(1.0, pw + dt * 3.0)
            elif pw > target_pw:
                pw = max(0.0, pw - dt * 2.5)
            self._pointing_weight = pw
            if pw <= 0.0 and not getattr(self, "_pointing_active", False):
                self._pointing_target = None

        if pw > 0.0 and isinstance(getattr(self, "_pointing_target", None), (tuple, list)):
            chosen, p_sh, p_el = self._resolve_pointing_spec(
                target=self._pointing_target,
                arm=getattr(self, "_pointing_arm", "auto"),
                elbow_bend=getattr(self, "_pointing_elbow_bend", 0.0),
                camera=getattr(self, "_pointing_camera", None),
                surface=getattr(self, "_pointing_surface", None),
            )
            self._pointing_resolved_arm = chosen
            self._pointing_angles = (p_sh, p_el)
        return pw

    def _solve_thinking_left_arm_ik(self, tw_override: Optional[float] = None) -> Tuple[float, float]:
        """Solves two-bone IK for the left arm resting comfortably below the chin with clear mouth gap."""
        sf = self.scale_factor * self.scale
        tw_src = getattr(self, "_thinking_weight", 0.0) if tw_override is None else tw_override
        tw_val = max(0.0, min(1.0, float(tw_src)))
        th = self._torso_h * self.scale * (1.0 - 0.018 * tw_val)
        tw_val_w = self._torso_w * self.scale
        hh = self._head_h * self.scale
        _, head_y = self._get_neck_and_head_y(th, hh, sf)
        sh_y = self._get_shoulder_y(th)
        sh_x = self._get_shoulder_x(tw_val_w)

        sf_head_unscaled = getattr(self, "_sf_head", self.scale_factor * 0.86)
        m_y = head_y + (self._head_h * 0.305 - 0.008 * sf_head_unscaled) * self.scale
        mouth_bottom = m_y + (0.035 * sf_head_unscaled * self.scale) / 2.0
        dx_ratio, gap_adj = self._get_thinking_pose_offsets()
        # Compensate 3D clavicle/Z-foreshortening drop and shirt cuff wrist setback so all archetypes share an equal gap
        cfg = self.config
        ua_t = self.body_parts["upper_arm_L"].thickness * self.scale
        tip_above_p2 = ua_t * _SHIRT_THINKING_TIP_SCALE.get(cfg.shirt_style, 0.095)
        drop_3d = sf * _BODY_THINKING_3D_DROP.get(cfg.body_type, 0.0454)
        desired_gap = (0.062 * sf_head_unscaled * self.scale) + (gap_adj / 240.0) * sf
        head_3d_lift = (0.016 * sf * tw_val) if bool(getattr(cfg, "head_3d", False)) else 0.0
        local_tx = (dx_ratio - 0.032 * tw_val) * sf
        local_ty = (mouth_bottom + desired_gap + tip_above_p2 - drop_3d + 0.102 * sf * tw_val - head_3d_lift) - head_y

        think_tilt = (-2.2 * tw_val) if "head" not in getattr(self, "_pose_override_joints", set()) else 0.0
        head_tilt = float(self.joint_angles.get("head", 0.0)) + think_tilt
        if abs(head_tilt) > 1e-3:
            hr = math.radians(head_tilt)
            hc, hs = math.cos(hr), math.sin(hr)
            tx = local_tx * hc - local_ty * hs
            ty = head_y + (local_tx * hs + local_ty * hc)
        else:
            tx, ty = local_tx, head_y + local_ty

        l1 = self.body_parts["upper_arm_L"].length * self.scale
        l2 = self.body_parts["lower_arm_L"].length * self.scale
        if l1 <= 1e-6 or l2 <= 1e-6:
            return self.DEFAULT_JOINT_ANGLES["shoulder_L"], self.DEFAULT_JOINT_ANGLES["elbow_L"]
        # Match 3D forward Z foreshortening so elbow sits slightly up near top button & forearm angles cleanly to chin
        l1_ik = l1 * (1.0 - 0.10 * tw_val)
        l2_ik = l2 * (1.0 - 0.12 * tw_val)
        up_deg, lo_deg, _ = solve_two_bone_soft_ik((-sh_x, sh_y), (tx, ty), l1_ik, l2_ik, bend_sign=1.0, soft_ratio=0.95)
        return up_deg, lo_deg

    def _apply_idle_joint_targets(self, tw_e: float, pw: float, tw: float) -> None:
        """Applies blended pointing, thinking, and neutral angles to un-overridden joints."""
        idle = self.DEFAULT_JOINT_ANGLES
        ang_up_L, ang_lo_L = idle["shoulder_L"], idle["elbow_L"]
        ang_up_R, ang_lo_R = idle["shoulder_R"], idle["elbow_R"]
        pw_e = pw if getattr(self, "_pointing_weight_manual", False) else _smoothstep(pw)
        if pw_e > 0.0:
            p_arm = getattr(self, "_pointing_resolved_arm", "right")
            p_sh, p_el = getattr(self, "_pointing_angles", (ang_up_R, ang_lo_R))
            if p_arm == "left":
                ang_up_L = self._lerp_angle_deg(ang_up_L, p_sh, pw_e)
                ang_lo_L = self._lerp_angle_deg(ang_lo_L, p_el, pw_e)
            else:
                ang_up_R = self._lerp_angle_deg(ang_up_R, p_sh, pw_e)
                ang_lo_R = self._lerp_angle_deg(ang_lo_R, p_el, pw_e)

        t_up_L, t_lo_L = self._solve_thinking_left_arm_ik()
        arm_targets = {
            ("shoulder_L", "upper_arm_L"): self._lerp_angle_deg(ang_up_L, t_up_L, tw_e),
            ("elbow_L", "lower_arm_L"): self._lerp_angle_deg(ang_lo_L, t_lo_L, tw_e),
            ("shoulder_R", "upper_arm_R"): (
                ang_up_R if (pw_e > 0.0 and getattr(self, "_pointing_resolved_arm", "right") == "right")
                else self._lerp_angle_deg(ang_up_R, idle["shoulder_R"], tw_e)
            ),
            ("elbow_R", "lower_arm_R"): (
                ang_lo_R if (pw_e > 0.0 and getattr(self, "_pointing_resolved_arm", "right") == "right")
                else self._lerp_angle_deg(ang_lo_R, idle["elbow_R"], tw_e)
            ),
        }
        overrides = getattr(self, "_pose_override_joints", set())
        rot = self.rotation
        for (j_name, p_name), val in arm_targets.items():
            if j_name not in overrides:
                self.joint_angles[j_name] = val
                self.body_parts[p_name].rotation = val + rot

        is_talking = getattr(self, "mouth_open", None) is not None
        manual_hands = getattr(self, "_manual_hand_poses", set())
        if not is_talking and not getattr(self, "_pointing_weight_manual", False) and not overrides:
            p_arm = getattr(self, "_pointing_resolved_arm", "right")
            if pw_e > 1e-4:
                if p_arm == "right":
                    if "R" not in manual_hands:
                        self._hand_blend_R = (HandPose.RELAXED, None, HandPose.POINT, None, pw_e)
                        self.hand_pose_R = HandPose.POINT if pw_e >= 0.5 else HandPose.RELAXED
                        self.hand_open_R = None
                    if "L" not in manual_hands:
                        self._hand_blend_L = None
                        self.hand_pose_L = HandPose.RELAXED
                        self.hand_open_L = None
                else:
                    if "L" not in manual_hands:
                        self._hand_blend_L = (HandPose.RELAXED, None, HandPose.POINT, None, pw_e)
                        self.hand_pose_L = HandPose.POINT if pw_e >= 0.5 else HandPose.RELAXED
                        self.hand_open_L = None
                    if "R" not in manual_hands:
                        self._hand_blend_R = None
                        self.hand_pose_R = HandPose.RELAXED
                        self.hand_open_R = None
            else:
                if "L" not in manual_hands:
                    self._hand_blend_L = None
                    self.hand_pose_L = HandPose.THINKING if tw >= 0.5 else HandPose.RELAXED
                    self.hand_open_L = None
                if "R" not in manual_hands:
                    self._hand_blend_R = None
                    self.hand_pose_R = HandPose.RELAXED
                    self.hand_open_R = None

        for j_name, part_name in (("hip_L", "upper_leg_L"), ("knee_L", "lower_leg_L"), ("hip_R", "upper_leg_R"), ("knee_R", "lower_leg_R")):
            if j_name not in overrides:
                self.joint_angles[j_name] = idle[j_name]
                self.body_parts[part_name].rotation = idle[j_name] + rot
            else:
                self.body_parts[part_name].rotation = self.joint_angles[j_name] + rot

    def animate_idle(
        self,
        time: float,
        offset: float = 0.0,
        exhaust_multiplier: float = 1.0,
        thinking_weight: Optional[float] = None,
    ) -> float:
        """Applies breathing motion and idle pose blends, returning the vertical breath offset."""
        last_raw = getattr(self, "_last_idle_time", None)
        is_first_call = last_raw is None
        last_time = time if last_raw is None else last_raw
        time_jump = abs(time - last_time) if not is_first_call else 0.0
        dt = max(0.0, time - last_time) if not is_first_call else 0.0
        self._last_idle_time = time

        tw = self._advance_thinking_weight(thinking_weight, is_first_call, time_jump, dt, time < last_time)
        pw = self._advance_pointing_weight(is_first_call, time_jump, dt, time < last_time)
        tw_e = _smoothstep(tw)

        uarm_len = getattr(self, "_base_uarm_len", self.body_parts["upper_arm_L"].length)
        larm_len = getattr(self, "_base_larm_len", self.body_parts["lower_arm_L"].length)
        # Minimal foreshortening keeps the bent elbow cleanly clear of the ribcage silhouette (pro 2D rig readability)
        scale_u = 1.0 - 0.02 * tw_e
        scale_l = 1.0 - 0.04 * tw_e
        u_eff = uarm_len * scale_u
        l_eff = larm_len * scale_l
        self.body_parts["upper_arm_L"].length = u_eff
        self.body_parts["lower_arm_L"].length = l_eff
        self.body_parts["upper_arm_R"].length = uarm_len
        self.body_parts["lower_arm_R"].length = larm_len

        self._apply_idle_joint_targets(tw_e, pw, tw)
        self.update_pose()
        return math.sin(time * 1.2 * exhaust_multiplier + offset) * 3.0 * exhaust_multiplier


__all__ = ["_RigIdleMixin"]
